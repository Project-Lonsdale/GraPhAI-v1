import torch
import numpy as np
import torch.nn.functional as F
import importlib
import yaml
from tqdm import tqdm
import sys
sys.path.append("../")
from training.phase_pred_base import r_score, modulo
from training.phase_pred_models import GraPhAIv1
from sample_generation.graph_generator import GraphGenerator

class PhasingResult:
    def __init__(self, H, Fabs, phi, r=None, best_t=None, d_star=None):
        assert len(H) == len(Fabs) == len(phi)
        assert (phi <= 1).all() and (phi >= 0).all()
        self.H = H
        self.Fabs = Fabs
        self.phi = phi
        self.rounded_phi = (phi>0.5).float() * torch.pi
        self.r = r
        self.best_t = best_t
        self.d_star = d_star
        
        # compute signed structure factors
        self.F = torch.zeros_like(self.Fabs)
        for i in range(len(self.H)):
            if self.rounded_phi[i] == 0:
                self.F[i] = self.Fabs[i]
            elif self.rounded_phi[i] == torch.pi:
                self.F[i] = -self.Fabs[i]
            else:
                raise ValueError(f"unexpected phase value {self.H[i]}: {self.rounded_phi[i]}")
    
    def shift_origin_F_to_best(self):
        phi = torch.angle(self.F)
        phi_shifted = modulo(phi - 2*torch.pi * self.H @ torch.tensor(self.best_t,
                                                                      dtype=torch.float32,
                                                                      device=self.H.device),
                             2*torch.pi)
        self.F = torch.abs(self.F) * (torch.cos(phi_shifted) + torch.sin(phi_shifted)*1j)
        self.F = self.F.real
    
    def write_F_file(self, filename):
        with open(filename, 'w') as f:
            for i in range(len(self.H)):
                f.write("{} {} {} {}\n".format(*self.H[i], self.F[i]))

class PhaseInferenceGraph:
    def __init__(self, model_name, **data_gen_args):
        # model_class = getattr(importlib.import_module("training.phase_pred_models"), model_name)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        hparams = yaml.safe_load(importlib.resources.read_text('inference', f'hparams_{model_name}.yaml'))
        self.model = GraPhAIv1(hparams).to(self.device)
        with importlib.resources.path('inference', f'{model_name}.pt') as weight_path:
            self.model.load_state_dict(torch.load(weight_path, weights_only=True, map_location=self.device))
        self.model.eval()
        self.model.bs = 1
        self.model.lr_checked = True
        self.data_gen = GraphGenerator(**data_gen_args, use_gpu=True)
    
    def r_instance(self, pred_phi, target_phi, amplitudes, pos, t_vec):
        semiv_target_phases = get_semivariant_phases(pos.float(), t_vec, target_phi, self.device).to(self.device)
        
        pred_phi = pred_phi / pred_phi.max() # rescale to [0;1]
        pred_phi = (pred_phi>0.5).float() * torch.pi # round predicted phases
        
        r_arr = torch.zeros(len(semiv_target_phases))
        for i in range(len(semiv_target_phases)):
            cur_target = semiv_target_phases[i]
            r_arr[i] = r_score(pred_phi, cur_target, amplitudes).item()
        
        best_idx = r_arr.argmax()
        best_t = t_vec[best_idx]
        best_r = r_arr[best_idx]
        
        return best_r, *best_t
    
    def _phasing_from_graph(self, input_graph, prev_phase, N_cycles):
        input_graph.batch = torch.zeros(input_graph.x.shape[0], device=self.device).long()
        input_graph.prev_phase = prev_phase
        with torch.no_grad():
            for _ in range(N_cycles):
                pred = self.model(input_graph)
                input_graph.prev_phase = pred
        return F.sigmoid(pred.squeeze(0))
    
    def phasing_from_hkl(self, Fabs, pos, cellparam, N_cycles, init_phase='rand'):
        input_graph = self.data_gen.generate([cellparam], Fabs_in=Fabs, H_in=pos)
        if init_phase == 'rand':
            prev_phase = torch.rand(input_graph.x.shape[0], device=self.device)
        elif init_phase == 'zero':
            prev_phase = torch.zeros(input_graph.x.shape[0], device=self.device)
        pred_phi = self._phasing_from_graph(input_graph, prev_phase, N_cycles)
        return PhasingResult(input_graph.pos, input_graph.x[:,0], pred_phi, d_star=input_graph.x[:,1])
    
    def phasing_from_structure(self, structure_bits, t_vec, max_sin_theta_over_lambda,
                               N_cycles, scan=0, init_phase='rand', verbose=False):
        input_graph = self.data_gen.generate(structure_bits, max_sin_theta_over_lambda)
        
        if scan > 0:
            N_cycles_range = range(1, N_cycles)
            res_list = []
            phi_list = []
            prev_phase_zeros = torch.zeros(input_graph.x.shape[0], device=self.device)
            if verbose:
                prog = tqdm(desc="Initial phases", total=scan+1, leave=False, position=1)
            for N_cycles_i in N_cycles_range:
                pred_phi = self._phasing_from_graph(input_graph, prev_phase_zeros, N_cycles_i)
                res = self.r_instance(pred_phi, input_graph.y, input_graph.x[:,0], input_graph.pos, t_vec)
                # res = (r, tx, ty, tz)
                res_list.append(res)
                phi_list.append(pred_phi)
            if verbose:
                prog.update(1)
            for n_rand in range(scan):
                prev_phase_rnd = torch.rand(input_graph.x.shape[0], device=self.device)
                for N_cycles_i in N_cycles_range:
                    pred_phi = self._phasing_from_graph(input_graph, prev_phase_rnd, N_cycles_i)
                    res = self.r_instance(pred_phi, input_graph.y, input_graph.x[:,0], input_graph.pos, t_vec)
                    # res = (r, tx, ty, tz)
                    res_list.append(res)
                    phi_list.append(pred_phi)
                if verbose:
                    prog.update(1)
            prog.close()
            res_arr = np.array(res_list) # (num scans) x (r, tx, ty, tz)
            best_idx = res_arr.argmax(axis=0)[0] # max r
            return PhasingResult(input_graph.pos, input_graph.x[:,0], phi_list[best_idx],
                                 r=res_arr[best_idx][0], best_t=res_arr[best_idx][1:], d_star=input_graph.x[:,1])
        
        # else (scan = 0)
        if init_phase == 'rand':
            prev_phase = torch.rand(input_graph.x.shape[0], device=self.device)
        elif init_phase == 'zero':
            prev_phase = torch.zeros(input_graph.x.shape[0], device=self.device)            
        pred_phi = self._phasing_from_graph(input_graph, prev_phase, N_cycles)
        res = self.loss_r_instance(pred_phi, input_graph.y, input_graph.x[:,0], input_graph.pos, t_vec)
        return PhasingResult(input_graph.pos, input_graph.x[:,0], pred_phi,
                             r=res[0], best_t=res[1:], d_star=input_graph.x[:,1])

def get_semivariant_phases(H_red, t_vec, phi, device):
    semivariants = torch.tensor(t_vec).float().to(device)
    semivariant_phi = torch.zeros((len(semivariants), len(H_red)), device=device)
    for i, t in enumerate(semivariants):
        shifted_phi = phi - 2*torch.pi*torch.matmul(H_red, t)
        # make each element an exact multiple of pi to avoid rounding errors
        shifted_phi_integer = modulo(torch.round(shifted_phi / torch.pi), 2)
        semivariant_phi[i] = shifted_phi_integer * torch.pi
    return semivariant_phi