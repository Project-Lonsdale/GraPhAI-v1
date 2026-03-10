import torch
import torch.nn.functional as F
from torch.nn import BCEWithLogitsLoss
from torch_geometric.data import Dataset as GraphDataset
from torch_geometric.utils import unbatch
import lightning.pytorch as pl
import importlib
import sys
sys.path.append("../")
from sample_generation.graph_generator import GraphGenerator
from sample_generation.structure_lmdb import StructureLMDB

### helper functions for loss, r

def get_semivariant_phases(H_red, phi, device):
    # allowed origin shifts in P-1
    semivariants = torch.tensor([[0.5, 0, 0],
                                 [0, 0.5, 0],
                                 [0, 0, 0.5],
                                 [0.5, 0.5, 0],
                                 [0.5, 0, 0.5],
                                 [0, 0.5, 0.5],
                                 [0.5, 0.5, 0.5]], device=device)
    semivariant_phi = torch.zeros((len(semivariants)+1, len(H_red)), device=device)
    semivariant_phi[0] = phi
    for i, t in enumerate(semivariants):
        shifted_phi = phi - 2*torch.pi*torch.matmul(H_red, t)
        # make each element an exact multiple of pi to avoid rounding errors
        shifted_phi_integer = modulo(torch.round(shifted_phi / torch.pi), 2)
        semivariant_phi[i+1] = shifted_phi_integer * torch.pi
    return semivariant_phi

def modulo(values, mod):
    return values - mod * (values // mod)

def r_score(pred_phi, target_phi, amplitudes):
    return torch.sum(torch.square(amplitudes) * torch.cos(torch.sub(target_phi, pred_phi))
                     ) / torch.sum(torch.square(amplitudes))

def normalize(x):
    if (x == 0).all():
        return x
    return (x - x.min(dim=0, keepdim=True)[0]) / (x.max(dim=0, keepdim=True)[0] - x.min(dim=0, keepdim=True)[0])

### dataset class

class InSituGraphDataset(GraphDataset):
    def __init__(self, structure_db_path, SG='P-1', edge_architecture='lattice',
                 max_index=20, resol=(0.25, 0.5), use_gpu=False, norm=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() and use_gpu else 'cpu')
        self.structure_db = StructureLMDB(structure_db_path, use_gpu=use_gpu)
        self.size = self.structure_db.size
        self.graph_gen = GraphGenerator(edge_architecture=edge_architecture,
                                        max_index=max_index,
                                        use_gpu=use_gpu,
                                        norm=norm)
        self.resol = resol
        super().__init__()
    
    def len(self):
        return self.size
    
    def get(self, idx):
        # sample sin(theta)/lambda from the given limits, read structure from DB and generate graph
        max_sin_theta_over_lambda = (self.resol[1] - self.resol[0]) * \
            torch.rand(1, generator=torch.Generator(device=self.device).manual_seed(idx), device=self.device) + self.resol[0]
        structure_bits = self.structure_db.get_structure(idx)
        graph = self.graph_gen.generate(structure_bits, max_sin_theta_over_lambda)
        return graph

### model base class

class PhasePredictionBase(pl.LightningModule):
    # subclasses define forward(self, data) -> pred
    
    def __init__(self, hparams, log_grads=False, log_to_file=False):
        super().__init__()
        
        self.lr = hparams['lr']
        self.wd = hparams['weight_decay']
        self.bs = hparams['batch_size']
        self.N_cycles = hparams['N_cycles']
        self.max_index = hparams['max_index']
        self.spacegroup = hparams['SG']
        self.w_hidden = hparams['w_GNN']
        self.N_GNN = hparams['N_GNN']
        self.N_MLP = hparams['N_MLP']
        self.mixer_hidden = hparams['D_MLP']
        self.channel_hidden = hparams['Dc_MLP']
        self.token_hidden = hparams['Dt_MLP']
        
        if log_to_file:
            self.save_hyperparameters()
        self.log_grads = log_grads
        self.log_to_file = log_to_file
        
        if self.spacegroup == 'P-1':
            self.hkl = [self.max_index*2+1, self.max_index*2+1, self.max_index+1]
        elif self.spacegroup == 'P21/c':
            self.hkl = [self.max_index*2+1, self.max_index+1, self.max_index+1]
        hkl_str = '_'.join([str(i) for i in self.hkl])
        with importlib.resources.path('sample_generation.graph_maps', f'latt_{hkl_str}_H_lattice') as H_path:
            self.H = torch.load(H_path)
        
        self.N = self.H.shape[0]
        
        self.H_batch = self.H.repeat(self.bs, 1)
        self.H_batch = torch.cat((self.H_batch,
                                  torch.repeat_interleave(torch.tensor([i for i in range(self.bs)]), self.N).unsqueeze(-1)),
                                 dim=1)
        
        # make h, k indices nonnegative
        self.H_batch.T[0] += self.max_index
        if self.spacegroup == 'P-1':
            self.H_batch.T[1] += self.max_index
        
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.rand_gen = torch.Generator(device=self._device).manual_seed(42)
    
    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.wd)
    
    def loss_and_r(self, in_batch, out_batch):
        batch_vec = in_batch.batch
        amplitude_l = unbatch(in_batch.x, batch_vec)
        target_l = unbatch(in_batch.y, batch_vec)
        pred_l = unbatch(out_batch, batch_vec)
        pos_l = unbatch(in_batch.pos, batch_vec)
        
        loss = 0
        r = 0
        loss_fn = BCEWithLogitsLoss(reduction='none')
        
        # loop over individual instances in batch
        for amplitude, target, pred, pos in zip(amplitude_l, target_l, pred_l, pos_l):
            amplitude = amplitude[:,0]
            
            w = 1/torch.linalg.norm(pos.float(), dim=1)
            w /= torch.max(w)
            w = torch.sqrt(w)
            
            semiv_target_phases = get_semivariant_phases(pos.float(), target, self.device).to(self.device)
            
            # loop over semivariants
            loss_arr = torch.zeros(8)
            for i in range(0,8):
                cur_target = semiv_target_phases[i]
                # normalize phases to [0;1], except if all phases zero
                if cur_target.max() == 0:
                    semiv_loss = loss_fn(pred, cur_target)
                else:
                    semiv_loss = loss_fn(pred, cur_target/cur_target.max())
                semiv_loss = (semiv_loss * w) / torch.sum(w)
                semiv_loss = torch.sum(semiv_loss)
                loss_arr[i] = semiv_loss
            
            best_idx = loss_arr.argmin()
            best_phi = semiv_target_phases[best_idx]
            instance_loss = loss_arr[best_idx]
            loss += instance_loss
            
            pred = F.sigmoid(pred)*torch.pi
            r += r_score(pred, best_phi, amplitude)
            
        # avg loss, r over batch
        loss = loss / len(amplitude_l)
        r /= len(amplitude_l)

        return loss, r
            
    def training_step(self, batch, batch_idx):
        batch.prev_phase = torch.rand(batch.x.shape[0], device=self.device,
                                      generator=torch.Generator(device=self.device).manual_seed(42))
        with torch.no_grad():
            for _ in range(self.N_cycles - 1):
                out = self.forward(batch)
                batch.prev_phase = out
        out = self.forward(batch)
        loss, r = self.loss_and_r(batch, out)
        self.log("loss/train", loss, on_step=True, on_epoch=True, prog_bar=True, logger=self.log_to_file,
                 batch_size=self.bs)
        self.log("r/train", r, on_step=True, on_epoch=True, prog_bar=False, logger=self.log_to_file,
                 batch_size=self.bs)
    
        return loss
    
    def validation_step(self, batch, batch_idx):
        batch.prev_phase = torch.rand(batch.x.shape[0], device=self.device,
                                      generator=torch.Generator(device=self.device).manual_seed(42))
        with torch.no_grad():
            for _ in range(self.N_cycles - 1):
                out = self.forward(batch)
                batch.prev_phase = out
        out = self.forward(batch)
        loss, r = self.loss_and_r(batch, out)
        self.log("loss/val", loss, on_step=False, on_epoch=True, prog_bar=True, logger=self.log_to_file,
                 batch_size=self.bs)
        self.log("r/val", r, on_step=False, on_epoch=True, prog_bar=False, logger=self.log_to_file,
                 batch_size=self.bs)
    
    def on_train_epoch_start(self):
        for g in self.trainer.optimizers[0].param_groups:
            g['lr'] = self.lr
        for g in self.optimizers().param_groups:
            g['lr'] = self.lr
    
    def on_before_optimizer_step(self, optimizer):
        if self.log_grads:
            tb = self.logger.experiment
            for tag, value in self.named_parameters():
                if value.grad is not None and 'norm' not in tag:
                # if value.grad is not None and ('bias' not in tag and 'norm' not in tag):
                    tb.add_histogram(tag + "/grad", value.grad.cpu(), self.global_step)
