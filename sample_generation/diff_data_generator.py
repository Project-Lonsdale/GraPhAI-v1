import importlib.resources
import torch
from sample_generation.EwaldTorch import EwaldTorch
from sample_generation.StructureFactorIsoTorch import StructureFactorMBTorch, StructureFactorGTorch
from sample_generation.SymmetryTorch import SymmetryTorch

class DiffDataGeneratorTorch:
    def __init__(self, symm=None, f_library='ITvolC_6114_analytical', norm=None, canonical=False, use_gpu=False): #f_library = 'MB_ITC_H'
        # if symm is None, infer from first input
        self.device = torch.device('cuda' if torch.cuda.is_available() and use_gpu else 'cpu')
        self.use_gpu = use_gpu
        self.symmetry = SymmetryTorch(symm[0], symm[1]) if symm is not None else None
        self.norm = norm
        self.canonical = canonical
        #loading atomic form factor constants
        self.f_library_str = f_library
        with importlib.resources.path('sample_generation.form_factors', f_library) as form_factor_path:
            self.f_library = torch.load(form_factor_path, map_location=self.device).to(dtype = torch.float32)

    def generate(self, structure_bits, max_sin_theta_over_lambda):
        if self.symmetry is None:
            self.symmetry = SymmetryTorch(structure_bits[1][0], structure_bits[1][1])
        
        ewald = EwaldTorch(cellparam=structure_bits[0],
                           symmetry=self.symmetry,
                           max_sin_theta_over_lambda=max_sin_theta_over_lambda)
        self.H = ewald.H
        self.d_star = ewald.d_star
        if self.f_library_str == 'ITvolC_6114_analytical':
            self.F = StructureFactorGTorch(structure_bits,
                                             ewald,
                                             self.f_library,
                                             norm=self.norm,
                                             use_gpu=self.use_gpu).calculate()
        else:
            self.F = StructureFactorMBTorch(structure_bits,
                                         ewald,
                                         self.f_library,
                                         norm=self.norm,
                                         use_gpu=self.use_gpu).calculate()
        if self.norm is None:
            self.F = self.F / torch.max(torch.abs(self.F))
        elif self.norm == 'E':
            F000 = torch.sum(structure_bits[2][:, 0] * structure_bits[2][:, 4] * structure_bits[2][:, 5] * len(structure_bits[1][0]))
            self.F = self.F / F000
        elif self.norm == 'U':
            F000 = torch.sum(structure_bits[2][:, 0] * structure_bits[2][:, 4] * structure_bits[2][:, 5] * len(structure_bits[1][0]))
            self.F = self.F / F000
        self.phi = self.modulo(torch.angle(self.F), 2*torch.pi) #phases in range [0 ... 2pi)
        if self.canonical: #finds a translation vector t so that the phases for reflections -100, 0-10, and 001 are all 0.0
            idx100 = (self.H == torch.tensor([-1, 0, 0])).all(dim=1).nonzero(as_tuple=False).item()
            idx010 = (self.H == torch.tensor([0, -1, 0])).all(dim=1).nonzero(as_tuple=False).item()
            idx001 = (self.H == torch.tensor([0, 0, 1])).all(dim=1).nonzero(as_tuple=False).item()
            t = torch.tensor([self.phi[idx100] / (-2*torch.pi), self.phi[idx010] / (-2*torch.pi), self.phi[idx001] / (2*torch.pi)]).to(torch.float32)
            self.translate(t)
        self.Fabs = torch.abs(self.F)
    
    def modulo(self, values, mod):
        return values - mod * (values // mod)
    
    def translate(self, t):
        self.phi = self.modulo(self.phi - 2*torch.pi * torch.matmul(self.H, t), 2*torch.pi)
        self.F = torch.abs(self.F) * (torch.cos(self.phi) + torch.sin(self.phi)*1j)
        
    def trim(self, min_bound, max_bound):
        # keep reflections with min_bound[0] <= h <= max_bound[0], etc.
        mask = (self.H >= min_bound).all(dim=1) & (self.H <= max_bound).all(dim=1)
        self.H = self.H[mask]
        self.d_star = self.d_star[mask]
        self.F = self.F[mask]
        self.phi = self.phi[mask]
        self.Fabs = self.Fabs[mask]
    
    def trim_radius(self, max_radius):
        # keep reflections with sqrt(h^2 + k^2 + l^2) <= max_radius, i.e. sphere mask
        mask = torch.sqrt(torch.sum(self.H**2, dim=1)) <= max_radius
        self.H = self.H[mask]
        self.d_star = self.d_star[mask]
        self.F = self.F[mask]
        self.phi = self.phi[mask]
        self.Fabs = self.Fabs[mask]
