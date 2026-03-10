import importlib.resources
import numpy as np
from sample_generation.diff_data_generator import DiffDataGeneratorTorch
from sample_generation.EwaldTorch import EwaldTorch
from sample_generation.SymmetryTorch import SymmetryTorch
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_torch_sparse_tensor, dense_to_sparse, to_dense_adj

class GraphGenerator:
    def __init__(self, edge_architecture='lattice', max_index=None, max_radius=None, max_d_star=None,
                 use_gpu=False, norm=None, add_000=False, complete=False):
        self.device = torch.device('cuda' if torch.cuda.is_available() and use_gpu else 'cpu')
        self.use_gpu = use_gpu
        self.norm = norm
        self.complete = complete
        self.max_index = max_index
        if max_index is not None:
            self.hkl_lower = torch.tensor([-max_index, -max_index, 0], device=self.device)
            self.hkl_upper = torch.tensor([max_index, max_index, max_index], device=self.device)
        self.max_radius = max_radius
        self.max_d_star = max_d_star
        self.diff_data = DiffDataGeneratorTorch(norm=self.norm, use_gpu=self.use_gpu)
        
        #gathering info for graphs
        self.shape = [(21,21,11), (31,31,16), (41,41,21)]
        self.H = []
        self.edge_index = []
        self.input_idx = []
        self.relevant_indices = []
        self.adj_matrix = []

        for i, shape in enumerate(self.shape):
            shape_str = str(shape).replace('(', '').replace(')', '').replace(',', '_').replace(' ', '')
            with importlib.resources.path('sample_generation.graph_maps', f'latt_{shape_str}_H_{edge_architecture}') as data_path:
                self.H.append(torch.load(data_path, map_location=self.device))
            with importlib.resources.path('sample_generation.graph_maps', f'latt_{shape_str}_edge_idx_{edge_architecture}') as data_path:
                self.edge_index.append(torch.load(data_path, map_location=self.device))
            with importlib.resources.path('sample_generation.graph_maps', f'latt_{shape_str}_input_idx') as data_path:
                self.input_idx.append(torch.load(data_path, map_location=self.device))
            with importlib.resources.path('sample_generation.graph_maps', f'latt_{shape_str}_relevant_indices') as data_path:
                self.relevant_indices.append(torch.load(data_path, map_location=self.device))
            self.adj_matrix.append(to_dense_adj(self.edge_index[i].t())) #convert edge_index to adj_matrix (same info, different representation)

    def generate(self, structure_bits, max_sin_theta_over_lambda=0.5, Fabs_in=None, H_in=None):
        structure_in = False
        
        #calculating diffraction data
        if len(structure_bits) == 3: # structure given
            structure_in = True
            self.diff_data.generate(structure_bits, max_sin_theta_over_lambda)
            
            if self.max_index is not None:
                self.diff_data.trim(self.hkl_lower, self.hkl_upper)
            if self.max_radius is not None:
                self.diff_data.trim_radius(self.max_radius)
            
            Fabs_in = self.diff_data.Fabs
            d_star_in = self.diff_data.d_star
            H_in = self.diff_data.H
        elif len(structure_bits) == 1: # cellparam given
            cellparam = structure_bits[0].to(self.device)
            assert Fabs_in is not None
            assert H_in is not None
            
            # calculate U matrix
            rad = torch.pi/180
            cosgast = (torch.cos(cellparam[3]*rad)*torch.cos(cellparam[4]*rad) - torch.cos(cellparam[5]*rad)) / (torch.sin(cellparam[3]*rad)*torch.sin(cellparam[4]*rad))
            singast = torch.sqrt(1 - (cosgast)**2)
            U_matrix = torch.zeros((3, 3), device=self.device)
            U_matrix[0, 0] = 1 / (cellparam[0] * torch.sin(cellparam[4]*rad) * singast)
            U_matrix[0, 1] = cosgast / (singast * cellparam[1] * torch.sin(cellparam[3]*rad))
            U_matrix[0, 2] = ((-cosgast * torch.cos(cellparam[3]*rad)) / (singast*cellparam[2]*torch.sin(cellparam[3]*rad))) - (torch.cos(cellparam[4]*rad)/(cellparam[2] * singast * torch.sin(cellparam[4]*rad)))
            U_matrix[1, 1] = 1 / (cellparam[1] * torch.sin(cellparam[3]*rad))
            U_matrix[1, 2] = -torch.cos(cellparam[3]*rad) / (cellparam[2] * torch.sin(cellparam[3]*rad))
            U_matrix[2, 2] = 1 / cellparam[2]
            
            # calculate d_star
            UH = torch.matmul(U_matrix, H_in.T).T
            d_star_in = torch.linalg.norm(UH, dim=1)
            
            # trim to max index and max radius
            if self.max_index is not None:
                mask1 = (H_in >= self.hkl_lower).all(dim=1) & (H_in <= self.hkl_upper).all(dim=1)
                Fabs_in = Fabs_in[mask1]
                H_in = H_in[mask1]
                d_star_in = d_star_in[mask1]
            if self.max_radius is not None:
                mask2 = torch.sqrt(torch.sum(H_in**2, dim=1)) <= self.max_radius
                Fabs_in = Fabs_in[mask2]
                H_in = H_in[mask2]
                d_star_in = d_star_in[mask2]
            if self.max_d_star is not None:
                mask3 = d_star_in <= self.max_d_star
                Fabs_in = Fabs_in[mask3]
                H_in = H_in[mask3]
                d_star_in = d_star_in[mask3]
            
            # complete max observed resolution sphere
            if self.complete:
                sin_theta_over_lambda_obs = d_star_in.max() / 2
                ew = EwaldTorch(cellparam=cellparam,
                                   symmetry=SymmetryTorch(torch.eye(3).unsqueeze(0), torch.zeros((1,3))),
                                   max_sin_theta_over_lambda=sin_theta_over_lambda_obs)
                nonobs = ~(H_in == ew.H.unsqueeze(1)).all(-1).any(-1) # rows in ew.H not present in H_in
                H_in = torch.cat((H_in, ew.H[nonobs]))
                d_star_in = torch.cat((d_star_in, ew.d_star[nonobs]))
                Fabs_in = torch.cat((Fabs_in, torch.ones(nonobs.sum(), device=self.device)*1e-8)) # add near-zeros for non-observed amplitudes
            
        else:
            raise ValueError
        
        #selecting shape
        max_H_idx = torch.max(torch.abs(H_in))
        if max_H_idx <= 10:
            shape_idx = 0
        elif max_H_idx <= 15:
            shape_idx = 1
        elif max_H_idx <= 20:
            shape_idx = 2
        else:
            mask = (torch.abs(H_in) <= 20).all(dim=1)
            Fabs_in = Fabs_in[mask]
            H_in = H_in[mask]
            d_star_in = d_star_in[mask]
            shape_idx = 2

        #mapping data from 1D to 3D
        idx_3D = torch.add(H_in.int(),
                           torch.tensor([int((self.shape[shape_idx][0]-1)/2), int((self.shape[shape_idx][1]-1)/2), 0], device=self.device))
        sample_tensor = torch.zeros((3, *self.shape[shape_idx]), dtype=torch.float, device=self.device)
        sample_tensor[0][idx_3D[:, 0], idx_3D[:, 1], idx_3D[:, 2]] = Fabs_in
        sample_tensor[1][idx_3D[:, 0], idx_3D[:, 1], idx_3D[:, 2]] = d_star_in
        if structure_in:
            sample_tensor[2][idx_3D[:, 0], idx_3D[:, 1], idx_3D[:, 2]] = self.diff_data.phi
                
        #mapping back to 1D
        Fabs = sample_tensor[0].reshape(np.prod(self.shape[shape_idx])) #linearized 3D array of amplitudes
        if structure_in:
            phase = sample_tensor[2].reshape(np.prod(self.shape[shape_idx])) #linearized 3D array of phases
        d_star = sample_tensor[1].reshape(np.prod(self.shape[shape_idx])) #linearized 3D array of d*, i.e d_star = 1/d = |g|

        #components for global graph
        X = torch.cat((Fabs[self.relevant_indices[shape_idx]][self.input_idx[shape_idx]], d_star[self.relevant_indices[shape_idx]][self.input_idx[shape_idx]])).reshape((2, len(d_star[self.relevant_indices[shape_idx]][self.input_idx[shape_idx]]))).T
        if structure_in:
            Y = phase[self.relevant_indices[shape_idx]][self.input_idx[shape_idx]]
        
        #creating minimal graph
        #data is a global graph, e.g. with ~41 x 41 x 21 nodes, it contains .x (amplitude and d* of each node), .y (phases, i.e. targets), adj_t
        minimal_node_idx = torch.nonzero(X[:, 0], as_tuple = False) #return node indices where amplitudes > 0
        if structure_in:
            minimal_y = Y[minimal_node_idx.reshape(minimal_node_idx.shape[0])] #return y where amplitudes > 0
        else:
            minimal_y = None
        minimal_x = X[minimal_node_idx.reshape(minimal_node_idx.shape[0])] #return x where amplitudes > 0
        minimal_H = self.H[shape_idx][minimal_node_idx.reshape(minimal_node_idx.shape[0])] #return H where amplitudes > 0
        minimal_adj = self.adj_matrix[shape_idx].squeeze()[:,minimal_node_idx.squeeze()][minimal_node_idx.squeeze(),:] #global adj matrix to minimal adj matrix
        minimal_adj = to_torch_sparse_tensor(*dense_to_sparse(minimal_adj), layout=torch.sparse_csr) #compress the minimal_adj matrix
        data = Data(x=minimal_x, y=minimal_y, pos=minimal_H, adj_t=minimal_adj, norm=self.norm) #return a new graph object
        
        return data
    