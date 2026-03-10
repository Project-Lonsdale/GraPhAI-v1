import torch
from torch import nn
import torch.nn.functional as F
import torch_geometric.nn as pygnn
from einops.layers.torch import Rearrange
import sys
sys.path.append("../")
from training.phase_pred_base import PhasePredictionBase, normalize

### GraPhAI-v1 architecture
### with MLP-Mixer code from PhAI: Larsen et al., Science 385(6708), 522–528 (2024)

class MLPLayer(nn.Module):
    def __init__(self, token_nr, dim, dim_exp, mix_type):
        super().__init__()

        self.act    = nn.GELU()

        self.norm1  = nn.GroupNorm(token_nr, token_nr)

        if mix_type == 'token':
            self.layer1 = nn.Conv1d(kernel_size = 1, in_channels = token_nr, out_channels = dim_exp)
            self.layer2 = nn.Conv1d(kernel_size = 1, in_channels = dim_exp, out_channels = token_nr)
        else:
            self.layer1 =  nn.Linear(dim , dim_exp)
            self.layer2 =  nn.Linear(dim_exp, dim)

        self.mix_type = mix_type

    def forward(self, x):
        identity = x

        x = self.norm1(x)

        x = self.layer1(x)
        x = self.act(x)
        x = self.layer2(x)

        x = x + identity

        return x

class GraPhAIv1(PhasePredictionBase):
    def __init__(self, hparams, log_grads=False, log_to_file=True):
        super().__init__(hparams, log_grads, log_to_file)
        
        self.lr_checked = False
        
        self.net_a = pygnn.Sequential('x, adj_t, batch', [
            (pygnn.conv.GraphConv(2, self.w_hidden), 'x, adj_t -> x'),
            (pygnn.norm.LayerNorm(self.w_hidden), 'x, batch -> x')
            ]
            )
        
        self.net_p = pygnn.Sequential('x, adj_t, batch', [
            (pygnn.conv.GraphConv(2, self.w_hidden), 'x, adj_t -> x'),
            (pygnn.norm.LayerNorm(self.w_hidden), 'x, batch -> x')
            ]
            )
        
        self.conv_layers = nn.ModuleList([self.create_conv_block(self.w_hidden) for _ in range(self.N_GNN)])
        
        self.net_projection_layer = nn.Sequential(
            Rearrange('x y z b c  -> b c (x y z)'),
            nn.Linear(self.hkl[0]*self.hkl[1]*self.hkl[2], self.mixer_hidden),
        )

        self.net_mixer_layers = nn.Sequential(
            *[nn.Sequential(
                MLPLayer(self.w_hidden, self.mixer_hidden, self.token_hidden, 'token'),
                MLPLayer(self.w_hidden, self.mixer_hidden, self.channel_hidden, 'channel'),
            ) for _ in range(self.N_MLP)],
            nn.LayerNorm(self.mixer_hidden),
        )

        self.net_output = nn.Sequential(
            Rearrange('b t x -> b x t'),
            nn.AdaptiveAvgPool1d(1),
            Rearrange('b x 1 -> b x'),

            nn.Linear(self.mixer_hidden, self.N),
        )
        
        self.act = F.gelu
    
    def create_conv_block(self, w, w_in=None):
        return nn.ModuleDict({
                'conv': pygnn.conv.GraphConv(w_in if w_in is not None else w, w),
                'norm': pygnn.norm.LayerNorm(w)
            })
    
    def forward(self, data):
        # reset learning rate if restarting from checkpoint
        if not self.lr_checked:
            for g in self.trainer.optimizers[0].param_groups:
                g['lr'] = self.lr
            for g in self.optimizers().param_groups:
                g['lr'] = self.lr
            self.lr_checked = True
        
        x, prev_phase, batch, adj_t, pos = data.x, data.prev_phase, data.batch, data.adj_t, data.pos
        
        # rescale features to [0; 1]
        if hasattr(data, 'norm') and data.norm is not None:
            x[:,1:] = normalize(x[:,1:])
        else:
            x = normalize(x)
            
        prev_phase = normalize(prev_phase)
        prev_phase = torch.cat((prev_phase.unsqueeze(-1),
                                x[:,1].unsqueeze(-1)), dim=1) # add d* to phase
        
        # input blocks
        a = self.net_a(x, adj_t, batch)
        p = self.net_p(prev_phase, adj_t, batch)
        x = a + p
        
        # GCN blocks
        x_skip = x
        for i, l in enumerate(self.conv_layers):
            x = l['conv'](x, adj_t)
            x = l['norm'](x)
            x = self.act(x)
            if i % 2 == 1:
                x = x + x_skip
                x_skip = x
        
        # get indices for all reflections in batch
        pos_batch = torch.cat((pos.T, batch.unsqueeze(-1).T))
        # make h, k indices nonnegative
        pos_batch[0] += self.max_index
        if self.spacegroup == 'P-1':
            pos_batch[1] += self.max_index
        
        # place node embeddings in tensor (h, k, l, B, C)
        x = torch.sparse_coo_tensor(pos_batch, x, (*self.hkl, self.bs, self.w_hidden)).to_dense()
        
        # projection, MLP-Mixer blocks, projection back
        x = self.net_projection_layer(x)
        x = self.net_mixer_layers(x)
        x = self.net_output(x)
        
        x = torch.flatten(x) # 1D tensor of size B*N, i.e. PyG batch
        
        # for inference with different batch size
        if self.bs != self.H_batch.T[3].max() + 1:
            self.H_batch = self.H_batch.T[:,self.H_batch.T[3] < self.bs].T
        
        # find all rows in H_batch that appear in pos_batch
        # i.e. all nodes that belong to input minimal graphs
        self.H_batch = self.H_batch.to(self.device) # device is not set during init
        _, idx, counts = torch.cat([pos_batch.T, self.H_batch], dim=0).unique(
                                        dim=0, return_inverse=True, return_counts=True)
        mask = torch.isin(idx, torch.where(counts.gt(1))[0])[len(pos_batch.T):]
        
        return x[mask]