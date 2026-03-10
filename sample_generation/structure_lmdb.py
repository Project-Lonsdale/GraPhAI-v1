import torch
import lmdb
import os

def int_to_bytes(x):
    return x.to_bytes((x.bit_length() + 7) // 8, 'big')
    
def int_from_bytes(xbytes):
    return int.from_bytes(xbytes, 'big')

class StructureLMDB:
    def __init__(self, path, create=False, readonly=True, SG='P-1', use_gpu=False):
        if not create and not os.path.exists(path):
            raise ValueError(f"no such database: {path}")
        
        if create and os.path.exists(path):
            raise ValueError(f"database {path} already exists")
        
        self.path = path
        if readonly:
            self.env = lmdb.Environment(path, map_size=int(1e12), # 1 TB
                                        create=create, readahead=False, max_readers=256,
                                        readonly=True, lock=False, meminit=False)
        else:
            self.env = lmdb.Environment(path, map_size=int(1e12), # 1 TB
                                        create=create, readahead=False, max_readers=256)
        self.size = self.env.stat()['entries']
        self.read_txn = self.env.begin(write=False) # one reader per instance
        self.device = torch.device('cuda' if torch.cuda.is_available() and use_gpu else 'cpu')
        
        if SG == 'P1':
            symm_R = torch.tensor([torch.eye(3)], device=self.device)
            symm_t = torch.zeros((1, 3), device=self.device)
        elif SG == 'P-1':
            symm_R = torch.stack([torch.eye(3), -1*torch.eye(3)]).to(self.device)
            symm_t = torch.zeros((2, 3), device=self.device)
        elif SG == 'P21/c':
            symm_R = torch.stack([torch.eye(3), -1*torch.eye(3),
                                   torch.tensor([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]),
                                   -1*torch.tensor([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])]).to(self.device)
            symm_t = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 0.5, 0.5], [0, 0.5, 0.5]], device=self.device)
        else:
            raise ValueError(f"SG {SG} not supported")
            
        self.symm = [symm_R, symm_t]
    
    def get_structure(self, idx):
        buf = self.read_txn.get(int_to_bytes(idx+1))
            
        if buf is None:
            raise KeyError(f"index {idx} not found in database")
        
        str_array = torch.frombuffer(buf, dtype=torch.float32).reshape(-1, 6).to(self.device)
        
        cellparam = str_array[0,:]
        asymm_unit = torch.zeros((str_array.shape[0]-1, 16), dtype=torch.float32, device=self.device)
        asymm_unit[:,0:4] = str_array[1:,0:4] # Z, x, y, z
        asymm_unit[:,4] = torch.ones(str_array.shape[0]-1, device=self.device) # occ = 1
        asymm_unit[:,5] = str_array[1:,4] # site_symm_mult_multiplier
        asymm_unit[:,15] = str_array[1:,5] # Uisoeq
        
        structure_bits = [cellparam, self.symm, asymm_unit]
        
        return structure_bits
    
    def append_structure(self, structure):
        if not (structure[1][0] == self.symm[0]).all() or not (structure[1][1] == self.symm[1]).all():
            raise ValueError("structure symmetry does not match database SG")
        
        asymm_unit = structure[2]
        
        str_array = torch.zeros((len(asymm_unit)+1, 6), dtype=torch.float32)
        str_array[0,:] = structure[0] # cellparam
        str_array[1:,0:4] = asymm_unit[:,0:4] # Z, x, y, z
        str_array[1:,4] =  asymm_unit[:,5] # site_symm_mult_multiplier
        str_array[1:,5] = asymm_unit[:,15] # Uisoeq
        
        with self.env.begin(write=True) as txn:
            res = txn.put(int_to_bytes(self.size+1), str_array.numpy().tobytes(), overwrite=False)
            if not res:
                raise RuntimeError("put unsuccessful")
            self.size += 1
    
    def append_multi(self, strs):
        i_cur = self.size
        kv_pairs = []
        for structure in strs:
            if not (structure[1][0] == self.symm[0]).all() or not (structure[1][1] == self.symm[1]).all():
                raise ValueError("structure symmetry does not match database SG")
            
            asymm_unit = structure[2]
            
            str_array = torch.zeros((len(asymm_unit)+1, 6), dtype=torch.float32)
            str_array[0,:] = structure[0] # cellparam
            str_array[1:,0:4] = asymm_unit[:,0:4] # Z, x, y, z
            str_array[1:,4] =  asymm_unit[:,5] # site_symm_mult_multiplier
            str_array[1:,5] = asymm_unit[:,15] # Uisoeq
            
            kv_pairs.append((int_to_bytes(i_cur+1), str_array.numpy().tobytes()))
            i_cur += 1
        
        with self.env.begin(write=True) as txn:
            res = txn.cursor().putmulti(kv_pairs, overwrite=False)
            if not res or res[0] != res[1]:
                raise RuntimeError("putmulti unsuccessful")
            self.size += len(kv_pairs)