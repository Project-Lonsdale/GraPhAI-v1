import torch

class StructureFactorMBTorch:
    def __init__(self, structure_bits, ewald, f_library, f_source_rad=0, norm=None, use_gpu=False): #f_source_rad=1 for electrons
        
        self.device = torch.device('cuda' if torch.cuda.is_available() and use_gpu else 'cpu')
        
        self.f_library = f_library
        self.a0 = 0.529177210544
        self.norm = norm
        
        #structure               
        self.Z = structure_bits[2][:, 0].to(device=self.device, dtype=torch.int32)
        self.lenZ = len(self.Z)
        self.asymmetric_unit = torch.zeros(self.lenZ, 5).to(device=self.device)
        self.asymmetric_unit[:,0] = structure_bits[2][:, 5]*structure_bits[2][:, 4]
        self.asymmetric_unit[:,1:4] = structure_bits[2][:, 1:4]
        self.asymmetric_unit[:,4] = structure_bits[2][:, 15] 
        
        #reflections
        self.lenH = ewald.H.shape[0]
        self.H = ewald.H.reshape((self.lenH, 1, 3)).to(device=self.device)
        self.q = (ewald.d_star / 2).to(device=self.device)
        
        #radiation type
        self.f_source_rad = f_source_rad

        #assigning symmetry
        self.symmetry = ewald.symmetry
        self.lenR = ewald.symmetry.len_symm_op_reduced
            
        #symmetrize H
        self.H_s = torch.matmul(self.H[:, None, :, :], self.symmetry.symm_R_reduced[None, :, :, :])
        self.HT_s = torch.matmul(self.H[:, None, :, :], self.symmetry.symm_t_reduced.unsqueeze(2)[None, :, :, :])
        self.HT_s = torch.tile(torch.unsqueeze(self.HT_s, axis=1), (1, self.lenZ, 1, 1, 1)).reshape(self.lenH, self.lenZ, self.lenR, 1)
        
        if self.norm == 'U': #unitary structure factors (U)
            self.f0 = self.Z.unsqueeze(1).repeat(1, self.lenH)
        else: #standard and normalized structure factors (F and E)
            self.get_f0()

    def get_f0(self):
        ss = torch.tile(torch.square(self.q), (1, self.lenZ)).reshape(self.lenZ, self.lenH).T
        alpha = torch.tile(self.f_library[self.Z, 0], (self.lenH, 1)).reshape(self.lenH, self.lenZ)
        c = torch.tile(self.f_library[self.Z, 1:int((self.f_library.shape[1]-1)/2)+1], (self.lenH, 1)).reshape(self.lenH, self.lenZ, int((self.f_library.shape[1]-1)/2))
        d = torch.tile(self.f_library[self.Z, int((self.f_library.shape[1]-1)/2)+1:], (self.lenH, 1)).reshape(self.lenH, self.lenZ, int((self.f_library.shape[1]-1)/2))
        f0 = torch.tile(self.Z, (self.lenH, 1))
        if self.f_source_rad == 0: #X-rays
            f0 = torch.subtract(f0, 8*torch.pi**2*self.a0*ss*(alpha + torch.sum(c * torch.exp(-d*torch.repeat_interleave(torch.square(self.q), self.lenZ * int((self.f_library.shape[1]-1)/2)).reshape(self.lenH, self.lenZ, int((self.f_library.shape[1]-1)/2))), axis=2)))
        elif self.f_source_rad == 1: #electrons
            #NB! Recheck this!!!! Is it correct?
            f0 = alpha + torch.sum(c * torch.exp(-d*torch.repeat_interleave(torch.square(self.q), self.lenZ * int((self.f_library.shape[1]-1)/2)).reshape(self.lenH, self.lenZ, int((self.f_library.shape[1]-1)/2))), axis=2)
        self.f0 = f0.T
    
    def calculate(self):            
        #occupancy factor ai
        n = torch.tile(self.asymmetric_unit[:,0], (self.H.shape[0], 1)).T

        #coordinates
        X_tmp = self.asymmetric_unit[:,1:4].reshape(self.lenZ, 3, 1)
        X = torch.tile(torch.unsqueeze(X_tmp, axis=1), (1, self.lenR, 1, 1))
        H_s_X = torch.matmul(self.H_s[:, None, :, :, :], X[None, :, :, :, :]).reshape(self.lenH, self.lenZ, self.lenR, 1)

        costerm = torch.cos(2*torch.pi*torch.add(H_s_X, self.HT_s))
        if self.norm is None:
            #displacement
            U_H_s = torch.exp(-8*torch.pi**2*torch.square(self.q).view(-1, 1) * self.asymmetric_unit[:,4].view(1, -1))
            U_H_s = U_H_s.unsqueeze(-1).repeat(1, 1, self.lenR).unsqueeze(-1)
            costerm = torch.multiply(U_H_s[:, :, :, :], costerm[:, :, :, :])

        n_f0 = torch.multiply(n, self.f0).T
        n_f0 = torch.tile(torch.unsqueeze(n_f0, axis=2), (1, 1, self.lenR))
        n_f0 = n_f0.reshape(self.lenH, self.lenZ, self.lenR, 1)
        
        A_tmp = torch.multiply(n_f0[:, :, :, :], costerm[:, :, :, :])
        A_tmp = torch.sum(A_tmp, axis=2)
        A_tmp = torch.sum(A_tmp, axis=1)
        if not self.symmetry.centrosymm:
            sinterm = torch.sin(2*torch.pi*torch.add(H_s_X, self.HT_s))
            if self.norm is None:
                sinterm = torch.multiply(U_H_s[:, :, :, :], sinterm[:, :, :, :])
            B_tmp = torch.multiply(n_f0[:, :, :, :], sinterm[:, :, :, :])
            B_tmp = torch.sum(B_tmp, axis=2)
            B_tmp = torch.sum(B_tmp, axis=1)
            return torch.complex(A_tmp, B_tmp).reshape(self.lenH)
        else:
            return torch.complex(self.symmetry.multiplicator*A_tmp, torch.zeros(A_tmp.shape, dtype=A_tmp.dtype, device=self.device)).reshape(self.lenH)
        
        
class StructureFactorGTorch:
    def __init__(self, structure_bits, ewald, f_library, f_source_rad=0, norm=None, use_gpu=False): #f_source_rad=1 for electrons (not implemented for form factors G)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() and use_gpu else 'cpu')
        
        self.f_library = f_library
        self.norm = norm
        
        #structure               
        self.Z = structure_bits[2][:, 0].to(device=self.device, dtype=torch.int32)
        self.lenZ = len(self.Z)
        self.asymmetric_unit = torch.zeros(self.lenZ, 5).to(device=self.device)
        self.asymmetric_unit[:,0] = structure_bits[2][:, 5]*structure_bits[2][:, 4]
        self.asymmetric_unit[:,1:4] = structure_bits[2][:, 1:4]
        self.asymmetric_unit[:,4] = structure_bits[2][:, 15] 
        
        #reflections
        self.lenH = ewald.H.shape[0]
        self.H = ewald.H.reshape((self.lenH, 1, 3)).to(device=self.device)
        self.q = (ewald.d_star / 2).to(device=self.device)
        
        #radiation type
        #self.f_source_rad = f_source_rad

        #assigning symmetry
        self.symmetry = ewald.symmetry
        self.lenR = ewald.symmetry.len_symm_op_reduced
            
        #symmetrize H
        self.H_s = torch.matmul(self.H[:, None, :, :], self.symmetry.symm_R_reduced[None, :, :, :])
        self.HT_s = torch.matmul(self.H[:, None, :, :], self.symmetry.symm_t_reduced.unsqueeze(2)[None, :, :, :])
        self.HT_s = torch.tile(torch.unsqueeze(self.HT_s, axis=1), (1, self.lenZ, 1, 1, 1)).reshape(self.lenH, self.lenZ, self.lenR, 1)
        
        if self.norm == 'U': #unitary structure factors (U)
            self.f0 = self.Z.unsqueeze(1).repeat(1, self.lenH)
        else: #standard and normalized structure factors (F and E)
            self.get_f0()

    def get_f0(self):
        ss = torch.square(self.q)[None, None, :]
        const_a = self.f_library[self.Z][:, [0, 2, 4, 6]][:, :, None] 
        const_b = self.f_library[self.Z][:, [1, 3, 5, 7]][:, :, None] 
        const_c = self.f_library[self.Z][:, 8][:, None]
        self.f0 = ((const_a * torch.exp(-const_b * ss)).sum(dim=1) + const_c)
    
    def calculate(self):            
        #occupancy factor ai
        n = torch.tile(self.asymmetric_unit[:,0], (self.H.shape[0], 1)).T

        #coordinates
        X_tmp = self.asymmetric_unit[:,1:4].reshape(self.lenZ, 3, 1)
        X = torch.tile(torch.unsqueeze(X_tmp, axis=1), (1, self.lenR, 1, 1))
        H_s_X = torch.matmul(self.H_s[:, None, :, :, :], X[None, :, :, :, :]).reshape(self.lenH, self.lenZ, self.lenR, 1)

        costerm = torch.cos(2*torch.pi*torch.add(H_s_X, self.HT_s))
        if self.norm is None:
            #displacement
            U_H_s = torch.exp(-8*torch.pi**2*torch.square(self.q).view(-1, 1) * self.asymmetric_unit[:,4].view(1, -1))
            U_H_s = U_H_s.unsqueeze(-1).repeat(1, 1, self.lenR).unsqueeze(-1)
            costerm = torch.multiply(U_H_s[:, :, :, :], costerm[:, :, :, :])

        n_f0 = torch.multiply(n, self.f0).T
        n_f0 = torch.tile(torch.unsqueeze(n_f0, axis=2), (1, 1, self.lenR))
        n_f0 = n_f0.reshape(self.lenH, self.lenZ, self.lenR, 1)
        
        A_tmp = torch.multiply(n_f0[:, :, :, :], costerm[:, :, :, :])
        A_tmp = torch.sum(A_tmp, axis=2)
        A_tmp = torch.sum(A_tmp, axis=1)
        if not self.symmetry.centrosymm:
            sinterm = torch.sin(2*torch.pi*torch.add(H_s_X, self.HT_s))
            if self.norm is None:
                sinterm = torch.multiply(U_H_s[:, :, :, :], sinterm[:, :, :, :])
            B_tmp = torch.multiply(n_f0[:, :, :, :], sinterm[:, :, :, :])
            B_tmp = torch.sum(B_tmp, axis=2)
            B_tmp = torch.sum(B_tmp, axis=1)
            return torch.complex(A_tmp, B_tmp).reshape(self.lenH)
        else:
            return torch.complex(self.symmetry.multiplicator*A_tmp, torch.zeros(A_tmp.shape, dtype=A_tmp.dtype, device=self.device)).reshape(self.lenH)
        