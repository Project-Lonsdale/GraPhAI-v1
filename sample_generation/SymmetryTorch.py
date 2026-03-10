import torch

class SymmetryTorch:
    def __init__(self, symm_R, symm_t):
        self.symm_R = symm_R
        self.symm_t = symm_t
        self.device = symm_R.device
        self.centrosymm = self.is_centrosymm()
        self.multiplicator = 1
        if self.centrosymm:
            self.get_reduced_symmetry_operators()
        else:
            self.symm_R_reduced = self.symm_R.detach().clone().to(torch.float32)
            self.symm_t_reduced = symm_t.detach().clone().to(torch.float32)
        self.len_symm_op_reduced = len(self.symm_R_reduced)
        self.centered = self.is_centered()
        if self.centered:
            self.centering_vectors = self.get_centering_vectors()
        self.get_Laue_operators()
        if len(self.symm_R_Laue) == 1: #generalize this!
            self.Laue_class = '-1'
            self.Laue_class_int = 0
        elif len(self.symm_R_Laue) == 2:
            self.Laue_class = '2/m'
            self.Laue_class_int = 1
    
    @staticmethod
    def modulo(values, mod):
        return values - mod * (values // mod)
    
    def is_centrosymm(self):
        for i in range(len(self.symm_R)):
            if torch.equal(self.symm_R[i], -1*torch.eye(3, device=self.device)) and torch.sum(self.symm_t[i])==0:
                return True
        return False
        
    def is_centered(self):
        for i in range(len(self.symm_R)):
            if torch.equal(self.symm_R[i], torch.eye(3, device=self.device)) and torch.sum(self.symm_t[i]) != 0:
                return True
        return False

    def get_centering_vectors(self):
        centering = torch.tensor([])
        for i in range(len(self.symm_R)):
            if torch.equal(self.symm_R[i], torch.eye(3, device=self.device)) and torch.sum(self.symm_t[i]) != 0:
                centering = torch.cat((centering, self.symm_t[i]))
        return centering.reshape(int(len(centering)/3), 3) 

    def omit_inversion_induced_operators(self):
        unique_R = torch.eye(3, device=self.device).unsqueeze(0)
        unique_t = torch.zeros(3, device=self.device).unsqueeze(0)
        for i in range(len(self.symm_R)):
            already_listed = False
            for j in range(len(unique_R)):
                if torch.equal(self.symm_R[i], unique_R[j]) and torch.equal(self.symm_t[i], unique_t[j]):
                    already_listed = True
                    continue
                if torch.equal(torch.matmul(self.symm_R[i], -1.*torch.eye(3, device=self.device)), unique_R[j]) and torch.equal(self.symm_t[i], unique_t[j]):
                    already_listed = True
                    break
            if already_listed == False:
                unique_R = torch.cat((unique_R, self.symm_R[i].unsqueeze(0)), dim=0)
                unique_t = torch.cat((unique_t, self.symm_t[i].unsqueeze(0)), dim=0)
        return unique_R, unique_t 
        
    def get_reduced_symmetry_operators(self):
        symm_R, symm_t = self.omit_inversion_induced_operators()
        self.symm_R_reduced = symm_R.to(torch.float32)
        self.symm_t_reduced = symm_t.to(torch.float32)
        self.multiplicator = 2*self.multiplicator
        
    def get_Laue_operators(self):
        #omit centering-induced operators
        if self.centered:
            uniqueR = torch.eye(3, device=self.device).unsqueeze(0)
            uniqueT = torch.zeros(3, device=self.device).unsqueeze(0)
            for i in range(len(self.symm_R)):
                if torch.equal(self.symm_R[i], torch.eye(3, device=self.device)) and torch.equal(self.symm_t[i], torch.zeros(3, device=self.device)):
                    continue
                already_listed = False
                for j in range(len(uniqueR)):
                    if torch.equal(self.symm_R[i], uniqueR[j]) and not torch.equal(self.symm_t[i], uniqueT[j]):
                        for k in range(len(self.centering_vectors)):
                            diff = self.symm_t[i] - self.centering_vectors[k]
                            diff[0] = self.modulo(diff[0], 1)
                            diff[1] = self.modulo(diff[1], 1)
                            diff[2] = self.modulo(diff[2], 1)
                            if torch.equal(diff, uniqueT[j]):
                                already_listed = True
                                break
                        if already_listed == True:
                            break
                if already_listed == False:
                    uniqueR = torch.cat((uniqueR, self.symm_R[i].unsqueeze(0)), axis=0)
                    uniqueT = torch.cat((uniqueT, self.symm_t[i].unsqueeze(0)), axis=0)
            symm_R_Laue = uniqueR.detach().clone()
            symm_t_Laue = uniqueT.detach().clone()
        else:
            symm_R_Laue = self.symm_R
            symm_t_Laue = self.symm_t

        #omit inversion-induced operators
        if self.centrosymm:
            uniqueR = torch.eye(3, device=self.device).unsqueeze(0)
            uniqueT = torch.zeros(3, device=self.device).unsqueeze(0)
            for i in range(len(symm_R_Laue)):
                already_listed = False
                for j in range(len(uniqueR)):
                    if torch.equal(symm_R_Laue[i], uniqueR[j]) and torch.equal(symm_t_Laue[i], uniqueT[j]):
                        already_listed = True
                        continue
                    if torch.equal(torch.matmul(symm_R_Laue[i], (-1*torch.eye(3, device=self.device))), uniqueR[j]):
                        if torch.equal(symm_t_Laue[i], uniqueT[j]):
                            already_listed = True
                            continue
                        if self.centered:
                            if torch.equal(symm_t_Laue[i], uniqueT[j]):
                                already_listed = True
                                continue
                            for k in range(len(self.centering_vectors)):
                                transl = self.centering_vectors[k] + symm_t_Laue[i]
                                transl[0] = self.modulo([transl[0]], 1)
                                transl[1] = self.modulo([transl[1]], 1)
                                transl[2] = self.modulo([transl[2]], 1)
                                if torch.equal(transl, uniqueT[j]):
                                    already_listed = True
                                    break
                if already_listed == False:
                    uniqueR = torch.cat((uniqueR, symm_R_Laue[i].unsqueeze(0)), axis=0)
                    uniqueT = torch.cat((uniqueT, symm_t_Laue[i].unsqueeze(0)), axis=0)
            symm_R_Laue = uniqueR.detach().clone()
            symm_t_Laue = uniqueT.detach().clone() 
        
        #add: deduce the Laue class from symm_R_Laue and symm_t_Laue
        self.symm_R_Laue = symm_R_Laue
        self.symm_t_Laue = symm_t_Laue