import sys
sys.path.append('../')
import numpy as np
from sample_generation.SymmetryTorch import SymmetryTorch
import torch
from tqdm import tqdm
import fortranformat as ff

class Structure:
    def __init__(self, CIF_path):
        self.log = []
        
        CIF_data = ReadCIF(CIF_path)
        self.log.append('Read structure: ' + CIF_path)
        CIF_data = CIF_data.cellparam()
        CIF_data = CIF_data.asymmetric_unit()
        
        #cellparam
        self.cellparam = np.array(CIF_data.cellparam[0]) #data block 0
        self.L_matrix = self.cellparam_to_L_matrix(self.cellparam)
        self.U_matrix = self.U_matrix_from_L_matrix(self.L_matrix)
        self.recip = self.recip_cellparam(self.cellparam)
        
        #SG symmetry
        self.symm_R = CIF_data.symmetry[0][0] #data block 0
        self.symm_t = CIF_data.symmetry[0][1] #data block 0
        self.symmetry = SymmetryTorch(torch.from_numpy(self.symm_R).to(dtype=torch.float32), torch.from_numpy(self.symm_t))
        
        self.inversion_centers = self.get_inversion_centers()
        
        #asymm unit
        num_of_atoms = len(CIF_data.atom_sites[0]) #data block 0
        self.Z = np.zeros(num_of_atoms, dtype=np.int32)
        self.label = ['' for i in range(num_of_atoms)]
        self.X = np.zeros((num_of_atoms, 3), dtype=np.float32)
        self.occ = np.zeros(num_of_atoms, dtype=np.single)
        self.site_symm_mult_multiplier = np.zeros(num_of_atoms, dtype=np.single)
        #self.U = np.zeros((num_of_atoms, 3, 3), dtype=np.single)
        self.beta = np.zeros((num_of_atoms, 3, 3), dtype=np.single)
        self.Uisoeq = np.zeros(num_of_atoms, dtype=np.single)
        for i in range(num_of_atoms):
            self.Z[i] = CIF_data.atom_sites[0][i].Z #data block 0
            self.X[i] = CIF_data.atom_sites[0][i].X #data block 0
            self.occ[i] = CIF_data.atom_sites[0][i].occ #data block 0
            self.site_symm_mult_multiplier[i] = CIF_data.atom_sites[0][i].site_symm_mult_multiplier #data block 0
            self.beta[i] = self.U_matrix_to_beta_matrix(CIF_data.atom_sites[0][i].U) #data block 0
            self.Uisoeq[i] = CIF_data.atom_sites[0][i].Uisoeq #data block 0
            self.label[i] = CIF_data.atom_sites[0][i].label #data block 0

        self.F000 = np.sum(self.Z * self.occ * self.site_symm_mult_multiplier * len(self.symm_R))
        
        
        for i in range(len(self.beta)):
            if np.all(np.isclose(self.beta[i], 0)):
                self.beta[i] = self.U_matrix_to_beta_matrix(self.Ueq_to_U_matrix(self.Uisoeq[i]))
        
        self.V = self.volume(self.L_matrix)
        
        sg_string, sg_num = self.sg14()
        if sg_string != None:
            self.transform_sg14(sg_num, sg_string)
            
        self.to_p1()
        
    def structure_bits(self, device=torch.device('cpu')):
        matrix = np.zeros((len(self.Z), 16))
        matrix[:, 0] = self.Z
        matrix[:, 1:4] = self.X
        matrix[:, 4] = self.occ
        matrix[:, 5] = self.site_symm_mult_multiplier
        matrix[:, 6:15] = self.beta.reshape(len(self.Z), 9)
        matrix[:, 15] = self.Uisoeq
        return [torch.from_numpy(self.cellparam).to(dtype=torch.float32, device=device),
                [torch.from_numpy(self.symm_R).to(dtype=torch.float32, device=device),
                 torch.from_numpy(self.symm_t).to(dtype=torch.float32, device=device)],
                torch.from_numpy(matrix).to(dtype=torch.float32, device=device)]
    
    @staticmethod
    def modulo(values, mod):
        return values - mod * (values // mod)
    
    def permute_axis(self, n):
        P = np.array([
            [[1,0,0],[0,1,0],[0,0,1]],
            [[1,0,0],[0,0,1],[0,1,0]],
            [[0,1,0],[1,0,0],[0,0,1]],
            [[0,1,0],[0,0,1],[1,0,0]],
            [[0,0,1],[1,0,0],[0,1,0]],
            [[0,0,1],[0,1,0],[1,0,0]],

            [[1,0,0],[0,-1,0],[0,0,-1]],
            [[1,0,0],[0,0,-1],[0,-1,0]],
            [[0,1,0],[-1,0,0],[0,0,-1]],
            [[0,1,0],[0,0,-1],[-1,0,0]],
            [[0,0,1],[-1,0,0],[0,-1,0]],
            [[0,0,1],[0,-1,0],[-1,0,0]]
        ])
        
        if n < 0:
            P_matrix = P[-n].T
        else:
            P_matrix = P[n]
        
        #cellparam
        self.L_matrix = P_matrix.T @ self.L_matrix @ P_matrix
        self.U_matrix = self.U_matrix_from_L_matrix(self.L_matrix)
        self.cellparam = self.L_matrix_to_cellparam(self.L_matrix)
        self.recip = self.recip_cellparam(self.cellparam)
        
        #symmetry
        self.symm_R = np.einsum('ik,nkl,lj->nij', P_matrix.T, self.symm_R, P_matrix)
        self.symm_t = self.modulo(self.symm_t @ P_matrix, 1.)
        self.symmetry = SymmetryTorch(torch.from_numpy(self.symm_R).to(dtype=torch.float32), torch.from_numpy(self.symm_t))
        
        #asymetric unit
        self.X = self.X @ P_matrix
        self.beta = np.einsum('ij,njk,kl->nil', P_matrix.T, self.beta, P_matrix)
        
        for i in range(len(self.inversion_centers)):
            self.inversion_centers[i] = self.inversion_centers[i] @ P_matrix
        
        if n == 0:
            # do not log anything
            pass
        elif n < 0 and self.log[-1] == 'Permuted the unit cell axis with matrix No. ' + str(-n) + '.':
            # undo last transformation
            self.log.pop()
        else:
            self.log.append('Permuted the unit cell axis with matrix No. ' + str(n) + '.')

        return P_matrix #H can be transformed as np.dot(H, P_matrix)
    
    
    def to_p1(self, symmetrize=True):
        #cellparam: not changed
        
        #asymm unit (identity)
        new_Z = self.Z
        new_X = self.X
        new_occ = self.site_symm_mult_multiplier * self.occ
        new_site_symm_mult_multiplier = np.ones(len(self.site_symm_mult_multiplier))
        new_beta = self.beta
        new_Uisoeq = self.Uisoeq
        
        if symmetrize:
            for i in range(len(self.symm_R)):
                if not (np.array_equal(self.symm_R[i], np.identity(3)) and np.array_equal(self.symm_t[i], np.zeros(3))): #skip identity
                    for j in range(len(self.Z)):
                        Xp = self.modulo(np.dot(self.symm_R[i], self.X[j]) + self.symm_t[i], 1.)
                        new_Z = np.append(new_Z, self.Z[j])
                        new_X = np.append(new_X, np.array([Xp]), axis=0)
                        new_occ = np.append(new_occ, self.site_symm_mult_multiplier[j]*self.occ[j])
                        new_site_symm_mult_multiplier = np.append(new_site_symm_mult_multiplier, 1.)
                        new_beta = np.append(new_beta, np.array([np.matmul(self.symm_R[i], np.matmul(self.beta[j], self.symm_R[i].T))]), axis=0)
                        new_Uisoeq = np.append(new_Uisoeq, self.Uisoeq[j])
                    
        self.symm_R = np.array([np.identity(3)])
        self.symm_t = np.array([np.zeros(3)])
        self.symmetry = SymmetryTorch(torch.from_numpy(self.symm_R).to(dtype=torch.float32), torch.from_numpy(self.symm_t))
        self.Z = new_Z
        self.X = new_X
        self.occ = new_occ
        self.site_symm_mult_multiplier = new_site_symm_mult_multiplier
        self.beta = new_beta
        self.Uisoeq = new_Uisoeq
        self.log.append('Transformed structure to P1.')
    
    def U_matrix_to_beta_matrix(self, U):
        beta = np.zeros(shape=(3, 3))
        for i in range(3):
            for j in range(3):
                beta[i][j] = 2*np.pi**2*self.recip[i]*self.recip[j]*U[i][j] 
        return beta
        
    def Ueq_to_U_matrix(self, Ueq):
        U = np.zeros(shape=(3, 3))
        U[0][0] = Ueq
        U[1][1] = Ueq
        U[2][2] = Ueq
        U[0][1] = Ueq * np.cos(self.recip[5]*(np.pi/180))
        U[1][0] = Ueq * np.cos(self.recip[5]*(np.pi/180))
        U[0][2] = Ueq * np.cos(self.recip[4]*(np.pi/180))
        U[2][0] = Ueq * np.cos(self.recip[4]*(np.pi/180))
        U[1][2] = Ueq * np.cos(self.recip[3]*(np.pi/180))
        U[2][1] = Ueq * np.cos(self.recip[3]*(np.pi/180))
        return U
    
    @staticmethod
    def L_matrix_to_cellparam(L_matrix):
        a = np.linalg.norm(L_matrix[:, 0])
        b = np.linalg.norm(L_matrix[:, 1])
        c = np.linalg.norm(L_matrix[:, 2])
        al = np.arccos(np.dot(L_matrix[:, 1], L_matrix[:, 2])/(b * c))*(180/np.pi)
        be = np.arccos(np.dot(L_matrix[:, 0], L_matrix[:, 2])/(a * c))*(180/np.pi)
        ga = np.arccos(np.dot(L_matrix[:, 0], L_matrix[:, 1])/(a * b))*(180/np.pi)
        return np.array([a, b, c, al, be, ga]) 
    
    @staticmethod
    def cellparam_to_L_matrix(cellparam):
        L_matrix = np.zeros(shape=(3, 3))
        L_matrix[0, 0] = cellparam[0] * np.sin(cellparam[4]*(np.pi/180)) * np.sqrt(1 - ((np.cos(cellparam[3]*(np.pi/180))*np.cos(cellparam[4]*(np.pi/180)) - np.cos(cellparam[5]*(np.pi/180))) / (np.sin(cellparam[3]*(np.pi/180))*np.sin(cellparam[4]*(np.pi/180))))**2)
        L_matrix[1, 0] = -cellparam[0] * np.sin(cellparam[4]*(np.pi/180)) * ((np.cos(cellparam[3]*(np.pi/180))*np.cos(cellparam[4]*(np.pi/180)) - np.cos(cellparam[5]*(np.pi/180))) / (np.sin(cellparam[3]*(np.pi/180))*np.sin(cellparam[4]*(np.pi/180))))
        L_matrix[1, 1] = cellparam[1] * np.sin(cellparam[3]*(np.pi/180))
        L_matrix[2, 0] = cellparam[0] * np.cos(cellparam[4]*(np.pi/180))
        L_matrix[2, 1] = cellparam[1] * np.cos(cellparam[3]*(np.pi/180))
        L_matrix[2, 2] = cellparam[2]
        return L_matrix
        
    @staticmethod
    def cellparam_to_U_matrix(cellparam):
        cosgast = (np.cos(cellparam[3]*(np.pi/180))*np.cos(cellparam[4]*(np.pi/180)) - np.cos(cellparam[5]*(np.pi/180))) / (np.sin(cellparam[3]*(np.pi/180))*np.sin(cellparam[4]*(np.pi/180)))
        singast = np.sqrt(1 - (cosgast)**2)
        U_matrix = np.zeros(shape=(3, 3))
        U_matrix[0, 0] = 1 / (cellparam[0] * np.sin(cellparam[4]*(np.pi/180)) * singast)
        U_matrix[0, 1] = cosgast / (singast * cellparam[1] * np.sin(cellparam[3]*(np.pi/180)))
        U_matrix[0, 2] = ((-cosgast * np.cos(cellparam[3]*(np.pi/180))) / (singast*cellparam[2]*np.sin(cellparam[3]*(np.pi/180)))) - (np.cos(cellparam[4]*(np.pi/180))/(cellparam[2] * singast * np.sin(cellparam[4]*(np.pi/180))))
        U_matrix[1, 1] = 1 / (cellparam[1] * np.sin(cellparam[3]*(np.pi/180)))
        U_matrix[1, 2] = -np.cos(cellparam[3]*(np.pi/180)) / (cellparam[2] * np.sin(cellparam[3]*(np.pi/180)))
        U_matrix[2, 2] = 1 / cellparam[2]
        return U_matrix
    
    @staticmethod    
    def recip_cellparam(cellparam):
        V = cellparam[0]*cellparam[1]*cellparam[2]*np.sqrt(1-(np.cos(cellparam[3]*(np.pi/180)))**2-(np.cos(cellparam[4]*(np.pi/180)))**2-(np.cos(cellparam[5]*(np.pi/180)))**2+2*(np.cos(cellparam[3]*(np.pi/180)))*(np.cos(cellparam[4]*(np.pi/180)))*(np.cos(cellparam[5]*(np.pi/180)))) 
        a_st = cellparam[1] * cellparam[2] * np.sin(np.radians(cellparam[3])) / V
        b_st = cellparam[0] * cellparam[2] * np.sin(np.radians(cellparam[4])) / V
        c_st = cellparam[0] * cellparam[1] * np.sin(np.radians(cellparam[5])) / V
        al_st = (np.cos(np.radians(cellparam[4])) * np.cos(np.radians(cellparam[5])) - np.cos(np.radians(cellparam[3]))) / (np.sin(np.radians(cellparam[4])) * np.sin(np.radians(cellparam[5])))
        be_st = (np.cos(np.radians(cellparam[3])) * np.cos(np.radians(cellparam[5])) - np.cos(np.radians(cellparam[4]))) / (np.sin(np.radians(cellparam[3])) * np.sin(np.radians(cellparam[5])))
        ga_st = (np.cos(np.radians(cellparam[3])) * np.cos(np.radians(cellparam[4])) - np.cos(np.radians(cellparam[5]))) / (np.sin(np.radians(cellparam[3])) * np.sin(np.radians(cellparam[4])))
        return np.array([a_st, b_st, c_st, np.degrees(np.arccos(al_st)), np.degrees(np.arccos(be_st)), np.degrees(np.arccos(ga_st))])
    
    @staticmethod
    def U_matrix_from_L_matrix(L_matrix):
        return np.linalg.inv(L_matrix.transpose())    
    
    @staticmethod    
    def volume(L_matrix):
        #V = self.cellparam[0]*self.cellparam[1]*self.cellparam[2]*math.sqrt(1-(math.cos(self.cellparam[3]*(np.pi/180)))**2-(math.cos(self.cellparam[4]*(np.pi/180)))**2-(math.cos(self.cellparam[5]*(np.pi/180)))**2+2*(math.cos(self.cellparam[3]*(np.pi/180)))*(math.cos(self.cellparam[4]*(np.pi/180)))*(math.cos(self.cellparam[5]*(np.pi/180)))) 
        return np.linalg.det(L_matrix)
    
    def is_centered(self):
        #is lattice centered?
        for i in range(len(self.symm_R)):
            if (self.symm_R[i]==np.identity(3)).all() and np.sum(self.symm_t[i])!=0:
                return True
        return False   
       
    def get_centering_vectors(self):
        #get lattice centering vectors
        centering = np.array([])
        for i in range(len(self.symm_R)):
            if (self.symm_R[i]==np.identity(3)).all() and np.sum(self.symm_t[i])!=0:
                centering = np.append(centering, self.symm_t[i])
        return centering.reshape(int(len(centering)/3), 3)      
    
    def get_inversion_centers(self):
        #check trigonal SGs
        P_semivariants = [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5], [0.5, 0.5, 0.5]]
        X_semivariants = []
        if self.is_centered():
            centering = self.get_centering_vectors()
            centering = np.append(centering, np.array([[0, 0, 0]]), axis=0)
            for centering_vector in centering:
                for P_semivariant in P_semivariants:
                    X_semivariants.append([P_semivariant[0] + centering_vector[0]/2, P_semivariant[1] + centering_vector[1]/2, P_semivariant[2] + centering_vector[2]/2])
            return np.array(X_semivariants)
        else:
            return np.array(P_semivariants)
    
    def sg14(self):
        sg_dictionary = {
            'P21/c': [np.array([[[ 1. , 0.,  0.], [ 0. , 1.,  0.], [ 0. , 0.,  1.]],
                                [[-1.,  0.,  0.], [ 0.,  1.,  0.], [ 0.,  0., -1.]],
                                [[ 1.,  0.,  0.], [ 0., -1.,  0.], [ 0.,  0.,  1.]],
                                [[-1.,  0.,  0.], [ 0., -1.,  0.], [ 0.,  0., -1.]]]),
                        np.array([[0.,  0.,  0. ],
                                [0.,  0.5, 0.5],
                                [0.,  0.5, 0.5],
                                [0.,  0.,  0. ]])],
            'P21/a': [np.array([[[ 1. , 0.,  0.], [ 0. , 1.,  0.], [ 0. , 0.,  1.]],
                                [[-1.,  0.,  0.], [ 0.,  1.,  0.], [ 0.,  0., -1.]],
                                [[ 1.,  0.,  0.], [ 0., -1.,  0.], [ 0.,  0.,  1.]],
                                [[-1.,  0.,  0.], [ 0., -1.,  0.], [ 0.,  0., -1.]]]),
                        np.array([[0.,  0.,  0. ],
                                [0.5,  0.5, 0.],
                                [0.5,  0.5, 0.],
                                [0.,  0.,  0. ]])],
            'P21/n': [np.array([[[ 1. , 0.,  0.], [ 0. , 1.,  0.], [ 0. , 0.,  1.]],
                                [[-1.,  0.,  0.], [ 0.,  1.,  0.], [ 0.,  0., -1.]],
                                [[ 1.,  0.,  0.], [ 0., -1.,  0.], [ 0.,  0.,  1.]],
                                [[-1.,  0.,  0.], [ 0., -1.,  0.], [ 0.,  0., -1.]]]),
                        np.array([[0.,  0.,  0. ],
                                [0.5,  0.5, 0.5],
                                [0.5,  0.5, 0.5],
                                [0.,  0.,  0. ]])]
        }
        sg_dictionary2 = {'P21/c': 14, 'P21/a': 14, 'P21/n': 14}
        for key in sg_dictionary:
            n_symm_op = 0
            for i in range(len(self.symm_R)):
                for j in range(len(sg_dictionary[key][0])):
                    symm_t_pos = np.abs(self.symm_t[i])
                    if (self.symm_R[i]==sg_dictionary[key][0][j]).all() and (symm_t_pos==sg_dictionary[key][1][j]).all():
                        n_symm_op += 1
                        break
            if n_symm_op == len(self.symm_R):
                return key, sg_dictionary2.get(key)

        return None, None
        
    def transform_sg14(self, sg_num, sg_string):
        if sg_num == 14:
            if sg_string != 'P21/c':
                SGs_t = {'P21/n': np.array([[0, 0, -1], [0, 1, 0], [1, 0, 1]]),
                         'P21/a': np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])}
                self.cellparam = self.L_matrix_to_cellparam(np.matmul(self.L_matrix, np.transpose(SGs_t[sg_string])))
                self.L_matrix = self.cellparam_to_L_matrix(self.cellparam)
                self.U_matrix = self.U_matrix_from_L_matrix(self.L_matrix)
                self.recip = self.recip_cellparam(self.cellparam)
                P_matrix = np.linalg.inv(SGs_t[sg_string])
                self.X = self.X @ P_matrix
                self.beta = np.einsum('ij,njk,kl->nil', P_matrix.T, self.beta, P_matrix)
                self.symm_R = np.array([[[ 1. , 0.,  0.], [ 0. , 1.,  0.], [ 0. , 0.,  1.]],
                    [[-1.,  0.,  0.], [ 0.,  1.,  0.], [ 0.,  0., -1.]],
                    [[ 1.,  0.,  0.], [ 0., -1.,  0.], [ 0.,  0.,  1.]],
                    [[-1.,  0.,  0.], [ 0., -1.,  0.], [ 0.,  0., -1.]]])
                self.symm_t = np.array([[0.,  0.,  0. ],
                             [0.,  0.5, 0.5],
                             [0.,  0.5, 0.5],
                             [0.,  0.,  0. ]])
                self.symmetry = SymmetryTorch(torch.from_numpy(self.symm_R).to(dtype=torch.float32), torch.from_numpy(self.symm_t))
                self.log.append('Transformed the structure from ' + sg_string + ' to P21/c.')
    
    def saveCIF(self, path):
        def symm_Rt_to_str_entries(str_format, separator, symm_R, symm_t):
            #separator = ' ' #',' ', ' ';' ...
            if str_format == 0:
                basis = ['x', 'y', 'z']
            elif str_format == 1:
                basis = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6']
            symm_op_entries = []
            for i in range(len(symm_R)):
                symm_op_entry = ''
                for j in range(len(symm_R[i])):
                    for k in range(len(symm_R[i])):
                        if symm_R[i][j][k]==1:
                            if symm_op_entry=='':
                                symm_op_entry += basis[k]
                            elif symm_op_entry[-1] == separator[-1]:
                                symm_op_entry += basis[k]
                            else:
                                symm_op_entry += '+' + basis[k]
                        elif symm_R[i][j][k]==-1:
                            symm_op_entry += '-' + basis[k]
                    if symm_t[i][j] != 0:
                        symm_op_entry += '+' + str(symm_t[i][j])
                    if j != len(symm_R[i])-1:
                        symm_op_entry += separator
                symm_op_entries.append(symm_op_entry)
            return symm_op_entries  
        
        def symbol_Z(inp, symbol_to_Z=True):
            atomic_numbers = {
                "": 0, "D": 1, "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8,
                "F": 9, "Ne": 10, "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16,
                 "Cl": 17, "Ar": 18, "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24,
                 "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32,
                 "As": 33, "Se": 34, "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40,
                 "Nb": 41, "Mo": 42, "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48,
                 "In": 49, "Sn": 50, "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56,
                 "La": 57, "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64,
                 "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71, "Hf": 72,
                 "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80,
                 "Tl": 81, "Pb": 82, "Bi": 83, "Po": 84, "At": 85, "Rn": 86, "Fr": 87, "Ra": 88,
                 "Ac": 89, "Th": 90, "Pa": 91, "U": 92, "Np": 93, "Pu": 94, "Am": 95, "Cm": 96,
                 "Bk": 97, "Cf": 98, "Es": 99, "Fm": 100, "Md": 101, "No": 102, "Lr": 103, "Rf": 104,
                 "Db": 105, "Sg": 106, "Bh": 107, "Hs": 108, "Mt": 109, "Ds": 110, "Rg": 111
            }
            symbols = {v: k for k, v in atomic_numbers.items()}
            if symbol_to_Z == False:
                return symbols[inp]
            else:
                return int(atomic_numbers[inp])
        
        def beta_matrix_to_U_matrix(beta, recip):
            U = np.zeros(shape=(3, 3))
            for i in range(3):
                for j in range(3):
                    U[i][j] = beta[i][j] / (2*np.pi**2*recip[i]*recip[j])
            return U
        
        str_label = 'str'
        cellparam_str = ['_cell_length_a', '_cell_length_b', '_cell_length_c', '_cell_angle_alpha', '_cell_angle_beta', '_cell_angle_gamma']
        symm_op_entries = symm_Rt_to_str_entries(0, ',', self.symm_R, self.symm_t)
        
        atom_sites_str = ''
        atom_sites_adp_str = ''
        for i in range(len(self.X)):
            symb = symbol_Z(self.Z[i], symbol_to_Z = False)
            atom_sites_str += symb + str(i+1) + ' ' + symb + ' '
            #atom_sites_str += self.label[i] + ' ' + symb + ' '
            atom_sites_str += str(self.X[i][0]) + ' '
            atom_sites_str += str(self.X[i][1]) + ' '
            atom_sites_str += str(self.X[i][2]) + ' '
            atom_sites_str += str(self.site_symm_mult_multiplier[i] * len(self.symm_R)) + ' '
            atom_sites_str += str(self.occ[i]) + ' '
            if not np.any(self.beta[i]):
                adp_type = 'Uiso'
            else:
                adp_type = 'Uani'
                atom_sites_adp_str += symb + str(i+1) + ' '
                U = beta_matrix_to_U_matrix(self.beta[i], self.recip)
                atom_sites_adp_str += str(U[0, 0]) + ' '
                atom_sites_adp_str += str(U[0, 1]) + ' '
                atom_sites_adp_str += str(U[0, 2]) + ' '
                atom_sites_adp_str += str(U[1, 1]) + ' '
                atom_sites_adp_str += str(U[1, 2]) + ' '
                atom_sites_adp_str += str(U[2, 2]) + '\n'
            atom_sites_str += adp_type + ' '
            atom_sites_str += str(self.Uisoeq[i]) + '\n'
        
        file = open(path, 'w')
        file.write('data_' + str_label + '\n')
        file.write('\n')
        for i in range(6):
            file.write(cellparam_str[i] + '\t' + str(self.cellparam[i]) + '\n')
        file.write('\n')
        file.write('loop_\n')
        file.write('\t_symmetry_equiv_pos_as_xyz\n')
        for i in range(len(symm_op_entries)):
            file.write('\t' + symm_op_entries[i] + '\n')
        file.write('\n')
        
        file.write('loop_\n')
        file.write('\t_atom_site_label\n')
        file.write('\t_atom_site_type_symbol\n')
        file.write('\t_atom_site_fract_x\n')
        file.write('\t_atom_site_fract_y\n')
        file.write('\t_atom_site_fract_z\n')
        file.write('\t_atom_site_site_symmetry_multiplicity\n')
        file.write('\t_atom_site_occupancy\n')
        file.write('\t_atom_site_adp_type\n')
        file.write('\t_atom_site_U_iso_or_equiv\n')

        file.write(atom_sites_str)
        file.write('\n')
        
        if not atom_sites_adp_str == '':
            file.write('loop_\n')
            file.write('\t_atom_site_aniso_label\n')
            file.write('\t_atom_site_aniso_U_11\n')
            file.write('\t_atom_site_aniso_U_12\n')
            file.write('\t_atom_site_aniso_U_13\n')
            file.write('\t_atom_site_aniso_U_22\n')
            file.write('\t_atom_site_aniso_U_23\n')
            file.write('\t_atom_site_aniso_U_33\n')
            file.write(atom_sites_adp_str)
            file.write('\n')
        file.write('#END')
        file.write('\n')
        file.write('\n')
        file.write('\n')
        file.close()
        
    # def __getattr__(self, name):
        # if hasattr(self.au, name):
            # return getattr(self.au, name)
        
# class AsymmetricUnit:
    # def __init__(self, asymm_unit_matrix):
        # self.matrix = asymm_unit_matrix
        # self.N = len(self.matrix)
        # self.label = np.array([''] * self.N)
        
    # @property
    # def Z(self):
        # return self.matrix[:, 0]  
    # @Z.setter
    # def Z(self, value):
        # self.matrix[:, 0] = value
        
    # @property
    # def X(self):
        # return self.matrix[:, 1:4]  
    # @X.setter
    # def X(self, value):
        # self.matrix[:, 1:4] = value
    
    # @property
    # def occ(self):
        # return self.matrix[:, 4]  
    # @occ.setter
    # def occ(self, value):
        # self.matrix[:, 4] = value
        
    # @property
    # def site_symm_mult_multiplier(self):
        # return self.matrix[:, 5]  
    # @site_symm_mult_multiplier.setter
    # def site_symm_mult_multiplier(self, value):
        # self.matrix[:, 5] = value
        
    # @property
    # def beta(self):
        # return self.matrix[:, 6:15].reshape(self.N, 3, 3)
    # @beta.setter
    # def beta(self, value):
        # self.matrix[:, 6:15] = value.reshape(self.N, 9)
        
    # @property
    # def Uisoeq(self):
        # return self.matrix[:, 15]  
    # @Uisoeq.setter
    # def Uisoeq(self, value):
        # self.matrix[:, 15] = value
        
    # def __getitem__(self, key):
        # return self.matrix[key]
        
    # def __setitem__(self, key, value):
        # self.matrix[key] = value




class ReadCIF:
    def __init__(self, source):
        self.source = source
        data_blocks = []
        CIF_data_names_values = []
        CIF_data_names = []
        CIF_tables = []
        with open(source, 'r') as fCIF:
            while line:= fCIF.readline():
                line2 = ' '.join(line.rstrip('\n').replace('\t', ' ').split())
                if line2 == '':
                    continue
                if line2[0] == '#':
                    continue
                if line2[:5] == 'data_' and line2 != 'data_global':
                    data_blocks.append(line2[5:])
                    CIF_data_names_values.append([]) #list to store data name values
                    CIF_data_names.append([]) #list to store data names
                    CIF_tables.append([]) #list to store tables
                if line2[:5] == 'loop_' and len(data_blocks) >= 1:
                    #read loop_ table
                    CIF_tables[len(data_blocks)-1].append([[]])
                    table_tmp = ''
                    while True:
                        if len(table_tmp) > 0:
                            break
                        line_tmp = fCIF.readline()
                        if not line_tmp:
                            break
                        line_tmp = ' '.join(line_tmp.rstrip('\n').replace('\t', ' ').split())
                        if line_tmp == '':
                            continue
                        if line_tmp[0] == '#':
                            continue
                        if line_tmp[0] == '_': #header found
                            CIF_tables[len(data_blocks)-1][len(CIF_tables[len(data_blocks)-1])-1][0].append(line_tmp)
                        else:
                            while True:
                                if line_tmp == '':
                                    line_tmp = fCIF.readline()
                                    if not line_tmp:
                                        break
                                    line_tmp = ' '.join(line_tmp.rstrip('\n').replace('\t', ' ').split())
                                    continue
                                if line_tmp[0] == '#':
                                    line_tmp = fCIF.readline()
                                    if not line_tmp:
                                        break
                                    line_tmp = ' '.join(line_tmp.rstrip('\n').replace('\t', ' ').split())
                                    continue
                                if line_tmp[0] == '_' or line_tmp == 'loop_' or line_tmp[:5] == 'data_':
                                    CIF_tables[len(data_blocks)-1][len(CIF_tables[len(data_blocks)-1])-1].append(table_tmp[:-1])
                                    fCIF.seek(curr_pos_in_file)
                                    break
                                else:
                                    table_tmp += line_tmp + ' '
                                curr_pos_in_file = fCIF.tell()
                                line_tmp = fCIF.readline()
                                if not line_tmp:
                                    break
                                line_tmp = ' '.join(line_tmp.rstrip('\n').replace('\t', ' ').split())
                            if len(CIF_tables[len(data_blocks)-1][len(CIF_tables[len(data_blocks)-1])-1]) == 1: #for the last table with no #END in file
                                CIF_tables[len(data_blocks)-1][len(CIF_tables[len(data_blocks)-1])-1].append(table_tmp[:-1])
                    #print(CIF_tables[len(CIF_tables)-1])
                    #print()
                    #print(table_tmp)
                    #input()
                if line2.split(' ')[0][0] == '_' and len(data_blocks) >= 1:
                # if line2.split(' ')[0] in CIF_data_names: #data name found in the file, reading its value...
                    curr_pos_in_file = fCIF.tell() #save the curr position in file 
                    curr_data_name = line2.split(' ')[0]
                    CIF_data_names[len(data_blocks)-1].append(curr_data_name)
                    line_full = line2
                    while True: #handle broken lines
                        line_tmp = fCIF.readline()
                        if curr_pos_in_file == fCIF.tell(): #eof detected!
                            break
                        if len(' '.join(line_tmp.rstrip('\n').replace('\t', ' ').split())) == 0:
                            pass
                        elif ' '.join(line_tmp.rstrip('\n').replace('\t', ' ').split())[0] == '_':
                            break
                        elif ' '.join(line_tmp.rstrip('\n').replace('\t', ' ').split()) == 'loop_':
                            break
                        elif ' '.join(line_tmp.rstrip('\n').replace('\t', ' ').split())[0] == '#':
                            break
                        else:
                            line_full += ' '
                            line_full += ' '.join(line_tmp.rstrip('\n').replace('\t', ' ').split())
                        curr_pos_in_file = fCIF.tell() #save the curr position in file 
                    fCIF.seek(curr_pos_in_file) #go back to line in file where the data name was found not to skip another data name
                    data_name_value = line_full[len(curr_data_name) + 1:] #data name value found, remove data name from the whole string
                    CIF_data_names_values[len(data_blocks)-1].append(data_name_value)
        fCIF.close()
        self.data_blocks = data_blocks
        self.data_block_data = [{CIF_data_names[j][i]: CIF_data_names_values[j][i] for i in range(len(CIF_data_names[j]))} for j in range(len(data_blocks))]
        
        #convert CIF_tables to real tables. So far the tables ar lists of two elements: 1) a list of headers as strings, 2) a string of all table values. NB! there are whitespace-separated values + strings in '' with whitespaces.
        #Parsing nightmare - shlex.split can handle something but not all, e.g. 'Name Sur'\name'
        data_block_tbl_headers = []
        data_block_tbl_values = []
        for data_block in CIF_tables:
            data_block_tbl_headers.append([])
            data_block_tbl_values.append([])
            for table in data_block:
                header = table[0]
                data_block_tbl_headers[len(data_block_tbl_headers)-1].append(header)
                #print(header)
                #print()
                #values = split(table[1], posix=False)
                values = table[1].split()
                row = []
                rows = []
                if len(values) % len(header) != 0:
                    pass
                    # if '_atom_type_scat_dispersion_real' in header:
                        # pass
                    # else:
                        # print('Number of values in a table is not consistent with the number of header entries!')
                        # print(self.source)
                        # print(header)
                        # print()
                        # print(table[1])
                        # print()
                        # print(values)
                        # #input()
                for i in range(len(values)):
                    if len(row) == len(header):
                        rows.append(row)
                        row = [values[i]]
                    else:
                        row.append(values[i])
                rows.append(row)
                data_block_tbl_values[len(data_block_tbl_values)-1].append(rows)
                #print(rows)
                #input()
        #print(data_block_tbl_headers)
        #print(data_block_tbl_values)
        #input()
        self.data_block_tbl_headers = data_block_tbl_headers
        self.data_block_tbl_values = data_block_tbl_values
    
    def cellparam(self, data_block=0):
        self.cellparam = [[] for i in range(len(self.data_blocks))]
        self.cellparam_su = [[] for i in range(len(self.data_blocks))]
        self.volume = [[] for i in range(len(self.data_blocks))]
        self.volume_su = [[] for i in range(len(self.data_blocks))]
        
        a, a_su = self.get_val_su(self.data_block_data[data_block]['_cell_length_a'])
        b, b_su = self.get_val_su(self.data_block_data[data_block]['_cell_length_b'])
        c, c_su = self.get_val_su(self.data_block_data[data_block]['_cell_length_c'])
        al, al_su = self.get_val_su(self.data_block_data[data_block]['_cell_angle_alpha'])
        be, be_su = self.get_val_su(self.data_block_data[data_block]['_cell_angle_beta'])
        ga, ga_su = self.get_val_su(self.data_block_data[data_block]['_cell_angle_gamma'])
        if '_cell_volume' in self.data_block_data[data_block].keys():
            volume, volume_su = self.get_val_su(self.data_block_data[data_block]['_cell_volume'])
        else:
            volume = 0.
            volume_su = 0.
        self.cellparam[data_block] = [a, b, c, al, be, ga]
        self.cellparam_su[data_block] = [a_su, b_su, c_su, al_su, be_su, ga_su]
        self.volume[data_block] = volume
        self.volume_su[data_block] = volume_su
        return self
    
    def symmetry(self, data_block=0):
        self.symmetry = [[] for i in range(len(self.data_blocks))]
        all_symmetry = []
        symmetry_present = False
        for i in range(len(self.data_block_tbl_headers[data_block])):
            if '_symmetry_equiv_pos_as_xyz' in self.data_block_tbl_headers[data_block][i] or '_space_group_symop_operation_xyz' in self.data_block_tbl_headers[data_block][i]:
                curr_header = self.data_block_tbl_headers[data_block][i]
                idx = curr_header.index('_symmetry_equiv_pos_as_xyz') if '_symmetry_equiv_pos_as_xyz' in curr_header else -1
                if idx == -1:
                    idx = curr_header.index('_space_group_symop_operation_xyz') if '_space_group_symop_operation_xyz' in curr_header else -1
                    if idx == -1:
                        raise Exception('_atom_site_fract_x: not found in ' + self.source)
                symm_op_entries = []
                for j in range(len(self.data_block_tbl_values[data_block][i])):
                    curr_row = self.data_block_tbl_values[data_block][i][j]
                    curr_row[idx] = curr_row[idx].replace(' ', '').replace('\t', '').replace('\'', '').replace('"', '').replace(';', ',').replace('0.5', '1/2').replace('0.25', '1/4').replace('0.75', '3/4').lower()
                    symm_op_entries.append(curr_row[idx].split(','))
                symmetry_present = True
                break
        if symmetry_present == False:
            print('No symmetry operators found for ' + self.source)
            return None

        symm_R = np.zeros(shape=(len(symm_op_entries), 3, 3), dtype=np.dtype('int32'))
        symm_t = np.zeros(shape=(len(symm_op_entries), 3), dtype=np.dtype('float64'))            
        for i, symm_op_entry in enumerate(symm_op_entries):
            W = np.zeros(shape=(3, 3), dtype=np.dtype('int32'))
            w = np.zeros(shape=(3), dtype=np.dtype('float64'))
            for j, dim in enumerate(symm_op_entry):
                Wtmp = np.array([[0, 0, 0]])
                if '-x' in dim:
                    Wtmp[0][0] = -1
                elif 'x' in dim:
                    Wtmp[0][0] = 1
                if '-y' in dim:
                    Wtmp[0][1] = -1
                elif 'y' in dim:
                    Wtmp[0][1] = 1
                if '-z' in dim:
                    Wtmp[0][2] = -1
                elif 'z' in dim:
                    Wtmp[0][2] = 1
                dim = dim.replace('-x', '')
                dim = dim.replace('+x', '')
                dim = dim.replace('-y', '')
                dim = dim.replace('+y', '')
                dim = dim.replace('-z', '')
                dim = dim.replace('+z', '')
                dim = dim.replace('x', '')
                dim = dim.replace('y', '')
                dim = dim.replace('z', '')
                dim = dim.lstrip('+')
                
                if not('/' in dim):
                    dim = ''
                
                if len(dim) != 0:
                    dim = dim.split('/')
                    wtmp = float(dim[0]) / float(dim[1])
                else:
                    wtmp = 0.0
                W[j] = Wtmp
                w[j] = wtmp
            symm_R[i] = W
            symm_t[i] = w
        
        for i in range(len(symm_t)):
            symm_t[i] = symm_t[i] - 1. * (symm_t[i] // 1.) #modulo 1 for all negative t components, e.g. -0.25 = 0.75
        
        self.symmetry[data_block] = (symm_R, symm_t)
        return self
            
    def asymmetric_unit(self, data_block=0):
        #run symmetry first
        self = self.symmetry(data_block=data_block)
        if self is None:
            return None
        self.atom_sites = [[] for i in range(len(self.data_blocks))]
        all_atom_sites = []
        for i in range(len(self.data_block_tbl_headers[data_block])):
            if '_atom_site_fract_x' in self.data_block_tbl_headers[data_block][i]:
                curr_header = self.data_block_tbl_headers[data_block][i]
                for j in range(len(self.data_block_tbl_values[data_block][i])):
                    all_atom_sites.append(AtomSite())
                    curr_row = self.data_block_tbl_values[data_block][i][j]
                    
                    #fractional coordinates
                    idx = curr_header.index('_atom_site_fract_x') if '_atom_site_fract_x' in curr_header else -1
                    if idx == -1:
                        raise Exception('_atom_site_fract_x: not found in ' + self.source)
                    x, x_su = self.get_val_su(curr_row[idx])

                    idx = curr_header.index('_atom_site_fract_y') if '_atom_site_fract_y' in curr_header else -1
                    if idx == -1:
                        raise Exception('_atom_site_fract_y: not found in ' + self.source)
                    y, y_su = self.get_val_su(curr_row[idx])
                    
                    idx = curr_header.index('_atom_site_fract_z') if '_atom_site_fract_z' in curr_header else -1
                    if idx == -1:
                        raise Exception('_atom_site_fract_z: not found in ' + self.source)
                    z, z_su = self.get_val_su(curr_row[idx])
                    
                    all_atom_sites[j].X = np.array([x, y, z])
                    all_atom_sites[j].X_su = np.array([x_su, y_su, z_su])
                    
                    #occupancy
                    idx = curr_header.index('_atom_site_occupancy') if '_atom_site_occupancy' in curr_header else -1
                    if not idx == -1:
                        x, x_su = self.get_val_su(curr_row[idx])
                        all_atom_sites[j].occ = x
                        all_atom_sites[j].occ_su = x_su
                        
                    #label
                    label_present = False
                    idx = curr_header.index('_atom_site_label') if '_atom_site_label' in curr_header else -1
                    if not idx == -1:
                        label_present = True
                        all_atom_sites[j].label = curr_row[idx]
                        
                    #symbol
                    symbol_present = False
                    idx = curr_header.index('_atom_site_type_symbol') if '_atom_site_type_symbol' in curr_header else -1
                    if not idx == -1:
                        symbol_present = True
                        symbol_tmp = curr_row[idx]
                        symbol = ''.join([i for i in symbol_tmp if i.isalpha()])
                        all_atom_sites[j].symbol = symbol.capitalize()
                        if not symbol_tmp == symbol:
                            if symbol_tmp != '.':
                                #deduce charge:
                                charge = ''.join([i for i in symbol_tmp if not i.isalpha()])
                                charge = int(charge[-1:] + charge[:-1])
                                #print('Deduced charge:', charge, curr_row[idx], ', source: ', self.source)
                                all_atom_sites[j].charge = charge
                            
                    if symbol_present == False:
                        elements = ['H', 'D', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne', 'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm', 'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds', 'Rg']
                        if all_atom_sites[j].label[:2] in elements:
                            sym_tmp = all_atom_sites[j].label[:2]
                            all_atom_sites[j].symbol = sym_tmp.capitalize()
                        elif all_atom_sites[j].label[:1] in elements:
                            sym_tmp = all_atom_sites[j].label[:1]
                            all_atom_sites[j].symbol = sym_tmp.capitalize()
                        else:
                            raise Exception('Atomic symbol could not be derived in ' + source)
                        #symbol = ''.join([i for i in all_atom_sites[j].label if i.isalpha()]) #Ho, Hg, C1a -> Ca etc. problems
                        #check #derive symbol from label in CIFobj.py
                    
                    #Z
                    all_atom_sites[j].Z = self.symbol_Z(all_atom_sites[j].symbol)
                        
                    #Uisoeq
                    idx = curr_header.index('_atom_site_U_iso_or_equiv') if '_atom_site_U_iso_or_equiv' in curr_header else -1
                    if not idx == -1:
                        if curr_row[idx] != '?':
                            x, x_su = self.get_val_su(curr_row[idx])
                            all_atom_sites[j].Uisoeq = x
                            all_atom_sites[j].Uisoeq_su = x_su
                    idx = curr_header.index('_atom_site_B_iso_or_equiv') if '_atom_site_B_iso_or_equiv' in curr_header else -1
                    if not idx == -1:
                        if curr_row[idx] != '?':
                            x, x_su = self.get_val_su(curr_row[idx])
                            all_atom_sites[j].Uisoeq = x / (8*np.pi**2)
                            all_atom_sites[j].Uisoeq_su = x_su / (8*np.pi**2)                    
                break
            
        #site symmetry multiplicities
        for i in range(len(all_atom_sites)):
            all_atom_sites[i].site_symm_mult = self.get_site_symm_mult(all_atom_sites[i].X, self.symmetry[data_block][0], self.symmetry[data_block][1])
            all_atom_sites[i].ai = all_atom_sites[i].occ * (all_atom_sites[i].site_symm_mult / len(self.symmetry[data_block][0]))
            all_atom_sites[i].site_symm_mult_multiplier = all_atom_sites[i].site_symm_mult / len(self.symmetry[data_block][0]) #=1 for a general position
        
        
        #U aniso
        for i in range(len(self.data_block_tbl_headers[data_block])):
            if '_atom_site_aniso_U_11' in self.data_block_tbl_headers[data_block][i]:
                curr_header = self.data_block_tbl_headers[data_block][i]
                #print(curr_header)
                idx_11 = curr_header.index('_atom_site_aniso_U_11') if '_atom_site_aniso_U_11' in curr_header else -1
                idx_12 = curr_header.index('_atom_site_aniso_U_12') if '_atom_site_aniso_U_12' in curr_header else -1
                idx_13 = curr_header.index('_atom_site_aniso_U_13') if '_atom_site_aniso_U_13' in curr_header else -1
                idx_22 = curr_header.index('_atom_site_aniso_U_22') if '_atom_site_aniso_U_22' in curr_header else -1
                idx_23 = curr_header.index('_atom_site_aniso_U_23') if '_atom_site_aniso_U_23' in curr_header else -1
                idx_33 = curr_header.index('_atom_site_aniso_U_33') if '_atom_site_aniso_U_33' in curr_header else -1
                idx = curr_header.index('_atom_site_aniso_label') if '_atom_site_aniso_label' in curr_header else -1
                if idx == -1:
                    raise Exception('_atom_site_aniso_U_11 present, but _atom_site_aniso_label not found in ' + self.source)
                else:
                    if idx_11 == -1 or idx_12 == -1 or idx_13 == -1 or idx_22 == -1 or idx_23 == -1 or idx_33 == -1:
                        raise Exception('_atom_site_aniso_U_xy missing in ' + self.source)
                    for j in range(len(self.data_block_tbl_values[data_block][i])):
                        curr_row = self.data_block_tbl_values[data_block][i][j]
                        #print(curr_row)
                        if curr_row[idx_11] == '?':
                            break
                        curr_lbl = curr_row[idx]
                        U11, U11_su = self.get_val_su(curr_row[idx_11])
                        U12, U12_su = self.get_val_su(curr_row[idx_12])
                        U13, U13_su = self.get_val_su(curr_row[idx_13])
                        U22, U22_su = self.get_val_su(curr_row[idx_22])
                        U23, U23_su = self.get_val_su(curr_row[idx_23])
                        U33, U33_su = self.get_val_su(curr_row[idx_33])
                        for k in range(len(all_atom_sites)):
                            if all_atom_sites[k].label == curr_lbl:
                                all_atom_sites[k].U = np.array([[U11, U12, U13], [U12, U22, U23], [U13, U23, U33]], dtype=np.double)
                                all_atom_sites[k].U_su = np.array([[U11_su, U12_su, U13_su], [U12_su, U22_su, U23_su], [U13_su, U23_su, U33_su]], dtype=np.double)
                                all_atom_sites[k].adp_type = 'Uani'
                                break
                break
            if '_atom_site_aniso_B_11' in self.data_block_tbl_headers[data_block][i]:
                curr_header = self.data_block_tbl_headers[data_block][i]
                #print(curr_header)
                idx_11 = curr_header.index('_atom_site_aniso_B_11') if '_atom_site_aniso_B_11' in curr_header else -1
                idx_12 = curr_header.index('_atom_site_aniso_B_12') if '_atom_site_aniso_B_12' in curr_header else -1
                idx_13 = curr_header.index('_atom_site_aniso_B_13') if '_atom_site_aniso_B_13' in curr_header else -1
                idx_22 = curr_header.index('_atom_site_aniso_B_22') if '_atom_site_aniso_B_22' in curr_header else -1
                idx_23 = curr_header.index('_atom_site_aniso_B_23') if '_atom_site_aniso_B_23' in curr_header else -1
                idx_33 = curr_header.index('_atom_site_aniso_B_33') if '_atom_site_aniso_B_33' in curr_header else -1
                idx = curr_header.index('_atom_site_aniso_label') if '_atom_site_aniso_label' in curr_header else -1
                if idx == -1:
                    raise Exception('_atom_site_aniso_B_11 present, but _atom_site_aniso_label not found in ' + self.source)
                else:
                    if idx_11 == -1 or idx_12 == -1 or idx_13 == -1 or idx_22 == -1 or idx_23 == -1 or idx_33 == -1:
                        raise Exception('_atom_site_aniso_B_xy missing in ' + self.source)
                    for j in range(len(self.data_block_tbl_values[data_block][i])):
                        curr_row = self.data_block_tbl_values[data_block][i][j]
                        #print(curr_row)
                        if curr_row[idx_11] == '?':
                            break
                        curr_lbl = curr_row[idx]
                        U11, U11_su = self.get_val_su(curr_row[idx_11])
                        U12, U12_su = self.get_val_su(curr_row[idx_12])
                        U13, U13_su = self.get_val_su(curr_row[idx_13])
                        U22, U22_su = self.get_val_su(curr_row[idx_22])
                        U23, U23_su = self.get_val_su(curr_row[idx_23])
                        U33, U33_su = self.get_val_su(curr_row[idx_33])
                        for k in range(len(all_atom_sites)):
                            if all_atom_sites[k].label == curr_lbl:
                                all_atom_sites[k].U = np.array([[U11, U12, U13], [U12, U22, U23], [U13, U23, U33]], dtype=np.double) / (8*np.pi**2) 
                                all_atom_sites[k].U_su = np.array([[U11_su, U12_su, U13_su], [U12_su, U22_su, U23_su], [U13_su, U23_su, U33_su]], dtype=np.double) / (8*np.pi**2)
                                all_atom_sites[k].adp_type = 'Uani'
                                break
                break
        
        self.atom_sites[data_block] = all_atom_sites
        return self        
    
    def get_val_su(self, valsu):
        valsu = str(valsu).replace('1/2', '0.5').replace('1/4', '0.25').replace('3/4', '0.75').replace('3/2', '1.5').replace('2/3', '0.66666666666667').replace('1/3', '0.333333333333')
        if valsu == '.':
            return 0, 0
        if valsu.find('(') == -1:
            val = float(valsu)
            su = 0.
        else:
            val = valsu[0:valsu.find('(')]
            nsu = len(val) - val.find('.') - 1
            su = round(float(valsu[valsu.find('(')+1:].rstrip(')')) * 10**(-nsu), nsu)
            val = float(val)
        return val, su
    
    def get_site_symm_mult(self, X, symm_R, symm_t):
        def modulo(values, mod):
            return values - mod * (values // mod)
        X_cell = []
        for i in range(len(symm_R)):
            X_cell.append(modulo(np.matmul(symm_R[i], X) + symm_t[i], 1))
        unique_positions = [X_cell[0]]
        for position in X_cell:
            is_unique = True
            for unique_position in unique_positions:
                pos1 = [round(pos, 4) for pos in position]
                pos2 = [round(pos, 4) for pos in unique_position]
                if pos1 == pos2:
                    is_unique = False
                    break
            if is_unique == True:
                unique_positions.append(position)
        return len(unique_positions)
    
    def symbol_Z(self, inp, symbol_to_Z=True):
        atomic_numbers = {
            "": 0,
            "H": 1,
            "D": 1,
            "He": 2, 
            "Li": 3, 
            "Be": 4, 
            "B": 5,
            "C": 6,
            "N": 7,
            "O": 8,
            "F": 9,
             "Ne": 10,
             "Na": 11,
             "Mg": 12,
             "Al": 13,
             "Si": 14,
             "P": 15,
             "S": 16,
             "Cl": 17,
             "Ar": 18,
             "K": 19,
             "Ca": 20,
             "Sc": 21,
             "Ti": 22,
             "V": 23,
             "Cr": 24,
             "Mn": 25,
             "Fe": 26,
             "Co": 27,
             "Ni": 28,
             "Cu": 29,
             "Zn": 30,
             "Ga": 31,
             "Ge": 32,
             "As": 33,
             "Se": 34,
             "Br": 35,
             "Kr": 36,
             "Rb": 37,
             "Sr": 38,
             "Y": 39,
             "Zr": 40,
             "Nb": 41,
             "Mo": 42,
             "Tc": 43,
             "Ru": 44,
             "Rh": 45,
             "Pd": 46,
             "Ag": 47,
             "Cd": 48,
             "In": 49,
             "Sn": 50,
             "Sb": 51,
             "Te": 52,
             "I": 53,
             "Xe": 54,
             "Cs": 55,
             "Ba": 56,
             "La": 57,
             "Ce": 58,
             "Pr": 59,
             "Nd": 60,
             "Pm": 61,
             "Sm": 62,
             "Eu": 63,
             "Gd": 64,
             "Tb": 65,
             "Dy": 66,
             "Ho": 67,
             "Er": 68,
             "Tm": 69,
             "Yb": 70,
             "Lu": 71,
             "Hf": 72,
             "Ta": 73,
             "W": 74,
             "Re": 75,
             "Os": 76,
             "Ir": 77,
             "Pt": 78,
             "Au": 79,
             "Hg": 80,
             "Tl": 81,
             "Pb": 82,
             "Bi": 83,
             "Po": 84,
             "At": 85,
             "Rn": 86,
             "Fr": 87,
             "Ra": 88,
             "Ac": 89,
             "Th": 90,
             "Pa": 91,
             "U": 92,
             "Np": 93,
             "Pu": 94,
             "Am": 95,
             "Cm": 96,
             "Bk": 97,
             "Cf": 98,
             "Es": 99,
             "Fm": 100,
             "Md": 101,
             "No": 102,
             "Lr": 103,
             "Rf": 104,
             "Db": 105,
             "Sg": 106,
             "Bh": 107,
             "Hs": 108,
             "Mt": 109,
             "Ds": 110,
             "Rg": 111
        }
        symbols = {v: k for k, v in atomic_numbers.items()}
        if symbol_to_Z == False:
            return symbols[inp]
        else:
            return int(atomic_numbers[inp])
                
                
class AtomSite:
    def __init__(self, Z=0, symbol=None, charge=0, label=None, X=np.zeros(shape=(3), dtype=np.single), X_su=np.zeros(shape=(3), dtype=np.single), Uisoeq=0.,
                 Uisoeq_su=0., adp_type='Uiso', U=np.zeros(shape=(3, 3), dtype=np.single), U_su=np.zeros(shape=(3, 3), dtype=np.single), occ=1., occ_su=0., 
                 site_symm_mult=1, site_symm_mult_multiplier=1, ai=1.): 
        self.Z = Z
        self.symbol = symbol
        self.charge = charge
        self.label = label
        self.X = X
        self.X_su = X_su
        self.Uisoeq = Uisoeq
        self.Uisoeq_su = Uisoeq_su
        self.adp_type = adp_type
        self.U = U
        self.U_su = U_su
        self.occ = occ
        self.occ_su = occ_su
        self.site_symm_mult = site_symm_mult
        self.site_symm_mult_multiplier = site_symm_mult_multiplier
        self.ai = ai
        

class DensityMap3D:
    def __init__(self, H, F, cellparam, symmetry, method = 'BL', resolution = 0.25, voxel_mult = (2, 2, 2)):
        def cellparam_to_L_matrix(cellparam):
            L_matrix = np.zeros(shape=(3, 3))
            L_matrix[0, 0] = cellparam[0] * np.sin(cellparam[4]*(np.pi/180)) * np.sqrt(1 - ((np.cos(cellparam[3]*(np.pi/180))*np.cos(cellparam[4]*(np.pi/180)) - np.cos(cellparam[5]*(np.pi/180))) / (np.sin(cellparam[3]*(np.pi/180))*np.sin(cellparam[4]*(np.pi/180))))**2)
            L_matrix[1, 0] = -cellparam[0] * np.sin(cellparam[4]*(np.pi/180)) * ((np.cos(cellparam[3]*(np.pi/180))*np.cos(cellparam[4]*(np.pi/180)) - np.cos(cellparam[5]*(np.pi/180))) / (np.sin(cellparam[3]*(np.pi/180))*np.sin(cellparam[4]*(np.pi/180))))
            L_matrix[1, 1] = cellparam[1] * np.sin(cellparam[3]*(np.pi/180))
            L_matrix[2, 0] = cellparam[0] * np.cos(cellparam[4]*(np.pi/180))
            L_matrix[2, 1] = cellparam[1] * np.cos(cellparam[3]*(np.pi/180))
            L_matrix[2, 2] = cellparam[2]
            return L_matrix

        self.H, self.F = H, F
        if type(cellparam) == list:
            self.cellparam = cellparam
        else:
            self.cellparam = cellparam.tolist()
        self.L_matrix = cellparam_to_L_matrix(self.cellparam)
        self.U_matrix = torch.from_numpy(np.linalg.inv(self.L_matrix.transpose())).to(dtype=torch.float32)
        self.vol = np.linalg.det(self.L_matrix)
        self.symmetry = SymmetryTorch(symmetry[0], symmetry[1])
        self.H, self.F = self.symmetrize()
        
        na = int(round(self.cellparam[0]/resolution))
        nb = int(round(self.cellparam[1]/resolution))
        nc = int(round(self.cellparam[2]/resolution))
        if na % voxel_mult[0] != 0:
            na = na + voxel_mult[0] - (na % voxel_mult[0])
        if nb % voxel_mult[1] != 0:
            nb = nb + voxel_mult[1] - (nb % voxel_mult[1])
        if nc % voxel_mult[2] != 0:
            nc = nc + voxel_mult[2] - (nc % voxel_mult[2])
        self.shape = (na, nb, nc)
        
        self.calculate(method)
    
    def get_d_star(self, H):
        return torch.sqrt(torch.einsum('ni,ij,nj->n', H, (self.U_matrix.T @ self.U_matrix), H))
    
    def symmetrize(self):

        def modulo(values, mod):
            return values - mod * (values // mod)
            
        def shift_origin_F(H, F, t):
            phi = torch.angle(F)
            phi_shifted = modulo(phi - 2*torch.pi * H @ t, 2*torch.pi)
            return torch.abs(F) * (torch.cos(phi_shifted) + torch.sin(phi_shifted)*1j)
            
        self.H_symmetrized = torch.empty((len(self.symmetry.symm_R_Laue) * len(self.H), 3))
        self.F_symmetrized = torch.empty((len(self.symmetry.symm_R_Laue) * len(self.H), ), dtype=torch.complex128)
        for i in range(len(self.symmetry.symm_R_Laue)):
            R = self.symmetry.symm_R_Laue[i]
            t = self.symmetry.symm_t_Laue[i].to(dtype=torch.float32)
            H_symm = self.H.to(dtype=torch.float32) @ R.T
            self.H_symmetrized[i*len(self.H):(i+1)*len(self.H)] = H_symm
            self.F_symmetrized[i*len(self.H):(i+1)*len(self.H)] = shift_origin_F(H_symm, self.F, t)
        
        seen = set()
        unique_H = []
        unique_F = []

        for h, f in zip(self.H_symmetrized.tolist(), self.F_symmetrized.tolist()):
            t = tuple(h)
            if t not in seen:
                seen.add(t)
                unique_H.append(h)
                unique_F.append(f)
        
        self.H_symmetrized = torch.tensor(unique_H, dtype=self.H_symmetrized.dtype)
        self.d_star_symmetrized = self.get_d_star(self.H_symmetrized).to(dtype=self.H_symmetrized.dtype)
        self.F_symmetrized = torch.tensor(unique_F, dtype=self.F_symmetrized.dtype)
        
        return self.H_symmetrized, self.F_symmetrized
    
    def genF3D(self):
        H = self.H.numpy()
        F = self.F.numpy()
        factor = 4
        shape = (int(factor*np.max(np.abs(H[:, 0]))+1), int(factor*np.max(np.abs(H[:, 1]))+1), int(factor*np.max(np.abs(H[:, 2]))+1))
        F3D_array = np.zeros(shape, dtype=np.complex128)
        for i in range(len(H)):
            HH = -1*H[i] #invert to align with the mathematical definition of (inverse) Fourier transform
            hidx = int(HH[0]+int((shape[0]-1)/2))
            kidx = int(HH[1]+int((shape[1]-1)/2))
            lidx = int(HH[2]+int((shape[2]-1)/2))
            F3D_array[hidx][kidx][lidx] = F[i]
        return F3D_array
    
    def calculate(self, method):
        if method == 'FFT':
            self.den_map = self.calc_den_map_FFT()
        elif method == 'direct':
            self.den_map = self.calc_den_map_direct_sum()
        elif method == 'BL':
            self.den_map = self.calc_den_map_BL()
    
    def calc_den_map_FFT(self):
        self.F3D = self.genF3D()
        fft = np.fft.ifftn(self.F3D, s=self.shape, norm='forward')
        return (1/self.vol)*np.real(fft)
        
    def calc_den_map_direct_sum(self):
        den_map = np.zeros(self.shape, dtype=np.single)
        for i in tqdm(range(self.shape[0]), desc='calculating density map (direct)'):
            for j in range(self.shape[1]):
                for k in range(self.shape[2]):
                    X = np.array([i/self.shape[0], j/self.shape[1], k/self.shape[2]])
                    pnt = 0
                    for m in range(len(self.H)):
                        pnt += self.F[m] * np.exp(-2*np.pi*1j*np.dot(self.H[m], X))
                    den_map[i][j][k] = np.real(pnt) #(np.real(self.F[m])*np.cos(2*np.pi*np.dot(self.H[m], X)) + np.imag(self.F[m])*np.sin(2*np.pi*np.dot(self.H[m], X)))
        return (1/self.vol)*den_map
    
    def calc_den_map_BL(self):
        #the map is calculated using Beevers-Lipson factorization
        A = self.F.real   
        B = self.F.imag   
        na = self.shape[0]
        nb = self.shape[1]
        nc = self.shape[2]
        
        #Beevers-Lipson factorization STEP1
        S_array = np.array([[(self.H[0][0], self.H[0][1]), np.array([[A[0]]]), np.array([[B[0]]]), np.array([[self.H[0][2]]])]], dtype=object)
        for m in range(1, len(self.H)):
            hh = self.H[m][0]
            kk = self.H[m][1]
            ll = self.H[m][2]
            is_in_the_list = False
            for S in S_array:  
                if S[0] == (hh, kk):
                    S[1] = np.append(S[1], A[m])
                    S[2] = np.append(S[2], B[m])
                    S[3] = np.append(S[3], ll)
                    is_in_the_list = True
            if is_in_the_list == False:
                S_array = np.append(S_array, np.array([[(hh, kk), np.array([[A[m]]]), np.array([[B[m]]]), np.array([[ll]])]], dtype=object), axis=0)
        #S_array = [[(h, k), [A1, A2..], [B1, B2..], [l1, l2..]], [..]]
        #END Beevers-Lipson factorization STEP1        
        den_map = np.zeros(self.shape, dtype=float)
        
        pi = np.pi 
        for nc_step in tqdm(range(nc), desc='calculating density map (Beevers-Lipson)'):
            z = (1/nc)*nc_step
                
            #Beevers-Lipson factorization STEP2
            
            #S_array = [[(h, k), [A1, A2..], [B1, B2..], [l1, l2..]], [..]]  
            h_ind_reduced = [S_array[0][0][0]]
            k_ind_reduced = [S_array[0][0][1]]
            S1 = [np.sum(S_array[0][1]*np.cos(2*pi*S_array[0][3]*z) + S_array[0][2]*np.sin(2*pi*S_array[0][3]*z))]
            S2 = [np.sum(-S_array[0][1]*np.sin(2*pi*S_array[0][3]*z) + S_array[0][2]*np.cos(2*pi*S_array[0][3]*z))]
            S3 = [np.sum(-S_array[0][1]*np.sin(2*pi*S_array[0][3]*z) + S_array[0][2]*np.cos(2*pi*S_array[0][3]*z))]
            S4 = [np.sum(-S_array[0][1]*np.cos(2*pi*S_array[0][3]*z) - S_array[0][2]*np.sin(2*pi*S_array[0][3]*z))]        
            for m in range(1, len(S_array)):
                h_ind_reduced.append(S_array[m][0][0])
                k_ind_reduced.append(S_array[m][0][1])
                S1.append(np.sum(S_array[m][1]*np.cos(2*pi*S_array[m][3]*z) + S_array[m][2]*np.sin(2*pi*S_array[m][3]*z)))
                S2.append(np.sum(-S_array[m][1]*np.sin(2*pi*S_array[m][3]*z) + S_array[m][2]*np.cos(2*pi*S_array[m][3]*z)))
                S3.append(np.sum(-S_array[m][1]*np.sin(2*pi*S_array[m][3]*z) + S_array[m][2]*np.cos(2*pi*S_array[m][3]*z)))
                S4.append(np.sum(-S_array[m][1]*np.cos(2*pi*S_array[m][3]*z) - S_array[m][2]*np.sin(2*pi*S_array[m][3]*z)))
            
            
            #T_array = np.array([[h_ind_reduced[0], np.array([[S1[m]]]), np.array([[S2[m]]]), np.array([[S3[m]]]), np.array([[S4[m]]]), np.array([[k_ind_reduced[0]]])]], dtype=object)
            T_array = np.array([[h_ind_reduced[0], np.array([[S1[0]]]), np.array([[S2[0]]]), np.array([[S3[0]]]), np.array([[S4[0]]]), np.array([[k_ind_reduced[0]]])]], dtype=object)
            for m in range(1, len(h_ind_reduced)):
                is_in_the_list = False
                for mm in range(len(T_array)):
                    if T_array[mm][0] == h_ind_reduced[m]:
                        T_array[mm][1] = np.append(T_array[mm][1], S1[m])
                        T_array[mm][2] = np.append(T_array[mm][2], S2[m])
                        T_array[mm][3] = np.append(T_array[mm][3], S3[m])
                        T_array[mm][4] = np.append(T_array[mm][4], S4[m])
                        T_array[mm][5] = np.append(T_array[mm][5], k_ind_reduced[m])
                        is_in_the_list = True
                if is_in_the_list == False:
                    T_array = np.append(T_array, np.array([[h_ind_reduced[m], np.array([[S1[m]]]), np.array([[S2[m]]]), np.array([[S3[m]]]), np.array([[S4[m]]]), np.array([[k_ind_reduced[m]]])]], dtype=object), axis=0)
                        
            #T_array = [[h, [S1_1, S1_2..], [S2_1, S2_2..], [S3_1, S3_2..], [S4_1, S4_2..], [k1, k2..]], [..]] 
            
            #END Beevers-Lipson factorization STEP2
            
            for nb_step in range(nb):
                y = (1/nb)*nb_step
                
                #Beevers-Lipson factorization STEP3
                #T_array = [[h, [S1_1, S1_2..], [S2_1, S2_2..], [S3_1, S3_2..], [S4_1, S4_2..], [k1, k2..]], [..]] 
                h_ind_reduced_reduced = [T_array[0][0]]
                T1 = [np.sum(np.cos(2*pi*T_array[0][5]*y)*T_array[0][1]+np.sin(2*pi*T_array[0][5]*y)*T_array[0][2])]
                T2 = [np.sum(np.cos(2*pi*T_array[0][5]*y)*T_array[0][3]+np.sin(2*pi*T_array[0][5]*y)*T_array[0][4])]
                for mm in range(1, len(T_array)):
                    h_ind_reduced_reduced.append(T_array[mm][0])
                    T1.append(np.sum(np.cos(2*pi*T_array[mm][5]*y)*T_array[mm][1]+np.sin(2*pi*T_array[mm][5]*y)*T_array[mm][2]))
                    T2.append(np.sum(np.cos(2*pi*T_array[mm][5]*y)*T_array[mm][3]+np.sin(2*pi*T_array[mm][5]*y)*T_array[mm][4]))
                
                #END Beevers-Lipson factorization STEP3
                
                for na_step in range(na):
                    x = (1/na)*na_step 
                    
                    #Beevers-Lipson factorization STEP4
                    h_ind_reduced_reduced = np.asarray(h_ind_reduced_reduced)
                    T1 = np.asarray(T1)
                    T2 = np.asarray(T2)
                    rho = (1/self.vol)*(np.sum(np.cos(2*pi*h_ind_reduced_reduced*x)*T1+np.sin(2*pi*h_ind_reduced_reduced*x)*T2))
                    #END Beevers-Lipson factorization STEP4

                    
                    den_map[na_step][nb_step][nc_step] = rho

        return den_map   
    
    def save_xplor(self, outputfile, name):
        den_map = self.den_map

        final_string = []
        #xplor header
        na = den_map.shape[0]
        nb = den_map.shape[1]
        nc = den_map.shape[2]
        final_string.append('\n       1\n' + name + '\n')
        line_out = ff.FortranRecordWriter('(9I8)')
        final_string.append(line_out.write([na, 0, na-1, nb, 0, nb-1, nc, 0, nc-1]) + '\n')
        line_out = ff.FortranRecordWriter('(6E12.5)')
        final_string.append(line_out.write([self.cellparam[0], self.cellparam[1], self.cellparam[2], self.cellparam[3], self.cellparam[4], self.cellparam[5]]) + '\n')
        final_string.append('ZYX') 
        
        for nc_step in tqdm(range(nc), desc='writing density map'):
            if nc_step == 0:
                final_string.append('\n')
            else:
                if ((na * nb) % 6) != 0:
                    final_string.append('\n')
            line_out = ff.FortranRecordWriter('(I8)')
            final_string.append(line_out.write([nc_step]) + '\n')
            already6 = 0
            for nb_step in range(nb):
                for na_step in range(na):
                    line_out = ff.FortranRecordWriter('(E12.5)')
                    final_string.append(line_out.write([den_map[na_step][nb_step][nc_step]]))
                    already6 = already6 + 1
                    if already6 == 6:
                        already6 = 0
                        final_string.append('\n')

        final_string.append('\n')
        line_out = ff.FortranRecordWriter('(I8)')
        final_string.append(line_out.write([-9999]) + '\n')
        line_out = ff.FortranRecordWriter('(2(E12.4,1X))')
        rho_mean = np.average(den_map)
        rho_std = 1
        final_string.append(line_out.write([rho_mean, rho_std]))
        
        file_out = open(outputfile, 'w')
        file_out.write(''.join(final_string))
        file_out.close()
    
    def save(self, outputfile, name, map_format = 'xplor'):
        if map_format == 'xplor':
            self.save_xplor(outputfile, name)
             
        