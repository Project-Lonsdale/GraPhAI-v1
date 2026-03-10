import torch

class EwaldTorch:
    def __init__(self, cellparam, symmetry, max_sin_theta_over_lambda):
        self.cellparam = cellparam
        self.device = cellparam.device
        self.U_matrix = self.cellparam_to_U_matrix()
        self.symmetry = symmetry
        
        lim = [int((cellparam[i] / ((1 / max_sin_theta_over_lambda) / 2)) + 2) for i in range(3)]
        
        if symmetry.Laue_class_int == 0: #'-1'
            shape = (2*lim[0]+1, 2*lim[1]+1, lim[2]+1)
            offset = torch.tensor([[(shape[0]-1)/2], [(shape[1]-1)/2], [0]], device=self.device)
            H3D = (self.H_3D(shape) - offset)
            d_star = self.calc_d_star(H3D) #calc d_star
            d_star_lin = d_star.flatten()
            H_lin = H3D.reshape(shape[0]*shape[1]*shape[2], 3)
            
            #filter resolution, loci
            res_filter = d_star_lin <= (max_sin_theta_over_lambda*2)
            origin_filter = d_star_lin != 0
            locus_filter1 = ~((H_lin[:, 2] == 0) & (H_lin[:, 1] > 0)) #locus_filter1: NOT (l == 0 AND k > 0)
            locus_filter2 = ~((H_lin[:, 0] > 0) & (H_lin[:, 1] == 0) & (H_lin[:, 2] == 0)) #locus_filter2: NOT (h > 0 AND k == 0 AND l == 0)
            locus_filter = locus_filter1 & locus_filter2
            combined_filter = locus_filter & res_filter & origin_filter
            self.H = H_lin[combined_filter]
            self.d_star = d_star_lin[combined_filter]
            
        elif symmetry.Laue_class_int == 1: #'2/m'
            shape = (2*lim[0]+1, lim[1]+1, lim[2]+1)
            offset = torch.tensor([[(shape[0]-1)/2], [0], [0]], device=self.device)
            H3D = (self.H_3D(shape) - offset)
            d_star = self.calc_d_star(H3D) #calc d_star
            d_star_lin = d_star.flatten()
            H_lin = H3D.reshape(shape[0]*shape[1]*shape[2], 3)
            
            #filter resolution, loci
            res_filter = d_star_lin <= (max_sin_theta_over_lambda*2)
            origin_filter = d_star_lin != 0
            locus_filter = ~((H_lin[:, 2] == 0) & (H_lin[:, 0] < 0)) #locus_filter: NOT (l == 0 AND h < 0)
            combined_filter = locus_filter & res_filter & origin_filter
            self.H = H_lin[combined_filter]
            self.d_star = d_star_lin[combined_filter]
            
            
    def cellparam_to_U_matrix(self):
        rad = torch.pi/180
        cosgast = (torch.cos(self.cellparam[3]*rad)*torch.cos(self.cellparam[4]*rad) - torch.cos(self.cellparam[5]*rad)) / (torch.sin(self.cellparam[3]*rad)*torch.sin(self.cellparam[4]*rad))
        singast = torch.sqrt(1 - (cosgast)**2)
        U_matrix = torch.zeros((3, 3), device=self.device)
        U_matrix[0, 0] = 1 / (self.cellparam[0] * torch.sin(self.cellparam[4]*rad) * singast)
        U_matrix[0, 1] = cosgast / (singast * self.cellparam[1] * torch.sin(self.cellparam[3]*rad))
        U_matrix[0, 2] = ((-cosgast * torch.cos(self.cellparam[3]*rad)) / (singast*self.cellparam[2]*torch.sin(self.cellparam[3]*rad))) - (torch.cos(self.cellparam[4]*rad)/(self.cellparam[2] * singast * torch.sin(self.cellparam[4]*rad)))
        U_matrix[1, 1] = 1 / (self.cellparam[1] * torch.sin(self.cellparam[3]*rad))
        U_matrix[1, 2] = -torch.cos(self.cellparam[3]*rad) / (self.cellparam[2] * torch.sin(self.cellparam[3]*rad))
        U_matrix[2, 2] = 1 / self.cellparam[2]
        return U_matrix
                
    def H_3D(self, shape):
        h = torch.arange(shape[0], device=self.device)
        k = torch.arange(shape[1], device=self.device)
        l = torch.arange(shape[2], device=self.device)
        hh, kk, ll = torch.meshgrid(h, k, l, indexing='ij')
        return torch.stack((hh, kk, ll), dim=-1).unsqueeze(-1) 

    def calc_d_star(self, H3D):
        shape = H3D.shape[:3]
        UH = torch.matmul(self.U_matrix, H3D)
        UH_T = UH.transpose(-2, -1)
        return torch.sqrt(torch.matmul(UH_T, UH).squeeze(-1).squeeze(-1)).reshape(H3D.shape[:len(H3D.shape)-2])
         

