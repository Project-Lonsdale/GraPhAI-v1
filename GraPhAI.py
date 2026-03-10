## GraPhAI-v1 inference wrapper script
## D. M. Melgalvis, T. Rekis, 2026

import torch
import numpy as np
import argparse
import warnings
from tqdm import tqdm
import sys
import os
from sample_generation.Structure import Structure, DensityMap3D
from sample_generation.diff_data_generator import DiffDataGeneratorTorch
from inference.phase_inference import PhaseInferenceGraph

device = torch.device('cpu')

# silence warnings related to sparse tensors
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

def phase_structure(model_name, structure, resol):
    if model_name == '10-v1':
        max_index = 9
    else:
        max_index = 19
    model = PhaseInferenceGraph(model_name, edge_architecture='lattice',
                                max_index=max_index, max_radius=max_index, norm=None)
    s = 1/(2*resol) # sin(theta)/lambda = 1/(2*d)
    print(f"Commencing phasing with model GraPhAI-{model_name}.")
    # cycle permutations
    print("5 different initial phase sequences and 12 axis permutations will be tried. After each axis permutation the best r value will be displayed.")
    print("If best r is satisfactory, press Ctrl-C to terminate. Best phases will be saved.")
    res_list = []
    r_arr = np.zeros(12)
    try:
        for n_perm in (prog := tqdm(range(12), desc="Axis permutations")):
            _ = structure.permute_axis(n_perm)
            res = model.phasing_from_structure(structure.structure_bits(device),
                                               structure.inversion_centers,
                                               s, N_cycles=10, scan=4, verbose=True)
            r_arr[n_perm] = res.r
            res_list.append(res)
            prog.set_postfix_str(f"best r = {r_arr.max():.3f}")
            _ = structure.permute_axis(-n_perm) # go back to original setting
    except KeyboardInterrupt:
        print("KeyboardInterrupt caught, terminating phasing.")
        if n_perm == 0:
            print("No phases have been calculated.")
            sys.exit()
        _ = structure.permute_axis(-n_perm)
    else:
        print("Phasing finished.")
    best_p = np.argmax(r_arr)
    structure.permute_axis(best_p)
    return res_list[best_p]

def phase_hkl_with_structure(model_name, structure, H, Fabs):
    if model_name == '10-v1':
        max_index = 9
    else:
        max_index = 19
    model = PhaseInferenceGraph(model_name, edge_architecture='lattice',
                                max_index=max_index, max_radius=max_index,
                                complete=True, max_d_star=1.0, norm=None)
    print(f"Commencing phasing with model GraPhAI-{model_name}.")
    
    # cycle permutations
    print("5 different initial phase sequences and 12 axis permutations will be tried. After each axis permutation the best r value will be displayed.")
    print("If best r is satisfactory, press Ctrl-C to terminate. Best phases will be saved.")
    res_list = []
    r_arr = np.zeros(12)
    
    try:
        for n_perm in (prog := tqdm(range(12), desc="Axis permutations")):
            # permute structure and H
            P_matrix = structure.permute_axis(n_perm)
            H_P = np.dot(H, P_matrix)
            H_P = reindex(H_P)
            cellparam = torch.tensor(structure.cellparam.astype(np.float32), device=device)
            
            SF_calculated = False
            r_list_perm = []
            res_list_perm = []
            prog2 = tqdm(desc="Initial phases", total=5, leave=False, position=1)
            
            # zero initial phases
            for ncyc in range(1,11):
                res = model.phasing_from_hkl(torch.tensor(Fabs, dtype=torch.float32, device=device),
                                             torch.tensor(H_P, dtype=torch.float32, device=device),
                                             cellparam, ncyc, init_phase='zero')
                if not SF_calculated:
                    # calculate F for all reflections in res.H
                    diff_data = DiffDataGeneratorTorch(use_gpu=True)
                    diff_data.generate(structure.structure_bits(device), 0.5)
                    idx = (res.H.unsqueeze(1) == diff_data.H.unsqueeze(0)).all(dim=2).nonzero(as_tuple=True)[1]
                    phi_calc = diff_data.phi[idx]
                    SF_calculated = True
                r, tx, ty, tz = model.r_instance(res.phi, phi_calc, res.Fabs, res.H, structure.inversion_centers)
                res.r = r
                res.best_t = np.array([tx,ty,tz])
                r_list_perm.append(r)
                res_list_perm.append(res)
            prog2.update(1)
            
            # random initial phases, 4 runs
            for _ in range(4):
                for ncyc in range(1,11):
                    res = model.phasing_from_hkl(torch.tensor(Fabs, dtype=torch.float32, device=device),
                                                 torch.tensor(H_P, dtype=torch.float32, device=device),
                                                 cellparam, ncyc, init_phase='rand')
                    r, tx, ty, tz = model.r_instance(res.phi, phi_calc, res.Fabs, res.H, structure.inversion_centers)
                    res.r = r
                    res.best_t = np.array([tx,ty,tz])
                    r_list_perm.append(r)
                    res_list_perm.append(res)
                prog2.update(1)
            prog2.close()
            
            _ = structure.permute_axis(-n_perm) # go back to original setting
            
            best_idx = np.argmax(np.array(r_list_perm))
            best_res_perm = res_list_perm[best_idx]
            res_list.append(best_res_perm)
            r_arr[n_perm] = best_res_perm.r
            prog.set_postfix_str(f"best r = {r_arr.max():.3f}")
            
    except KeyboardInterrupt:
        print("KeyboardInterrupt caught, terminating phasing.")
        if n_perm == 0:
            print("No phases have been calculated.")
            sys.exit()
        _ = structure.permute_axis(-n_perm)
    else:
        print("Phasing finished.")
    
    # finally apply best permutation
    best_p = np.argmax(r_arr)
    structure.permute_axis(best_p)
    return res_list[best_p]

def phase_hkl(model_name, H, Fabs, cellparam, initial, ncyc, nperm):
    if model_name == '10-v1':
        max_index = 9
    else:
        max_index = 19
    model = PhaseInferenceGraph(model_name, edge_architecture='lattice',
                                max_index=max_index, max_radius=max_index,
                                complete=True, max_d_star=1.0, norm=None)
    print(f"Commencing phasing with model GraPhAI-{model_name}.")
    
    if initial == 0:
        print(f"Zero initial phases, {ncyc} cycles, axis permutation {nperm}")
    else:
        print(f"Random initial phases, {ncyc} cycles, axis permutation {nperm}")
        
    if nperm != 0:
        # transform H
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
        P_matrix = P[nperm]
        H = np.dot(H, P_matrix)
        H = reindex(H)
        # transform cellparam
        L_matrix = Structure.cellparam_to_L_matrix(cellparam)
        L_matrix = P_matrix.T @ L_matrix @ P_matrix
        cellparam = Structure.L_matrix_to_cellparam(L_matrix)
        
    res = model.phasing_from_hkl(torch.tensor(Fabs, dtype=torch.float32, device=device),
                                 torch.tensor(H, dtype=torch.float32, device=device),
                                 torch.tensor(cellparam, device=device), ncyc,
                                 init_phase='zero' if initial == 0 else'rand')
    print("Phasing finished.")
    return res, cellparam

def calc_diff_data(structure, resol):
    s = 1/(2*resol) # sin(theta)/lambda = 1/(2*d)
    diff_data = DiffDataGeneratorTorch(norm=None, use_gpu=True)
    diff_data.generate(structure.structure_bits(device), s)
    return diff_data.H.to(torch.int32), diff_data.Fabs

def read_hkl(input_hkl):
    with open(input_hkl, 'r') as f:
        lines = f.readlines()
    H = np.zeros((len(lines), 3))
    Fabs = np.zeros(len(lines))
    for i, l in enumerate(lines):
        split = l.split()
        H[i] = split[:3]
        Fabs[i] = split[3]
    Fabs = Fabs / Fabs.max()
    H = reindex(H)
    return H, Fabs
    
def reindex(H):
    mask = (H[:, 2] < 0) | ((H[:, 2] == 0) & (H[:, 1] > 0)) | ((H[:, 2] == 0) & (H[:, 1] == 0) & (H[:, 0] > 0))
    H[mask] = H[mask] * np.array([-1, -1, -1]).astype(np.int32)
    return H

def report_structure(structure, name):
    print("=== STRUCTURE TRANSFORMATIONS ===")
    for log_i in structure.log:
        print(log_i)
    structure.saveCIF(name + '_transformed.cif')
    print(f"Transformed structure saved as {name}_transformed.cif")

def report_results(res, name, cellparam):
    print("=== PHASING RESULTS ===")
    if res.r is not None:
        print(f"Correlation r = {res.r:.3f}")
    if res.best_t is not None:
        print(f"Origin shifted by vector {res.best_t} to align the solution with the given structure model.")
        res.shift_origin_F_to_best()
    res.write_F_file(name + '.F')
    print(f"Phases saved as {name}.F")
    generate_denmap = ''
    while generate_denmap.strip().lower() not in ['y', 'n']:
        generate_denmap = input("Generate electron density map? (y/n): ")
    if generate_denmap.strip().lower() == 'y':
        symm_R = torch.stack([torch.eye(3)])
        symm_t = torch.zeros((1, 3))
        den = DensityMap3D(res.H.cpu(), res.F.cpu(), cellparam, [symm_R, symm_t])
        den.save(name + '.xplor', name)
        print(f"Density map saved as {name}.xplor")
        
def main():
    parser = argparse.ArgumentParser(description="Wrapper script for inference with GraPhAI-v1")
    
    subparsers = parser.add_subparsers(dest='command', required=True, help="Available workflows")
    
    parser_cif = subparsers.add_parser('cif', help="Testing with a known structure and simulated diffraction data")
    parser_cif.add_argument('input_cif', help="Path to the input .cif file")
    parser_cif.add_argument('-m', required=True, choices=['10-v1','20-v1-A','20-v1-B'], help="Model to use")
    parser_cif.add_argument('-r', type=float, required=True, help="Resolution (d_min, angstrom) for the calculated diff. data")
    
    parser_hkl_cif = subparsers.add_parser('hkl_cif', help="Testing with diffraction data and a known structure model")
    parser_hkl_cif.add_argument('input_hkl', help="Path to the input .hkl file")
    parser_hkl_cif.add_argument('input_cif', help="Path to the input .cif file")
    parser_hkl_cif.add_argument('-m', required=True, choices=['10-v1','20-v1-A','20-v1-B'], help="Model to use")
    
    parser_hkl = subparsers.add_parser('hkl', help="Inference with only diffraction data")
    parser_hkl.add_argument('input_hkl', help="Path to the input .hkl file")
    parser_hkl.add_argument('-m', required=True, choices=['10-v1','20-v1-A','20-v1-B'], help="Model to use")
    parser_hkl.add_argument('-c', nargs=6, type=float, required=True, 
                            metavar=('a', 'b', 'c', 'alpha', 'beta', 'gamma'),
                            help="Unit cell parameters in angstrom and degrees")
    parser_hkl.add_argument('-i', type=int, choices=[0, 1], default=1, help="Random (1) or zero (0) initial phases")
    parser_hkl.add_argument('-n', type=int, default=10, help="Number of cycles")
    parser_hkl.add_argument('-p', type=int, default=0, help="Unit cell axis permutation (0-11)")
    
    parser_cif2hkl = subparsers.add_parser('cif2hkl', help="Generating simulated diffraction data")
    parser_cif2hkl.add_argument('input_cif', help="'Path to the input .cif file")
    parser_cif2hkl.add_argument('-r', type=float, required=True, help="Resolution (d_min, angstrom) for the calculated diff. data")
    
    args = parser.parse_args()
    
    if torch.cuda.is_available():
        print("GPU detected, inference will run on GPU.")
        global device
        device = torch.device('cuda')
    else:
        print("No available GPU detected, inference will run on CPU.")
    
    if hasattr(args, 'input_cif'):
        name_cif = '.'.join(os.path.basename(args.input_cif).split('.')[:-1])
        structure = Structure(args.input_cif)
    
    if hasattr(args, 'input_hkl'):
        name_hkl = '.'.join(os.path.basename(args.input_hkl).split('.')[:-1])
        H, Fabs = read_hkl(args.input_hkl)
    
    if args.command == 'cif':
        results = phase_structure(args.m, structure, args.r)
        print()
        report_structure(structure, name_cif)
        print()
        report_results(results, name_cif, structure.cellparam)
    elif args.command == 'hkl_cif':
        results = phase_hkl_with_structure(args.m, structure, H, Fabs)
        print()
        report_structure(structure, name_cif)
        print()
        report_results(results, name_hkl, structure.cellparam)
    elif args.command == 'hkl':
        if args.n < 1:
            raise ValueError("Number of cycles must be at least 1")
        if args.p not in range(0,12):
            raise ValueError("Axis permutation must be number from 0 to 11")
        results, cellparam = phase_hkl(args.m, H, Fabs, args.c, args.i, args.n, args.p)
        print()
        report_results(results, name_hkl, cellparam)
    elif args.command == 'cif2hkl':
        H_calc, Fabs_calc = calc_diff_data(structure, args.r)
        with open(name_cif + '_calc.hkl', 'w') as f:
            for H_i, Fabs_i in zip(H_calc, Fabs_calc):
                f.write(f"{H_i[0]} {H_i[1]} {H_i[2]} {Fabs_i}\n")
        print(f"Calculated diffraction data saved to {name_cif}_calc.hkl")

if __name__ == '__main__':
    main()