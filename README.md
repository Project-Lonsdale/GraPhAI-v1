# GraPhAI-v1

This code is accompanying the paper "GraPhAI: Neural networks for solving centrosymmetric crystal structures" (Melgalvis, D. M.; Rekis, T. *J. Am. Chem. Soc.* **2026**, [10.1021/jacs.6c05607](https://doi.org/10.1021/jacs.6c05607)).

## Software requirements

Python version 3.12 is recommended. The required packages and their versions are given in file `graphai-reqs-pip.txt`.

## Training

Representative subsets (10 million structures each) of the training dataset for models GraPhAI-20-v1-A and GraPhAI-20-v1-B in .tar.gz format are deposited in Zenodo: [10.5281/zenodo.18835284](https://doi.org/10.5281/zenodo.18835284). The uncompressed size is 83 GB. The full training datasets, total size 827 GB, are available on request.

The hyperparameters for both models are set as defaults in the file `train.py`, so training can be executed with:

```
python train.py --db_path ../training_data/20-v1-A_training_structures_10M.lmdb
python train.py --db_path ../training_data/20-v1-B_training_structures_10M.lmdb
```

Additional options can be passed on the command line, e.g. `--log_path [path]` enables Tensorboard logging, `--bs [batch size]` sets the device batch size without changing the effective batch size due to gradient accumulation, and `--use_gpu` enables structure factor calculations on the GPU.

## Inference

Various workflows for inference with all trained models are implemented in the wrapper script `GraPhAI.py`. These require the model weights, which must be downloaded from the [Releases page](https://github.com/Project-Lonsdale/GraPhAI-v1/releases/tag/v1) of this GitHub repository or from [Zenodo](https://doi.org/10.5281/zenodo.18835284) and placed in the `inference` directory.

### Testing with a known structure and simulated diffraction data

```
python GraPhAI.py cif [input.cif] -m [model] -r [resolution]
```

where `[model]` is one of `10-v1`, `20-v1-A` or `20-v1-B` and `[resolution]` is the *d*<sub>min</sub> (in angstrom) to which the diffraction data will be calculated. The script will output *r* – the correlation coefficient between the true and phased electron density maps – and an .F file containing the phased reflections. The .F file contains one reflection per line in the format `h k l F`, where F is the signed structure factor, normalized to 1 for the strongest given reflection. After phasing the user is also given the option to generate an electron density map in XPLOR format.

Note that space group transformations and unit cell axis permutations may be applied to the input structure. The transformed structure is also saved as a .cif file. The phased structure factors and density map correspond to the transformed structure.

### Testing with experimental diffraction data and a known structure model

```
python GraPhAI.py hkl_cif [input.hkl] [input.cif] -m [model]
```

where the input .hkl file contains one reflection per line in the format `h k l Fabs`, where Fabs is the amplitude |*F*|. For structures with higher symmetry than P-1, the data must be symmetrized according to Laue class -1. Symmetrization is not included in this wrapper code. The uniqueness conditions do not matter, the data will be reindexed in order to align with the convention used in GraPhAI.

The output is *r*, the .F file (optionally the electron density map) and the transformed structure as before.

### Inference with only diffraction data

```
python GraPhAI.py hkl [input.hkl] -m [model] -c [a b c alpha beta gamma] [-i [1|0] -n [cycles] -p [permutation index]]
```

where `[a b c alpha beta gamma]` are the cell parameters in angstrom and degrees. The same conditions apply to the input .hkl file as before. Further options for the phasing may also be given:

 - `-i [1|0]`: use random (1) or zero (0) initial phases. Default: 1 (random phases)
 - `-n [cycles]`: number of cycles for phase recycling. Default: 10.
 - `-p [permutation index]`: number from 0 to 11 corresponding to a unit cell axis permutation. Default: 0 (keep unit cell as given).

Since no structure model is given, this option outputs only the .F file (optionally the electron density map). Phasing accuracy must be evaluated manually by examining the density map and the above parameters adjusted as necessary. 

 ### Generating simulated diffraction data

```
python GraPhAI.py cif2hkl [input.cif] -r [resolution]
```

where `[resolution]` is *d*<sub>min</sub> in angstrom. The output will be a .hkl file indexed according to the conventions used for GraPhAI. This may be used to verify phasing integrity.

## Examples

All structures mentioned in the paper are given in the `structure_examples` folder. Some example workflows are demonstrated below.

```
python GraPhAI.py cif structure_examples/TIBZEN.cif -m 20-v1-B -r 2.0
```

Simulated diffraction data from the structure CSD TIBZEN at 2.0 Å resolution will be phased with model GraPhAI-20-v1-B. The script should output *r* around 0.98, files TIBZEN_transformed.cif, TIBZEN.F and TIBZEN.xplor.

We may also try first generating and saving simulated diffraction data:

```
python GraPhAI.py cif2hkl structure_examples/TIBZEN.cif -r 2.0
```

This will give a file TIBZEN_calc.hkl which can then be phased alongside the original structure, giving the same *r*:

```
python GraPhAI.py hkl_cif TIBZEN_calc.hkl structure_examples/TIBZEN.cif -m 20-v1-B
```

A more realistic example would be phasing without passing the structure model:

```
python GraPhAI.py hkl TIBZEN_calc.hkl -m 20-v1-B -c 8.3525 11.4569 14.7293 90 90.936 90 -i 0 -n 10 -p 0
```

Inspection of the electron density map shows that it is the same as before, up to an origin shift. Note that for this particular structure, zero initial phases (option `-i 0`) perform better than the default random phases.

Selected electron diffraction examples from the paper are also provided:

```
python GraPhAI.py hkl_cif structure_examples/YEXYIN_exp_ED.hkl structure_examples/YEXYIN.cif -m 20-v1-B
```

The script should output *r* around 0.87, files YEXYIN_transformed.cif, YEXYIN_exp_ED.F and YEXYIN_exp_ED.xplor.

## Acknowledgements

This work was funded by the Latvian Fundamental and Applied Research Projects (FLPP) program, with funding from the Ministry of Education and Science and administered by the Latvian Council of Science, project No. lzp-2024/1-0220. Additional funding was provided by the University of Latvia internal student grant scheme and University of Latvia Foundation through donations from MikroTik Ltd and Juris Kalnavarns (project Nos. 2324 and 2343). We acknowledge EuroHPC Joint Undertaking for awarding us access to high-performance GPU resources at LUMI at CSC, Finland (proposal No. EHPC-DEV-2025D03-060).
