# MACE interatomic potential for SiO₂

This repository contains the files used to train and evaluate a MACE machine-learning interatomic potential for crystalline silicon dioxide (SiO₂).

[MACE](https://github.com/ACEsuit/mace) (Message Passing Atomic Cluster Expansion) is an equivariant machine-learning framework for atomistic simulations. The potential in this repository was trained to reproduce reference DFT energies, forces, and stresses while enabling simulations at a substantially lower computational cost.

The repository provides:

- trained and compiled models obtained with 25%, 50%, 75%, and 100% of the training data;
- the training configuration and SLURM submission scripts;
- scripts and selected results for accuracy and equation-of-state analyses;
- representative Quantum ESPRESSO inputs for seven crystalline SiO₂ polymorphs;
- a small molecular-dynamics example for checking that a model can be loaded and run.

## Dataset

The training and test datasets are archived separately on Zenodo:

**[Training and Test Datasets for a MACE Interatomic Potential for SiO₂](https://doi.org/10.5281/zenodo.21531329)**

DOI: `10.5281/zenodo.21531329`

The archive contains:

- `SiO2_train.extxyz`: training data. MACE generates a validation subset internally from this file.
- `SiO2_test.extxyz`: independent test data used for the final model evaluation.

The datasets include DFT energies, atomic forces, stresses, and structural metadata for several crystalline SiO₂ polymorphs. They contain equation-of-state configurations, small-displacement configurations, and randomly distorted structures.

The original randomized 90/10 train-test partition can be reproduced with [`scripts/split_dataset.py`](scripts/split_dataset.py) using seed 123. Large datasets and generated prediction files are intentionally kept outside the Git repository.

## Repository structure

```text
macesio/
├── models/
│   ├── 25/
│   ├── 50/
│   ├── 75/
│   └── 100/
├── training/
│   ├── config/config.yml
│   └── submit_mace_gpu.cmd
├── scripts/
│   ├── split_dataset.py
│   ├── parity_by_phase.py
│   ├── error_threshold_plots.py
│   └── eos_script.py
├── evaluation/
│   └── submit_eval.cmd
├── eval_eos_dataset_size/
│   ├── eos_script_25.py
│   ├── eos_script_50.py
│   ├── eos_script_75.py
│   ├── submit_eval_25.cmd
│   ├── submit_eval_50.cmd
│   ├── submit_eval_75.cmd
│   ├── eos_ev_curves_25/
│   ├── eos_ev_curves_50/
│   └── eos_ev_curves_75/
├── quantum_espresso_inputs/
├── pseudopotentials/
├── results/
│   ├── parity_by_phase/
│   ├── error_threshold_plots/
│   └── eos_ev_curves/
└── test/
    ├── run_test.py
    ├── submit_gpu.cmd
    ├── structure.extxyz
    └── requirements_mace_env.txt
```

## Trained models

The [`models/`](models/) directory is organized by the percentage of the original training dataset used:

| Directory | Training-data fraction | Contents |
| --- | ---: | --- |
| `models/25/` | 25% | Trained model, compiled model, and training log |
| `models/50/` | 50% | Trained model, compiled model, and training log |
| `models/75/` | 75% | Trained model, compiled model, and training log |
| `models/100/` | 100% | Trained model, compiled model, and training log |

Each directory contains:

- `ch64_L1_r6.model`: trained MACE model;
- `ch64_L1_r6_compiled.model`: compiled model for inference;
- `ch64_L1_r6_run-123_train.txt`: training metrics and history.

The model name summarizes its main architectural parameters: 64 feature channels (`ch64`), a maximum message symmetry order of 1 (`L1`), and a 6 Å cutoff radius (`r6`). The 100% model is the main model; the smaller-data variants are provided for the training-set-size comparison.

## Training

The main MACE configuration is available at [`training/config/config.yml`](training/config/config.yml). It records the architecture, data paths, validation fraction, random seed, optimization settings, loss weights, and output directories.

Training was submitted to a GPU-based SLURM system with [`training/submit_mace_gpu.cmd`](training/submit_mace_gpu.cmd). Paths to datasets, environments, and output directories in the configuration or submission script may need to be adapted for another system.

## Reference Quantum ESPRESSO calculations

[`quantum_espresso_inputs/`](quantum_espresso_inputs/) contains representative Quantum ESPRESSO calculation inputs for:

- α-cristobalite;
- α-tridymite;
- β-cristobalite;
- β-quartz;
- coesite;
- quartz;
- stishovite.

The input files reference the pseudopotential filenames stored in [`pseudopotentials/`](pseudopotentials/) through `pseudo_dir='../pseudopotentials'`. These files document representative first-principles settings used to generate reference structures and data; users should verify paths, software compatibility, and computational parameters before submitting calculations on a different system.

## Evaluation and results

The repository includes scripts and selected outputs for assessing model accuracy and physical consistency:

- [`scripts/parity_by_phase.py`](scripts/parity_by_phase.py) generates energy and force parity plots and phase-resolved RMSE values;
- [`scripts/error_threshold_plots.py`](scripts/error_threshold_plots.py) identifies configurations above selected energy and force error thresholds;
- [`scripts/eos_script.py`](scripts/eos_script.py) compares DFT and MACE energy-volume curves for each phase;
- [`evaluation/submit_eval.cmd`](evaluation/submit_eval.cmd) runs `mace_eval_configs` on a GPU node;
- [`results/`](results/) contains the selected plots, CSV summaries, and energy-volume curves for the main model.

The analysis scripts expect a reference dataset named `dataset_SiO2_filtered.extxyz` and MACE predictions named `dataset_SiO2_pred.xyz` in the working directory. Adjust the constants at the beginning of each script if different filenames or locations are used.

### Effect of training-set size

[`eval_eos_dataset_size/`](eval_eos_dataset_size/) contains separate scripts, SLURM submission files, and energy-volume results for the models trained on 25%, 50%, and 75% of the available training data. The corresponding results for the 100% model are stored in [`results/eos_ev_curves/`](results/eos_ev_curves/).

Together, these outputs support a direct comparison of how the amount of training data affects the predicted energy-volume curves across the seven SiO₂ polymorphs.

## Test example

[`test/`](test/) provides a short ASE/Langevin molecular-dynamics example that can be used as a basic model-loading and inference check:

```bash
cd test
python run_test.py
```

The environment used for this example is recorded in [`test/requirements_mace_env.txt`](test/requirements_mace_env.txt). Before running it, update `model_paths` in `run_test.py` for the desired model; for example, the main model is located at `../models/100/ch64_L1_r6.model`. Select `cpu` or `cuda` according to the local installation.

## Software

The main software used in this project includes:

- Python;
- MACE and PyTorch;
- ASE;
- NumPy;
- Matplotlib;
- Quantum ESPRESSO for the reference DFT calculations.

## Citation

When using the training or test datasets, please cite:

```text
Diaz Rodriguez, H., Otero de la Roza, A., & Suárez Recio, J. (2026).
Training and Test Datasets for a MACE Interatomic Potential for SiO2
(Version 1.0) [Data set]. Zenodo.
https://doi.org/10.5281/zenodo.21531329
```
