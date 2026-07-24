```markdown
# MACE interatomic potential for SiO₂

This repository contains the files used to train, evaluate, and test a MACE machine-learning interatomic potential for silicon dioxide (SiO₂).

MACE (Message Passing Atomic Cluster Expansion) is an equivariant machine-learning framework for atomistic simulations. It is designed to reproduce reference energies and forces obtained from first-principles calculations while enabling simulations at a substantially lower computational cost.

The project includes the trained model, training configuration, data-splitting information, evaluation scripts, selected validation results, and a small example used to verify that the potential can be loaded and executed correctly.

## Dataset

The training and test datasets are archived separately on Zenodo:

[Access the SiO₂ dataset on Zenodo](https://doi.org/10.5281/zenodo.21531329)

**DOI:** `10.5281/zenodo.21531329`

The deposited files are:

- `SiO2_train.extxyz`: training dataset. A validation subset is generated internally from this file during MACE training.
- `SiO2_test.extxyz`: independent test dataset used for the final evaluation of the model.

The datasets contain DFT energies, atomic forces, and structural information for several crystalline SiO₂ polymorphs. They include equation-of-state configurations, small-displacement configurations, and randomly distorted structures.

## Repository structure

```text
macesio/
├── data/
│   └── ch64_L1_r6_valid_indices_123.txt
│
├── models/
│   ├── ch64_L1_r6.model
│   ├── ch64_L1_r6_compiled.model
│   └── ch64_L1_r6_run-123_train.txt
│
├── training/
│   ├── config/
│   │   └── config.yml
│   └── submit_mace_gpu.cmd
│
├── scripts/
│   ├── split_dataset.py
│   ├── parity_by_phase.py
│   ├── error_threshold_plots.py
│   └── eos_script.py
│
├── evaluation/
│   ├── submit_eval.cmd
│   └── eos_dataset_size/
│       ├── eos_script_25.py
│       ├── eos_script_50.py
│       ├── eos_script_75.py
│       ├── submit_eval_25.cmd
│       ├── submit_eval_50.cmd
│       ├── submit_eval_75.cmd
│       ├── eos_ev_curves_25/
│       ├── eos_ev_curves_50/
│       └── eos_ev_curves_75/
│
├── results/
│   ├── parity_by_phase/
│   ├── error_threshold_plots/
│   └── eos_ev_curves/
│
└── test/
    ├── run_test.py
    ├── submit_gpu.cmd
    ├── structure.extxyz
    └── requirements_mace_env.txt
```

## Trained models

The `models/` directory contains:

- `ch64_L1_r6.model`: trained MACE model.
- `ch64_L1_r6_compiled.model`: compiled version of the model intended for inference.
- `ch64_L1_r6_run-123_train.txt`: training metrics and training history.

The model name describes the main architectural parameters:

- `ch64`: 64 feature channels.
- `L1`: maximum message symmetry order of 1.
- `r6`: cutoff radius of 6 Å.

Intermediate checkpoints and temporary training files are not included.

## Training configuration

The MACE training parameters are stored in:

```text
training/config/config.yml
```

The configuration defines the model architecture, dataset paths, validation split, random seed, optimization settings, loss-function weights, and output directories.

The SLURM submission script used to launch training on a GPU-based computing system is:

```text
training/submit_mace_gpu.cmd
```

The validation subset was selected from the training dataset using the indices stored in:

```text
data/ch64_L1_r6_valid_indices_123.txt
```

## Evaluation

The repository contains scripts and selected results for evaluating the accuracy and physical consistency of the trained model.

The evaluation includes:

- parity plots comparing MACE and DFT energies and forces;
- error analysis separated by SiO₂ phase;
- identification of configurations with comparatively large prediction errors;
- calculation of energy-volume curves for several SiO₂ polymorphs;
- comparison of models trained using different fractions of the available training data.

### Energy-volume curves

The equation-of-state evaluation compares the energy predicted by MACE as a function of volume for several SiO₂ phases.

The standard EOS script is:

```text
scripts/eos_script.py
```

The corresponding results are stored in:

```text
results/eos_ev_curves/
```

### Effect of training-set size

The `evaluation/eos_dataset_size/` directory contains separate evaluations for models trained using 25%, 50%, and 75% of the original training dataset.

The directories:

```text
eos_ev_curves_25/
eos_ev_curves_50/
eos_ev_curves_75/
```

contain the corresponding energy-volume plots for the different SiO₂ polymorphs. These calculations were performed to assess how reducing the amount of training data affects the model predictions.

The associated Python and SLURM submission scripts are included in the same directory.

## Test example

The `test/` directory contains a small example used to verify that the trained potential can be loaded and executed correctly.

The example includes a structural relaxation and a short atomic trajectory. It is intended as a basic functionality check rather than a complete validation of the model.

The test can be run using:

```bash
python test/run_test.py
```

The required Python environment is described in:

```text
test/requirements_mace_env.txt
```

Depending on the local installation, the model path or input structure path may need to be adjusted in `run_test.py`.

## Requirements

The main tools used in this project include:

- Python
- MACE
- PyTorch
- ASE
- NumPy
- Matplotlib

The exact environment used for the test example is documented in:

```text
test/requirements_mace_env.txt
```

## Notes

Large datasets are archived on Zenodo rather than stored directly in this repository.

Generated prediction files, intermediate training checkpoints, temporary files, and SLURM `.log` and `.err` outputs are not included unless they are required to interpret the final results.

## Citation

When using the training or test datasets, please cite:

```text
Diaz Rodriguez, H., Otero de la Roza, A., & Suárez Recio, J. (2026).
Training and Test Datasets for a MACE Interatomic Potential for SiO2
(Version 1.0) [Data set]. Zenodo.
https://doi.org/10.5281/zenodo.21531329
```
```
