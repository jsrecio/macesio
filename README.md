# macesio

# MACE interatomic potential for SiO₂

This repository contains the files used to train and evaluate a MACE interatomic potential for silicon dioxide systems.

The project includes the trained model, training configuration, dataset splitting information, evaluation scripts and selected validation results.

## Repository structure

```text
macesio/
├── data/
│   ├── SiO2_test.extxyz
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
│   └── submit_eval.cmd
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

## Models

The `models/` directory contains:

- `ch64_L1_r6.model`: trained MACE model.
- `ch64_L1_r6_compiled.model`: compiled version of the model for inference.
- `ch64_L1_r6_run-123_train.txt`: training metrics and training history.

Intermediate training checkpoints are not included.

## Data

The test dataset is provided in:

```text
data/SiO2_test.extxyz
```

The training dataset, `SiO2_train.extxyz`, is not included in the repository because its size exceeds the standard GitHub file limit.

The validation subset was selected from the training dataset using:

```text
data/ch64_L1_r6_valid_indices_123.txt
```

The complete training dataset can be provided separately upon request.

## Training

The MACE training parameters are stored in:

```text
training/config/config.yml
```

The SLURM submission script used to run the training is:

```text
training/submit_mace_gpu.cmd
```

## Evaluation

The repository contains scripts for:

- splitting the dataset;
- evaluating the trained model;
- generating parity plots by SiO₂ phase;
- analysing errors using different thresholds;
- calculating and plotting energy-volume curves.

The main scripts are located in `scripts/`.

## Test example

A small test calculation is included in `test/`.

The test can be run using:

```bash
python test/run_test.py
```

The required Python environment is described in:

```text
test/requirements_mace_env.txt
```

## Notes

Large generated files, intermediate checkpoints and SLURM output files have not been included in the repository.
