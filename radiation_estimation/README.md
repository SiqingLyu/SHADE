# Two-stage radiation-estimation demo

This folder implements the sequential sparse-to-dense workflow used in the study:

1. Stage 1 estimates total shortwave radiation (Rs) and then diffuse fraction (Kd) from target-plus-neighbour meteorological-station sequences.  Diffuse radiation is reconstructed as `Rdif = Rs × Kd`.
2. Stage 2 maps pixel-level Rs and Kd from Himawari-8, ERA5, MERRA-2, spatial, and temporal predictors; Rdif is reconstructed with the same relationship.

## Installation and fast test

From the repository root, create a Python 3.8+ environment and install this folder's dependencies:

```bash
python -m pip install -r radiation_estimation/requirements.txt
python radiation_estimation/verify_installation.py
```

The smoke test reads every bundled Feather file and executes forward passes through each model on CPU.  It does not train models or modify data.

Alternatively, the root `environment.yml` installs all three SHADE demos in one Python 3.11 CPU environment; run `python run_all_demos.py` from the repository root after activation.

## Optional functional training demo

Run these commands from `radiation_estimation/`.  They use one epoch and a held-out-station split to verify loading, optimization, checkpoint writing, and inference.  They are not intended to reproduce manuscript performance.

```bash
python stage1/Rs_derived_train.py --validation station --epochs 1 --batch-size 512
python stage1/Rs_dataset_inference_all.py --checkpoint outputs/stage1/rs_station_validation/best.pth --batch-size 512

python stage1/Rdif_derived_train.py --validation station --epochs 1 --batch-size 512
python stage1/Rdif_inference_Kd_all.py --checkpoint outputs/stage1/kd_station_validation/best.pth --batch-size 512

python stage2/stage2_train_Kd.py --validation station --epochs 1 --batch-size 1024
python stage2/stage2_inference_Kd.py --checkpoint outputs/stage2/station_validation/best.pth --batch-size 1024
```

Lower the batch size if memory is insufficient.  The code uses CUDA when available and otherwise falls back to CPU; Stage 2 training is substantially faster with a GPU.

## Included data and limitations

`demo_data/` contains processed compact test subsets for 1–15 August 2018.  The five Feather tables are sufficient to exercise the published loaders and train/inference entry points.  They do not represent the full national data distribution and must not be used to reproduce reported national metrics.

The complete input datasets and national prediction pipeline are intentionally not distributed.  Third-party source data must be obtained from their respective providers.

## Layout

```text
demo_data/    compact processed test inputs
stage1/       station-sequence Transformer implementations and commands
stage2/       pixel-level residual MLP implementation and commands
```
