# Two-stage radiation-estimation demo

This folder provides source code and compact processed data for users to inspect the two-stage radiation-estimation workflow described in the manuscript and Supplementary Notes 6.1.1–6.1.2 and 6.2.

## Method represented by the code

1. Stage 1 estimates hourly total shortwave radiation (`Rs`) from target-plus-neighbour meteorological-station sequences.
2. A separate Stage-1 Transformer estimates diffuse fraction (`Kd`) conditioned on Rs; diffuse radiation is reconstructed as `Rdif = Rs × Kd`.
3. Stage 2 combines satellite, reanalysis, spatial and temporal predictors to estimate pixel-level Rs and Kd, with Rdif reconstructed by the same physical relationship.

## Installation and verification

With the root `shade-demo` environment activated, run from the repository root:

```bash
python radiation_estimation/verify_installation.py
```

The verification reads every supplied Feather file and performs CPU forward passes through the Stage-1 Rs model, Stage-1 Kd model and Stage-2 model. It does not train a model or modify the input data. Successful completion ends with `PASS: radiation-estimation data and model smoke test completed.`

For a separate Python 3.8+ environment:

```bash
python -m pip install -r radiation_estimation/requirements.txt
python radiation_estimation/verify_installation.py
```

## Supplied processed subsets

| File | Rows | Date/time coverage | Purpose |
| --- | ---: | --- | --- |
| `Stage1_Rs_target.feather` | 18,815 | 1–15 August 2018 | Observed Rs targets and matched-base positions |
| `Stage1_Rs_base.feather` | 771,983 | 1–15 August 2018 | Base-station meteorological inputs for Rs |
| `Stage1_Rdif_target.feather` | 3,106 | 1–15 August 2018 | Observed Rdif targets and matched-base positions |
| `Stage1_Rdif_base.feather` | 771,983 | 1–15 August 2018 | Base inputs including expanded predicted Rs |
| `Stage2_samplebased.feather` | 598,992 | 1–15 August 2018 | Pixel-level multi-source Stage-2 samples |

`Matching_Indices` stores zero-based positions in the corresponding base table. The loaders reset the base table to a zero-based `RangeIndex` and access matches with `iloc`; positions in the processed subsets were remapped accordingly. Users can inspect examples with:

```bash
cd radiation_estimation
python stage1/inspect_matching_rows.py --dataset rs
python stage1/inspect_matching_rows.py --dataset rdif
```

## Short functional training and inference

The following commands run one epoch with a held-out-station split. They test data loading, optimization, checkpoint writing and inference; they are not intended to reproduce manuscript performance. Run them from `radiation_estimation/`:

```bash
python stage1/Rs_derived_train.py --validation station --epochs 1 --batch-size 512
python stage1/Rs_dataset_inference_all.py --checkpoint outputs/stage1/rs_station_validation/best.pth --batch-size 512

python stage1/Rdif_derived_train.py --validation station --epochs 1 --batch-size 512
python stage1/Rdif_inference_Kd_all.py --checkpoint outputs/stage1/kd_station_validation/best.pth --batch-size 512

python stage2/stage2_train_Kd.py --validation station --epochs 1 --batch-size 1024
python stage2/stage2_inference_Kd.py --checkpoint outputs/stage2/station_validation/best.pth --batch-size 1024
```

Lower the batch size if memory is insufficient. CUDA is used when available; CPU execution is supported but Stage-2 training is substantially slower.

## Validation design and objectives

The training entry points support shuffled ten-fold sample validation (`kfold`) and independent held-out-station validation (`station`). Stage-1 Rs and Stage 2 use 13 held-out stations; Stage-1 Kd/Rdif uses the five stations with diffuse-radiation observations. Held-out target observations are excluded from training, and held-out Rs stations are also removed from auxiliary training sequences. Of the 13 held-out Rs stations, 11 contribute matched observations and estimates to the independent 2018 benchmark reported in the manuscript (Supplementary Note 6.2).

Stage-1 Rs uses 17 features per station token and minimizes Rs mean squared error. Stage-1 Kd uses 18 features, sigmoid-bounds Kd, and minimizes weighted Kd mean squared error. Stage 2 uses 22 main, three spatial and eight temporal features; Softplus constrains Rs and sigmoid constrains Kd. Training reports RMSE, MAE and mean bias error.

## Reproducibility scope

The processed 15-day subset is for functional verification and is not representative of the full seasonal or national distribution. No pretrained radiation checkpoint is supplied; the inference commands use checkpoints produced by the corresponding short training commands. The complete source observations, national production inputs and national output rasters are not included.
