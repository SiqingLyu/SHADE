# 41-city training and 20-city independent test

Script: `train_41cities_holdout20_forWhole.py`

This workflow uses the 61-city dataset configured in `configs/Unet_61cities.yml`.
It reserves the following 20 cities as an independent test set.  They are from
the manuscript's 46-city product-comparison set and were selected from cities
with coverage in the comparison products (3DGloBFP, CMAB, CNBH and GABLE):

`Beijing, Changchun, Changsha, Chengdu, Fuzhou, Guiyang, Haikou, Hangzhou,
Hefei, Jinan, Kunming, Lanzhou, Nanjing, Ningbo, Shanghai, Shenyang, Suzhou,
Wuhan, Xiamen, Zhuhai`.

The remaining 41 cities are used for model development only.  For every one
of those 41 cities, 80% of valid training patches are used for training and
20% for validation.  No patch from any of the 20 held-out cities is used for
training or validation.  The split is deterministic (`--seed 33`).

Run this command from the `Unet` project root on the server:

```bash
python train_val_test/train_41cities_holdout20_forWhole.py \
  --config configs/Unet_61cities.yml \
  --dataset-root ./dataset \
  --output-root ./heldout_run \
  --epochs 100 --gpu 0 --stage all
```

If the dataset location in the YAML is correct, `--dataset-root` can be
omitted.  `--gpu 0` is optional; use the GPU index assigned by the server.
The default `--num-workers 0` and disabled pinned memory are intentional for
compatibility with the server's legacy PyTorch DataLoader implementation.
To rerun only inference from an existing best checkpoint:

```bash
python train_val_test/train_41cities_holdout20_forWhole.py \
  --config configs/Unet_61cities.yml \
  --dataset-root ./dataset \
  --output-root ./heldout_run \
  --gpu 0 --stage test
```

Expected contents of the output directory:

- `checkpoints/best_validation.tar` — checkpoint with the lowest mean
  validation loss over the 100 epochs.
- `split_manifest.json` — complete training/test city split and patch counts.
- `training_history.csv` — epoch-wise training and validation loss.
- `test_predictions_floor/<city>.tif` — georeferenced, rounded predicted
  number of storeys for each held-out city; use these files in the local
  multi-product comparison.
- `test_predictions_floor/<city>_floor_raw.tif` — unrounded float prediction.
- `test_metrics.csv` — diagnostic metrics against held-out labels.  Floor and
  metre values are both reported; metre values equal floor values multiplied by
  3.

The prediction GeoTIFFs inherit the grid, CRS and geotransform of
`Label_bk0_nodata0/<city>.tif`, so that they can be directly aligned with the
other products during the local 10-m comparison.
