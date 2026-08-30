# SEASONet building-storey inference demo

This demo performs pixel-wise building-storey inference with the SEASONet model used in the manuscript. It loads the supplied epoch-65 checkpoint, processes a real four-band Sentinel-2 patch, writes georeferenced predictions and checks them against bundled numerical references on CPU.

## Verified environment and run command

The demo was verified on Windows 11 with Python 3.11.13, PyTorch 2.9.0 CPU, torchvision 0.24.0, NumPy 1.24.4, rasterio 1.4.4 and segmentation-models-pytorch 0.3.3. A GPU is not required.

Using the repository-wide environment, run from the repository root:

```bash
python storey_estimation/verify_demo.py
```

For a separate component environment, run from this directory:

```bash
conda env create -f environment.yml
conda activate seasonet-storey-demo
python verify_demo.py
```

Successful verification ends with `PASS: output matches the bundled numerical reference.`

## Model and checkpoint compatibility

- Architecture: U-Net with an SE-ResNet-50 encoder.
- Configured input channels: four.
- First-convolution shape: `(64, 4, 7, 7)`.
- Checkpoint: `weights/Best_finetune_65.tar`, epoch 65.
- Checkpoint size: 140,534,149 bytes.
- Checkpoint SHA-256: `3987b3786783c36932ba213f174401dba3fe7dbc04950fba747d3fee2955460a`.

The checkpoint, `config/Unet_61cities.yml`, model definition and bundled four-band input use the same interface.

## Input and preprocessing

`data/demo_input_4band.tif` is the centre 128 × 128 window of `Sentinel2_2020_102.0_36.3.tif`. The four source bands, data type, CRS, affine transform and band order are retained; extraction details are in `data/PROVENANCE.txt`.

Inference reproduces the production preprocessing:

1. convert values to `float32` and replace NaN/Inf;
2. set values outside `(-10000, 10000)` and values equal to 255 to zero;
3. standardize the complete patch with one mean and sample standard deviation (`ddof=1`);
4. arrange the model tensor as `(N, C, H, W)`.

Inputs must be four-band GeoTIFFs in the same band order and value convention, with height and width divisible by 32.

## Direct inference and outputs

From this directory:

```bash
python infer.py --input data/demo_input_4band.tif --checkpoint weights/Best_finetune_65.tar --output-dir output --device cpu
```

The command writes:

- `output/demo_output_raw.tif`: floating-point model output;
- `output/demo_output_rounded.tif`: rounded values clipped to `[0, 255]`;
- `output/summary.json`: hashes, shapes, descriptive statistics and software version.

Prediction rasters retain the input CRS and affine transform. `expected/` contains the numerical references used by `verify_demo.py`. The patch verifies installation and inference behavior; it is not an accuracy benchmark.
