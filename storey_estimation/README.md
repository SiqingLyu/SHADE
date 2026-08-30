# SEASONet building-storey inference demo

This CPU-runnable demo loads the bundled SEASONet checkpoint, predicts building-storey values from a real four-band Sentinel-2 patch, writes georeferenced outputs, and compares them with committed numerical references.

## Run

From this directory:

```bash
conda env create -f environment.yml
conda activate seasonet-storey-demo
python verify_demo.py
```

Alternatively, install the pinned packages in `requirements.txt` into a compatible Python 3.11 environment.  Successful verification ends with `PASS: output matches the bundled numerical reference.`

For the repository-wide one-command test, follow the root [README](../README.md) and run `python run_all_demos.py` from the repository root.  Before either route, ensure that `weights/Best_finetune_65.tar` was downloaded by Git LFS.

## Input and output

The supplied `data/demo_input_4band.tif` is the centre 128 × 128 window of the source Sentinel-2 scene described in `data/PROVENANCE.txt`.  Its four bands, CRS and affine transform are preserved.  The demo is an installation and reproducibility check, not a national-accuracy benchmark.

Run inference on a compatible input as follows:

```bash
python infer.py --input data/demo_input_4band.tif --checkpoint weights/Best_finetune_65.tar --output-dir output --device cpu
```

Inputs must be four-band GeoTIFFs in the training-data band order and value convention, with height and width divisible by 32.  Outputs retain the input CRS and affine transform.

## Model compatibility

- Architecture: U-Net with an SE-ResNet-50 encoder.
- Configured input channels: four.
- Checkpoint: epoch 65 (`weights/Best_finetune_65.tar`).
- The configuration and model interface are preserved in `config/Unet_61cities.yml` and `model.py`.

The implementation replaces invalid values, clips sentinel values, standardizes the complete patch with sample standard deviation (`ddof=1`), and uses NCHW tensor layout.
