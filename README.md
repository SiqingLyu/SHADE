# SHADE: reproducible estimation demos

This release accompanies *Dynamic terrain-building shadows reshape rooftop photovoltaic potential across China*.  It provides three self-contained, runnable demonstrations of the learned and analytical components used in the study:

- `storey_estimation/`: pixel-wise building-storey inference from four-band Sentinel-2 imagery using SEASONet.  It includes a real 128 × 128 GeoTIFF patch, the compatible checkpoint, expected outputs, and a CPU reproducibility check.
- `radiation_estimation/`: source code and compact processed data for the two-stage total-radiation (Rs) and diffuse-fraction (Kd) estimation workflow.  It includes a fast installation/model smoke test and optional short training/inference commands.
- `statistical_analysis/`: compact real-data reproductions of the manuscript's statistical analyses, selected validation summaries, and an RPV physical/technical-potential workflow demo.

The repository uses only relative paths.  The supplied samples demonstrate installation and execution; they are not the full national input data and cannot reproduce the study's national products or reported aggregate metrics.

## Quick start

Clone the public-release branch with Git LFS enabled, because the SEASONet checkpoint is stored with LFS:

```bash
# Install Git LFS first if `git lfs version` is not available:
# https://git-lfs.com/
git lfs version
git lfs install
git clone --branch public-release-demos https://github.com/SiqingLyu/SHADE.git
cd SHADE
git lfs pull
```

`git lfs pull` must complete before running the storey demo.  If `weights/Best_finetune_65.tar` is a small text file beginning with `version https://git-lfs.github.com/spec/v1`, Git LFS was not downloaded successfully.

If cloning fails with `git-lfs: command not found`, install Git LFS from [git-lfs.com](https://git-lfs.com/), open a new terminal, and repeat the clone command.  Git LFS is required only because the supplied checkpoint exceeds GitHub's ordinary file-size limit.

### Run every demo in one CPU environment (recommended)

The following is the complete new-user path on Windows, Linux, or macOS with Conda installed:

```bash
conda env create -f environment.yml
conda activate shade-demo
python run_all_demos.py
```

The final line is `PASS: all SHADE demos completed successfully.`  The first run may take several minutes because it installs PyTorch and geospatial packages.  A GPU is not required.

If the Conda solver is unavailable on your system, create the same environment with pip instead:

```bash
conda create -n shade-demo python=3.11 pip
conda activate shade-demo
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_all_demos.py
```

### Building-storey inference

```bash
conda env create -f storey_estimation/environment.yml
conda activate seasonet-storey-demo
python storey_estimation/verify_demo.py
```

Successful execution ends with `PASS: output matches the bundled numerical reference.`  See [storey_estimation/README.md](storey_estimation/README.md) for input convention and direct inference.

### Radiation-estimation code

Use a separate environment from the storey demo:

```bash
python -m venv .venv-radiation
# Windows PowerShell: .\.venv-radiation\Scripts\Activate.ps1
# Linux/macOS: source .venv-radiation/bin/activate
python -m pip install --upgrade pip
python -m pip install -r radiation_estimation/requirements.txt
python radiation_estimation/verify_installation.py
```

This test verifies that all compact input files can be read and that each published model performs a CPU forward pass.  Optional one-epoch training and inference commands are documented in [radiation_estimation/README.md](radiation_estimation/README.md).

### Statistical and RPV analyses

Use an environment with the dependencies declared below (it can be separate from the model environments):

```bash
python -m pip install -r statistical_analysis/requirements.txt
python statistical_analysis/run_demo.py
python statistical_analysis/verify_demo.py
```

The statistical package uses a deterministic national sample, a real Beijing 1-km patch, compact Nanjing analysis products, and selected validation tables.  Its `rpv_estimation/` folder contains a runnable physical-potential reconstruction on the Beijing patch plus four selected original-scale RPV production scripts; see [statistical_analysis/rpv_estimation/README.md](statistical_analysis/rpv_estimation/README.md).

## Data and availability

The example Sentinel-2 patch preserves source imagery georeferencing; its extraction provenance is in `storey_estimation/data/PROVENANCE.txt`.  Radiation demo tables are processed, compact test subsets from 1–15 August 2018.  They are supplied solely for functional verification.

The full-resolution imagery, nationwide prediction products, and complete train/validation/evaluation data are not included.  Users must obtain any third-party data from their original providers and comply with their applicable terms.

## Coverage of the reviewer package

This public branch fully includes the runnable building-storey, statistical/RPV, and radiation-estimation demos from `NatureCommunications_Reviewer_Materials`, with paths renamed to `storey_estimation`, `statistical_analysis`, and `radiation_estimation`.  It additionally supplies a unified verification environment and public-facing installation documentation.

The two Nature Portfolio checklist PDFs are intentionally excluded: they are editorial submission forms, rather than research software or demonstration data.  Generated cache directories are also excluded.  The public release does not include the full national input collections, nationwide predictions, or full-scale training data.

## License

The source code and author-created example artifacts are released under the [MIT License](LICENSE).  This license does not grant rights to third-party data, software, or trademarks.
