# SHADE reproducibility package

This repository accompanies the manuscript *Dynamic terrain-building shadows reshape rooftop photovoltaic potential across China*. It provides compact, CPU-runnable material for users to inspect and execute the principal learned and analytical components without the full national source collections.

## Package contents

- `paper_2018/` contains the **production SHADE source used for the paper**. National building, national terrain and city production each have their own archived kernel and driver. The source hashes, run commands and regression results are in the [production guide](paper_2018/README.md). The [associated dataset](https://doi.org/10.5281/zenodo.25038264) contains the national building heights used to reconstruct the building inputs.
- `storey_estimation/`: SEASONet building-storey inference with the compatible checkpoint, a real four-band Sentinel-2 patch, expected GeoTIFF outputs, and a numerical verification script.
- `radiation_estimation/`: Stage-1 station-sequence Rs/Kd models and the Stage-2 pixel model, processed test subsets, training/inference entry points, and a data/model smoke test.
- `statistical_analysis/`: real-data demonstrations for main Figs. 1–5, selected Extended Data validation summaries, Nanjing intermediate products, and the RPV estimation workflow.

All runnable demo paths are relative to the repository. The bundled subsets verify software execution, equations, preprocessing and file handling; they are not substitutes for the full national datasets and do not reproduce the manuscript's national aggregate results.

## Quick start

Prerequisites are Git, [Git LFS](https://git-lfs.com/) and Conda on a 64-bit Windows, Linux or macOS computer. A GPU is not required.

```bash
git lfs version
git lfs install
git clone --branch public-release-demos https://github.com/SiqingLyu/SHADE.git
cd SHADE
git lfs pull
conda env create -f environment.yml
conda activate shade-demo
python run_all_demos.py
```

Successful completion ends with:

```text
PASS: all SHADE demos completed successfully.
```

The checkpoint must be downloaded by Git LFS before execution. `storey_estimation/weights/Best_finetune_65.tar` should be 140,534,149 bytes. If it is a short text pointer or cloning reports `git-lfs: command not found`, install Git LFS, open a new terminal and repeat the clone.

If the Conda environment solver is unavailable, use this equivalent installation route:

```bash
conda create -n shade-demo python=3.11 pip
conda activate shade-demo
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_all_demos.py
```

## Independent checks

After activating `shade-demo`, users may run components separately from the repository root:

```bash
python storey_estimation/verify_demo.py
python radiation_estimation/verify_installation.py
python statistical_analysis/run_demo.py
python statistical_analysis/verify_demo.py
```

The component READMEs document input conventions, outputs, validation design and optional short training/inference tests.

## Reproducibility scope

The example Sentinel-2 patch retains source georeferencing. Radiation Feather files are processed test subsets covering 1–15 August 2018. Statistical inputs include a deterministic 60,000-cell national sample, a real Beijing-region patch, compact Nanjing products and selected validation tables.

The full-resolution imagery, nationwide predictions and complete training/evaluation collections are not included because of size and third-party distribution constraints. Editorial checklist forms are submitted separately and are not executable repository content.

## License

Author-owned code in this revision is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Contact the corresponding author about commercial use outside the permitted purposes. Beijing Normal University has filed Chinese patent application 202611352483.0 concerning SHADE (inventors: Siqing Lyu and Hong Tang); the application is under substantive examination. See the [notices](NOTICE.md) for historical licences, third-party material and data terms.

## Full study workflows

[Workflows and input requirements](paper_2018/WORKFLOWS.md) cover the two height models, roof aggregation, RPV assessment, statistical analyses and figure checks. The [static-factor entry point](paper_2018/rpv/static_factors.py) reconstructs the factors on the released national domain.
