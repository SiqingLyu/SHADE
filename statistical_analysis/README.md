# Statistical analysis demo

This package provides a compact, self-contained, real-data demonstration of the principal statistical operations supporting main Figs. 1–5 and selected Extended Data validation results in **Dynamic terrain-building shadows reshape rooftop photovoltaic potential across China**.

It also includes `rpv_estimation/`: a runnable real-data patch reconstruction of the core RPV physical-potential equation and four curated original-scale RPV production scripts relevant to the manuscript's physical, technical, dynamic–static, and Nanjing potential-chain analyses.

The national table is a deterministic subset of valid 1-km cells from the full China rasters. The Beijing GeoTIFF is a real spatial subset. The Nanjing tables and compact rasters are final analysis products. The package tests equations, validity masks, grouping, plotting, and output generation without requiring the large national production datasets.

## Quick start

### System requirements

The package was tested on Windows 11 (build 26100) with Python 3.11.13, NumPy 1.24.4, pandas 2.0.1, matplotlib 3.6.2, and rasterio 1.4.4. A GPU and other non-standard hardware are not required.

Installing the listed Python packages typically takes approximately 2–10 minutes, depending on network and package-cache speed. The complete statistical demo and verification took approximately 5 seconds on the tested computer.

From this directory:

```text
python run_demo.py
python verify_demo.py
```

From the repository root, the equivalent commands are `python statistical_analysis/run_demo.py` and `python statistical_analysis/verify_demo.py`.  The root `environment.yml` provides a single CPU environment for every SHADE demo.

Successful execution reports that 60,000 real sampled cells were processed, followed by a `PASS` verification message. Generated files are written to `outputs/figures` and `outputs/tables`.

## Definitions

- Valid cells have positive dynamic actual potential, unshaded theoretical potential, static physical potential, and rooftop area; all bundled variables must be finite.
- Dynamic–static difference ratio: `DR = (P_dynamic - P_static) / P_dynamic`.
- Dynamic shadow-loss fraction: `(P_theory - P_dynamic) / P_theory`.
- Building marginal loss: `P_terrain_only - P_dynamic`.
- Terrain marginal loss: `P_building_only - P_dynamic`.

The marginal component values are counterfactual differences. They are not constrained to be an exactly additive decomposition because terrain–building shadow interactions can occur.

## Inputs and provenance

- `data/national_realdata_sample.csv`: deterministic 60,000-cell national subset used for the main Fig. 1–4 demo statistics.
- `data/beijing_realdata_stack.tif`: seven-band real-data spatial subset with band descriptions.
- `reference_nanjing`: compact final Nanjing potential-chain outputs used for the Fig. 5 demo.
- `supplementary_validation`: final tables supporting the building-height, pybdshadow, and ArcGIS validation panels.
- `reference_scripts`: original analysis scripts corresponding to the manuscript figures.
- `rpv_estimation`: compact RPV patch demo plus the selected original production scripts; see `rpv_estimation/README.md`.
- `FIGURE_SCRIPT_DATA_MAP.csv`: figure-to-script-to-data mapping.
- `provenance/source_inventory.csv`: original source paths, file sizes, and SHA-256 hashes.
- `provenance/demo_build_metadata.json`: deterministic sampling and formula metadata.

## Expected outputs

- `fig1_demo_shadow_loss.png`
- `fig2_demo_dynamic_static_dr.png`
- `fig3_demo_component_diagnostic.png`
- `fig4_demo_grouped_evidence.png`
- `fig5_demo_nanjing_chain.png`
- `extended_data_validation_demo.png`
- `rpv_patch_physical_potential.png`
- CSV summaries and `demo_summary.json`

## Reproducibility scope

The full production workflow converts hourly radiation, terrain/building shadow masks, rooftop area, and functional land-use inputs into national rasters before the statistical analysis. Those source collections are too large for this compact package. Their locations and the full-data entry scripts are documented in the mapping and provenance files so that the bundled values remain traceable.

The demo runs on CPU and requires no network connection or model training. Required Python packages are listed in `requirements.txt`.

## Using other data

`run_demo.py` expects `data/national_realdata_sample.csv` to contain the fields `longitude`, `latitude`, `dynamic_actual`, `dynamic_theory`, `static_physical`, `building_only`, `terrain_only`, `roof_area_km2`, and `local_relief_m`. Values must follow the same units and grid-cell meaning documented in the provenance files. The Beijing GeoTIFF must contain the same seven variables in the band order recorded in its band descriptions. Nanjing Fig. 5 calculations read the final table at `reference_nanjing/tables/potential_chain_values_and_diff_ratio.csv`.

The original-scale scripts identified in `FIGURE_SCRIPT_DATA_MAP.csv` retain their historical full-data path configuration for inspection and traceability. The compact demo is the supported executable path in this repository; the national workflow requires the source collections described in the manuscript.
