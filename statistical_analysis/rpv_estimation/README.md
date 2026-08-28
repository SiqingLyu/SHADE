# RPV estimation workflow

This folder adds the rooftop-photovoltaic (RPV) estimation code that underlies the physical- and technical-potential quantities analysed in the manuscript.

## Runnable patch demonstration

`run_rpv_patch_demo.py` is run automatically by the parent `run_demo.py`.  It uses the real 220 × 170 Beijing-region 1-km patch in `../data/beijing_realdata_stack.tif` and verifies the core physical-potential relationship:

```text
physical potential = effective annual radiation × rooftop area
```

For each valid cell, the script derives effective annual radiation from the bundled unshaded theoretical potential and rooftop area, reconstructs dynamic, theoretical and static physical potential using the corresponding sunlit-area equivalents, calculates the dynamic–static difference ratio, and writes a summary CSV and a diagnostic figure.  This is an algebraic and file-format reproducibility test using real final analysis values; it is not a rerun of the national hourly radiation production pipeline.

Outputs are written to `../outputs/tables/rpv_patch_summary.csv` and `../outputs/figures/rpv_patch_physical_potential.png`.

## Curated original production scripts

`reference_production_scripts/` contains only the RPV scripts directly relevant to the manuscript's principal physical/technical potential analyses:

| File | Function and manuscript relevance |
| --- | --- |
| `01_national_physical_from_radiation_typearea.py` | National dynamic physical potential: accumulates hourly radiation × sunlit rooftop area by functional type (main physical-potential results). |
| `02_national_static_physical_from_radiation.py` | National static-shadow physical-potential counterpart used for dynamic–static comparisons. |
| `03_national_dynamic_technical_from_cf_typearea.py` | National dynamic technical potential: accumulates hourly capacity factor × sunlit rooftop area with the deployment and power-density factors. |
| `04_nanjing_dynamic_pipeline.py` | Nanjing master-grid dynamic pipeline feeding the physical-to-economic potential chain shown in main Fig. 5. |

These original-scale scripts retain their historical data paths and require the full aligned national/hourly input collections described in their headers.  They are provided for inspection and traceability, not as commands for the compact demo.  The many exploratory, intermediate, alternative-resolution, validation-only, and unused scripts in `Shadow_new` are intentionally excluded.

