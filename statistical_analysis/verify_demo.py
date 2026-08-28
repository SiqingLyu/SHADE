from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

for _candidate in [Path(sys.prefix) / "Library" / "share" / "gdal", Path(sys.prefix) / "share" / "gdal"]:
    if (_candidate / "gdalvrt.xsd").exists():
        os.environ.setdefault("GDAL_DATA", str(_candidate))
        break
import rasterio


ROOT = Path(__file__).resolve().parent


def main() -> None:
    sample = pd.read_csv(ROOT / "data" / "national_realdata_sample.csv")
    required_columns = {
        "longitude", "latitude", "dynamic_actual", "dynamic_theory",
        "static_physical", "building_only", "terrain_only",
        "roof_area_km2", "local_relief_m",
    }
    missing = required_columns.difference(sample.columns)
    assert not missing, f"Missing sample columns: {sorted(missing)}"
    assert len(sample) == 60000, f"Unexpected sample size: {len(sample)}"
    assert (sample.dynamic_actual > 0).all()
    assert (sample.dynamic_theory > 0).all()
    assert (sample.static_physical > 0).all()
    assert (sample.roof_area_km2 > 0).all()

    with rasterio.open(ROOT / "data" / "beijing_realdata_stack.tif") as src:
        assert src.count == 7
        assert src.crs.to_epsg() == 4326
        assert tuple(src.descriptions) == (
            "dynamic_actual", "dynamic_theory", "static_physical",
            "building_only", "terrain_only", "roof_area_km2", "local_relief_m",
        )

    expected_figures = {
        "fig1_demo_shadow_loss.png",
        "fig2_demo_dynamic_static_dr.png",
        "fig3_demo_component_diagnostic.png",
        "fig4_demo_grouped_evidence.png",
        "fig5_demo_nanjing_chain.png",
        "extended_data_validation_demo.png",
        "rpv_patch_physical_potential.png",
    }
    actual_figures = {p.name for p in (ROOT / "outputs" / "figures").glob("*.png")}
    assert expected_figures.issubset(actual_figures), "Run run_demo.py before verification."

    summary = json.loads((ROOT / "outputs" / "tables" / "demo_summary.json").read_text(encoding="utf-8"))
    assert summary["sample_cells"] == 60000
    assert summary["dr"]["n"] == 60000
    assert summary["shadow_loss_fraction"]["n"] == 60000
    rpv = pd.read_csv(ROOT / "outputs" / "tables" / "rpv_patch_summary.csv")
    assert int(rpv.loc[0, "valid_cells"]) > 0
    for col in [
        "max_abs_dynamic_reconstruction_error",
        "max_abs_theory_reconstruction_error",
        "max_abs_static_reconstruction_error",
    ]:
        # Inputs are float32 GeoTIFF values; allow one float32 rounding unit.
        assert float(rpv.loc[0, col]) < 1e-6, f"RPV reconstruction failed: {col}"
    print("PASS: inputs, equations-ready fields, GeoTIFF metadata, and expected outputs verified.")


if __name__ == "__main__":
    main()
