"""Run a compact, real-data RPV physical-potential reconstruction check."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "beijing_realdata_stack.tif"
OUT_FIG = ROOT / "outputs" / "figures"
OUT_TAB = ROOT / "outputs" / "tables"


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    out = np.full(numerator.shape, np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def run_demo() -> pd.DataFrame:
    """Reconstruct physical potential from the compact real-data output patch."""
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    with rasterio.open(INPUT) as src:
        dynamic, theory, static, _, _, roof_km2, _ = src.read().astype(np.float64)
        bounds = src.bounds

    valid = (
        np.isfinite(dynamic) & np.isfinite(theory) & np.isfinite(static) & np.isfinite(roof_km2)
        & (dynamic > 0) & (theory > 0) & (static > 0) & (roof_km2 > 0)
    )
    roof_m2 = roof_km2 * 1_000_000.0
    # The compact patch contains final physical-potential rasters, not the
    # full hourly radiation archive.  This derives its cell-specific effective
    # annual radiation and then applies the production equation in reverse.
    effective_radiation = _divide(theory, roof_m2)
    dynamic_sunlit_area = _divide(dynamic, effective_radiation)
    static_sunlit_area = _divide(static, effective_radiation)
    dynamic_reconstructed = effective_radiation * dynamic_sunlit_area
    theory_reconstructed = effective_radiation * roof_m2
    static_reconstructed = effective_radiation * static_sunlit_area
    dr = _divide(dynamic_reconstructed - static_reconstructed, dynamic_reconstructed)

    summary = pd.DataFrame(
        [
            {
                "valid_cells": int(valid.sum()),
                "mean_effective_annual_radiation": float(np.nanmean(effective_radiation[valid])),
                "mean_dynamic_sunlit_roof_fraction": float(np.nanmean((dynamic_sunlit_area / roof_m2)[valid])),
                "mean_static_sunlit_roof_fraction": float(np.nanmean((static_sunlit_area / roof_m2)[valid])),
                "mean_dynamic_static_difference_ratio": float(np.nanmean(dr[valid])),
                "max_abs_dynamic_reconstruction_error": float(np.nanmax(np.abs(dynamic_reconstructed[valid] - dynamic[valid]))),
                "max_abs_theory_reconstruction_error": float(np.nanmax(np.abs(theory_reconstructed[valid] - theory[valid]))),
                "max_abs_static_reconstruction_error": float(np.nanmax(np.abs(static_reconstructed[valid] - static[valid]))),
            }
        ]
    )
    summary.to_csv(OUT_TAB / "rpv_patch_summary.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    dyn_fraction = np.where(valid, dynamic_sunlit_area / roof_m2, np.nan)
    im = ax[0].imshow(dyn_fraction, extent=[bounds.left, bounds.right, bounds.bottom, bounds.top], origin="upper", cmap="viridis", vmin=0, vmax=1)
    ax[0].set(title="Dynamic sunlit-roof fraction", xlabel="Longitude", ylabel="Latitude")
    fig.colorbar(im, ax=ax[0], label="Sunlit rooftop fraction")
    vals = 100 * dr[valid]
    ax[1].hist(vals[np.isfinite(vals)], bins=40, color="#4477AA", edgecolor="white")
    ax[1].axvline(0, color="black", lw=0.8)
    ax[1].set(title="Dynamic–static RPV difference", xlabel="Difference ratio (%)", ylabel="1-km cells")
    fig.savefig(OUT_FIG / "rpv_patch_physical_potential.png", dpi=180)
    plt.close(fig)
    print(f"Completed RPV patch reconstruction using {int(valid.sum()):,} real 1-km cells.")
    return summary


if __name__ == "__main__":
    run_demo()

