from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

for _candidate in [Path(sys.prefix) / "Library" / "share" / "gdal", Path(sys.prefix) / "share" / "gdal"]:
    if (_candidate / "gdalvrt.xsd").exists():
        os.environ.setdefault("GDAL_DATA", str(_candidate))
        break
import rasterio

from rpv_estimation.run_rpv_patch_demo import run_demo as run_rpv_patch_demo


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT_FIG = ROOT / "outputs" / "figures"
OUT_TAB = ROOT / "outputs" / "tables"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_TAB.mkdir(parents=True, exist_ok=True)


def qsummary(values: pd.Series) -> dict[str, float]:
    return {
        "n": int(values.notna().sum()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "p05": float(values.quantile(0.05)),
        "p25": float(values.quantile(0.25)),
        "p75": float(values.quantile(0.75)),
        "p95": float(values.quantile(0.95)),
    }


def load_and_calculate() -> pd.DataFrame:
    df = pd.read_csv(DATA / "national_realdata_sample.csv")
    valid = (
        np.isfinite(df.select_dtypes(include=[np.number])).all(axis=1)
        & (df.dynamic_actual > 0)
        & (df.dynamic_theory > 0)
        & (df.static_physical > 0)
        & (df.roof_area_km2 > 0)
    )
    df = df.loc[valid].copy()
    df["shadow_loss"] = df.dynamic_theory - df.dynamic_actual
    df["shadow_loss_fraction"] = df.shadow_loss / df.dynamic_theory
    # Same definition and denominator as the original DR script.
    df["dr"] = (df.dynamic_actual - df.static_physical) / df.dynamic_actual
    # Marginal reductions relative to the single-shadow-counterfactual rasters.
    df["building_marginal_loss"] = df.terrain_only - df.dynamic_actual
    df["terrain_marginal_loss"] = df.building_only - df.dynamic_actual
    df["dominant_shadow"] = np.where(df.building_marginal_loss >= df.terrain_marginal_loss, "Building", "Terrain")
    df["density_group"] = pd.qcut(df.roof_area_km2, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    relief_nonzero = df.local_relief_m.where(df.local_relief_m > 0)
    df["relief_group"] = pd.qcut(relief_nonzero, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    return df


def figure1(df: pd.DataFrame) -> None:
    with rasterio.open(DATA / "beijing_realdata_stack.tif") as src:
        actual = src.read(1).astype(float)
        theory = src.read(2).astype(float)
        bounds = src.bounds
    loss_pct = np.full_like(theory, np.nan, dtype=float)
    np.divide(100 * (theory - actual), theory, out=loss_pct, where=theory > 0)
    loss_pct[(loss_pct < -5) | (loss_pct > 100)] = np.nan
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    im = ax[0].imshow(loss_pct, extent=[bounds.left, bounds.right, bounds.bottom, bounds.top], origin="upper", cmap="magma", vmin=0, vmax=np.nanpercentile(loss_pct, 95))
    ax[0].set(title="Beijing-region dynamic shadow loss", xlabel="Longitude", ylabel="Latitude")
    fig.colorbar(im, ax=ax[0], label="Loss relative to unshaded theory (%)")
    vals = 100 * df.shadow_loss_fraction
    ax[1].hist(vals[(vals >= 0) & (vals <= vals.quantile(0.99))], bins=45, color="#3B82A0", edgecolor="white")
    ax[1].set(title="National real-data demo sample", xlabel="Dynamic shadow loss (%)", ylabel="Sampled 1-km cells")
    fig.savefig(OUT_FIG / "fig1_demo_shadow_loss.png", dpi=180)
    plt.close(fig)


def figure2(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    dr_pct = 100 * df.dr
    lim = np.nanpercentile(np.abs(dr_pct), 98)
    sc = ax[0].scatter(df.longitude, df.latitude, c=dr_pct, s=2, cmap="RdBu_r", vmin=-lim, vmax=lim, rasterized=True)
    ax[0].set(title="Dynamic–static difference ratio", xlabel="Longitude", ylabel="Latitude")
    fig.colorbar(sc, ax=ax[0], label="DR (%)")
    groups = df.groupby("density_group", observed=True).dr.agg(["median", "mean", "count"])
    ax[1].bar(groups.index.astype(str), 100 * groups["median"], color="#D98B5F")
    ax[1].axhline(0, color="black", lw=0.8)
    ax[1].set(title="DR by roof-density quartile", xlabel="Roof-density group", ylabel="Median DR (%)")
    fig.savefig(OUT_FIG / "fig2_demo_dynamic_static_dr.png", dpi=180)
    plt.close(fig)
    groups.to_csv(OUT_TAB / "fig2_dr_by_density.csv")


def figure3(df: pd.DataFrame) -> None:
    b = np.clip(df.building_marginal_loss.to_numpy(), 0, None)
    t = np.clip(df.terrain_marginal_loss.to_numpy(), 0, None)
    denom = b + t
    b_share = np.divide(b, denom, out=np.full_like(b, np.nan), where=denom > 0)
    summary = pd.DataFrame(
        {
            "component": ["Building marginal effect", "Terrain marginal effect"],
            "mean_share": [np.nanmean(b_share), np.nanmean(1 - b_share)],
            "sum_marginal_loss": [np.nansum(b), np.nansum(t)],
        }
    )
    counts = df.dominant_shadow.value_counts(normalize=True).reindex(["Building", "Terrain"]).fillna(0)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    ax[0].bar(summary.component, 100 * summary.mean_share, color=["#4477AA", "#CC6677"])
    ax[0].set(ylabel="Mean share of positive marginal loss (%)", title="Component diagnostic")
    ax[0].tick_params(axis="x", rotation=15)
    ax[1].bar(counts.index, 100 * counts.values, color=["#4477AA", "#CC6677"])
    ax[1].set(ylabel="Sampled cells (%)", title="Dominant marginal shadow effect")
    fig.savefig(OUT_FIG / "fig3_demo_component_diagnostic.png", dpi=180)
    plt.close(fig)
    summary.to_csv(OUT_TAB / "fig3_component_summary.csv", index=False)


def figure4(df: pd.DataFrame) -> None:
    density = df.groupby("density_group", observed=True).dr.median() * 100
    relief = df.dropna(subset=["relief_group"]).groupby("relief_group", observed=True).dr.median() * 100
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    ax[0].plot(density.index.astype(str), density.values, marker="o", color="#4477AA")
    ax[0].axhline(0, color="0.4", lw=0.8)
    ax[0].set(title="Building-density gradient", xlabel="Roof-density quartile", ylabel="Median DR (%)")
    ax[1].plot(relief.index.astype(str), relief.values, marker="o", color="#228833")
    ax[1].axhline(0, color="0.4", lw=0.8)
    ax[1].set(title="Terrain-relief gradient", xlabel="Positive-relief quartile", ylabel="Median DR (%)")
    fig.savefig(OUT_FIG / "fig4_demo_grouped_evidence.png", dpi=180)
    plt.close(fig)
    pd.concat([density.rename("density_median_dr_percent"), relief.rename("relief_median_dr_percent")], axis=1).to_csv(OUT_TAB / "fig4_grouped_dr.csv")


def figure5() -> None:
    source = ROOT / "reference_nanjing" / "tables" / "potential_chain_values_and_diff_ratio.csv"
    df = pd.read_csv(source)
    total = df[df.group == "total"].copy()
    stages = [s for s in ["physical", "technical", "deployable", "revenue"] if s in set(total.stage)]
    total = total.set_index("stage").loc[stages].reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    colors = ["#4477AA" if v >= 0 else "#CC6677" for v in total.diff_ratio_percent]
    ax.bar(total.stage.str.capitalize(), total.diff_ratio_percent, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set(title="Nanjing potential-chain dynamic–static difference", ylabel="Difference ratio (%)")
    fig.savefig(OUT_FIG / "fig5_demo_nanjing_chain.png", dpi=180)
    plt.close(fig)
    df.to_csv(OUT_TAB / "fig5_nanjing_chain_values.csv", index=False)


def extended_data_validation() -> None:
    base = ROOT / "supplementary_validation"
    height = pd.read_csv(base / "building_height" / "overall_product_metrics.csv")
    pybd = pd.read_csv(base / "pybdshadow" / "all_city_time_shadow_metrics.csv", low_memory=False)
    arc_rows = []
    for path in sorted((base / "arcgis").glob("metrics_*.csv")):
        long = pd.read_csv(path)
        values = dict(zip(long.metric, long.value))
        arc_rows.append({"case": path.stem.replace("metrics_", ""), "OA": float(values["OA"]), "F1": float(values["F1_shadow"]), "IoU": float(values["IoU_shadow"])})
    arc = pd.DataFrame(arc_rows)

    fig, ax = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    h = height.sort_values("MAE")
    ax[0].bar(h.Product, h.MAE, color=["#4477AA" if x == "Ours" else "#BBBBBB" for x in h.Product])
    ax[0].set(title="Extended Data Fig. 4", ylabel="Building-height MAE (m)")
    ax[0].tick_params(axis="x", rotation=35)

    non_noon = pybd[pybd.hour_local.isin([9, 10, 14, 15])]
    ax[1].boxplot([non_noon.overall_accuracy.dropna(), non_noon.f1_shadow.dropna(), non_noon.iou_shadow.dropna()], labels=["OA", "F1", "IoU"], showfliers=False)
    ax[1].set(title="Extended Data Fig. 6\nPybdshadow non-noon cases", ylabel="Score", ylim=(0, 1.02))

    x = np.arange(len(arc))
    width = 0.25
    for i, metric in enumerate(["OA", "F1", "IoU"]):
        ax[2].bar(x + (i - 1) * width, arc[metric], width, label=metric)
    ax[2].set_xticks(x, arc.case, rotation=25)
    ax[2].set(title="Extended Data Fig. 8\nArcGIS terrain-shadow cases", ylabel="Score", ylim=(0, 1.02))
    ax[2].legend(frameon=False)
    fig.savefig(OUT_FIG / "extended_data_validation_demo.png", dpi=180)
    plt.close(fig)

    height.to_csv(OUT_TAB / "ed4_building_height_metrics.csv", index=False)
    pybd[["city", "month", "hour_local", "overall_accuracy", "f1_shadow", "iou_shadow"]].to_csv(OUT_TAB / "ed6_pybdshadow_metrics_compact.csv", index=False)
    arc.to_csv(OUT_TAB / "ed8_arcgis_metrics.csv", index=False)


def main() -> None:
    df = load_and_calculate()
    figure1(df)
    figure2(df)
    figure3(df)
    figure4(df)
    figure5()
    extended_data_validation()
    run_rpv_patch_demo()
    summary = {
        "sample_cells": int(len(df)),
        "dr": qsummary(df.dr),
        "shadow_loss_fraction": qsummary(df.shadow_loss_fraction),
        "formulae": {
            "DR": "(dynamic_actual - static_physical) / dynamic_actual",
            "shadow_loss_fraction": "(dynamic_theory - dynamic_actual) / dynamic_theory",
            "building_marginal_loss": "terrain_only - dynamic_actual",
            "terrain_marginal_loss": "building_only - dynamic_actual",
        },
    }
    (OUT_TAB / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Completed statistical demo using {len(df):,} real sampled cells.")
    print(f"Figures: {OUT_FIG}")
    print(f"Tables:  {OUT_TAB}")


if __name__ == "__main__":
    main()
