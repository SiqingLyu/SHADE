# -*- coding: utf-8 -*-
"""
Compute correlation between PV loss (theory-actual) and building height intensity (Band 1) in an AOI,
with strict grid alignment (CRS/transform/shape). Produce Nature-style figures (density + trend)
and a similarity (correlation) matrix.

INPUTS
- THEORY_TIF: 1-band raster (annual theoretical PV generation, 1 km)
- ACTUAL_TIF: 1-band raster (annual actual PV generation after shadow, 1 km)
- HEIGHT_INTENSITY_TIF: multi-band raster; we ONLY use:
    Band 1 = mean building height (height intensity)
  (Band 2 variance is not used)

OUTPUTS
- OUT_DIR/
    - figures/   (all plots)
    - csv/       (tables: correlations, matrices, samples)

Dependencies:
  pip install rasterio geopandas numpy pandas matplotlib shapely
Optional (recommended for Nature-style plots):
  pip install seaborn scipy
"""

import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.windows import from_bounds
from rasterio.features import geometry_mask
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import box


# ----------------------------
# USER CONFIG
# ----------------------------
CITYNAME = "country"

THEORY_TIF = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Capacity/PV_from_CF_1km_50deployable/annual/pv_gen_theory_2018_x_PF_1km_fixstrip.tif')
ACTUAL_TIF = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Capacity/PV_from_CF_1km_50deployable/annual/pv_gen_actual_2018_x_PF_1km_fixstrip.tif')
HEIGHT_INTENSITY_TIF = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/HeightIntensity/HeightMean_VarPos_1km.tif')  # Band 1 used

OUT_DIR = fr"3.Analysis\out_loss_height_corr\{CITYNAME}"
os.makedirs(OUT_DIR, exist_ok=True)

# Put figures in a dedicated subfolder
FIG_DIR = os.path.join(OUT_DIR, "figures")
CSV_DIR = os.path.join(OUT_DIR, "csv")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

# AOI: choose ONE of the following:
# - national prefecture-level shapefile; target cities are selected by CITYNAME and the ct_name field (no selection when CITYNAME="country")
AOI_VECTOR = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '/1.SourceData//ShpRoIs//ChinaAdminDivisonSHP-master//3. City//city.shp')  # leave "" to disable
AOI_CITY_FIELD = "ct_name"
AOI_BBOX_WGS84 = None  # (minlon, minlat, maxlon, maxlat) in EPSG:4326, e.g. (109.7, 21.2, 110.7, 21.4)

# Resampling choices (continuous variables -> bilinear usually OK)
RESAMPLING_THEORY = Resampling.bilinear
RESAMPLING_ACTUAL = Resampling.bilinear

# Height intensity is a continuous variable; since it is the TEMPLATE, we read directly.
# Bilinear resampling is appropriate for mean height if TEMPLATE changes.
RESAMPLING_HEIGHT = Resampling.nearest

# Loss post-process
CLIP_NEGATIVE_LOSS_TO_ZERO = True

# Scatter sampling (avoid plotting too many points)
MAX_POINTS_FOR_SCATTER = 300000  # random downsample if too many valid pixels

# Plot clipping (robust visualization; keeps main structure, avoids extreme outliers stretching axes)
PLOT_CLIP_PERCENTILES = (1, 99)  # set None to disable, e.g. None

# Which Nature-style plots to export
DO_PLOT_HEXBIN_LOWESS = True    # recommended for huge samples
DO_PLOT_JOINT_HEX = True        # joint density + marginal
DO_PLOT_BINNED_TREND = True     # conclusion-style binned median + IQR band
DO_PLOT_SIMPLE_SCATTER = False  # optional raw scatter (usually too dense)

# Similarity matrix variables (var ignored)
MATRIX_VARS = ["height_mean", "loss", "theory", "actual"]


# ----------------------------
# UTILITIES: raster alignment
# ----------------------------
def _get_template_profile(tif_path):
    with rasterio.open(tif_path) as ds:
        prof = ds.profile.copy()
        prof.update(dtype="float32", count=1)
        return prof


def _read_as_template(src_path, template_profile, band_index=1, resampling=Resampling.bilinear, window=None):
    """
    Read src raster band, reproject/resample to template grid (crs/transform/shape).
    If already aligned, read directly (still applying window if provided).
    """
    with rasterio.open(src_path) as src:
        src_crs = src.crs
        src_transform = src.transform
        src_nodata = src.nodata

        tpl_crs = template_profile["crs"]
        tpl_transform = template_profile["transform"]
        tpl_height = template_profile["height"]
        tpl_width = template_profile["width"]

        need_reproject = (
            (src_crs != tpl_crs) or
            (src_transform != tpl_transform) or
            (src.width != tpl_width) or
            (src.height != tpl_height)
        )

        if not need_reproject:
            if window is None:
                arr = src.read(band_index).astype(np.float32)
            else:
                arr = src.read(band_index, window=window).astype(np.float32)
            return arr, src_nodata

        dst = np.full((tpl_height, tpl_width), np.nan, dtype=np.float32)

        reproject(
            source=rasterio.band(src, band_index),
            destination=dst,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=tpl_transform,
            dst_crs=tpl_crs,
            resampling=resampling,
            src_nodata=src_nodata,
            dst_nodata=np.nan,
        )

        if window is not None:
            r0 = int(window.row_off)
            c0 = int(window.col_off)
            r1 = r0 + int(window.height)
            c1 = c0 + int(window.width)
            dst = dst[r0:r1, c0:c1]

        return dst, src_nodata


def _to_nan(arr, nodata):
    out = arr.astype(np.float32, copy=False)
    if nodata is None:
        return out
    out[np.isclose(out, nodata)] = np.nan
    return out


def _load_aoi_geoms(aoi_vector_path, target_crs):
    gdf = gpd.read_file(aoi_vector_path)
    if gdf.empty:
        raise ValueError(f"AOI vector is empty: {aoi_vector_path}")
    if gdf.crs is None:
        raise ValueError("AOI vector has no CRS. Please define it before use.")

    # From national city shp: filter by CITYNAME + ct_name (if CITYNAME != country)
    cityname_s = str(CITYNAME).strip() if CITYNAME is not None else ""
    if cityname_s and (cityname_s.lower() not in ("country", "china", "全国")):
        if AOI_CITY_FIELD not in gdf.columns:
            raise ValueError(f"AOI vector missing field '{AOI_CITY_FIELD}' for city filter. Available: {list(gdf.columns)}")
        gdf2 = gdf[gdf[AOI_CITY_FIELD].astype(str).str.strip() == cityname_s]
        if gdf2.empty:
            raise ValueError(f"City not found in AOI vector: {AOI_CITY_FIELD} == '{cityname_s}'")
        gdf = gdf2

    gdf = gdf.to_crs(target_crs)
    geoms = [geom for geom in gdf.geometry if geom is not None and (not geom.is_empty)]
    if not geoms:
        raise ValueError("No valid geometries in AOI vector.")
    return geoms


def _compute_window_from_bbox(template_profile, bbox_wgs84):
    minx, miny, maxx, maxy = bbox_wgs84
    bbox_poly = gpd.GeoSeries([box(minx, miny, maxx, maxy)], crs="EPSG:4326").to_crs(template_profile["crs"])
    b = bbox_poly.total_bounds  # minx, miny, maxx, maxy in template CRS

    win = from_bounds(b[0], b[1], b[2], b[3], transform=template_profile["transform"])
    win = win.round_offsets().round_lengths()

    r0 = max(0, int(win.row_off))
    c0 = max(0, int(win.col_off))
    r1 = min(template_profile["height"], r0 + int(win.height))
    c1 = min(template_profile["width"], c0 + int(win.width))
    if (r1 <= r0) or (c1 <= c0):
        raise ValueError("AOI bbox window is empty after clipping to template raster extent.")
    return rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)


def _apply_aoi_mask(arr, template_profile, geoms, window=None):
    if window is None:
        transform = template_profile["transform"]
        out_shape = (template_profile["height"], template_profile["width"])
    else:
        transform = rasterio.windows.transform(window, template_profile["transform"])
        out_shape = (int(window.height), int(window.width))

    m = geometry_mask(
        geoms,
        invert=True,
        out_shape=out_shape,
        transform=transform,
        all_touched=False
    )
    out = arr.copy()
    out[~m] = np.nan
    return out


# ----------------------------
# UTILITIES: stats & plotting
# ----------------------------
def _safe_corr(x, y):
    """
    Pearson/Spearman/Kendall with robust fallback if scipy is absent.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    out = {}

    # Pearson
    if x.size < 3:
        out["pearson_r"] = np.nan
    else:
        xm = x - np.nanmean(x)
        ym = y - np.nanmean(y)
        denom = np.sqrt(np.nansum(xm * xm)) * np.sqrt(np.nansum(ym * ym))
        out["pearson_r"] = np.nan if denom == 0 else float(np.nansum(xm * ym) / denom)

    # Spearman/Kendall (if scipy available)
    try:
        from scipy.stats import spearmanr, kendalltau
        sp = spearmanr(x, y, nan_policy="omit")
        kd = kendalltau(x, y, nan_policy="omit")
        out["spearman_rho"] = float(sp.correlation) if sp is not None else np.nan
        out["kendall_tau"] = float(kd.correlation) if kd is not None else np.nan
    except Exception:
        out["spearman_rho"] = np.nan
        out["kendall_tau"] = np.nan

    return out


def _corr_text(x, y):
    """
    Create annotation text with r/rho and p-values if scipy is present.
    """
    try:
        from scipy.stats import pearsonr, spearmanr
        r, p = pearsonr(x, y)
        rho, p2 = spearmanr(x, y)
        return f"Pearson r={r:.3f} (p={p:.1e})\nSpearman ρ={rho:.3f} (p={p2:.1e})"
    except Exception:
        c = _safe_corr(x, y)
        return f"Pearson r={c.get('pearson_r', np.nan):.3f}\nSpearman ρ={c.get('spearman_rho', np.nan):.3f}"


def _try_import_seaborn():
    try:
        import seaborn as sns  # noqa
        return True
    except Exception:
        return False


def _set_nature_style():
    """
    Style tuned for paper figures.
    """
    seaborn_ok = _try_import_seaborn()
    if seaborn_ok:
        import seaborn as sns
        sns.set_theme(context="paper", style="ticks")

    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 600,
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,  # editable text in Illustrator
        "ps.fonttype": 42,
    })
    return seaborn_ok


def _robust_clip_df(d: pd.DataFrame, xcol: str, ycol: str, pct=(1, 99)):
    if pct is None:
        return d
    p_lo, p_hi = pct
    xlo, xhi = np.nanpercentile(d[xcol].to_numpy(), [p_lo, p_hi])
    ylo, yhi = np.nanpercentile(d[ycol].to_numpy(), [p_lo, p_hi])
    return d[(d[xcol].between(xlo, xhi)) & (d[ycol].between(ylo, yhi))]


def _plot_simple_scatter(df, xcol, ycol, outbase, max_points=300000):
    _set_nature_style()

    d = df[[xcol, ycol]].dropna()
    if PLOT_CLIP_PERCENTILES is not None:
        d = _robust_clip_df(d, xcol, ycol, pct=PLOT_CLIP_PERCENTILES)

    if len(d) > max_points:
        d = d.sample(max_points, random_state=42)

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.scatter(d[xcol], d[ycol], s=2, alpha=0.25)
    ax.set_xlabel("Mean building height (1 km)")
    ax.set_ylabel("PV loss due to shadow (theory - actual)")
    ax.text(0.02, 0.98, _corr_text(d[xcol].to_numpy(), d[ycol].to_numpy()),
            transform=ax.transAxes, ha="left", va="top")
    ax.grid(True, linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    fig.savefig(outbase + ".png")
    fig.savefig(outbase + ".pdf")
    plt.close(fig)


def _plot_hexbin_lowess(df, xcol, ycol, outbase, gridsize=60):
    seaborn_ok = _set_nature_style()
    d = df[[xcol, ycol]].dropna()

    if PLOT_CLIP_PERCENTILES is not None:
        d = _robust_clip_df(d, xcol, ycol, pct=PLOT_CLIP_PERCENTILES)

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    hb = ax.hexbin(d[xcol], d[ycol], gridsize=gridsize, bins="log")
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("log10(N)")

    # LOWESS (seaborn regplot lowess). If seaborn not available, skip trend.
    if seaborn_ok:
        import seaborn as sns
        sns.regplot(data=d, x=xcol, y=ycol, scatter=False, lowess=True, ax=ax)

    ax.set_xlabel("Mean building height (1 km)")
    ax.set_ylabel("PV loss due to shadow (theory - actual)")
    ax.text(0.02, 0.98, _corr_text(d[xcol].to_numpy(), d[ycol].to_numpy()),
            transform=ax.transAxes, ha="left", va="top")

    if seaborn_ok:
        import seaborn as sns
        sns.despine(ax=ax)

    fig.tight_layout()
    fig.savefig(outbase + ".png")
    fig.savefig(outbase + ".pdf")
    plt.close(fig)


def _plot_joint_hex(df, xcol, ycol, outbase):
    seaborn_ok = _set_nature_style()
    if not seaborn_ok:
        print("[WARN] seaborn is not available, skip jointplot.")
        return

    import seaborn as sns
    d = df[[xcol, ycol]].dropna()
    if PLOT_CLIP_PERCENTILES is not None:
        d = _robust_clip_df(d, xcol, ycol, pct=PLOT_CLIP_PERCENTILES)

    g = sns.jointplot(data=d, x=xcol, y=ycol, kind="hex", height=3.5, ratio=5, space=0.1)

    # add LOWESS on joint axis
    sns.regplot(data=d, x=xcol, y=ycol, scatter=False, lowess=True, ax=g.ax_joint)
    g.ax_joint.text(0.02, 0.98, _corr_text(d[xcol].to_numpy(), d[ycol].to_numpy()),
                    transform=g.ax_joint.transAxes, ha="left", va="top")

    g.set_axis_labels("Mean building height (1 km)", "PV loss due to shadow (theory - actual)")
    sns.despine(ax=g.ax_joint)
    g.fig.tight_layout()
    g.fig.savefig(outbase + ".png")
    g.fig.savefig(outbase + ".pdf")
    plt.close(g.fig)


def _plot_binned_trend(df, xcol, ycol, outbase, nbins=30):
    seaborn_ok = _set_nature_style()
    d = df[[xcol, ycol]].dropna()
    if PLOT_CLIP_PERCENTILES is not None:
        d = _robust_clip_df(d, xcol, ycol, pct=PLOT_CLIP_PERCENTILES)

    # quantile bins (balanced sample sizes)
    bins = pd.qcut(d[xcol], q=nbins, duplicates="drop")
    grouped_y = d.groupby(bins)[ycol]
    x_mid = d.groupby(bins)[xcol].median()
    y_med = grouped_y.median()
    y_q25 = grouped_y.quantile(0.25)
    y_q75 = grouped_y.quantile(0.75)

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.plot(x_mid, y_med, linewidth=1.2)
    ax.fill_between(x_mid, y_q25, y_q75, alpha=0.25, linewidth=0)

    ax.set_xlabel("Mean building height (1 km)")
    ax.set_ylabel("PV loss (median ± IQR)")
    ax.text(0.02, 0.98, _corr_text(d[xcol].to_numpy(), d[ycol].to_numpy()),
            transform=ax.transAxes, ha="left", va="top")

    if seaborn_ok:
        import seaborn as sns
        sns.despine(ax=ax)

    fig.tight_layout()
    fig.savefig(outbase + ".png")
    fig.savefig(outbase + ".pdf")
    plt.close(fig)


def _plot_heatmap(mat: pd.DataFrame, outbase: str, title: str):
    seaborn_ok = _set_nature_style()
    fig, ax = plt.subplots(figsize=(3.5, 3.2))

    if seaborn_ok:
        import seaborn as sns
        sns.heatmap(mat, ax=ax, annot=True, fmt=".2f", square=True, cbar=True,
                    linewidths=0.5, linecolor="white")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(outbase + ".png")
        fig.savefig(outbase + ".pdf")
        plt.close(fig)
        return

    # fallback: matplotlib imshow
    im = ax.imshow(mat.values, aspect="equal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index)
    ax.set_title(title)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(outbase + ".png")
    fig.savefig(outbase + ".pdf")
    plt.close(fig)


# ----------------------------
# MAIN
# ----------------------------
def main():
    # 1) template grid (use HEIGHT_INTENSITY_TIF as template)
    tpl = _get_template_profile(HEIGHT_INTENSITY_TIF)

    # 2) optional window from bbox (speed up for huge rasters)
    window = None
    if AOI_BBOX_WGS84 is not None:
        window = _compute_window_from_bbox(tpl, AOI_BBOX_WGS84)

    # 3) read & align rasters to template
    # Height intensity: ONLY Band 1 used
    height_mean, h_nodata = _read_as_template(
        HEIGHT_INTENSITY_TIF, tpl, band_index=1, resampling=RESAMPLING_HEIGHT, window=window
    )
    theory, t_nodata = _read_as_template(THEORY_TIF, tpl, band_index=1, resampling=RESAMPLING_THEORY, window=window)
    actual, a_nodata = _read_as_template(ACTUAL_TIF, tpl, band_index=1, resampling=RESAMPLING_ACTUAL, window=window)

    height_mean = _to_nan(height_mean, h_nodata)
    theory = _to_nan(theory, t_nodata)
    actual = _to_nan(actual, a_nodata)

    # 4) AOI mask by vector (if provided)
    if AOI_VECTOR:
        geoms = _load_aoi_geoms(AOI_VECTOR, tpl["crs"])
        height_mean = _apply_aoi_mask(height_mean, tpl, geoms, window=window)
        theory = _apply_aoi_mask(theory, tpl, geoms, window=window)
        actual = _apply_aoi_mask(actual, tpl, geoms, window=window)

    # 5) compute loss
    loss = theory - actual
    if CLIP_NEGATIVE_LOSS_TO_ZERO:
        loss = np.where(np.isnan(loss), np.nan, np.maximum(loss, 0.0)).astype(np.float32)

    # 6) flatten valid samples
    hm = height_mean.reshape(-1)
    lo = loss.reshape(-1)
    th = theory.reshape(-1)
    ac = actual.reshape(-1)

    m = np.isfinite(hm) & np.isfinite(lo) & np.isfinite(th) & np.isfinite(ac)
    hm = hm[m]; lo = lo[m]; th = th[m]; ac = ac[m]

    print(f"[INFO] valid pixels: {hm.size:,}")
    if hm.size == 0:
        raise RuntimeError("No valid pixels after alignment/masking. Check AOI, nodata, and raster overlap.")

    # 7) correlation: loss vs height_mean
    corr = _safe_corr(hm, lo)
    print("[INFO] correlation (loss vs height_mean):", corr)

    corr_path = os.path.join(CSV_DIR, "corr_loss_vs_height_mean.csv")
    pd.DataFrame([{"x": "height_mean", "y": "loss", "n": int(hm.size), **corr}]).to_csv(
        corr_path, index=False, encoding="utf-8-sig"
    )
    print(f"[OK] saved: {corr_path}")

    # 8) build dataframe for plots/matrices
    df = pd.DataFrame({
        "height_mean": hm,
        "loss": lo,
        "theory": th,
        "actual": ac,
    })

    # 9) Nature-style plots (height_mean only)
    # (Optional) downsample for plotting in some cases
    # NOTE: density-based plots can handle large N, but jointplot can be slow.
    df_plot = df.copy()
    if DO_PLOT_JOINT_HEX and len(df_plot) > max(MAX_POINTS_FOR_SCATTER, 600000):
        # keep jointplot responsive; density still meaningful
        df_plot = df_plot.sample(600000, random_state=42)
        print(f"[INFO] jointplot subsample -> {len(df_plot):,}")

    if DO_PLOT_HEXBIN_LOWESS:
        _plot_hexbin_lowess(
            df_plot, "height_mean", "loss",
            outbase=os.path.join(FIG_DIR, f"{CITYNAME}_hexbin_lowess_loss_vs_height_mean"),
            gridsize=60
        )
        print("[OK] saved hexbin+lowess figures")

    if DO_PLOT_JOINT_HEX:
        _plot_joint_hex(
            df_plot, "height_mean", "loss",
            outbase=os.path.join(FIG_DIR, f"{CITYNAME}_joint_hex_loss_vs_height_mean")
        )
        print("[OK] saved joint-hex figures (if seaborn available)")

    if DO_PLOT_BINNED_TREND:
        _plot_binned_trend(
            df_plot, "height_mean", "loss",
            outbase=os.path.join(FIG_DIR, f"{CITYNAME}_binned_trend_loss_vs_height_mean"),
            nbins=30
        )
        print("[OK] saved binned-trend figures")

    if DO_PLOT_SIMPLE_SCATTER:
        _plot_simple_scatter(
            df_plot, "height_mean", "loss",
            outbase=os.path.join(FIG_DIR, f"{CITYNAME}_scatter_loss_vs_height_mean"),
            max_points=MAX_POINTS_FOR_SCATTER
        )
        print("[OK] saved simple scatter figures")

    # 10) similarity matrix (Pearson & Spearman)
    pear = df[MATRIX_VARS].corr(method="pearson")
    spear = df[MATRIX_VARS].corr(method="spearman")

    pear_csv = os.path.join(CSV_DIR, "similarity_matrix_pearson.csv")
    spear_csv = os.path.join(CSV_DIR, "similarity_matrix_spearman.csv")
    pear.to_csv(pear_csv, encoding="utf-8-sig")
    spear.to_csv(spear_csv, encoding="utf-8-sig")
    print(f"[OK] saved: {pear_csv}")
    print(f"[OK] saved: {spear_csv}")

    _plot_heatmap(pear, os.path.join(FIG_DIR, f"{CITYNAME}_similarity_matrix_pearson"),
                  "Similarity matrix (Pearson correlation)")
    _plot_heatmap(spear, os.path.join(FIG_DIR, f"{CITYNAME}_similarity_matrix_spearman"),
                  "Similarity matrix (Spearman correlation)")
    print("[OK] saved similarity matrix figures")

    # 11) export sample points (optional, manageable size)
    sample_csv = os.path.join(CSV_DIR, "samples_loss_height_mean.csv")
    k = min(200000, len(df))
    df.sample(k, random_state=42).to_csv(sample_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] saved sample points: {sample_csv} (n={k:,})")


if __name__ == "__main__":
    main()
