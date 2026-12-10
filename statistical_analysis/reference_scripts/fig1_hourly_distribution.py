# -*- coding: utf-8 -*-
"""
Dekad hourly stats: mean CF and mean shadow-loss roof area vs UTC hour (0-23),
using CF>0 as effective mask within a chosen ROI.

UPDATED:
- CF maps are at 0.05° resolution (not 1km). For computation, each hourly CF raster
  is resampled (reproject+resample) onto the *masked 1km template grid* (roof_total)
  before building CF_mean and the CF>0 mask.

Inputs:
1) Dekad hourly valid roof area rasters (1km), organized as:
   {area_root}/{month}/{day_folder}/{HH}_valid_area.tif
   e.g. ...\OverallArea\1\5\00_valid_area.tif
2) Static total roof area raster (1km):
   ...\OverallArea\Annual\2018_roof_area_total.tif
3) Hourly CF rasters (0.05°), named:
   {cf_root}\YYYYMMDDHH_CF.tif
   Missing file => treat as all-zero CF for that datetime.

Computation (for each UTC hour):
- Determine dekad date range from (year, month, day_folder).
- For each day in dekad: read CF(0.05°) -> resample to 1km template -> accumulate.
  Missing file => 0 contribution (still counted in denominator).
- CF_mean: pixelwise mean across dekad days.
- Compute loss raster for the dekad hour: loss = roof_total - valid_area.
- Effective mask: CF_mean > 0.
- Output y-values: mean(CF_mean[mask]) and mean(loss[mask]).

Outputs:
- PNG line plot: mean CF vs hour
- PNG line plot: mean loss vs hour
- CSV time series
"""

import os
import argparse
import calendar
from datetime import date, timedelta

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.warp import reproject
from rasterio.enums import Resampling
import matplotlib.pyplot as plt


def _setup_matplotlib_chinese():
    """Best-effort Chinese font setup for matplotlib."""
    try:
        from matplotlib import rcParams
        from matplotlib import font_manager

        # Common Chinese fonts (Windows/macOS/Linux). We pick the first available.
        preferred = [
            "Microsoft YaHei",
            "SimHei",
            "PingFang SC",
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            "WenQuanYi Zen Hei",
        ]
        available = {f.name for f in font_manager.fontManager.ttflist}
        chosen = None
        for name in preferred:
            if name in available:
                chosen = name
                break

        # Even if we didn't find a perfect match, keep a sensible sans-serif fallback.
        if chosen is not None:
            rcParams["font.sans-serif"] = [chosen] + rcParams.get("font.sans-serif", [])
        rcParams["axes.unicode_minus"] = False
    except Exception:
        # Don't fail plotting just because font detection failed.
        pass


def _smooth_1d_with_nans(y: np.ndarray, window: int = 3) -> np.ndarray:
    """Moving-average smoothing that preserves NaN gaps (segments smoothed independently)."""
    y = np.asarray(y, dtype=np.float64)
    if window is None or window <= 1:
        return y.astype(np.float64)
    if window % 2 == 0:
        window += 1  # enforce odd

    out = y.copy()
    finite = np.isfinite(y)
    if not finite.any():
        return out

    # Smooth contiguous finite segments separately
    idx = np.where(finite)[0]
    # Find breaks
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]

    kernel = np.ones(window, dtype=np.float64) / float(window)
    for s, e in zip(starts, ends):
        seg = y[s:e + 1]
        if seg.size < window:
            continue
        sm = np.convolve(seg, kernel, mode="same")
        out[s:e + 1] = sm
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Dekad hourly CF & shadow-loss stats in ROI (UTC 0-23).")

    # Paths
    p.add_argument("--area_root", type=str,
                   default=os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v2_utc_EULUC/OverallArea'),
                   help=r"Root of dekad hourly valid_area folders, e.g. ...\OverallArea")
    p.add_argument("--roof_total_tif", type=str,
                   default=os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v2_utc_EULUC/OverallArea/Annual/2018_roof_area_total.tif'),
                   help=r"Static roof total area tif, e.g. ...\Annual\2018_roof_area_total.tif")
    p.add_argument("--cf_root", type=str,
                   default=os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Capacity/CF_maps'),
                   help=r"Root folder for hourly CF tifs (0.05°), e.g. 2.Statistic\Capacity\CF_maps")

    # Dekad identification
    p.add_argument("--year", type=int, default=2018, help="Year for CF files (YYYYMMDDHH).")
    p.add_argument("--month", type=int, default=1, help="Month folder (1-12) under area_root.")
    p.add_argument("--day_folder", type=int, default=5,
                   help="Day folder under area_root/month, e.g. 5/15/25 (usually dekad markers).")

    # ROI
    p.add_argument("--roi_shp", type=str,
                   default=os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '1.SourceData/ShpRoIs/ChinaAdminDivisonSHP-master/3. City/city.shp'),
                   help=r"ROI shapefile path. e.g. ...\3. City\city.shp or ...\1. Country\country.shp")
    p.add_argument("--roi_field", type=str, default="ct_name",
                   help="Field name to select ROI feature (default: ct_name).")
    p.add_argument("--roi_name", type=str,
                   default="北京城区",
                   help="Feature value for roi_field (an urban-district name in the boundary data). If not found, all features are used.")
    p.add_argument("--all_touched", action="store_true",
                   help="Use all_touched=True when masking rasters (default False).")

    # CF resampling options
    p.add_argument("--cf_resampling", type=str, default="bilinear",
                   choices=["nearest", "bilinear", "average"],
                   help="Resampling method for CF (0.05° -> 1km). Default bilinear.")
    p.add_argument("--cf_fill_value", type=float, default=0.0,
                   help="Fill value for areas with no CF coverage after reprojection/resampling (default 0).")

    # Output
    p.add_argument("--out_dir", type=str,
                   default=os.path.join(os.environ.get('SHADE_DRIVE_D', os.environ.get('SHADE_DATA_ROOT', '.')), 'PythonProjects/ShadowAnalysis/Main_truearea/Analysis/Shadows/hourly_results'),
                   help="Output directory for figures and CSV.")
    p.add_argument("--loss_clip_nonnegative", action="store_true",
                   help="Optionally clip loss<0 to 0 (if valid_area slightly > roof_total due to artifacts).")

    # Plot options
    p.add_argument("--smooth_window", type=int, default=0,
                   help="Moving-average window for smoothing lines (odd integer, default 3).")
    p.add_argument("--fill_alpha", type=float, default=0.25,
                   help="Alpha for under-line area fill in overlay plot (default 0.25).")

    return p.parse_args()


def dekad_date_range(year: int, month: int, day_folder: int):
    """Infer dekad range from the 'day_folder' convention."""
    last_day = calendar.monthrange(year, month)[1]
    if day_folder == 5:
        d0, d1 = 1, min(10, last_day)
    elif day_folder == 15:
        d0, d1 = 11, min(20, last_day)
    elif day_folder == 25:
        d0, d1 = 21, last_day
    else:
        d0 = max(1, day_folder - 4)
        d1 = min(last_day, day_folder + 5)

    start = date(year, month, d0)
    end = date(year, month, d1)
    return start, end


def load_roi_geoms(roi_shp: str, roi_field: str, roi_name: str):
    gdf = gpd.read_file(roi_shp)
    if roi_field in gdf.columns:
        sel = gdf[gdf[roi_field].astype(str) == str(roi_name)]
        if len(sel) == 0:
            sel = gdf  # fallback
    else:
        sel = gdf  # fallback

    sel = sel[~sel.geometry.is_empty & sel.geometry.notnull()].copy()
    if len(sel) == 0:
        raise ValueError("No valid geometry found in ROI shapefile selection.")
    return sel


def masked_read(raster_path: str, roi_gdf: gpd.GeoDataFrame, all_touched: bool):
    """
    Read raster clipped by ROI geometry. Returns (arr, meta, nodata).
    arr is float32 with np.nan for nodata.
    """
    with rasterio.open(raster_path) as src:
        roi_proj = roi_gdf
        if roi_gdf.crs is None:
            raise ValueError("ROI shapefile has no CRS; please define CRS before use.")
        if src.crs is None:
            raise ValueError(f"Raster CRS missing: {raster_path}")
        if roi_gdf.crs != src.crs:
            roi_proj = roi_gdf.to_crs(src.crs)

        geoms = [geom.__geo_interface__ for geom in roi_proj.geometry]
        out, out_transform = rio_mask(
            src, geoms, crop=True, all_touched=all_touched, filled=True, nodata=src.nodata
        )
        arr = out[0].astype(np.float32)

        nodata = src.nodata
        if nodata is not None:
            arr[arr == nodata] = np.nan
        arr[np.isinf(arr)] = np.nan

        meta = src.meta.copy()
        meta.update({
            "height": arr.shape[0],
            "width": arr.shape[1],
            "transform": out_transform
        })
    return arr, meta, nodata


def _get_resampling(method: str):
    if method == "nearest":
        return Resampling.nearest
    if method == "average":
        return Resampling.average
    return Resampling.bilinear


def read_cf_resample_to_template(cf_path: str, template_meta: dict, fill_value: float, resampling: Resampling):
    """
    Read a 0.05° CF raster and reproject/resample to the (masked) 1km template grid.
    Output dtype float32, with fill_value used where source has no data/coverage.
    """
    dst_h = template_meta["height"]
    dst_w = template_meta["width"]
    dst_transform = template_meta["transform"]
    dst_crs = template_meta["crs"]

    dst = np.full((dst_h, dst_w), fill_value, dtype=np.float32)

    with rasterio.open(cf_path) as src:
        if src.crs is None:
            raise ValueError(f"CF raster CRS missing: {cf_path}")
        src_arr = src.read(1).astype(np.float32)

        # If CF has nodata, pass it; otherwise leave as None (reproject will use all values)
        src_nodata = src.nodata

        reproject(
            source=src_arr,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            src_nodata=src_nodata,
            dst_nodata=fill_value,
            resampling=resampling,
        )

    # Ensure finite
    dst = np.where(np.isfinite(dst), dst, fill_value).astype(np.float32)
    return dst


def build_cf_mean_for_hour(cf_root: str, year: int, dates: list, hour: int,
                           template_meta: dict, template_valid_mask: np.ndarray,
                           resampling: Resampling, fill_value: float):
    """
    Pixelwise mean CF over 'dates' at a fixed hour.
    CF rasters are 0.05°; each is resampled onto template grid before accumulation.
    Missing file => treated as fill_value everywhere (default 0) and still counted in denominator.
    """
    hhs = f"{hour:02d}"
    sum_arr = np.zeros((template_meta["height"], template_meta["width"]), dtype=np.float32)

    for d in dates:
        ymd = d.strftime("%Y%m%d")
        cf_path = os.path.join(cf_root, f"{ymd}{hhs}_CF.tif")
        if not os.path.exists(cf_path):
            continue  # missing => 0 contribution
        cf_1k = read_cf_resample_to_template(cf_path, template_meta, fill_value=fill_value, resampling=resampling)
        sum_arr += cf_1k

    denom = float(len(dates)) if len(dates) > 0 else 1.0
    cf_mean = sum_arr / denom

    # Force outside-ROI (template nodata) to NaN so it never enters masks
    cf_mean = cf_mean.astype(np.float32)
    cf_mean[~template_valid_mask] = np.nan
    return cf_mean


def safe_mean(arr: np.ndarray, mask: np.ndarray):
    v = arr[mask]
    if v.size == 0:
        return 0.0  # no CF>0 pixels => define as 0
    return float(np.nanmean(v))


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Determine dekad dates
    start, end = dekad_date_range(args.year, args.month, args.day_folder)
    n_days = (end - start).days + 1
    dates = [start + timedelta(days=i) for i in range(n_days)]

    # ROI
    roi_gdf = load_roi_geoms(args.roi_shp, args.roi_field, args.roi_name)

    # Read roof_total once (masked) -> this defines the 1km template grid (cropped bbox)
    roof_total_arr, roof_meta, _ = masked_read(args.roof_total_tif, roi_gdf, all_touched=args.all_touched)
    roof_total_arr = np.where(np.isfinite(roof_total_arr), roof_total_arr, np.nan).astype(np.float32)
    template_valid_mask = np.isfinite(roof_total_arr)

    # Template meta must contain CRS for reproject
    if "crs" not in roof_meta or roof_meta["crs"] is None:
        raise ValueError("Template (roof_total) raster has no CRS in metadata; cannot resample CF.")

    resampling = _get_resampling(args.cf_resampling)

    hours = list(range(24))
    y_cf = []
    y_loss = []
    y_cf_pos_count = []

    for hh in hours:
        hh_str = f"{hh:02d}"
        valid_path = os.path.join(args.area_root, str(args.month), str(args.day_folder), f"{hh_str}_valid_area.tif")
        if not os.path.exists(valid_path):
            raise FileNotFoundError(f"Missing valid_area raster: {valid_path}")

        valid_arr, _, _ = masked_read(valid_path, roi_gdf, all_touched=args.all_touched)
        valid_arr = np.where(np.isfinite(valid_arr), valid_arr, np.nan).astype(np.float32)

        if valid_arr.shape != roof_total_arr.shape:
            raise ValueError(f"Shape mismatch: valid_area {valid_arr.shape} vs roof_total {roof_total_arr.shape}")

        # Loss (1km)
        loss_arr = roof_total_arr - valid_arr
        if args.loss_clip_nonnegative:
            loss_arr = np.where(np.isfinite(loss_arr), np.maximum(loss_arr, 0.0), np.nan).astype(np.float32)

        # CF mean for this hour over dekad (0.05° -> resample to 1km template)
        cf_mean = build_cf_mean_for_hour(
            args.cf_root, args.year, dates, hh,
            template_meta=roof_meta,
            template_valid_mask=template_valid_mask,
            resampling=resampling,
            fill_value=args.cf_fill_value
        )

        # Effective mask: CF > 0
        mask = np.isfinite(cf_mean) & (cf_mean > 0)
        pos_count = int(mask.sum())
        y_cf_pos_count.append(pos_count)

        cf_mean_val = safe_mean(cf_mean, mask)
        loss_mean_val = safe_mean(loss_arr, mask)

        y_cf.append(cf_mean_val)
        y_loss.append(loss_mean_val)

        print(f"[{hh_str} UTC] CF>0 pixels: {pos_count}, mean CF: {cf_mean_val:.6f}, mean loss: {loss_mean_val:.3f}")

    # Save CSV
    csv_path = os.path.join(
        args.out_dir, f"dekad_{args.year}{args.month:02d}_day{args.day_folder:02d}_{args.roi_name}_hourly_stats.csv"
    )
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("hour_utc,mean_cf,mean_loss,cf_positive_pixel_count\n")
        for hh, a, b, c in zip(hours, y_cf, y_loss, y_cf_pos_count):
            f.write(f"{hh},{a},{b},{c}\n")

    # ------------------------
    # Plotting (fixes & overlay)
    # 1) Do NOT draw points where CF>0 pixel count == 0 (use NaN to break lines)
    # 2) Chinese font best-effort
    # 3) Add overlay plot (dual y-axis) with semi-transparent fill & smoothing
    # ------------------------
    _setup_matplotlib_chinese()

    hours_arr = np.array(hours, dtype=int)
    cf_arr = np.array(y_cf, dtype=np.float64)
    loss_arr = np.array(y_loss, dtype=np.float64)
    cnt_arr = np.array(y_cf_pos_count, dtype=np.int64)

    # Break lines where no valid pixels
    cf_arr[cnt_arr == 0] = np.nan
    loss_arr[cnt_arr == 0] = np.nan

    # Smooth (preserve NaN gaps)
    cf_sm = _smooth_1d_with_nans(cf_arr, window=args.smooth_window)
    loss_sm = _smooth_1d_with_nans(loss_arr, window=args.smooth_window)

    # Plot 1: CF vs hour (only valid hours drawn via NaN gaps)
    fig1 = plt.figure(figsize=(9, 4.8))
    plt.plot(hours_arr, cf_sm, marker="o")
    plt.xticks(hours_arr)
    plt.xlabel("UTC hour (0–23)")
    plt.ylabel("Mean capacity factor CF (pixels with CF>0 only)")
    plt.title(f"Hourly CF by dekad | region={args.roi_name} | {start}–{end} (UTC)")
    plt.grid(True, linestyle="--", alpha=0.4)
    out_cf_png = os.path.join(
        args.out_dir, f"CF_vs_hour_{args.year}{args.month:02d}_day{args.day_folder:02d}_{args.roi_name}.png"
    )
    plt.tight_layout()
    plt.savefig(out_cf_png, dpi=200)
    plt.close(fig1)

    # Plot 2: Loss vs hour (only valid hours drawn via NaN gaps)
    fig2 = plt.figure(figsize=(9, 4.8))
    plt.plot(hours_arr, loss_sm, marker="o")
    plt.xticks(hours_arr)
    plt.xlabel("UTC hour (0–23)")
    plt.ylabel("Mean shadow-loss area (roof_total - valid_area, pixels with CF>0 only)")
    plt.title(f"Hourly shadow-loss area by dekad | region={args.roi_name} | {start}–{end} (UTC)")
    plt.grid(True, linestyle="--", alpha=0.4)
    out_loss_png = os.path.join(
        args.out_dir, f"Loss_vs_hour_{args.year}{args.month:02d}_day{args.day_folder:02d}_{args.roi_name}.png"
    )
    plt.tight_layout()
    plt.savefig(out_loss_png, dpi=200)
    plt.close(fig2)

    # Plot 3: Overlay (dual y-axis) with semi-transparent fill
    fig3, ax1 = plt.subplots(figsize=(10, 5.2))
    ax2 = ax1.twinx()

    # Loss on left axis
    l1, = ax1.plot(hours_arr, loss_sm, marker="o", linewidth=2, label="Shadow-loss area")
    ax1.set_xlabel("UTC hour (0–23)")
    ax1.set_ylabel("Mean shadow-loss area")
    ax1.set_xticks(hours_arr)
    ax1.grid(True, linestyle="--", alpha=0.35)
    finite_loss = np.isfinite(loss_sm)
    if finite_loss.any():
        ax1.fill_between(hours_arr, 0, loss_sm, where=finite_loss, alpha=args.fill_alpha)

    # CF on right axis
    l2, = ax2.plot(hours_arr, cf_sm, marker="o", linewidth=2, label="Capacity factor CF")
    ax2.set_ylabel("Mean capacity factor CF")
    finite_cf = np.isfinite(cf_sm)
    if finite_cf.any():
        ax2.fill_between(hours_arr, 0, cf_sm, where=finite_cf, alpha=args.fill_alpha)

    ax1.set_title(f"Hourly by dekad: shadow-loss area and capacity factor CF (pixels with CF>0 only)\nregion={args.roi_name} | {start}–{end} (UTC)")

    # Combined legend
    lines = [l1, l2]
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="best")

    out_overlay_png = os.path.join(
        args.out_dir, f"Overlay_Loss_CF_vs_hour_{args.year}{args.month:02d}_day{args.day_folder:02d}_{args.roi_name}.png"
    )
    fig3.tight_layout()
    fig3.savefig(out_overlay_png, dpi=220)
    plt.close(fig3)

    print("\n[DONE]")
    print(f"CSV:  {csv_path}")
    print(f"FIG1: {out_cf_png}")
    print(f"FIG2: {out_loss_png}")
    print(f"FIG3: {out_overlay_png}")


if __name__ == "__main__":
    main()
