# -*- coding: utf-8 -*-
"""
[Physical potential · 1 km outputs: theory / actual / type (monthly + annual)]

Adapted from "CFdeployedPV_1km_theory_actual_type_from0p05CF_bboxRoofTotal.py":
- CF maps and technical assumptions (deployable fraction, power density) are removed
- the physical quantity "radiation energy × rooftop area" is computed directly (kWh/pixel, or in the unit of the radiation input)

Outputs (same structure as the original script):
- monthly: 3 tifs
    1) theory: annual total rooftop area roof_total (no shadow)
    2) actual: dekadal representative-day hourly valid_area (rooftop area excluding shadow)
    3) type:   dekadal representative-day hourly type_area (three types; 3-band tif)
- annual: the same 3 tifs

Hourly formulas (units follow the radiation input; with radiation in kWh/m², outputs are kWh/pixel):
  E_hour_theory = Rad_hour(kWh/m²) * RoofTotal(m²)
  E_hour_actual = Rad_hour(kWh/m²) * ValidArea(m²)
  E_hour_type   = Rad_hour(kWh/m²) * TypeArea(m²)

[Time alignment (as in the original script)]
- times in radiation file names are parsed as UTC (YYYYMMDDHH)
- valid_area/type_area directories month/rep_day are selected by the Beijing-time (UTC+8) month/day of the dekadal representative day (05/15/25)
- HH in valid_area/type_area file names is the UTC hour (matching the radiation files)

[Weights for dekadal radiation (optional, default AUTO)]
When radiation is available only for dekadal representative days (e.g. 3 days × 24 h ≈ 864 hourly files per year):
- if the files represent hourly radiation on the representative day (not 10-day totals), annual totals require multiplication by the number of days in the dekad (10, or the remaining days of the last dekad of the month).
TIME_WEIGHT_MODE:
- "auto": detect representative-day data (few files and dates) and weight by dekad length
- "none": no weighting (for daily hourly radiation or radiation already accumulated by dekad)
- "dekad_days": always weight by dekad length

Dependencies: pip install rasterio numpy tqdm
"""

import os
import re
import glob
import calendar
from datetime import datetime, timedelta
from collections import OrderedDict
from typing import Optional, Tuple, List

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.windows import transform as win_transform
from rasterio.warp import reproject, Resampling
from tqdm import tqdm


# -----------------------------
# CONFIG
# -----------------------------
YEAR = 2018  # Beijing-time (UTC+8) year

# radiation raster input: file names must contain YYYYMMDDHH (UTC)
# radiation data directory (any resolution/projection; resampled to 1 km)
RAD_DIR = os.path.join(os.environ.get('SHADE_DRIVE_H', os.environ.get('SHADE_DATA_ROOT', '.')), '1.SourceData/SunRadiaton/stage2_results_CBRAROI')  # Hourly radiation source directory.
RAD_GLOB = r"**\*.tif"  # recursive tif search

# 1 km valid area / type area (dekadal representative-day directory structure)
AREA_BASE_DIR_1KM = os.path.join(os.environ.get('SHADE_DRIVE_H', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v2_utc_EULUC/OverallArea')

# annual total rooftop area (1 km) for theory
ROOF_TOTAL_TIF = os.path.join(os.environ.get('SHADE_DRIVE_H', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v2_utc_EULUC/OverallArea/Annual/2018_roof_area_total.tif')

# RAD -> 1 km resampling: "nearest" (faster) or "bilinear" (smoother)
RAD_RESAMPLE_METHOD = "nearest"

# scale factor converting radiation rasters to kWh/m² per hour if they are in other units
# examples:
# - input in Wh/m² per hour: RAD_TO_KWH_M2_SCALE = 0.001
# - input in W/m² (mean power density over the hour), giving kWh/m² per hour: RAD_TO_KWH_M2_SCALE = 1/1000
RAD_TO_KWH_M2_SCALE = 0.001

# dekadal weighting mode: auto / none / dekad_days
TIME_WEIGHT_MODE = "auto"

# Beijing time: UTC+8
UTC_OFFSET_HOURS = 8

# bbox padding (pixels)
BBOX_PAD_PIXELS = 5

# LRU cache of valid/type datasets
AREA_CACHE_MAX_OPEN = 32

# output directory
OUT_DIR = os.path.join(os.environ.get('SHADE_DRIVE_H', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Capacity/PV_PHYSICAL_from_Radiation_1km_bboxRoofTotal')

# parse time (YYYYMMDDHH must be present in the file name)
DT_REGEX = r"(\d{10})"
DT_FORMAT = "%Y%m%d%H"

# nodata (dst_nodata for RAD resampling only; outputs are 0 outside the bbox)
RAD_DST_NODATA = -9999.0

# GeoTIFF creation options (as in the original script)
COMPRESS = "lzw"
PREDICTOR = 2
TILED = True
BLOCK_SIZE = 512
BIGTIFF = "YES"
SPARSE_OK = "YES"  # blocks outside the bbox are not written; the file is sparse and reads as 0


# -----------------------------
# UTILS
# -----------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def parse_dt_utc_from_filename(path: str) -> datetime:
    fn = os.path.basename(path)
    m = re.search(DT_REGEX, fn)
    if not m:
        raise ValueError(f"Cannot parse YYYYMMDDHH from filename: {fn}")
    return datetime.strptime(m.group(1), DT_FORMAT)


def utc_to_local(dt_utc: datetime) -> datetime:
    return dt_utc + timedelta(hours=UTC_OFFSET_HOURS)


def dekad_rep_day(day_local: int) -> int:
    """Map a local date to its dekadal representative day (05/15/25)."""
    if day_local <= 10:
        return 5
    elif day_local <= 20:
        return 15
    else:
        return 25


def dekad_length_days(dt_local: datetime) -> int:
    """Return the number of days represented by the dekad of a local time (1-10/11-20/21-end of month)."""
    y, m, d = dt_local.year, dt_local.month, dt_local.day
    dim = calendar.monthrange(y, m)[1]
    if d <= 10:
        return 10
    elif d <= 20:
        return 10
    else:
        return max(1, dim - 20)


def valid_path_for_utc_dt(dt_utc: datetime) -> str:
    """
    Directory: {month_local}/{rep_day_local}/{HH_utc}_valid_area.tif
    """
    dt_local = utc_to_local(dt_utc)
    month = dt_local.month
    rep = dekad_rep_day(dt_local.day)
    hh = dt_utc.hour
    return os.path.join(AREA_BASE_DIR_1KM, str(month), str(rep), f"{hh:02d}_valid_area.tif")


def type_path_for_utc_dt(dt_utc: datetime) -> str:
    dt_local = utc_to_local(dt_utc)
    month = dt_local.month
    rep = dekad_rep_day(dt_local.day)
    hh = dt_utc.hour
    return os.path.join(AREA_BASE_DIR_1KM, str(month), str(rep), f"{hh:02d}_type_area.tif")


def list_rad_files_for_local_year(rad_dir: str, year_local: int) -> List[str]:
    patt = os.path.join(rad_dir, RAD_GLOB)
    files = glob.glob(patt, recursive=True)
    files = [f for f in files if f.lower().endswith((".tif", ".tiff"))]

    ok = []
    for f in files:
        bn = os.path.basename(f)
        if not re.search(DT_REGEX, bn):
            continue
        dt_utc = parse_dt_utc_from_filename(f)
        dt_local = utc_to_local(dt_utc)
        if dt_local.year == year_local:
            ok.append(f)

    ok.sort(key=lambda p: parse_dt_utc_from_filename(p))
    return ok


def _resampling_enum(name: str) -> Resampling:
    name = (name or "").strip().lower()
    if name in ("nearest", "nn"):
        return Resampling.nearest
    if name in ("bilinear", "linear"):
        return Resampling.bilinear
    raise ValueError(f"Unsupported RAD_RESAMPLE_METHOD={name!r}. Use 'nearest' or 'bilinear'.")


class RasterLRUCache:
    """Simple LRU cache of rasterio datasets to avoid repeated open/close."""
    def __init__(self, max_open: int = 32):
        self.max_open = int(max_open)
        self._cache = OrderedDict()

    def get(self, path: str) -> rasterio.DatasetReader:
        ds = self._cache.get(path)
        if ds is not None:
            self._cache.move_to_end(path)
            return ds

        ds = rasterio.open(path)
        self._cache[path] = ds
        self._cache.move_to_end(path)

        while len(self._cache) > self.max_open:
            old_path, old_ds = self._cache.popitem(last=False)
            try:
                old_ds.close()
            except Exception:
                pass

        return ds

    def close_all(self):
        for _, ds in self._cache.items():
            try:
                ds.close()
            except Exception:
                pass
        self._cache.clear()


def compute_nonzero_bbox(ds: rasterio.DatasetReader, pad: int = 0, thr: float = 0.0) -> Optional[Window]:
    """
    Scan ds band1 and return the bounding box of non-zero (>thr) pixels as Window(xoff,yoff,w,h).
    Returns None if all values are 0.
    """
    H, W = ds.height, ds.width
    min_r, min_c = H, W
    max_r, max_c = -1, -1

    # block_windows are preferred (faster for tiled rasters)
    for _, win in ds.block_windows(1):
        arr = ds.read(1, window=win, masked=False).astype(np.float32, copy=False)
        m = np.isfinite(arr) & (arr > thr)
        if not m.any():
            continue
        rr, cc = np.where(m)
        r0 = int(win.row_off + rr.min())
        r1 = int(win.row_off + rr.max())
        c0 = int(win.col_off + cc.min())
        c1 = int(win.col_off + cc.max())

        min_r = min(min_r, r0)
        max_r = max(max_r, r1)
        min_c = min(min_c, c0)
        max_c = max(max_c, c1)

    if max_r < 0:
        return None

    # pad + clamp
    min_r = max(0, min_r - pad)
    min_c = max(0, min_c - pad)
    max_r = min(H - 1, max_r + pad)
    max_c = min(W - 1, max_c + pad)

    return Window(min_c, min_r, max_c - min_c + 1, max_r - min_r + 1)


def read_roof_total_and_bbox(roof_tif: str, pad: int) -> Tuple[dict, Window, np.ndarray]:
    with rasterio.open(roof_tif) as ds:
        if ds.crs is None or ds.transform is None:
            raise ValueError("roof_total tif lacks a CRS or transform; valid georeferencing is required.")
        bbox = compute_nonzero_bbox(ds, pad=pad, thr=0.0)
        if bbox is None:
            raise ValueError("roof_total is all zero (no non-zero pixels); bbox cannot be computed.")
        arr = ds.read(1, window=bbox, masked=False).astype(np.float32, copy=False)
        arr[~np.isfinite(arr)] = 0.0
        arr[arr < 0] = 0.0
        profile = ds.profile.copy()
    return profile, bbox, arr


def reproject_rad_to_bbox(rad_ds: rasterio.DatasetReader,
                          dt_utc: datetime,
                          bbox: Window,
                          dst_profile: dict,
                          resampling: Resampling) -> np.ndarray:
    """
    Resample the radiation raster to the target 1 km bbox and return (h,w) float32.

    Band selection (as in the original script):
      - if rad_ds.count >= 24: band = dt.hour + 1
      - otherwise band = 1
    """
    band = int(dt_utc.hour) + 1 if rad_ds.count >= 24 else 1

    h = int(bbox.height)
    w = int(bbox.width)

    dst = np.full((h, w), RAD_DST_NODATA, dtype=np.float32)

    dst_transform_win = win_transform(bbox, dst_profile["transform"])

    reproject(
        source=rasterio.band(rad_ds, band),
        destination=dst,
        src_transform=rad_ds.transform,
        src_crs=rad_ds.crs,
        src_nodata=rad_ds.nodata,
        dst_transform=dst_transform_win,
        dst_crs=dst_profile["crs"],
        dst_nodata=RAD_DST_NODATA,
        resampling=resampling,
    )

    valid = (dst != RAD_DST_NODATA) & np.isfinite(dst)
    if not np.any(valid):
        return np.zeros_like(dst, dtype=np.float32)

    dst = np.where(valid, dst, 0.0).astype(np.float32, copy=False)
    dst[dst < 0] = 0.0
    return dst


def make_out_profile(base_profile: dict, count: int) -> dict:
    prof = base_profile.copy()
    prof.update(
        driver="GTiff",
        dtype=rasterio.float32,
        count=count,
        nodata=None,  # 0 outside the bbox, so nodata is not used; prevents 0 outside from being read as nodata
        compress=COMPRESS,
        predictor=PREDICTOR,
        tiled=TILED,
        blockxsize=min(BLOCK_SIZE, int(base_profile["width"])),
        blockysize=min(BLOCK_SIZE, int(base_profile["height"])),
        BIGTIFF=BIGTIFF,
        SPARSE_OK=SPARSE_OK,
    )
    return prof


def write_full_tif_with_bbox(out_path: str,
                             out_profile: dict,
                             bbox: Window,
                             data_bbox: np.ndarray,
                             band_desc: Optional[List[str]] = None):
    """
    Create a full-extent GeoTIFF and write data_bbox into the bbox window.
    data_bbox:
      - 2D: (h,w) -> count=1
      - 3D: (3,h,w) -> count=3
    """
    ensure_dir(os.path.dirname(out_path))
    with rasterio.open(out_path, "w", **out_profile) as dst:
        if out_profile["count"] == 1:
            dst.write(data_bbox.astype(np.float32, copy=False), 1, window=bbox)
            if band_desc:
                dst.set_band_description(1, str(band_desc[0]))
        else:
            dst.write(data_bbox.astype(np.float32, copy=False), window=bbox)
            if band_desc:
                for i, d in enumerate(band_desc, start=1):
                    if i <= out_profile["count"]:
                        dst.set_band_description(i, str(d))


def infer_time_weight_mode(files: List[str]) -> str:
    """
    Detect dekadal representative-day radiation:
    - if the number of distinct local dates is small (<= 40) and the number of files is small (<= 2000), dekad_days is used
    - otherwise none
    """
    if not files:
        return "none"

    # count distinct local dates (YYYYMMDD)
    dates = set()
    for f in files[:min(len(files), 5000)]:
        dt_utc = parse_dt_utc_from_filename(f)
        dt_local = utc_to_local(dt_utc)
        dates.add(dt_local.strftime("%Y%m%d"))
        if len(dates) > 60:
            break

    if (len(dates) <= 40) and (len(files) <= 2000):
        return "dekad_days"
    return "none"


# -----------------------------
# MAIN
# -----------------------------
def main():
    ensure_dir(OUT_DIR)

    if not os.path.exists(ROOF_TOTAL_TIF):
        raise FileNotFoundError(f"ROOF_TOTAL_TIF not found: {ROOF_TOTAL_TIF}")

    rad_files = list_rad_files_for_local_year(RAD_DIR, YEAR)
    if not rad_files:
        raise FileNotFoundError(f"No radiation files for local YEAR={YEAR} found under: {RAD_DIR}")

    resampling = _resampling_enum(RAD_RESAMPLE_METHOD)

    # template from roof_total
    base_profile, bbox, roof_total_bbox = read_roof_total_and_bbox(ROOF_TOTAL_TIF, pad=BBOX_PAD_PIXELS)
    base_profile["crs"] = base_profile.get("crs") or base_profile.get("crs_wkt")
    # the crs of a rasterio profile is usually a CRS object; kept compatible here

    # output profiles
    prof_1 = make_out_profile(base_profile, count=1)
    prof_3 = make_out_profile(base_profile, count=3)

    # accumulators (bbox only)
    h, w = int(bbox.height), int(bbox.width)

    annual_theory = np.zeros((h, w), dtype=np.float32)
    annual_actual = np.zeros((h, w), dtype=np.float32)
    annual_type = np.zeros((3, h, w), dtype=np.float32)

    month_theory = np.zeros((h, w), dtype=np.float32)
    month_actual = np.zeros((h, w), dtype=np.float32)
    month_type = np.zeros((3, h, w), dtype=np.float32)

    current_month = None  # local month

    # area caches
    cache = RasterLRUCache(max_open=AREA_CACHE_MAX_OPEN)

    # stats
    miss_valid = 0
    miss_type = 0

    # decide time weight mode
    mode = (TIME_WEIGHT_MODE or "auto").strip().lower()
    if mode == "auto":
        mode = infer_time_weight_mode(rad_files)
    if mode not in ("none", "dekad_days"):
        raise ValueError(f"TIME_WEIGHT_MODE must be one of auto/none/dekad_days, got: {TIME_WEIGHT_MODE!r}")

    print(f"[INFO] TIME_WEIGHT_MODE resolved to: {mode!r}")
    print(f"[INFO] Radiation files count (local YEAR={YEAR}): {len(rad_files)}")
    print(f"[INFO] RAD_TO_KWH_M2_SCALE = {RAD_TO_KWH_M2_SCALE}")

    def time_weight(dt_utc: datetime) -> float:
        if mode == "dekad_days":
            dt_local = utc_to_local(dt_utc)
            return float(dekad_length_days(dt_local))
        return 1.0

    def flush_month(m: int):
        """Write the 3 tifs (theory/actual/type) of the current month."""
        ym = f"{YEAR}{m:02d}"
        out_m_dir = os.path.join(OUT_DIR, "monthly", str(YEAR), f"{m:02d}")
        ensure_dir(out_m_dir)

        write_full_tif_with_bbox(
            os.path.join(out_m_dir, f"physical_rad_theory_{ym}.tif"),
            prof_1, bbox, month_theory,
            band_desc=[f"rad_x_roof_kWh_{ym}_theory"]
        )
        write_full_tif_with_bbox(
            os.path.join(out_m_dir, f"physical_rad_actual_{ym}.tif"),
            prof_1, bbox, month_actual,
            band_desc=[f"rad_x_unshaded_roof_kWh_{ym}_actual"]
        )
        write_full_tif_with_bbox(
            os.path.join(out_m_dir, f"physical_rad_type_{ym}.tif"),
            prof_3, bbox, month_type,
            band_desc=[
                f"rad_x_resroof_kWh_{ym}",
                f"rad_x_indroof_kWh_{ym}",
                f"rad_x_comroof_kWh_{ym}",
            ]
        )

        # reset
        month_theory.fill(0.0)
        month_actual.fill(0.0)
        month_type.fill(0.0)

    try:
        for rad_path in tqdm(rad_files, desc=f"Physical (Rad×Area) 1km {YEAR}"):
            dt_utc = parse_dt_utc_from_filename(rad_path)
            dt_local = utc_to_local(dt_utc)

            # month switch (local month)
            if current_month is None:
                current_month = dt_local.month
            if dt_local.month != current_month:
                flush_month(current_month)
                current_month = dt_local.month

            # --- Radiation (warp to bbox) ---
            with rasterio.open(rad_path) as rad_ds:
                if rad_ds.crs is None or rad_ds.transform is None:
                    raise ValueError(f"Radiation tif lacks a CRS or transform: {rad_path}")
                rad_bbox = reproject_rad_to_bbox(rad_ds, dt_utc, bbox, base_profile, resampling=resampling)

            # unit / time scaling
            wgt = time_weight(dt_utc)
            rad_bbox = rad_bbox * float(RAD_TO_KWH_M2_SCALE) * float(wgt)

            # --- theory (no shadow) ---
            e_th = rad_bbox * roof_total_bbox
            month_theory += e_th
            annual_theory += e_th

            # --- actual (shadow-removed roof area) ---
            vp = valid_path_for_utc_dt(dt_utc)
            if not os.path.exists(vp):
                miss_valid += 1
                # without valid_area, actual/type are skipped for this hour
                continue
            vds = cache.get(vp)
            v_area = vds.read(1, window=bbox, masked=False).astype(np.float32, copy=False)
            v_area[~np.isfinite(v_area)] = 0.0
            v_area[v_area < 0] = 0.0

            e_act = rad_bbox * v_area
            month_actual += e_act
            annual_actual += e_act

            # --- type (3 bands) ---
            tp = type_path_for_utc_dt(dt_utc)
            if not os.path.exists(tp):
                miss_type += 1
                continue
            tds = cache.get(tp)
            if tds.count < 3:
                raise ValueError(f"type_area bands<3: {tp} bands={tds.count}")
            t_area = tds.read([1, 2, 3], window=bbox, masked=False).astype(np.float32, copy=False)  # (3,h,w)
            t_area[~np.isfinite(t_area)] = 0.0
            t_area[t_area < 0] = 0.0

            e_type = t_area * rad_bbox[np.newaxis, :, :]
            month_type += e_type
            annual_type += e_type

        # flush last month
        if current_month is not None:
            flush_month(current_month)

        # write annual outputs
        out_y_dir = os.path.join(OUT_DIR, "annual")
        ensure_dir(out_y_dir)

        write_full_tif_with_bbox(
            os.path.join(out_y_dir, f"physical_rad_theory_{YEAR}.tif"),
            prof_1, bbox, annual_theory,
            band_desc=[f"rad_x_roof_kWh_{YEAR}_theory"]
        )
        write_full_tif_with_bbox(
            os.path.join(out_y_dir, f"physical_rad_actual_{YEAR}.tif"),
            prof_1, bbox, annual_actual,
            band_desc=[f"rad_x_unshaded_roof_kWh_{YEAR}_actual"]
        )
        write_full_tif_with_bbox(
            os.path.join(out_y_dir, f"physical_rad_type_{YEAR}.tif"),
            prof_3, bbox, annual_type,
            band_desc=[
                f"rad_x_resroof_kWh_{YEAR}",
                f"rad_x_indroof_kWh_{YEAR}",
                f"rad_x_comroof_kWh_{YEAR}",
            ]
        )

        print("\n[DONE] Physical (Radiation×Area) outputs written.")
        print(f"  OUT_DIR: {OUT_DIR}")
        print(f"  Missing valid_area hours: {miss_valid}")
        print(f"  Missing type_area  hours: {miss_type}")

    finally:
        cache.close_all()


if __name__ == "__main__":
    main()
