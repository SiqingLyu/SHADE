# -*- coding: utf-8 -*-
"""
national_physical_from_radiation_typearea.py

Purpose
-------
National 1 km physical potential by functional type, combining two existing scripts:

1) Physical-potential formula from:
   CFphysical_1km_fromRadiation_bboxRoofTotal.py

      physical(type) = Σ_h [ Rad_h(kWh/m²) × type_area_h(type, m²) ]

   No CF, PF, DF or POWER_DENSITY technical parameters are used.

2) Hourly accumulation by functional type from:
   national_tech.py

   Two type_area formats are supported:
   - 4 bands: rural / urban_residential / industry / public
   - 3 bands: urban_residential / industry / public
             with rural = valid_area - sum of the three urban types

3) Time basis:
   - radiation file names are parsed as UTC YYYYMMDDHH;
   - valid_area/type_area directories are selected by the Beijing-time (UTC+8) month/rep_day of the dekadal representative day;
   - HH in valid_area/type_area file names is the UTC hour;
   - representative-day hourly radiation can be weighted by dekad length.

Outputs
-------
OUT_DIR/
  physical/1000m/
    physical_ours_dynamic_rural_1000m.tif
    physical_ours_dynamic_urban_residential_1000m.tif
    physical_ours_dynamic_industry_1000m.tif
    physical_ours_dynamic_public_1000m.tif
    physical_ours_dynamic_total_1000m.tif

    # optional checks, written by default
    physical_theory_rooftotal_1000m.tif       # Rad × roof_total, no shadow
    physical_actual_validarea_1000m.tif       # Rad × valid_area, approximately equal to the sum of the four types

  mid_products/
    annual_radiation_sum_kwh_m2_1km.tif       # annual radiation, kWh/m²
    annual_type_area_rad_multiband_1000m.tif  # 4-band physical potential by functional type

  annual_physical_summary_2018.csv
  run_config.json

Units
-----
With a correct RAD_TO_KWH_M2_SCALE, rasters are in kWh/pixel and the summary gives national kWh totals.
"""

from __future__ import annotations

import os
import re
import csv
import json
import glob
import calendar
from datetime import datetime, timedelta
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.windows import transform as win_transform
from rasterio.warp import reproject, Resampling
from tqdm import tqdm


# =========================================================
# CONFIG
# =========================================================

YEAR_LOCAL = 2018
UTC_OFFSET_HOURS = 8

# -------- radiation input: file names must contain UTC time YYYYMMDDHH --------
RAD_DIR = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '1.SourceData/SunRadiaton/stage2_results_CBRAROI')
RAD_GLOB = r"**\*.tif"

# scale factor converting radiation to kWh/m²/hour if needed
# - Wh/m²/hour  -> 0.001
# - W/m² hourly mean -> 0.001
# - already kWh/m²/hour -> 1.0
RAD_TO_KWH_M2_SCALE = 0.001

# RAD -> 1 km resampling
RAD_RESAMPLE_METHOD = "nearest"  # nearest / bilinear
RAD_DST_NODATA = -9999.0

# dekadal weighting mode:
# - auto: detect representative-day data and weight by dekad length
# - none: no weighting
# - dekad_days: always weight by dekad length
TIME_WEIGHT_MODE = "auto"

# -------- dynamic valid_area / type_area inputs --------
# the 4-band EULUC4_GUB version of national_tech.py gives rural/urban_residential/industry/public
AREA_BASE_DIR_1KM = (
    os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v4_utc_EULUC4_GUB_use255_stream/OverallArea')
)

# "auto" / 3 / 4
TYPE_AREA_BAND_MODE = 4

# 3 bands: 1=urban_residential, 2=industry, 3=public
TYPE_AREA_3BAND_ORDER = ["urban_residential", "industry", "public"]

# 4 bands: 1=rural, 2=urban_residential, 3=industry, 4=public
TYPE_AREA_4BAND_ORDER = ["rural", "urban_residential", "industry", "public"]

TYPE_ORDER = ["rural", "urban_residential", "industry", "public"]

# -------- reference template / annual total rooftop area --------
# used to:
# 1) define the national 1 km output grid;
# 2) compute the bbox;
# 3) optionally write the unshaded theoretical physical potential Rad × roof_total.
REF_TIF = (
    os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v2_utc_EULUC/OverallArea/Annual/2018_roof_area_total.tif')
)
ROOF_TOTAL_TIF = REF_TIF

# bbox padding (pixels): only the rooftop bbox is computed, as in CFphysical bboxRoofTotal
BBOX_PAD_PIXELS = 5

# output directory
OUT_DIR = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Capacity/PV_PHYSICAL_National_from_Radiation_TypeArea')

# optional check outputs
SAVE_THEORY_ROOFTOTAL = True
SAVE_ACTUAL_VALIDAREA = True
SAVE_ANNUAL_RADIATION_SUM = True
SAVE_TYPE_MULTIBAND = True

# other
OVERWRITE = True
DT_REGEX = r"(\d{10})"
DT_FORMAT = "%Y%m%d%H"

# GeoTIFF options
COMPRESS = "lzw"
PREDICTOR = 2
TILED = True
BLOCK_SIZE = 512
BIGTIFF = "YES"
SPARSE_OK = "YES"

# area dataset cache
AREA_CACHE_MAX_OPEN = 48


# =========================================================
# BASIC UTILS
# =========================================================

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def parse_dt_utc_from_filename(path: str) -> datetime:
    fn = os.path.basename(path)
    m = re.search(DT_REGEX, fn)
    if not m:
        raise ValueError(f"Cannot parse YYYYMMDDHH from filename: {fn}")
    return datetime.strptime(m.group(1), DT_FORMAT)


def utc_to_local(dt_utc: datetime) -> datetime:
    return dt_utc + timedelta(hours=UTC_OFFSET_HOURS)


def dekad_rep_day(day_local: int) -> int:
    if day_local <= 10:
        return 5
    elif day_local <= 20:
        return 15
    else:
        return 25


def dekad_length_days(dt_local: datetime) -> int:
    dim = calendar.monthrange(dt_local.year, dt_local.month)[1]
    if dt_local.day <= 10:
        return 10
    elif dt_local.day <= 20:
        return 10
    else:
        return max(1, dim - 20)


def valid_path_for_utc_dt(dt_utc: datetime) -> str:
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

    # as in national_tech.py: 4-band names first, then legacy names
    p4 = os.path.join(AREA_BASE_DIR_1KM, str(month), str(rep), f"{hh:02d}_type_area_4band.tif")
    if os.path.exists(p4):
        return p4
    return os.path.join(AREA_BASE_DIR_1KM, str(month), str(rep), f"{hh:02d}_type_area.tif")


def _resampling_enum(name: str) -> Resampling:
    name = (name or "").strip().lower()
    if name in ("nearest", "nn"):
        return Resampling.nearest
    if name in ("bilinear", "linear"):
        return Resampling.bilinear
    raise ValueError(f"Unsupported resampling method: {name!r}")


def list_rad_files_for_local_year(rad_dir: str, year_local: int) -> List[str]:
    pattern = os.path.join(rad_dir, RAD_GLOB)
    files = glob.glob(pattern, recursive=True)
    files = [f for f in files if f.lower().endswith((".tif", ".tiff"))]

    out = []
    for f in files:
        if not re.search(DT_REGEX, os.path.basename(f)):
            continue
        dt_utc = parse_dt_utc_from_filename(f)
        if utc_to_local(dt_utc).year == year_local:
            out.append(f)

    out.sort(key=lambda p: parse_dt_utc_from_filename(p))
    return out


def infer_time_weight_mode(files: List[str]) -> str:
    """
    Few distinct local dates and few files indicate representative-day hourly radiation, which is weighted by dekad length.
    """
    if not files:
        return "none"

    dates = set()
    for f in files[:min(len(files), 5000)]:
        dt_local = utc_to_local(parse_dt_utc_from_filename(f))
        dates.add(dt_local.strftime("%Y%m%d"))
        if len(dates) > 60:
            break

    if len(dates) <= 40 and len(files) <= 2000:
        return "dekad_days"
    return "none"


class RasterLRUCache:
    def __init__(self, max_open: int = 48):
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
            _, old = self._cache.popitem(last=False)
            try:
                old.close()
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


# =========================================================
# GRID / WINDOW / IO
# =========================================================

def same_grid_profile(ds: rasterio.DatasetReader, profile: dict) -> bool:
    return (
        ds.crs == profile["crs"] and
        ds.width == profile["width"] and
        ds.height == profile["height"] and
        np.allclose(ds.transform, profile["transform"], rtol=0, atol=1e-9)
    )


def compute_nonzero_bbox(ds: rasterio.DatasetReader, pad: int = 0, thr: float = 0.0) -> Optional[Window]:
    H, W = ds.height, ds.width
    min_r, min_c = H, W
    max_r, max_c = -1, -1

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

    min_r = max(0, min_r - pad)
    min_c = max(0, min_c - pad)
    max_r = min(H - 1, max_r + pad)
    max_c = min(W - 1, max_c + pad)
    return Window(min_c, min_r, max_c - min_c + 1, max_r - min_r + 1)


def read_ref_profile_and_bbox(ref_tif: str, pad: int) -> Tuple[dict, Window]:
    with rasterio.open(ref_tif) as ds:
        if ds.crs is None or ds.transform is None:
            raise ValueError(f"REF_TIF lacks a CRS or transform: {ref_tif}")
        bbox = compute_nonzero_bbox(ds, pad=pad, thr=0.0)
        if bbox is None:
            raise ValueError(f"REF_TIF is all zero or has no valid rooftops: {ref_tif}")
        profile = ds.profile.copy()
    return profile, bbox


def read_roof_total_bbox(roof_total_tif: str, bbox: Window) -> np.ndarray:
    with rasterio.open(roof_total_tif) as ds:
        arr = ds.read(1, window=bbox, masked=False).astype(np.float32, copy=False)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr[arr < 0] = 0.0
    return arr


def make_out_profile(base_profile: dict, count: int, nodata=None) -> dict:
    prof = base_profile.copy()
    prof.update(
        driver="GTiff",
        dtype=rasterio.float32,
        count=count,
        nodata=nodata,
        compress=COMPRESS,
        predictor=PREDICTOR,
        tiled=TILED,
        blockxsize=min(BLOCK_SIZE, int(base_profile["width"])),
        blockysize=min(BLOCK_SIZE, int(base_profile["height"])),
        BIGTIFF=BIGTIFF,
        SPARSE_OK=SPARSE_OK,
    )
    return prof


def write_full_tif_with_bbox(
    out_path: str,
    out_profile: dict,
    bbox: Window,
    data_bbox: np.ndarray,
    band_desc: Optional[List[str]] = None,
):
    ensure_dir(os.path.dirname(out_path))
    if os.path.exists(out_path) and OVERWRITE:
        os.remove(out_path)

    with rasterio.open(out_path, "w", **out_profile) as dst:
        if out_profile["count"] == 1:
            dst.write(np.asarray(data_bbox, dtype=np.float32), 1, window=bbox)
            if band_desc:
                dst.set_band_description(1, str(band_desc[0]))
        else:
            dst.write(np.asarray(data_bbox, dtype=np.float32), window=bbox)
            if band_desc:
                for i, desc in enumerate(band_desc, start=1):
                    if i <= out_profile["count"]:
                        dst.set_band_description(i, str(desc))


# =========================================================
# RADIATION / AREA READERS
# =========================================================

def reproject_rad_to_bbox(
    rad_ds: rasterio.DatasetReader,
    dt_utc: datetime,
    bbox: Window,
    dst_profile: dict,
    resampling: Resampling,
) -> np.ndarray:
    """
    As in CFphysical_1km_fromRadiation_bboxRoofTotal.py:
    - radiation files with >= 24 bands use band = UTC hour + 1;
    - otherwise band = 1;
    - resampled to ref/bbox.
    """
    band = int(dt_utc.hour) + 1 if rad_ds.count >= 24 else 1

    h, w = int(bbox.height), int(bbox.width)
    dst = np.full((h, w), RAD_DST_NODATA, dtype=np.float32)
    dst_transform = win_transform(bbox, dst_profile["transform"])

    reproject(
        source=rasterio.band(rad_ds, band),
        destination=dst,
        src_transform=rad_ds.transform,
        src_crs=rad_ds.crs,
        src_nodata=rad_ds.nodata,
        dst_transform=dst_transform,
        dst_crs=dst_profile["crs"],
        dst_nodata=RAD_DST_NODATA,
        resampling=resampling,
    )

    valid = (dst != RAD_DST_NODATA) & np.isfinite(dst)
    dst = np.where(valid, dst, 0.0).astype(np.float32, copy=False)
    dst[dst < 0] = 0.0
    return dst


def read_or_reproject_band_to_bbox(
    ds: rasterio.DatasetReader,
    band: int,
    bbox: Window,
    ref_profile: dict,
    dst_nodata: float = 0.0,
    resampling: Resampling = Resampling.nearest,
) -> np.ndarray:
    h, w = int(bbox.height), int(bbox.width)

    if same_grid_profile(ds, ref_profile):
        arr = ds.read(band, window=bbox, masked=False).astype(np.float32, copy=False)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr[arr < 0] = 0.0
        return arr

    dst = np.full((h, w), dst_nodata, dtype=np.float32)
    dst_transform = win_transform(bbox, ref_profile["transform"])

    reproject(
        source=rasterio.band(ds, band),
        destination=dst,
        src_transform=ds.transform,
        src_crs=ds.crs,
        src_nodata=ds.nodata,
        dst_transform=dst_transform,
        dst_crs=ref_profile["crs"],
        dst_nodata=dst_nodata,
        resampling=resampling,
    )

    dst = np.nan_to_num(dst, nan=0.0, posinf=0.0, neginf=0.0)
    dst[dst < 0] = 0.0
    return dst.astype(np.float32, copy=False)


def detect_type_band_mode(ds: rasterio.DatasetReader) -> int:
    if TYPE_AREA_BAND_MODE in (3, 4):
        mode = int(TYPE_AREA_BAND_MODE)
        if ds.count < mode:
            raise ValueError(f"type_area band count {ds.count} < TYPE_AREA_BAND_MODE={mode}: {ds.name}")
        return mode

    if ds.count >= 4:
        return 4
    if ds.count >= 3:
        return 3
    raise ValueError(f"type_area bands < 3: {ds.name}")


def read_valid_area_bbox(
    valid_path: str,
    ref_profile: dict,
    bbox: Window,
    cache: RasterLRUCache,
) -> np.ndarray:
    ds = cache.get(valid_path)
    return read_or_reproject_band_to_bbox(ds, 1, bbox, ref_profile, dst_nodata=0.0, resampling=Resampling.nearest)


def read_type_area_dict_bbox(
    type_path: str,
    valid_area: np.ndarray,
    ref_profile: dict,
    bbox: Window,
    cache: RasterLRUCache,
) -> Dict[str, np.ndarray]:
    ds = cache.get(type_path)
    mode = detect_type_band_mode(ds)

    out = {k: np.zeros_like(valid_area, dtype=np.float32) for k in TYPE_ORDER}

    if mode == 4:
        for i, typ in enumerate(TYPE_AREA_4BAND_ORDER, start=1):
            if typ not in out:
                continue
            out[typ] = read_or_reproject_band_to_bbox(
                ds, i, bbox, ref_profile, dst_nodata=0.0, resampling=Resampling.nearest
            )
    else:
        for i, typ in enumerate(TYPE_AREA_3BAND_ORDER, start=1):
            if typ not in out:
                continue
            out[typ] = read_or_reproject_band_to_bbox(
                ds, i, bbox, ref_profile, dst_nodata=0.0, resampling=Resampling.nearest
            )
        rural = valid_area - (out["urban_residential"] + out["industry"] + out["public"])
        out["rural"] = np.where(rural > 0, rural, 0.0).astype(np.float32)

    # as in national_tech.py: if the four type areas slightly exceed valid_area, they are scaled proportionally
    sum_type = out["rural"] + out["urban_residential"] + out["industry"] + out["public"]
    over = sum_type > valid_area
    if np.any(over):
        ratio = np.ones_like(valid_area, dtype=np.float32)
        ratio[over] = np.where(sum_type[over] > 0, valid_area[over] / sum_type[over], 0.0)
        for typ in TYPE_ORDER:
            out[typ] = (out[typ] * ratio).astype(np.float32, copy=False)

    return out


# =========================================================
# SUMMARY
# =========================================================

def write_summary_csv(
    out_csv: str,
    sums_kwh: Dict[str, float],
    total_kwh: float,
    theory_kwh: Optional[float],
    actual_valid_kwh: Optional[float],
):
    ensure_dir(os.path.dirname(out_csv))
    rows = []

    for typ in TYPE_ORDER:
        val = float(sums_kwh.get(typ, 0.0))
        rows.append({
            "category": typ,
            "sum_kWh": f"{val:.6f}",
            "sum_GWh": f"{val / 1e6:.6f}",
            "sum_TWh": f"{val / 1e9:.6f}",
            "share_of_dynamic_total": f"{(val / total_kwh) if total_kwh > 0 else 0.0:.10f}",
        })

    rows.append({
        "category": "dynamic_total_sum_of_types",
        "sum_kWh": f"{total_kwh:.6f}",
        "sum_GWh": f"{total_kwh / 1e6:.6f}",
        "sum_TWh": f"{total_kwh / 1e9:.6f}",
        "share_of_dynamic_total": "1.0000000000" if total_kwh > 0 else "0.0000000000",
    })

    if actual_valid_kwh is not None:
        rows.append({
            "category": "actual_validarea_check",
            "sum_kWh": f"{actual_valid_kwh:.6f}",
            "sum_GWh": f"{actual_valid_kwh / 1e6:.6f}",
            "sum_TWh": f"{actual_valid_kwh / 1e9:.6f}",
            "share_of_dynamic_total": f"{(actual_valid_kwh / total_kwh) if total_kwh > 0 else 0.0:.10f}",
        })

    if theory_kwh is not None:
        rows.append({
            "category": "theory_rooftotal_no_shadow",
            "sum_kWh": f"{theory_kwh:.6f}",
            "sum_GWh": f"{theory_kwh / 1e6:.6f}",
            "sum_TWh": f"{theory_kwh / 1e9:.6f}",
            "share_of_dynamic_total": f"{(theory_kwh / total_kwh) if total_kwh > 0 else 0.0:.10f}",
        })

    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["category", "sum_kWh", "sum_GWh", "sum_TWh", "share_of_dynamic_total"],
        )
        writer.writeheader()
        writer.writerows(rows)


# =========================================================
# MAIN
# =========================================================

def main():
    ensure_dir(OUT_DIR)
    physical_dir = ensure_dir(os.path.join(OUT_DIR, "physical", "1000m"))
    mid_dir = ensure_dir(os.path.join(OUT_DIR, "mid_products"))

    if not os.path.exists(REF_TIF):
        raise FileNotFoundError(f"REF_TIF not found: {REF_TIF}")
    if SAVE_THEORY_ROOFTOTAL and not os.path.exists(ROOF_TOTAL_TIF):
        raise FileNotFoundError(f"ROOF_TOTAL_TIF not found: {ROOF_TOTAL_TIF}")

    rad_files = list_rad_files_for_local_year(RAD_DIR, YEAR_LOCAL)
    if not rad_files:
        raise FileNotFoundError(f"No radiation files found for local year {YEAR_LOCAL} under: {RAD_DIR}")

    mode = (TIME_WEIGHT_MODE or "auto").strip().lower()
    if mode == "auto":
        mode = infer_time_weight_mode(rad_files)
    if mode not in ("none", "dekad_days"):
        raise ValueError(f"TIME_WEIGHT_MODE must be auto/none/dekad_days, got: {TIME_WEIGHT_MODE!r}")

    print("[INFO] National physical potential by functional type")
    print(f"[INFO] YEAR_LOCAL            = {YEAR_LOCAL}")
    print(f"[INFO] radiation file count  = {len(rad_files)}")
    print(f"[INFO] TIME_WEIGHT_MODE      = {TIME_WEIGHT_MODE!r} -> {mode!r}")
    print(f"[INFO] RAD_TO_KWH_M2_SCALE   = {RAD_TO_KWH_M2_SCALE}")
    print(f"[INFO] AREA_BASE_DIR_1KM     = {AREA_BASE_DIR_1KM}")
    print(f"[INFO] TYPE_AREA_BAND_MODE   = {TYPE_AREA_BAND_MODE}")

    ref_profile, bbox = read_ref_profile_and_bbox(REF_TIF, BBOX_PAD_PIXELS)
    h, w = int(bbox.height), int(bbox.width)
    print(f"[INFO] bbox window           = col={bbox.col_off}, row={bbox.row_off}, w={bbox.width}, h={bbox.height}")

    prof_1 = make_out_profile(ref_profile, count=1, nodata=None)
    prof_4 = make_out_profile(ref_profile, count=4, nodata=None)

    # annual accumulation arrays cover the bbox only and are written back to the full-extent tif
    annual_phys: Dict[str, np.ndarray] = {
        typ: np.zeros((h, w), dtype=np.float32) for typ in TYPE_ORDER
    }
    annual_total = np.zeros((h, w), dtype=np.float32)

    annual_rad_sum = np.zeros((h, w), dtype=np.float32) if SAVE_ANNUAL_RADIATION_SUM else None
    annual_theory = np.zeros((h, w), dtype=np.float32) if SAVE_THEORY_ROOFTOTAL else None
    annual_actual_valid = np.zeros((h, w), dtype=np.float32) if SAVE_ACTUAL_VALIDAREA else None

    roof_total_bbox = read_roof_total_bbox(ROOF_TOTAL_TIF, bbox) if SAVE_THEORY_ROOFTOTAL else None

    rad_resampling = _resampling_enum(RAD_RESAMPLE_METHOD)

    def time_weight(dt_utc: datetime) -> float:
        if mode == "dekad_days":
            return float(dekad_length_days(utc_to_local(dt_utc)))
        return 1.0

    cache = RasterLRUCache(max_open=AREA_CACHE_MAX_OPEN)

    miss_valid = 0
    miss_type = 0
    used_hours = 0

    try:
        for rad_path in tqdm(rad_files, desc="Physical Rad×type_area", ncols=120):
            dt_utc = parse_dt_utc_from_filename(rad_path)

            # ---------- radiation ----------
            with rasterio.open(rad_path) as rad_ds:
                if rad_ds.crs is None or rad_ds.transform is None:
                    raise ValueError(f"Radiation tif lacks a CRS or transform: {rad_path}")
                rad = reproject_rad_to_bbox(rad_ds, dt_utc, bbox, ref_profile, rad_resampling)

            rad = rad * float(RAD_TO_KWH_M2_SCALE) * float(time_weight(dt_utc))

            if annual_rad_sum is not None:
                annual_rad_sum += rad

            if annual_theory is not None:
                annual_theory += rad * roof_total_bbox

            # ---------- valid/type area ----------
            valid_path = valid_path_for_utc_dt(dt_utc)
            type_path = type_path_for_utc_dt(dt_utc)

            if not os.path.exists(valid_path):
                miss_valid += 1
                continue
            if not os.path.exists(type_path):
                miss_type += 1
                continue

            valid_area = read_valid_area_bbox(valid_path, ref_profile, bbox, cache)

            if annual_actual_valid is not None:
                annual_actual_valid += rad * valid_area

            type_area = read_type_area_dict_bbox(type_path, valid_area, ref_profile, bbox, cache)

            # ---------- accumulate physical potential ----------
            hour_total = np.zeros((h, w), dtype=np.float32)
            for typ in TYPE_ORDER:
                contrib = (rad * type_area[typ]).astype(np.float32, copy=False)
                annual_phys[typ] += contrib
                hour_total += contrib

            annual_total += hour_total
            used_hours += 1

        # ---------- save rasters ----------
        for typ in TYPE_ORDER:
            out_path = os.path.join(physical_dir, f"physical_ours_dynamic_{typ}_1000m.tif")
            write_full_tif_with_bbox(
                out_path, prof_1, bbox, annual_phys[typ],
                band_desc=[f"physical_rad_x_type_area_{typ}_{YEAR_LOCAL}_kWh"]
            )

        write_full_tif_with_bbox(
            os.path.join(physical_dir, "physical_ours_dynamic_total_1000m.tif"),
            prof_1, bbox, annual_total,
            band_desc=[f"physical_rad_x_type_area_total_{YEAR_LOCAL}_kWh"]
        )

        if annual_theory is not None:
            write_full_tif_with_bbox(
                os.path.join(physical_dir, "physical_theory_rooftotal_1000m.tif"),
                prof_1, bbox, annual_theory,
                band_desc=[f"physical_rad_x_roof_total_no_shadow_{YEAR_LOCAL}_kWh"]
            )

        if annual_actual_valid is not None:
            write_full_tif_with_bbox(
                os.path.join(physical_dir, "physical_actual_validarea_1000m.tif"),
                prof_1, bbox, annual_actual_valid,
                band_desc=[f"physical_rad_x_valid_area_{YEAR_LOCAL}_kWh"]
            )

        if annual_rad_sum is not None:
            write_full_tif_with_bbox(
                os.path.join(mid_dir, "annual_radiation_sum_kwh_m2_1km.tif"),
                prof_1, bbox, annual_rad_sum,
                band_desc=[f"annual_radiation_sum_{YEAR_LOCAL}_kWh_m2"]
            )

        if SAVE_TYPE_MULTIBAND:
            arr4 = np.stack([annual_phys[typ] for typ in TYPE_ORDER], axis=0)
            write_full_tif_with_bbox(
                os.path.join(mid_dir, "annual_type_area_rad_multiband_1000m.tif"),
                prof_4, bbox, arr4,
                band_desc=[
                    f"physical_{TYPE_ORDER[0]}_{YEAR_LOCAL}_kWh",
                    f"physical_{TYPE_ORDER[1]}_{YEAR_LOCAL}_kWh",
                    f"physical_{TYPE_ORDER[2]}_{YEAR_LOCAL}_kWh",
                    f"physical_{TYPE_ORDER[3]}_{YEAR_LOCAL}_kWh",
                ]
            )

        # ---------- summary ----------
        sums_kwh = {typ: float(np.nansum(annual_phys[typ], dtype=np.float64)) for typ in TYPE_ORDER}
        total_kwh = float(np.nansum(annual_total, dtype=np.float64))
        theory_kwh = float(np.nansum(annual_theory, dtype=np.float64)) if annual_theory is not None else None
        actual_valid_kwh = (
            float(np.nansum(annual_actual_valid, dtype=np.float64))
            if annual_actual_valid is not None else None
        )

        write_summary_csv(
            os.path.join(OUT_DIR, f"annual_physical_summary_{YEAR_LOCAL}.csv"),
            sums_kwh=sums_kwh,
            total_kwh=total_kwh,
            theory_kwh=theory_kwh,
            actual_valid_kwh=actual_valid_kwh,
        )

        summary = {
            "YEAR_LOCAL": YEAR_LOCAL,
            "UTC_OFFSET_HOURS": UTC_OFFSET_HOURS,
            "RAD_DIR": RAD_DIR,
            "RAD_GLOB": RAD_GLOB,
            "RAD_TO_KWH_M2_SCALE": RAD_TO_KWH_M2_SCALE,
            "RAD_RESAMPLE_METHOD": RAD_RESAMPLE_METHOD,
            "TIME_WEIGHT_MODE_input": TIME_WEIGHT_MODE,
            "TIME_WEIGHT_MODE_resolved": mode,
            "AREA_BASE_DIR_1KM": AREA_BASE_DIR_1KM,
            "TYPE_AREA_BAND_MODE": TYPE_AREA_BAND_MODE,
            "TYPE_AREA_3BAND_ORDER": TYPE_AREA_3BAND_ORDER,
            "TYPE_AREA_4BAND_ORDER": TYPE_AREA_4BAND_ORDER,
            "TYPE_ORDER": TYPE_ORDER,
            "REF_TIF": REF_TIF,
            "ROOF_TOTAL_TIF": ROOF_TOTAL_TIF,
            "BBOX_PAD_PIXELS": BBOX_PAD_PIXELS,
            "bbox": {
                "col_off": int(bbox.col_off),
                "row_off": int(bbox.row_off),
                "width": int(bbox.width),
                "height": int(bbox.height),
            },
            "rad_file_count": len(rad_files),
            "used_hours": used_hours,
            "missing_valid_hours": miss_valid,
            "missing_type_hours": miss_type,
            "sum_kWh_by_type": sums_kwh,
            "sum_kWh_dynamic_total": total_kwh,
            "sum_kWh_actual_validarea_check": actual_valid_kwh,
            "sum_kWh_theory_rooftotal_no_shadow": theory_kwh,
            "sum_TWh_by_type": {k: v / 1e9 for k, v in sums_kwh.items()},
            "sum_TWh_dynamic_total": total_kwh / 1e9,
            "notes": [
                "Core formula: physical(type)=sum_h radiation(kWh/m2)*type_area(type,m2).",
                "No PF, DF, power density, or capacity factor is used.",
                "dynamic_total_sum_of_types is the requested total physical potential across functional zones.",
                "actual_validarea_check should be close to dynamic_total_sum_of_types if type_area bands sum to valid_area.",
                "theory_rooftotal_no_shadow is Rad*roof_total and is only a no-shadow reference check."
            ]
        }

        with open(os.path.join(OUT_DIR, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print("\n[DONE] National physical potential written.")
        print(f"OUT_DIR                  = {OUT_DIR}")
        print(f"used_hours               = {used_hours}")
        print(f"missing_valid_hours      = {miss_valid}")
        print(f"missing_type_hours       = {miss_type}")
        print(f"dynamic_total            = {total_kwh:.6f} kWh = {total_kwh/1e9:.6f} TWh")
        for typ in TYPE_ORDER:
            print(f"  {typ:20s} = {sums_kwh[typ]:.6f} kWh = {sums_kwh[typ]/1e9:.6f} TWh")
        if actual_valid_kwh is not None:
            print(f"actual_validarea_check   = {actual_valid_kwh:.6f} kWh = {actual_valid_kwh/1e9:.6f} TWh")
        if theory_kwh is not None:
            print(f"theory_rooftotal         = {theory_kwh:.6f} kWh = {theory_kwh/1e9:.6f} TWh")

    finally:
        cache.close_all()


if __name__ == "__main__":
    main()
