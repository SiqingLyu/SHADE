# -*- coding: utf-8 -*-
"""
national_static_physical_from_radiation_rooftotal_fr_bf.py

Purpose
-------
National 1 km static physical potential, total and by functional type, following the static formulas
and using the same hourly radiation as the dynamic physical potential.

Formulas
--------
Static total:
    Physical_static,total = Σ_h [ Radiation_h(kWh/m²) × RoofTotal(m²) × BF ]

Static type:
    Physical_static,type  = Σ_h [ Radiation_h(kWh/m²) × RoofTotal(m²) × FR_type × BF ]

RoofTotal, FR_type and BF do not vary by hour, so annual radiation is accumulated first:
    AnnualRadiation = Σ_h Radiation_h(kWh/m²)
and then:
    Physical_static,total = AnnualRadiation × RoofTotal × BF
    Physical_static,type  = AnnualRadiation × RoofTotal × FR_type × BF

This is mathematically equivalent to hourly multiplication and accumulation, and faster.

Outputs
-------
OUT_DIR/
  physical/1000m/
    physical_shi_static_rural_1000m.tif
    physical_shi_static_urban_residential_1000m.tif
    physical_shi_static_industry_1000m.tif
    physical_shi_static_public_1000m.tif
    physical_shi_static_total_1000m.tif

    # optional checks
    physical_shi_static_sum_of_types_1000m.tif
    physical_theory_rooftotal_1000m.tif

  mid_products/
    annual_radiation_sum_kwh_m2_1km_for_static.tif
    static_area_factor_total_rooftotal_x_bf_1000m.tif
    static_area_factor_type_rooftotal_x_fr_x_bf_multiband_1000m.tif

  annual_static_physical_summary_2018.csv
  run_config_static_physical.json

Units
-----
With a correct RAD_TO_KWH_M2_SCALE, rasters are in kWh/pixel;
the summary reports kWh, GWh and TWh.

Dependencies
------------
pip install numpy rasterio tqdm
"""

from __future__ import annotations

import os
import re
import csv
import json
import glob
import calendar
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.windows import transform as win_transform
from rasterio.warp import reproject, Resampling
from tqdm import tqdm


# =============================================================================
# CONFIG
# =============================================================================

YEAR_LOCAL = 2018
UTC_OFFSET_HOURS = 8

# -------------------- Radiation input: filename must contain UTC YYYYMMDDHH ----
RAD_DIR = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '1.SourceData/SunRadiaton/stage2_results_CBRAROI')
RAD_GLOB = r"**\*.tif"

# Radiation unit conversion to kWh/m² per hour.
# - Wh/m²/hour       -> 0.001
# - W/m² hourly mean -> 0.001
# - kWh/m²/hour     -> 1.0
RAD_TO_KWH_M2_SCALE = 0.001

RAD_RESAMPLE_METHOD = "nearest"  # nearest / bilinear
RAD_DST_NODATA = -9999.0

# Time weighting:
# - auto: if the radiation files look like dekad representative days, multiply by dekad length
# - none: no weighting
# - dekad_days: force dekad-length weighting
TIME_WEIGHT_MODE = "auto"

# -------------------- Static factors ------------------------------------------
ROOF_TOTAL_TIF = (
    os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v2_utc_EULUC/OverallArea/Annual/2018_roof_area_total.tif')
)

BF_TIF = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/Comparison/Shi et.al.,2025/RebuildResults_v2/BF_blockscale_1km.tif')

REBUILD_DIR_CANDIDATES = [
    os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/Comparison/Shi et.al.,2025/RebuildResults_v2'),
    os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/Comparison/Shi et.al.,2025/RebuildResults'),
]

FR_FILES = {
    "rural": "FR_rural_1km.tif",
    "urban_residential": "FR_urban_residential_1km.tif",
    "industry": "FR_industry_1km.tif",
    "public": "FR_public_1km.tif",
}

TYPE_ORDER = ["rural", "urban_residential", "industry", "public"]

# BF/FR processing
BF_RESAMPLE_METHOD = "bilinear"  # nearest / bilinear
FR_RESAMPLE_METHOD = "bilinear"  # nearest / bilinear
BF_SCALE = 1.0
FR_SCALE = 1.0
CLIP_BF_TO_0_1 = True
CLIP_FR_TO_0_1 = True

# Reference grid and bbox.
# Usually use roof_total as the national 1 km output template.
REF_TIF = ROOF_TOTAL_TIF
BBOX_PAD_PIXELS = 5

# Output path.
# Default is the same root as the dynamic type-area physical product, but only
# new static files are written, so dynamic outputs will not be overwritten.
OUT_DIR = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Capacity/PV_PHYSICAL_National_from_Radiation_TypeArea')

# Output switches
SAVE_ANNUAL_RADIATION_SUM = True
SAVE_THEORY_ROOFTOTAL = True
SAVE_SUM_OF_TYPES = True
SAVE_STATIC_AREA_FACTORS = True

OVERWRITE = True

# Date parsing
DT_REGEX = r"(\d{10})"
DT_FORMAT = "%Y%m%d%H"

# GeoTIFF creation
COMPRESS = "lzw"
PREDICTOR = 2
TILED = True
BLOCK_SIZE = 512
BIGTIFF = "YES"
SPARSE_OK = "YES"


# =============================================================================
# Basic utilities
# =============================================================================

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


def dekad_length_days(dt_local: datetime) -> int:
    dim = calendar.monthrange(dt_local.year, dt_local.month)[1]
    if dt_local.day <= 10:
        return 10
    if dt_local.day <= 20:
        return 10
    return max(1, dim - 20)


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
    if not files:
        return "none"

    local_dates = set()
    for f in files[:min(len(files), 5000)]:
        dt_local = utc_to_local(parse_dt_utc_from_filename(f))
        local_dates.add(dt_local.strftime("%Y%m%d"))
        if len(local_dates) > 60:
            break

    if len(local_dates) <= 40 and len(files) <= 2000:
        return "dekad_days"
    return "none"


def finite_stats(arr: np.ndarray) -> Dict[str, float]:
    m = np.isfinite(arr)
    if not np.any(m):
        return {"min": np.nan, "max": np.nan, "mean": np.nan, "sum": np.nan}
    return {
        "min": float(np.nanmin(arr[m])),
        "max": float(np.nanmax(arr[m])),
        "mean": float(np.nanmean(arr[m])),
        "sum": float(np.nansum(arr[m], dtype=np.float64)),
    }


# =============================================================================
# Grid / IO
# =============================================================================

def same_grid_profile(ds: rasterio.DatasetReader, profile: dict) -> bool:
    return (
        ds.crs == profile["crs"]
        and ds.width == profile["width"]
        and ds.height == profile["height"]
        and np.allclose(ds.transform, profile["transform"], rtol=0, atol=1e-9)
    )


def compute_nonzero_bbox(ds: rasterio.DatasetReader, pad: int = 0, thr: float = 0.0) -> Optional[Window]:
    H, W = ds.height, ds.width
    min_r, min_c = H, W
    max_r, max_c = -1, -1

    for _, win in ds.block_windows(1):
        arr = ds.read(1, window=win, masked=False).astype(np.float32, copy=False)
        if ds.nodata is not None:
            arr = np.where(arr == ds.nodata, 0.0, arr)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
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
            raise ValueError(f"REF_TIF lacks CRS or transform: {ref_tif}")
        bbox = compute_nonzero_bbox(ds, pad=pad, thr=0.0)
        if bbox is None:
            raise ValueError(f"REF_TIF has no positive pixels: {ref_tif}")
        profile = ds.profile.copy()
    return profile, bbox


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
) -> None:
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


def read_or_reproject_band_to_bbox(
    path: str,
    band: int,
    bbox: Window,
    ref_profile: dict,
    dst_nodata: float = 0.0,
    resampling: Resampling = Resampling.nearest,
    scale: float = 1.0,
    clip_0_1: bool = False,
    clean_negative: bool = True,
) -> np.ndarray:
    h, w = int(bbox.height), int(bbox.width)

    with rasterio.open(path) as ds:
        if ds.crs is None or ds.transform is None:
            raise ValueError(f"Raster lacks CRS or transform: {path}")

        if same_grid_profile(ds, ref_profile):
            arr = ds.read(band, window=bbox, masked=False).astype(np.float32, copy=False)
            if ds.nodata is not None:
                arr = np.where(arr == ds.nodata, 0.0, arr)
        else:
            arr = np.full((h, w), dst_nodata, dtype=np.float32)
            dst_transform = win_transform(bbox, ref_profile["transform"])
            reproject(
                source=rasterio.band(ds, band),
                destination=arr,
                src_transform=ds.transform,
                src_crs=ds.crs,
                src_nodata=ds.nodata,
                dst_transform=dst_transform,
                dst_crs=ref_profile["crs"],
                dst_nodata=dst_nodata,
                resampling=resampling,
            )

    arr = arr.astype(np.float32, copy=False) * float(scale)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if clean_negative:
        arr[arr < 0] = 0.0
    if clip_0_1:
        arr = np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)

    return arr


def reproject_rad_to_bbox(
    rad_ds: rasterio.DatasetReader,
    dt_utc: datetime,
    bbox: Window,
    dst_profile: dict,
    resampling: Resampling,
) -> np.ndarray:
    """
    If radiation file has >=24 bands, use band = UTC hour + 1.
    Otherwise use band 1.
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


def get_fr_tif(typ: str) -> str:
    fn = FR_FILES[typ]
    for root in REBUILD_DIR_CANDIDATES:
        p = os.path.join(root, fn)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"FR tif not found for {typ}: {fn}; searched {REBUILD_DIR_CANDIDATES}")


# =============================================================================
# Summary
# =============================================================================

def write_summary_csv(
    out_csv: str,
    type_sum_kwh: Dict[str, float],
    total_static_kwh: float,
    sum_of_types_kwh: float,
    theory_rooftotal_kwh: Optional[float],
    stats: Dict[str, Dict[str, float]],
) -> None:
    ensure_dir(os.path.dirname(out_csv))
    rows = []

    for typ in TYPE_ORDER:
        val = float(type_sum_kwh.get(typ, 0.0))
        rows.append({
            "category": typ,
            "sum_kWh": f"{val:.6f}",
            "sum_GWh": f"{val / 1e6:.6f}",
            "sum_TWh": f"{val / 1e9:.6f}",
            "share_of_static_total": f"{(val / total_static_kwh) if total_static_kwh > 0 else 0.0:.10f}",
            "note": "Radiation × RoofTotal × FR_type × BF",
        })

    rows.append({
        "category": "static_total_rooftotal_x_bf",
        "sum_kWh": f"{total_static_kwh:.6f}",
        "sum_GWh": f"{total_static_kwh / 1e6:.6f}",
        "sum_TWh": f"{total_static_kwh / 1e9:.6f}",
        "share_of_static_total": "1.0000000000" if total_static_kwh > 0 else "0.0000000000",
        "note": "Radiation × RoofTotal × BF",
    })

    rows.append({
        "category": "static_sum_of_types",
        "sum_kWh": f"{sum_of_types_kwh:.6f}",
        "sum_GWh": f"{sum_of_types_kwh / 1e6:.6f}",
        "sum_TWh": f"{sum_of_types_kwh / 1e9:.6f}",
        "share_of_static_total": f"{(sum_of_types_kwh / total_static_kwh) if total_static_kwh > 0 else 0.0:.10f}",
        "note": "Sum of four type rasters; compare with total to check FR completeness.",
    })

    if theory_rooftotal_kwh is not None:
        rows.append({
            "category": "theory_rooftotal_no_bf",
            "sum_kWh": f"{theory_rooftotal_kwh:.6f}",
            "sum_GWh": f"{theory_rooftotal_kwh / 1e6:.6f}",
            "sum_TWh": f"{theory_rooftotal_kwh / 1e9:.6f}",
            "share_of_static_total": f"{(theory_rooftotal_kwh / total_static_kwh) if total_static_kwh > 0 else 0.0:.10f}",
            "note": "Radiation × RoofTotal; no BF; diagnostic only.",
        })

    # Add compact factor statistics as rows.
    for name, st in stats.items():
        rows.append({
            "category": f"stats_{name}",
            "sum_kWh": "",
            "sum_GWh": "",
            "sum_TWh": "",
            "share_of_static_total": "",
            "note": json.dumps(st, ensure_ascii=False),
        })

    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["category", "sum_kWh", "sum_GWh", "sum_TWh", "share_of_static_total", "note"],
        )
        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    ensure_dir(OUT_DIR)
    physical_dir = ensure_dir(os.path.join(OUT_DIR, "physical", "1000m"))
    mid_dir = ensure_dir(os.path.join(OUT_DIR, "mid_products"))

    for p, name in [
        (REF_TIF, "REF_TIF"),
        (ROOF_TOTAL_TIF, "ROOF_TOTAL_TIF"),
        (BF_TIF, "BF_TIF"),
    ]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"{name} not found: {p}")

    rad_files = list_rad_files_for_local_year(RAD_DIR, YEAR_LOCAL)
    if not rad_files:
        raise FileNotFoundError(f"No radiation files found for local year {YEAR_LOCAL} under: {RAD_DIR}")

    mode = (TIME_WEIGHT_MODE or "auto").strip().lower()
    if mode == "auto":
        mode = infer_time_weight_mode(rad_files)
    if mode not in ("none", "dekad_days"):
        raise ValueError(f"TIME_WEIGHT_MODE must be auto/none/dekad_days, got: {TIME_WEIGHT_MODE!r}")

    print("[INFO] National STATIC physical potential by functional type")
    print(f"[INFO] Formula total = Σ Radiation × RoofTotal × BF")
    print(f"[INFO] Formula type  = Σ Radiation × RoofTotal × FR_type × BF")
    print(f"[INFO] YEAR_LOCAL          = {YEAR_LOCAL}")
    print(f"[INFO] radiation count     = {len(rad_files)}")
    print(f"[INFO] TIME_WEIGHT_MODE    = {TIME_WEIGHT_MODE!r} -> {mode!r}")
    print(f"[INFO] RAD_TO_KWH_M2_SCALE = {RAD_TO_KWH_M2_SCALE}")
    print(f"[INFO] ROOF_TOTAL_TIF      = {ROOF_TOTAL_TIF}")
    print(f"[INFO] BF_TIF              = {BF_TIF}")
    print(f"[INFO] OUT_DIR             = {OUT_DIR}")

    ref_profile, bbox = read_ref_profile_and_bbox(REF_TIF, BBOX_PAD_PIXELS)
    h, w = int(bbox.height), int(bbox.width)
    print(f"[INFO] bbox window         = col={bbox.col_off}, row={bbox.row_off}, w={bbox.width}, h={bbox.height}")

    prof_1 = make_out_profile(ref_profile, count=1, nodata=None)
    prof_4 = make_out_profile(ref_profile, count=4, nodata=None)

    rad_resampling = _resampling_enum(RAD_RESAMPLE_METHOD)

    def time_weight(dt_utc: datetime) -> float:
        if mode == "dekad_days":
            return float(dekad_length_days(utc_to_local(dt_utc)))
        return 1.0

    # -------------------------------------------------------------------------
    # 1) Annual radiation sum
    # -------------------------------------------------------------------------
    annual_rad_sum = np.zeros((h, w), dtype=np.float32)
    used_rad_files = 0

    for rad_path in tqdm(rad_files, desc="Annual radiation sum", ncols=120):
        dt_utc = parse_dt_utc_from_filename(rad_path)
        with rasterio.open(rad_path) as rad_ds:
            if rad_ds.crs is None or rad_ds.transform is None:
                raise ValueError(f"Radiation tif lacks CRS or transform: {rad_path}")
            rad = reproject_rad_to_bbox(rad_ds, dt_utc, bbox, ref_profile, rad_resampling)

        rad = rad * float(RAD_TO_KWH_M2_SCALE) * float(time_weight(dt_utc))
        annual_rad_sum += rad.astype(np.float32, copy=False)
        used_rad_files += 1

    if SAVE_ANNUAL_RADIATION_SUM:
        write_full_tif_with_bbox(
            os.path.join(mid_dir, "annual_radiation_sum_kwh_m2_1km_for_static.tif"),
            prof_1,
            bbox,
            annual_rad_sum,
            band_desc=[f"annual_radiation_sum_{YEAR_LOCAL}_kWh_m2"],
        )

    # -------------------------------------------------------------------------
    # 2) Read static factors
    # -------------------------------------------------------------------------
    roof_total = read_or_reproject_band_to_bbox(
        ROOF_TOTAL_TIF,
        1,
        bbox,
        ref_profile,
        dst_nodata=0.0,
        resampling=Resampling.nearest,
        scale=1.0,
        clip_0_1=False,
        clean_negative=True,
    )

    bf = read_or_reproject_band_to_bbox(
        BF_TIF,
        1,
        bbox,
        ref_profile,
        dst_nodata=0.0,
        resampling=_resampling_enum(BF_RESAMPLE_METHOD),
        scale=BF_SCALE,
        clip_0_1=CLIP_BF_TO_0_1,
        clean_negative=True,
    )

    fr_map: Dict[str, np.ndarray] = {}
    for typ in TYPE_ORDER:
        fr_path = get_fr_tif(typ)
        print(f"[READ] FR {typ}: {fr_path}")
        fr_map[typ] = read_or_reproject_band_to_bbox(
            fr_path,
            1,
            bbox,
            ref_profile,
            dst_nodata=0.0,
            resampling=_resampling_enum(FR_RESAMPLE_METHOD),
            scale=FR_SCALE,
            clip_0_1=CLIP_FR_TO_0_1,
            clean_negative=True,
        )

    # -------------------------------------------------------------------------
    # 3) Static physical potential
    # -------------------------------------------------------------------------
    area_factor_total = (roof_total * bf).astype(np.float32, copy=False)
    physical_total = (annual_rad_sum * area_factor_total).astype(np.float32, copy=False)

    physical_type: Dict[str, np.ndarray] = {}
    area_factor_type: Dict[str, np.ndarray] = {}

    for typ in TYPE_ORDER:
        af = (roof_total * fr_map[typ] * bf).astype(np.float32, copy=False)
        area_factor_type[typ] = af
        physical_type[typ] = (annual_rad_sum * af).astype(np.float32, copy=False)

    physical_sum_types = np.zeros((h, w), dtype=np.float32)
    for typ in TYPE_ORDER:
        physical_sum_types += physical_type[typ]

    theory_rooftotal = (annual_rad_sum * roof_total).astype(np.float32, copy=False) if SAVE_THEORY_ROOFTOTAL else None

    # -------------------------------------------------------------------------
    # 4) Save rasters
    # -------------------------------------------------------------------------
    for typ in TYPE_ORDER:
        write_full_tif_with_bbox(
            os.path.join(physical_dir, f"physical_shi_static_{typ}_1000m.tif"),
            prof_1,
            bbox,
            physical_type[typ],
            band_desc=[f"static_physical_rad_x_rooftotal_x_fr_x_bf_{typ}_{YEAR_LOCAL}_kWh"],
        )

    write_full_tif_with_bbox(
        os.path.join(physical_dir, "physical_shi_static_total_1000m.tif"),
        prof_1,
        bbox,
        physical_total,
        band_desc=[f"static_physical_rad_x_rooftotal_x_bf_total_{YEAR_LOCAL}_kWh"],
    )

    if SAVE_SUM_OF_TYPES:
        write_full_tif_with_bbox(
            os.path.join(physical_dir, "physical_shi_static_sum_of_types_1000m.tif"),
            prof_1,
            bbox,
            physical_sum_types,
            band_desc=[f"static_physical_sum_of_four_types_{YEAR_LOCAL}_kWh"],
        )

    if SAVE_THEORY_ROOFTOTAL and theory_rooftotal is not None:
        write_full_tif_with_bbox(
            os.path.join(physical_dir, "physical_theory_rooftotal_1000m.tif"),
            prof_1,
            bbox,
            theory_rooftotal,
            band_desc=[f"physical_rad_x_roof_total_no_bf_{YEAR_LOCAL}_kWh"],
        )

    if SAVE_STATIC_AREA_FACTORS:
        write_full_tif_with_bbox(
            os.path.join(mid_dir, "static_area_factor_total_rooftotal_x_bf_1000m.tif"),
            prof_1,
            bbox,
            area_factor_total,
            band_desc=["RoofTotal_x_BF_m2_equivalent"],
        )

        arr4 = np.stack([area_factor_type[typ] for typ in TYPE_ORDER], axis=0)
        write_full_tif_with_bbox(
            os.path.join(mid_dir, "static_area_factor_type_rooftotal_x_fr_x_bf_multiband_1000m.tif"),
            prof_4,
            bbox,
            arr4,
            band_desc=[
                "RoofTotal_x_FR_rural_x_BF",
                "RoofTotal_x_FR_urban_residential_x_BF",
                "RoofTotal_x_FR_industry_x_BF",
                "RoofTotal_x_FR_public_x_BF",
            ],
        )

    # -------------------------------------------------------------------------
    # 5) Summary
    # -------------------------------------------------------------------------
    type_sum_kwh = {
        typ: float(np.nansum(physical_type[typ], dtype=np.float64))
        for typ in TYPE_ORDER
    }
    total_static_kwh = float(np.nansum(physical_total, dtype=np.float64))
    sum_of_types_kwh = float(np.nansum(physical_sum_types, dtype=np.float64))
    theory_rooftotal_kwh = (
        float(np.nansum(theory_rooftotal, dtype=np.float64))
        if theory_rooftotal is not None
        else None
    )

    stats = {
        "annual_rad_sum_kwh_m2": finite_stats(annual_rad_sum),
        "roof_total_m2": finite_stats(roof_total),
        "bf": finite_stats(bf),
        "area_factor_total_rooftotal_x_bf": finite_stats(area_factor_total),
    }
    for typ in TYPE_ORDER:
        stats[f"fr_{typ}"] = finite_stats(fr_map[typ])
        stats[f"area_factor_{typ}_rooftotal_x_fr_x_bf"] = finite_stats(area_factor_type[typ])

    summary_csv = os.path.join(OUT_DIR, f"annual_static_physical_summary_{YEAR_LOCAL}.csv")
    write_summary_csv(
        summary_csv,
        type_sum_kwh=type_sum_kwh,
        total_static_kwh=total_static_kwh,
        sum_of_types_kwh=sum_of_types_kwh,
        theory_rooftotal_kwh=theory_rooftotal_kwh,
        stats=stats,
    )

    run_config = {
        "YEAR_LOCAL": YEAR_LOCAL,
        "UTC_OFFSET_HOURS": UTC_OFFSET_HOURS,
        "formula_total": "sum_h Radiation_h(kWh/m2) * RoofTotal(m2) * BF",
        "formula_type": "sum_h Radiation_h(kWh/m2) * RoofTotal(m2) * FR_type * BF",
        "equivalent_implementation": "AnnualRadiationSum * static area factors",
        "RAD_DIR": RAD_DIR,
        "RAD_GLOB": RAD_GLOB,
        "RAD_TO_KWH_M2_SCALE": RAD_TO_KWH_M2_SCALE,
        "RAD_RESAMPLE_METHOD": RAD_RESAMPLE_METHOD,
        "TIME_WEIGHT_MODE_input": TIME_WEIGHT_MODE,
        "TIME_WEIGHT_MODE_resolved": mode,
        "ROOF_TOTAL_TIF": ROOF_TOTAL_TIF,
        "BF_TIF": BF_TIF,
        "BF_SCALE": BF_SCALE,
        "CLIP_BF_TO_0_1": CLIP_BF_TO_0_1,
        "REBUILD_DIR_CANDIDATES": REBUILD_DIR_CANDIDATES,
        "FR_FILES": FR_FILES,
        "FR_SCALE": FR_SCALE,
        "CLIP_FR_TO_0_1": CLIP_FR_TO_0_1,
        "TYPE_ORDER": TYPE_ORDER,
        "REF_TIF": REF_TIF,
        "BBOX_PAD_PIXELS": BBOX_PAD_PIXELS,
        "bbox": {
            "col_off": int(bbox.col_off),
            "row_off": int(bbox.row_off),
            "width": int(bbox.width),
            "height": int(bbox.height),
        },
        "used_rad_files": used_rad_files,
        "sum_kWh_by_type": type_sum_kwh,
        "sum_kWh_static_total_rooftotal_x_bf": total_static_kwh,
        "sum_kWh_static_sum_of_types": sum_of_types_kwh,
        "sum_kWh_theory_rooftotal_no_bf": theory_rooftotal_kwh,
        "stats": stats,
        "outputs": {
            "physical_dir": physical_dir,
            "mid_dir": mid_dir,
            "summary_csv": summary_csv,
        },
    }

    with open(os.path.join(OUT_DIR, "run_config_static_physical.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    print("\n[DONE] National STATIC physical potential written.")
    print(f"OUT_DIR                    = {OUT_DIR}")
    print(f"used_rad_files             = {used_rad_files}")
    print(f"static_total               = {total_static_kwh:.6f} kWh = {total_static_kwh / 1e9:.6f} TWh")
    print(f"static_sum_of_types        = {sum_of_types_kwh:.6f} kWh = {sum_of_types_kwh / 1e9:.6f} TWh")
    for typ in TYPE_ORDER:
        print(f"  {typ:20s} = {type_sum_kwh[typ]:.6f} kWh = {type_sum_kwh[typ] / 1e9:.6f} TWh")
    if theory_rooftotal_kwh is not None:
        print(f"theory_rooftotal_no_bf     = {theory_rooftotal_kwh:.6f} kWh = {theory_rooftotal_kwh / 1e9:.6f} TWh")
    print(f"summary_csv                = {summary_csv}")


if __name__ == "__main__":
    main()
