# -*- coding: utf-8 -*-
"""
national_ours_dynamic_technical_from_cf_typearea.py

Purpose
-------
National 1 km dynamic technical potential using hourly dynamic accumulation as in the Nanjing script:

    annual_tech(type) = Σ_h [ CF_h × type_area_h(type) × DF(type) × PF × POWER_DENSITY ]

The approximation
    BF_equiv = physical_actual / physical_theory
multiplied by pv_theory_cf is not used.

The definition is consistent with the Nanjing script:
    nanjing_ours_dynamic_pipeline_1km_mastergrid_v4_unified_eq255.py

---------------------------------
1. Inputs
---------------------------------
1) hourly CF rasters (national, 1 km)
2) hourly dynamic type_area rasters (national, 1 km)
   - two formats:
     A. 4 bands: rural / urban_residential / industry / public
     B. 3 bands: urban_residential / industry / public
        with rural = valid_area - (sum of the three)
3) hourly valid_area rasters (national, 1 km)
4) PF raster (national, 1 km)
5) FR_* proportion rasters for the four types (national, 1 km)
6) Hp_meanheight_1km (national, 1 km)

---------------------------------
2. Outputs
---------------------------------
Written to OUT_DIR:
- technical/1000m/tech_ours_dynamic_rural_1000m.tif
- technical/1000m/tech_ours_dynamic_urban_residential_1000m.tif
- technical/1000m/tech_ours_dynamic_industry_1000m.tif
- technical/1000m/tech_ours_dynamic_public_1000m.tif
- technical/1000m/tech_ours_dynamic_total_1000m.tif

Intermediate results:
- DF_rural_1km.tif
- DF_urban_residential_1km.tif
- DF_industry_1km.tif
- DF_public_1km.tif
- DF_weighted_1km.tif (check only)
- shared_factor_*.tif
- annual_cf_sum_1km.tif
- run_config.json

---------------------------------
3. Notes
---------------------------------
1. DF follows the type-specific DF rules of Shi et al.;
   accumulation is by functional type, so no DF_weighted is needed for the total.
2. For 3-band type_area the band order is:
   band1=urban_residential, band2=industry, band3=public
   rural = valid_area - sum(three types)
3. Time basis:
   - CF file names are parsed as UTC YYYYMMDDHH
   - type_area / valid_area directories are selected by the Beijing-time (UTC+8) month/rep_day
   - file-name hours are UTC hours
4. The dekadal representative-day directory logic follows CFphysical_1km_fromRadiation_bboxRoofTotal.py,
   applied here to technical potential instead of physical radiation.
"""

from __future__ import annotations

import os
import re
import json
import glob
import calendar
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling
from tqdm import tqdm


# =========================================================
# CONFIG
# =========================================================

YEAR_LOCAL = 2018
UTC_OFFSET_HOURS = 8

# -------- CF input (national, 1 km) --------
CF_DIR = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Capacity/CF_maps')
CF_GLOB = r"**\*.tif"
CF_RESAMPLE_METHOD = "bilinear"   # nearest / bilinear

# -------- dynamic type_area / valid_area (national, 1 km) --------
AREA_BASE_DIR_1KM = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v4_utc_EULUC4_GUB_use255_stream/OverallArea')

# number of type_area bands (3 or 4)
# "auto" / 3 / 4
TYPE_AREA_BAND_MODE = 4

# default band order for 3 bands:
# 1=urban_residential, 2=industry, 3=public
TYPE_AREA_3BAND_ORDER = ["urban_residential", "industry", "public"]

# default band order for 4 bands:
# 1=rural, 2=urban_residential, 3=industry, 4=public
TYPE_AREA_4BAND_ORDER = ["rural", "urban_residential", "industry", "public"]

# -------- reference template (national, 1 km) --------
REF_TIF = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v2_utc_EULUC/OverallArea/Annual/2018_roof_area_total.tif')

# -------- PF / FR / Hp --------
PF_TIF = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/PV_Potential/rebuild_ByShi/PF/PF_aligned_shi2025_4820.tif')
REBUILD_DIR = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/Comparison/Shi et.al.,2025/RebuildResults_v2')

FR_RES_TIF = ""   # empty for automatic search
FR_PUB_TIF = ""
FR_IND_TIF = ""
FR_RUR_TIF = ""
HP_TIF = ""
DF_WEIGHTED_TIF = ""   # optional, checks only, not used in the main calculation

# -------- power density --------
POWER_DENSITY_KW_M2 = 0.168

# -------- output directory --------
OUT_DIR = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis_2024/PV_Potential/National_Ours_Dynamic_Technical_from_CF_TypeArea')

# -------- other --------
OVERWRITE = True
DT_REGEX = r"(\d{10})"
DT_FORMAT = "%Y%m%d%H"
CF_DST_NODATA = -9999.0

TYPE_ORDER = ["rural", "urban_residential", "industry", "public"]

# Shi DF rules
H1 = 6.0
H2 = 24.0


# =========================================================
# BASIC
# =========================================================

def ensure_dir(path: str):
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
    # 4-band names first, then legacy names
    p1 = os.path.join(AREA_BASE_DIR_1KM, str(month), str(rep), f"{hh:02d}_type_area_4band.tif")
    if os.path.exists(p1):
        return p1
    p2 = os.path.join(AREA_BASE_DIR_1KM, str(month), str(rep), f"{hh:02d}_type_area.tif")
    return p2


def _resampling_enum(name: str) -> Resampling:
    name = (name or "").strip().lower()
    if name in ("nearest", "nn"):
        return Resampling.nearest
    if name in ("bilinear", "linear"):
        return Resampling.bilinear
    raise ValueError(f"Unsupported resampling: {name}")


def find_one(patterns) -> Optional[str]:
    for pat in patterns:
        hits = glob.glob(pat)
        if hits:
            hits.sort()
            return hits[0]
    return None


def same_grid(a: rasterio.DatasetReader, b: rasterio.DatasetReader) -> bool:
    return (
        a.crs == b.crs and
        a.width == b.width and
        a.height == b.height and
        np.allclose(a.transform, b.transform, rtol=0, atol=1e-9)
    )


def ensure_match(path: str, ref: rasterio.DatasetReader, tag: str, resampling: Resampling, out_dir: str) -> str:
    with rasterio.open(path) as ds:
        if same_grid(ref, ds):
            return path

    tmp = os.path.join(out_dir, f"_tmp_{tag}_match_ref.tif")
    meta = ref.meta.copy()
    meta.update(dtype="float32", count=1, nodata=-9999.0, compress="lzw", tiled=True, BIGTIFF="IF_SAFER")

    with rasterio.open(path) as src, rasterio.open(tmp, "w", **meta) as dst:
        reproject(
            source=rasterio.band(src, 1),
            destination=rasterio.band(dst, 1),
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=ref.transform,
            dst_crs=ref.crs,
            dst_nodata=-9999.0,
            resampling=resampling,
        )
    return tmp


def ensure_match_multiband(path: str, ref: rasterio.DatasetReader, tag: str, out_dir: str) -> str:
    """
    For multi-band type_area files only; nearest by default.
    """
    with rasterio.open(path) as ds:
        if same_grid(ref, ds):
            return path
        count = ds.count

    tmp = os.path.join(out_dir, f"_tmp_{tag}_match_ref.tif")
    meta = ref.meta.copy()
    meta.update(dtype="float32", count=count, nodata=0.0, compress="lzw", tiled=True, BIGTIFF="IF_SAFER")

    with rasterio.open(path) as src, rasterio.open(tmp, "w", **meta) as dst:
        for b in range(1, src.count + 1):
            reproject(
                source=rasterio.band(src, b),
                destination=rasterio.band(dst, b),
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=ref.transform,
                dst_crs=ref.crs,
                dst_nodata=0.0,
                resampling=Resampling.nearest,
            )
    return tmp


def list_cf_files_for_local_year(cf_dir: str, year_local: int) -> List[str]:
    patt = os.path.join(cf_dir, CF_GLOB)
    files = glob.glob(patt, recursive=True)
    files = [f for f in files if f.lower().endswith((".tif", ".tiff"))]

    out = []
    for f in files:
        if not re.search(DT_REGEX, os.path.basename(f)):
            continue
        dt_utc = parse_dt_utc_from_filename(f)
        dt_local = utc_to_local(dt_utc)
        if dt_local.year == year_local:
            out.append(f)

    out.sort(key=lambda x: utc_to_local(parse_dt_utc_from_filename(x)))
    return out


# =========================================================
# DF
# =========================================================

def df_piecewise(H: np.ndarray, kind: str) -> np.ndarray:
    H = np.clip(H.astype(np.float32), 0.0, 1e6)
    out = np.empty_like(H, dtype=np.float32)

    if kind == "rural":
        out[...] = 0.40
        return out

    if kind == "urban_residential":
        low, high = 0.50, 0.25
    elif kind == "public":
        low, high = 0.60, 0.20
    elif kind == "industry":
        low, high = 0.70, 0.50
    else:
        raise ValueError(kind)

    m1 = H <= H1
    m3 = H >= H2
    m2 = (~m1) & (~m3)
    out[m1] = low
    out[m3] = high
    if np.any(m2):
        w = (H[m2] - H1) / (H2 - H1)
        out[m2] = low + (high - low) * w
    return out


def build_df_maps(ref: rasterio.DatasetReader, out_dir: str):
    rebuild = REBUILD_DIR.rstrip("/\\")

    fr_res = FR_RES_TIF or find_one([
        os.path.join(rebuild, "FR_urban_residential_1km.tif"),
        os.path.join(rebuild, "*FR*urban*res*1km*.tif"),
    ])
    fr_pub = FR_PUB_TIF or find_one([
        os.path.join(rebuild, "FR_public_1km.tif"),
        os.path.join(rebuild, "*FR*public*1km*.tif"),
    ])
    fr_ind = FR_IND_TIF or find_one([
        os.path.join(rebuild, "FR_industry_1km.tif"),
        os.path.join(rebuild, "*FR*industry*1km*.tif"),
    ])
    fr_rur = FR_RUR_TIF or find_one([
        os.path.join(rebuild, "FR_rural_1km.tif"),
        os.path.join(rebuild, "*FR*rural*1km*.tif"),
    ])
    hp = HP_TIF or find_one([
        os.path.join(rebuild, "Hp_meanheight_1km.tif"),
        os.path.join(rebuild, "*Hp*meanheight*1km*.tif"),
    ])

    need = [fr_res, fr_pub, fr_ind, fr_rur, hp]
    missing = [p for p in need if (not p) or (not os.path.exists(p))]
    if missing:
        raise FileNotFoundError("Missing FR/Hp inputs:" "\n" + "\n".join(map(str, missing)))

    fr_res_u = ensure_match(fr_res, ref, "fr_res", Resampling.bilinear, out_dir)
    fr_pub_u = ensure_match(fr_pub, ref, "fr_pub", Resampling.bilinear, out_dir)
    fr_ind_u = ensure_match(fr_ind, ref, "fr_ind", Resampling.bilinear, out_dir)
    fr_rur_u = ensure_match(fr_rur, ref, "fr_rur", Resampling.bilinear, out_dir)
    hp_u = ensure_match(hp, ref, "hp", Resampling.bilinear, out_dir)

    with rasterio.open(fr_res_u) as ds1, \
         rasterio.open(fr_pub_u) as ds2, \
         rasterio.open(fr_ind_u) as ds3, \
         rasterio.open(fr_rur_u) as ds4, \
         rasterio.open(hp_u) as ds5:

        FRr = ds1.read(1).astype(np.float32)
        FRp = ds2.read(1).astype(np.float32)
        FRi = ds3.read(1).astype(np.float32)
        FRu = ds4.read(1).astype(np.float32)
        Hm = ds5.read(1).astype(np.float32)

    FRr = np.clip(np.nan_to_num(FRr, nan=0.0), 0.0, 1.0)
    FRp = np.clip(np.nan_to_num(FRp, nan=0.0), 0.0, 1.0)
    FRi = np.clip(np.nan_to_num(FRi, nan=0.0), 0.0, 1.0)
    FRu = np.clip(np.nan_to_num(FRu, nan=0.0), 0.0, 1.0)
    Hm = np.clip(np.nan_to_num(Hm, nan=0.0), 0.0, None)

    s = FRr + FRp + FRi + FRu
    m = s > 0
    FRr2 = np.zeros_like(FRr, dtype=np.float32)
    FRp2 = np.zeros_like(FRp, dtype=np.float32)
    FRi2 = np.zeros_like(FRi, dtype=np.float32)
    FRu2 = np.zeros_like(FRu, dtype=np.float32)
    FRr2[m] = FRr[m] / s[m]
    FRp2[m] = FRp[m] / s[m]
    FRi2[m] = FRi[m] / s[m]
    FRu2[m] = FRu[m] / s[m]

    DF_res = df_piecewise(Hm, "urban_residential").astype(np.float32)
    DF_pub = df_piecewise(Hm, "public").astype(np.float32)
    DF_ind = df_piecewise(Hm, "industry").astype(np.float32)
    DF_rur = df_piecewise(Hm, "rural").astype(np.float32)

    DF_weighted = (
        FRr2 * DF_res +
        FRp2 * DF_pub +
        FRi2 * DF_ind +
        FRu2 * DF_rur
    ).astype(np.float32)

    return {
        "rural": DF_rur,
        "urban_residential": DF_res,
        "industry": DF_ind,
        "public": DF_pub,
        "weighted": DF_weighted,
    }


# =========================================================
# IO HELPERS
# =========================================================

def save_raster_like(ref: rasterio.DatasetReader, out_path: str, arr: np.ndarray, nodata: float = -9999.0):
    meta = ref.meta.copy()
    meta.update(dtype="float32", count=1, nodata=nodata, compress="lzw", tiled=True, BIGTIFF="IF_SAFER")
    if os.path.exists(out_path) and OVERWRITE:
        os.remove(out_path)
    with rasterio.open(out_path, "w", **meta) as dst:
        out = np.asarray(arr, dtype=np.float32)
        if nodata is not None:
            bad = ~np.isfinite(out)
            out[bad] = nodata
        dst.write(out, 1)


def save_multiband_like(ref: rasterio.DatasetReader, out_path: str, arr3d: np.ndarray, nodata: float = 0.0):
    meta = ref.meta.copy()
    meta.update(dtype="float32", count=arr3d.shape[0], nodata=nodata, compress="lzw", tiled=True, BIGTIFF="IF_SAFER")
    if os.path.exists(out_path) and OVERWRITE:
        os.remove(out_path)
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(arr3d.astype(np.float32))


def reproject_cf_to_ref(cf_ds: rasterio.DatasetReader, dt_utc: datetime, ref: rasterio.DatasetReader, resampling: Resampling) -> np.ndarray:
    band = int(dt_utc.hour) + 1 if cf_ds.count >= 24 else 1
    h, w = ref.height, ref.width
    dst = np.full((h, w), CF_DST_NODATA, dtype=np.float32)

    reproject(
        source=rasterio.band(cf_ds, band),
        destination=dst,
        src_transform=cf_ds.transform,
        src_crs=cf_ds.crs,
        src_nodata=cf_ds.nodata,
        dst_transform=ref.transform,
        dst_crs=ref.crs,
        dst_nodata=CF_DST_NODATA,
        resampling=resampling,
    )

    valid = (dst != CF_DST_NODATA) & np.isfinite(dst)
    dst = np.where(valid, dst, 0.0).astype(np.float32)
    return np.clip(dst, 0.0, 1.0)


# =========================================================
# TYPE AREA READER
# =========================================================

def detect_type_band_mode(type_path: str) -> int:
    with rasterio.open(type_path) as ds:
        if TYPE_AREA_BAND_MODE in (3, 4):
            return int(TYPE_AREA_BAND_MODE)
        if ds.count >= 4:
            return 4
        elif ds.count >= 3:
            return 3
        else:
            raise ValueError(f"type_area bands < 3: {type_path}")


def read_valid_area_on_ref(valid_path: str, ref: rasterio.DatasetReader, out_dir: str) -> np.ndarray:
    valid_u = ensure_match(valid_path, ref, "valid_area_temp", Resampling.nearest, out_dir)
    with rasterio.open(valid_u) as ds:
        arr = ds.read(1).astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr[arr < 0] = 0.0
    return arr


def read_type_area_dict_on_ref(type_path: str, valid_area: np.ndarray, ref: rasterio.DatasetReader, out_dir: str) -> Dict[str, np.ndarray]:
    type_u = ensure_match_multiband(type_path, ref, "type_area_temp", out_dir)

    with rasterio.open(type_u) as ds:
        mode = detect_type_band_mode(type_u)
        arr = ds.read().astype(np.float32)

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr[arr < 0] = 0.0

    out = {k: np.zeros_like(valid_area, dtype=np.float32) for k in TYPE_ORDER}

    if mode == 4:
        band_map = TYPE_AREA_4BAND_ORDER
        for i, typ in enumerate(band_map):
            out[typ] = arr[i, :, :]
    else:
        band_map = TYPE_AREA_3BAND_ORDER
        for i, typ in enumerate(band_map):
            out[typ] = arr[i, :, :]
        rural = valid_area - (out["urban_residential"] + out["industry"] + out["public"])
        rural = np.where(rural > 0, rural, 0.0).astype(np.float32)
        out["rural"] = rural

    # upper-bound constraint so that the sum over types does not exceed valid_area by much
    sum_type = out["rural"] + out["urban_residential"] + out["industry"] + out["public"]
    over = sum_type > valid_area
    if np.any(over):
        ratio = np.ones_like(valid_area, dtype=np.float32)
        ratio[over] = np.where(sum_type[over] > 0, valid_area[over] / sum_type[over], 0.0)
        for k in TYPE_ORDER:
            out[k] = out[k] * ratio

    return out


# =========================================================
# MAIN
# =========================================================

def main():
    ensure_dir(OUT_DIR)
    tech_dir = ensure_dir(os.path.join(OUT_DIR, "technical", "1000m"))
    mid_dir = ensure_dir(os.path.join(OUT_DIR, "mid_products"))

    cf_files = list_cf_files_for_local_year(CF_DIR, YEAR_LOCAL)
    if not cf_files:
        raise FileNotFoundError(f"No CF files found for local year {YEAR_LOCAL} in {CF_DIR}")

    print(f"[INFO] CF files for local year {YEAR_LOCAL}: {len(cf_files)}")

    with rasterio.open(REF_TIF) as ref:
        ref_shape = (ref.height, ref.width)

        # ---------- PF ----------
        if not os.path.exists(PF_TIF):
            raise FileNotFoundError(f"PF_TIF not found: {PF_TIF}")
        pf_u = ensure_match(PF_TIF, ref, "pf", Resampling.bilinear, OUT_DIR)
        with rasterio.open(pf_u) as ds_pf:
            PF = ds_pf.read(1).astype(np.float32)
        PF = np.clip(np.nan_to_num(PF, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)

        # ---------- DF maps ----------
        print("[INFO] Building DF maps ...")
        DF = build_df_maps(ref, OUT_DIR)

        # shared factor by type = DF(type) * PF * POWER_DENSITY
        shared_factor = {}
        for typ in TYPE_ORDER:
            shared_factor[typ] = (DF[typ] * PF * float(POWER_DENSITY_KW_M2)).astype(np.float32)

        # save DF and shared factor
        save_raster_like(ref, os.path.join(mid_dir, "DF_rural_1km.tif"), DF["rural"])
        save_raster_like(ref, os.path.join(mid_dir, "DF_urban_residential_1km.tif"), DF["urban_residential"])
        save_raster_like(ref, os.path.join(mid_dir, "DF_industry_1km.tif"), DF["industry"])
        save_raster_like(ref, os.path.join(mid_dir, "DF_public_1km.tif"), DF["public"])
        save_raster_like(ref, os.path.join(mid_dir, "DF_weighted_1km.tif"), DF["weighted"])

        for typ in TYPE_ORDER:
            save_raster_like(ref, os.path.join(mid_dir, f"shared_factor_{typ}_1km.tif"), shared_factor[typ])

        # ---------- annual accumulators ----------
        annual_cf_sum = np.zeros(ref_shape, dtype=np.float32)
        annual_tech = {k: np.zeros(ref_shape, dtype=np.float32) for k in TYPE_ORDER}

        resampling = _resampling_enum(CF_RESAMPLE_METHOD)

        miss_valid = 0
        miss_type = 0
        used_hours = 0

        for cf_path in tqdm(cf_files, desc="Building national ours dynamic technical", ncols=120):
            dt_utc = parse_dt_utc_from_filename(cf_path)
            dt_local = utc_to_local(dt_utc)

            # ---------- CF ----------
            with rasterio.open(cf_path) as cf_ds:
                CF = reproject_cf_to_ref(cf_ds, dt_utc, ref, resampling)
            annual_cf_sum += CF

            # ---------- valid/type path ----------
            valid_path = valid_path_for_utc_dt(dt_utc)
            type_path = type_path_for_utc_dt(dt_utc)

            if not os.path.exists(valid_path):
                miss_valid += 1
                continue
            if not os.path.exists(type_path):
                miss_type += 1
                continue

            # ---------- valid/type ----------
            valid_area = read_valid_area_on_ref(valid_path, ref, OUT_DIR)
            type_area = read_type_area_dict_on_ref(type_path, valid_area, ref, OUT_DIR)

            # ---------- accumulate ----------
            for typ in TYPE_ORDER:
                # as in the Nanjing script: CF × type_area × DF(type) × PF × power_density
                contrib = (CF * type_area[typ] * shared_factor[typ]).astype(np.float32)
                annual_tech[typ] += contrib

            used_hours += 1

        # ---------- save outputs ----------
        save_raster_like(ref, os.path.join(mid_dir, "annual_cf_sum_1km.tif"), annual_cf_sum)

        total = np.zeros(ref_shape, dtype=np.float32)
        for typ in TYPE_ORDER:
            out_path = os.path.join(tech_dir, f"tech_ours_dynamic_{typ}_1000m.tif")
            save_raster_like(ref, out_path, annual_tech[typ])
            total += annual_tech[typ]

        total_path = os.path.join(tech_dir, "tech_ours_dynamic_total_1000m.tif")
        save_raster_like(ref, total_path, total)

        # ---------- summary ----------
        summary = {
            "YEAR_LOCAL": YEAR_LOCAL,
            "UTC_OFFSET_HOURS": UTC_OFFSET_HOURS,
            "CF_DIR": CF_DIR,
            "AREA_BASE_DIR_1KM": AREA_BASE_DIR_1KM,
            "REF_TIF": REF_TIF,
            "PF_TIF": PF_TIF,
            "REBUILD_DIR": REBUILD_DIR,
            "POWER_DENSITY_KW_M2": POWER_DENSITY_KW_M2,
            "TYPE_AREA_BAND_MODE": TYPE_AREA_BAND_MODE,
            "TYPE_AREA_3BAND_ORDER": TYPE_AREA_3BAND_ORDER,
            "TYPE_AREA_4BAND_ORDER": TYPE_AREA_4BAND_ORDER,
            "CF_RESAMPLE_METHOD": CF_RESAMPLE_METHOD,
            "cf_file_count": len(cf_files),
            "used_hours": used_hours,
            "missing_valid_hours": miss_valid,
            "missing_type_hours": miss_type,
            "sum_rural": float(np.nansum(annual_tech["rural"])),
            "sum_urban_residential": float(np.nansum(annual_tech["urban_residential"])),
            "sum_industry": float(np.nansum(annual_tech["industry"])),
            "sum_public": float(np.nansum(annual_tech["public"])),
            "sum_total": float(np.nansum(total)),
        }

        with open(os.path.join(OUT_DIR, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print("\n[DONE]")
        print(f"OUT_DIR = {OUT_DIR}")
        print(f"used_hours = {used_hours}")
        print(f"missing_valid_hours = {miss_valid}")
        print(f"missing_type_hours = {miss_type}")
        print(f"sum_total = {float(np.nansum(total)):.6f}")


if __name__ == "__main__":
    main()