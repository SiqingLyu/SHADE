# -*- coding: utf-8 -*-
"""
[Radiation pathway · 1 km outputs: theory / actual / type (annual; optional monthly) | v5_fastlikeCF]

Compared with v4 (GDAL Warp with nested month/dekad/day loops), this version follows the time-driven structure of the CF pathway:

- iterate over hourly radiation files (RAD_ROOT/YYYYMMDDHH.tif, UTC)
- for each hour:
  1) resample radiation to the 1 km bbox window where roof_total>0 (bbox only, not the national extent)
  2) select valid_area / type_area by mapping the local calendar date (UTC+8) to the dekadal representative day (05/15/25)
     => the dekadal valid area represents about ten days
  3) compute PV (kWh/pixel) and accumulate annually (optionally monthly)

Properties:
- control flow consistent with the CF script (hour-file driven, automatic selection of representative days)
- rasterio.warp.reproject is used (lighter than repeated gdal.Warp(MEM))
- valid/type datasets use an LRU cache to avoid repeated open/close
- annual totals only by default (set OUTPUT_MONTHLY for monthly outputs)

Dependencies: pip install rasterio numpy tqdm
"""

import os
import re
import glob
import calendar
from datetime import datetime, timedelta
from collections import OrderedDict
from typing import Optional, Tuple, List, Dict

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.windows import transform as win_transform
from rasterio.warp import reproject, Resampling
from tqdm import tqdm


# -----------------------------
# CONFIG
# -----------------------------
YEAR = 2018  # local year (Beijing time, UTC+8)

# hourly radiation (UTC; file names contain YYYYMMDDHH), unit W/m2
RAD_ROOT = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '1.SourceData/SunRadiaton/stage2_results_CBRAROI')
RAD_GLOB = r"**\*.tif"   # recursive search
DT_REGEX = r"(\d{10})"
DT_FORMAT = "%Y%m%d%H"

# 1 km OverallArea root (month/rep_day/HH_valid_area.tif)
AREA_ROOT_1KM = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v2_utc_EULUC/OverallArea')

# annual total rooftop area (1 km), used for theory (no shadow)
ROOF_TOTAL_TIF = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v2_utc_EULUC/OverallArea/Annual/2018_roof_area_total.tif')

# output root
OUT_ROOT = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/Comparison/Zhang et.al., 2023/RoofPV_Yearly_DekadAs10Days_1km_35deployable')

# local time zone: Beijing = UTC + 8
UTC_OFFSET_HOURS = 8

# ===== PV conversion + saturation =====
PV_COVER_RATIO = 0.35
SYSTEM_EFF = 0.16
MAX_POWER_DENSITY_WM2 = 10_000_000.0  # upper limit of W/m2_panel (saturation)
WH_TO_KWH = 1.0 / 1000.0              # W * 1h = Wh ; /1000 -> kWh

# ===== radiation -> 1km resampling =====
RAD_RESAMPLE_METHOD = "nearest"  # "nearest" or "bilinear"
RAD_DST_NODATA = -9999.0         # intermediate nodata for warp; converted to 0 later

# ===== bbox crop =====
BBOX_PAD_PIXELS = 5

# ===== output switches =====
ENABLE_THEORY = True
OUTPUT_TYPE = True
OUTPUT_MONTHLY = False  # annual totals only by default

# ===== I/O perf =====
AREA_CACHE_MAX_OPEN = 32

# GeoTIFF creation options (0 outside the bbox)
COMPRESS = "lzw"
PREDICTOR = 2
TILED = True
BLOCK_SIZE = 512
BIGTIFF = "YES"
SPARSE_OK = "YES"

DEBUG = True


# -----------------------------
# UTILS
# -----------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _resampling_enum(name: str) -> Resampling:
    name = (name or "").strip().lower()
    if name in ("nearest", "nn"):
        return Resampling.nearest
    if name in ("bilinear", "linear"):
        return Resampling.bilinear
    raise ValueError(f"Unsupported RAD_RESAMPLE_METHOD={name!r}. Use 'nearest' or 'bilinear'.")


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


def valid_path_for_utc_dt(dt_utc: datetime) -> str:
    """
    Directory: {month_local}/{rep_day_local}/{HH_utc}_valid_area.tif
    """
    dt_local = utc_to_local(dt_utc)
    month = dt_local.month
    rep = dekad_rep_day(dt_local.day)
    hh = dt_utc.hour
    return os.path.join(AREA_ROOT_1KM, str(month), str(rep), f"{hh:02d}_valid_area.tif")


def type_path_for_utc_dt(dt_utc: datetime) -> str:
    dt_local = utc_to_local(dt_utc)
    month = dt_local.month
    rep = dekad_rep_day(dt_local.day)
    hh = dt_utc.hour
    return os.path.join(AREA_ROOT_1KM, str(month), str(rep), f"{hh:02d}_type_area.tif")


def list_rad_files_for_local_year(rad_root: str, year_local: int) -> List[str]:
    patt = os.path.join(rad_root, RAD_GLOB)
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
                          bbox: Window,
                          dst_profile: dict,
                          resampling: Resampling) -> np.ndarray:
    """
    Resample the radiation raster to the target 1 km bbox and return (h,w) float32 in W/m2.
    """
    h = int(bbox.height)
    w = int(bbox.width)

    dst = np.full((h, w), RAD_DST_NODATA, dtype=np.float32)
    dst_transform_win = win_transform(bbox, dst_profile["transform"])

    reproject(
        source=rasterio.band(rad_ds, 1),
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


def pv_kwh_from_rad_and_area(rad_wm2: np.ndarray, area_m2: np.ndarray) -> np.ndarray:
    """As in the earlier script: PV(kWh) = min(rad*eff, max) * (area*cover) / 1000"""
    pv_wm2 = rad_wm2 * SYSTEM_EFF
    pv_wm2 = np.minimum(pv_wm2, MAX_POWER_DENSITY_WM2)
    pv_wm2 = np.maximum(pv_wm2, 0.0)

    panel_area = area_m2 * PV_COVER_RATIO
    panel_area = np.maximum(panel_area, 0.0)

    return (pv_wm2 * panel_area) * WH_TO_KWH


def make_out_profile(base_profile: dict, count: int) -> dict:
    prof = base_profile.copy()
    prof.update(
        driver="GTiff",
        dtype=rasterio.float32,
        count=count,
        nodata=None,  # 0 outside the bbox; nodata is not used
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


# -----------------------------
# MAIN
# -----------------------------
def main():
    ensure_dir(OUT_ROOT)

    if not os.path.exists(ROOF_TOTAL_TIF):
        raise FileNotFoundError(f"ROOF_TOTAL_TIF not found: {ROOF_TOTAL_TIF}")

    rad_files = list_rad_files_for_local_year(RAD_ROOT, YEAR)
    if not rad_files:
        raise FileNotFoundError(f"No radiation files for local YEAR={YEAR} found under: {RAD_ROOT}")

    resampling = _resampling_enum(RAD_RESAMPLE_METHOD)

    # template from roof_total
    base_profile, bbox, roof_total_bbox = read_roof_total_and_bbox(ROOF_TOTAL_TIF, pad=BBOX_PAD_PIXELS)
    prof_1 = make_out_profile(base_profile, count=1)
    prof_3 = make_out_profile(base_profile, count=3)

    h, w = int(bbox.height), int(bbox.width)

    # accumulators (bbox only)
    annual_actual = np.zeros((h, w), dtype=np.float32)
    annual_theory = np.zeros((h, w), dtype=np.float32) if ENABLE_THEORY else None
    annual_type = np.zeros((3, h, w), dtype=np.float32) if OUTPUT_TYPE else None

    month_actual: Dict[int, np.ndarray] = {}
    month_theory: Dict[int, np.ndarray] = {}
    month_type: Dict[int, np.ndarray] = {}

    if OUTPUT_MONTHLY:
        for m in range(1, 13):
            month_actual[m] = np.zeros((h, w), dtype=np.float32)
            if ENABLE_THEORY:
                month_theory[m] = np.zeros((h, w), dtype=np.float32)
            if OUTPUT_TYPE:
                month_type[m] = np.zeros((3, h, w), dtype=np.float32)

    cache = RasterLRUCache(max_open=AREA_CACHE_MAX_OPEN)

    miss_valid = 0
    miss_type = 0
    miss_rad = 0
    used_hours = 0

    try:
        for rad_path in tqdm(rad_files, desc=f"RAD->1km PV (theory/actual/type) {YEAR}"):
            dt_utc = parse_dt_utc_from_filename(rad_path)
            dt_local = utc_to_local(dt_utc)
            month_local = dt_local.month

            # --- radiation (warp to bbox) ---
            with rasterio.open(rad_path) as rad_ds:
                if rad_ds.crs is None or rad_ds.transform is None:
                    raise ValueError(f"Radiation tif lacks a CRS or transform: {rad_path}")
                rad_bbox = reproject_rad_to_bbox(rad_ds, bbox, base_profile, resampling=resampling)

            used_hours += 1

            # --- actual (valid_area) ---
            vp = valid_path_for_utc_dt(dt_utc)
            if not os.path.exists(vp):
                miss_valid += 1
                continue
            vds = cache.get(vp)
            v_area = vds.read(1, window=bbox, masked=False).astype(np.float32, copy=False)
            v_area[~np.isfinite(v_area)] = 0.0
            v_area[v_area < 0] = 0.0

            e_act = pv_kwh_from_rad_and_area(rad_bbox, v_area)
            annual_actual += e_act
            if OUTPUT_MONTHLY:
                month_actual[month_local] += e_act

            # --- theory (roof_total) ---
            if ENABLE_THEORY and (annual_theory is not None):
                e_th = pv_kwh_from_rad_and_area(rad_bbox, roof_total_bbox)
                annual_theory += e_th
                if OUTPUT_MONTHLY:
                    month_theory[month_local] += e_th

            # --- type (3 bands) ---
            if OUTPUT_TYPE and (annual_type is not None):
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

                pv_wm2 = np.minimum(rad_bbox * SYSTEM_EFF, MAX_POWER_DENSITY_WM2)
                pv_wm2 = np.maximum(pv_wm2, 0.0).astype(np.float32, copy=False)
                panel_area = np.maximum(t_area * PV_COVER_RATIO, 0.0)
                e_type = (pv_wm2[np.newaxis, :, :] * panel_area) * WH_TO_KWH  # (3,h,w)

                annual_type += e_type
                if OUTPUT_MONTHLY:
                    month_type[month_local] += e_type

        # ---- write annual outputs ----
        out_yearly = os.path.join(OUT_ROOT, "Yearly")
        ensure_dir(out_yearly)

        write_full_tif_with_bbox(
            os.path.join(out_yearly, f"pv_gen_actual_{YEAR}.tif"),
            prof_1, bbox, annual_actual,
            band_desc=[f"pv_kWh_per_pixel_{YEAR}_actual"]
        )

        if ENABLE_THEORY and (annual_theory is not None):
            write_full_tif_with_bbox(
                os.path.join(out_yearly, f"pv_gen_theory_{YEAR}.tif"),
                prof_1, bbox, annual_theory,
                band_desc=[f"pv_kWh_per_pixel_{YEAR}_theory"]
            )

        if OUTPUT_TYPE and (annual_type is not None):
            write_full_tif_with_bbox(
                os.path.join(out_yearly, f"pv_gen_type_{YEAR}.tif"),
                prof_3, bbox, annual_type,
                band_desc=[
                    f"pv_res_kWh_per_pixel_{YEAR}",
                    f"pv_ind_kWh_per_pixel_{YEAR}",
                    f"pv_com_kWh_per_pixel_{YEAR}",
                ]
            )

        # ---- write monthly outputs (optional) ----
        if OUTPUT_MONTHLY:
            out_monthly_root = os.path.join(OUT_ROOT, "Monthly", str(YEAR))
            ensure_dir(out_monthly_root)
            for m in range(1, 13):
                out_m_dir = os.path.join(out_monthly_root, f"{m:02d}")
                ensure_dir(out_m_dir)
                ym = f"{YEAR}{m:02d}"

                write_full_tif_with_bbox(
                    os.path.join(out_m_dir, f"pv_gen_actual_{ym}.tif"),
                    prof_1, bbox, month_actual[m],
                    band_desc=[f"pv_kWh_per_pixel_{ym}_actual"]
                )

                if ENABLE_THEORY and (annual_theory is not None):
                    write_full_tif_with_bbox(
                        os.path.join(out_m_dir, f"pv_gen_theory_{ym}.tif"),
                        prof_1, bbox, month_theory[m],
                        band_desc=[f"pv_kWh_per_pixel_{ym}_theory"]
                    )

                if OUTPUT_TYPE and (annual_type is not None):
                    write_full_tif_with_bbox(
                        os.path.join(out_m_dir, f"pv_gen_type_{ym}.tif"),
                        prof_3, bbox, month_type[m],
                        band_desc=[
                            f"pv_res_kWh_per_pixel_{ym}",
                            f"pv_ind_kWh_per_pixel_{ym}",
                            f"pv_com_kWh_per_pixel_{ym}",
                        ]
                    )

        print("\n[DONE] Radiation route PV outputs written.")
        print(f"  OUT_ROOT: {OUT_ROOT}")
        print(f"  used_hours: {used_hours}")
        print(f"  Missing valid_area hours: {miss_valid}")
        print(f"  Missing type_area  hours: {miss_type}")
        print(f"  Missing rad hours (after filter): {miss_rad}")

    finally:
        cache.close_all()


if __name__ == "__main__":
    main()
