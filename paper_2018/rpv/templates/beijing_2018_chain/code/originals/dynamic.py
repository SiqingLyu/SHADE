
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Nanjing dynamic pathway (unified master-grid version)
=====================================================
Principles
----------
1) A single 1 km master grid is generated from ROOF_TOTAL_TIF_1KM and the Nanjing administrative boundary;
2) All 1 km results are produced on this master grid only:
   - rebuild_type_area_1km
   - hourly_generation_ours_1km_nanjing.csv
   - technical/1000m/*.tif
   - deployable/1000m/*.tif
3) type_area, technical and deployable share the same bbox;
4) theta follows the Shi-style load / revenue / self-consumption / ramp constraints.

Notes
-----
- Only 1 km results are written.
- Dynamic type_area is rebuilt from 10 m shadow bits, CBRA and EULUC and aggregated directly to the master grid; rooftops are defined by eq255.
- Annual technical potential is accumulated hourly on the master grid, sharing the grid with hourly_generation, theta and deployable.
"""

from __future__ import annotations
import os
import re
import math
import json
import glob
import calendar
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

import rasterio
from rasterio.windows import Window
from rasterio.windows import from_bounds as window_from_bounds
from rasterio.windows import transform as win_transform
from rasterio.features import geometry_mask, geometry_window, rasterize
from rasterio.warp import reproject, Resampling
import geopandas as gpd
from shapely.geometry import box
from pyproj import Transformer
from affine import Affine

# =============================================================================
# CONFIG
# =============================================================================
CONFIG = dict(
    CITY_NAME="南京市",
    AOI_SHP=r"__ROOT_DRIVE_N__\1.SourceData\ShpRoIs\ChinaAdminDivisonSHP-master\3. City\city.shp",
    AOI_FIELD="ct_name",
    GUB_SHP=r"__ROOT_DRIVE_N__\1.SourceData\GUB2018\China\GUB_China_wgs84.shp",

    YEAR=2018,
    YEAR_LOCAL=2018,
    LOCAL_UTC_OFFSET_H=8,

    # 10m source data
    CBRA_DIR=r"__ROOT_DRIVE_N__\1.SourceData\CBRA\2018-10m",
    CBRA_YEAR=2018,
    EULUC_DIR=r"__ROOT_DRIVE_N__\1.SourceData\EULUC_10m",
    SHADOW_KIND="BOTH",
    SHADOW_ROOT=r"__ROOT_DRIVE_L__\Shadows_fixed\BothShadow\2018",
    SHADOW_FILE_PATTERN="{PREFIX}_{LON}_{LAT}_shadows.tif",
    ROOF_VALID_MODE="eq255",  # rooftop definition: eq255

    # 1km reference / static factors
    # ROOF_TOTAL_TIF_1KM=r"__ROOT_DRIVE_N__\2.Statistic\Shadows_fixed\ShadowResults_1km_truearea\ShadowMaskedSunRadiation_Both_v4_utc_EULUC4_GUB_use255_stream\OverallArea\Annual\2018_roof_area_total.tif",
    ROOF_TOTAL_TIF_1KM=r"__ROOT_DRIVE_N__\2.Statistic\Shadows_fixed\ShadowResults_1km_truearea\ShadowMaskedSunRadiation_Both_v2_utc_EULUC\OverallArea\Annual\2018_roof_area_total.tif", # old one,
    PHYSICAL_ACTUAL_TIF_1KM=r"__ROOT_DRIVE_N__\2.Statistic\Capacity\PV_PHYSICAL_from_Radiation_1km_bboxRoofTotal\annual\physical_rad_actual_2018.tif",
    PHYSICAL_THEORY_TIF_1KM=r"__ROOT_DRIVE_N__\2.Statistic\Capacity\PV_PHYSICAL_from_Radiation_1km_bboxRoofTotal\annual\physical_rad_theory_2018.tif",
    PF_TIF_1KM=r"__ROOT_DRIVE_N__\3.Analysis\PV_Potential\rebuild_ByShi\PF\PF_aligned_shi2025_4820.tif",
    REBUILD_DIR_1KM=r"__ROOT_DRIVE_N__\3.Analysis\Comparison\Shi et.al.,2025\RebuildResults_v2",

    # CF / load / economy
    CF_DIR=r"__ROOT_DRIVE_N__\2.Statistic\Capacity\CF_maps",
    CF_PATTERN="{YYYY}{MM:02d}{DD:02d}{HH:02d}_CF.tif",
    CF_RESAMPLE_METHOD="bilinear",
    LOAD_SHAPE_DIR=r"__ROOT_DRIVE_N__\3.Analysis\Comparison\Shi et.al.,2025\Load_shape_by_building_0221\3A\JiangsuNanjing",

    POWER_DENSITY_KW_M2=0.168,
    BBOX_PAD_PIXELS=5,
    BLOCK=1024,

    # CBRA / EULUC tile index system (must match actual filename lattice)
    TILE_LON0=73.5,
    TILE_LAT0=54.3,
    TILE_DEG=0.5,

    # ANNUAL_ELECTRICITY_KWH={
    #     "urban_residential": 920_638 * 10_000,
    #     "public":            2_494_994 * 10_000,
    #     "industry":          3_763_361 * 10_000,
    #     "rural":             (25_417 + 268_259) * 10_000,
    # },
    ANNUAL_ELECTRICITY_KWH = {
        "urban_residential": 734_268 * 10_000,
        "public":            1_734_407 * 10_000,
        "industry":          3_381_783 * 10_000,
        "rural":             (18_389 + 195_158) * 10_000,
    },

    PENETRATION_MODE="manual",
    MANUAL_PENETRATION={
        "A_h_urban_residential": 0.25,
        "A_c_urban_residential": 0.55,
        "A_h_public":            0.45,
        "A_c_public":            0.80,
        "A_h_industry":          0.45,
        "A_c_industry":          0.80,
        "A_h_rural":             0.25,
        "A_c_rural":             0.55,
    },
    GDP_PER_CAPITA_2005USD=9000.0,
    HDD18=900.0,
    CDD18=650.0,
    CLIMATE_ZONE="3A",

    SELF_CONSUMPTION_MIN=0.50,
    RAMP_MULTIPLIER_UR_PB_RR=1.50,
    RAMP_MULTIPLIER_INDUSTRY_MEANLOAD=0.50,
    FEEDIN_PEAK_MULTIPLIER=1.0,

    INVESTMENT_COST_CNY_PER_W=5.9,
    DISCOUNT_RATE=0.045,
    LIFETIME_YEARS=25,
    FEED_IN_TARIFF_CNY_PER_KWH=0.378,
    RESIDENT_PEAK_PRICE=0.5583,
    RESIDENT_VALLEY_PRICE=0.3583,
    PUBLIC_FLAT_PRICE=0.78,
    INDUSTRY_FLAT_PRICE=0.74,
    PUBLIC_TOU_CATEGORY="single_ge_100kva",
    INDUSTRY_TOU_CATEGORY="single_ge_100kva",
    THETA_GRID_SIZE=1001,

    # master-grid aligned cache / output
    OUT_DIR=r"__ROOT_DRIVE_N__\3.Analysis\Comparison\Shi et.al.,2025\Nanjing_shi_vs_ours_mastergrid_v2\01_ours_dynamic_areafixed_oldone_2018",
    REBUILT_TYPE_AREA_1KM_DIRNAME="rebuild_type_area_1km",
    REUSE_REBUILT_TYPE_AREA_1KM=False,  # caches are rebuilt for the eq255 rooftop definition (gt0 results are not reused)
    EXISTING_REBUILT_TYPE_AREA_1KM_DIR=r"",
)

TYPE_ORDER = ["rural", "urban_residential", "industry", "public"]
TYPE_TO_CLASS_CODE = {"rural": 1, "urban_residential": 2, "industry": 3, "public": 4}
DT_REGEX = r"(\d{10})"
DT_FORMAT = "%Y%m%d%H"
MASK24 = np.uint32((1 << 24) - 1)
CF_DST_NODATA = -9999.0

# =============================================================================
# DATACLASSES
# =============================================================================
@dataclass
class MasterGrid:
    bbox: Window
    shape: Tuple[int, int]
    city_mask: np.ndarray
    ref_profile: dict
    transform: Affine
    crs: object
    roof_total: np.ndarray

@dataclass
class SparseRoofBlock1km:
    win_abs: Window
    roof_flat_idx: np.ndarray
    target_flat_idx: np.ndarray
    type_code: np.ndarray
    area_m2: np.ndarray

@dataclass
class SparseTypeAreaTemplate1km:
    valid_idx: np.ndarray
    valid_area_m2: np.ndarray
    type_idx: Dict[str, np.ndarray]
    type_area_m2: Dict[str, np.ndarray]
    area_sums_m2: Dict[str, float]

@dataclass
class StaticCapacityOurs:
    tech_cap_kw: Dict[str, float]
    shared_factor_map: np.ndarray

# =============================================================================
# BASIC HELPERS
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

def utc_to_local(dt_utc: datetime, offset_h: int) -> datetime:
    return dt_utc + timedelta(hours=int(offset_h))

def month_day_groups(year: int, month: int) -> List[Tuple[int, int, int]]:
    dim = calendar.monthrange(year, month)[1]
    return [(5, 1, 10), (15, 11, 20), (25, 21, dim)]

def dekad_rep_day(day_local: int) -> int:
    if day_local <= 10:
        return 5
    elif day_local <= 20:
        return 15
    return 25

def fmt_lonlat_dot(v: float) -> str:
    s = f"{v:.1f}"
    return "0.0" if s == "-0.0" else s

def fmt_lonlat_p(v: float) -> str:
    return fmt_lonlat_dot(v).replace(".", "p")

def _resampling_enum(name: str) -> Resampling:
    name = (name or "").strip().lower()
    if name in ("nearest", "nn"):
        return Resampling.nearest
    if name in ("bilinear", "linear"):
        return Resampling.bilinear
    raise ValueError(f"Unsupported resampling: {name}")

def same_grid(a: rasterio.DatasetReader, b: rasterio.DatasetReader) -> bool:
    return (
        a.crs == b.crs and
        a.width == b.width and
        a.height == b.height and
        np.allclose(a.transform, b.transform, rtol=0, atol=1e-9)
    )

def make_gtiff_profile(*, crs, transform, width: int, height: int, count: int,
                       dtype: str = "float32", nodata: float = -9999.0,
                       compress: str = "lzw", prefer_block: int = 256) -> dict:
    width = int(width)
    height = int(height)
    use_tiled = (width >= 16) and (height >= 16)
    prof = dict(
        driver="GTiff",
        crs=crs,
        transform=transform,
        width=width,
        height=height,
        count=int(count),
        dtype=dtype,
        nodata=nodata,
        compress=compress,
        BIGTIFF="IF_SAFER",
    )
    if use_tiled:
        bx = min(int(prefer_block), width)
        by = min(int(prefer_block), height)
        bx = max(16, (bx // 16) * 16)
        by = max(16, (by // 16) * 16)
        prof.update(tiled=True, blockxsize=bx, blockysize=by)
    else:
        prof.update(tiled=False)
    return prof

def iter_subwindows(full: Window, block: int):
    H = int(full.height)
    W = int(full.width)
    for r0 in range(0, H, block):
        h = min(block, H - r0)
        for c0 in range(0, W, block):
            w = min(block, W - c0)
            yield Window(full.col_off + c0, full.row_off + r0, w, h)

def find_one(patterns: List[str]) -> str:
    for pat in patterns:
        hits = glob.glob(pat)
        if hits:
            hits.sort()
            return hits[0]
    return ""

def ensure_match(path: str, ref: rasterio.DatasetReader, tag: str, resampling: Resampling, out_dir: str) -> str:
    with rasterio.open(path) as ds:
        if same_grid(ref, ds):
            return path
    tmp = os.path.join(out_dir, f"_tmp_{tag}_match_ref.tif")
    with rasterio.open(path) as src:
        meta = ref.meta.copy()
        meta.update(dtype="float32", count=1, nodata=-9999.0, compress="lzw", tiled=True, BIGTIFF="IF_SAFER")
        with rasterio.open(tmp, "w", **meta) as dst:
            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref.transform,
                dst_crs=ref.crs,
                dst_nodata=-9999.0,
                resampling=resampling,
            )
    return tmp

def write_master_raster(out_path: str, arr: np.ndarray, master: MasterGrid, city_nodata: bool = True):
    prof = make_gtiff_profile(
        crs=master.crs, transform=master.transform, width=master.shape[1], height=master.shape[0],
        count=1, dtype="float32", nodata=-9999.0
    )
    data = np.asarray(arr, dtype=np.float32).copy()
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if city_nodata:
        data[~master.city_mask] = -9999.0
    if os.path.exists(out_path):
        os.remove(out_path)
    with rasterio.open(out_path, "w", **prof) as ds:
        ds.write(data, 1)

def write_master_multiband(out_path: str, arrs: List[np.ndarray], master: MasterGrid, nodata: float = 0.0):
    prof = make_gtiff_profile(
        crs=master.crs, transform=master.transform, width=master.shape[1], height=master.shape[0],
        count=len(arrs), dtype="float32", nodata=nodata
    )
    if os.path.exists(out_path):
        os.remove(out_path)
    with rasterio.open(out_path, "w", **prof) as ds:
        for i, arr in enumerate(arrs, start=1):
            ds.write(np.asarray(arr, dtype=np.float32), i)

# =============================================================================
# MASTER GRID
# =============================================================================
def build_city_mask(reference_tif: str, city_shp: str, city_field: str, city_name: str) -> np.ndarray:
    gdf = gpd.read_file(city_shp)
    gdf = gdf[gdf[city_field] == city_name]
    if len(gdf) == 0:
        raise ValueError(f"City not found in shp: {city_name}")
    with rasterio.open(reference_tif) as ref:
        geoms = gdf.to_crs(ref.crs).geometry
        mask = rasterize(
            [(g, 1) for g in geoms if g is not None and not g.is_empty],
            out_shape=(ref.height, ref.width),
            transform=ref.transform,
            fill=0,
            all_touched=False,
            dtype="uint8",
        )
    return mask.astype(bool)

def compute_city_bbox_from_mask(mask: np.ndarray, pad: int = 0) -> Window:
    rr, cc = np.where(mask)
    if rr.size == 0:
        raise ValueError("City mask is empty on reference grid.")
    r0 = max(0, int(rr.min()) - int(pad))
    r1 = min(mask.shape[0] - 1, int(rr.max()) + int(pad))
    c0 = max(0, int(cc.min()) - int(pad))
    c1 = min(mask.shape[1] - 1, int(cc.max()) + int(pad))
    return Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)

def prepare_master_grid(cfg: dict) -> MasterGrid:
    city_mask_full = build_city_mask(cfg["ROOF_TOTAL_TIF_1KM"], cfg["AOI_SHP"], cfg["AOI_FIELD"], cfg["CITY_NAME"])
    with rasterio.open(cfg["ROOF_TOTAL_TIF_1KM"]) as ref:
        roof_total_full = ref.read(1).astype(np.float32)
        city_use_mask = city_mask_full & np.isfinite(roof_total_full) & (roof_total_full > 0)
        bbox = compute_city_bbox_from_mask(city_use_mask, pad=int(cfg["BBOX_PAD_PIXELS"]))
        transform = win_transform(bbox, ref.transform)
        shape = (int(bbox.height), int(bbox.width))
        roof_total = ref.read(1, window=bbox).astype(np.float32)
        roof_total = np.nan_to_num(roof_total, nan=0.0, posinf=0.0, neginf=0.0)
        city_mask = city_mask_full[int(bbox.row_off):int(bbox.row_off+bbox.height),
                                   int(bbox.col_off):int(bbox.col_off+bbox.width)]
        prof = ref.profile.copy()
        prof.update(
            width=shape[1], height=shape[0], transform=transform,
            count=1, dtype="float32", nodata=-9999.0
        )
        return MasterGrid(
            bbox=bbox, shape=shape, city_mask=city_mask, ref_profile=prof,
            transform=transform, crs=ref.crs, roof_total=roof_total
        )

# =============================================================================
# 10m SOURCE / TILE HELPERS
# =============================================================================
def load_city_geom(cfg: dict):
    gdf = gpd.read_file(cfg["AOI_SHP"])
    gdf = gdf[gdf[cfg["AOI_FIELD"]] == cfg["CITY_NAME"]]
    if len(gdf) == 0:
        raise ValueError(f"City not found: {cfg['CITY_NAME']}")
    geom = gdf.geometry.union_all()
    return geom, gdf.crs, gdf

def load_gub_geom_for_city(cfg: dict, city_gdf: gpd.GeoDataFrame):
    city_wgs = city_gdf.to_crs("EPSG:4326")
    minx, miny, maxx, maxy = city_wgs.total_bounds
    try:
        gub = gpd.read_file(cfg["GUB_SHP"], bbox=(minx, miny, maxx, maxy))
    except TypeError:
        gub = gpd.read_file(cfg["GUB_SHP"])
        gub = gub[gub.intersects(box(minx, miny, maxx, maxy))]
    if len(gub) == 0:
        return None, city_wgs.crs
    gub = gub.to_crs(city_wgs.crs)
    geom = gub.geometry.union_all()
    return geom, gub.crs

def cbra_tile_path(cfg: dict, lon: float, lat: float) -> Optional[str]:
    y = int(cfg["CBRA_YEAR"])
    lon_p = fmt_lonlat_p(lon)
    lat_p = fmt_lonlat_p(lat)
    cand = os.path.join(cfg["CBRA_DIR"], f"CBRA_{y}_{lon_p}_{lat_p}.tif")
    if os.path.exists(cand):
        return cand
    hits = glob.glob(os.path.join(cfg["CBRA_DIR"], f"**/CBRA_{y}_{lon_p}_{lat_p}.tif"), recursive=True)
    if hits:
        return hits[0]
    hits = glob.glob(os.path.join(cfg["CBRA_DIR"], f"**/*{lon_p}*{lat_p}*.tif"), recursive=True)
    return hits[0] if hits else None

def euluc_tile_path(cfg: dict, lon: float, lat: float) -> Optional[str]:
    lon_p = fmt_lonlat_p(lon)
    lat_p = fmt_lonlat_p(lat)
    cand = os.path.join(cfg["EULUC_DIR"], f"{lon_p}_{lat_p}.tif")
    if os.path.exists(cand):
        return cand
    hits = glob.glob(os.path.join(cfg["EULUC_DIR"], f"**/{lon_p}_{lat_p}.tif"), recursive=True)
    if hits:
        return hits[0]
    hits = glob.glob(os.path.join(cfg["EULUC_DIR"], f"**/*{lon_p}*{lat_p}*.tif"), recursive=True)
    return hits[0] if hits else None

def shadow_tile_path(cfg: dict, month: int, rep_day: int, lon: float, lat: float) -> Optional[str]:
    prefix = cfg["SHADOW_KIND"].upper()
    folder = os.path.join(cfg["SHADOW_ROOT"], str(month), str(rep_day))
    lon_s = fmt_lonlat_dot(lon)
    lat_s = fmt_lonlat_dot(lat)
    name = cfg["SHADOW_FILE_PATTERN"].format(PREFIX=prefix, LON=lon_s, LAT=lat_s)
    p = os.path.join(folder, name)
    if os.path.exists(p):
        return p
    hits = glob.glob(os.path.join(folder, f"{prefix}_*{lon_s}*_*{lat_s}*_shadows.tif"))
    return hits[0] if hits else None

@dataclass
class Tile:
    lon: float
    lat: float
    cbra: str

def build_tiles_from_aoi(cfg: dict, aoi_geom_wgs84) -> List[Tile]:
    # IMPORTANT: tile names follow the shifted lattice defined by TILE_LON0/TILE_LAT0,
    # not a generic integer/half-degree lattice.
    minx, miny, maxx, maxy = aoi_geom_wgs84.bounds
    lon0 = float(cfg["TILE_LON0"])
    lat0 = float(cfg["TILE_LAT0"])
    step = float(cfg["TILE_DEG"])

    kx_min = int(math.floor((minx - lon0) / step))
    kx_max = int(math.ceil((maxx - lon0) / step)) + 1
    ky_min = int(math.ceil((lat0 - maxy) / step))
    ky_max = int(math.ceil((lat0 - miny) / step)) + 1

    tiles: List[Tile] = []
    seen = set()
    for kx in range(kx_min, kx_max + 1):
        lon = round(lon0 + step * kx, 1)
        for ky in range(ky_min, ky_max + 1):
            lat = round(lat0 - step * ky, 1)
            cbra = cbra_tile_path(cfg, lon, lat)
            if cbra and (lon, lat) not in seen:
                tiles.append(Tile(lon=lon, lat=lat, cbra=cbra))
                seen.add((lon, lat))
    return tiles

def read_raster_to_ref_window(src_path: Optional[str], ref_ds: rasterio.DatasetReader,
                              full_win: Window, resampling: Resampling,
                              fill_value: float = 0.0) -> np.ndarray:
    h = int(full_win.height)
    w = int(full_win.width)
    if (src_path is None) or (not os.path.exists(src_path)):
        return np.full((h, w), fill_value, dtype=np.float32)
    with rasterio.open(src_path) as src:
        try:
            if same_grid(src, ref_ds):
                arr = src.read(1, window=full_win).astype(np.float32, copy=False)
                arr = np.nan_to_num(arr, nan=fill_value, posinf=fill_value, neginf=fill_value)
                return arr.astype(np.float32, copy=False)
        except Exception:
            pass
        dst = np.full((h, w), fill_value, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=win_transform(full_win, ref_ds.transform),
            dst_crs=ref_ds.crs,
            dst_nodata=fill_value,
            resampling=resampling,
        )
        dst = np.nan_to_num(dst, nan=fill_value, posinf=fill_value, neginf=fill_value)
        return dst.astype(np.float32, copy=False)

def build_roof_mask(cbra: np.ndarray, mode: str) -> np.ndarray:
    mode = (mode or "gt0").lower()
    if mode == "eq255":
        return cbra == 255
    return cbra > 0

def row_pixel_area_m2_from_ds(ds: rasterio.DatasetReader, row_off: int, nrows: int) -> np.ndarray:
    # CBRA is a 10 m projected raster; the projected resolution is used directly
    if ds.crs is not None and ds.crs.is_projected:
        rx, ry = ds.res
        return np.full((nrows,), abs(float(rx) * float(ry)), dtype=np.float64)
    return np.full((nrows,), 100.0, dtype=np.float64)

def classify_euluc4(euluc: np.ndarray, urban_mask: np.ndarray, aoi_mask: np.ndarray) -> np.ndarray:
    e = euluc.astype(np.int32, copy=False)
    out = np.zeros(e.shape, dtype=np.uint8)
    inside = aoi_mask > 0
    out[inside & (urban_mask == 0)] = 1
    urb = inside & (urban_mask == 1)
    out[urb & (e == 101)] = 2
    out[urb & (e == 301)] = 3
    out[urb & (e != 101) & (e != 301)] = 4
    return out

# =============================================================================
# SPARSE BLOCKS -> MASTER GRID TYPE_AREA
# =============================================================================
def prepare_sparse_roof_blocks_1km(cfg: dict, master: MasterGrid) -> Dict[Tuple[float, float], List[SparseRoofBlock1km]]:
    city_geom, city_crs, city_gdf = load_city_geom(cfg)
    city_wgs = city_gdf.to_crs("EPSG:4326")
    gub_geom, gub_crs = load_gub_geom_for_city(cfg, city_gdf)
    tiles = build_tiles_from_aoi(cfg, city_wgs.geometry.union_all())
    if not tiles:
        raise RuntimeError(f"No CBRA tiles found for city AOI. Check TILE_LON0/TILE_LAT0/TILE_DEG and CBRA_DIR: {cfg['CBRA_DIR']}")

    out: Dict[Tuple[float, float], List[SparseRoofBlock1km]] = {}
    Href, Wref = master.shape
    ref_transform = master.transform
    ref_crs = master.crs

    for tile in tqdm(tiles, desc="Preparing sparse roof blocks", ncols=110):
        with rasterio.open(tile.cbra) as cbra_ds:
            aoi_series = gpd.GeoSeries([city_geom], crs=("EPSG:4326" if city_crs is None else city_crs))
            aoi_in = aoi_series.to_crs(cbra_ds.crs).iloc[0]
            if not box(*cbra_ds.bounds).intersects(aoi_in):
                continue
            try:
                full_win = geometry_window(cbra_ds, [aoi_in], pad_x=0, pad_y=0, north_up=True)
            except Exception:
                minx, miny, maxx, maxy = aoi_in.bounds
                full_win = window_from_bounds(minx, miny, maxx, maxy, transform=cbra_ds.transform)
                full_win = full_win.round_offsets().round_lengths()
            full_win = full_win.intersection(Window(0, 0, cbra_ds.width, cbra_ds.height))
            if full_win.width <= 0 or full_win.height <= 0:
                continue

            out_h, out_w = int(full_win.height), int(full_win.width)
            out_transform = rasterio.windows.transform(full_win, cbra_ds.transform)
            aoi_mask = ~geometry_mask([aoi_in], out_shape=(out_h, out_w), transform=out_transform, invert=False)

            if gub_geom is None:
                urban_mask_full = np.zeros((out_h, out_w), dtype=np.uint8)
            else:
                gub_series = gpd.GeoSeries([gub_geom], crs=("EPSG:4326" if gub_crs is None else gub_crs))
                gub_in = gub_series.to_crs(cbra_ds.crs).iloc[0]
                urban_mask_full = (~geometry_mask([gub_in], out_shape=(out_h, out_w), transform=out_transform, invert=False)).astype(np.uint8)

            euluc = read_raster_to_ref_window(euluc_tile_path(cfg, tile.lon, tile.lat), cbra_ds, full_win,
                                              Resampling.nearest, fill_value=0.0).astype(np.int32)
            class4 = classify_euluc4(euluc, urban_mask_full, aoi_mask.astype(np.uint8))

            transformer = None
            if cbra_ds.crs != ref_crs:
                transformer = Transformer.from_crs(cbra_ds.crs, ref_crs, always_xy=True)

            sparse_blocks: List[SparseRoofBlock1km] = []
            for win_abs in iter_subwindows(full_win, int(cfg["BLOCK"])):
                win_rel = Window(
                    col_off=int(win_abs.col_off - full_win.col_off),
                    row_off=int(win_abs.row_off - full_win.row_off),
                    width=int(win_abs.width),
                    height=int(win_abs.height),
                )
                h, w = int(win_abs.height), int(win_abs.width)
                aoi_blk = aoi_mask[int(win_rel.row_off):int(win_rel.row_off)+h,
                                   int(win_rel.col_off):int(win_rel.col_off)+w]
                class_blk = class4[int(win_rel.row_off):int(win_rel.row_off)+h,
                                   int(win_rel.col_off):int(win_rel.col_off)+w]
                cbra = cbra_ds.read(1, window=win_abs)
                roof = build_roof_mask(cbra, cfg["ROOF_VALID_MODE"]) & aoi_blk
                if not np.any(roof):
                    continue
                rr_local, cc_local = np.where(roof)
                row_area = row_pixel_area_m2_from_ds(cbra_ds, int(win_abs.row_off), h).astype(np.float32, copy=False)
                area_vals = row_area[rr_local].astype(np.float32, copy=False)

                rr_abs = rr_local + int(win_abs.row_off)
                cc_abs = cc_local + int(win_abs.col_off)
                x = cbra_ds.transform.c + (cc_abs + 0.5) * cbra_ds.transform.a + (rr_abs + 0.5) * cbra_ds.transform.b
                y = cbra_ds.transform.f + (cc_abs + 0.5) * cbra_ds.transform.d + (rr_abs + 0.5) * cbra_ds.transform.e
                if transformer is not None:
                    x, y = transformer.transform(x, y)
                r_ref, c_ref = rasterio.transform.rowcol(ref_transform, x, y, op=np.floor)
                r_ref = np.asarray(r_ref, dtype=np.int64)
                c_ref = np.asarray(c_ref, dtype=np.int64)
                good = (r_ref >= 0) & (r_ref < Href) & (c_ref >= 0) & (c_ref < Wref)
                if not np.any(good):
                    continue

                rr_local = rr_local[good]
                cc_local = cc_local[good]
                type_code = class_blk[rr_local, cc_local].astype(np.uint8, copy=False)
                good_type = type_code > 0
                if not np.any(good_type):
                    continue

                rr_local = rr_local[good_type]
                cc_local = cc_local[good_type]
                type_code = type_code[good_type]
                area_vals = area_vals[good][good_type].astype(np.float32, copy=False)
                r_ref = r_ref[good][good_type]
                c_ref = c_ref[good][good_type]

                roof_flat_idx = (rr_local.astype(np.int64) * int(w) + cc_local.astype(np.int64)).astype(np.int64, copy=False)
                target_flat_idx = (r_ref.astype(np.int64) * int(Wref) + c_ref.astype(np.int64)).astype(np.int64, copy=False)

                sparse_blocks.append(SparseRoofBlock1km(
                    win_abs=win_abs,
                    roof_flat_idx=roof_flat_idx,
                    target_flat_idx=target_flat_idx,
                    type_code=type_code,
                    area_m2=area_vals,
                ))

            if sparse_blocks:
                out[(float(tile.lon), float(tile.lat))] = sparse_blocks

    if not out:
        raise RuntimeError("No sparse roof blocks prepared.")
    return out


def aggregate_original_type_area_1km_from_sparse_blocks(
    sparse_blocks_by_tile: Dict[Tuple[float, float], List[SparseRoofBlock1km]],
    master: MasterGrid,
) -> Dict[str, np.ndarray]:
    flat = {typ: np.zeros(master.shape[0] * master.shape[1], dtype=np.float32) for typ in TYPE_ORDER}
    for blocks in sparse_blocks_by_tile.values():
        for blk in blocks:
            idx = blk.target_flat_idx.astype(np.int64, copy=False)
            area = blk.area_m2.astype(np.float32, copy=False)
            type_code = blk.type_code.astype(np.uint8, copy=False)
            for typ in TYPE_ORDER:
                m = (type_code == TYPE_TO_CLASS_CODE[typ])
                if np.any(m):
                    np.add.at(flat[typ], idx[m], area[m])

    out = {}
    for typ in TYPE_ORDER:
        arr = flat[typ].reshape(master.shape)
        arr[~master.city_mask] = 0.0
        out[typ] = arr.astype(np.float32, copy=False)
    return out


def compute_corrected_tech_capacity_ours(
    type_area_total_1km: Dict[str, np.ndarray],
    shared_factor_map: np.ndarray,
    master: MasterGrid,
) -> Dict[str, float]:
    tech_cap_kw: Dict[str, float] = {}
    sf = np.asarray(shared_factor_map, dtype=np.float32)
    for typ in TYPE_ORDER:
        cap = np.asarray(type_area_total_1km[typ], dtype=np.float32) * sf
        cap[~master.city_mask] = 0.0
        tech_cap_kw[typ] = float(np.sum(cap, dtype=np.float64))
    return tech_cap_kw


def write_original_type_area_rasters(out_dir: str, master: MasterGrid, type_area_total_1km: Dict[str, np.ndarray]) -> Dict[str, str]:
    area_dir = ensure_dir(os.path.join(out_dir, "original_type_area", "1000m"))
    paths = {}
    total = np.zeros(master.shape, dtype=np.float32)
    for typ in TYPE_ORDER:
        arr = np.asarray(type_area_total_1km[typ], dtype=np.float32)
        arr[~master.city_mask] = 0.0
        p = os.path.join(area_dir, f"roof_area_original_{typ}_1000m.tif")
        write_master_raster(p, arr, master, city_nodata=True)
        paths[typ] = p
        total += arr
    total_p = os.path.join(area_dir, "roof_area_original_total_1000m.tif")
    write_master_raster(total_p, total, master, city_nodata=True)
    paths["total"] = total_p
    return paths


def aggregate_sparse_index_sum(idx: np.ndarray, val: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if idx.size == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)
    order = np.argsort(idx, kind="mergesort")
    idx_sorted = idx[order].astype(np.int64, copy=False)
    val_sorted = val[order].astype(np.float64, copy=False)
    uniq, first = np.unique(idx_sorted, return_index=True)
    sums = np.add.reduceat(val_sorted, first).astype(np.float32, copy=False)
    return uniq.astype(np.int64, copy=False), sums

def compute_dynamic_type_area_template_1km(cfg: dict,
                                           sparse_blocks_by_tile: Dict[Tuple[float, float], List[SparseRoofBlock1km]],
                                           master: MasterGrid,
                                           month: int, rep_day: int, hour_local: int) -> SparseTypeAreaTemplate1km:
    valid_idx_parts: List[np.ndarray] = []
    valid_val_parts: List[np.ndarray] = []
    type_idx_parts = {typ: [] for typ in TYPE_ORDER}
    type_val_parts = {typ: [] for typ in TYPE_ORDER}

    for (lon, lat), blocks in sparse_blocks_by_tile.items():
        sp = shadow_tile_path(cfg, month, rep_day, lon, lat)
        if (sp is None) or (not os.path.exists(sp)):
            continue
        with rasterio.open(sp) as sh_ds:
            for blk in blocks:
                sh = sh_ds.read(1, window=blk.win_abs).astype(np.uint32, copy=False) & MASK24
                vals = sh.ravel()[blk.roof_flat_idx]
                sunlit = (((vals >> np.uint32(hour_local)) & np.uint32(1)) == 1)
                if not np.any(sunlit):
                    continue

                idx = blk.target_flat_idx[sunlit].astype(np.int64, copy=False)
                area = blk.area_m2[sunlit].astype(np.float32, copy=False)

                # keep only the valid city area within the master grid
                keep_city = master.city_mask.ravel()[idx]
                if not np.any(keep_city):
                    continue
                idx = idx[keep_city]
                area = area[keep_city]
                type_code = blk.type_code[sunlit][keep_city]

                u_idx, u_area = aggregate_sparse_index_sum(idx, area)
                if u_idx.size:
                    valid_idx_parts.append(u_idx)
                    valid_val_parts.append(u_area)

                for typ in TYPE_ORDER:
                    code = TYPE_TO_CLASS_CODE[typ]
                    mt = (type_code == code)
                    if not np.any(mt):
                        continue
                    t_idx, t_area = aggregate_sparse_index_sum(idx[mt], area[mt])
                    if t_idx.size:
                        type_idx_parts[typ].append(t_idx)
                        type_val_parts[typ].append(t_area)

    if valid_idx_parts:
        valid_idx, valid_area = aggregate_sparse_index_sum(np.concatenate(valid_idx_parts), np.concatenate(valid_val_parts))
    else:
        valid_idx = np.empty((0,), dtype=np.int64)
        valid_area = np.empty((0,), dtype=np.float32)

    type_idx = {}
    type_area = {}
    area_sums = {"valid_area": float(valid_area.sum())}
    for typ in TYPE_ORDER:
        if type_idx_parts[typ]:
            idx_cat = np.concatenate(type_idx_parts[typ])
            val_cat = np.concatenate(type_val_parts[typ])
            idx_u, val_u = aggregate_sparse_index_sum(idx_cat, val_cat)
        else:
            idx_u = np.empty((0,), dtype=np.int64)
            val_u = np.empty((0,), dtype=np.float32)
        type_idx[typ] = idx_u
        type_area[typ] = val_u
        area_sums[typ] = float(val_u.sum())

    return SparseTypeAreaTemplate1km(
        valid_idx=valid_idx,
        valid_area_m2=valid_area,
        type_idx=type_idx,
        type_area_m2=type_area,
        area_sums_m2=area_sums,
    )

def save_sparse_type_area_template_1km(out_root: str, master: MasterGrid,
                                       month: int, rep_day: int, hour_local: int,
                                       tpl: SparseTypeAreaTemplate1km):
    subdir = ensure_dir(os.path.join(out_root, str(month), str(rep_day)))
    valid_path = os.path.join(subdir, f"{hour_local:02d}_valid_area.tif")
    type_path = os.path.join(subdir, f"{hour_local:02d}_type_area_4band.tif")

    valid_flat = np.zeros(master.shape[0] * master.shape[1], dtype=np.float32)
    valid_flat[tpl.valid_idx] = tpl.valid_area_m2
    valid_arr = valid_flat.reshape(master.shape)

    type_arrs = []
    for typ in TYPE_ORDER:
        flat = np.zeros(master.shape[0] * master.shape[1], dtype=np.float32)
        flat[tpl.type_idx[typ]] = tpl.type_area_m2[typ]
        type_arrs.append(flat.reshape(master.shape))

    write_master_raster(valid_path, valid_arr, master, city_nodata=False)
    write_master_multiband(type_path, type_arrs, master, nodata=0.0)

def load_sparse_type_area_template_1km_from_cache(cache_root: str, master: MasterGrid,
                                                  month: int, rep_day: int, hour_local: int) -> SparseTypeAreaTemplate1km:
    subdir = os.path.join(cache_root, str(month), str(rep_day))
    valid_path = os.path.join(subdir, f"{hour_local:02d}_valid_area.tif")
    type_path = os.path.join(subdir, f"{hour_local:02d}_type_area_4band.tif")
    if (not os.path.exists(valid_path)) or (not os.path.exists(type_path)):
        raise FileNotFoundError(f"Cached type_area template not found: {month}, {rep_day}, {hour_local}")
    with rasterio.open(valid_path) as ds_valid:
        if ds_valid.width != master.shape[1] or ds_valid.height != master.shape[0] or not np.allclose(ds_valid.transform, master.transform):
            raise ValueError("Cached valid_area grid does not match master grid.")
        valid_arr = ds_valid.read(1).astype(np.float32, copy=False)
    with rasterio.open(type_path) as ds_type:
        if ds_type.count < 4:
            raise ValueError(f"Cached type_area raster must have 4 bands: {type_path}")
        if ds_type.width != master.shape[1] or ds_type.height != master.shape[0] or not np.allclose(ds_type.transform, master.transform):
            raise ValueError("Cached type_area grid does not match master grid.")
        type_arrs = {typ: ds_type.read(i).astype(np.float32, copy=False) for i, typ in enumerate(TYPE_ORDER, start=1)}

    valid_flat = valid_arr.ravel()
    valid_idx = np.flatnonzero(valid_flat > 0).astype(np.int64, copy=False)
    valid_area = valid_flat[valid_idx].astype(np.float32, copy=False)

    type_idx = {}
    type_area = {}
    area_sums = {"valid_area": float(valid_area.sum())}
    for typ in TYPE_ORDER:
        flat = type_arrs[typ].ravel()
        idx = np.flatnonzero(flat > 0).astype(np.int64, copy=False)
        vals = flat[idx].astype(np.float32, copy=False)
        type_idx[typ] = idx
        type_area[typ] = vals
        area_sums[typ] = float(vals.sum())

    return SparseTypeAreaTemplate1km(
        valid_idx=valid_idx, valid_area_m2=valid_area,
        type_idx=type_idx, type_area_m2=type_area, area_sums_m2=area_sums
    )

# =============================================================================
# STATIC CAPACITY / PF / DF
# =============================================================================
H1 = 6.0
H2 = 24.0

def df_piecewise(height_m: np.ndarray, kind: str) -> np.ndarray:
    h = np.clip(height_m.astype(np.float32, copy=False), 0.0, 1e6)
    out = np.empty_like(h, dtype=np.float32)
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
    m1 = h <= H1
    m3 = h >= H2
    m2 = (~m1) & (~m3)
    out[m1] = low
    out[m3] = high
    out[m2] = low + (high - low) * ((h[m2] - H1) / (H2 - H1))
    return out

def prepare_static_capacity_ours(cfg: dict, master: MasterGrid, out_dir: str) -> StaticCapacityOurs:
    rebuild = cfg["REBUILD_DIR_1KM"]
    fr_res = find_one([
        os.path.join(rebuild, "FR_urban_residential_1km.tif"),
        os.path.join(rebuild, "*FR*urban*res*1km*.tif"),
    ])
    fr_pub = find_one([
        os.path.join(rebuild, "FR_public_1km.tif"),
        os.path.join(rebuild, "*FR*public*1km*.tif"),
    ])
    fr_ind = find_one([
        os.path.join(rebuild, "FR_industry_1km.tif"),
        os.path.join(rebuild, "*FR*industry*1km*.tif"),
    ])
    fr_rur = find_one([
        os.path.join(rebuild, "FR_rural_1km.tif"),
        os.path.join(rebuild, "*FR*rural*1km*.tif"),
    ])

    need = [cfg["ROOF_TOTAL_TIF_1KM"], cfg["PF_TIF_1KM"], cfg["PHYSICAL_ACTUAL_TIF_1KM"], cfg["PHYSICAL_THEORY_TIF_1KM"],
            fr_res, fr_pub, fr_ind, fr_rur]
    missing = [p for p in need if (not p) or (not os.path.exists(p))]
    if missing:
        raise FileNotFoundError("Missing required 1km inputs:" "\n" + "\n".join(map(str, missing)))

    with rasterio.open(cfg["ROOF_TOTAL_TIF_1KM"]) as ref:
        resamp = Resampling.nearest
        pf_u = ensure_match(cfg["PF_TIF_1KM"], ref, "pf1km", resamp, out_dir)
        pa_u = ensure_match(cfg["PHYSICAL_ACTUAL_TIF_1KM"], ref, "pa1km", resamp, out_dir)
        pt_u = ensure_match(cfg["PHYSICAL_THEORY_TIF_1KM"], ref, "pt1km", resamp, out_dir)
        fr_res_u = ensure_match(fr_res, ref, "fr_res", resamp, out_dir)
        fr_pub_u = ensure_match(fr_pub, ref, "fr_pub", resamp, out_dir)
        fr_ind_u = ensure_match(fr_ind, ref, "fr_ind", resamp, out_dir)
        fr_rur_u = ensure_match(fr_rur, ref, "fr_rur", resamp, out_dir)
        hp_tif = find_one([
            os.path.join(rebuild, "Hp_meanheight_1km.tif"),
            os.path.join(rebuild, "*Hp*meanheight*1km*.tif"),
        ])
        if not hp_tif:
            raise FileNotFoundError("Hp_meanheight_1km.tif not found.")
        hp_u = ensure_match(hp_tif, ref, "hp1km", resamp, out_dir)

    bbox = master.bbox
    with rasterio.open(pf_u) as ds_pf, \
         rasterio.open(pa_u) as ds_pa, \
         rasterio.open(pt_u) as ds_pt, \
         rasterio.open(fr_res_u) as ds_fr_res, \
         rasterio.open(fr_pub_u) as ds_fr_pub, \
         rasterio.open(fr_ind_u) as ds_fr_ind, \
         rasterio.open(fr_rur_u) as ds_fr_rur, \
         rasterio.open(hp_u) as ds_hp:

        pf = np.clip(np.nan_to_num(ds_pf.read(1, window=bbox).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
        physical_actual = np.nan_to_num(ds_pa.read(1, window=bbox).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        physical_theory = np.nan_to_num(ds_pt.read(1, window=bbox).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        hp = np.clip(np.nan_to_num(ds_hp.read(1, window=bbox).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)

        with np.errstate(divide="ignore", invalid="ignore"):
            bf_ours_eq = np.where(physical_theory > 0, physical_actual / physical_theory, 0.0)
        bf_ours_eq = np.clip(np.nan_to_num(bf_ours_eq, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0).astype(np.float32)

        fr = {
            "urban_residential": np.clip(np.nan_to_num(ds_fr_res.read(1, window=bbox).astype(np.float32), nan=0.0), 0.0, 1.0),
            "public":            np.clip(np.nan_to_num(ds_fr_pub.read(1, window=bbox).astype(np.float32), nan=0.0), 0.0, 1.0),
            "industry":          np.clip(np.nan_to_num(ds_fr_ind.read(1, window=bbox).astype(np.float32), nan=0.0), 0.0, 1.0),
            "rural":             np.clip(np.nan_to_num(ds_fr_rur.read(1, window=bbox).astype(np.float32), nan=0.0), 0.0, 1.0),
        }

    fr_sum = fr["urban_residential"] + fr["public"] + fr["industry"] + fr["rural"]
    m = fr_sum > 0
    for k in fr:
        tmp = fr[k].copy()
        tmp[m] = tmp[m] / fr_sum[m]
        tmp[~master.city_mask] = 0.0
        fr[k] = tmp

    df_weighted = (
        fr["urban_residential"] * df_piecewise(hp, "urban_residential") +
        fr["public"]            * df_piecewise(hp, "public") +
        fr["industry"]          * df_piecewise(hp, "industry") +
        fr["rural"]             * df_piecewise(hp, "rural")
    ).astype(np.float32, copy=False)
    df_weighted[~master.city_mask] = 0.0
    pf[~master.city_mask] = 0.0

    tech_cap_kw = {}
    for k in TYPE_ORDER:
        cap = master.roof_total * fr[k] * bf_ours_eq * df_weighted * pf * float(cfg["POWER_DENSITY_KW_M2"])
        cap[~master.city_mask] = 0.0
        tech_cap_kw[k] = float(cap.sum())

    shared_factor_map = (df_weighted * pf * float(cfg["POWER_DENSITY_KW_M2"])).astype(np.float32, copy=False)
    shared_factor_map[~master.city_mask] = 0.0
    return StaticCapacityOurs(tech_cap_kw=tech_cap_kw, shared_factor_map=shared_factor_map)

# =============================================================================
# HOURLY CF / LOAD / TOU
# =============================================================================
def list_cf_files_for_local_year(cf_dir: str, year_local: int, offset_h: int) -> List[str]:
    patt = os.path.join(cf_dir, "**", "*.tif")
    files = glob.glob(patt, recursive=True)
    files = [f for f in files if f.lower().endswith((".tif", ".tiff"))]
    out = []
    for f in files:
        if not re.search(DT_REGEX, os.path.basename(f)):
            continue
        dt_utc = parse_dt_utc_from_filename(f)
        dt_local = utc_to_local(dt_utc, offset_h)
        if dt_local.year == year_local:
            out.append(f)
    out.sort(key=lambda x: utc_to_local(parse_dt_utc_from_filename(x), offset_h))
    return out

def reproject_cf_to_master(cf_ds: rasterio.DatasetReader, dt_utc: datetime,
                           master: MasterGrid, resampling: Resampling) -> np.ndarray:
    band = int(dt_utc.hour) + 1 if cf_ds.count >= 24 else 1
    h, w = master.shape
    dst = np.full((h, w), CF_DST_NODATA, dtype=np.float32)
    reproject(
        source=rasterio.band(cf_ds, band),
        destination=dst,
        src_transform=cf_ds.transform,
        src_crs=cf_ds.crs,
        src_nodata=cf_ds.nodata,
        dst_transform=master.transform,
        dst_crs=master.crs,
        dst_nodata=CF_DST_NODATA,
        resampling=resampling,
    )
    valid = (dst != CF_DST_NODATA) & np.isfinite(dst)
    dst = np.where(valid, dst, 0.0).astype(np.float32)
    dst[~master.city_mask] = 0.0
    return np.clip(dst, 0.0, 1.0)

def compute_penetration_formula(cfg: dict) -> Dict[str, float]:
    hdd18 = float(cfg["HDD18"])
    cdd18 = float(cfg["CDD18"])
    gdp_2005usd = float(cfg["GDP_PER_CAPITA_2005USD"])
    climate_zone = str(cfg["CLIMATE_ZONE"])
    S_h = 1.0 - 0.949 * np.exp(-0.00187 * hdd18)
    S_c = 1.0 - 0.949 * np.exp(-0.00187 * cdd18)
    E = 1.0 / (1.0 + np.exp(-0.304 / 1000.0 * gdp_2005usd + 4.152))
    cold_zones = {"1A", "1B", "1C", "2A", "2B"}
    warm_zones = {"3A", "3B", "4A", "4B", "5A", "5B", "4C"}
    if climate_zone in cold_zones:
        A_h_ur = 0.0
        A_h_rural = 0.3 * S_h * E
        A_h_pub = 0.1 * S_h
        A_h_ind = 0.1 * S_h
    elif climate_zone in warm_zones:
        A_h_ur = S_h * E
        A_h_rural = S_h * E
        A_h_pub = S_h
        A_h_ind = S_h
    else:
        raise ValueError(f"Unsupported climate zone: {climate_zone}")
    A_c_ur = S_c * E
    A_c_rural = S_c * E
    A_c_pub = S_c
    A_c_ind = S_c
    return {
        "A_h_urban_residential": float(A_h_ur),
        "A_c_urban_residential": float(A_c_ur),
        "A_h_public": float(A_h_pub),
        "A_c_public": float(A_c_pub),
        "A_h_industry": float(A_h_ind),
        "A_c_industry": float(A_c_ind),
        "A_h_rural": float(A_h_rural),
        "A_c_rural": float(A_c_rural),
    }

def read_shape_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    need = {"heating", "cooling", "electric"}
    if not need.issubset(df.columns):
        raise ValueError(f"Missing columns in {path}: {need - set(df.columns)}")
    return df

def build_final_hourly_loads(cfg: dict) -> Tuple[pd.DataFrame, Dict[str, float]]:
    if str(cfg["PENETRATION_MODE"]).lower() == "manual":
        pen = dict(cfg["MANUAL_PENETRATION"])
    else:
        pen = compute_penetration_formula(cfg)

    load_dir = cfg["LOAD_SHAPE_DIR"]
    paths = {
        "zhuzhai": os.path.join(load_dir, "zhuzhai.csv"),
        "bangong": os.path.join(load_dir, "bangong.csv"),
        "shangchang": os.path.join(load_dir, "shangchang.csv"),
        "gongchang": os.path.join(load_dir, "gongchang.csv"),
        "nongcunzhuzhai": os.path.join(load_dir, "nongcunzhuzhai.csv"),
    }
    for p in paths.values():
        if not os.path.exists(p):
            raise FileNotFoundError(p)

    res = read_shape_csv(paths["zhuzhai"])
    office = read_shape_csv(paths["bangong"])
    mall = read_shape_csv(paths["shangchang"])
    ind = read_shape_csv(paths["gongchang"])
    rural = read_shape_csv(paths["nongcunzhuzhai"])
    if not (len(res) == len(office) == len(mall) == len(ind) == len(rural) == 8760):
        raise ValueError("Expected 8760 rows for all load-shape CSVs.")

    public_h = office["heating"].to_numpy(dtype=np.float64) + mall["heating"].to_numpy(dtype=np.float64)
    public_c = office["cooling"].to_numpy(dtype=np.float64) + mall["cooling"].to_numpy(dtype=np.float64)
    public_e = office["electric"].to_numpy(dtype=np.float64) + mall["electric"].to_numpy(dtype=np.float64)

    annual_elec = cfg["ANNUAL_ELECTRICITY_KWH"]
    raw = {
        "urban_residential": pen["A_h_urban_residential"] * res["heating"].to_numpy(dtype=np.float64)
                             + pen["A_c_urban_residential"] * res["cooling"].to_numpy(dtype=np.float64)
                             + res["electric"].to_numpy(dtype=np.float64),
        "public": pen["A_h_public"] * public_h + pen["A_c_public"] * public_c + public_e,
        "industry": pen["A_h_industry"] * ind["heating"].to_numpy(dtype=np.float64)
                    + pen["A_c_industry"] * ind["cooling"].to_numpy(dtype=np.float64)
                    + ind["electric"].to_numpy(dtype=np.float64),
        "rural": pen["A_h_rural"] * rural["heating"].to_numpy(dtype=np.float64)
                 + pen["A_c_rural"] * rural["cooling"].to_numpy(dtype=np.float64)
                 + rural["electric"].to_numpy(dtype=np.float64),
    }

    out = pd.DataFrame(index=np.arange(8760))
    for k, arr in raw.items():
        s = arr.sum()
        if s <= 0:
            raise ValueError(f"Raw load for {k} has non-positive annual sum.")
        shape = arr / s
        out[f"shape_{k}"] = shape
        out[f"load_{k}_kWh"] = shape * annual_elec[k]
    t0 = datetime(int(cfg["YEAR_LOCAL"]), 1, 1, 0, 0, 0)
    out.insert(0, "time_local", [t0 + timedelta(hours=i) for i in range(8760)])
    return out, pen

def _get_tou_category_factors(category: str) -> Tuple[float, float]:
    category = str(category).strip().lower()
    if category == "single_ge_100kva":
        return 1.70, 0.35
    if category == "single_lt_100kva":
        return 1.60, 0.35
    if category == "two_part":
        return 1.80, 0.35
    raise ValueError(f"Unsupported TOU category: {category}")

def _is_summer_winter(month: int) -> bool:
    return month in (6, 7, 8, 12, 1, 2)

def _classify_js_public_industry_bucket(ts: datetime) -> str:
    h = int(ts.hour)
    if _is_summer_winter(int(ts.month)):
        if (0 <= h < 6) or (11 <= h < 13):
            return "valley"
        if 14 <= h < 22:
            return "peak"
        return "flat"
    else:
        if (2 <= h < 6) or (10 <= h < 14):
            return "valley"
        if 15 <= h < 22:
            return "peak"
        return "flat"

def build_hourly_retail_price_arrays(cfg: dict) -> Dict[str, np.ndarray]:
    year_local = int(cfg["YEAR_LOCAL"])
    t0 = datetime(year_local, 1, 1, 0, 0, 0)
    times = [t0 + timedelta(hours=i) for i in range(8760)]
    price: Dict[str, np.ndarray] = {}

    resident_peak = float(cfg.get("RESIDENT_PEAK_PRICE", 0.5583))
    resident_valley = float(cfg.get("RESIDENT_VALLEY_PRICE", 0.3583))
    arr_res = np.empty(8760, dtype=np.float64)
    for i, ts in enumerate(times):
        h = int(ts.hour)
        arr_res[i] = resident_peak if (8 <= h < 21) else resident_valley
    price["urban_residential"] = arr_res.copy()
    price["rural"] = arr_res.copy()

    public_base = float(cfg.get("PUBLIC_FLAT_PRICE", 0.78))
    industry_base = float(cfg.get("INDUSTRY_FLAT_PRICE", 0.74))
    public_pf, public_vf = _get_tou_category_factors(cfg.get("PUBLIC_TOU_CATEGORY", "single_ge_100kva"))
    industry_pf, industry_vf = _get_tou_category_factors(cfg.get("INDUSTRY_TOU_CATEGORY", "single_ge_100kva"))

    arr_pub = np.empty(8760, dtype=np.float64)
    arr_ind = np.empty(8760, dtype=np.float64)
    for i, ts in enumerate(times):
        bucket = _classify_js_public_industry_bucket(ts)
        if bucket == "peak":
            arr_pub[i] = public_base * public_pf
            arr_ind[i] = industry_base * industry_pf
        elif bucket == "valley":
            arr_pub[i] = public_base * public_vf
            arr_ind[i] = industry_base * industry_vf
        else:
            arr_pub[i] = public_base
            arr_ind[i] = industry_base
    price["public"] = arr_pub
    price["industry"] = arr_ind
    return price

# =============================================================================
# Ours: hourly generation + annual tech on master grid
# =============================================================================
def build_hourly_generation_and_annual_tech_ours(cfg: dict, master: MasterGrid,
                                                 static_cap: StaticCapacityOurs,
                                                 out_dir: str,
                                                 sparse_blocks_by_tile: Optional[Dict[Tuple[float, float], List[SparseRoofBlock1km]]] = None) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    cf_files = list_cf_files_for_local_year(cfg["CF_DIR"], int(cfg["YEAR_LOCAL"]), int(cfg["LOCAL_UTC_OFFSET_H"]))
    if not cf_files:
        raise FileNotFoundError(f"No CF files found for local year {cfg['YEAR_LOCAL']} in {cfg['CF_DIR']}")

    reuse_cache_dir = str(cfg.get("EXISTING_REBUILT_TYPE_AREA_1KM_DIR", "") or "").strip()
    use_cached_templates = bool(cfg.get("REUSE_REBUILT_TYPE_AREA_1KM", False)) and bool(reuse_cache_dir) and os.path.isdir(reuse_cache_dir)
    if (not use_cached_templates) and (sparse_blocks_by_tile is None):
        sparse_blocks_by_tile = prepare_sparse_roof_blocks_1km(cfg, master)

    save_template_root = ensure_dir(os.path.join(out_dir, cfg["REBUILT_TYPE_AREA_1KM_DIRNAME"]))
    with open(os.path.join(save_template_root, "band_order.json"), "w", encoding="utf-8") as f:
        json.dump({"1": "rural", "2": "urban_residential", "3": "industry", "4": "public"}, f, ensure_ascii=False, indent=2)

    full_local_hours = [datetime(int(cfg["YEAR_LOCAL"]), 1, 1, 0, 0, 0) + timedelta(hours=i) for i in range(8760)]
    cf_by_local = {}
    for cf_path in cf_files:
        dt_utc = parse_dt_utc_from_filename(cf_path)
        dt_local = utc_to_local(dt_utc, int(cfg["LOCAL_UTC_OFFSET_H"]))
        if dt_local.year == int(cfg["YEAR_LOCAL"]):
            cf_by_local[dt_local] = cf_path

    template_cache: Dict[Tuple[int, int, int], SparseTypeAreaTemplate1km] = {}
    area_summary = []
    records = []
    annual_flat = {k: np.zeros(master.shape[0] * master.shape[1], dtype=np.float32) for k in TYPE_ORDER}
    annual_cf_sum = np.zeros(master.shape, dtype=np.float32)
    shared_factor_flat = static_cap.shared_factor_map.ravel().astype(np.float32, copy=False)

    resampling = _resampling_enum(cfg["CF_RESAMPLE_METHOD"])

    for idx, dt_local in enumerate(tqdm(full_local_hours, desc="Building hourly gen + annual tech (Ours)", ncols=110)):
        dt_utc = dt_local - timedelta(hours=int(cfg["LOCAL_UTC_OFFSET_H"]))
        cf_path_ = cf_by_local.get(dt_local)
        if cf_path_ is None:
            cf = np.zeros(master.shape, dtype=np.float32)
        else:
            with rasterio.open(cf_path_) as cf_ds:
                cf = reproject_cf_to_master(cf_ds, dt_utc, master, resampling)
        annual_cf_sum += cf
        cf_flat = cf.ravel()

        key = (int(dt_local.month), int(dekad_rep_day(int(dt_local.day))), int(dt_local.hour))
        if key not in template_cache:
            if use_cached_templates:
                tpl = load_sparse_type_area_template_1km_from_cache(reuse_cache_dir, master, key[0], key[1], key[2])
            else:
                tpl = compute_dynamic_type_area_template_1km(cfg, sparse_blocks_by_tile, master, key[0], key[1], key[2])
                save_sparse_type_area_template_1km(save_template_root, master, key[0], key[1], key[2], tpl)
            template_cache[key] = tpl
            area_summary.append({
                "month": key[0], "rep_day": key[1], "hour_local": key[2],
                "valid_area_m2": tpl.area_sums_m2["valid_area"],
                "area_rural_m2": tpl.area_sums_m2["rural"],
                "area_urban_residential_m2": tpl.area_sums_m2["urban_residential"],
                "area_industry_m2": tpl.area_sums_m2["industry"],
                "area_public_m2": tpl.area_sums_m2["public"],
                "source": "cache" if use_cached_templates else "rebuilt",
            })
        tpl = template_cache[key]

        rec = {
            "idx": idx,
            "time_utc": dt_utc,
            "time_local": dt_local,
            "valid_area_m2": tpl.area_sums_m2["valid_area"],
            "area_rural_m2": tpl.area_sums_m2["rural"],
            "area_urban_residential_m2": tpl.area_sums_m2["urban_residential"],
            "area_industry_m2": tpl.area_sums_m2["industry"],
            "area_public_m2": tpl.area_sums_m2["public"],
        }
        for k in TYPE_ORDER:
            idx_k = tpl.type_idx[k]
            val_k = tpl.type_area_m2[k]
            if idx_k.size == 0:
                rec[f"gen_ours_{k}_kWh"] = 0.0
                continue
            contrib = (cf_flat[idx_k] * val_k * shared_factor_flat[idx_k]).astype(np.float32, copy=False)
            rec[f"gen_ours_{k}_kWh"] = float(np.sum(contrib, dtype=np.float64))
            annual_flat[k][idx_k] += contrib
        records.append(rec)

    pd.DataFrame(area_summary).to_csv(
        os.path.join(out_dir, "dynamic_type_area_templates_1km_nanjing.csv"),
        index=False, encoding="utf-8-sig"
    )
    write_master_raster(os.path.join(out_dir, "annual_cf_sum_ours_2018_nanjing_1000m.tif"), annual_cf_sum, master, city_nodata=True)

    annual_tech = {k: annual_flat[k].reshape(master.shape) for k in TYPE_ORDER}
    return pd.DataFrame.from_records(records), annual_tech

# =============================================================================
# theta
# =============================================================================
def top5_mean(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return 0.0
    n = min(5, x.size)
    idx = np.argpartition(x, -n)[-n:]
    return float(np.mean(x[idx]))

def capital_recovery_factor(r: float, n: int) -> float:
    return (r * (1 + r) ** n) / ((1 + r) ** n - 1)

def evaluate_theta(cfg: dict, theta: float, gen_full_kwh: np.ndarray, load_kwh: np.ndarray,
                   retail_price: np.ndarray, tech_cap_kw: float) -> Dict[str, float]:
    gen = theta * gen_full_kwh
    self_use = np.minimum(gen, load_kwh)
    feed_in = np.maximum(gen - load_kwh, 0.0)
    net_load = load_kwh - gen
    total_gen = float(gen.sum())
    sc = 1.0 if total_gen <= 0 else float((total_gen - feed_in.sum()) / total_gen)

    pre_ramp = np.abs(np.diff(load_kwh))
    post_ramp = np.abs(np.diff(net_load))
    max_ramp_pre = top5_mean(pre_ramp)
    max_ramp_post = top5_mean(post_ramp)
    peak_pre = top5_mean(load_kwh)
    peak_feed = top5_mean(feed_in)

    annual_revenue = float(np.sum(self_use * retail_price + feed_in * float(cfg["FEED_IN_TARIFF_CNY_PER_KWH"])))
    annualized_cost = float(theta * tech_cap_kw * 1000.0 * float(cfg["INVESTMENT_COST_CNY_PER_W"]) *
                            capital_recovery_factor(float(cfg["DISCOUNT_RATE"]), int(cfg["LIFETIME_YEARS"])))
    vos_total = annual_revenue - annualized_cost
    installed_kw = theta * tech_cap_kw
    vos_per_w = np.nan if installed_kw <= 0 else vos_total / (installed_kw * 1000.0)

    return {
        "theta": theta,
        "installed_kw": installed_kw,
        "total_generation_kWh": total_gen,
        "self_consumption_ratio": sc,
        "max_ramp_pre": max_ramp_pre,
        "max_ramp_post": max_ramp_post,
        "peak_pre": peak_pre,
        "peak_feed": peak_feed,
        "annual_revenue_cny": annual_revenue,
        "annualized_cost_cny": annualized_cost,
        "vos_total_cny_per_year": vos_total,
        "vos_per_w_cny_per_year": vos_per_w,
    }

def optimize_single_case(cfg: dict, type_name: str, gen_full_kwh: np.ndarray,
                         load_kwh: np.ndarray, retail_price: np.ndarray,
                         tech_cap_kw: float) -> Tuple[Dict[str, float], pd.DataFrame, pd.DataFrame]:
    theta_grid = np.linspace(0.0, 1.0, int(cfg["THETA_GRID_SIZE"]))
    best = None
    scans = []
    for theta in theta_grid:
        res = evaluate_theta(cfg, theta, gen_full_kwh, load_kwh, retail_price, tech_cap_kw)
        ok_sc = res["self_consumption_ratio"] >= float(cfg["SELF_CONSUMPTION_MIN"])
        if type_name == "industry":
            ok_ramp = res["max_ramp_post"] <= float(cfg["RAMP_MULTIPLIER_INDUSTRY_MEANLOAD"]) * float(np.mean(load_kwh))
        else:
            ok_ramp = res["max_ramp_post"] <= float(cfg["RAMP_MULTIPLIER_UR_PB_RR"]) * res["max_ramp_pre"]
        ok_peak = res["peak_feed"] <= float(cfg["FEEDIN_PEAK_MULTIPLIER"]) * res["peak_pre"]
        feasible = int(ok_sc and ok_ramp and ok_peak)
        scans.append({
            "theta": theta, "ok_sc": int(ok_sc), "ok_ramp": int(ok_ramp),
            "ok_peak": int(ok_peak), "feasible": feasible,
            "annual_generation_kWh": res["total_generation_kWh"],
            "self_consumption_ratio": res["self_consumption_ratio"],
            "annual_revenue_cny": res["annual_revenue_cny"],
            "annualized_cost_cny": res["annualized_cost_cny"],
            "vos_total_cny_per_year": res["vos_total_cny_per_year"],
        })
        if feasible:
            if (best is None) or (res["vos_total_cny_per_year"] > best["vos_total_cny_per_year"]):
                best = res

    if best is None:
        best = evaluate_theta(cfg, 0.0, gen_full_kwh, load_kwh, retail_price, tech_cap_kw)
        best["feasible"] = 0
    else:
        best["feasible"] = 1

    theta = best["theta"]
    gen = theta * gen_full_kwh
    self_use = np.minimum(gen, load_kwh)
    feed_in = np.maximum(gen - load_kwh, 0.0)
    grid_import = np.maximum(load_kwh - gen, 0.0)
    detail = pd.DataFrame({
        "hour": np.arange(len(load_kwh)),
        "load_kWh": load_kwh,
        "generation_kWh": gen,
        "self_use_kWh": self_use,
        "feed_in_kWh": feed_in,
        "grid_import_kWh": grid_import,
        "net_load_kWh": load_kwh - gen,
        "retail_price_cny_per_kWh": retail_price,
        "feed_in_tariff_cny_per_kWh": float(cfg["FEED_IN_TARIFF_CNY_PER_KWH"]),
    })
    return best, detail, pd.DataFrame(scans)

def compute_theta_ours(cfg: dict, out_dir: str, gen_df: pd.DataFrame, static_cap: StaticCapacityOurs) -> pd.DataFrame:
    theta_dir = ensure_dir(os.path.join(out_dir, "theta_optimization"))
    load_df, pen = build_final_hourly_loads(cfg)
    load_df.to_csv(os.path.join(theta_dir, "hourly_load_nanjing.csv"), index=False, encoding="utf-8-sig")

    retail = build_hourly_retail_price_arrays(cfg)
    summary = []
    for type_name in TYPE_ORDER:
        gen_col = f"gen_ours_{type_name}_kWh"
        load_col = f"load_{type_name}_kWh"
        best, detail, scan_df = optimize_single_case(
            cfg=cfg,
            type_name=type_name,
            gen_full_kwh=gen_df[gen_col].to_numpy(dtype=np.float64),
            load_kwh=load_df[load_col].to_numpy(dtype=np.float64),
            retail_price=retail[type_name],
            tech_cap_kw=float(static_cap.tech_cap_kw[type_name]),
        )
        feasible_df = scan_df[scan_df["feasible"] == 1]
        best_positive = feasible_df[feasible_df["theta"] > 0]
        best.update({
            "path": "ours",
            "type": type_name,
            "tech_capacity_kw": float(static_cap.tech_cap_kw[type_name]),
            "annual_load_kWh": float(load_df[load_col].sum()),
            "annual_gen_at_theta1_kWh": float(gen_df[gen_col].sum()),
            "max_feasible_theta": float(feasible_df["theta"].max()) if len(feasible_df) else np.nan,
            "best_positive_theta": float(best_positive.loc[best_positive["vos_total_cny_per_year"].idxmax(), "theta"]) if len(best_positive) else np.nan,
            "best_positive_vos_cny_per_year": float(best_positive["vos_total_cny_per_year"].max()) if len(best_positive) else np.nan,
        })
        summary.append(best)
        detail.insert(0, "time_local", load_df["time_local"].astype(str).values)
        detail.to_csv(os.path.join(theta_dir, f"hourly_balance_ours_{type_name}.csv"), index=False, encoding="utf-8-sig")
        scan_df.to_csv(os.path.join(theta_dir, f"theta_scan_ours_{type_name}.csv"), index=False, encoding="utf-8-sig")

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(theta_dir, "theta_summary_ours_nanjing.csv"), index=False, encoding="utf-8-sig")
    return summary_df

# =============================================================================
# OUTPUT WRITING
# =============================================================================
def write_annual_tech_rasters(out_dir: str, master: MasterGrid, annual_tech: Dict[str, np.ndarray]) -> Dict[str, str]:
    tech_dir = ensure_dir(os.path.join(out_dir, "technical", "1000m"))
    paths = {}
    total = np.zeros(master.shape, dtype=np.float32)
    for k in TYPE_ORDER:
        arr = np.asarray(annual_tech[k], dtype=np.float32)
        arr[~master.city_mask] = 0.0
        p = os.path.join(tech_dir, f"tech_ours_dynamic_{k}_1000m.tif")
        write_master_raster(p, arr, master, city_nodata=True)
        paths[k] = p
        total += arr
    total_p = os.path.join(tech_dir, "tech_ours_dynamic_total_1000m.tif")
    write_master_raster(total_p, total, master, city_nodata=True)
    paths["total"] = total_p
    return paths

def write_deployable_rasters(out_dir: str, master: MasterGrid, annual_tech: Dict[str, np.ndarray], theta_df: pd.DataFrame) -> Dict[str, str]:
    dep_dir = ensure_dir(os.path.join(out_dir, "deployable", "1000m"))
    theta_map = {str(r["type"]): float(r["theta"]) for _, r in theta_df.iterrows()}
    paths = {}
    total = np.zeros(master.shape, dtype=np.float32)
    for k in TYPE_ORDER:
        arr = np.asarray(annual_tech[k], dtype=np.float32) * float(theta_map[k])
        arr[~master.city_mask] = 0.0
        p = os.path.join(dep_dir, f"deployable_ours_dynamic_{k}_1000m.tif")
        write_master_raster(p, arr, master, city_nodata=True)
        paths[k] = p
        total += arr
    total_p = os.path.join(dep_dir, "deployable_ours_dynamic_total_1000m.tif")
    write_master_raster(total_p, total, master, city_nodata=True)
    paths["total"] = total_p
    return paths

def write_master_grid_meta(out_dir: str, master: MasterGrid):
    meta = {
        "shape": [int(master.shape[0]), int(master.shape[1])],
        "transform": [float(master.transform.a), float(master.transform.b), float(master.transform.c),
                      float(master.transform.d), float(master.transform.e), float(master.transform.f)],
        "crs": str(master.crs),
        "bbox": {
            "col_off": int(master.bbox.col_off), "row_off": int(master.bbox.row_off),
            "width": int(master.bbox.width), "height": int(master.bbox.height),
        },
        "note": "All outputs in this script use exactly this 1km master grid.",
    }
    with open(os.path.join(out_dir, "master_grid_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

# =============================================================================
# MAIN
# =============================================================================
def main():
    cfg = dict(CONFIG)
    out_dir = ensure_dir(cfg["OUT_DIR"])
    theta_dir = ensure_dir(os.path.join(out_dir, "theta_optimization"))
    master = prepare_master_grid(cfg)
    write_master_grid_meta(out_dir, master)

    print("[1/6] Preparing master grid and static capacity factors ...")
    static_cap = prepare_static_capacity_ours(cfg, master, out_dir)

    print("[2/6] Preparing original-area sparse roof blocks ...")
    sparse_blocks_by_tile = prepare_sparse_roof_blocks_1km(cfg, master)
    type_area_total_1km = aggregate_original_type_area_1km_from_sparse_blocks(sparse_blocks_by_tile, master)
    original_area_paths = write_original_type_area_rasters(out_dir, master, type_area_total_1km)

    print("[3/6] Correcting Ours tech_capacity_kw with original-area denominator ...")
    static_cap.tech_cap_kw = compute_corrected_tech_capacity_ours(
        type_area_total_1km=type_area_total_1km,
        shared_factor_map=static_cap.shared_factor_map,
        master=master,
    )

    print("[4/6] Rebuilding master-grid type_area and annual technical potential ...")
    gen_df, annual_tech = build_hourly_generation_and_annual_tech_ours(
        cfg, master, static_cap, out_dir, sparse_blocks_by_tile=sparse_blocks_by_tile
    )
    gen_df.to_csv(os.path.join(theta_dir, "hourly_generation_ours_1km_nanjing.csv"),
                  index=False, encoding="utf-8-sig")

    print("[5/6] Writing 1km technical rasters ...")
    tech_paths = write_annual_tech_rasters(out_dir, master, annual_tech)

    print("[6/6] Optimizing theta on the same master grid ...")
    theta_df = compute_theta_ours(cfg, out_dir, gen_df, static_cap)
    theta_df.to_csv(os.path.join(out_dir, "theta_summary_ours_nanjing.csv"), index=False, encoding="utf-8-sig")

    print("[6.5/6] Writing 1km deployable rasters ...")
    dep_paths = write_deployable_rasters(out_dir, master, annual_tech, theta_df)

    run_meta = {
        "city": cfg["CITY_NAME"],
        "year": int(cfg["YEAR_LOCAL"]),
        "types": TYPE_ORDER,
        "theta": {str(r["type"]): float(r["theta"]) for _, r in theta_df.iterrows()},
        "technical_outputs": tech_paths,
        "deployable_outputs": dep_paths,
        "master_grid_meta": os.path.join(out_dir, "master_grid_meta.json"),
        "original_area_outputs": original_area_paths,
        "notes": [
            "All outputs use a single 1km master grid derived from the original-area ROOF_TOTAL_TIF_1KM + Nanjing city mask + bbox pad.",
            "rebuild_type_area_1km is saved on the same master grid as technical / deployable.",
            "Annual technical potential is accumulated directly on the master grid from hourly CF × dynamic type_area × DF × PF × power density.",
            "Ours tech_capacity_kw used by theta optimization is corrected with original type-area totals aggregated from the same eq255 10m source.",
        ],
    }
    with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    print("\n[DONE]")
    print("OUT_DIR:", out_dir)
    print("tech total:", tech_paths["total"])
    print("deployable total:", dep_paths["total"])


if __name__ == "__main__":
    main()
