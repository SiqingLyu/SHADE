#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Core/non-core zones from city administrative boundaries and GUB built-up areas, with distributions of static underestimation ratios.

Method:
1. ct_name in city.shp defines the city unit;
2. GUB built-up areas define the built extent within each city;
3. within administrative boundary ∩ GUB, core/non-core zones are defined by quantiles of 1 km building area;
4. ratio = diff / dynamic, with the dynamic result as denominator;
5. distributions, means, medians and quantiles are computed for core and non-core zones.

Notes:
- default diff = dynamic - static; DIFF_SIGN = -1 if diff_urban.tif is static - dynamic.
- default core threshold: pixels at or above the 70th percentile of building area within the city (top 30% density).
"""

from __future__ import annotations
import os
import math
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask, rasterize
from rasterio.windows import from_bounds
from shapely.ops import unary_union

warnings.filterwarnings("ignore", category=UserWarning)

# =========================
# parameters
# =========================
DIFF_PATH = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/PV_Potential/Physical/diff_urban.tif')
DYNAMIC_PATH = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/PV_Potential/Physical/Ours_urban.tif')
BUILDING_PATH = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/RoofArea/National_1km.tif')
CITY_SHP = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '1.SourceData/ShpRoIs/ChinaAdminDivisonSHP-master/3. City/city.shp')
GUB_SHP = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '1.SourceData/GUB2018/China/GUB_China_wgs84.shp')
OUT_DIR = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/PV_Potential/Physical/core_noncore_admin_gub')

CITY_NAME_FIELD = "ct_name"
DIFF_SIGN = 1              # 1: diff = dynamic - static; -1: diff = static - dynamic
CORE_PERCENTILE = 70.0     # building area >= this quantile within the city defines the core zone
MIN_VALID_PIXELS_CITY = 20 # minimum valid pixels per city; cities below are skipped
MIN_VALID_PIXELS_ZONE = 5  # minimum pixels per zone; zone statistics below are not reported
RATIO_MIN = -2.0           # filter extreme values (statistics only; original tifs unchanged)
RATIO_MAX = 2.0


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def get_nodata_mask(arr: np.ndarray, nodata) -> np.ndarray:
    if np.issubdtype(arr.dtype, np.floating):
        mask = ~np.isfinite(arr)
    else:
        mask = np.zeros(arr.shape, dtype=bool)
    if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
        mask |= arr == nodata
    return mask


def open_and_check_rasters():
    ds_diff = rasterio.open(DIFF_PATH)
    ds_dyn = rasterio.open(DYNAMIC_PATH)
    ds_bld = rasterio.open(BUILDING_PATH)

    ref = ds_diff
    for ds in [ds_dyn, ds_bld]:
        if ds.width != ref.width or ds.height != ref.height:
            raise ValueError("Row/column counts of the three rasters differ; resampling/alignment is required.")
        if ds.transform != ref.transform:
            raise ValueError("Transforms of the three rasters differ; resampling/alignment is required.")
        if ds.crs != ref.crs:
            raise ValueError("CRSs of the three rasters differ; reprojection/alignment is required.")
    return ds_diff, ds_dyn, ds_bld


def read_vectors(target_crs):
    city = gpd.read_file(CITY_SHP)
    gub = gpd.read_file(GUB_SHP)
    if CITY_NAME_FIELD not in city.columns:
        raise ValueError(f"Field not found in the city boundary shapefile: {CITY_NAME_FIELD}")

    city = city[[CITY_NAME_FIELD, "geometry"]].copy()
    city = city[city.geometry.notnull() & ~city.geometry.is_empty].copy()
    gub = gub[["geometry"]].copy()
    gub = gub[gub.geometry.notnull() & ~gub.geometry.is_empty].copy()

    if city.crs != target_crs:
        city = city.to_crs(target_crs)
    if gub.crs != target_crs:
        gub = gub.to_crs(target_crs)

    city[CITY_NAME_FIELD] = city[CITY_NAME_FIELD].astype(str)
    city = city.dissolve(by=CITY_NAME_FIELD, as_index=False)
    city = city.reset_index(drop=True)
    return city, gub


def build_city_gub_map(city_gdf: gpd.GeoDataFrame, gub_gdf: gpd.GeoDataFrame) -> Dict[str, object]:
    """Union geometry of city ∩ GUB for each city."""
    res = {}
    sindex = gub_gdf.sindex
    for _, crow in city_gdf.iterrows():
        cname = crow[CITY_NAME_FIELD]
        cgeom = crow.geometry
        cand_idx = list(sindex.intersection(cgeom.bounds))
        if not cand_idx:
            continue
        parts = []
        for geom in gub_gdf.geometry.iloc[cand_idx]:
            if geom.intersects(cgeom):
                inter = geom.intersection(cgeom)
                if not inter.is_empty:
                    parts.append(inter)
        if parts:
            res[cname] = unary_union(parts)
    return res


def window_from_geom(ds: rasterio.DatasetReader, geom):
    minx, miny, maxx, maxy = geom.bounds
    win = from_bounds(minx, miny, maxx, maxy, ds.transform)
    win = win.round_offsets().round_lengths()
    full = rasterio.windows.Window(0, 0, ds.width, ds.height)
    win = win.intersection(full)
    if win.width <= 0 or win.height <= 0:
        return None
    return win


def pixel_area_from_ds(ds: rasterio.DatasetReader) -> float:
    a = ds.transform.a
    e = ds.transform.e
    # projected coordinates (m) assumed first
    if ds.crs and ds.crs.is_projected:
        return abs(a * e)
    # for non-projected coordinates this falls back to 1, and building area itself is used as a density proxy
    return 1.0


def summarize_values(values: np.ndarray, group_label: str, city_name: str | None = None) -> Dict:
    out = {
        "group": group_label,
        "n": int(values.size),
        "mean": float(np.mean(values)) if values.size else np.nan,
        "median": float(np.median(values)) if values.size else np.nan,
        "std": float(np.std(values, ddof=1)) if values.size > 1 else np.nan,
        "p05": float(np.percentile(values, 5)) if values.size else np.nan,
        "p25": float(np.percentile(values, 25)) if values.size else np.nan,
        "p75": float(np.percentile(values, 75)) if values.size else np.nan,
        "p95": float(np.percentile(values, 95)) if values.size else np.nan,
        "positive_share": float(np.mean(values > 0)) if values.size else np.nan,
        "negative_share": float(np.mean(values < 0)) if values.size else np.nan,
    }
    if city_name is not None:
        out["city"] = city_name
    return out


def main():
    ensure_dir(OUT_DIR)
    ds_diff, ds_dyn, ds_bld = open_and_check_rasters()
    city_gdf, gub_gdf = read_vectors(ds_diff.crs)
    city_gub_map = build_city_gub_map(city_gdf, gub_gdf)

    transform = ds_diff.transform
    pixel_area = pixel_area_from_ds(ds_bld)

    rows_city_zone: List[Dict] = []
    rows_summary: List[Dict] = []
    zone_features = []  # zone tif: 0 invalid, 1 non-core, 2 core
    ratio_out = np.full((ds_diff.height, ds_diff.width), np.nan, dtype=np.float32)
    zone_out = np.zeros((ds_diff.height, ds_diff.width), dtype=np.uint8)

    for _, crow in city_gdf.iterrows():
        city_name = crow[CITY_NAME_FIELD]
        urban_geom = city_gub_map.get(city_name)
        if urban_geom is None or urban_geom.is_empty:
            continue

        win = window_from_geom(ds_diff, urban_geom)
        if win is None:
            continue

        diff = ds_diff.read(1, window=win).astype(np.float32)
        dyn = ds_dyn.read(1, window=win).astype(np.float32)
        bld = ds_bld.read(1, window=win).astype(np.float32)
        w_transform = ds_diff.window_transform(win)

        diff_mask = get_nodata_mask(diff, ds_diff.nodata)
        dyn_mask = get_nodata_mask(dyn, ds_dyn.nodata)
        bld_mask = get_nodata_mask(bld, ds_bld.nodata)

        urban_mask = geometry_mask(
            [urban_geom],
            out_shape=diff.shape,
            transform=w_transform,
            invert=True,
            all_touched=False,
        )

        valid = urban_mask & (~diff_mask) & (~dyn_mask) & (~bld_mask) & np.isfinite(diff) & np.isfinite(dyn) & np.isfinite(bld) & (dyn > 0)
        if valid.sum() < MIN_VALID_PIXELS_CITY:
            continue

        diff_use = diff * DIFF_SIGN
        ratio = np.full(diff.shape, np.nan, dtype=np.float32)
        ratio[valid] = diff_use[valid] / dyn[valid]
        ratio_valid = valid & np.isfinite(ratio) & (ratio >= RATIO_MIN) & (ratio <= RATIO_MAX)
        if ratio_valid.sum() < MIN_VALID_PIXELS_CITY:
            continue

        # building density: building area normalized by pixel area; for non-projected CRSs, relative ranking of building area
        if pixel_area > 1:
            density = bld / pixel_area
        else:
            density = bld.copy()

        thr = np.percentile(density[ratio_valid], CORE_PERCENTILE)
        core_mask = ratio_valid & (density >= thr)
        noncore_mask = ratio_valid & (density < thr)

        rr0 = int(win.row_off)
        cc0 = int(win.col_off)
        ratio_out[rr0:rr0 + ratio.shape[0], cc0:cc0 + ratio.shape[1]] = np.where(ratio_valid, ratio, ratio_out[rr0:rr0 + ratio.shape[0], cc0:cc0 + ratio.shape[1]])
        zone_out[rr0:rr0 + zone_out[rr0:rr0 + ratio.shape[0], cc0:cc0 + ratio.shape[1]].shape[0], cc0:cc0 + zone_out[rr0:rr0 + ratio.shape[0], cc0:cc0 + ratio.shape[1]].shape[1]] = np.where(core_mask, 2, np.where(noncore_mask, 1, zone_out[rr0:rr0 + ratio.shape[0], cc0:cc0 + ratio.shape[1]]))

        for label, mask in [("noncore", noncore_mask), ("core", core_mask)]:
            vals = ratio[mask]
            if vals.size < MIN_VALID_PIXELS_ZONE:
                continue
            s = summarize_values(vals, label, city_name)
            s["core_percentile"] = CORE_PERCENTILE
            s["density_threshold"] = float(thr)
            rows_city_zone.append(s)

        city_vals = ratio[ratio_valid]
        rows_summary.append({
            "city": city_name,
            "n_total": int(city_vals.size),
            "ratio_mean_all": float(np.mean(city_vals)),
            "ratio_median_all": float(np.median(city_vals)),
            "density_threshold": float(thr),
            "core_n": int(core_mask.sum()),
            "noncore_n": int(noncore_mask.sum()),
        })

    if not rows_city_zone:
        raise RuntimeError("No valid city results; shapefile and raster extent/projection/NoData consistency should be checked.")

    df_city_zone = pd.DataFrame(rows_city_zone)
    df_city = pd.DataFrame(rows_summary)

    df_city_zone.to_csv(os.path.join(OUT_DIR, "core_noncore_city_stats.csv"), index=False, encoding="utf-8-sig")
    df_city.to_csv(os.path.join(OUT_DIR, "city_overview.csv"), index=False, encoding="utf-8-sig")

    # national summary (pixel-based, not city averages)
    national_rows = []
    for label in ["noncore", "core"]:
        vals = []
        for _, r in df_city_zone[df_city_zone["group"] == label].iterrows():
            pass
    # recomputed from the full zone_out + ratio_out rasters
    for label, code in [("noncore", 1), ("core", 2)]:
        vals = ratio_out[(zone_out == code) & np.isfinite(ratio_out)]
        s = summarize_values(vals, label)
        s["core_percentile"] = CORE_PERCENTILE
        national_rows.append(s)
    pd.DataFrame(national_rows).to_csv(os.path.join(OUT_DIR, "core_noncore_national_summary.csv"), index=False, encoding="utf-8-sig")

    # write a pixel sample for box/violin plots to limit file size
    sample_rows = []
    rng = np.random.default_rng(42)
    for label, code in [("noncore", 1), ("core", 2)]:
        vals = ratio_out[(zone_out == code) & np.isfinite(ratio_out)]
        if vals.size == 0:
            continue
        n_sample = min(50000, vals.size)
        samp = rng.choice(vals, size=n_sample, replace=False)
        sample_rows.append(pd.DataFrame({"group": label, "ratio": samp}))
    if sample_rows:
        pd.concat(sample_rows, ignore_index=True).to_csv(
            os.path.join(OUT_DIR, "core_noncore_pixel_sample.csv"),
            index=False,
            encoding="utf-8-sig"
        )

    meta_ratio = ds_diff.meta.copy()
    meta_ratio.update(dtype="float32", nodata=np.nan, compress="lzw")
    with rasterio.open(os.path.join(OUT_DIR, "ratio_diff_over_dynamic.tif"), "w", **meta_ratio) as dst:
        dst.write(ratio_out, 1)

    meta_zone = ds_diff.meta.copy()
    meta_zone.update(dtype="uint8", nodata=0, compress="lzw")
    with rasterio.open(os.path.join(OUT_DIR, "core_noncore_zone.tif"), "w", **meta_zone) as dst:
        dst.write(zone_out, 1)

    print("Done: ")
    print(os.path.join(OUT_DIR, "core_noncore_city_stats.csv"))
    print(os.path.join(OUT_DIR, "core_noncore_national_summary.csv"))
    print(os.path.join(OUT_DIR, "core_noncore_pixel_sample.csv"))
    print(os.path.join(OUT_DIR, "ratio_diff_over_dynamic.tif"))
    print(os.path.join(OUT_DIR, "core_noncore_zone.tif"))


if __name__ == "__main__":
    main()
