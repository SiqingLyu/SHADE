#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于“城市行政区 + GUB建成区”划分核心区/非核心区，并统计静态法低估比例分布。

核心思想：
1. 以 city.shp 中的 ct_name 作为“城市”分析单元；
2. 以 GUB 建成区作为城市内部实际建成范围；
3. 在每个城市的“行政区 ∩ GUB”范围内，按 1 km 像元建筑面积分位数划分核心区/非核心区；
4. 以动态结果为分母、差异为分子，计算 ratio = diff / dynamic；
5. 统计核心区/非核心区的分布、均值、中位数、分位数等。

注意：
- 默认 diff = dynamic - static。若你的 diff_urban.tif 实际是 static - dynamic，请把 DIFF_SIGN 改为 -1。
- 默认核心区阈值为城市内建筑面积第 70 百分位及以上像元（即前 30% 高密像元）。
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
# 用户参数
# =========================
DIFF_PATH = r"K:\3.Analysis\PV_Potential\Physical\diff_urban.tif"
DYNAMIC_PATH = r"K:\3.Analysis\PV_Potential\Physical\Ours_urban.tif"
BUILDING_PATH = r"K:\2.Statistic\RoofArea\National_1km.tif"
CITY_SHP = r"K:\1.SourceData\ShpRoIs\ChinaAdminDivisonSHP-master\3. City\city.shp"
GUB_SHP = r"K:\1.SourceData\GUB2018\China\GUB_China_wgs84.shp"
OUT_DIR = r"K:\3.Analysis\PV_Potential\Physical\core_noncore_admin_gub"

CITY_NAME_FIELD = "ct_name"
DIFF_SIGN = 1              # 1: diff = dynamic - static；-1: diff = static - dynamic
CORE_PERCENTILE = 70.0     # 城市内部建筑面积 >= 此分位数定义为核心区
MIN_VALID_PIXELS_CITY = 20 # 某城市最少有效像元数，小于则跳过
MIN_VALID_PIXELS_ZONE = 5  # 某城市核心区/非核心区最少像元数，小于则不输出该城市该分区统计
RATIO_MIN = -2.0           # 过滤极端异常值（仅用于统计，不改变原始tif）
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
            raise ValueError("三个栅格的行列数不一致，请先重采样/对齐。")
        if ds.transform != ref.transform:
            raise ValueError("三个栅格的 transform 不一致，请先重采样/对齐。")
        if ds.crs != ref.crs:
            raise ValueError("三个栅格的 CRS 不一致，请先重投影/对齐。")
    return ds_diff, ds_dyn, ds_bld


def read_vectors(target_crs):
    city = gpd.read_file(CITY_SHP)
    gub = gpd.read_file(GUB_SHP)
    if CITY_NAME_FIELD not in city.columns:
        raise ValueError(f"城市边界 shp 中找不到字段: {CITY_NAME_FIELD}")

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
    """为每个城市生成 city ∩ GUB 的并集几何。"""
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
    # 优先假定投影坐标（m）
    if ds.crs and ds.crs.is_projected:
        return abs(a * e)
    # 若不是投影坐标，则退化为 1，后续直接把建筑面积本身作为“密度 proxy”使用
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
    zone_features = []  # 用于输出 zone tif，0无效、1非核心、2核心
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

        # 建筑密度：若建筑栅格本身就是面积，则归一化到像元面积；若CRS不是投影坐标，则退化为建筑面积本身的相对排序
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
        raise RuntimeError("没有统计到有效城市结果，请检查 shp 与栅格范围/投影/NoData 是否一致。")

    df_city_zone = pd.DataFrame(rows_city_zone)
    df_city = pd.DataFrame(rows_summary)

    df_city_zone.to_csv(os.path.join(OUT_DIR, "core_noncore_city_stats.csv"), index=False, encoding="utf-8-sig")
    df_city.to_csv(os.path.join(OUT_DIR, "city_overview.csv"), index=False, encoding="utf-8-sig")

    # 汇总到全国层面（按像元汇总，非按城市平均）
    national_rows = []
    for label in ["noncore", "core"]:
        vals = []
        for _, r in df_city_zone[df_city_zone["group"] == label].iterrows():
            pass
    # 直接从整幅 zone_out + ratio_out 重新汇总，更准确
    for label, code in [("noncore", 1), ("core", 2)]:
        vals = ratio_out[(zone_out == code) & np.isfinite(ratio_out)]
        s = summarize_values(vals, label)
        s["core_percentile"] = CORE_PERCENTILE
        national_rows.append(s)
    pd.DataFrame(national_rows).to_csv(os.path.join(OUT_DIR, "core_noncore_national_summary.csv"), index=False, encoding="utf-8-sig")

    # 输出抽样像元，便于箱线图/小提琴图，防止文件过大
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

    print("完成：")
    print(os.path.join(OUT_DIR, "core_noncore_city_stats.csv"))
    print(os.path.join(OUT_DIR, "core_noncore_national_summary.csv"))
    print(os.path.join(OUT_DIR, "core_noncore_pixel_sample.csv"))
    print(os.path.join(OUT_DIR, "ratio_diff_over_dynamic.tif"))
    print(os.path.join(OUT_DIR, "core_noncore_zone.tif"))


if __name__ == "__main__":
    main()
