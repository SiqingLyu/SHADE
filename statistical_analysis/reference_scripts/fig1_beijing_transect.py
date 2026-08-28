# -*- coding: utf-8 -*-
"""
transect_profile_lonlat_with_shp.py

功能：
1) 输入两个经纬度点 (lon0,lat0)-(lon1,lat1)，生成连线剖面采样
2) 输出剖面图（seaborn）+ 采样CSV
3) 输出用于叠加的 shp：transect_line.shp + transect_points.shp（EPSG:4326）

依赖：
pip install rasterio numpy pandas matplotlib seaborn shapely geopandas pyproj

用法示例：
python transect_profile_lonlat_with_shp.py ^
  --tif "D:\city_pv_100m.tif" ^
  --lon0 116.30 --lat0 39.90 ^
  --lon1 116.55 --lat1 39.70 ^
  --n 2500 ^
  --out_plot "D:\transect_profile.png" ^
  --out_csv  "D:\transect_profile.csv" ^
  --out_line_shp "D:\transect_line.shp" ^
  --out_pts_shp  "D:\transect_points.shp" ^
  --bg_le 0 --bg_ge 255 ^
  --smooth_window 31
"""

import argparse
import os
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
from shapely.geometry import LineString, Point

from pyproj import Transformer, Geod


def ensure_dir(path):
    d = os.path.dirname(os.path.abspath(path))
    if d and (not os.path.exists(d)):
        os.makedirs(d, exist_ok=True)


def parse_args(city, lonlats):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tif", default=fr"K:\3.Analysis\Regional\{city}\ScaleDiff\AOI_PV_2018_CBRA_actual_annual_PF__diff_100m_sum.tif", help="输入 GeoTIFF（单波段）")

    ap.add_argument("--lon0", type=float, default=lonlats[0])
    ap.add_argument("--lat0", type=float, default=lonlats[1])
    ap.add_argument("--lon1", type=float, default=lonlats[2])
    ap.add_argument("--lat1", type=float, default=lonlats[3])

    ap.add_argument("--n", type=int, default=100, help="采样点数（越大越细但更慢）")

    ap.add_argument("--out_plot", default=rf'K:\3.Analysis\Regional\{city}\transects\{str(lonlats)}\plot.jpg', help="输出剖面图路径 png/jpg/pdf")
    ap.add_argument("--out_csv", default=rf'K:\3.Analysis\Regional\{city}\transects\{str(lonlats)}\results.csv', help="输出剖面采样CSV路径")
    ap.add_argument("--out_line_shp", default=rf'K:\3.Analysis\Regional\{city}\transects\{str(lonlats)}\line.shp', help="输出连线 shp（EPSG:4326）")
    ap.add_argument("--out_pts_shp", default=rf'K:\3.Analysis\Regional\{city}\transects\{str(lonlats)}\points.shp', help="输出端点 shp（EPSG:4326）")

    # 背景过滤（按你之前的约定：<=0 或 >=255 视为背景）
    ap.add_argument("--bg_le", type=float, default=None, help="<=该值视为背景置 NaN（如 0）")
    ap.add_argument("--bg_ge", type=float, default=None, help=">=该值视为背景置 NaN（如 255）")

    # 平滑
    ap.add_argument("--smooth_window", type=int, default=0, help="rolling 平滑窗口点数（0=不平滑）")

    # 绘图参数
    ap.add_argument("--fill_alpha", type=float, default=0.30, help="填充透明度")
    ap.add_argument("--linewidth", type=float, default=1.6, help="线宽")

    return ap.parse_args()


def make_shp(lon0, lat0, lon1, lat1, out_line_shp, out_pts_shp):
    ensure_dir(out_line_shp)
    ensure_dir(out_pts_shp)

    # 线 shp
    line = LineString([(lon0, lat0), (lon1, lat1)])
    gdf_line = gpd.GeoDataFrame(
        {
            "name": ["transect_01"],
            "lon0": [lon0], "lat0": [lat0],
            "lon1": [lon1], "lat1": [lat1],
        },
        geometry=[line],
        crs="EPSG:4326"
    )
    gdf_line.to_file(out_line_shp, driver="ESRI Shapefile", encoding="UTF-8")

    # 点 shp（两个端点）
    pts = [Point(lon0, lat0), Point(lon1, lat1)]
    gdf_pts = gpd.GeoDataFrame(
        {
            "name": ["P0", "P1"],
            "lon": [lon0, lon1],
            "lat": [lat0, lat1],
        },
        geometry=pts,
        crs="EPSG:4326"
    )
    gdf_pts.to_file(out_pts_shp, driver="ESRI Shapefile", encoding="UTF-8")


def geodesic_distance_km(lons, lats):
    """沿经纬度点序列计算累计大地距离（km）。"""
    geod = Geod(ellps="WGS84")
    dist = np.zeros(len(lons), dtype=np.float64)
    total = 0.0
    for i in range(1, len(lons)):
        _, _, d = geod.inv(lons[i-1], lats[i-1], lons[i], lats[i])  # meters
        total += d
        dist[i] = total
    return dist / 1000.0


def sample_raster_along_lonlat(tif_path, lon0, lat0, lon1, lat1, n, bg_le, bg_ge):
    # 1) 在经纬度上等间距插值 n 个点
    lons = np.linspace(lon0, lon1, n, dtype=np.float64)
    lats = np.linspace(lat0, lat1, n, dtype=np.float64)
    dist_km = geodesic_distance_km(lons, lats)

    with rasterio.open(tif_path) as ds:
        if ds.crs is None:
            raise RuntimeError("输入 tif 没有 CRS（ds.crs=None），无法做经纬度->栅格坐标转换。请先给 tif 定义正确 CRS。")

        # 2) 把经纬度点转换到 raster CRS
        transformer = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
        xs, ys = transformer.transform(lons, lats)

        # 3) 采样（masked=True 更稳）
        coords = list(zip(xs, ys))
        vals = np.array([v[0] for v in ds.sample(coords, masked=True)], dtype=np.float64)

        # nodata / mask -> NaN
        if np.ma.isMaskedArray(vals):
            vals = vals.filled(np.nan)

        # 背景过滤
        if bg_le is not None:
            vals[vals <= bg_le] = np.nan
        if bg_ge is not None:
            vals[vals >= bg_ge] = np.nan

        return pd.DataFrame({
            "lon": lons,
            "lat": lats,
            "dist_km": dist_km,
            "value": vals
        })


def smooth_series(y, window):
    if window is None or window <= 1:
        return y
    return pd.Series(y).rolling(window=window, center=True, min_periods=max(3, window // 3)).mean().to_numpy()


def plot_profile(df, out_plot, lon0, lat0, lon1, lat1, smooth_window=0, fill_alpha=0.30, linewidth=1.6):
    ensure_dir(out_plot)
    sns.set_theme(style="whitegrid", context="talk")

    y = df["value"].to_numpy()
    y_s = smooth_series(y, smooth_window) if smooth_window and smooth_window > 1 else y

    # seaborn 画线
    fig, ax = plt.subplots(figsize=(12, 4.8))
    sns.lineplot(x=df["dist_km"], y=y_s, ax=ax, linewidth=linewidth)

    # 填充成“山峦”感觉（单条剖面）
    ok = np.isfinite(df["dist_km"].to_numpy()) & np.isfinite(y_s)
    ax.fill_between(df["dist_km"].to_numpy()[ok], 0, y_s[ok], alpha=fill_alpha)

    ax.set_xlabel("Distance along transect (km)")
    ax.set_ylabel("PV potential value")
    ax.set_title(f"Transect profile: ({lon0:.6f},{lat0:.6f}) → ({lon1:.6f},{lat1:.6f})")

    fig.savefig(out_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(city,  lonlats):

    args = parse_args(city, lonlats)

    # 1) 输出 shp（线 + 端点）
    make_shp(args.lon0, args.lat0, args.lon1, args.lat1, args.out_line_shp, args.out_pts_shp)

    # 2) 采样剖面
    df = sample_raster_along_lonlat(
        args.tif,
        args.lon0, args.lat0, args.lon1, args.lat1,
        args.n,
        bg_le=args.bg_le, bg_ge=args.bg_ge
    )

    # 3) 保存 CSV
    ensure_dir(args.out_csv)
    df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    # 4) 画剖面图
    plot_profile(
        df,
        args.out_plot,
        args.lon0, args.lat0, args.lon1, args.lat1,
        smooth_window=args.smooth_window,
        fill_alpha=args.fill_alpha,
        linewidth=args.linewidth
    )

    print("[OK] Outputs:")
    print(" - Plot:", args.out_plot)
    print(" - CSV :", args.out_csv)
    print(" - Line SHP:", args.out_line_shp)
    print(" - Points SHP:", args.out_pts_shp)


if __name__ == "__main__":
    main("上海城区", [121.35, 31.24, 121.6, 31.24])
    main("上海城区", [121.35, 31.3, 121.6, 31.3])
    main("上海城区", [121.35, 31.19, 121.6, 31.19])
    # main("上海城区", [121.35, 31.24, 121.6, 31.24])
