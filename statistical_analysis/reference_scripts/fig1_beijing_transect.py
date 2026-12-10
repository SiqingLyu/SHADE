# -*- coding: utf-8 -*-
"""
transect_profile_lonlat_with_shp.py

Function:
1) Sample a transect between two points (lon0,lat0)-(lon1,lat1)
2) Write the profile plot (seaborn) and the sampled CSV
3) Write overlay shapefiles: transect_line.shp and transect_points.shp (EPSG:4326)

Dependencies:
pip install rasterio numpy pandas matplotlib seaborn shapely geopandas pyproj

Example:
python transect_profile_lonlat_with_shp.py ^
  --tif "city_pv_100m.tif" ^
  --lon0 116.30 --lat0 39.90 ^
  --lon1 116.55 --lat1 39.70 ^
  --n 2500 ^
  --out_plot "transect_profile.png" ^
  --out_csv  "transect_profile.csv" ^
  --out_line_shp "transect_line.shp" ^
  --out_pts_shp  "transect_points.shp" ^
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
    ap.add_argument("--tif", default=fr"3.Analysis\Regional\{city}\ScaleDiff\AOI_PV_2018_CBRA_actual_annual_PF__diff_100m_sum.tif", help="Input GeoTIFF (single band)")

    ap.add_argument("--lon0", type=float, default=lonlats[0])
    ap.add_argument("--lat0", type=float, default=lonlats[1])
    ap.add_argument("--lon1", type=float, default=lonlats[2])
    ap.add_argument("--lat1", type=float, default=lonlats[3])

    ap.add_argument("--n", type=int, default=100, help="Number of sample points (more points give finer but slower sampling)")

    ap.add_argument("--out_plot", default=rf'3.Analysis\Regional\{city}\transects\{str(lonlats)}\plot.jpg', help="Output profile plot path (png/jpg/pdf)")
    ap.add_argument("--out_csv", default=rf'3.Analysis\Regional\{city}\transects\{str(lonlats)}\results.csv', help="Output CSV path of sampled profile")
    ap.add_argument("--out_line_shp", default=rf'3.Analysis\Regional\{city}\transects\{str(lonlats)}\line.shp', help="Output line shapefile (EPSG:4326)")
    ap.add_argument("--out_pts_shp", default=rf'3.Analysis\Regional\{city}\transects\{str(lonlats)}\points.shp', help="Output end-point shapefile (EPSG:4326)")

    # background filter (values <=0 or >=255 are background)
    ap.add_argument("--bg_le", type=float, default=None, help="Values <= this are treated as background and set to NaN (e.g. 0)")
    ap.add_argument("--bg_ge", type=float, default=None, help="Values >= this are treated as background and set to NaN (e.g. 255)")

    # smoothing
    ap.add_argument("--smooth_window", type=int, default=0, help="Rolling smoothing window in points (0 = no smoothing)")

    # plotting parameters
    ap.add_argument("--fill_alpha", type=float, default=0.30, help="Fill transparency")
    ap.add_argument("--linewidth", type=float, default=1.6, help="Line width")

    return ap.parse_args()


def make_shp(lon0, lat0, lon1, lat1, out_line_shp, out_pts_shp):
    ensure_dir(out_line_shp)
    ensure_dir(out_pts_shp)

    # line shapefile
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

    # point shapefile (two end points)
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
    """Cumulative geodesic distance (km) along a sequence of lon/lat points."""
    geod = Geod(ellps="WGS84")
    dist = np.zeros(len(lons), dtype=np.float64)
    total = 0.0
    for i in range(1, len(lons)):
        _, _, d = geod.inv(lons[i-1], lats[i-1], lons[i], lats[i])  # meters
        total += d
        dist[i] = total
    return dist / 1000.0


def sample_raster_along_lonlat(tif_path, lon0, lat0, lon1, lat1, n, bg_le, bg_ge):
    # 1) interpolate n equally spaced points in lon/lat
    lons = np.linspace(lon0, lon1, n, dtype=np.float64)
    lats = np.linspace(lat0, lat1, n, dtype=np.float64)
    dist_km = geodesic_distance_km(lons, lats)

    with rasterio.open(tif_path) as ds:
        if ds.crs is None:
            raise RuntimeError("Input tif has no CRS (ds.crs=None); lon/lat cannot be converted to raster coordinates. A valid CRS must be defined for the tif.")

        # 2) transform lon/lat points to the raster CRS
        transformer = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
        xs, ys = transformer.transform(lons, lats)

        # 3) sample (masked=True)
        coords = list(zip(xs, ys))
        vals = np.array([v[0] for v in ds.sample(coords, masked=True)], dtype=np.float64)

        # nodata / mask -> NaN
        if np.ma.isMaskedArray(vals):
            vals = vals.filled(np.nan)

        # background filter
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

    # seaborn line plot
    fig, ax = plt.subplots(figsize=(12, 4.8))
    sns.lineplot(x=df["dist_km"], y=y_s, ax=ax, linewidth=linewidth)

    # filled profile (single transect)
    ok = np.isfinite(df["dist_km"].to_numpy()) & np.isfinite(y_s)
    ax.fill_between(df["dist_km"].to_numpy()[ok], 0, y_s[ok], alpha=fill_alpha)

    ax.set_xlabel("Distance along transect (km)")
    ax.set_ylabel("PV potential value")
    ax.set_title(f"Transect profile: ({lon0:.6f},{lat0:.6f}) → ({lon1:.6f},{lat1:.6f})")

    fig.savefig(out_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(city,  lonlats):

    args = parse_args(city, lonlats)

    # 1) write shapefiles (line + end points)
    make_shp(args.lon0, args.lat0, args.lon1, args.lat1, args.out_line_shp, args.out_pts_shp)

    # 2) sample the profile
    df = sample_raster_along_lonlat(
        args.tif,
        args.lon0, args.lat0, args.lon1, args.lat1,
        args.n,
        bg_le=args.bg_le, bg_ge=args.bg_ge
    )

    # 3) save CSV
    ensure_dir(args.out_csv)
    df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    # 4) plot the profile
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
    # main("<urban district>", [121.35, 31.24, 121.6, 31.24])
