# -*- coding: utf-8 -*-
"""
arcgis_solar_radiation_instant_shadow_arcmap27.py

Purpose
-------
Use ArcGIS Desktop / ArcMap arcpy Python 2.7 Spatial Analyst AreaSolarRadiation
to approximate an instantaneous terrain direct-light / shadow binary map for
one DEM patch.

Important
---------
ArcGIS Area Solar Radiation is a time-period radiation tool, not a true
zero-duration instantaneous ray tracer. It requires startTime < endTime.
Therefore this script uses a very short time window around the target local
standard time and thresholds DIRECT RADIATION:

    direct radiation > threshold  -> sunlit / direct light
    direct radiation <= threshold -> shadow / no direct beam

This is closer to an instantaneous binary direct-light test than using
direct duration, because ArcMap direct duration output is integer hours and
is not suitable for very short windows.

Output coding
-------------
shadow_binary.tif:
    0   = shadow / no direct radiation
    1   = sunlit / direct radiation exists
    255 = invalid / NoData

direct_radiation.tif:
    ArcGIS direct radiation output, Wh/m2, float.

Requirements
------------
- ArcGIS Desktop / ArcMap Python 2.7
- Spatial Analyst license
- Input DEM patch, preferably projected to meters. If input is geographic
  WGS84 with z in meters, the script can calculate a latitude-based z-factor.

Example
-------
C:\Python27\ArcGIS10.8\python.exe arcgis_solar_radiation_instant_shadow_arcmap27.py ^
  --dem "D:\DEM\DEM_99.5_39.3.tif" ^
  --out-dir "D:\ArcGIS_Solar_Shadow\DEM_99p5_39p3_20220315_0900" ^
  --year 2022 --month 3 --day 15 ^
  --local-hour 9 --local-minute 0 ^
  --time-window-minutes 2 ^
  --timezone-offset 8 ^
  --threshold 0.0 ^
  --sky-size 2800 ^
  --calculation-directions 32

Notes on time
-------------
ArcGIS AreaSolarRadiation TimeWithinDay uses LOCAL SOLAR TIME, not local
standard clock time. This script converts local standard time to approximate
local solar time using longitude and equation of time.
"""

from __future__ import print_function

import os
import sys
import math
import json
import argparse
import traceback
import datetime

import arcpy
from arcpy import env
from arcpy.sa import AreaSolarRadiation, TimeWithinDay, Con, IsNull, SetNull, Raster


# =============================================================================
# Time / solar-time helpers
# =============================================================================

def day_of_year(year, month, day):
    return datetime.datetime(year, month, day).timetuple().tm_yday


def equation_of_time_minutes(doy):
    """
    Approximate equation of time in minutes.
    NOAA-style approximation; accurate enough for local solar-time conversion.
    """
    b = math.radians((360.0 / 365.0) * (float(doy) - 81.0))
    return 9.87 * math.sin(2.0 * b) - 7.53 * math.cos(b) - 1.5 * math.sin(b)


def clock_time_to_local_solar_decimal_hour(local_hour, local_minute, local_second,
                                           longitude_deg, timezone_offset_hours,
                                           doy):
    """
    Convert local standard time to approximate local solar time.

    local solar time = local standard time
                       + equation_of_time/60
                       + 4*(longitude - standard_meridian)/60

    standard_meridian = timezone_offset * 15 degrees.
    """
    clock_hour = float(local_hour) + float(local_minute) / 60.0 + float(local_second) / 3600.0
    standard_meridian = float(timezone_offset_hours) * 15.0
    eot_min = equation_of_time_minutes(doy)
    time_correction_min = eot_min + 4.0 * (float(longitude_deg) - standard_meridian)
    return clock_hour + time_correction_min / 60.0


def clamp_time_window(start_h, end_h):
    """
    ArcGIS TimeWithinDay requires 0 <= start < end <= 24.
    We avoid crossing midnight because Area Solar Radiation within-day
    configuration does not perform across days.
    """
    eps = 1.0 / 3600.0
    if start_h < 0.0:
        start_h = 0.0
    if end_h > 24.0:
        end_h = 24.0
    if end_h <= start_h:
        end_h = min(24.0, start_h + eps)
        if end_h <= start_h:
            start_h = max(0.0, end_h - eps)
    return start_h, end_h


# =============================================================================
# Raster helpers
# =============================================================================

def describe_raster_basic(path):
    desc = arcpy.Describe(path)
    ext = desc.extent
    sr = desc.spatialReference
    cell_w = float(desc.meanCellWidth)
    cell_h = float(desc.meanCellHeight)
    cx = (float(ext.XMin) + float(ext.XMax)) / 2.0
    cy = (float(ext.YMin) + float(ext.YMax)) / 2.0

    # Convert center to lon/lat if input is projected.
    lon, lat = cx, cy
    try:
        if sr and sr.name and sr.type == "Projected":
            pt = arcpy.PointGeometry(arcpy.Point(cx, cy), sr)
            pt_wgs = pt.projectAs(arcpy.SpatialReference(4326))
            lon = pt_wgs.firstPoint.X
            lat = pt_wgs.firstPoint.Y
        elif sr and sr.name and sr.type == "Geographic":
            lon = cx
            lat = cy
    except Exception:
        pass

    return {
        "spatial_reference_name": sr.name if sr else "",
        "spatial_reference_type": sr.type if sr else "",
        "extent": [float(ext.XMin), float(ext.YMin), float(ext.XMax), float(ext.YMax)],
        "cell_width": cell_w,
        "cell_height": cell_h,
        "center_x": cx,
        "center_y": cy,
        "center_lon": float(lon),
        "center_lat": float(lat),
    }


def estimate_z_factor_for_geographic_meters(lat_deg):
    """
    For DEM z in meters and xy units in decimal degrees.
    ArcGIS docs give latitude-dependent examples. This analytic approximation
    is close enough for a 0.5 degree patch:
        meter_to_degree_at_lat ~ 1 / meters_per_degree
    Use longitude-scale? ArcGIS examples increase by latitude roughly as
    1/(111320*cos(lat)), so use that.
    """
    lat_rad = math.radians(float(lat_deg))
    meters_per_degree_lon = 111320.0 * max(0.01, math.cos(lat_rad))
    return 1.0 / meters_per_degree_lon


def make_binary_shadow_from_direct_radiation(direct_rad_path, out_binary_path, threshold, nodata_value):
    """
    shadow binary:
        0 = shadow / direct radiation <= threshold
        1 = sunlit / direct radiation > threshold
        255 = invalid / NoData
    """
    r = Raster(direct_rad_path)
    # Con(condition, true_value, false_value)
    # invalid -> 255, else direct > threshold -> 1, else 0
    binary = Con(IsNull(r), nodata_value, Con(r > float(threshold), 1, 0))
    binary.save(out_binary_path)
    return out_binary_path


# =============================================================================
# Main
# =============================================================================

def build_parser():
    p = argparse.ArgumentParser(
        description="ArcMap Python 2.7 AreaSolarRadiation instantaneous direct-light binary shadow for one DEM patch."
    )
    p.add_argument("--dem", required=True, help="Input DEM patch GeoTIFF.")
    p.add_argument("--out-dir", required=True, help="Output directory.")
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--month", type=int, required=True)
    p.add_argument("--day", type=int, required=True)
    p.add_argument("--local-hour", type=int, required=True, help="Local standard clock hour, e.g. Beijing time hour.")
    p.add_argument("--local-minute", type=int, default=0)
    p.add_argument("--local-second", type=int, default=0)
    p.add_argument("--timezone-offset", type=float, default=8.0, help="Local standard timezone offset from UTC. China = 8.")
    p.add_argument("--time-window-minutes", type=float, default=2.0,
                   help="Short centered time window in minutes. AreaSolarRadiation cannot do zero-duration instant.")
    p.add_argument("--threshold", type=float, default=0.0,
                   help="Direct radiation threshold. direct > threshold => sunlit. Use small value like 1e-6 if needed.")
    p.add_argument("--sky-size", type=int, default=2800,
                   help="Sky size for sun/viewshed map. Higher is more accurate and slower.")
    p.add_argument("--calculation-directions", type=int, default=32,
                   help="Azimuth directions for viewshed/horizon calculation. Must be multiple of 8.")
    p.add_argument("--zenith-divisions", type=int, default=8)
    p.add_argument("--azimuth-divisions", type=int, default=8)
    p.add_argument("--diffuse-proportion", type=float, default=0.3)
    p.add_argument("--transmittivity", type=float, default=0.5)
    p.add_argument("--z-factor", type=float, default=None,
                   help="Override z-factor. If omitted: projected CRS -> 1; geographic CRS -> estimated latitude z-factor.")
    p.add_argument("--latitude", type=float, default=None,
                   help="Override latitude used by AreaSolarRadiation. If omitted, use raster center latitude.")
    p.add_argument("--snap-raster", default=None, help="Optional snap raster; default input DEM.")
    p.add_argument("--scratch-workspace", default=None, help="Optional scratch workspace.")
    p.add_argument("--overwrite", action="store_true")
    return p


def main():
    args = build_parser().parse_args()

    dem = os.path.abspath(args.dem)
    out_dir = os.path.abspath(args.out_dir)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    env.overwriteOutput = bool(args.overwrite)
    env.workspace = out_dir
    env.snapRaster = args.snap_raster if args.snap_raster else dem
    env.cellSize = dem
    env.extent = dem
    env.mask = dem
    if args.scratch_workspace:
        env.scratchWorkspace = args.scratch_workspace

    arcpy.CheckOutExtension("Spatial")

    info = describe_raster_basic(dem)
    center_lon = info["center_lon"]
    center_lat = info["center_lat"]

    latitude = float(args.latitude) if args.latitude is not None else float(center_lat)

    if args.z_factor is not None:
        z_factor = float(args.z_factor)
    else:
        if info["spatial_reference_type"] == "Geographic":
            z_factor = estimate_z_factor_for_geographic_meters(latitude)
        else:
            z_factor = 1.0

    doy = day_of_year(args.year, args.month, args.day)

    solar_hour = clock_time_to_local_solar_decimal_hour(
        args.local_hour, args.local_minute, args.local_second,
        center_lon, args.timezone_offset, doy
    )

    half_window_h = float(args.time_window_minutes) / 120.0
    start_h, end_h = clamp_time_window(solar_hour - half_window_h, solar_hour + half_window_h)

    time_config = TimeWithinDay(doy, start_h, end_h)

    tag = "{:04d}{:02d}{:02d}_{:02d}{:02d}{:02d}".format(
        args.year, args.month, args.day, args.local_hour, args.local_minute, args.local_second
    )

    out_global = os.path.join(out_dir, "{}_arcgis_global_radiation.tif".format(tag))
    out_direct = os.path.join(out_dir, "{}_arcgis_direct_radiation.tif".format(tag))
    out_diffuse = os.path.join(out_dir, "{}_arcgis_diffuse_radiation.tif".format(tag))
    out_binary = os.path.join(out_dir, "{}_arcgis_direct_shadow_binary.tif".format(tag))
    metadata = os.path.join(out_dir, "{}_metadata.json".format(tag))

    print("=" * 80)
    print("ArcGIS AreaSolarRadiation instantaneous shadow approximation")
    print("=" * 80)
    print("DEM:", dem)
    print("Output:", out_dir)
    print("Raster center lon/lat:", center_lon, center_lat)
    print("Input clock time: {:04d}-{:02d}-{:02d} {:02d}:{:02d}:{:02d}, UTC offset {}".format(
        args.year, args.month, args.day, args.local_hour, args.local_minute, args.local_second, args.timezone_offset
    ))
    print("Day of year:", doy)
    print("Approx local solar time:", solar_hour)
    print("ArcGIS TimeWithinDay start/end solar hour:", start_h, end_h)
    print("time_window_minutes:", args.time_window_minutes)
    print("latitude:", latitude)
    print("z_factor:", z_factor)
    print("sky_size:", args.sky_size)
    print("calculation_directions:", args.calculation_directions)

    # For a very short window, use a small hour interval equal to the window length.
    # ArcGIS expects hour_interval in hours.
    hour_interval = max(1.0 / 3600.0, end_h - start_h)

    try:
        result = AreaSolarRadiation(
            dem,
            latitude,
            int(args.sky_size),
            time_config,
            1,                              # day_interval
            hour_interval,                  # hour_interval
            "NOINTERVAL",
            z_factor,
            "FROM_DEM",
            int(args.calculation_directions),
            int(args.zenith_divisions),
            int(args.azimuth_divisions),
            "UNIFORM_SKY",
            float(args.diffuse_proportion),
            float(args.transmittivity),
            out_direct,
            out_diffuse,
            None                            # out_direct_duration_raster intentionally not used
        )

        # The returned raster is global radiation when saved.
        result.save(out_global)

        make_binary_shadow_from_direct_radiation(out_direct, out_binary, args.threshold, 255)

        meta = {
            "dem": dem,
            "out_dir": out_dir,
            "arcgis_tool": "AreaSolarRadiation",
            "purpose": "instantaneous direct-light binary shadow approximation",
            "binary_encoding": {"shadow_no_direct": 0, "sunlit_direct": 1, "invalid_nodata": 255},
            "direct_radiation_threshold": float(args.threshold),
            "year": args.year,
            "month": args.month,
            "day": args.day,
            "day_of_year": doy,
            "local_clock_time": {
                "hour": args.local_hour,
                "minute": args.local_minute,
                "second": args.local_second,
                "timezone_offset": args.timezone_offset
            },
            "center_lon": center_lon,
            "center_lat": center_lat,
            "local_solar_time_decimal_hour": solar_hour,
            "time_window_minutes": float(args.time_window_minutes),
            "time_within_day_solar_start_hour": start_h,
            "time_within_day_solar_end_hour": end_h,
            "hour_interval": hour_interval,
            "latitude_used": latitude,
            "z_factor": z_factor,
            "sky_size": int(args.sky_size),
            "calculation_directions": int(args.calculation_directions),
            "zenith_divisions": int(args.zenith_divisions),
            "azimuth_divisions": int(args.azimuth_divisions),
            "diffuse_proportion": float(args.diffuse_proportion),
            "transmittivity": float(args.transmittivity),
            "outputs": {
                "global_radiation": out_global,
                "direct_radiation": out_direct,
                "diffuse_radiation": out_diffuse,
                "binary_shadow": out_binary
            },
            "raster_info": info
        }
        with open(metadata, "w") as f:
            json.dump(meta, f, indent=2)

        print("\n[DONE]")
        print("Direct radiation:", out_direct)
        print("Binary direct shadow:", out_binary)
        print("Metadata:", metadata)

    except Exception as exc:
        print("\n[FAILED]", exc)
        traceback.print_exc()
        try:
            print(arcpy.GetMessages())
        except Exception:
            pass
        sys.exit(1)
    finally:
        try:
            arcpy.CheckInExtension("Spatial")
        except Exception:
            pass


if __name__ == "__main__":
    main()
