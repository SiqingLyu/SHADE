#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Command-line demo for single-time terrain/building shadow simulation."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from .core_interface import ShadowCoreNotInstalled, project_shadows_graphical
from .raster_io import get_raster_center_lonlat, estimate_pixel_size_meters, read_height_raster, save_sunlit_tif, OUT_NODATA
from .solar import parse_datetime_to_utc, sun_vector_utc, sun_vector_to_elevation_azimuth
from .timing import build_timing_json_path, write_json


def run_single_time_shadow(
    input_tif: str,
    output_tif: str,
    datetime_str: str,
    tz_offset: float = 0.0,
    min_sun_alt_deg: float = 0.0,
    min_sun_z: float = 0.03,
    min_height_bin: float = 0.5,
    max_iterations: int = 20000,
    timing_dir: str | None = None,
) -> dict:
    """
    Calculate a single-time binary shadow/sunlit map for one height raster.

    Output coding:
        0   = shadow
        1   = sunlit
        255 = nodata / invalid
    """

    total_t0 = time.perf_counter()
    timings: dict[str, float] = {}

    input_tif = Path(input_tif)
    output_tif = Path(output_tif)
    if not input_tif.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_tif}")
    output_tif.parent.mkdir(parents=True, exist_ok=True)

    setup_t0 = time.perf_counter()
    dt_utc = parse_datetime_to_utc(datetime_str, tz_offset)
    timings["setup_and_datetime_parse_seconds"] = time.perf_counter() - setup_t0

    open_t0 = time.perf_counter()
    import rasterio

    with rasterio.open(input_tif) as src:
        timings["raster_open_seconds"] = time.perf_counter() - open_t0

        read_t0 = time.perf_counter()
        height_arr, valid_mask = read_height_raster(src)
        timings["read_height_raster_seconds"] = time.perf_counter() - read_t0

        spatial_t0 = time.perf_counter()
        lon, lat = get_raster_center_lonlat(src)
        dx, dy = estimate_pixel_size_meters(src, center_lat=lat)
        timings["spatial_info_seconds"] = time.perf_counter() - spatial_t0

        solar_t0 = time.perf_counter()
        sun_vector = np.asarray(sun_vector_utc(dt_utc, latitude=lat, longitude=lon), dtype=np.float64).reshape(3)
        elevation_deg, azimuth_deg = sun_vector_to_elevation_azimuth(sun_vector)
        timings["solar_position_and_vector_seconds"] = time.perf_counter() - solar_t0

        print("\n========== Input raster ==========")
        print(f"Input raster : {input_tif}")
        print(f"Output raster: {output_tif}")
        print(f"Raster shape : height={src.height}, width={src.width}")
        print(f"Raster CRS   : {src.crs}")
        print(f"Center lonlat: lon={lon:.6f}, lat={lat:.6f}")
        print(f"Pixel size m : dx={dx:.3f}, dy={dy:.3f}")

        print("\n========== Time and sun geometry ==========")
        print(f"Input datetime : {datetime_str}")
        print(f"Input tz offset: UTC{tz_offset:+g}")
        print(f"UTC datetime   : {dt_utc.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Solar elevation: {elevation_deg:.6f} deg")
        print(f"Solar azimuth  : {azimuth_deg:.6f} deg")
        print(f"Sun vector     : vx={sun_vector[0]:.8f}, vy={sun_vector[1]:.8f}, vz={sun_vector[2]:.8f}")

        shadow_t0 = time.perf_counter()
        if elevation_deg <= min_sun_alt_deg:
            print("\nSolar elevation is below threshold; all valid cells are set to shadow.")
            sunlit = np.zeros_like(height_arr, dtype=np.uint8)
            shadow_mode = "sun_below_threshold_all_shadow"
        else:
            # Private core output convention:
            #     1 = shadow
            #     0 = non-shadow / sunlit
            shadow = project_shadows_graphical(
                height_arr,
                sun_vector=sun_vector,
                dx=dx,
                dy=dy,
                min_sun_z=min_sun_z,
                min_height_bin=min_height_bin,
                max_iterations=max_iterations,
                return_envelope=False,
            ).astype(np.uint8)

            # Public/demo output convention:
            #     0 = shadow
            #     1 = sunlit
            sunlit = np.where(shadow == 1, 0, 1).astype(np.uint8)
            shadow_mode = "project_shadows_graphical"
        timings["shadow_projection_seconds"] = time.perf_counter() - shadow_t0

        save_t0 = time.perf_counter()
        save_sunlit_tif(output_tif, sunlit, valid_mask, src.profile)
        timings["save_output_tif_seconds"] = time.perf_counter() - save_t0

        timing_json_path = build_timing_json_path(
            output_tif=output_tif,
            lon=lon,
            lat=lat,
            datetime_str=datetime_str,
            tz_offset=tz_offset,
            timing_dir=timing_dir,
        )

        timings["total_seconds"] = time.perf_counter() - total_t0
        payload = {
            "input_tif": str(input_tif),
            "output_tif": str(output_tif),
            "timing_json": str(timing_json_path),
            "datetime": {
                "input_datetime": datetime_str,
                "input_timezone_offset_hours": float(tz_offset),
                "utc_datetime": dt_utc.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "location": {"center_lon": float(lon), "center_lat": float(lat)},
            "raster": {
                "height": int(src.height),
                "width": int(src.width),
                "crs": str(src.crs),
                "dx_m": float(dx),
                "dy_m": float(dy),
            },
            "solar_position": {
                "elevation_deg": float(elevation_deg),
                "azimuth_deg": float(azimuth_deg),
                "sun_vector": [float(sun_vector[0]), float(sun_vector[1]), float(sun_vector[2])],
            },
            "parameters": {
                "min_sun_alt_deg": float(min_sun_alt_deg),
                "min_sun_z": float(min_sun_z),
                "min_height_bin": float(min_height_bin),
                "max_iterations": int(max_iterations),
                "shadow_mode": shadow_mode,
                "output_encoding": {"shadow": 0, "sunlit": 1, "nodata_invalid": OUT_NODATA},
            },
            "timing_seconds": timings,
        }

        metadata_t0 = time.perf_counter()
        write_json(timing_json_path, payload)
        timings["write_timing_json_seconds"] = time.perf_counter() - metadata_t0
        timings["total_seconds"] = time.perf_counter() - total_t0
        payload["timing_seconds"] = timings
        write_json(timing_json_path, payload)

    print("\n========== Done ==========")
    print(f"Output file : {output_tif}")
    print(f"Timing JSON : {timing_json_path}")
    print("Output coding: 0=shadow, 1=sunlit, 255=nodata")

    print("\n========== Timing seconds ==========")
    for key, value in timings.items():
        print(f"{key}: {value:.6f}")

    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a single-time terrain/building shadow simulation using a private compiled core."
    )
    parser.add_argument("--input", default="demo_data/sample_dem_117p5_27p3.tif", help="Input single-band DEM/building-height GeoTIFF.")
    parser.add_argument("--output", default="outputs/sample_dem_117p5_27p3_sunlit.tif", help="Output GeoTIFF. 0=shadow, 1=sunlit, 255=nodata.")
    parser.add_argument("--timing-dir", default=None, help="Directory for timing JSON. Default: output GeoTIFF directory.")
    parser.add_argument("--datetime", default="2018-06-15 18:00:00", help="Input clock time, e.g. '2018-06-15 18:00:00'.")
    parser.add_argument("--tz-offset", type=float, default=8.0, help="Timezone of input clock time. Beijing=8, UTC=0, Japan=9.")
    parser.add_argument("--min-sun-alt-deg", type=float, default=0.0, help="All valid cells become shadow if solar elevation is below this threshold.")
    parser.add_argument("--min-sun-z", type=float, default=0.03, help="Forwarded to the private core.")
    parser.add_argument("--min-height-bin", type=float, default=0.5, help="Forwarded to the private core, in meters.")
    parser.add_argument("--max-iterations", type=int, default=20000, help="Forwarded to the private core as a safety cap.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        run_single_time_shadow(
            input_tif=args.input,
            output_tif=args.output,
            datetime_str=args.datetime,
            tz_offset=args.tz_offset,
            min_sun_alt_deg=args.min_sun_alt_deg,
            min_sun_z=args.min_sun_z,
            min_height_bin=args.min_height_bin,
            max_iterations=args.max_iterations,
            timing_dir=args.timing_dir,
        )
    except ShadowCoreNotInstalled as exc:
        raise SystemExit(f"\nshadow_core is not installed or is not usable.\n\n{exc}") from None
    except ModuleNotFoundError as exc:
        missing = exc.name or "a required package"
        raise SystemExit(
            f"\nMissing required public dependency: {missing}\n\n"
            "Install the demo dependencies first:\n"
            "  pip install -r requirements.txt\n"
            "  pip install -e .\n"
        ) from None


if __name__ == "__main__":
    main()
