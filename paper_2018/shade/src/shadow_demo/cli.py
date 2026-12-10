"""Single-time terrain and building shadow simulation."""
import argparse
from pathlib import Path
import time
import math
import numpy as np
from .core_interface import project_shadows_graphical, get_projector
from .raster_io import (get_raster_center_lonlat, estimate_pixel_size_meters,
                       read_height_raster, save_sunlit_tif, OUT_NODATA)
from .solar import (parse_datetime_to_utc, sun_vector_utc,
                    sun_vector_to_elevation_azimuth, sun_vector_from_alt_az)
from .timing import build_timing_json_path, write_json

def run_single_time_shadow(input_tif, output_tif, datetime_str,
        tz_offset=0.0, min_sun_alt_deg=0.0, min_sun_z=0.03,
        min_height_bin=0.0, max_iterations=None, timing_dir=None,
        deduction=1.0, backend='cupy', device=0):
    start = time.perf_counter()
    if not math.isfinite(deduction) or deduction < 0:
        raise ValueError('deduction must be finite and non-negative.')
    if not 0 <= min_sun_z < 1 or not math.isfinite(min_sun_alt_deg) or min_sun_alt_deg < 0:
        raise ValueError('Invalid solar cutoff.')
    if not math.isfinite(min_height_bin) or min_height_bin < 0:
        raise ValueError('min_height_bin must be finite and non-negative.')
    if max_iterations is not None and max_iterations < 1:
        raise ValueError('max_iterations must be positive.')
    get_projector()
    dt_utc = parse_datetime_to_utc(datetime_str, tz_offset)
    import rasterio
    from pyproj import Proj
    input_tif, output_tif = Path(input_tif), Path(output_tif)
    if input_tif.resolve() == output_tif.resolve():
        raise ValueError('Input and output paths must differ.')
    read_start = time.perf_counter()
    with rasterio.open(input_tif) as src:
        height, valid = read_height_raster(src)
        lon, lat = get_raster_center_lonlat(src)
        dx, dy = estimate_pixel_size_meters(src, center_lat=lat)
        profile = src.profile.copy()
    read_seconds = time.perf_counter() - read_start
    solar_start = time.perf_counter()
    true_vector = np.asarray(sun_vector_utc(dt_utc, latitude=lat, longitude=lon), dtype=float)
    elevation, azimuth = sun_vector_to_elevation_azimuth(true_vector)
    convergence = 0.0
    if profile['crs'].is_projected:
        convergence = float(Proj(profile['crs']).get_factors(lon, lat).meridian_convergence)
    if not math.isfinite(convergence):
        raise ValueError('Cannot determine raster grid convergence.')
    grid_azimuth = (azimuth - convergence) % 360.0
    vector = sun_vector_from_alt_az(elevation, grid_azimuth)
    solar_seconds = time.perf_counter() - solar_start
    projection_start = time.perf_counter()
    if elevation <= min_sun_alt_deg:
        sunlit = np.zeros_like(height, dtype=np.uint8)
        mode, execution_backend = 'sun_below_threshold_all_shadow', 'none'
    else:
        shadow = project_shadows_graphical(height, vector, dx, dy,
            min_sun_z=min_sun_z, min_height_bin=min_height_bin,
            max_iterations=max_iterations, deduction=deduction,
            backend=backend, device=device)
        sunlit = (1 - shadow).astype(np.uint8)
        mode, execution_backend = 'project_shadows_graphical', backend
    projection_seconds = time.perf_counter() - projection_start
    save_start = time.perf_counter()
    save_sunlit_tif(output_tif, sunlit, valid, profile)
    save_seconds = time.perf_counter() - save_start
    json_path = build_timing_json_path(output_tif, lon, lat, datetime_str, tz_offset, timing_dir)
    payload = {
        'version': '0.2.0', 'input_tif': str(input_tif), 'output_tif': str(output_tif),
        'datetime': {'input_datetime': datetime_str, 'input_timezone_offset_hours': float(tz_offset),
                     'utc_datetime': dt_utc.isoformat()},
        'location': {'center_lon': lon, 'center_lat': lat},
        'raster': {'height': height.shape[0], 'width': height.shape[1],
                   'crs': str(profile['crs']), 'dx_m': dx, 'dy_m': dy},
        'solar_position': {'elevation_deg': elevation, 'true_azimuth_deg': azimuth,
                           'grid_azimuth_deg': grid_azimuth, 'meridian_convergence_deg': convergence,
                           'sun_vector': vector.tolist()},
        'parameters': {'backend': execution_backend, 'requested_backend': backend, 'device': device,
                       'deduction': deduction, 'min_height_bin': min_height_bin,
                       'min_sun_z': min_sun_z, 'min_sun_alt_deg': min_sun_alt_deg,
                       'max_iterations': max_iterations, 'shadow_mode': mode,
                       'output_encoding': {'shadow': 0, 'sunlit': 1, 'nodata_invalid': OUT_NODATA}},
        'timing_seconds': {'raster_read_and_geometry': read_seconds, 'solar_position': solar_seconds,
                           'shadow_projection_including_transfers_and_initialization': projection_seconds,
                           'save_output': save_seconds, 'total': time.perf_counter() - start},
    }
    write_json(json_path, payload)
    print(f'SHADE 0.2.0 | backend={execution_backend} | deduction={deduction:g}')
    print(f'Solar elevation={elevation:.6f} deg; grid azimuth={grid_azimuth:.6f} deg')
    print(f'Output: {output_tif}')
    print(f'Metadata: {json_path}')
    return payload

def build_parser():
    p = argparse.ArgumentParser(description='SHADE terrain and building shadow simulation.')
    p.add_argument('--input', default='demo_data/sample_dem_117p5_27p3.tif')
    p.add_argument('--output', default='outputs/sample_dem_117p5_27p3_sunlit.tif')
    p.add_argument('--datetime', default='2018-06-15 18:00:00')
    p.add_argument('--tz-offset', type=float, default=8.0)
    p.add_argument('--backend', choices=['cupy', 'numpy'], default='cupy')
    p.add_argument('--device', type=int, default=0, help='CUDA device index.')
    p.add_argument('--deduction', type=float, default=1.0, help='Final height-step deduction coefficient.')
    p.add_argument('--min-height-bin', type=float, default=0.0, help='Optional minimum height step in metres; 0=adaptive.')
    p.add_argument('--min-sun-z', type=float, default=0.03)
    p.add_argument('--min-sun-alt-deg', type=float, default=0.0)
    p.add_argument('--max-iterations', type=int, default=None, help='Optional height-sample cap; default computes all samples.')
    p.add_argument('--timing-dir', default=None)
    return p

def main(argv=None):
    p = build_parser()
    a = p.parse_args(argv)
    try:
        run_single_time_shadow(a.input, a.output, a.datetime, a.tz_offset,
            a.min_sun_alt_deg, a.min_sun_z, a.min_height_bin, a.max_iterations,
            a.timing_dir, a.deduction, a.backend, a.device)
    except (RuntimeError, ValueError, ImportError, OSError) as exc:
        p.exit(1, f'SHADE: {exc}\n')

if __name__ == '__main__':
    main()
