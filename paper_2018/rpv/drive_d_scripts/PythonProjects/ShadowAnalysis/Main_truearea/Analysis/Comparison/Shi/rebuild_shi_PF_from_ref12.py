# -*- coding: utf-8 -*-

import argparse
import math
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.transform import Affine
from pyproj import Transformer

NODATA_OUT = -9999.0


def clamp(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def compute_pf_from_lat(lat_deg, tilt_rule="lat_minus_10", fixed_tilt_deg=35.0):
    """
    Compute PF (= RFratio) per Ref.12 Eq.(3) using only latitude.

    Parameters
    ----------
    lat_deg : ndarray
        Latitude in degrees.
    tilt_rule : str
        One of:
        - "lat_minus_10": q = clamp(lat - 10, 0, 60)
        - "lat":         q = clamp(lat, 0, 60)
        - "fixed":       q = fixed_tilt_deg (everywhere)
        - "bands":       coarse bands used in the Nature Cities tilted-roof sensitivity (not main case)
    fixed_tilt_deg : float
        Used when tilt_rule == "fixed".

    Returns
    -------
    pf : ndarray
        PF in [0, 1] (float32).
    """
    lat = lat_deg.astype(np.float64)

    # --- Choose tilt angle q (deg) ---
    if tilt_rule == "lat_minus_10":
        q_deg = clamp(lat - 10.0, 0.0, 60.0)
    elif tilt_rule == "lat":
        q_deg = clamp(lat, 0.0, 60.0)
    elif tilt_rule == "fixed":
        q_deg = np.full_like(lat, float(fixed_tilt_deg), dtype=np.float64)
    elif tilt_rule == "bands":
        # From Nature Cities 2025 ESM tilted-roof sensitivity setup (latitude bands)
        # 40° for <25°N, 30° for 25–30°N, 25° for 30–35°N, 20° for 35–40°N, 15° for 40–45°N, 10° for >45°N
        q_deg = np.zeros_like(lat, dtype=np.float64)
        q_deg[lat < 25.0] = 40.0
        q_deg[(lat >= 25.0) & (lat < 30.0)] = 30.0
        q_deg[(lat >= 30.0) & (lat < 35.0)] = 25.0
        q_deg[(lat >= 35.0) & (lat < 40.0)] = 20.0
        q_deg[(lat >= 40.0) & (lat < 45.0)] = 15.0
        q_deg[lat >= 45.0] = 10.0
    else:
        raise ValueError(f"Unknown tilt_rule: {tilt_rule}")

    # --- Solar geometry at winter solstice, local solar time 9:00 or 15:00 ---
    # Declination at winter solstice (approx). Ref.12 uses "winter solstice"; does not give numeric value.
    # -23.44° is a common approximation.
    delta = math.radians(-23.44)

    # Hour angle at 9:00/15:00 local solar time: ±45° -> use magnitude 45°
    omega = math.radians(45.0)

    phi = np.deg2rad(lat)
    q = np.deg2rad(q_deg)

    # Solar altitude h
    sin_h = np.sin(phi) * math.sin(delta) + np.cos(phi) * math.cos(delta) * math.cos(omega)
    sin_h = clamp(sin_h, -1.0, 1.0)
    h = np.arcsin(sin_h)
    cos_h = np.cos(h)

    # Solar azimuth from SOUTH direction (gamma_s), via standard spherical relations.
    # We only need cos(gamma_s) for Eq.(2)-(3). Take abs() to make 9am/3pm symmetric.
    # sin(gamma_s) = cos(delta) * sin(omega) / cos(h)
    sin_gs = (math.cos(delta) * math.sin(omega)) / np.maximum(cos_h, 1e-6)
    sin_gs = clamp(sin_gs, -1.0, 1.0)
    # cos(gamma_s) = (sin(h)*sin(phi) - sin(delta)) / (cos(h)*cos(phi))
    cos_gs = (np.sin(h) * np.sin(phi) - math.sin(delta)) / np.maximum(cos_h * np.cos(phi), 1e-6)
    cos_gs = clamp(cos_gs, -1.0, 1.0)

    cos_a = np.abs(cos_gs)  # Eq.(3) uses cos(a_n); use symmetric magnitude

    tan_h = np.tan(h)
    tan_h = np.maximum(tan_h, 1e-6)

    # Ref.12 Eq.(3): RFratio = 1 / (cos(q) + sin(q) * cos(a_n) / tan(h_n))
    denom = np.cos(q) + np.sin(q) * cos_a / tan_h
    denom = np.maximum(denom, 1e-6)
    pf = 1.0 / denom

    # physical bounds
    pf = clamp(pf, 0.0, 1.0).astype(np.float32)
    return pf


def build_xy_for_window(transform: Affine, win: Window):
    """
    Build x/y coordinate arrays for a raster window (pixel centers), vectorized.

    Returns
    -------
    xs, ys : ndarray
        2D arrays with shape (win.height, win.width)
    """
    # pixel center indices
    rows = (np.arange(win.row_off, win.row_off + win.height, dtype=np.float64) + 0.5)
    cols = (np.arange(win.col_off, win.col_off + win.width, dtype=np.float64) + 0.5)

    # Affine:
    # x = c + col*a + row*b
    # y = f + col*d + row*e
    a, b, c, d, e, f = transform.a, transform.b, transform.c, transform.d, transform.e, transform.f

    # Broadcast
    xs = c + np.outer(np.ones_like(rows), cols) * a + np.outer(rows, np.ones_like(cols)) * b
    ys = f + np.outer(np.ones_like(rows), cols) * d + np.outer(rows, np.ones_like(cols)) * e
    return xs, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_tif", type=str,
                    default=r"__ROOT_DRIVE_K__\3.Analysis\PV_Potential\rebuild_ByShi\PV_original\National_1km_All_on_shi.tif",
                    help="Reference 1 km tif (grid/extent/CRS/nodata mask).")
    ap.add_argument("--out_pf_tif", type=str,
                    default=r"__ROOT_DRIVE_K__\3.Analysis\PV_Potential\rebuild_ByShi\PF\PF_ref12_latm10_1km.tif",
                    help="Output PF tif.")
    ap.add_argument("--out_withpf_tif", type=str,
                    default=r"__ROOT_DRIVE_K__\3.Analysis\PV_Potential\rebuild_ByShi\PV_xPF\National_1km_All_on_shi_withPF_from_ref12.tif",
                    help="Optional: output ref*PF tif.")
    ap.add_argument("--tilt_rule", type=str, default="lat_minus_10",
                    choices=["lat_minus_10", "lat", "fixed", "bands"],
                    help="Tilt angle rule for q.")
    ap.add_argument("--fixed_tilt_deg", type=float, default=35.0, help="Used when tilt_rule=fixed.")
    ap.add_argument("--block", type=int, default=1024, help="Block size (pixels) for window processing.")
    args = ap.parse_args()

    with rasterio.open(args.ref_tif) as src:
        ref = src.read(1)
        nodata_in = src.nodata
        profile_pf = src.profile.copy()
        profile_pf.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="deflate", predictor=3)

        # Transformer to lat/lon if needed
        is_geo = (src.crs is not None) and src.crs.is_geographic
        transformer = None
        if not is_geo:
            transformer = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)

        # Create outputs
        with rasterio.open(args.out_pf_tif, "w", **profile_pf) as dst_pf:
            dst_with = None
            if args.out_withpf_tif:
                profile_with = src.profile.copy()
                profile_with.update(dtype="float32", count=1, nodata=NODATA_OUT, compress="deflate", predictor=3)
                dst_with = rasterio.open(args.out_withpf_tif, "w", **profile_with)

            H, W = src.height, src.width
            bs = int(args.block)

            for r0 in range(0, H, bs):
                for c0 in range(0, W, bs):
                    hh = min(bs, H - r0)
                    ww = min(bs, W - c0)
                    win = Window(c0, r0, ww, hh)

                    arr = src.read(1, window=win).astype(np.float32)

                    # valid mask: if input nodata known, use it; else use finite
                    if nodata_in is not None:
                        m = arr != nodata_in
                    else:
                        m = np.isfinite(arr)

                    # coordinates -> latitude
                    xs, ys = build_xy_for_window(src.transform, win)
                    if is_geo:
                        lat = ys.astype(np.float32)
                    else:
                        lon, lat = transformer.transform(xs, ys)
                        lat = lat.astype(np.float32)

                    pf = np.full((hh, ww), NODATA_OUT, dtype=np.float32)
                    if np.any(m):
                        pf[m] = compute_pf_from_lat(lat[m], tilt_rule=args.tilt_rule,
                                                    fixed_tilt_deg=args.fixed_tilt_deg)

                    dst_pf.write(pf, 1, window=win)

                    if dst_with is not None:
                        out = np.full((hh, ww), NODATA_OUT, dtype=np.float32)
                        if np.any(m):
                            out[m] = (arr[m] * pf[m]).astype(np.float32)
                        dst_with.write(out, 1, window=win)

            if dst_with is not None:
                dst_with.close()

    print("[DONE] PF written to:", args.out_pf_tif)
    if args.out_withpf_tif:
        print("[DONE] ref*PF written to:", args.out_withpf_tif)


if __name__ == "__main__":
    main()
