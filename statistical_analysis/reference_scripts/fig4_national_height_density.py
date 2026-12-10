# -*- coding: utf-8 -*-
"""
HeightIntensity_Variance_1km_fast.py

Generates two national 1 km bands:
  Band1: mean_height_all (m)   — area-weighted mean height within each 1 km pixel (non-building counted as 0; invalid pixels excluded)
  Band2: var_height_pos (m^2)  — variance of pixels with height > 0 within each 1 km pixel (non-building and invalid excluded)

Speed-up (compared with per-window reproject + sum accumulation):
- each source patch (usually a 0.5° tile) is converted once into a derived 3-band temporary raster (height, height^2, mask_pos)
- only the area covered by the patch on the 1 km grid (tens × tens of pixels) is average-resampled three times (one band warp per band)
- results are written directly to the final 1 km output (tiles assumed non-overlapping; existing values are not overwritten by default)

This avoids repeated warps over many windows within each patch.

Dependencies:
    pip install rasterio numpy pyproj tqdm

Definitions:
- input is a floor/height raster: value > 0 is a building (floors or height), value == 0 is non-building
- heights are converted to metres: height_m = value * FLOOR_HEIGHT_M
  (FLOOR_HEIGHT_M = 1.0 if the input is already in metres)

Output:
- a 2-band GeoTIFF on exactly the REF_TIF grid
"""

from __future__ import annotations

import os
import glob
import tempfile
import math
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds, transform as win_transform
from rasterio.warp import reproject, Resampling, transform_bounds
from pyproj import CRS
from tqdm import tqdm


# ==========================
# configuration
# ==========================
PATCH_DIR = os.path.join(os.environ.get('SHADE_DRIVE_H', os.environ.get('SHADE_DATA_ROOT', '.')), 'BACKUP/CBRA/masked_2018/2018')
PATCH_GLOB = "CBRA_NoS_*.tif"          # subdirectories are searched with rglob

REF_TIF = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Consume/1kmProduct_Yanetal/China_1km_Ele_201204_201912_WGS84_cache/China_1km_Ele_2018_annual_total_kWh.tif')
OUT_TIF = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/HeightIntensity/HeightMean_VarPos_1km.tif')

# input threshold: values > 0 count as height > 0
POS_THRESHOLD = 0

# floor height (m) when the input is the number of floors
FLOOR_HEIGHT_M = 3.0

# source nodata handling
SRC_NODATA_OVERRIDE = None   # true source nodata (e.g. 255/-9999) if known; None uses the value stored in the file
USE_MASK_BAND_IF_NO_NODATA = True  # read_masks(1) defines the valid area only when src.nodata=None
ZERO_IS_NODATA = False       # True if source nodata=0 denotes invalid (not non-building); usually False

# temporary files (an SSD path is faster)
TEMP_DIR = os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/HeightIntensity/Temps')   # None = system temporary directory
KEEP_TEMP = False

# write block size of derived temporary rasters (larger is faster but uses more cache)
DERIVE_BLOCK = 2048

# warp threads
GDAL_NUM_THREADS = "ALL_CPUS"
WARP_THREADS = 8

# output nodata
OUT_NODATA = -9999.0
# ==========================


def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def _tile_size(n: int, base: int = 256):
    if n < 16:
        return None
    x = min(base, n)
    x = (x // 16) * 16
    return max(16, x)


def make_out_profile(ref: rasterio.DatasetReader) -> dict:
    H, W = ref.height, ref.width
    bx = _tile_size(W, 256)
    by = _tile_size(H, 256)
    profile = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": 2,
        "dtype": "float32",
        "crs": ref.crs,
        "transform": ref.transform,
        "nodata": float(OUT_NODATA),
        "compress": "lzw",
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
    }
    if (bx is not None) and (by is not None):
        profile.update({"tiled": True, "blockxsize": int(bx), "blockysize": int(by)})
    else:
        profile.update({"tiled": False})
    return profile


def list_patches(patch_dir: str, pattern: str) -> List[Path]:
    patch_dir = Path(patch_dir)
    patches = sorted(patch_dir.rglob(pattern))
    if not patches:
        patches = sorted(Path(p) for p in glob.glob(str(patch_dir / pattern)))
    return patches


def intersect_bounds(a, b) -> Optional[Tuple[float, float, float, float]]:
    l1, b1, r1, t1 = a
    l2, b2, r2, t2 = b
    l = max(l1, l2)
    bb = max(b1, b2)
    r = min(r1, r2)
    t = min(t1, t2)
    if (r <= l) or (t <= bb):
        return None
    return (l, bb, r, t)


def dst_window_floor_ceil(bounds_ref, ref_transform, ref_w, ref_h) -> Optional[Window]:
    win_f = from_bounds(*bounds_ref, transform=ref_transform)
    c0 = int(np.floor(win_f.col_off))
    r0 = int(np.floor(win_f.row_off))
    c1 = int(np.ceil(win_f.col_off + win_f.width))
    r1 = int(np.ceil(win_f.row_off + win_f.height))

    c0 = max(0, min(ref_w, c0))
    c1 = max(0, min(ref_w, c1))
    r0 = max(0, min(ref_h, r0))
    r1 = max(0, min(ref_h, r1))

    if (c1 <= c0) or (r1 <= r0):
        return None
    return Window(c0, r0, c1 - c0, r1 - r0)


def iter_windows(width: int, height: int, tile: int):
    tile = int(max(1, tile))
    for r0 in range(0, height, tile):
        for c0 in range(0, width, tile):
            h = min(tile, height - r0)
            w = min(tile, width - c0)
            yield Window(c0, r0, w, h)


def build_derived_tmp(src: rasterio.DatasetReader, tmp_path: str) -> str:
    """
    Build a 3-band temporary raster on the source grid from a floors/height raster:
      band1: height_m (non-building = 0; invalid = nodata)
      band2: height_m^2 (non-building = 0; invalid = nodata)
      band3: mask_pos (height > 0 -> 1; non-building = 0; invalid = nodata)
    """
    # output profile (blockx/blocky not inherited)
    H, W = src.height, src.width
    bx = _tile_size(W, 256)
    by = _tile_size(H, 256)

    profile = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": 3,
        "dtype": "float32",
        "crs": src.crs,
        "transform": src.transform,
        "nodata": float(OUT_NODATA),
        "compress": "lzw",
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
    }
    if (bx is not None) and (by is not None):
        profile.update({"tiled": True, "blockxsize": int(bx), "blockysize": int(by)})
    else:
        profile.update({"tiled": False})

    src_nodata = SRC_NODATA_OVERRIDE if SRC_NODATA_OVERRIDE is not None else src.nodata

    with rasterio.open(tmp_path, "w", **profile) as dst:
        for w in iter_windows(W, H, DERIVE_BLOCK):
            arr = src.read(1, window=w)

            # validity: nodata first; otherwise the mask band when allowed
            if src_nodata is not None:
                if (src_nodata == 0) and (not ZERO_IS_NODATA):
                    valid = np.ones(arr.shape, dtype=bool)
                else:
                    valid = (arr != src_nodata)
            else:
                if USE_MASK_BAND_IF_NO_NODATA:
                    m = src.read_masks(1, window=w)
                    valid = (m != 0)
                else:
                    valid = np.ones(arr.shape, dtype=bool)

            # height in metres
            # non-building: 0; invalid: nodata
            height = np.zeros(arr.shape, dtype=np.float32)
            pos = valid & (arr > POS_THRESHOLD)
            if pos.any():
                height[pos] = (arr[pos].astype(np.float32) * np.float32(FLOOR_HEIGHT_M))

            # set invalid to nodata
            height[~valid] = np.float32(OUT_NODATA)

            # height^2 (invalid = nodata)
            height2 = np.zeros(arr.shape, dtype=np.float32)
            if pos.any():
                height2[pos] = height[pos] * height[pos]
            height2[~valid] = np.float32(OUT_NODATA)

            # mask_pos (invalid = nodata; positive = 1; non-building = 0)
            mpos = np.zeros(arr.shape, dtype=np.float32)
            if pos.any():
                mpos[pos] = 1.0
            mpos[~valid] = np.float32(OUT_NODATA)

            dst.write(height, 1, window=w)
            dst.write(height2, 2, window=w)
            dst.write(mpos, 3, window=w)

    return tmp_path


def main():
    patches = list_patches(PATCH_DIR, PATCH_GLOB)
    if not patches:
        raise FileNotFoundError(f"No patches found: {PATCH_DIR} / {PATCH_GLOB}")

    if TEMP_DIR is not None:
        ensure_dir(TEMP_DIR)

    with rasterio.Env(GDAL_NUM_THREADS=str(GDAL_NUM_THREADS)):
        with rasterio.open(REF_TIF) as ref:
            ref_crs = ref.crs
            ref_transform = ref.transform
            ref_bounds = (ref.bounds.left, ref.bounds.bottom, ref.bounds.right, ref.bounds.top)
            ref_h, ref_w = ref.height, ref.width

            out_profile = make_out_profile(ref)
            out_tmp = OUT_TIF + ".tmp"
            ensure_dir(str(Path(OUT_TIF).parent))

            # create output filled with nodata
            if os.path.exists(out_tmp):
                os.remove(out_tmp)
            if os.path.exists(OUT_TIF):
                os.remove(OUT_TIF)

            with rasterio.open(out_tmp, "w", **out_profile) as out_ds:
                # initialize to nodata
                nod = np.float32(OUT_NODATA)
                for _, w in out_ds.block_windows(1):
                    z = np.full((w.height, w.width), nod, dtype=np.float32)
                    out_ds.write(z, 1, window=w)
                    out_ds.write(z, 2, window=w)
                out_ds.set_band_description(1, "mean_height_all_m")
                out_ds.set_band_description(2, "var_height_pos_m2")

                hit = 0
                for fp in tqdm(patches, desc="Patches", ncols=110):
                    try:
                        with rasterio.open(fp) as src:
                            if src.crs is None:
                                continue

                            # patch bounds -> ref CRS
                            src_bounds = (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
                            if CRS.from_user_input(src.crs) != CRS.from_user_input(ref_crs):
                                pb = transform_bounds(src.crs, ref_crs, *src_bounds, densify_pts=0)
                            else:
                                pb = src_bounds

                            pb_int = intersect_bounds(pb, ref_bounds)
                            if pb_int is None:
                                continue

                            clip_win = dst_window_floor_ceil(pb_int, ref_transform, ref_w, ref_h)
                            if clip_win is None:
                                continue

                            # overlapping regions with existing (non-nodata) output values can be skipped
                            # tiles are assumed non-overlapping and processed directly; for overlapping tiles only nodata pixels would be covered
                            hit += 1

                            # derived temporary raster (3 bands)
                            tmp_base = os.path.join(TEMP_DIR or tempfile.gettempdir(), f"derive_{Path(fp).stem}")
                            tmp_path = tmp_base + ".tif"
                            if os.path.exists(tmp_path):
                                os.remove(tmp_path)

                            build_derived_tmp(src, tmp_path)

                        # warp after closing src (Windows file-handle limits)
                        with rasterio.open(tmp_path) as dsrc:
                            ch = int(clip_win.height)
                            cw = int(clip_win.width)

                            dst_t = win_transform(clip_win, ref_transform)

                            # target buffer
                            mean_h = np.full((ch, cw), np.float32(OUT_NODATA), dtype=np.float32)
                            mean_h2 = np.full((ch, cw), np.float32(OUT_NODATA), dtype=np.float32)
                            frac_pos = np.full((ch, cw), np.float32(OUT_NODATA), dtype=np.float32)

                            # band1: mean(height) over valid (including zeros)
                            reproject(
                                source=rasterio.band(dsrc, 1),
                                destination=mean_h,
                                src_transform=dsrc.transform, src_crs=dsrc.crs,
                                dst_transform=dst_t, dst_crs=ref_crs,
                                src_nodata=float(OUT_NODATA),
                                dst_nodata=float(OUT_NODATA),
                                resampling=Resampling.average,
                                num_threads=int(WARP_THREADS),
                            )
                            # band2: mean(height^2)
                            reproject(
                                source=rasterio.band(dsrc, 2),
                                destination=mean_h2,
                                src_transform=dsrc.transform, src_crs=dsrc.crs,
                                dst_transform=dst_t, dst_crs=ref_crs,
                                src_nodata=float(OUT_NODATA),
                                dst_nodata=float(OUT_NODATA),
                                resampling=Resampling.average,
                                num_threads=int(WARP_THREADS),
                            )
                            # band3: mean(mask_pos) = count_pos / count_valid
                            reproject(
                                source=rasterio.band(dsrc, 3),
                                destination=frac_pos,
                                src_transform=dsrc.transform, src_crs=dsrc.crs,
                                dst_transform=dst_t, dst_crs=ref_crs,
                                src_nodata=float(OUT_NODATA),
                                dst_nodata=float(OUT_NODATA),
                                resampling=Resampling.average,
                                num_threads=int(WARP_THREADS),
                            )

                            # variance over positive heights
                            var_pos = np.full((ch, cw), np.float32(OUT_NODATA), dtype=np.float32)

                            # valid: mean_h != nodata and frac_pos > 0
                            m_valid = (mean_h != np.float32(OUT_NODATA)) & (frac_pos > 0) & (frac_pos != np.float32(OUT_NODATA))
                            if np.any(m_valid):
                                # numerical safeguard
                                fpv = frac_pos[m_valid].astype(np.float32)
                                mh = mean_h[m_valid].astype(np.float32) / fpv
                                mh2 = mean_h2[m_valid].astype(np.float32) / fpv
                                v = mh2 - mh * mh
                                v = np.where(v < 0, 0.0, v).astype(np.float32)
                                var_pos[m_valid] = v

                            # to cover only nodata pixels of the output, enable the lines below:
                            # existing1 = out_ds.read(1, window=clip_win)
                            # existing2 = out_ds.read(2, window=clip_win)
                            # m1 = existing1 == np.float32(OUT_NODATA)
                            # m2 = existing2 == np.float32(OUT_NODATA)
                            # m = m1 & m2
                            # if np.any(m):
                            #     e1 = existing1; e2 = existing2
                            #     e1[m] = mean_h[m]; e2[m] = var_pos[m]
                            #     out_ds.write(e1, 1, window=clip_win)
                            #     out_ds.write(e2, 2, window=clip_win)
                            # else:
                            #     pass

                            # default: write directly (non-overlapping tiles)
                            out_ds.write(mean_h.astype(np.float32), 1, window=clip_win)
                            out_ds.write(var_pos.astype(np.float32), 2, window=clip_win)

                        if (not KEEP_TEMP) and os.path.exists(tmp_path):
                            try:
                                os.remove(tmp_path)
                            except Exception:
                                pass

                    except Exception:
                        # corrupt files or projection errors are skipped in national runs
                        continue

                print(f"[INFO] hit patches: {hit} / {len(patches)}")

            os.replace(out_tmp, OUT_TIF)
            print(f"[DONE] wrote: {OUT_TIF}")


if __name__ == "__main__":
    main()
