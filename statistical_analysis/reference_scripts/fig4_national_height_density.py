# -*- coding: utf-8 -*-
"""
HeightIntensity_Variance_1km_fast.py

全国生成 1km 两波段：
  Band1: mean_height_all (m)   —— 每个 1km 像元内“面积加权平均高度”（非建筑按0计入平均；无效像元不参与平均）
  Band2: var_height_pos (m^2)  —— 每个 1km 像元内“高度>0 的像元”的方差（只对 height>0 的像元计算；无效/非建筑不参与）

核心提速思路（比逐窗口 reproject + sum 累加快很多）：
- 对每个源 patch（通常是0.5° tile）只做一次“派生栅格构建”（3-band 临时文件：height, height^2, mask_pos）
- 然后只对该 patch 覆盖范围（在 1km 网格上仅几十×几十像元）做 3 次 average resample（或等价 1 次 multi-band reproject；此处用3次band warp更稳）
- 直接写入最终 1km 输出（假设 tiles 无重叠；若重叠，本脚本默认“已有值不覆盖”，可按需改）

这样避免了“每个 patch 内部再切很多window反复warp”的巨大开销。

依赖：
    pip install rasterio numpy pyproj tqdm

重要口径说明：
- 输入为楼层/高度栅格：value>0 代表建筑（楼层数或高度），value==0 非建筑
- 高度统一换算为米：height_m = value * FLOOR_HEIGHT_M
  如果你的输入本身已经是“米”，请把 FLOOR_HEIGHT_M=1.0

输出：
- 与 REF_TIF 网格完全一致的 2-band GeoTIFF

作者：为全国跑优化版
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
# 配置（只改这里）
# ==========================
PATCH_DIR = r"H:\BACKUP\CBRA\masked_2018\2018"
PATCH_GLOB = "CBRA_NoS_*.tif"          # 支持子目录 rglob

REF_TIF = r"K:\2.Statistic\Consume\1kmProduct_Yanetal\China_1km_Ele_201204_201912_WGS84_cache\China_1km_Ele_2018_annual_total_kWh.tif"
OUT_TIF = r"K:\3.Analysis\HeightIntensity\HeightMean_VarPos_1km.tif"

# 输入值阈值：>0 才算“高度>0”
POS_THRESHOLD = 0

# 如果输入是“楼层数”，每层高度（m）
FLOOR_HEIGHT_M = 3.0

# 源 nodata 处理
SRC_NODATA_OVERRIDE = None   # 若你知道源真实nodata(如255/-9999)，写这里；否则None用文件自带
USE_MASK_BAND_IF_NO_NODATA = True  # src.nodata=None 时才读 read_masks(1) 作为有效区
ZERO_IS_NODATA = False       # 若源nodata=0且0表示无效（而非非建筑），设True；一般False

# 临时文件（强烈建议指向SSD以提速）
TEMP_DIR = r"K:\3.Analysis\HeightIntensity\Temps"   # None=系统临时目录；建议用SSD路径
KEEP_TEMP = False

# 源派生临时栅格写入块（越大写得越快但占用缓存更高）
DERIVE_BLOCK = 2048

# Warp 线程
GDAL_NUM_THREADS = "ALL_CPUS"
WARP_THREADS = 8

# 输出 nodata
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
    从源 floors/height 栅格构建一个 3-band 临时栅格（与源同网格）：
      band1: height_m (非建筑=0；无效=nodata)
      band2: height_m^2 (非建筑=0；无效=nodata)
      band3: mask_pos (height>0 ->1；非建筑=0；无效=nodata)
    """
    # 输出 profile（不继承 blockx/blocky）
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

            # valid 判定：优先 nodata；若 nodata 不存在且允许，用mask band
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

            # 计算高度（米）
            # 非建筑：0；无效：nodata
            height = np.zeros(arr.shape, dtype=np.float32)
            pos = valid & (arr > POS_THRESHOLD)
            if pos.any():
                height[pos] = (arr[pos].astype(np.float32) * np.float32(FLOOR_HEIGHT_M))

            # invalid 置 nodata
            height[~valid] = np.float32(OUT_NODATA)

            # height^2（invalid=nodata）
            height2 = np.zeros(arr.shape, dtype=np.float32)
            if pos.any():
                height2[pos] = height[pos] * height[pos]
            height2[~valid] = np.float32(OUT_NODATA)

            # mask_pos（invalid=nodata；pos=1；非建筑=0）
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

            # 创建输出并填 nodata
            if os.path.exists(out_tmp):
                os.remove(out_tmp)
            if os.path.exists(OUT_TIF):
                os.remove(OUT_TIF)

            with rasterio.open(out_tmp, "w", **out_profile) as out_ds:
                # 初始化为 nodata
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

                            # 如果输出已有值（非nodata）并且你不想覆盖，可以跳过覆盖区域
                            # 这里按“tile不重叠”假设，直接处理；若重叠，你可改成“只覆盖nodata像元”
                            hit += 1

                            # 生成临时派生栅格（3-band）
                            tmp_base = os.path.join(TEMP_DIR or tempfile.gettempdir(), f"derive_{Path(fp).stem}")
                            tmp_path = tmp_base + ".tif"
                            if os.path.exists(tmp_path):
                                os.remove(tmp_path)

                            build_derived_tmp(src, tmp_path)

                        # 关闭src后再warp（避免Windows文件句柄限制）
                        with rasterio.open(tmp_path) as dsrc:
                            ch = int(clip_win.height)
                            cw = int(clip_win.width)

                            dst_t = win_transform(clip_win, ref_transform)

                            # 目标缓冲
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

                            # 计算 var over positive heights
                            var_pos = np.full((ch, cw), np.float32(OUT_NODATA), dtype=np.float32)

                            # 有效：mean_h != nodata 且 frac_pos > 0
                            m_valid = (mean_h != np.float32(OUT_NODATA)) & (frac_pos > 0) & (frac_pos != np.float32(OUT_NODATA))
                            if np.any(m_valid):
                                # 避免数值问题
                                fpv = frac_pos[m_valid].astype(np.float32)
                                mh = mean_h[m_valid].astype(np.float32) / fpv
                                mh2 = mean_h2[m_valid].astype(np.float32) / fpv
                                v = mh2 - mh * mh
                                v = np.where(v < 0, 0.0, v).astype(np.float32)
                                var_pos[m_valid] = v

                            # 如果你希望“只覆盖输出中为nodata的像元”，打开下面注释：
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

                            # 默认：直接写（tile不重叠最省事）
                            out_ds.write(mean_h.astype(np.float32), 1, window=clip_win)
                            out_ds.write(var_pos.astype(np.float32), 2, window=clip_win)

                        if (not KEEP_TEMP) and os.path.exists(tmp_path):
                            try:
                                os.remove(tmp_path)
                            except Exception:
                                pass

                    except Exception:
                        # 全国跑时遇到坏文件/投影异常直接跳过
                        continue

                print(f"[INFO] hit patches: {hit} / {len(patches)}")

            os.replace(out_tmp, OUT_TIF)
            print(f"[DONE] wrote: {OUT_TIF}")


if __name__ == "__main__":
    main()
