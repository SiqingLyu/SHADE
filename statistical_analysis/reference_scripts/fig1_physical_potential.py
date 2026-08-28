# -*- coding: utf-8 -*-
"""
【物理潜力(Physical) · 1km 输出：theory / actual / type（月+年）】

本脚本由 “CFdeployedPV_1km_theory_actual_type_from0p05CF_bboxRoofTotal.py” 改造而来：
- 去掉 CF Map（容量因子）与“可部署比例/功率密度”等技术潜力假设
- 改为直接统计“辐射能量 × 屋顶面积”的物理量（kWh/pixel，或按你的辐射单位）

你要的输出（与原脚本结构一致）：
- 每个月一套：3 张 tif
    1) theory：使用 年度总屋顶面积 roof_total（不考虑阴影）
    2) actual：使用 旬代表日/逐小时 valid_area（考虑阴影后的有效屋顶面积，即排除阴影后的屋顶面积）
    3) type：  使用 旬代表日/逐小时 type_area（三类面积；输出 3 波段 tif）
- 全年一套：同上 3 张

核心公式（每小时，单位由你的辐射单位决定；若辐射已转为 kWh/m²，则输出为 kWh/pixel）：
  E_hour_theory = Rad_hour(kWh/m²) * RoofTotal(m²)
  E_hour_actual = Rad_hour(kWh/m²) * ValidArea(m²)
  E_hour_type   = Rad_hour(kWh/m²) * TypeArea(m²)

【非常重要：时间对齐口径（保持与原脚本一致）】
- 辐射文件名中的时间按 UTC 解析（YYYYMMDDHH）
- valid_area/type_area 的目录 month/rep_day 按 “北京时间(UTC+8) 的月/日” 选择旬代表日（05/15/25）
- valid_area/type_area 的文件名 HH 仍使用 UTC 小时（与辐射文件天然对应）

【旬度辐射数据的权重（可选，默认 AUTO）】
很多情况下你只有“旬代表日”的辐射（例如每月 3 天 × 24h ≈ 864 个小时文件）：
- 若这些辐射表示“代表日的每小时辐射”（而不是 10 天累计），想得到全年总量通常需要乘以该旬天数（10 或当月最后一旬的剩余天数）。
本脚本提供 TIME_WEIGHT_MODE：
- "auto"：自动判断是否像“旬代表日数据”（文件数量较少、日期数较少）并按旬天数加权
- "none"：不加权（适用于你已经有逐日逐小时辐射，或辐射文件已是旬累计）
- "dekad_days"：强制按旬天数加权

依赖：pip install rasterio numpy tqdm
"""

import os
import re
import glob
import calendar
from datetime import datetime, timedelta
from collections import OrderedDict
from typing import Optional, Tuple, List

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.windows import transform as win_transform
from rasterio.warp import reproject, Resampling
from tqdm import tqdm


# -----------------------------
# CONFIG
# -----------------------------
YEAR = 2018  # 这里指“北京时间(UTC+8) 年”

# 辐射栅格输入：要求文件名包含 YYYYMMDDHH（UTC）
# 你需要把它改成你的辐射数据目录（可以是任意分辨率/投影；会重采样到 1km）
RAD_DIR = r"H:\1.SourceData\SunRadiaton\stage2_results_CBRAROI"  # Hourly radiation source directory.
RAD_GLOB = r"**\*.tif"  # 递归搜 tif

# 1km 有效面积 / 类型面积（旬代表日目录结构；保持不变）
AREA_BASE_DIR_1KM = r"H:\2.Statistic\Shadows_fixed\ShadowResults_1km_truearea\ShadowMaskedSunRadiation_Both_v2_utc_EULUC\OverallArea"

# 年度屋顶总面积（1km）用于 theory（保持不变）
ROOF_TOTAL_TIF = r"H:\2.Statistic\Shadows_fixed\ShadowResults_1km_truearea\ShadowMaskedSunRadiation_Both_v2_utc_EULUC\OverallArea\Annual\2018_roof_area_total.tif"

# RAD -> 1km 的重采样方法："nearest"(更快) 或 "bilinear"(更平滑)
RAD_RESAMPLE_METHOD = "nearest"

# 如果你的辐射栅格不是 kWh/m²（每小时），可以用这个系数转换到 kWh/m²（每小时）
# 常见例子：
# - 若输入是 Wh/m²（每小时），RAD_TO_KWH_M2_SCALE = 0.001
# - 若输入是 W/m²（该小时平均功率密度），要得到 kWh/m²（每小时）：RAD_TO_KWH_M2_SCALE = 1/1000
RAD_TO_KWH_M2_SCALE = 0.001

# 旬度权重模式：auto / none / dekad_days
TIME_WEIGHT_MODE = "auto"

# 北京时间：UTC+8
UTC_OFFSET_HOURS = 8

# bbox padding（像元）
BBOX_PAD_PIXELS = 5

# valid/type 数据集 LRU 缓存
AREA_CACHE_MAX_OPEN = 32

# 输出目录（建议单独放一个）
OUT_DIR = r"H:\2.Statistic\Capacity\PV_PHYSICAL_from_Radiation_1km_bboxRoofTotal"

# 解析时间（必须能在文件名里找到 YYYYMMDDHH）
DT_REGEX = r"(\d{10})"
DT_FORMAT = "%Y%m%d%H"

# nodata（仅用于 RAD 重采样的 dst_nodata；最终输出 bbox 外为 0）
RAD_DST_NODATA = -9999.0

# GeoTIFF 创建参数（保持原脚本设置）
COMPRESS = "lzw"
PREDICTOR = 2
TILED = True
BLOCK_SIZE = 512
BIGTIFF = "YES"
SPARSE_OK = "YES"  # 关键：bbox 外不写块，文件稀疏且读出为 0


# -----------------------------
# UTILS
# -----------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def parse_dt_utc_from_filename(path: str) -> datetime:
    fn = os.path.basename(path)
    m = re.search(DT_REGEX, fn)
    if not m:
        raise ValueError(f"Cannot parse YYYYMMDDHH from filename: {fn}")
    return datetime.strptime(m.group(1), DT_FORMAT)


def utc_to_local(dt_utc: datetime) -> datetime:
    return dt_utc + timedelta(hours=UTC_OFFSET_HOURS)


def dekad_rep_day(day_local: int) -> int:
    """将本地日映射到旬代表日（05/15/25）。"""
    if day_local <= 10:
        return 5
    elif day_local <= 20:
        return 15
    else:
        return 25


def dekad_length_days(dt_local: datetime) -> int:
    """给定本地时间，返回该旬代表的天数（1-10/11-20/21-月底）。"""
    y, m, d = dt_local.year, dt_local.month, dt_local.day
    dim = calendar.monthrange(y, m)[1]
    if d <= 10:
        return 10
    elif d <= 20:
        return 10
    else:
        return max(1, dim - 20)


def valid_path_for_utc_dt(dt_utc: datetime) -> str:
    """
    目录：{month_local}/{rep_day_local}/{HH_utc}_valid_area.tif
    """
    dt_local = utc_to_local(dt_utc)
    month = dt_local.month
    rep = dekad_rep_day(dt_local.day)
    hh = dt_utc.hour
    return os.path.join(AREA_BASE_DIR_1KM, str(month), str(rep), f"{hh:02d}_valid_area.tif")


def type_path_for_utc_dt(dt_utc: datetime) -> str:
    dt_local = utc_to_local(dt_utc)
    month = dt_local.month
    rep = dekad_rep_day(dt_local.day)
    hh = dt_utc.hour
    return os.path.join(AREA_BASE_DIR_1KM, str(month), str(rep), f"{hh:02d}_type_area.tif")


def list_rad_files_for_local_year(rad_dir: str, year_local: int) -> List[str]:
    patt = os.path.join(rad_dir, RAD_GLOB)
    files = glob.glob(patt, recursive=True)
    files = [f for f in files if f.lower().endswith((".tif", ".tiff"))]

    ok = []
    for f in files:
        bn = os.path.basename(f)
        if not re.search(DT_REGEX, bn):
            continue
        dt_utc = parse_dt_utc_from_filename(f)
        dt_local = utc_to_local(dt_utc)
        if dt_local.year == year_local:
            ok.append(f)

    ok.sort(key=lambda p: parse_dt_utc_from_filename(p))
    return ok


def _resampling_enum(name: str) -> Resampling:
    name = (name or "").strip().lower()
    if name in ("nearest", "nn"):
        return Resampling.nearest
    if name in ("bilinear", "linear"):
        return Resampling.bilinear
    raise ValueError(f"Unsupported RAD_RESAMPLE_METHOD={name!r}. Use 'nearest' or 'bilinear'.")


class RasterLRUCache:
    """简单 LRU：缓存 rasterio dataset，避免频繁 open/close。"""
    def __init__(self, max_open: int = 32):
        self.max_open = int(max_open)
        self._cache = OrderedDict()

    def get(self, path: str) -> rasterio.DatasetReader:
        ds = self._cache.get(path)
        if ds is not None:
            self._cache.move_to_end(path)
            return ds

        ds = rasterio.open(path)
        self._cache[path] = ds
        self._cache.move_to_end(path)

        while len(self._cache) > self.max_open:
            old_path, old_ds = self._cache.popitem(last=False)
            try:
                old_ds.close()
            except Exception:
                pass

        return ds

    def close_all(self):
        for _, ds in self._cache.items():
            try:
                ds.close()
            except Exception:
                pass
        self._cache.clear()


def compute_nonzero_bbox(ds: rasterio.DatasetReader, pad: int = 0, thr: float = 0.0) -> Optional[Window]:
    """
    扫描 ds band1，返回非零(>thr)像元外接 bbox：Window(xoff,yoff,w,h)
    返回 None 表示全为 0。
    """
    H, W = ds.height, ds.width
    min_r, min_c = H, W
    max_r, max_c = -1, -1

    # 优先用 block_windows（tiled 会更快）
    for _, win in ds.block_windows(1):
        arr = ds.read(1, window=win, masked=False).astype(np.float32, copy=False)
        m = np.isfinite(arr) & (arr > thr)
        if not m.any():
            continue
        rr, cc = np.where(m)
        r0 = int(win.row_off + rr.min())
        r1 = int(win.row_off + rr.max())
        c0 = int(win.col_off + cc.min())
        c1 = int(win.col_off + cc.max())

        min_r = min(min_r, r0)
        max_r = max(max_r, r1)
        min_c = min(min_c, c0)
        max_c = max(max_c, c1)

    if max_r < 0:
        return None

    # pad + clamp
    min_r = max(0, min_r - pad)
    min_c = max(0, min_c - pad)
    max_r = min(H - 1, max_r + pad)
    max_c = min(W - 1, max_c + pad)

    return Window(min_c, min_r, max_c - min_c + 1, max_r - min_r + 1)


def read_roof_total_and_bbox(roof_tif: str, pad: int) -> Tuple[dict, Window, np.ndarray]:
    with rasterio.open(roof_tif) as ds:
        if ds.crs is None or ds.transform is None:
            raise ValueError("roof_total tif 缺少 CRS 或 transform，请先确保其地理参考正确。")
        bbox = compute_nonzero_bbox(ds, pad=pad, thr=0.0)
        if bbox is None:
            raise ValueError("roof_total 全为 0（未找到非零像元），无法计算 bbox。")
        arr = ds.read(1, window=bbox, masked=False).astype(np.float32, copy=False)
        arr[~np.isfinite(arr)] = 0.0
        arr[arr < 0] = 0.0
        profile = ds.profile.copy()
    return profile, bbox, arr


def reproject_rad_to_bbox(rad_ds: rasterio.DatasetReader,
                          dt_utc: datetime,
                          bbox: Window,
                          dst_profile: dict,
                          resampling: Resampling) -> np.ndarray:
    """
    将辐射栅格重采样到目标 bbox（1km）上，返回 (h,w) float32。

    band 选择规则（与原脚本一致）：
      - 若 rad_ds.count >= 24：使用 band=dt.hour+1
      - 否则 band=1
    """
    band = int(dt_utc.hour) + 1 if rad_ds.count >= 24 else 1

    h = int(bbox.height)
    w = int(bbox.width)

    dst = np.full((h, w), RAD_DST_NODATA, dtype=np.float32)

    dst_transform_win = win_transform(bbox, dst_profile["transform"])

    reproject(
        source=rasterio.band(rad_ds, band),
        destination=dst,
        src_transform=rad_ds.transform,
        src_crs=rad_ds.crs,
        src_nodata=rad_ds.nodata,
        dst_transform=dst_transform_win,
        dst_crs=dst_profile["crs"],
        dst_nodata=RAD_DST_NODATA,
        resampling=resampling,
    )

    valid = (dst != RAD_DST_NODATA) & np.isfinite(dst)
    if not np.any(valid):
        return np.zeros_like(dst, dtype=np.float32)

    dst = np.where(valid, dst, 0.0).astype(np.float32, copy=False)
    dst[dst < 0] = 0.0
    return dst


def make_out_profile(base_profile: dict, count: int) -> dict:
    prof = base_profile.copy()
    prof.update(
        driver="GTiff",
        dtype=rasterio.float32,
        count=count,
        nodata=None,  # bbox 外写 0，因此不使用 nodata；避免外部 0 被当成 nodata
        compress=COMPRESS,
        predictor=PREDICTOR,
        tiled=TILED,
        blockxsize=min(BLOCK_SIZE, int(base_profile["width"])),
        blockysize=min(BLOCK_SIZE, int(base_profile["height"])),
        BIGTIFF=BIGTIFF,
        SPARSE_OK=SPARSE_OK,
    )
    return prof


def write_full_tif_with_bbox(out_path: str,
                             out_profile: dict,
                             bbox: Window,
                             data_bbox: np.ndarray,
                             band_desc: Optional[List[str]] = None):
    """
    创建全幅 GeoTIFF，并把 data_bbox 写入 bbox window。
    data_bbox:
      - 2D: (h,w) -> count=1
      - 3D: (3,h,w) -> count=3
    """
    ensure_dir(os.path.dirname(out_path))
    with rasterio.open(out_path, "w", **out_profile) as dst:
        if out_profile["count"] == 1:
            dst.write(data_bbox.astype(np.float32, copy=False), 1, window=bbox)
            if band_desc:
                dst.set_band_description(1, str(band_desc[0]))
        else:
            dst.write(data_bbox.astype(np.float32, copy=False), window=bbox)
            if band_desc:
                for i, d in enumerate(band_desc, start=1):
                    if i <= out_profile["count"]:
                        dst.set_band_description(i, str(d))


def infer_time_weight_mode(files: List[str]) -> str:
    """
    自动判断是否像“旬代表日”辐射：
    - 若本地日期种类很少（<= 40）且文件总数也较少（<= 2000），则认为是旬度代表日，采用 dekad_days
    - 否则 none
    """
    if not files:
        return "none"

    # 统计本地日期种类（YYYYMMDD）
    dates = set()
    for f in files[:min(len(files), 5000)]:
        dt_utc = parse_dt_utc_from_filename(f)
        dt_local = utc_to_local(dt_utc)
        dates.add(dt_local.strftime("%Y%m%d"))
        if len(dates) > 60:
            break

    if (len(dates) <= 40) and (len(files) <= 2000):
        return "dekad_days"
    return "none"


# -----------------------------
# MAIN
# -----------------------------
def main():
    ensure_dir(OUT_DIR)

    if not os.path.exists(ROOF_TOTAL_TIF):
        raise FileNotFoundError(f"ROOF_TOTAL_TIF not found: {ROOF_TOTAL_TIF}")

    rad_files = list_rad_files_for_local_year(RAD_DIR, YEAR)
    if not rad_files:
        raise FileNotFoundError(f"No radiation files for local YEAR={YEAR} found under: {RAD_DIR}")

    resampling = _resampling_enum(RAD_RESAMPLE_METHOD)

    # template from roof_total
    base_profile, bbox, roof_total_bbox = read_roof_total_and_bbox(ROOF_TOTAL_TIF, pad=BBOX_PAD_PIXELS)
    base_profile["crs"] = base_profile.get("crs") or base_profile.get("crs_wkt")
    # rasterio profile 的 crs 通常已是 CRS object；这里保持兼容

    # output profiles
    prof_1 = make_out_profile(base_profile, count=1)
    prof_3 = make_out_profile(base_profile, count=3)

    # accumulators (bbox only)
    h, w = int(bbox.height), int(bbox.width)

    annual_theory = np.zeros((h, w), dtype=np.float32)
    annual_actual = np.zeros((h, w), dtype=np.float32)
    annual_type = np.zeros((3, h, w), dtype=np.float32)

    month_theory = np.zeros((h, w), dtype=np.float32)
    month_actual = np.zeros((h, w), dtype=np.float32)
    month_type = np.zeros((3, h, w), dtype=np.float32)

    current_month = None  # local month

    # area caches
    cache = RasterLRUCache(max_open=AREA_CACHE_MAX_OPEN)

    # stats
    miss_valid = 0
    miss_type = 0

    # decide time weight mode
    mode = (TIME_WEIGHT_MODE or "auto").strip().lower()
    if mode == "auto":
        mode = infer_time_weight_mode(rad_files)
    if mode not in ("none", "dekad_days"):
        raise ValueError(f"TIME_WEIGHT_MODE must be one of auto/none/dekad_days, got: {TIME_WEIGHT_MODE!r}")

    print(f"[INFO] TIME_WEIGHT_MODE resolved to: {mode!r}")
    print(f"[INFO] Radiation files count (local YEAR={YEAR}): {len(rad_files)}")
    print(f"[INFO] RAD_TO_KWH_M2_SCALE = {RAD_TO_KWH_M2_SCALE}")

    def time_weight(dt_utc: datetime) -> float:
        if mode == "dekad_days":
            dt_local = utc_to_local(dt_utc)
            return float(dekad_length_days(dt_local))
        return 1.0

    def flush_month(m: int):
        """写出当前 month 的 3 张 tif（theory/actual/type）。"""
        ym = f"{YEAR}{m:02d}"
        out_m_dir = os.path.join(OUT_DIR, "monthly", str(YEAR), f"{m:02d}")
        ensure_dir(out_m_dir)

        write_full_tif_with_bbox(
            os.path.join(out_m_dir, f"physical_rad_theory_{ym}.tif"),
            prof_1, bbox, month_theory,
            band_desc=[f"rad_x_roof_kWh_{ym}_theory"]
        )
        write_full_tif_with_bbox(
            os.path.join(out_m_dir, f"physical_rad_actual_{ym}.tif"),
            prof_1, bbox, month_actual,
            band_desc=[f"rad_x_unshaded_roof_kWh_{ym}_actual"]
        )
        write_full_tif_with_bbox(
            os.path.join(out_m_dir, f"physical_rad_type_{ym}.tif"),
            prof_3, bbox, month_type,
            band_desc=[
                f"rad_x_resroof_kWh_{ym}",
                f"rad_x_indroof_kWh_{ym}",
                f"rad_x_comroof_kWh_{ym}",
            ]
        )

        # reset
        month_theory.fill(0.0)
        month_actual.fill(0.0)
        month_type.fill(0.0)

    try:
        for rad_path in tqdm(rad_files, desc=f"Physical (Rad×Area) 1km {YEAR}"):
            dt_utc = parse_dt_utc_from_filename(rad_path)
            dt_local = utc_to_local(dt_utc)

            # month switch (local month)
            if current_month is None:
                current_month = dt_local.month
            if dt_local.month != current_month:
                flush_month(current_month)
                current_month = dt_local.month

            # --- Radiation (warp to bbox) ---
            with rasterio.open(rad_path) as rad_ds:
                if rad_ds.crs is None or rad_ds.transform is None:
                    raise ValueError(f"Radiation tif 缺少 CRS 或 transform: {rad_path}")
                rad_bbox = reproject_rad_to_bbox(rad_ds, dt_utc, bbox, base_profile, resampling=resampling)

            # unit / time scaling
            wgt = time_weight(dt_utc)
            rad_bbox = rad_bbox * float(RAD_TO_KWH_M2_SCALE) * float(wgt)

            # --- theory (no shadow) ---
            e_th = rad_bbox * roof_total_bbox
            month_theory += e_th
            annual_theory += e_th

            # --- actual (shadow-removed roof area) ---
            vp = valid_path_for_utc_dt(dt_utc)
            if not os.path.exists(vp):
                miss_valid += 1
                # 没有 valid_area，则 actual/type 都跳过这一小时
                continue
            vds = cache.get(vp)
            v_area = vds.read(1, window=bbox, masked=False).astype(np.float32, copy=False)
            v_area[~np.isfinite(v_area)] = 0.0
            v_area[v_area < 0] = 0.0

            e_act = rad_bbox * v_area
            month_actual += e_act
            annual_actual += e_act

            # --- type (3 bands) ---
            tp = type_path_for_utc_dt(dt_utc)
            if not os.path.exists(tp):
                miss_type += 1
                continue
            tds = cache.get(tp)
            if tds.count < 3:
                raise ValueError(f"type_area bands<3: {tp} bands={tds.count}")
            t_area = tds.read([1, 2, 3], window=bbox, masked=False).astype(np.float32, copy=False)  # (3,h,w)
            t_area[~np.isfinite(t_area)] = 0.0
            t_area[t_area < 0] = 0.0

            e_type = t_area * rad_bbox[np.newaxis, :, :]
            month_type += e_type
            annual_type += e_type

        # flush last month
        if current_month is not None:
            flush_month(current_month)

        # write annual outputs
        out_y_dir = os.path.join(OUT_DIR, "annual")
        ensure_dir(out_y_dir)

        write_full_tif_with_bbox(
            os.path.join(out_y_dir, f"physical_rad_theory_{YEAR}.tif"),
            prof_1, bbox, annual_theory,
            band_desc=[f"rad_x_roof_kWh_{YEAR}_theory"]
        )
        write_full_tif_with_bbox(
            os.path.join(out_y_dir, f"physical_rad_actual_{YEAR}.tif"),
            prof_1, bbox, annual_actual,
            band_desc=[f"rad_x_unshaded_roof_kWh_{YEAR}_actual"]
        )
        write_full_tif_with_bbox(
            os.path.join(out_y_dir, f"physical_rad_type_{YEAR}.tif"),
            prof_3, bbox, annual_type,
            band_desc=[
                f"rad_x_resroof_kWh_{YEAR}",
                f"rad_x_indroof_kWh_{YEAR}",
                f"rad_x_comroof_kWh_{YEAR}",
            ]
        )

        print("\n[DONE] Physical (Radiation×Area) outputs written.")
        print(f"  OUT_DIR: {OUT_DIR}")
        print(f"  Missing valid_area hours: {miss_valid}")
        print(f"  Missing type_area  hours: {miss_type}")

    finally:
        cache.close_all()


if __name__ == "__main__":
    main()
