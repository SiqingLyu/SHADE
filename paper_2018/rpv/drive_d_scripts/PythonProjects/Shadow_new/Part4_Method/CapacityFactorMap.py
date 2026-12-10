# -*- coding: utf-8 -*-
"""
GHI (hourly GeoTIFF, W/m2) -> hourly PV Capacity Factor (CF) maps using pvlib
+ ERA5 2m temperature (NetCDF, var=t2m) as ambient temperature input.

Fixes included:
1) Only read *.tif/*.tiff (skip *.tif.xml, *.aux.xml etc.)
2) spa_python time length must match lat/lon length when lat/lon are arrays
3) Perez transpose requires dni_extra + airmass
4) pvlib temperature API compatibility: pvwatts_cell may not exist -> use fuentes/pvsyst/sapm fallback

Dependencies:
  pip install pvlib rasterio numpy pandas tqdm xarray netcdf4
"""

import os
import re
import glob
import warnings
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

import pvlib
import xarray as xr


# -----------------------------
# 1) USER CONFIG
# -----------------------------
GHI_DIR = r"__ROOT_DRIVE_K__\1.SourceData\SunRadiaton\stage2_results_CBRAROI"
OUT_DIR = r"__ROOT_DRIVE_K__\2.Statistic\Capacity\CF_maps"

TEMP_NC_DIR = r"__ROOT_DRIVE_K__\2.Statistic\Capacity\temp2m"
TEMP_VAR_NAME = "t2m"  # Kelvin

DT_REGEX = r"(\d{10})"
DT_FORMAT = "%Y%m%d%H"

TIMEZONE = "UTC"
USE_MID_HOUR = False

GHI_UNIT = "Wm2"  # "Wm2" or "Jm2" (J/m2 per hour)
OUT_NODATA = -9999.0

DECOMP_MODEL = "erbs"
TRANSPOSE_MODEL = "perez"

TILT_MODE = "lat"     # "lat" or "const"
TILT_CONST_DEG = 30.0
AZIMUTH_DEG = 180.0

# PVWatts-ish parameters (generic)
P_RATED_W = 1000.0
GAMMA_PDC = -0.003
PVWATTS_LOSSES = 0.14

# If using Fuentes (PVWatts temperature model), PVWatts assumes:
# INOCT=45C for rack-mount, 49C for roof-mount restricted airflow. :contentReference[oaicite:1]{index=1}
# 49 is used for rooftop PV.
FUENTES_NOCT_INSTALLED_C = 49.0

TEMP_CONST_C = 20.0
WIND_CONST_MS = 1.0

BLOCK_SIZE = 512


# -----------------------------
# 2) HELPERS
# -----------------------------
def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def list_ghi_files(ghi_dir: str):
    files = []
    for ext in ("*.tif", "*.tiff", "*.TIF", "*.TIFF"):
        files.extend(glob.glob(os.path.join(ghi_dir, ext)))
    files = sorted(set(files))
    files = [f for f in files if f.lower().endswith((".tif", ".tiff"))]
    return files


def parse_datetime_from_name(path: str) -> datetime:
    fn = os.path.basename(path)
    m = re.search(DT_REGEX, fn)
    if not m:
        raise ValueError(f"Cannot parse datetime from filename: {fn} using regex {DT_REGEX}")
    dt = datetime.strptime(m.group(1), DT_FORMAT)
    if USE_MID_HOUR:
        dt = dt + timedelta(minutes=30)
    return dt


def ghi_to_wm2(arr: np.ndarray, unit: str) -> np.ndarray:
    u = unit.lower()
    if u == "wm2":
        return arr
    if u == "jm2":
        return arr / 3600.0
    raise ValueError(f"Unknown GHI_UNIT={unit}")


def xy_1d_for_window(transform, window: Window):
    rows = np.arange(window.row_off, window.row_off + window.height)
    cols = np.arange(window.col_off, window.col_off + window.width)

    a = transform.a
    e = transform.e
    c = transform.c
    f = transform.f

    lon_1d = c + (cols + 0.5) * a
    lat_1d = f + (rows + 0.5) * e  # e negative for north-up
    return lon_1d.astype(np.float64), lat_1d.astype(np.float64)


# -----------------------------
# 3) ERA5 t2m provider
# -----------------------------
class ERA5T2MProvider:
    def __init__(self, nc_dir: str, var_name: str):
        self.var = None
        self.time_name = None
        self.lat_name = None
        self.lon_name = None
        self.lon_in_0_360 = False

        if not (nc_dir and os.path.isdir(nc_dir)):
            return

        nc_files = sorted(glob.glob(os.path.join(nc_dir, "*.nc")))
        if not nc_files:
            return

        ds = xr.open_mfdataset(
            nc_files,
            combine="by_coords",
            parallel=False,
            engine="netcdf4",
        )

        if var_name not in ds:
            raise KeyError(f"Variable '{var_name}' not found in NetCDFs under {nc_dir}")

        var = ds[var_name]
        coords = set(list(var.coords) + list(var.dims))

        self.time_name = "time" if "time" in coords else None
        self.lat_name = "latitude" if "latitude" in coords else ("lat" if "lat" in coords else None)
        self.lon_name = "longitude" if "longitude" in coords else ("lon" if "lon" in coords else None)

        if self.time_name is None or self.lat_name is None or self.lon_name is None:
            raise ValueError(f"Cannot detect coord names. coords={list(var.coords)} dims={list(var.dims)}")

        lat_vals = var[self.lat_name].values
        if lat_vals[0] > lat_vals[-1]:
            var = var.sortby(self.lat_name)

        lon_vals = var[self.lon_name].values
        self.lon_in_0_360 = (np.nanmin(lon_vals) >= 0) and (np.nanmax(lon_vals) > 180)

        self.var = var

    def available(self) -> bool:
        return self.var is not None

    def get_temp_window_c(self, dt: datetime, lon_1d: np.ndarray, lat_1d: np.ndarray) -> Optional[np.ndarray]:
        if not self.available():
            return None

        t = np.datetime64(dt)
        try:
            slice_da = self.var.sel({self.time_name: t}, method="nearest")
        except Exception as e:
            warnings.warn(f"[WARN] ERA5 time selection failed for {dt}: {e}")
            return None

        lon_q = lon_1d.copy()
        if self.lon_in_0_360:
            lon_q = np.mod(lon_q, 360.0)

        try:
            out = slice_da.interp(
                {
                    self.lon_name: xr.DataArray(lon_q, dims="x"),
                    self.lat_name: xr.DataArray(lat_1d, dims="y"),
                },
                method="linear",
                kwargs={"fill_value": None},
            )
            temp_k = out.values.astype(np.float32)
        except Exception as e:
            warnings.warn(f"[WARN] ERA5 interp failed for {dt}: {e}")
            return None

        temp_c = temp_k - 273.15
        temp_c = np.where(np.isfinite(temp_c), temp_c, TEMP_CONST_C).astype(np.float32)
        return temp_c


# -----------------------------
# 4) pvlib compatibility helpers
# -----------------------------
def pvwatts_dc_safe(poa_global: np.ndarray, temp_cell: np.ndarray) -> np.ndarray:
    try:
        return pvlib.pvsystem.pvwatts_dc(
            g_poa_effective=poa_global,
            pdc0=float(P_RATED_W),
            gamma_pdc=float(GAMMA_PDC),
            temp_cell=temp_cell,
        )
    except TypeError:
        return pvlib.pvsystem.pvwatts_dc(
            g_poa=poa_global,
            pdc0=float(P_RATED_W),
            gamma_pdc=float(GAMMA_PDC),
            temp_cell=temp_cell,
        )


def get_cell_temperature(
    poa_global: np.ndarray,
    temp_air: np.ndarray,
    wind_speed: np.ndarray,
    surface_tilt: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Return cell temperature [C] with robust fallback across pvlib versions.

    Priority:
      1) temperature.pvwatts_cell (if exists)
      2) temperature.fuentes (PVWatts uses Fuentes) :contentReference[oaicite:2]{index=2}
      3) temperature.pvsyst_cell
      4) temperature.sapm_cell (with default/open_rack params if available)
      5) fallback: temp_air
    """
    # 1) pvwatts_cell (newer pvlib)
    if hasattr(pvlib.temperature, "pvwatts_cell"):
        try:
            return pvlib.temperature.pvwatts_cell(
                poa_global=poa_global, temp_air=temp_air, wind_speed=wind_speed
            )
        except Exception:
            pass

    # 2) Fuentes (PVWatts temperature model)
    if hasattr(pvlib.temperature, "fuentes"):
        try:
            # Fuentes has scalar/array surface_tilt; if not provided, it defaults to 30 deg
            if surface_tilt is None:
                tcell = pvlib.temperature.fuentes(
                    poa_global, temp_air, wind_speed, noct_installed=float(FUENTES_NOCT_INSTALLED_C)
                )
            else:
                tcell = pvlib.temperature.fuentes(
                    poa_global, temp_air, wind_speed,
                    noct_installed=float(FUENTES_NOCT_INSTALLED_C),
                    surface_tilt=surface_tilt
                )
            tcell = np.asarray(tcell, dtype=np.float64)
            # pvlib notes slight night differences; enforce tcell=temp_air when poa=0 for stability
            return np.where(poa_global <= 0, temp_air, tcell)
        except Exception:
            pass

    # 3) PVsyst empirical model
    if hasattr(pvlib.temperature, "pvsyst_cell"):
        try:
            tcell = pvlib.temperature.pvsyst_cell(poa_global=poa_global, temp_air=temp_air, wind_speed=wind_speed)
            tcell = np.asarray(tcell, dtype=np.float64)
            return np.where(poa_global <= 0, temp_air, tcell)
        except Exception:
            pass

    # 4) SAPM cell temperature model
    if hasattr(pvlib.temperature, "sapm_cell"):
        try:
            # try to pull default parameters if available
            if hasattr(pvlib.temperature, "TEMPERATURE_MODEL_PARAMETERS"):
                params = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS.get("sapm", {}).get(
                    "open_rack_glass_glass", None
                )
            else:
                params = None

            if params is not None:
                tcell = pvlib.temperature.sapm_cell(
                    poa_global=poa_global,
                    temp_air=temp_air,
                    wind_speed=wind_speed,
                    a=params["a"],
                    b=params["b"],
                    deltaT=params["deltaT"],
                )
            else:
                # generic open rack defaults (common in pvlib examples)
                tcell = pvlib.temperature.sapm_cell(
                    poa_global=poa_global,
                    temp_air=temp_air,
                    wind_speed=wind_speed,
                    a=-3.56,
                    b=-0.0750,
                    deltaT=3.0,
                )
            tcell = np.asarray(tcell, dtype=np.float64)
            return np.where(poa_global <= 0, temp_air, tcell)
        except Exception:
            pass

    # final fallback
    return temp_air


# -----------------------------
# 5) Core compute (window)
# -----------------------------
def compute_cf_window(
    ghi_win: np.ndarray,
    lon2d: np.ndarray,
    lat2d: np.ndarray,
    dt: datetime,
    ghi_nodata=None,
    temp_win_c: Optional[np.ndarray] = None,
) -> np.ndarray:
    valid = np.isfinite(ghi_win)
    if ghi_nodata is not None and (not np.isnan(ghi_nodata)):
        valid &= (ghi_win != ghi_nodata)

    ghi_win = ghi_to_wm2(ghi_win.astype(np.float64), GHI_UNIT)
    valid &= (ghi_win > 0)

    out = np.full(ghi_win.shape, OUT_NODATA, dtype=np.float32)

    if not np.any(valid):
        out[np.isfinite(ghi_win)] = 0.0
        return out

    ghi_v = ghi_win[valid]
    lat_v = lat2d[valid]
    lon_v = lon2d[valid]

    if TILT_MODE.lower() == "lat":
        tilt_v = np.clip(np.abs(lat_v), 0.0, 60.0)
    else:
        tilt_v = np.full_like(lat_v, float(TILT_CONST_DEG), dtype=np.float64)
    az_v = np.full_like(lat_v, float(AZIMUTH_DEG), dtype=np.float64)

    N = lat_v.size
    base_ts = pd.Timestamp(dt).tz_localize(TIMEZONE)
    times = pd.DatetimeIndex(np.repeat(base_ts.value, N), tz=TIMEZONE)

    solpos = pvlib.solarposition.spa_python(time=times, latitude=lat_v, longitude=lon_v)
    zenith = solpos["zenith"].to_numpy(dtype=np.float64)
    sol_az = solpos["azimuth"].to_numpy(dtype=np.float64)

    sun_up = zenith < 90.0
    if not np.any(sun_up):
        out[valid] = 0.0
        return out

    doy = dt.timetuple().tm_yday

    dni = np.zeros_like(ghi_v, dtype=np.float64)
    dhi = np.zeros_like(ghi_v, dtype=np.float64)

    ghi_s = ghi_v[sun_up]
    zen_s = zenith[sun_up]

    if DECOMP_MODEL.lower() == "erbs":
        comp = pvlib.irradiance.erbs(ghi_s, zen_s, doy)
        dni_s = np.asarray(comp["dni"], dtype=np.float64)
        dhi_s = np.asarray(comp["dhi"], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported DECOMP_MODEL={DECOMP_MODEL}")

    dni_s = np.clip(np.nan_to_num(dni_s, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    dhi_s = np.clip(np.nan_to_num(dhi_s, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)

    dni[sun_up] = dni_s
    dhi[sun_up] = dhi_s

    # POA transpose (Perez needs dni_extra+airmass)
    poa_global = np.zeros_like(ghi_v, dtype=np.float64)

    idx = sun_up
    if np.any(idx):
        airmass_rel = pvlib.atmosphere.get_relative_airmass(zenith[idx])
        dni_extra = float(pvlib.irradiance.get_extra_radiation(base_ts))

        poa = pvlib.irradiance.get_total_irradiance(
            surface_tilt=tilt_v[idx],
            surface_azimuth=az_v[idx],
            solar_zenith=zenith[idx],
            solar_azimuth=sol_az[idx],
            dni=dni[idx],
            ghi=ghi_v[idx],
            dhi=dhi[idx],
            dni_extra=dni_extra,
            airmass=airmass_rel,
            model=TRANSPOSE_MODEL,
        )
        poa_sub = np.asarray(poa["poa_global"], dtype=np.float64)
        poa_sub = np.clip(np.nan_to_num(poa_sub, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
        poa_global[idx] = poa_sub

    poa_global = np.clip(np.nan_to_num(poa_global, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)

    # ambient temperature for valid pixels
    if temp_win_c is None:
        temp_air = np.full_like(poa_global, float(TEMP_CONST_C), dtype=np.float64)
    else:
        temp_air = temp_win_c[valid].astype(np.float64)
        temp_air = np.nan_to_num(temp_air, nan=float(TEMP_CONST_C))

    wind = np.full_like(poa_global, float(WIND_CONST_MS), dtype=np.float64)

    # ---- cell temperature (robust across pvlib versions) ----
    temp_cell = get_cell_temperature(
        poa_global=poa_global,
        temp_air=temp_air,
        wind_speed=wind,
        surface_tilt=tilt_v,  # for Fuentes if available
    )

    pdc = pvwatts_dc_safe(poa_global, temp_cell)
    pac = pvlib.inverter.pvwatts(pdc, pdc0=float(P_RATED_W))
    pac = pac * (1.0 - float(PVWATTS_LOSSES))

    cf = pac / float(P_RATED_W)
    cf = np.clip(np.nan_to_num(cf, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)

    out[valid] = cf.astype(np.float32)
    out[np.isfinite(ghi_win) & (~valid)] = 0.0
    return out


# -----------------------------
# 6) File processing
# -----------------------------
def process_one_file(ghi_path: str, t2m_provider: Optional[ERA5T2MProvider]) -> str:
    dt = parse_datetime_from_name(ghi_path)
    base = os.path.basename(ghi_path)
    if base != "2018010509.tif":
        print("SKIP",base)
        return
    out_name = re.sub(r"\.tif(f)?$", "", base, flags=re.IGNORECASE) + "_CF.tif"
    out_path = os.path.join(OUT_DIR, out_name)

    with rasterio.open(ghi_path) as ds:
        profile = ds.profile.copy()
        profile.update(
            dtype=rasterio.float32,
            count=1,
            nodata=OUT_NODATA,
            compress="deflate",
            predictor=2,
            tiled=True,
            blockxsize=min(BLOCK_SIZE, ds.width),
            blockysize=min(BLOCK_SIZE, ds.height),
        )

        ghi_nodata = ds.nodata
        transform = ds.transform

        with rasterio.open(out_path, "w", **profile) as out_ds:
            for row_off in range(0, ds.height, BLOCK_SIZE):
                h = min(BLOCK_SIZE, ds.height - row_off)
                for col_off in range(0, ds.width, BLOCK_SIZE):
                    w = min(BLOCK_SIZE, ds.width - col_off)
                    win = Window(col_off, row_off, w, h)

                    ghi_win = ds.read(1, window=win, masked=False)

                    lon_1d, lat_1d = xy_1d_for_window(transform, win)
                    lon2d, lat2d = np.meshgrid(lon_1d, lat_1d)

                    temp_win_c = None
                    if t2m_provider is not None and t2m_provider.available():
                        temp_win_c = t2m_provider.get_temp_window_c(dt, lon_1d, lat_1d)

                    cf_win = compute_cf_window(
                        ghi_win=ghi_win,
                        lon2d=lon2d,
                        lat2d=lat2d,
                        dt=dt,
                        ghi_nodata=ghi_nodata,
                        temp_win_c=temp_win_c,
                    )
                    out_ds.write(cf_win, 1, window=win)

    return out_path


def main():
    ensure_dir(OUT_DIR)

    ghi_files = list_ghi_files(GHI_DIR)
    if not ghi_files:
        raise FileNotFoundError(f"No tif/tiff files found in {GHI_DIR}")

    t2m_provider = None
    try:
        t2m_provider = ERA5T2MProvider(TEMP_NC_DIR, TEMP_VAR_NAME)
        print(f"[INFO] ERA5 t2m provider: {'READY' if t2m_provider.available() else 'NOT FOUND (use constant temp)'}")
    except Exception as e:
        print(f"[WARN] ERA5 t2m provider init failed -> fallback to constant temp. Reason: {e}")
        t2m_provider = None

    print(f"[INFO] pvlib version: {getattr(pvlib, '__version__', 'unknown')}")
    print(f"[INFO] Found {len(ghi_files)} GHI tif files.")
    print(f"[INFO] TIMEZONE={TIMEZONE} | USE_MID_HOUR={USE_MID_HOUR} | GHI_UNIT={GHI_UNIT}")
    print(f"[INFO] TRANSPOSE_MODEL={TRANSPOSE_MODEL} | DECOMP_MODEL={DECOMP_MODEL}")
    print(f"[INFO] Fuentes NOCT_INSTALLED={FUENTES_NOCT_INSTALLED_C} C (roof-mount recommended)")
    print(f"[INFO] Output -> {OUT_DIR}")

    for fp in tqdm(ghi_files, desc="GHI -> CF (pvlib)"):
        try:
            process_one_file(fp, t2m_provider)
        except Exception as e:
            print(f"[ERROR] failed: {fp}\n  {e}")

    print("[DONE]")


if __name__ == "__main__":
    main()
