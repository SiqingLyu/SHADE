#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Solar-time utilities for the public shadow demo.

Coordinate convention for the returned sun vector:
    x = east
    y = south
    z = up

The vector is compatible with the compiled ``project_shadows_graphical`` core.
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
import math

import numpy as np
from numpy import sin, cos, tan, arcsin

SECONDS_PER_DAY = 86400.0
JD_UNIX_EPOCH = 2440587.5


def parse_input_datetime_naive(dt_str: str) -> datetime:
    """Parse a local/UTC clock datetime string without timezone info."""

    dt_str = dt_str.replace("T", " ").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(dt_str, fmt)
        except ValueError:
            pass
    raise ValueError(
        "datetime must look like '2018-06-15 18:00:00', "
        "'2018-06-15 18:00', or '2018-06-15T18:00:00'."
    )


def parse_datetime_to_utc(dt_str: str, tz_offset_hours: float) -> datetime:
    """
    Convert an input clock time to timezone-aware UTC datetime.

    Examples:
        tz_offset_hours = 0  -> input is already UTC
        tz_offset_hours = 8  -> input is Beijing time / UTC+8
        tz_offset_hours = 9  -> input is Japan time / UTC+9
        tz_offset_hours = -8 -> input is UTC-8
    """

    dt_local = parse_input_datetime_naive(dt_str)
    dt_utc = dt_local - timedelta(hours=float(tz_offset_hours))
    return dt_utc.replace(tzinfo=timezone.utc)


def to_juliandate_utc(dt: datetime) -> float:
    """Convert timezone-aware datetime to Julian date using UTC."""

    if dt.tzinfo is None:
        raise ValueError("datetime must be timezone-aware; use timezone.utc for UTC time.")
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.timestamp() / SECONDS_PER_DAY + JD_UNIX_EPOCH


def sun_vector_utc(dt_utc: datetime, latitude, longitude):
    """Calculate a sun unit vector using UTC time and lon/lat in degrees."""

    jd = to_juliandate_utc(dt_utc)
    return sun_vector_from_jd_utc(jd, latitude, longitude)


def solar_position_noaa(dt_utc: datetime, lat_deg: float, lon_deg: float) -> tuple[float, float]:
    """
    Calculate solar elevation and azimuth using the NOAA-style solar equations.

    Args:
        dt_utc: timezone-aware UTC datetime.
        lat_deg: latitude in degrees.
        lon_deg: longitude in degrees.

    Returns:
        (elevation_deg, azimuth_deg), where azimuth is clockwise from north:
        north = 0 deg, east = 90 deg, south = 180 deg, west = 270 deg.
    """

    sun_vector = sun_vector_utc(dt_utc, latitude=lat_deg, longitude=lon_deg)
    return sun_vector_to_elevation_azimuth(sun_vector)


def sun_vector_from_alt_az(elevation_deg: float, azimuth_deg: float) -> np.ndarray:
    """
    Convert solar elevation/azimuth angles to a unit vector.

    Coordinate convention:
        x = east
        y = south
        z = up

    Azimuth convention:
        north = 0 deg, east = 90 deg, south = 180 deg, west = 270 deg.
    """

    elev = math.radians(float(elevation_deg))
    az = math.radians(float(azimuth_deg))
    horizontal = math.cos(elev)
    vx = horizontal * math.sin(az)
    vy = -horizontal * math.cos(az)
    vz = math.sin(elev)
    return np.asarray([vx, vy, vz], dtype=np.float64)


def sun_vector_local(dt_local: datetime, latitude, longitude, timezone_offset):
    """Calculate sun vector from a naive local clock time and UTC offset."""

    if dt_local.tzinfo is not None:
        raise ValueError("dt_local should be naive; use sun_vector_utc for aware datetimes.")
    dt_utc = dt_local - timedelta(hours=float(timezone_offset))
    return sun_vector_utc(dt_utc.replace(tzinfo=timezone.utc), latitude, longitude)


def sun_vector_from_jd_utc(julian_date, latitude, longitude):
    """Calculate sun unit vector from UTC Julian date."""

    omega_r = _hour_angle_utc(julian_date, longitude)
    delta_r = np.deg2rad(sun_declination(julian_date))
    lambda_r = np.deg2rad(latitude)

    svx = -sin(omega_r) * cos(delta_r)
    svy = sin(lambda_r) * cos(omega_r) * cos(delta_r) - cos(lambda_r) * sin(delta_r)
    svz = cos(lambda_r) * cos(omega_r) * cos(delta_r) + sin(lambda_r) * sin(delta_r)

    return np.stack([svx, svy, svz], axis=-1)


def _hour_angle_utc(julian_date, longitude):
    """Solar hour angle from UTC time, longitude, and equation of time."""

    hour_utc = ((julian_date - np.floor(julian_date)) * 24.0 + 12.0) % 24.0
    time_offset = _equation_of_time(julian_date)  # minutes
    true_solar_time = hour_utc + np.asarray(longitude) / 15.0 + time_offset / 60.0
    true_solar_time = true_solar_time % 24.0
    omega_deg = 15.0 * (true_solar_time - 12.0)
    omega_r = np.deg2rad(omega_deg)
    return (omega_r + np.pi) % (2.0 * np.pi) - np.pi


def sun_declination(julian_date):
    """Compute solar declination in degrees."""

    jdc = (julian_date - 2451545.0) / 36525.0
    sec = 21.448 - jdc * (46.8150 + jdc * (0.00059 - jdc * 0.001813))
    e0 = 23.0 + (26.0 + sec / 60.0) / 60.0
    oblcorr = e0 + 0.00256 * cos(np.deg2rad(125.04 - 1934.136 * jdc))
    l0 = 280.46646 + jdc * (36000.76983 + jdc * 0.0003032)
    l0 = l0 % 360.0
    gmas = np.deg2rad(357.52911 + jdc * (35999.05029 - 0.0001537 * jdc))
    seqcent = (
        sin(gmas) * (1.914602 - jdc * (0.004817 + 0.000014 * jdc))
        + sin(2.0 * gmas) * (0.019993 - 0.000101 * jdc)
        + sin(3.0 * gmas) * 0.000289
    )
    suntl = l0 + seqcent
    sal = suntl - 0.00569 - 0.00478 * sin(np.deg2rad(125.04 - 1934.136 * jdc))
    delta = arcsin(sin(np.deg2rad(oblcorr)) * sin(np.deg2rad(sal)))
    return np.rad2deg(delta)


def _equation_of_time(julian_date):
    """Calculate the equation of time in minutes."""

    jdc = (julian_date - 2451545.0) / 36525.0
    sec = 21.448 - jdc * (46.8150 + jdc * (0.00059 - jdc * 0.001813))
    e0 = 23.0 + (26.0 + sec / 60.0) / 60.0
    oblcorr = e0 + 0.00256 * cos(np.deg2rad(125.04 - 1934.136 * jdc))
    l0 = 280.46646 + jdc * (36000.76983 + jdc * 0.0003032)
    l0 = l0 % 360.0
    gmas = np.deg2rad(357.52911 + jdc * (35999.05029 - 0.0001537 * jdc))
    ecc = 0.016708634 - jdc * (0.000042037 + 0.0000001267 * jdc)
    y = tan(np.deg2rad(oblcorr) / 2.0) ** 2
    rl0 = np.deg2rad(l0)

    eq_time = (
        y * sin(2.0 * rl0)
        - 2.0 * ecc * sin(gmas)
        + 4.0 * ecc * y * sin(gmas) * cos(2.0 * rl0)
        - 0.5 * y * y * sin(4.0 * rl0)
        - 1.25 * ecc * ecc * sin(2.0 * gmas)
    )
    return np.rad2deg(eq_time) * 4.0


def sun_vector_to_elevation_azimuth(sun_vector) -> tuple[float, float]:
    """
    Convert [east, south, up] vector to elevation and azimuth degrees.

    Azimuth convention:
        north = 0 deg, east = 90 deg, south = 180 deg, west = 270 deg
    """

    v = np.asarray(sun_vector, dtype=float).reshape(-1)
    if v.size < 3:
        raise ValueError("sun_vector must have at least three components")
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    vz = max(-1.0, min(1.0, vz))
    elevation_deg = math.degrees(math.asin(vz))
    north = -vy
    azimuth_deg = (math.degrees(math.atan2(vx, north)) + 360.0) % 360.0
    return elevation_deg, azimuth_deg

