import numpy as np
from numpy import sin, cos, tan, arcsin
from datetime import datetime, timezone, timedelta


SECONDS_PER_DAY = 86400.0
JD_UNIX_EPOCH = 2440587.5


def to_juliandate_utc(dt):
    """
    Convert timezone-aware datetime to Julian date.

    dt must carry tzinfo.
    The value is converted to UTC internally, independent of the local time zone of the computer.
    """
    if dt.tzinfo is None:
        raise ValueError(
            "datetime must be timezone-aware. "
            "Use timezone.utc for UTC time, or provide local timezone explicitly."
        )

    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.timestamp() / SECONDS_PER_DAY + JD_UNIX_EPOCH


def to_juliandate_from_local_clock(dt_local, timezone_offset):
    """
    Convert local clock time to Julian date.

    Applicable when:
    - dt_local is the local standard time of a location;
    - timezone_offset is the hour offset of that location from UTC, e.g. +8 for China, +9 for Japan and -8 for UTC-8.

    The local time zone of the computer is not used.
    timezone_offset may be a scalar or a numpy array.
    """
    if dt_local.tzinfo is not None:
        raise ValueError(
            "dt_local should be naive local clock time here. "
            "If it already has tzinfo, use to_juliandate_utc(dt_local)."
        )

    # Treat the naive time as a UTC clock time only to obtain a stable day ordinal
    dt_fake_utc = dt_local.replace(tzinfo=timezone.utc)
    jd_local_clock = dt_fake_utc.timestamp() / SECONDS_PER_DAY + JD_UNIX_EPOCH

    # local time = UTC time + timezone_offset
    # Therefore UTC = local time - timezone_offset
    return jd_local_clock - np.asarray(timezone_offset, dtype=np.float64) / 24.0


def sun_vector_utc(dt_utc, latitude, longitude):
    """
    Calculate sun unit vector for a ground point using UTC time.

    Parameters
    ----------
    dt_utc : datetime
        Timezone-aware UTC datetime.
    latitude : float or ndarray
        Latitude in degrees.
    longitude : float or ndarray
        Longitude in degrees. East positive, west negative.

    Returns
    -------
    ndarray
        [..., 3] sun vector.
        Axis convention:
        x: east
        y: south
        z: up
    """
    jd = to_juliandate_utc(dt_utc)
    return sun_vector_from_jd_utc(jd, latitude, longitude)


def sun_vector_local(dt_local, latitude, longitude, timezone_offset):
    """
    Calculate sun unit vector from local clock time.

    Applicable to any region; the timezone_offset of the region must be given explicitly.
    Examples:
    China Standard Time: timezone_offset = 8
    Japan Standard Time: timezone_offset = 9
    UTC: timezone_offset = 0
    UTC-8: timezone_offset = -8
    """
    jd = to_juliandate_from_local_clock(dt_local, timezone_offset)
    return sun_vector_from_jd_utc(jd, latitude, longitude)


def sun_vector_from_jd_utc(julian_date, latitude, longitude):
    """
    Calculate sun unit vector from UTC Julian date.

    julian_date may be a scalar or an array.
    latitude / longitude may be scalars or arrays.
    """
    omega_r = _hour_angle_utc(julian_date, longitude)
    delta_r = np.deg2rad(sun_declination(julian_date))
    lambda_r = np.deg2rad(latitude)

    svx = -sin(omega_r) * cos(delta_r)
    svy = (
        sin(lambda_r) * cos(omega_r) * cos(delta_r)
        - cos(lambda_r) * sin(delta_r)
    )
    svz = (
        cos(lambda_r) * cos(omega_r) * cos(delta_r)
        + sin(lambda_r) * sin(delta_r)
    )

    return np.stack([svx, svy, svz], axis=-1)


def _hour_angle_utc(julian_date, longitude):
    """
    Solar hour angle using UTC time.

    Local-time formulation:
        local_hour + longitude correction - timezone correction

    UTC formulation used here:
        true_solar_time = UTC_hour + longitude / 15 + equation_of_time / 60

    No timezone parameter is required.
    """
    hour_utc = ((julian_date - np.floor(julian_date)) * 24.0 + 12.0) % 24.0

    time_offset = _equation_of_time(julian_date)  # minutes

    true_solar_time = hour_utc + np.asarray(longitude) / 15.0 + time_offset / 60.0
    true_solar_time = true_solar_time % 24.0

    omega_deg = 15.0 * (true_solar_time - 12.0)
    omega_r = np.deg2rad(omega_deg)

    # Normalize to [-pi, pi] to avoid large hour angles across day boundaries
    omega_r = (omega_r + np.pi) % (2.0 * np.pi) - np.pi

    return omega_r


def sun_declination(julian_date):
    """Compute the declination of the sun on a given day."""
    jdc = (julian_date - 2451545.0) / 36525.0

    sec = 21.448 - jdc * (46.8150 + jdc * (0.00059 - jdc * 0.001813))
    e0 = 23.0 + (26.0 + sec / 60.0) / 60.0

    oblcorr = e0 + 0.00256 * cos(np.deg2rad(125.04 - 1934.136 * jdc))

    l0 = 280.46646 + jdc * (36000.76983 + jdc * 0.0003032)
    l0 = l0 % 360.0

    gmas = 357.52911 + jdc * (35999.05029 - 0.0001537 * jdc)
    gmas = np.deg2rad(gmas)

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
    """Calculate the equation of time, in minutes."""
    jdc = (julian_date - 2451545.0) / 36525.0

    sec = 21.448 - jdc * (46.8150 + jdc * (0.00059 - jdc * 0.001813))
    e0 = 23.0 + (26.0 + sec / 60.0) / 60.0

    oblcorr = e0 + 0.00256 * cos(np.deg2rad(125.04 - 1934.136 * jdc))

    l0 = 280.46646 + jdc * (36000.76983 + jdc * 0.0003032)
    l0 = l0 % 360.0

    gmas = 357.52911 + jdc * (35999.05029 - 0.0001537 * jdc)
    gmas = np.deg2rad(gmas)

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