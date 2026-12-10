"""Read the 2018 paper domain, classify CBRA roofs, and sample native shadow words."""
import datetime as dt
import csv
import hashlib
import json
import math
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyogrio
import rasterio
from rasterio.enums import MaskFlags, Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT

from solar_utc import sun_vector_utc

HERE = Path(__file__).resolve().parent
DATES = [dt.date(2018, m, d) for m in range(1, 13) for d in (5, 15, 25)]
TERRAIN_VERSION = "terrain_cpu_polar_nodata_zero_hotfix_v2_20261015"
TERRAIN_SIGNATURE = "dbc40d67e16899d3cf6e92e040ea1c31b990e95c2a149c616fa4f2faa4ac3e45"
ORIGINAL_ROI = "9ac77c75bd77ad34f231624cc235c463e795e305e7f641b62ed7510b925f7a72"
FILL_SIGNATURE = "f33e8a734e3c2f7d53461b83d460fb30b54b180628e0417d127bb84e66df9036"
FILL_ROI = "5432ab06622fad2d24370e4188bc97d158d69769c183600f22b403d67f30595b"
FILL_LIST_SHA = "c6041c9a7743d298c1f8d8845cf3df59403b3f9ec55942ffe93f0660f6763233"
NODATA = -9999.0


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def domain():
    folder = HERE / "domain"
    contract = read_json(folder / "area_contract.json")
    roof, index = folder / "roof_m2.tif", folder / "national_analysis_index.npz"
    require(sha(roof) == contract["analysis_roof_sha256"] and
            sha(index) == contract["analysis_index_sha256"], "Paper domain checksum mismatch")
    with np.load(index) as f:
        row, col = f["row"], f["col"]
    with rasterio.open(roof) as f:
        master = f.transform
        shape = f.shape
        require(f.crs.to_epsg() == 4326 and master.b == master.d == 0, "Wrong master CRS")
        expected = f.read(1)[row, col]
    linear = row.astype("int64") * shape[1] + col
    require(len(linear) == contract["statistical_cells"] and np.all(np.diff(linear) > 0)
            and np.all(expected > 0), "Invalid statistical index or roof baseline")
    return shape, master, linear, expected


def roof_pixels(key, cbra, euluc, gub, grid, master_data):
    shape, master, linear, _ = master_data
    with rasterio.open(cbra) as src:
        tr = src.transform
        require(src.shape == tuple(grid["shape"]) and list(tr) == grid["transform"]
                and src.crs.to_epsg() == 4326 and tr.b == tr.d == 0 and tr.a > 0 > tr.e,
                f"CBRA grid differs from inventory: {cbra}")
        r, c = np.nonzero(src.read(1) == 255)
        x = tr.c + (c + .5) * tr.a
        y = tr.f + (r + .5) * tr.e
        inv = ~master
        mr = np.floor(inv.e * y + inv.f).astype("int64")
        mc = np.floor(inv.a * x + inv.c).astype("int64")
        cell = mr * shape[1] + mc
        pos = np.searchsorted(linear, cell).clip(0, len(linear) - 1)
        keep = ((mr >= 0) & (mr < shape[0]) & (mc >= 0) & (mc < shape[1]) &
                (linear[pos] == cell))
        r, c, x, y, pos = (v[keep] for v in (r, c, x, y, pos))
        ids, local = np.unique(pos, return_inverse=True)
        classes = np.zeros(len(r), dtype="uint8")
        if len(r):
            geoms = pyogrio.read_dataframe(gub, bbox=tuple(src.bounds), columns=[]).geometry
            shapes = [(g, 1) for g in geoms if g is not None and not g.is_empty]
            if shapes:
                urban = rasterize(shapes, out_shape=src.shape, transform=tr, all_touched=False,
                                  dtype="uint8")[r, c].astype(bool)
                if urban.any():
                    require(euluc is not None, f"Urban roof without EULUC tile: {key}")
                    with rasterio.open(euluc) as eu:
                        if (eu.shape == src.shape and eu.crs == src.crs and
                                np.allclose(eu.transform, tr, rtol=0, atol=1e-9)):
                            codes = eu.read(1)[r[urban], c[urban]]
                        else:
                            with WarpedVRT(eu, crs=src.crs, transform=tr, width=src.width,
                                           height=src.height, nodata=0,
                                           resampling=Resampling.nearest) as aligned:
                                codes = aligned.read(1)[r[urban], c[urban]]
                    classes[urban] = np.where(codes == 101, 1, np.where(codes == 301, 2, 3))
        north = tr.f + r * tr.e
        area = (6378137.0 ** 2 * math.radians(tr.a) *
                (np.sin(np.deg2rad(north)) - np.sin(np.deg2rad(tr.f + (r + 1) * tr.e))))
        area = area.astype("float32")  # same per-pixel rounding as v4
        pix = (r * src.width + c).astype("int32")
    owner_x = np.floor(2 * x).astype("int32")
    owner_y = np.floor(2 * y).astype("int32")
    owner = owner_x * 1000 + owner_y
    groups = {}
    for tag in np.unique(owner):
        which = np.flatnonzero(owner == tag).astype("int32")
        groups[(int(tag // 1000) / 2, int(tag % 1000) / 2)] = which
    return dict(ids=ids, local=local.astype("int32"), area=area, classes=classes, pix=pix,
                x=x, y=y, groups=groups, base=np.bincount(local, weights=area, minlength=len(ids)))


@lru_cache(maxsize=1)
def fill_files():
    path = HERE / "fill_files.csv"
    require(sha(path) == FILL_LIST_SHA, f"Changed terrain handoff list: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        result = frozenset(row["expected_filename"] for row in csv.DictReader(f))
    require(len(result) == 7668, "Expected 7,668 distinct supplement files")
    return result


@dataclass(frozen=True)
class TerrainSources:
    original: Path
    supplement: Path


def terrain_name(date, owner):
    return f"{owner[0]:.1f}_{owner[1]:.1f}_{date:%Y%m%d}_terrain_only_sunlitbit_utc24_30m_uint32.tif"


def terrain_path(sources, date, owner):
    x, y = owner
    west, south = math.floor(x / 10) * 10, math.floor(y / 10) * 10
    box = f"E{west:03}_E{west + 10:03}_N{south:03}_N{south + 10:03}"
    name = terrain_name(date, owner)
    root = sources.supplement if name in fill_files() else sources.original
    return root / str(date.year) / f"{date.month:02}" / box / name


@lru_cache(maxsize=32768)
def solar_mask(date, lon, lat, utc_offset):
    start = dt.datetime.combine(date, dt.time(), tzinfo=dt.timezone.utc)
    threshold = math.sin(math.radians(5))
    result = 0
    for h in range(24):
        z = sun_vector_utc(start + dt.timedelta(hours=h - utc_offset), lat, lon)[2]
        result |= int(z > threshold) << h
    return result


def building_words(path, key, date, grid, pixels, signature):
    if not path.is_file():
        return None, 0
    with rasterio.open(path) as src:
        t = src.tags()
        x, y = [float(v.replace("p", ".")) + .25 for v in key.split("_")]
        e = int(t["ELIGIBLE_BJT_BITMASK"])
        require(t["RUN_SIGNATURE"] == signature and t["SITE_ID"] == key and
                t["DATE_BJT"] == date.isoformat() and "1=sunlit" in t["BIT_SEMANTICS"] and
                "bit0=BJT00" in t["BIT_SEMANTICS"] and float(t["MIN_SOLAR_ELEVATION_DEG"]) == 5
                and t["HEIGHT_GPU_DTYPE"] == "uint8" and float(t["HEIGHT_CAP_M"]) == 255
                and src.dtypes == ("uint32",) and src.nodata is None and src.crs.to_epsg() == 4326
                and list(src.transform) == grid["transform"] and src.shape == tuple(grid["shape"])
                and e == solar_mask(date, x, y, 8), f"Building header mismatch: {path}")
        raw = src.read(1)
        if key == "116p0_39p8":
            require(hashlib.sha256(raw.view("uint8")).hexdigest() == t["ARRAY_SHA256"],
                    f"Beijing array checksum differs from the accepted pilot: {path}")
        words = raw.ravel()[pixels]
        require(np.all((words & np.uint32(0xffffffff ^ e)) == 0), f"Unexpected bits: {path}")
        # Accepted building product uses an all-valid raster mask; guard against new sidecars.
        if MaskFlags.all_valid not in src.mask_flag_enums[0]:
            require(np.all(src.read_masks(1).ravel()[pixels] != 0), f"Masked building roof: {path}")
    return words, e


def terrain_header(src, owner, date):
    t = src.tags()
    lon, lat = owner
    e = int(t["ELIGIBLE_UTC_BITMASK"])
    is_fill = terrain_name(date, owner) in fill_files()
    sig, roi = (FILL_SIGNATURE, FILL_ROI) if is_fill else (TERRAIN_SIGNATURE, ORIGINAL_ROI)
    require(t.get("CPU_TERRAIN_SIGNATURE") == sig and t.get("ROI_SHA256") == roi,
            f"Expected terrain signature {sig} and ROI {roi}, got "
            f"{t.get('CPU_TERRAIN_SIGNATURE')} and {t.get('ROI_SHA256')}: {src.name}")
    require(t["ALGORITHM_VERSION"] == TERRAIN_VERSION and
            (float(t["LON0"]), float(t["LAT0"])) == owner and
            t["DATE_UTC"] == date.isoformat() and float(t["MINIMUM_SOLAR_ELEVATION_DEG"]) == 5
            and "1=sunlit" in t["BIT_SEMANTICS"] and "bit0=UTC00" in t["BIT_SEMANTICS"]
            and src.dtypes == ("uint32",) and src.crs.to_epsg() == 4326 and src.nodata is None
            and src.transform.b == src.transform.d == 0 and src.transform.a > 0 > src.transform.e
            and e == solar_mask(date, lon + .25, lat + .25, 0), f"Terrain header mismatch: {src.name}")
    require(MaskFlags.per_dataset in src.mask_flag_enums[0],
            f"Terrain product lacks its source validity mask: {src.name}")
    return e


def terrain_words(path, owner, date, x, y):
    n = len(x)
    if not path.is_file():
        require(terrain_name(date, owner) not in fill_files(), f"Missing listed supplement: {path}")
        return np.zeros(n, "uint32"), np.zeros(n, bool), 0
    lon, lat = owner
    with rasterio.open(path) as src:
        e = terrain_header(src, owner, date)
        inv = ~src.transform
        rr = np.floor(inv.e * y + inv.f).astype("int32")
        cc = np.floor(inv.a * x + inv.c).astype("int32")
        inside = (rr >= 0) & (rr < src.height) & (cc >= 0) & (cc < src.width)
        valid = inside.copy()
        valid[inside] = src.read_masks(1)[rr[inside], cc[inside]] != 0
        words = np.zeros(n, "uint32")
        words[valid] = src.read(1)[rr[valid], cc[valid]]
        require(np.all((words & np.uint32(0xffffffff ^ e)) == 0), f"Unexpected bits: {path}")
    # Morning borrows tomorrow's same BJT hour. Both source and target must clear 5 degrees.
    rotated_source = ((e & 65535) << 8) | ((e >> 16) & 255)
    effective = rotated_source & solar_mask(date, lon + .25, lat + .25, 8)
    rotated_words = ((words & 65535) << 8) | ((words >> 16) & 255)
    return rotated_words & np.uint32(effective), valid, effective


def neighbours(owner):
    return [(owner[0] + dx, owner[1] + dy) for dx in (-.5, 0., .5) for dy in (-.5, 0., .5)
            if dx != 0 or dy != 0]


def terrain_pieces(root, owner, date, x, y, pilot=False):
    """Yield disjoint slices: point indices, BJT words, validity, source eligibility, source ID."""
    path = terrain_path(root, date, owner)
    words, valid, gate = terrain_words(path, owner, date, x, y)
    if pilot:
        verify_terrain_samples(path, date, x, y, words, valid)
    if valid.all() or not path.exists():
        yield slice(None), words, valid, gate, owner
        return
    good = np.flatnonzero(valid)
    if len(good):
        yield good, words[good], valid[good], gate, owner
    bad = np.flatnonzero(~valid)
    bx, by = x[bad], y[bad]
    best = np.full(len(bad), np.inf)
    assigned = np.full(len(bad), -1, dtype="int8")
    recovered = np.zeros(len(bad), "uint32")
    candidates = neighbours(owner)
    gates = {}
    for j, other in enumerate(candidates):
        candidate = terrain_path(root, date, other)
        if not candidate.is_file():
            require(candidate.name not in fill_files(), f"Missing listed supplement: {candidate}")
            continue
        with rasterio.open(candidate) as src:
            box = src.bounds
            tr = src.transform
        within = np.flatnonzero((bx >= box.left) & (bx < box.right) &
                                (by > box.bottom) & (by <= box.top))
        if not len(within):
            continue
        w, ok, source_gate = terrain_words(candidate, other, date, bx[within], by[within])
        idx = within[ok]
        if not len(idx):
            continue
        # Tie-break overlapping valid rasters by distance to the observed native pixel centre.
        # Exact ties keep the first (west, then south). The query coordinate never moves.
        inv = ~tr
        col = np.floor(inv.a * bx[idx] + inv.c)
        row = np.floor(inv.e * by[idx] + inv.f)
        dx = (tr.c + (col + .5) * tr.a - bx[idx]) * np.cos(np.deg2rad(by[idx]))
        dy = tr.f + (row + .5) * tr.e - by[idx]
        distance = dx * dx + dy * dy
        closer = distance < best[idx]
        chosen = idx[closer]
        best[chosen] = distance[closer]
        assigned[chosen] = j
        recovered[chosen] = w[ok][closer]
        gates[j] = source_gate
    for j in np.unique(assigned):
        take = np.flatnonzero(assigned == j)
        pts = bad[take]
        if j < 0:
            yield pts, words[pts], valid[pts], gate, owner
            continue
        other = candidates[j]
        ok = np.ones(len(pts), bool)
        w = recovered[take]
        if pilot:
            verify_terrain_samples(terrain_path(root, date, other), date, x[pts], y[pts], w, ok)
        yield pts, w, ok, gates[j], other


def verify_terrain_samples(path, date, x, y, bjt_words, valid):
    if not path.exists():
        return
    # Independent point sampling in each native owner, including edge-most roof centres.
    idx = np.unique([0, len(x)//2, len(x)-1, x.argmin(), x.argmax(), y.argmin(), y.argmax()])
    with rasterio.open(path) as src:
        t = src.tags()
        lon, lat = float(t["LON0"]) + .25, float(t["LAT0"]) + .25
        native = int(t["ELIGIBLE_UTC_BITMASK"])
        for i, sample in zip(idx, src.sample(zip(x[idx], y[idx]), masked=True)):
            box = src.bounds
            observed = (box.left <= x[i] < box.right and box.bottom < y[i] <= box.top and
                        not np.ma.getmaskarray(sample)[0])
            require(observed == valid[i], f"Point mask differs at {path}, {x[i]}, {y[i]}")
            if not observed:
                continue
            for h in range(24):
                utc = (h - 8) % 24
                stamp = dt.datetime.combine(date, dt.time(), tzinfo=dt.timezone.utc) + dt.timedelta(hours=h - 8)
                eligible = sun_vector_utc(stamp, lat, lon)[2] > math.sin(math.radians(5))
                expected = bool(int(sample[0]) & native & (1 << utc)) and eligible
                require(expected == bool(int(bjt_words[i]) & (1 << h)),
                        f"Terrain spatial/time check failed at {path}, BJT {h}")
