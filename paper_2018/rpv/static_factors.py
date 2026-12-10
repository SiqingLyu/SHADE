"""Rebuild the 2018 national static factors from the study domain and 10 m public inputs."""

import argparse
import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import box
from pyproj import Geod
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.windows import Window

TYPES = ("rural", "urban_residential", "industry", "public")
# Shi et al. (2025), Nature Cities, Extended Data Table 1.
BF_LOW = (1.0, 0.95, 1.0, 0.90)
BF_HIGH = (0.85, 0.70, 0.90, 0.60)
DF_LOW = (0.40, 0.50, 0.70, 0.60)
DF_HIGH = (0.40, 0.25, 0.50, 0.20)


def tile_key(name):
    match = re.search(r"(\d+p\d+)_(\d+p\d+)\.tif$", Path(name).name)
    return tuple(float(v.replace("p", ".")) for v in match.groups()) if match else None


def index(paths):
    result = {}
    for path in paths:
        key = tile_key(path)
        if key is not None:
            if key in result:
                raise ValueError(f"Duplicate tile {key}")
            result[key] = path
    return result


@lru_cache(maxsize=2048)
def row_area(north, dx, dy, count):
    geod = Geod(ellps="WGS84")

    def measure(i):
        top = north + i * dy
        bottom = top + dy
        return abs(
            geod.polygon_area_perimeter([0.0, dx, dx, 0.0], [top, top, bottom, bottom])[
                0
            ]
        )

    return np.fromiter(
        (measure(i) for i in range(count)), dtype=np.float32, count=count
    )


def load_domain(zpath):
    with ZipFile(zpath) as z:
        contract = json.loads(z.read("domain/area_contract.json"))
        raw = z.read("domain/roof_m2.tif")
        indices = z.read("domain/national_analysis_index.npz")
    for b, field in ((raw, "analysis_roof_sha256"), (indices, "analysis_index_sha256")):
        if hashlib.sha256(b).hexdigest() != contract[field]:
            raise ValueError(f"Domain checksum mismatch: {field}")
    with np.load(io.BytesIO(indices)) as z:
        row, col = z["row"], z["col"]
    with MemoryFile(raw) as m, m.open() as src:
        profile, transform = src.profile.copy(), src.transform
        if (
            src.crs.to_epsg() != 4326
            or transform.b != 0
            or transform.d != 0
            or not transform.a > 0 > transform.e
        ):
            raise ValueError("Expected the north-up geographic paper domain")
        roof = src.read(1)[row, col].astype(np.float64)
    if np.any(roof <= 0) or len(row) != contract["statistical_cells"]:
        raise ValueError("Invalid study-domain roof")
    return row, col, roof, transform, profile


def aggregate_tile(task):
    cbra_path, land_path, member, archive, shapes, master, width, height = task
    records = []
    with rasterio.open(cbra_path) as cbra, rasterio.open(land_path) as land:
        if (
            cbra.crs.to_epsg() != 4326
            or land.crs != cbra.crs
            or cbra.shape != land.shape
            or not cbra.transform.almost_equals(land.transform, precision=1e-8)
        ):
            raise ValueError(f"Misaligned CBRA/EULUC: {cbra_path}")
        with archive.open(member) as entry:
            payload = entry.read()
        with MemoryFile(payload) as mem, mem.open() as heights:
            if (
                heights.units[0] != "m"
                or heights.dtypes[0] != "uint8"
                or heights.nodata != 0
                or heights.crs != cbra.crs
                or heights.shape != cbra.shape
                or not heights.transform.almost_equals(cbra.transform, precision=1e-8)
            ):
                raise ValueError(f"Expected an aligned released metre tile: {member}")
            candidates = shapes.sindex.query(box(*cbra.bounds), predicate="intersects")
            polygons = list(shapes.iloc[np.sort(candidates)])
            tr = cbra.transform
            for offset in range(0, cbra.height, 1024):
                count = min(1024, cbra.height - offset)
                win = Window(0, offset, cbra.width, count)
                r, c = np.nonzero(cbra.read(1, window=win) == 255)
                if not len(r):
                    continue
                tf = cbra.window_transform(win)
                gx = np.floor((tf.c + tf.a * (c + 0.5) - master.c) / master.a).astype(
                    np.int32
                )
                gy = np.floor((tf.f + tf.e * (r + 0.5) - master.f) / master.e).astype(
                    np.int32
                )
                ok = (gx >= 0) & (gx < width) & (gy >= 0) & (gy < height)
                r, c, gx, gy = (a[ok] for a in (r, c, gx, gy))
                if not len(r):
                    continue
                ids, local = np.unique(
                    gy.astype(np.int64) * width + gx, return_inverse=True
                )
                area = row_area(tf.f, tf.a, tf.e, count)[r]
                cls = np.zeros(len(r), dtype=np.uint8)
                if polygons:
                    urban = rasterize(
                        polygons,
                        out_shape=(count, cbra.width),
                        transform=tf,
                        all_touched=False,
                        dtype="uint8",
                    )[r, c].astype(bool)
                    if urban.any():
                        lu = land.read(1, window=win)[r[urban], c[urban]]
                        cls[urban] = np.where(lu == 101, 1, np.where(lu == 301, 2, 3))
                # Released values are metres. Zero contributes zero height but the roof area stays in Hp.
                metres = heights.read(1, window=win)[r, c].astype(np.float32)
                n = len(ids)
                sums = np.zeros((6, n), dtype=np.float32)
                for i in range(4):
                    mask = cls == i
                    sums[i] = np.bincount(local[mask], weights=area[mask], minlength=n)
                sums[4] = np.bincount(local, weights=area, minlength=n)
                sums[5] = np.bincount(local, weights=area * metres, minlength=n)
                records.append((ids, sums))
    return records


def geometry_pf(lat):
    beta = np.deg2rad(
        np.clip(1.3793 + lat * (1.2011 + lat * (-0.014404 + lat * 0.000080509)), 0, 60)
    )
    phi, delta, omega = np.deg2rad(lat), np.deg2rad(-23.44), np.deg2rad(45.0)
    sh = np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.cos(omega)
    h = np.arcsin(np.clip(sh, -1, 1))
    ca = np.abs(
        np.clip((sh * np.sin(phi) - np.sin(delta)) / (np.cos(h) * np.cos(phi)), -1, 1)
    )
    return np.clip(
        1 / (np.cos(beta) + np.sin(beta) * ca / np.maximum(np.tan(h), 1e-6)), 0, 1
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("domain", "heights", "cbra", "euluc", "gub", "out"):
        p.add_argument("--" + opt, required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        p.error("choose an empty output directory")
    row, col, roof, transform, profile = load_domain(args.domain)
    width, height = profile["width"], profile["height"]
    linear = row.astype(np.int64) * width + col
    if np.any(np.diff(linear) <= 0):
        raise ValueError("Unsorted domain")
    sums = np.zeros((6, len(row)), np.float32)
    footprints = index(args.cbra.rglob("CBRA_2018_*.tif"))
    land = index(args.euluc.rglob("*.tif"))
    gub = gpd.read_file(args.gub, columns=[]).to_crs("EPSG:4326").geometry
    _ = gub.sindex
    with ZipFile(args.heights) as archive, rasterio.Env(
        GDAL_CACHEMAX=128 * 1024**2
    ), ThreadPoolExecutor(max_workers=args.workers) as pool:
        heights = index(archive.namelist())
        keys = sorted(footprints.keys() & land.keys() & heights.keys())
        if not keys:
            raise ValueError("No matched input tiles")
        tasks = (
            (footprints[k], land[k], heights[k], archive, gub, transform, width, height)
            for k in keys
        )
        for i, records in enumerate(pool.map(aggregate_tile, tasks), 1):
            for ids, values in records:
                pos = np.searchsorted(linear, ids).clip(0, len(row) - 1)
                ok = linear[pos] == ids
                sums[:, pos[ok]] += values[:, ok]
            if i % 50 == 0 or i == len(keys):
                print(f"{i}/{len(keys)} tiles", flush=True)
    if np.any(sums[4] <= 0):
        raise ValueError(
            f"{(sums[4]<=0).sum()} study cells have no classified input roof"
        )
    if not np.allclose(
        sums[:4].sum(axis=0, dtype=np.float64), sums[4], rtol=2e-6, atol=0.002
    ):
        raise ValueError("Classified roof areas do not close against total roof area")
    raw = sums[:4] / sums[4]
    fr = raw.astype(np.float64) / raw.sum(axis=0, dtype=np.float64)
    hp = sums[5] / sums[4]
    top = transform.f + row * transform.e
    cell = (
        6378137.0**2
        * abs(np.deg2rad(transform.a))
        * (np.sin(np.deg2rad(top)) - np.sin(np.deg2rad(top + transform.e)))
    )
    density = np.clip((roof / cell - 0.05) / 0.35, 0, 1)
    h = np.clip((hp - 6.0) / 18.0, 0, 1)
    profile.update(
        dtype="float32", count=1, nodata=-9999.0, compress="deflate", predictor=3
    )

    def write(name, values):
        plane = np.full((height, width), -9999.0, np.float32)
        plane[row, col] = values
        with rasterio.open(args.out / (name + ".tif"), "w", **profile) as dst:
            dst.write(plane, 1)

    weighted = np.zeros(len(row), np.float64)
    for i, t in enumerate(TYPES):
        bf = BF_LOW[i] + (BF_HIGH[i] - BF_LOW[i]) * density
        write("BF_" + t, bf)
        write("DF_" + t, DF_LOW[i] + (DF_HIGH[i] - DF_LOW[i]) * h)
        write("FR_" + t, fr[i])
        weighted += bf * fr[i]
    write("weighted_BF", weighted)
    write("PF", geometry_pf(transform.f + (row + 0.5) * transform.e))
    print(f"Finished {len(row)} cells", flush=True)


if __name__ == "__main__":
    main()
