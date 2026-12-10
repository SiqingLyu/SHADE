"""Tile reductions, independent pilot check and restartable 1 km GeoTIFF publication."""
import csv
import hashlib
import json
import os

import numpy as np
import rasterio
from numba import njit
from rasterio.windows import Window, transform as window_transform

from area_inputs import NODATA, require, sha

FIELDS = ("joint_sunlit", "rural", "urban_residential", "industry", "public",
          "building_sunlit", "terrain_sunlit", "both_shadow_when_eligible", "both_eligible")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@njit(cache=True, nogil=True)
def add_pixels(acc, missing, indices, local, area, classes, b, bmask, t, valid, tmask, has_b):
    for j, p in enumerate(indices):
        k, a = local[p], np.float64(area[p])
        if not has_b:
            missing[0, k] += a
        if not valid[j]:
            missing[1, k] += a
        if not (has_b and valid[j]):
            continue
        bv, tv = b[p], t[j]
        for h in range(24):
            bit = 1 << h
            bs, ts = (bv & bit) != 0, (tv & bit) != 0
            if bs and ts:
                acc[h, 0, k] += a
                acc[h, 1 + classes[p], k] += a
            if bs:
                acc[h, 5, k] += a
            if ts:
                acc[h, 6, k] += a
            if (bmask & tmask & bit) != 0:
                acc[h, 8, k] += a
                if not (bs or ts):
                    acc[h, 7, k] += a


def pilot_control(acc, selected, local, area, classes, bw, be, terrain, valid, te, target):
    # Check every roof pixel in one occupied cell by explicit Boolean selection, all 24 hours.
    ix = np.flatnonzero((local[selected] == target) & valid)
    if not len(ix):
        return
    p = selected[ix]
    for h in range(24):
        bit = 1 << h
        b, t = (bw[p] & bit) != 0, (terrain[ix] & bit) != 0
        e = bool(be & te & bit)
        masks = [b & t] + [b & t & (classes[p] == c) for c in range(4)]
        masks += [b, t, ~b & ~t & e, np.full(len(p), e)]
        for band, mask in enumerate(masks):
            acc[h, band] += area[p[mask]].sum(dtype="float64")


def check_values(a, roof):
    tol = .02
    require(np.all(a >= 0) and np.all(a <= roof + tol), "Area outside roof bounds")
    require(np.allclose(a[:, 1:5].sum(axis=1), a[:, 0], atol=tol, rtol=1e-10),
            "Four roof classes do not sum to joint sunlit area")
    require(np.all(a[:, 0] <= np.minimum(a[:, 5], a[:, 6]) + tol)
            and np.all(a[:, 0] + a[:, 7] <= a[:, 8] + tol)
            and np.all(a[:, 7] <= roof - a[:, 5] - a[:, 6] + a[:, 0] + tol),
            "Sunlight/eligibility/overlap inconsistency")


def write_tif(path, bands, descriptions, shape, tr, local_rows, local_cols):
    profile = dict(driver="GTiff", height=shape[0], width=shape[1], count=len(bands),
                   dtype="float32", nodata=NODATA, crs="EPSG:4326", transform=tr,
                   tiled=True, blockxsize=256, blockysize=256, compress="deflate",
                   predictor=3, zlevel=3, interleave="band", sparse_ok=True, BIGTIFF="IF_SAFER")
    with rasterio.open(path, "w", **profile) as dst:
        dst.update_tags(UNIT="m2", VALID_ZERO="yes", HOUR_FILENAME="UTC", REPRESENTATIVE_DATE="BJT")
        for i, desc in enumerate(descriptions, 1):
            dst.set_band_description(i, desc)
        # The paper index is in row-major order. Unwritten blocks inherit NoData.
        for start in range(0, shape[0], 256):
            end = min(start + 256, shape[0])
            left, right = np.searchsorted(local_rows, [start, end])
            if left == right:
                continue
            c = local_cols[left:right]
            c0, c1 = int(c.min()) // 256 * 256, min(shape[1], (int(c.max()) // 256 + 1) * 256)
            row = local_rows[left:right] - start
            buf = np.full((end - start, c1 - c0), NODATA, "float32")
            for i, values in enumerate(bands, 1):
                buf[row, c - c0] = values[left:right]
                dst.write(buf, i, window=Window(c0, start, c1 - c0, end - start))


def publish(out, date, keys, master_data, pilot, progress):
    shape, tr, linear, expected = master_data
    stamp = date.strftime("%Y%m%d")
    partials = [out / "work" / key / (stamp + ".npz") for key in keys]
    receipts = [json.loads((p.parent / "tile.json").read_text())["dates"][stamp] for p in partials]
    fingerprint = digest(receipts)
    target = out / "OverallArea" / str(date.month) / str(date.day)
    if target.exists():
        meta = json.loads((target / "day.json").read_text())
        require(meta["source"] == fingerprint and len(meta["files_sha256"]) == 72 and
                all(sha(target / f) == checksum for f, checksum in meta["files_sha256"].items()),
                f"Published source or files changed: use a fresh output root ({target})")
        return
    if pilot:
        with np.load(partials[0]) as f:
            ids = f["ids"]
    else:
        ids = np.arange(len(linear))
    require(len(ids) > 0, "No roofs in selected domain")
    areas = np.zeros((24, len(FIELDS), len(ids)), "float64")
    base = np.zeros(len(ids), "float64")
    missing = np.zeros((2, len(ids)), "float64")
    for path, receipt in zip(partials, receipts):
        require(sha(path) == receipt["sha256"], f"Corrupt checkpoint: {path}")
        with np.load(path) as f:
            keep = np.searchsorted(ids, f["ids"]) if pilot else f["ids"]
            # Explicit loop avoids a multi-gigabyte advanced-index copy for the full date.
            tile = f["areas"]
            for h in range(24):
                areas[h][:, keep] += tile[h]
            base[keep] += f["roof"]
            missing[:, keep] += f["missing"]
    row, col = np.divmod(linear[ids], shape[1])
    if np.any(missing):
        diag = out / ("missing_roof_" + stamp + ".csv")
        with diag.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["master_row", "master_col", "building_missing_m2", "terrain_missing_m2"])
            for k in np.flatnonzero(missing.any(axis=0)):
                writer.writerow([row[k], col[k], *missing[:, k]])
        raise ValueError(f"Uncovered paper-domain roofs. See {diag}. Restore input and rerun.")
    if not pilot:
        np.testing.assert_allclose(base, expected, rtol=2e-7, atol=.12,
                                   err_msg="10 m roof areas differ from the frozen paper grid")
    for h in range(24):
        check_values(areas[h:h+1], base)
    if pilot:
        r0, c0 = int(row.min()), int(col.min())
        shape = int(row.max()) - r0 + 1, int(col.max()) - c0 + 1
        tr = window_transform(Window(c0, r0, shape[1], shape[0]), tr)
        row, col = row - r0, col - c0
    stage = target.with_name(target.name + ".part")
    stage.mkdir(parents=True, exist_ok=True)
    totals = {}
    for h in range(24):
        utc = (h - 8) % 24
        a = areas[h]
        for suffix, bands, desc in (("valid_area", a[:1], FIELDS[:1]),
                                    ("type_area_4band", a[1:5], FIELDS[1:5]),
                                    ("mechanism_area_4band", a[5:], FIELDS[5:])):
            write_tif(stage / f"{utc:02}_{suffix}.tif", bands, desc, shape, tr, row, col)
        totals[f"{utc:02}"] = dict(zip(FIELDS, a.sum(axis=1).tolist()))
        progress(f"{stamp} BJT {h:02} / UTC {utc:02}")
    files = {p.name: sha(p) for p in stage.glob("*.tif")}
    require(len(files) == 72, f"Expected 72 rasters in {stage}")
    atomic_json(stage / "day.json", dict(source=fingerprint, date_bjt=date.isoformat(),
                cells=len(ids), roof_m2=float(base.sum()), covered_roof_m2=float(base.sum()),
                missing_building_m2=0, missing_terrain_m2=0,
                terrain_neighbour_pixels=sum(r["neighbour_pixels"] for r in receipts),
                terrain_neighbour_m2=sum(r["neighbour_m2"] for r in receipts),
                totals_by_utc_m2=totals, files_sha256=files))
    os.replace(stage, target)
