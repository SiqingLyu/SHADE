"""Verify the file inventory, two production signatures and complete-patch receiver masks."""
import datetime as dt
import os

import numpy as np
import rasterio

from area_inputs import (FILL_LIST_SHA, FILL_ROI, FILL_SIGNATURE, ORIGINAL_ROI,
                         TERRAIN_SIGNATURE, fill_files, require, terrain_header, terrain_path)
from aggregate import atomic_json


def check_rectangle(src, owner):
    x, y = owner
    tr = src.transform
    # The original producer intersects each native pixel centre with the 0.5-degree box.
    xx = tr.c + (np.arange(src.width) + .5) * tr.a
    yy = tr.f + (np.arange(src.height) + .5) * tr.e
    cols = (x <= xx) & (xx <= x + .5)
    rows = (y <= yy) & (yy <= y + .5)
    require(cols.any() and rows.any()
            and xx[0] - tr.a < x and xx[-1] + tr.a > x + .5
            and yy[-1] + tr.e < y and yy[0] - tr.e > y + .5,
            f"Supplement does not span its full native patch: {src.name}")
    mask = src.read_masks(1) != 0
    require(np.array_equal(mask, rows[:, None] & cols), f"Unexpected supplement receiver mask: {src.name}")


def verify_fill(sources, out):
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "fill_verification.json"
    report = dict(stage="verify_fill", status="running", planned=len(fill_files()), checked=0,
                  original_root=str(sources.original), supplement_root=str(sources.supplement),
                  original_signature=TERRAIN_SIGNATURE, original_roi=ORIGINAL_ROI, fill_roi=FILL_ROI,
                  fill_signature=FILL_SIGNATURE, manifest_sha256=FILL_LIST_SHA, pid=os.getpid())

    def save():
        report["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        atomic_json(report_path, report)

    save()
    try:
        files, absent = [], []
        for filename in sorted(fill_files()):
            lon, lat, stamp, _ = filename.split("_", 3)
            date = dt.datetime.strptime(stamp, "%Y%m%d").date()
            owner = float(lon), float(lat)
            path = terrain_path(sources, date, owner)
            if not path.is_file():
                absent.append(str(path))
            files.append((path, owner, date))
        if absent:
            report["missing_files"] = absent
            raise ValueError(f"{len(absent)} supplement files missing. First: {absent[0]}")
        for count, (path, owner, date) in enumerate(files, 1):
            with rasterio.open(path) as src:
                terrain_header(src, owner, date)
                check_rectangle(src, owner)
            report["checked"] = count
            if count % 250 == 0:
                save()
                print(f"fill signature and mask: {count}/{len(files)}", flush=True)
        report["status"] = "complete"
        save()
        print(f"Supplement verified: {len(files)} files. {report_path}", flush=True)
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        save()
        raise
