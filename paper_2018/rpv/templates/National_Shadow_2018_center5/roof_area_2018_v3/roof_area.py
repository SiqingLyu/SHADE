"""2018 China rooftop-area aggregation on the frozen manuscript grid."""
import argparse
import csv
import datetime as dt
import json
import multiprocessing as mp
import os
import re
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyogrio
import rasterio

from area_inputs import (DATES, HERE, FILL_LIST_SHA, FILL_SIGNATURE, TERRAIN_SIGNATURE,
                         TerrainSources, building_words, domain, read_json, require, roof_pixels,
                         sha, neighbours, terrain_path, terrain_pieces, terrain_words)
from aggregate import FIELDS, add_pixels, atomic_json, check_values, digest, pilot_control, publish
from verify_fill import verify_fill

CHINA = Path("__ROOT_LINUX_DATA__/2_Shadow/Shadow_buildings_2024/ChinaShadow")
BEIJING = "116p0_39p8"
FAILURE_TILE = "100p0_21p3"
KEY = re.compile(r"(\d+p\d+_\d+p\d+)$")
STATE = {}


def file_state(path):
    if not path.is_file():
        return None
    s = path.stat()
    return [s.st_size, s.st_mtime_ns]


def raster_state(path):
    if path is None:
        return None
    return [str(path)] + [file_state(Path(str(path) + ext))
                          for ext in ("", ".msk", ".aux.xml", ".msk.aux.xml", ".ovr")]


def index(root, pattern):
    require(root.is_dir(), f"Missing input directory {root}")
    result = {}
    for p in root.rglob(pattern):
        m = KEY.search(p.stem)
        if m:
            k = m.group(1)
            require(k not in result, f"Duplicate tile {k} in {root}")
            result[k] = p
    return result


def building_path(root, key, date):
    return root / "building_bjt24" / key / f"{date:%Y%m%d}.tif"


def audit_beijing(root, dates, grid):
    ref = read_json(HERE / "beijing_expected.json")
    signatures = set()
    for date in dates:
        path = building_path(root, BEIJING, date)
        with rasterio.open(path) as s:
            t = s.tags()
            require(s.shape == tuple(grid["shape"]) and list(s.transform) == grid["transform"]
                    and s.dtypes == ("uint32",) and t["HEIGHT_GPU_DTYPE"] == "uint8"
                    and t["ARRAY_SHA256"] == ref[date.isoformat()]["array_sha256"]
                    and int(t["ELIGIBLE_BJT_BITMASK"]) == ref[date.isoformat()]["eligible_bjt"]
                    and t["DATE_BJT"] == date.isoformat(), f"Unrecognised Beijing pilot: {path}")
            signatures.add(t["RUN_SIGNATURE"])
    require(len(signatures) == 1, "Mixed building production signatures")
    return signatures.pop()


def prepare(args, pilot):
    grids = read_json(HERE / "grids.json")
    inventory = read_json(HERE / "static_inventory.json")
    roofs = index(args.cbra, "CBRA_2018_*.tif")
    eu = index(args.euluc, "*.tif")
    keys = [FAILURE_TILE] if pilot else sorted(grids)
    require(all(k in roofs for k in keys) and (pilot or roofs.keys() == grids.keys()),
            f"CBRA inventory mismatch. Missing: {sorted(set(keys)-roofs.keys())[:15]}; "
            f"unexpected: {sorted(roofs.keys()-grids.keys())[:15]}")
    require(eu, "Empty EULUC directory")
    for name, checksum in inventory["gub"].items():
        path = args.gub.with_suffix(Path(name).suffix)
        require(sha(path) == checksum, f"GUB input differs from the frozen source: {path}")
    require(pyogrio.read_info(args.gub)["crs"] == "EPSG:4326", "Use GUB_China_wgs84.shp")
    dates = [DATES[0]] if pilot else DATES
    signature = audit_beijing(args.building, dates, grids[BEIJING])
    out = args.out / "pilot_100p0_21p3" if pilot else args.out
    sources = TerrainSources(args.terrain, args.fill)
    science = digest(dict(code={p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
        paper=read_json(HERE / "domain/area_contract.json"), grids=sha(HERE / "grids.json"),
        static_inventory=sha(HERE / "static_inventory.json"),
        building_signature=signature, dates=dates, pilot=pilot,
        fill_manifest=FILL_LIST_SHA, fill_signature=FILL_SIGNATURE,
        roots=[str(v) for v in (args.cbra, args.euluc, args.gub, args.building, args.terrain, args.fill)],
        gub={p.name: sha(p) for p in sorted(args.gub.parent.glob(args.gub.stem + ".*"))
             if p.suffix.lower() in (".shp", ".shx", ".dbf", ".prj", ".cpg", ".qix", ".sbn", ".sbx")}))
    return dict(grids=grids, roofs=roofs, eu=eu, args=args, signature=signature, out=out,
                dates=dates, keys=keys, science=science, pilot=pilot, inventory=inventory, terrain_sources=sources)


def verify_tile_sources(s, key):
    for label, path in (("cbra", s["roofs"][key]), ("euluc", s["eu"].get(key))):
        if path is not None:
            require(sha(path) == s["inventory"][label].get(path.name),
                    f"{label} upload differs from original TIFF: {path}")


def init_worker(s):
    global STATE
    STATE = dict(s, master=domain())


def report_missing(folder, date, ids, missing, linear, width, paths):
    name = folder / f"coverage_{date:%Y%m%d}.csv"
    with name.open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(["master_row", "master_col", "building_missing_m2", "terrain_missing_m2"])
        for k in np.flatnonzero(missing.any(axis=0)):
            r, c = divmod(int(linear[ids[k]]), width)
            w.writerow([r, c, *missing[:, k]])
    raise ValueError(f"Incomplete paper-domain coverage: {name}. Missing files: {paths}")


def compute_tile(key):
    s = STATE
    verify_tile_sources(s, key)
    args, grid = s["args"], s["grids"][key]
    cbra, euluc = s["roofs"][key], s["eu"].get(key)
    folder = s["out"] / "work" / key
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path = folder / "tile.json"
    old = read_json(receipt_path) if receipt_path.exists() else {}
    static = digest([s["science"], raster_state(cbra), raster_state(euluc)])
    same_static = old.get("static") == static
    roof = None
    if same_static:
        groups = [tuple(x) for x in old["terrain_owners"]]
    else:
        roof = roof_pixels(key, cbra, euluc, args.gub, grid, s["master"])
        groups = list(roof["groups"])
    if s["pilot"] and roof is not None:
        require(len(roof["ids"]) == 226 and len(roof["pix"]) == 38908 and
                abs(float(roof["base"].sum()) - 3615266.0388565063) < .01,
                "Former failure tile no longer matches the frozen paper-domain roof baseline")
    receipt = dict(static=static, terrain_owners=groups, dates={})
    for date in s["dates"]:
        stamp = date.strftime("%Y%m%d")
        bp = building_path(args.building, key, date)
        sources = s["terrain_sources"]
        paths = [terrain_path(sources, date, g) for g in groups]
        terrain_sources = sorted(set(groups).union(n for g in groups for n in neighbours(g)))
        source_paths = [terrain_path(sources, date, g) for g in terrain_sources]
        def inputs():
            return digest([static, stamp, raster_state(bp) if groups else None,
                           [raster_state(p) for p in source_paths]])
        sig = inputs()
        path = folder / (stamp + ".npz")
        prev = old.get("dates", {}).get(stamp, {})
        if same_static and prev.get("inputs") == sig and path.is_file() and prev["sha256"] == sha(path):
            receipt["dates"][stamp] = prev
            continue
        if roof is None:
            roof = roof_pixels(key, cbra, euluc, args.gub, grid, s["master"])
        cells = len(roof["ids"])
        a = np.zeros((24, len(FIELDS), cells), "float64")
        missing = np.zeros((2, cells), "float64")
        recovered_count = 0
        recovered_m2 = 0.
        if cells:
            b, be = building_words(bp, key, date, grid, roof["pix"], s["signature"])
            has_b = b is not None
            if not has_b:
                b = np.zeros(len(roof["pix"]), "uint32")
            control = np.zeros((24, len(FIELDS)))
            target = int(np.argmax(roof["base"]))
            for g in groups:
                group = roof["groups"][g]
                for idx, t, valid, te, source in terrain_pieces(
                        sources, g, date, roof["x"][group], roof["y"][group], s["pilot"]):
                    sel = group[idx]
                    if source != g:
                        recovered_count += len(sel)
                        recovered_m2 += float(roof["area"][sel].sum(dtype="float64"))
                    add_pixels(a, missing, sel, roof["local"], roof["area"], roof["classes"],
                               b, be, t, valid, te, has_b)
                    if s["pilot"] and has_b:
                        pilot_control(control, sel, roof["local"], roof["area"], roof["classes"],
                                      b, be, t, valid, te, target)
            if missing.any():
                report_missing(folder, date, roof["ids"], missing, s["master"][2], s["master"][0][1],
                               [str(p) for p in [bp] + paths if not p.is_file()])
            if s["pilot"]:
                np.testing.assert_allclose(control, a[:, :, target], rtol=1e-10, atol=1e-4)
            check_values(a, roof["base"])
        require(inputs() == sig, f"Source changed during processing: {key} {date}")
        temp = path.with_suffix(".part")
        with temp.open("wb") as f:
            np.savez_compressed(f, ids=roof["ids"], roof=roof["base"], areas=a, missing=missing)
        os.replace(temp, path)
        coverage = folder / f"coverage_{stamp}.csv"
        if coverage.exists():
            coverage.unlink()
        receipt["dates"][stamp] = dict(inputs=sig, sha256=sha(path),
                                       neighbour_pixels=recovered_count, neighbour_m2=recovered_m2)
        # Retain earlier commits while an interrupted tile is being resumed.
        merged = dict(old.get("dates", {})) if same_static else {}
        merged.update(receipt["dates"])
        atomic_json(receipt_path, dict(receipt, dates=merged))
    atomic_json(receipt_path, receipt)
    return key


@contextmanager
def run_lock(folder):
    # Kernel locks release on close/crash. Windows supports local verification of the Linux package.
    with (folder / ".run.lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute(s, workers):
    out = s["out"]
    out.mkdir(parents=True, exist_ok=True)
    with run_lock(out):
        master = domain()
        contract = out / "contract.json"
        if contract.exists():
            require(read_json(contract)["science"] == s["science"],
                    "Input configuration or code changed; use a new --out directory")
        else:
            require(not (out / "OverallArea").exists(), "Refusing an unrelated output directory")
            atomic_json(contract, dict(science=s["science"], building=s["signature"],
                        terrain_original=str(s["terrain_sources"].original), terrain_original_signature=TERRAIN_SIGNATURE,
                        terrain_fill=str(s["terrain_sources"].supplement), terrain_fill_signature=FILL_SIGNATURE,
                        fill_manifest_sha256=FILL_LIST_SHA, dates=[str(d) for d in s["dates"]],
                        pilot=s["pilot"], fields=FIELDS))
        complete = out / "COMPLETE.json"
        if complete.exists():
            complete.unlink()  # revalidate current inputs and committed rasters
        start = time.monotonic()
        def update(stage, done, total, since, detail=""):
            elapsed = time.monotonic() - since
            eta = (total - done) * elapsed / done if done else None
            record = dict(stage=stage, completed=done, total=total, detail=detail,
                          elapsed_seconds=round(time.monotonic()-start),
                          stage_eta_seconds=None if eta is None else round(eta),
                          updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(), pid=os.getpid())
            if eta is not None:
                bjt = dt.timezone(dt.timedelta(hours=8))
                record["stage_finish_beijing"] = (dt.datetime.now(bjt) +
                        dt.timedelta(seconds=eta)).isoformat(timespec="seconds")
            atomic_json(out / "progress.json", record)
            if not stage.startswith("write"):
                print(stage, f"{done}/{total}", detail, "ETA(s)", record["stage_eta_seconds"], flush=True)
        try:
            update("tiles", 0, len(s["keys"]), start)
            with mp.get_context("spawn").Pool(workers, initializer=init_worker, initargs=(s,)) as pool:
                for i, key in enumerate(pool.imap_unordered(compute_tile, s["keys"]), 1):
                    update("tiles", i, len(s["keys"]), start, key)
            since = time.monotonic()
            for i, date in enumerate(s["dates"]):
                update("publish_dates", i, len(s["dates"]), since, str(date))
                def hour_done(detail):
                    hour_done.count += 1
                    update("write_hours", i * 24 + hour_done.count, len(s["dates"]) * 24, since, detail)
                hour_done.count = 0
                publish(out, date, s["keys"], master, s["pilot"], hour_done)
            if not s["pilot"]:
                annual = out / "OverallArea" / "Annual"
                annual.mkdir(exist_ok=True)
                frozen = HERE / "domain/roof_m2.tif"
                stage = annual / "2018_roof_area_total.part"
                shutil.copyfile(frozen, stage)
                require(sha(stage) == sha(frozen), "Annual roof baseline copy failed")
                os.replace(stage, annual / "2018_roof_area_total.tif")
            update("complete", len(s["dates"]), len(s["dates"]), since)
            atomic_json(complete, dict(science=s["science"], dates=len(s["dates"]),
                        hourly_files=72*len(s["dates"]), pilot=s["pilot"]))
        except BaseException as err:
            update("failed", 0, len(s["dates"]), start, str(err))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["check", "pilot", "national", "status"])
    for arg in ("cbra", "euluc", "gub"):
        p.add_argument("--" + arg, type=Path)
    p.add_argument("--building", type=Path, default=CHINA / "Building_only")
    p.add_argument("--terrain", type=Path, default=CHINA / "terrain_only")
    p.add_argument("--fill", type=Path, default=CHINA.parent / "ChinaShadow_roof2018_fill" / "terrain_only")
    p.add_argument("--out", type=Path, default=CHINA / "RoofArea_1km_2018_v3")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.mode == "status":
        for f in [args.out / "fill_verification.json", args.out / "pilot_100p0_21p3/progress.json",
                  args.out / "progress.json"]:
            if f.is_file():
                record = read_json(f)
                process = "unknown"
                if os.name == "posix":
                    try:
                        os.kill(record["pid"], 0)
                        process = "running"
                    except ProcessLookupError:
                        process = "exited"
                    except PermissionError:
                        pass
                print(f, json.dumps(dict(record, pid_status=process), ensure_ascii=False, indent=2))
        return
    require(args.workers > 0, "--workers must be positive")
    for k in ("cbra", "euluc", "gub", "building", "terrain", "fill", "out"):
        v = getattr(args, k)
        if v is None:
            p.error(f"--{k} is required for {args.mode}")
        setattr(args, k, v.resolve())
    if args.mode == "check":
        sources = TerrainSources(args.terrain, args.fill)
        require(sources.original != sources.supplement, "Choose distinct original and supplement terrain roots")
        args.out.mkdir(parents=True, exist_ok=True)
        with run_lock(args.out):
            verify_fill(sources, args.out)
    s = prepare(args, args.mode == "pilot")
    if args.mode == "check":
        shape, _, ids, expected = domain()
        print(f"{len(s['keys'])} CBRA tiles; {len(s['eu'])} EULUC tiles; "
              f"{len(ids)} cells, roof {expected.sum(dtype='float64')/1e6:.6f} km2; {shape}", flush=True)
        for key in s["keys"]:
            verify_tile_sources(s, key)
        missing = [k for k in s["keys"] if k not in s["eu"]
                   and k + ".tif" in s["inventory"]["euluc"]]
        require(not missing, f"Original EULUC tiles missing from upload: {missing[:20]}")
        for d in [DATES[1], DATES[2]]:
            example = terrain_path(s["terrain_sources"], d, (73.5, 40.0))
            terrain_words(example, (73.5, 40.0), d, np.array([73.75]), np.array([40.25]))
            require(example.exists(), example)
            print("Verified example header:", example)
        return
    execute(s, args.workers)


if __name__ == "__main__":
    main()
