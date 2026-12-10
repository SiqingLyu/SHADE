"""Run the 2018 full-paper national refresh once the transferred release is complete."""
import hashlib
import json
import msvcrt
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

CODE = Path(__file__).resolve().parent
OUT = CODE.parent
AREA = Path("__ROOT_DRIVE_M__/OverallArea")
TZ = timezone(timedelta(hours=8))
START = datetime(2026, 11, 30, 4, 58, 11, tzinfo=TZ)
DATES = [(m,d) for m in range(1,13) for d in (5,15,25)]
KINDS = ("valid_area", "type_area_4band", "mechanism_area_4band")
FILES = {f"{h:02}_{k}.tif" for h in range(24) for k in KINDS}
ROOF_SHA = "ce1c6d0f6f8b8e49d5636023573ba63b14c8f1dc13f480e2daf8e11140d4843c"

def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def save(p, data):
    tmp = p.with_suffix(".writing")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp,p)

def status(stage, **info):
    save(OUT/"progress.json", dict(stage=stage, pid=os.getpid(), time=datetime.now(TZ).isoformat(), **info))

def verified():
    cache_path = OUT/"qa/verified_transfer.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    while True:
        pending = []
        expectations = {}
        try:
            for m,d in DATES:
                folder = AREA/str(m)/str(d)
                with (folder/"day.json").open(encoding="utf-8") as f:
                    meta=json.load(f)
                if (meta["date_bjt"]!=f"2018-{m:02}-{d:02}" or meta["cells"]!=2260409
                        or abs(meta["roof_m2"]-68969080094.99594)>500
                        or meta["missing_building_m2"]!=0 or meta["missing_terrain_m2"]!=0
                        or set(meta["files_sha256"])!=FILES):
                    raise ValueError(f"Unexpected daily manifest: {folder}")
                for name,h in meta["files_sha256"].items():
                    expectations[folder/name]=h
            expectations[AREA/"Annual/2018_roof_area_total.tif"]=ROOF_SHA
            pending=[str(p) for p in expectations if not p.is_file()]
            if not pending:
                for i,(p,h) in enumerate(expectations.items(),1):
                    stat=p.stat()
                    sig=[stat.st_size,stat.st_mtime_ns,h]
                    if cache.get(str(p)) != sig:
                        actual=sha(p)
                        after=p.stat()
                        if actual!=h or (after.st_size,after.st_mtime_ns)!=tuple(sig[:2]):
                            pending.append(str(p))
                        else:
                            cache[str(p)]=sig
                    if i%36==0:
                        status("verifying_download",checked=i,total=len(expectations),pending=len(pending))
                        save(cache_path,cache)
                save(cache_path,cache)
                if not pending:
                    save(OUT/"qa/download_accepted.json",dict(root=str(AREA),days=36,hourly_files=2592,
                         annual_baseline_sha256=ROOF_SHA,manifests={f"{m:02}_{d:02}":sha(AREA/str(m)/str(d)/"day.json") for m,d in DATES}))
                    return
        except (OSError,KeyError,ValueError) as exc:
            pending.append(str(exc))
        status("waiting_for_download",details=pending[:6],pending_count=len(pending),retry_seconds=300)
        time.sleep(300)

def run():
    for sub in ("qa","raster","periods","source_data","numbers","figures"):
        (OUT/sub).mkdir(exist_ok=True)
    pipeline=[
        ("integrate.py",[]),("national_final.py",[]),("strata.py",[]),("fig12.py",["1"]),("fig12.py",["2"]),
        ("fig4_si8.py",["fig4"]),("fig4_si8.py",["si8"]),("deck.py",[]),("export.py",[]),
        ("handoff.py",[])]
    if len(sys.argv)>1:
        resume=sys.argv[1:]
        names=[":".join([script,*args]) for script,args in pipeline]
        if len(resume)!=2 or resume[0]!="--resume" or resume[1] not in names[3:]:
            raise ValueError("Use --resume followed by a plotting or handoff stage from the pipeline")
        assert all((OUT/"periods"/f"{m:02}_{d:02}"/"accepted.json").is_file() for m,d in DATES)
        assert (OUT/"qa/download_accepted.json").is_file() and (OUT/"qa/strata_inputs.json").is_file()
        pipeline=pipeline[names.index(resume[1]):]
    else:
        status("scheduled",not_before=START.isoformat(),source=str(AREA))
        while (remaining:=(START-datetime.now(TZ)).total_seconds())>0:
            time.sleep(min(60,remaining))
        verified()
    for script,args in pipeline:
        status("processing",script=script,args=args)
        print(datetime.now(TZ).isoformat(),script,args,flush=True)
        subprocess.run([sys.executable,"-B","-u",str(CODE/script),*args],cwd=OUT,check=True)
    status("complete",accepted=str(OUT/"qa/acceptance.json"))

if __name__=="__main__":
    with (OUT/".process.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            sys.exit("Another refresh is active")
        try:
            os.environ.update(PYTHONIOENCODING="utf-8",PYTHONDONTWRITEBYTECODE="1",
                              OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MPLBACKEND="Agg")
            run()
        except BaseException:
            status("failed",error=traceback.format_exc())
            raise

