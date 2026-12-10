"""Recompute the archived GHI-to-CF chain using hourly ERA5 t2m."""
import argparse
import concurrent.futures
import csv
from functools import lru_cache
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

for setting in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","GDAL_NUM_THREADS"):
    os.environ[setting]="1"
sys.dont_write_bytecode=True
import netCDF4
import numpy as np
import pandas as pd
import pvlib
import rasterio
from rasterio.windows import Window

OUT=Path(__file__).resolve().parent
SRC=Path("__ROOT_DRIVE_D__/PythonProjects/ShadowAnalysis/Main_truearea/Statistics/PV/CF/CapacityFactorMap.py")
GHI=Path("__ROOT_DRIVE_N__/1.SourceData/SunRadiaton/stage2_results_CBRAROI")
NC=Path("__ROOT_DRIVE_N__/2.Statistic/Capacity/temp2m/ERA5_aux_2018.nc")
OLD=Path("__ROOT_DRIVE_N__/2.Statistic/Capacity/CF_maps")
CF=OUT/"CF_maps_ERA5_t2m_2018"
STAGE=OUT/"cf_run"
STATE={}

def load_original(path):
    spec=importlib.util.spec_from_file_location("user_cf_workflow",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def fast_spa(time,latitude,longitude):
    # The source passes the same UTC timestamp for every pixel in a window.
    # SPA common terms are calculated once and broadcast across coordinates.
    unix=np.array([time[0].value/1e9],dtype=np.float64)
    _,zenith,_,_,azimuth,_=pvlib.spa.solar_position_numpy(
        unix, latitude, longitude, 0, 1013.25,12,67.0,0.5667,1)
    return pd.DataFrame({"zenith":zenith,"azimuth":azimuth})

def pvsyst_cell(poa_global,temp_air,wind_speed,surface_tilt=None):
    cell=pvlib.temperature.pvsyst_cell(poa_global=poa_global,temp_air=temp_air,wind_speed=wind_speed)
    return np.where(poa_global<=0,temp_air,cell)

def init():
    m=load_original(SRC)
    m.get_cell_temperature=pvsyst_cell
    v=pvlib.solarposition.spa_python
    # Validate the optimized call with the actual repeated-UTC source API.
    t=pd.DatetimeIndex(["2018-06-29 04:00:00+00:00"]*3)
    lat=np.array([24.75,35.25,49.25]); lon=np.array([90.,102.,119.])
    np.testing.assert_array_equal(v(t,lat,lon)[["zenith","azimuth"]].to_numpy(),fast_spa(t,lat,lon).to_numpy())
    pvlib.solarposition.spa_python=fast_spa
    ds=netCDF4.Dataset(NC)
    lat=ds["latitude"][:].data.astype(np.float64)
    lon=ds["longitude"][:].data.astype(np.float64)
    vt=ds["time"]
    timestamps=netCDF4.num2date(vt[:],vt.units,calendar=getattr(vt,"calendar","standard"))
    indices={t.strftime("%Y%m%d%H"):i for i,t in enumerate(timestamps)}
    assert len(indices)==8760 and np.all(np.diff(lat)==-.25) and np.all(np.diff(lon)==.25)
    STATE.update(m=m,ds=ds,lat=lat,lon=lon,indices=indices)

@lru_cache(maxsize=24)
def geometry(transform,width,height):
    xs=transform.c+(np.arange(width)+.5)*transform.a
    ys=transform.f+(np.arange(height)+.5)*transform.e
    gx=(xs-STATE["lon"][0])/.25
    gy=(STATE["lat"][0]-ys)/.25
    nx,ny=len(STATE["lon"]),len(STATE["lat"])
    dx=np.maximum(-gx,np.maximum(gx-(nx-1),0))*.25
    dy=np.maximum(-gy,np.maximum(gy-(ny-1),0))*.25
    xx=np.clip(gx,0,nx-1); yy=np.clip(gy,0,ny-1)
    col=np.minimum(xx.astype(int),nx-2)
    row=np.minimum(yy.astype(int),ny-2)
    return xs,ys,row,col,yy-row,xx-col,dy,dx

def compute(path):
    m=STATE["m"]
    path=Path(path)
    hour=path.stem
    # If a prior run was interrupted, this job overwrites only its own staged product.
    destination=CF/f"{hour}_CF.tif"
    scratch=CF/f"{hour}_CF.part"
    index=STATE["indices"][hour]
    dt=m.parse_datetime_from_name(str(path))
    t=np.ma.filled(STATE["ds"]["t2m"][index].astype(np.float64),np.nan)
    rowinfo={"utc":hour,"ERA5_index":index,"positive_GHI_pixels":0,
             "edge_extended_ERA5_pixels":0,"missing_ERA5_pixels":0,
             "baseline_overlap_nonzero":0,"CF_delta_sum":0.0,"CF_diff_max":0.0,
             "min_ERA5_C":None,"max_ERA5_C":None}
    with rasterio.open(path) as src, rasterio.open(OLD/f"{hour}_CF.tif") as ref:
        assert src.crs.to_epsg()==4326 and src.transform==ref.transform and src.shape==ref.shape
        assert src.transform.b==0 and src.transform.d==0
        xs,ys,rows,cols,wy,wx,dy,dx=geometry(src.transform,src.width,src.height)
        profile=src.profile.copy()
        profile.update(dtype="float32",count=1,nodata=-9999.,compress="deflate",
                       predictor=2,tiled=True,blockxsize=256,blockysize=256,zlevel=3)
        with rasterio.open(scratch,"w",**profile) as dst:
            dst.update_tags(AIR_TEMPERATURE="ERA5 hourly t2m",CELL_TEMPERATURE="PVsyst",
                            WIND_SPEED_M_S="1",TIME_BASIS="UTC",
                            ERA5_EDGE="nearest edge when within half an ERA5 grid cell")
            for y in range(0,src.height,m.BLOCK_SIZE):
                for x in range(0,src.width,m.BLOCK_SIZE):
                    sy=slice(y,min(y+m.BLOCK_SIZE,src.height))
                    sx=slice(x,min(x+m.BLOCK_SIZE,src.width))
                    win=Window(x,y,sx.stop-x,sy.stop-y)
                    ghi=src.read(1,window=win)
                    positive=np.isfinite(ghi)&(ghi>0)&(ghi!=src.nodata)
                    if np.any(positive):
                        cy=rows[sy,None]; cx=cols[None,sx]
                        yi=wy[sy,None]; xi=wx[None,sx]
                        ta=(1-yi)*((1-xi)*t[cy,cx]+xi*t[cy,cx+1])+yi*((1-xi)*t[cy+1,cx]+xi*t[cy+1,cx+1])
                        ta=ta.astype(np.float32)-273.15
                        beyond=np.maximum(dy[sy,None],dx[None,sx])
                        if np.any(positive&(beyond>.12500001)) or not np.isfinite(ta[positive]).all():
                            raise ValueError(f"{hour}: ERA5 t2m does not cover positive irradiance pixels")
                        rowinfo["positive_GHI_pixels"]+=int(positive.sum())
                        rowinfo["edge_extended_ERA5_pixels"]+=int((positive&(beyond>0)).sum())
                        lo,hi=float(ta[positive].min()),float(ta[positive].max())
                        prevlo,prevhi=rowinfo["min_ERA5_C"],rowinfo["max_ERA5_C"]
                        rowinfo["min_ERA5_C"]=lo if prevlo is None else min(lo,prevlo)
                        rowinfo["max_ERA5_C"]=hi if prevhi is None else max(hi,prevhi)
                    else:
                        ta=np.zeros(ghi.shape,np.float32)
                    lon,lat=np.meshgrid(xs[sx],ys[sy])
                    new=m.compute_cf_window(ghi,lon,lat,dt,src.nodata,ta)
                    assert np.isfinite(new).all() and np.all((new==-9999)|((new>=0)&(new<=1)))
                    old=ref.read(1,window=win)
                    valid=(old>=0)&(new>=0)&((old>0)|(new>0))
                    delta=new[valid].astype(np.float64)-old[valid]
                    rowinfo["baseline_overlap_nonzero"]+=int(valid.sum())
                    rowinfo["CF_delta_sum"]+=float(delta.sum())
                    if len(delta):
                        rowinfo["CF_diff_max"]=max(rowinfo["CF_diff_max"],float(np.abs(delta).max()))
                    dst.write(new,1,window=win)
    os.replace(scratch,destination)
    return rowinfo

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    a=parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    CF.mkdir(exist_ok=True)
    STAGE.mkdir(exist_ok=True)
    paths=sorted(GHI.glob("2018*.tif"))
    assert len(paths)==5892 and {p.stem for p in paths}=={p.stem.removesuffix("_CF") for p in OLD.glob("2018*_CF.tif")}
    metadata={"source_script":str(SRC),"source_script_sha256":sha256(SRC.read_bytes()).hexdigest(),
              "GHI":str(GHI),"ERA5":str(NC),"archived_CF":str(OLD),"output_CF":str(CF),
              "GHI_hours":len(paths),"ERA5_hours":8760,"temperature_model":"PVsyst pvlib 0.13.0",
              "fixed_wind_m_per_s":1.0,"max_temperature_grid_extension_deg":.125}
    (STAGE/"inputs.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf-8")
    csv_path=STAGE/"hours.csv"
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8",newline="") as f:
            done={r["utc"] for r in csv.DictReader(f)}
        assert all((CF/f"{d}_CF.tif").is_file() for d in done)
    else:
        done=set()
    start=time.monotonic()
    print("Start",len(paths),len(done),flush=True)
    todo=[str(p) for p in paths if p.stem not in done]
    with csv_path.open("a",encoding="utf-8",newline="") as f, concurrent.futures.ProcessPoolExecutor(
            max_workers=a.workers,initializer=init) as pool:
        writer=None
        for i,result in enumerate(pool.map(compute,todo,chunksize=2),len(done)+1):
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(result))
                if not done:
                    writer.writeheader()
            writer.writerow(result)
            if i%32==0 or i in (1,len(paths)):
                f.flush()
                print(f"{i}/{len(paths)} CF rasters, last {result['utc']}, elapsed {time.monotonic()-start:.1f} s",flush=True)
    with csv_path.open(encoding="utf-8",newline="") as f:
        records=list(csv.DictReader(f))
    assert len(records)==len(paths)==len({r["utc"] for r in records})
    assert len(list(CF.glob("*_CF.tif")))==len(paths)
    result={"status":"complete","saved_CF_rasters":len(paths),
            "positive_GHI_pixels":sum(int(r["positive_GHI_pixels"]) for r in records),
            "edge_extended_ERA5_pixels":sum(int(r["edge_extended_ERA5_pixels"]) for r in records),
            "missing_ERA5_pixels":sum(int(r["missing_ERA5_pixels"]) for r in records),
            "max_abs_CF_change":max(float(r["CF_diff_max"]) for r in records),
            "seconds_this_execution":time.monotonic()-start}
    (STAGE/"complete.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result,flush=True)

if __name__=="__main__":
    main()

