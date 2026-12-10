"""Reintegrate paired national technical PV with the archived representative-day roof areas."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta
from hashlib import sha256
from pathlib import Path
import json, os, sys
os.environ["GDAL_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"

import numpy as np
import pandas as pd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject,Resampling

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=HERE/"national_fast"
PREV=Path("__ROOT_DRIVE_N__/3.Analysis/PV_Potential/National_Ours_Dynamic_Technical_from_CF_TypeArea/ours")
AREA=Path("__ROOT_DRIVE_N__/2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v4_utc_EULUC4_GUB_use255_stream/OverallArea")
REB=Path("__ROOT_DRIVE_N__/3.Analysis/Comparison/Shi et.al.,2025/RebuildResults_v2")
PF=Path("__ROOT_DRIVE_N__/3.Analysis/PV_Potential/rebuild_ByShi/PF/PF_aligned_shi2025_4820.tif")
OLD=Path("__ROOT_DRIVE_N__/2.Statistic/Capacity/CF_maps")
NEW=HERE.parent/"CF_maps_ERA5_t2m_2018"
TYPES=["rural","urban_residential","industry","public"]
REF=PREV/"technical/1000m/tech_ours_dynamic_total_1000m.tif"
OLD_S=ROOT/"national_static_technical_rebuild/tech_static_rebuild_classified_total_2018.tif"
DENS=Path("__ROOT_DRIVE_N__/2.Statistic/RoofArea/National_1km.tif")

def read_aligned(path,profile,band=1,resampling=Resampling.nearest):
    with rasterio.open(path) as ds:
        same=(ds.shape==(profile["height"],profile["width"]) and ds.crs==profile["crs"] and ds.transform==profile["transform"])
        if same:a=ds.read(band)
        else:
            with WarpedVRT(ds,crs=profile["crs"],transform=profile["transform"],width=profile["width"],height=profile["height"],
                           resampling=resampling,nodata=-9999) as vrt:a=vrt.read(band)
    return np.maximum(np.nan_to_num(a,nan=0.0,posinf=0.0,neginf=0.0),0)

def groups():
    old={p.name for p in OLD.glob("2018*_CF.tif")}
    new={p.name for p in NEW.glob("2018*_CF.tif")}
    assert old==new and len(new)==5892
    bins=defaultdict(list)
    for name in sorted(new):
        dt=datetime.strptime(name[:10],"%Y%m%d%H")
        local=dt+timedelta(hours=8)
        if local.year!=2018:continue
        rep=(5,15,25)[min((local.day-1)//10,2)]
        bins[(local.month,rep,dt.hour)].append(name)
    assert sum(map(len,bins.values()))==5891
    return sorted(bins.items())

def paired_native(job):
    key,files=job
    native={}
    for name in files:
        with rasterio.open(OLD/name) as a,rasterio.open(NEW/name) as b:
            assert a.shape==b.shape and a.transform==b.transform and a.crs==b.crs
            vals=np.array([a.read(1),b.read(1)])
            bad=(vals<0)|~np.isfinite(vals)
            # Never commute resampling across differing NoData patterns.
            masks=np.ascontiguousarray(bad)
            signature=sha256(np.packbits(masks).tobytes()).digest()
            if not np.any(vals>0):continue
            if signature not in native:native[signature]=(np.zeros(vals.shape,dtype=np.float64),masks)
            accum,_=native[signature]
            accum+=np.where(bad,0,vals)
    return key,native

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    with rasterio.open(REF) as ref,rasterio.open(next(NEW.glob("*_CF.tif"))) as src:
        profile=ref.profile.copy()
        yy,xx=np.where((read_aligned(REF,profile)>0)|(read_aligned(OLD_S,profile)>0)|(read_aligned(REB/"deployable_roof_area_1km.tif",profile)>0))
        height,width=ref.shape
        old_d=read_aligned(REF,profile)[yy,xx]
        old_s=read_aligned(OLD_S,profile)[yy,xx]
        fixed=(old_d>1e-8)&(old_s>1e-8)&(read_aligned(DENS,profile)[yy,xx]>1e-8)
        assert fixed.sum()==2260651
        factors=np.stack([read_aligned(PREV/f"mid_products/shared_factor_{t}_1km.tif",profile)[yy,xx] for t in TYPES])
        stat_area=read_aligned(REB/"deployable_roof_area_1km.tif",profile)[yy,xx]
        pf=np.minimum(read_aligned(PF,profile,resampling=Resampling.bilinear)[yy,xx],1)
        stat_factor=stat_area*pf*.168
        dynamic=np.zeros((2,4,len(yy)),dtype=np.float64)
        cf_sum=np.zeros((2,len(yy)),dtype=np.float64)
        sc=src.transform
        xx_cf=(ref.transform.c+(xx+.5)*ref.transform.a-sc.c)/sc.a-.5
        yy_cf=(ref.transform.f+(yy+.5)*ref.transform.e-sc.f)/sc.e-.5
        ix=np.floor(xx_cf).astype(np.int32)
        iy=np.floor(yy_cf).astype(np.int32)
        nx=np.floor(xx_cf+.5).astype(np.int32)
        ny=np.floor(yy_cf+.5).astype(np.int32)
        fx=xx_cf-ix
        fy=yy_cf-iy
        native_shape=src.shape
        corners=[]
        for di,dj,w in [(0,0,(1-fy)*(1-fx)),(0,1,(1-fy)*fx),(1,0,fy*(1-fx)),(1,1,fy*fx)]:
            ry=iy+di; rx=ix+dj
            support=(ry>=0)&(ry<native_shape[0])&(rx>=0)&(rx<native_shape[1])
            corners.append((ry.clip(0,native_shape[0]-1)*native_shape[1]+rx.clip(0,native_shape[1]-1),
                            np.where(support,w,0.0)))
        center_supported=(nx>=0)&(nx<native_shape[1])&(ny>=0)&(ny<native_shape[0])
        center=ny.clip(0,native_shape[0]-1)*native_shape[1]+nx.clip(0,native_shape[1]-1)
        def warp_sparse(arr,masks):
            acc=np.zeros((2,len(yy)),np.float64)
            weights=acc.copy()
            arr=arr.reshape(2,-1)
            masks=masks.reshape(2,-1)
            for pos,w in corners:
                ww=w*(~masks[:,pos])
                acc+=arr[:,pos]*ww
                weights+=ww
            valid=center_supported[None,:]&~masks[:,center]&(weights>0)
            return np.divide(acc,weights,out=np.zeros_like(acc),where=valid).astype(np.float32)
        # Match GDAL on actual old and ERA5 hourly arrays before using sparse interpolation.
        for hour in ["2018010106","2018010509","2018062904","2018123105"]:
            pair=[]
            for dirname in [OLD,NEW]:
                with rasterio.open(dirname/f"{hour}_CF.tif") as ds:pair.append(ds.read(1))
            pair=np.stack(pair)
            dense=np.empty((2,height,width),np.float32)
            reproject(pair,dense,src_transform=src.transform,src_crs=src.crs,src_nodata=-9999.,
                      dst_transform=ref.transform,dst_crs=ref.crs,dst_nodata=0.,resampling=Resampling.bilinear,num_threads=2)
            check=warp_sparse(pair,pair<0)
            np.testing.assert_allclose(check,dense[:,yy,xx],rtol=0,atol=2e-7)
        def select(path,bands):
            with rasterio.open(path) as ds:
                if ds.shape==(height,width) and ds.transform==profile["transform"] and ds.crs==profile["crs"]:
                    a=ds.read(bands)[...,yy,xx]
                else:
                    a=read_aligned(path,profile,band=bands)[...,yy,xx]
            return np.where(np.isfinite(a)&(a>0),a,0)
        def group_all(job):
            (month,rep,hour),native=paired_native(job)
            if not native:return None
            grid_cf=np.zeros((2,len(yy)),dtype=np.float64)
            for accum,mask in native.values():
                grid_cf+=warp_sparse(accum,mask)
            folder=AREA/str(month)/str(rep)
            tp=folder/f"{hour:02d}_type_area_4band.tif"
            if not tp.exists():tp=folder/f"{hour:02d}_type_area.tif"
            bands=select(tp,[1,2,3,4])
            valid=select(folder/f"{hour:02d}_valid_area.tif",1)
            sum_type=bands.sum(axis=0,dtype=np.float32)
            over=sum_type>valid
            bands[:,over]*=valid[over]/sum_type[over]
            return grid_cf,bands
        jobs=groups()
        with ThreadPoolExecutor(max_workers=6) as workers:
            for start in range(0,len(jobs),8):
                for gathered in workers.map(group_all,jobs[start:start+8]):
                    if gathered is None:continue
                    grid_cf,bands=gathered
                    cf_sum+=grid_cf
                    for i in range(2):
                        dynamic[i]+=grid_cf[i,None,:]*(bands*factors)
                if start%24==0:print("NATIONAL",min(start+8,len(jobs)),len(jobs),flush=True)
        static=cf_sum*stat_factor
        dt=dynamic.sum(axis=1)
        original_cf=read_aligned(PREV/"mid_products/annual_cf_sum_1km.tif",profile)[yy,xx]
        checks={"matched_local_hours":5891,"frozen_common_pixels":int(fixed.sum()),
                "old_dynamic_recomputed_TWh":float(dt[0,fixed].sum()/1e9),"old_dynamic_archived_TWh":float(old_d[fixed].sum(dtype=np.float64)/1e9),
                "old_static_recomputed_TWh":float(static[0,fixed].sum()/1e9),"old_static_archived_TWh":float(old_s[fixed].sum(dtype=np.float64)/1e9),
                "old_cf_max_abs_on_frozen_mask":float(abs(cf_sum[0,fixed]-original_cf[fixed]).max())}
        # Record the independent archived control comparison alongside the paired result.
        for kind in ("dynamic","static"):
            a=checks[f"old_{kind}_recomputed_TWh"]; b=checks[f"old_{kind}_archived_TWh"]; checks[f"old_{kind}_control_difference_TWh"]=a-b; checks[f"old_{kind}_control_difference_pct"]=100*(a/b-1)
        rows=[]
        for scope,m in [("paper_fixed_common_positive",fixed),("archived_union_plus_static_area",np.ones(len(yy),bool))]:
            for i,name in enumerate(["archived_CF","ERA5_t2m"]):
                for method,maps,base in [("dynamic",dt[i],dt[0]),("static",static[i],static[0])]:
                    rows.append(dict(scope=scope,scenario=name,method=method,TWh=maps[m].sum()/1e9,
                                     change_pct=100*(maps[m].sum()/base[m].sum()-1),cells=int((maps[m]>0).sum())))
            for name,i in [("archived_CF",0),("ERA5_t2m",1)]:
                rows.append(dict(scope=scope,scenario=name,method="DR_pct",TWh=np.nan,DR_pct=100*(static[i,m].sum()/dt[i,m].sum()-1)))
        df=pd.DataFrame(rows)
        df.to_csv(OUT/"national_technical_comparison.csv",index=False,encoding="utf-8-sig")
        (OUT/"control_checks.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
        output=profile.copy();output.update(dtype="float32",count=1,nodata=-9999.,compress="deflate",predictor=3,
                                              tiled=True,blockxsize=256,blockysize=256)
        for label,values in [("dynamic",dt[1]),("static",static[1]),("annual_cf_sum",cf_sum[1])]:
            a=np.full((height,width),-9999,dtype=np.float32)
            a[yy,xx]=values.astype(np.float32)
            with rasterio.open(OUT/f"ERA5_{label}_1km.tif","w",**output) as ds:
                ds.write(a,1)
        print(df.to_string(index=False),checks,flush=True)

if __name__=="__main__":
    main()


