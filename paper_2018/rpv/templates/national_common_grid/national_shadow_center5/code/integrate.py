"""Integrate the transferred representative days against the actual 2018 hourly GHI and CF."""
from collections import defaultdict
from datetime import date, datetime, timedelta
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject,Resampling
from job import AREA,DATES,OUT,save,sha
from eligibility import weights,masks,sums

OLD=OUT.parent/"national_aggregation/national_results_2260409_cells"
SOURCE=OLD/"source_data"
DF=Path("__ROOT_DRIVE_N__/3.Analysis/PV_Potential/National_Ours_Dynamic_Technical_from_CF_TypeArea/ours/mid_products")
GHI=Path("__ROOT_DRIVE_N__/1.SourceData/SunRadiaton/stage2_results_CBRAROI")
TYPES=("rural","urban_residential","industry","public")

def met_field(files,utc,cf,profile,rows,cols):
    # Linear interpolation commutes with addition only when native validity masks match.
    groups={}
    for path in files:
        with rasterio.open(path) as ds:
            grid=(ds.shape,ds.transform,ds.crs,ds.nodata)
            a=ds.read(utc+1 if ds.count>=24 else 1)
        if not groups:
            first=grid
        assert grid==first and np.isfinite(a).all(),path
        valid=(a!=grid[-1]) if cf else np.ones(a.shape,bool)
        if cf:
            assert np.all((a[valid]>=0)&(a[valid]<=1)),path
        a=np.where(valid & (a>0),a,0)
        key=valid.tobytes() if cf else b"all"
        if key not in groups:
            groups[key]=(valid,np.zeros(a.shape,dtype=float))
        groups[key][1][:]+=a
    out=np.zeros(len(rows))
    for valid,a in groups.values():
        tr,crs,nd=first[1:]
        if cf:a[~valid]=-9999.
        dest=np.zeros((profile["height"],profile["width"]),dtype="float32")
        reproject(a,dest,src_transform=tr,src_crs=crs,src_nodata=-9999. if cf else None,
                  dst_transform=profile["transform"],dst_crs=profile["crs"],dst_nodata=0.,
                  resampling=Resampling.bilinear if cf else Resampling.nearest,num_threads=3,warp_mem_limit=160)
        field=dest[rows,cols]
        out+=np.where(np.isfinite(field)&(field>0),field,0)
    return out if cf else out*.001

def main():
    from job import status
    with np.load(SOURCE/"national_analysis_index.npz") as g:r,c=g["row"],g["col"]
    with rasterio.open(AREA/"Annual/2018_roof_area_total.tif") as ds:
        profile=ds.profile;roof=ds.read(1)[r,c].astype(float)
    def read(path,band=1):
        with rasterio.open(path) as ds:
            assert ds.transform==profile["transform"] and ds.crs==profile["crs"] and ds.shape==(profile["height"],profile["width"]),path
            v=ds.read(band)[r,c]
            assert np.isfinite(v).all() and np.all(v>=0),path
        return v
    dfs=[read(DF/f"DF_{t}_1km.tif").astype(float) for t in TYPES]
    schemes=pd.read_csv(SOURCE/"class_and_scenario_sources.csv").set_index("scenario").drop("submitted")
    pf={key:read(s.PF).astype(float) for key,s in schemes.iterrows()}
    assert all((v<=1).all() for v in pf.values())
    periods=defaultdict(lambda:defaultdict(list))
    for p in sorted(GHI.glob("2018*.tif")):
        u=datetime.strptime(p.stem,"%Y%m%d%H");local=u+timedelta(hours=8)
        if local.year==2018:periods[local.month,(5,15,25)[min((local.day-1)//10,2)]][u.hour].append(p)
    assert sum(len(v) for h in periods.values() for v in h.values())==5891 and set(periods)==set(DATES)
    sources=[("GHI",str(p)) for h in periods.values() for v in h.values() for p in v]
    radiation_paths=[p for _,p in sources]
    for key,s in schemes.iterrows():
        sources.extend((key,str(Path(s.hourly_CF)/(Path(p).stem+"_CF.tif"))) for p in radiation_paths)
    stamps=[]
    for key,p in sources:
        st=Path(p).stat();stamps.append((key,p,st.st_size,st.st_mtime_ns))
    for p in [*(DF/f"DF_{t}_1km.tif" for t in TYPES),*map(Path,schemes.PF),SOURCE/"national_analysis_index.npz"]:
        stamps.append(("fixed",str(p),p.stat().st_size,p.stat().st_mtime_ns))
    info=OUT/"qa/weather_inputs.csv"
    pd.DataFrame(stamps,columns=["kind","path","bytes","mtime_ns"]).to_csv(info,index=False,encoding="utf-8-sig")
    science=[sha(info),sha(Path(__file__)),sha(Path(__file__).with_name("eligibility.py")),sha(OUT/"qa/download_accepted.json")]
    status("preparing_solar_eligibility",periods=36)
    g=weights(roof)
    # Use interiors of 1 km grids to avoid assigning a neighbour tile's roof to the Beijing test.
    from eligibility import PACKAGE
    bj=json.loads((PACKAGE/"roof_area_2018_v3/grids.json").read_text("utf-8"))["116p0_39p8"]
    gt=rasterio.Affine(*bj["transform"][:6])
    west,south,east,north=rasterio.transform.array_bounds(*bj["shape"],gt)
    tr=profile["transform"]
    x=tr.c+c*tr.a;y=tr.f+r*tr.e
    beijing=(x>=west)&(x+tr.a<=east)&(y<=north)&(y+tr.e>=south)
    assert beijing.any()
    verified_files=json.loads((OUT/"qa/verified_transfer.json").read_text("utf-8"))
    accepted=json.loads((OUT/"qa/download_accepted.json").read_text("utf-8"))
    def check_date(m,d):
        folder=AREA/str(m)/str(d)
        manifest=folder/"day.json"
        assert sha(manifest)==accepted["manifests"][f"{m:02}_{d:02}"],manifest
        for name in json.loads(manifest.read_text("utf-8"))["files_sha256"]:
            p=folder/name;st=p.stat()
            assert verified_files[str(p)][:2]==[st.st_size,st.st_mtime_ns],f"Transferred file changed after verification: {p}"
    keys=("theory","joint_observed","building_sunlit","terrain_shadow","overlap_shadow",
          "terrain_sunlit","both_eligible","building_eligible","terrain_eligible",*schemes.index)
    national={k:np.zeros(len(r)) for k in keys}
    for block,(m,d) in enumerate(DATES,1):
        src=AREA/str(m)/str(d); output=OUT/"periods"/f"{m:02}_{d:02}"
        check_date(m,d)
        output.mkdir(exist_ok=True); target=output/"energy_kWh.npz"; receipt=output/"accepted.json"
        contract=[*science,sha(src/"day.json")]
        if receipt.exists() and target.exists():
            rec=json.loads(receipt.read_text())
            if rec["contract"]==contract and rec["sha256"]==sha(target):
                with np.load(target) as z:
                    for k in keys:national[k]+=z[k]
                continue
        bmask,tmask=masks(g,date(2018,m,d));acc={k:np.zeros(len(r)) for k in keys}
        diagnostics=[]
        for utc in range(24):
            status("integrating",period=block,total=36,month=m,day=d,utc_hour=utc)
            name=f"{utc:02}"; bit=1<<((utc+8)%24)
            joint=read(src/(name+"_valid_area.tif")).astype(float)
            geometric=src/(name+"_mechanism_area_4band.tif")
            bs,ts,ov,common=(read(geometric,i).astype(float) for i in range(1,5))
            eb=sums(g,bmask,bit,len(r));et=sums(g,tmask,bit,len(r))
            common_check=sums(g,bmask&tmask,bit,len(r))
            np.testing.assert_allclose(common_check,common,rtol=2e-7,atol=.12)
            assert np.all(ts<=et+.12) and np.all(bs<=eb+.12)
            typed=src/(name+"_type_area_4band.tif")
            suitable=np.zeros(len(r));total=np.zeros(len(r))
            for i,df in enumerate(dfs,1):
                a=read(typed,i);suitable+=a*df;total+=a
            np.testing.assert_allclose(total,joint,rtol=2e-7,atol=.12)
            over=total>joint;suitable[over]*=joint[over]/total[over];suitable*=.168
            paths=periods[m,d].get(utc,[])
            if not paths:continue
            flux=met_field(paths,utc,False,profile,r,c)
            # Terrain omission uses actual eligible-but-shaded roofs. The product's band 3
            # independently measures geometric overlap only at mutually eligible solar angles.
            for k,v in zip(keys[:9],(roof,joint,bs,np.maximum(et-ts,0),ov,ts,common,eb,et)):
                acc[k]+=flux*v
            loss=flux*(roof-joint)
            eps=flux*(bs-joint-np.maximum(et-ts,0)+ov)
            diagnostics.append(dict(utc=utc,weather_hours=len(paths),loss_kWh=loss.sum(),signed_epsilon_kWh=eps.sum(),
                absolute_epsilon_kWh=np.abs(eps).sum(),max_grid_abs_epsilon_kWh=abs(eps).max(),
                beijing_interior_cells=int(beijing.sum()),beijing_signed_epsilon_kWh=eps[beijing].sum(),
                beijing_loss_kWh=loss[beijing].sum(),beijing_max_grid_abs_epsilon_kWh=abs(eps[beijing]).max(),
                max_common_gate_area_error_m2=abs(common-common_check).max()))
            for key,s in schemes.iterrows():
                cf=met_field([Path(s.hourly_CF)/(p.stem+"_CF.tif") for p in paths],utc,True,profile,r,c)
                acc[key]+=pf[key]*cf*suitable
        check_date(m,d)
        pd.DataFrame(diagnostics).to_csv(output/"hourly_checks.csv",index=False)
        temp=target.with_suffix(".tmp.npz");np.savez(temp,**acc);os.replace(temp,target)
        save(receipt,dict(contract=contract,sha256=sha(target)))
        for k in keys:national[k]+=acc[k]
    for k,v in national.items():
        tif=OUT/"raster"/(k+".tif");array=np.full((profile["height"],profile["width"]),-9999.,dtype="float32")
        array[r,c]=v
        with rasterio.open(tif,"w",**dict(profile,count=1,dtype="float32",nodata=-9999.,compress="deflate",predictor=3)) as ds:
            ds.write(array,1);ds.update_tags(units="kWh",domain_cells=len(r))
    print("Integrated 36 periods and 5,891 hourly weather steps",flush=True)

if __name__=="__main__":
    with rasterio.Env(GDAL_CACHEMAX=180000000):main()

