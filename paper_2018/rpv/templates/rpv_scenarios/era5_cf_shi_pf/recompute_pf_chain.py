"""Isolate PF choice through the frozen eight-city assessment chain."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","GDAL_NUM_THREADS"):
    os.environ[key]="1"
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject,Resampling
from rasterio.transform import Affine

OUT=Path(__file__).resolve().parent
BASE=OUT.parents[1]
TEMPORAL=BASE/"NineCity_Daily_Dekad_FullChain_2018"
sys.path.insert(0,str(BASE/"uncertainty_bcd_common_baseline/code"))
from protocol import CITIES,TYPES,H,FROZEN,Weather,read_json,temporal_index,frozen_optimizer
ART=OUT/"PF"
MOD=Path("__ROOT_DRIVE_D__/PythonProjects/ShadowAnalysis/Main_truearea/Analysis/Comparison/Shi")
NPF=Path("__ROOT_DRIVE_N__/3.Analysis/PV_Potential/rebuild_ByShi/PV_original/National_1km_All_on_shi.tif")
ALIGNED=NPF.parents[1]/"PF/PF_aligned_shi2025_4820.tif"
CASES=["calibrated_4820","same_geometry_alpha1","ref12_lat_minus_10","ref12_lat"]
NEW={case:ART/f"PF_{case}.tif" for case in CASES[1:]}
METHODS=["dynamic","static"]

def module(name):
    spec=spec_from_file_location(name,MOD/f"{name}.py")
    obj=module_from_spec(spec)
    sys.modules[name]=obj
    spec.loader.exec_module(obj)
    return obj

def build():
    ART.mkdir(exist_ok=True)
    ref=module("rebuild_shi_PF_from_ref12")
    old=module("pf_map_align_shi2025")
    sums=dict.fromkeys(CASES,0.0)
    with rasterio.open(NPF) as src,rasterio.open(ALIGNED) as baseline:
        assert src.transform==baseline.transform and src.crs==baseline.crs and src.shape==baseline.shape
        profiles=src.profile.copy()
        profiles.update(dtype="float32",nodata=-9999,compress="deflate",predictor=3)
        from contextlib import ExitStack
        with ExitStack() as stack:
            outs={case:stack.enter_context(rasterio.open(p,"w",**profiles)) for case,p in NEW.items()}
            for _,window in src.block_windows(1):
                a=src.read(1,window=window)
                good=(a!=src.nodata)&np.isfinite(a)
                lat=src.transform.f+src.transform.e*(np.arange(window.height)+window.row_off+.5)
                lat=np.broadcast_to(lat[:,None],a.shape)
                factors={
                    CASES[0]:baseline.read(1,window=window)[good],
                    CASES[1]:old.pf_base_from_lat_tilt(lat[good],lat[good]).astype("float32"),
                    CASES[2]:ref.compute_pf_from_lat(lat[good],tilt_rule="lat_minus_10"),
                    CASES[3]:ref.compute_pf_from_lat(lat[good],tilt_rule="lat"),
                }
                for case,values in factors.items():
                    sums[case]+=np.dot(a[good].astype("float64"),values.astype("float64"))
                    if case in outs:
                        image=np.full(a.shape,-9999,dtype="float32")
                        image[good]=values
                        outs[case].write(image,1,window=window)
    (ART/"national_noPF_weighted_TWh.json").write_text(json.dumps({k:v/1e9 for k,v in sums.items()},indent=2))
    print("NATIONAL",sums,flush=True)

def city_run(city):
    result=ART/"cities"/city
    result.mkdir(parents=True,exist_ok=True)
    summary=result/"chain_values.csv"
    if summary.exists():
        return pd.read_csv(summary)
    org=FROZEN/"cities"/city
    cfg=read_json(org/"run_config_frozen.json")["config"]
    if city=="乌鲁木齐市":
        cfg["FEED_IN_TARIFF_CNY_PER_KWH"]=.250
    f=dict(np.load(org/"frozen_factors.npz"))
    codes=np.load(org/"group_codes.npy")
    shape=f["roof_area"].shape[1:]; ncells=int(np.prod(shape))
    typ=codes//ncells; unique,inverse=np.unique(codes%ncells,return_inverse=True)
    transform=Affine(*f["transform"][:6])
    weather=Weather(city,unique,shape,transform)
    area=f["roof_area"].ravel()[codes]
    bf=f["BF"].ravel()[codes]
    factors=[]
    for case,path in [(CASES[0],ALIGNED),*NEW.items()]:
        pf=np.zeros(shape,dtype="float32")
        with rasterio.open(path) as ras:
            reproject(rasterio.band(ras,1),pf,src_nodata=ras.nodata,dst_nodata=0,
                      dst_crs="EPSG:4326",dst_transform=transform,resampling=Resampling.nearest)
        if case==CASES[0]:
            np.testing.assert_allclose(pf.ravel()[unique],f["PF"].ravel()[unique],atol=1e-7,rtol=0)
        if np.any((pf.ravel()[unique]==0)&(f["PF"].ravel()[unique]>0)):
            raise ValueError((city,case,"unexpected PF support loss"))
        factors.append((f["DF"]*pf[None]*cfg["POWER_DENSITY_KW_M2"]).ravel()[codes])
    factors=np.asarray(factors)
    capacity=np.stack([np.bincount(typ,weights=area*k,minlength=4) for k in factors])
    partials=[]; reconstructed=np.zeros(len(codes))
    for task in read_json(FROZEN/"audit/patch_blueprints.json"):
        if task["city"]!=city:continue
        g=np.load(task["geometry"])
        complete=read_json(TEMPORAL/"patches"/task["site"]/"COMPLETE.json")
        positions=np.searchsorted(codes,g["group_codes"])
        assert np.array_equal(codes[positions],g["group_codes"])
        np.add.at(reconstructed,positions,np.bincount(g["group"],weights=g["area"],minlength=len(positions)))
        partials.append((positions,np.load(complete["array"],mmap_mode="r")))
    np.testing.assert_allclose(reconstructed,area,rtol=1e-10,atol=1e-5)
    gen=np.zeros((len(CASES),2,8760,4))
    phy=np.zeros((2,len(codes)),np.float64)
    stat=area*bf
    day_cache={}
    for i,t in enumerate(H):
        ghi,cf=weather.fields(i)
        if not(np.any(cf) or np.any(ghi)):continue
        k=temporal_index(t,representative=True)
        if k not in day_cache:
            if len(day_cache)>72: day_cache.clear()
            sun=np.zeros(len(codes))
            for pos,patch in partials:sun[pos]+=patch[k]
            day_cache[k]=sun
        sun=day_cache[k]
        ghi=ghi[inverse];cf=cf[inverse]
        phy[0]+=sun*ghi;phy[1]+=stat*ghi
        for n,fac in enumerate(factors):
            kwh=fac*cf
            gen[n,0,i]=np.bincount(typ,weights=sun*kwh,minlength=4)
            gen[n,1,i]=np.bincount(typ,weights=stat*kwh,minlength=4)
    physical=np.stack([np.bincount(typ,weights=p,minlength=4) for p in phy])
    b=np.load(BASE/"uncertainty_bcd_common_baseline/cities"/city/"annual_state.npz")
    np.testing.assert_allclose(gen[0],b["generation"][0],rtol=2e-8,atol=.005)
    np.testing.assert_allclose(physical,b["physical"][0],rtol=1e-10,atol=.02)
    np.testing.assert_allclose(capacity[0],b["capacity_kw"],rtol=2e-8,atol=.005)
    optimizer,_=frozen_optimizer()
    load=pd.read_csv(org/"hourly_load_2018.csv")
    prices=pd.read_csv(org/"retail_prices_used_2018.csv")
    records=[]
    for k,case in enumerate(CASES):
        for m,method in enumerate(METHODS):
            for j,name in enumerate(TYPES):
                profile=gen[k,m,:,j]
                best,_,_=optimizer["optimize_single_case"](
                    cfg,name,profile,load[f"load_{name}_kWh"].to_numpy(),prices[name].to_numpy(),capacity[k,j])
                assert best["feasible"]==1
                records.append(dict(city=city,scenario=case,method=method,type=name,
                                    physical=physical[m,j],technical=profile.sum(),
                                    deployable=best["total_generation_kWh"],net_revenue=best["vos_total_cny_per_year"],
                                    annual_income=best["annual_revenue_cny"],theta=best["theta"],
                                    installed_capacity=best["installed_kw"],capacity_kw=capacity[k,j]))
    np.savez_compressed(result/"hourly_generation.npz",generation=gen,capacity_kw=capacity,physical=physical,scenarios=CASES)
    data=pd.DataFrame(records)
    data.to_csv(summary,index=False,encoding="utf-8-sig")
    print("CITY_COMPLETE",city,flush=True)
    return data

def summarize(data):
    totals=data.drop(columns="theta").groupby(["city","scenario","method"],as_index=False).sum(numeric_only=True)
    totals["type"]="total"
    pooled=pd.concat([data.drop(columns="theta"),totals]).groupby(["scenario","method","type"],as_index=False).sum(numeric_only=True)
    pooled["city"]="Overall"
    data=pd.concat([data,totals,pooled])
    data.to_csv(ART/"absolute_results.csv",index=False,encoding="utf-8-sig")
    w=data.melt(id_vars=["city","scenario","method","type"],value_vars=["physical","technical","deployable","net_revenue"],
                var_name="stage",value_name="value")
    w=w.pivot(index=["city","scenario","type","stage"],columns="method",values="value").reset_index()
    w["DR"]=100*(w.static-w.dynamic)/w.dynamic
    old=w[w.scenario.eq(CASES[0])][["city","type","stage","DR","dynamic"]]
    w=w.merge(old,on=["city","type","stage"],suffixes=("","_baseline"))
    w["DR_change_pp"]=w.DR-w.DR_baseline
    w["dynamic_change_pct"]=100*(w.dynamic/w.dynamic_baseline-1)
    w.to_csv(ART/"four_stage_DR_comparison.csv",index=False,encoding="utf-8-sig")
    print(w[w.city.eq("Overall")&w.type.eq("total")].to_string(index=False),flush=True)

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if not (ART/"national_noPF_weighted_TWh.json").exists():build()
    with ProcessPoolExecutor(max_workers=3) as pool:
        frames=list(pool.map(city_run,[c for c in CITIES if c!="四平市"]))
    summarize(pd.concat(frames,ignore_index=True))


