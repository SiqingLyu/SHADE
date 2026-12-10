"""2018 annual-AC-yield optimal tilt; same Erbs/Perez/PVsyst/PVWatts chain.

Independent outputs only. Monthly 1-degree search caches avoid repeating work.
The accelerated algebra is checked against pvlib before production.
"""
import os,sys
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','GDAL_NUM_THREADS']:os.environ[k]='1'
os.environ['NUMBA_NUM_THREADS']='2'
sys.dont_write_bytecode=True
from pathlib import Path
import importlib.util,json,time,argparse
import csv
from datetime import datetime,timedelta
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import rasterio
import pvlib
from numba import njit,prange
OUT=Path(__file__).resolve().parent
PRE=OUT.parent/'era5_cf_shi_pf'
STAGE=OUT/'optimal_tilt';STAGE.mkdir(exist_ok=True)
CF=OUT/'CF_maps_optimal_2018';CF.mkdir(exist_ok=True)
CF_REF=OUT/'CF_maps_Shi_geometry_Jacobson2018';CF_REF.mkdir(exist_ok=True)
CF_LM=OUT/'CF_maps_latitude_minus10';CF_LM.mkdir(exist_ok=True)
CF_35=OUT/'CF_maps_fixed35';CF_35.mkdir(exist_ok=True)
GHI=Path('__ROOT_DRIVE_N__/1.SourceData/SunRadiaton/stage2_results_CBRAROI')
STATE={}
BETAS=np.arange(61,dtype=np.float64)

def init():
    spec=importlib.util.spec_from_file_location('previous_cf',PRE/'recompute_cf_era5.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old);old.init()
    with rasterio.open(next(GHI.glob('2018*.tif'))) as ds:
        tr=ds.transform;shape=ds.shape;profile=ds.profile.copy()
        xs,ys,r,c,wy,wx,dy,dx=old.geometry(tr,ds.width,ds.height)
    lon,lat=np.meshgrid(xs,ys)
    STATE.update(old=old,shape=shape,profile=profile,lon=lon.ravel(),lat=lat.ravel(),r=r,c=c,wy=wy,wx=wx,
        jacobson=np.clip(1.3793+lat.ravel()*(1.2011+lat.ravel()*(-.014404+lat.ravel()*.000080509)),0,60))
    if (STAGE/'city_cache_config.json').exists():
        config=json.loads((STAGE/'city_cache_config.json').read_text(encoding='utf-8'))
        STATE['city_cache_config']=config
        STATE['city_cache_arrays']={scheme:{city:np.load(path,mmap_mode='r+') for city,path in paths.items()} for scheme,paths in config['paths'].items()}
    for scheme in ['Shi_geometry_Jacobson2018','annual_yield_optimal_2018','latitude_minus10','fixed35']:
        path=OUT/'PF'/('native_capacity_weights_'+scheme+'.npy')
        if path.exists():STATE['weight_'+scheme]=np.load(path,mmap_mode='r')

def temperature(hour):
    o=STATE['old'];t=np.ma.filled(o.STATE['ds']['t2m'][o.STATE['indices'][hour]].astype(np.float64),np.nan)
    r=STATE['r'][:,None];c=STATE['c'][None,:];wy=STATE['wy'][:,None];wx=STATE['wx'][None,:]
    a=(1-wy)*((1-wx)*t[r,c]+wx*t[r,c+1])+wy*((1-wx)*t[r+1,c]+wx*t[r+1,c+1])
    return (a.astype('float32')-np.float32(273.15)).ravel()

def features(hour,indices=None):
    with rasterio.open(GHI/(hour+'.tif')) as ds:g=ds.read(1).ravel().astype(np.float64);nodata=ds.nodata
    pos=np.flatnonzero(np.isfinite(g)&(g>0)&(g!=nodata))
    if indices is not None:pos=np.intersect1d(pos,indices,assume_unique=True)
    dt=datetime.strptime(hour,'%Y%m%d%H');ts=pd.Timestamp(dt,tz='UTC')
    _,zen,_,_,az,_=pvlib.spa.solar_position_numpy(np.array([ts.value/1e9]),STATE['lat'][pos],STATE['lon'][pos],0,1013.25,12,67.,.5667,1)
    up=zen<90;pos=pos[up];zen=zen[up];az=az[up];gg=g[pos]
    comp=pvlib.irradiance.erbs(gg,zen,dt.timetuple().tm_yday)
    dni=np.maximum(np.nan_to_num(comp['dni'],nan=0,posinf=0,neginf=0),0)
    dhi=np.maximum(np.nan_to_num(comp['dhi'],nan=0,posinf=0,neginf=0),0)
    am=pvlib.atmosphere.get_relative_airmass(zen)
    ex=float(pvlib.irradiance.get_extra_radiation(ts));z=np.deg2rad(zen)
    with np.errstate(divide='ignore',invalid='ignore'):
        delta=dhi*am/ex;eps=((dhi+dni)/dhi+1.041*z**3)/(1+1.041*z**3)
    bins=np.digitize(eps,(0,1.065,1.23,1.5,1.95,2.8,4.5,6.2));bins[np.isnan(eps)]=0;bins-=1
    f1c,f2c=pvlib.irradiance._get_perez_coefficients('allsitescomposite1990')
    f1c=np.vstack([f1c,[np.nan]*3]);f2c=np.vstack([f2c,[np.nan]*3])
    f1=np.maximum(f1c[bins,0]+f1c[bins,1]*delta+f1c[bins,2]*z,0)
    f2=f2c[bins,0]+f2c[bins,1]*delta+f2c[bins,2]*z
    cz=np.cos(z);sc=np.sin(z)*np.cos(np.deg2rad(az-180))
    ta=temperature(hour)[pos]
    assert np.isfinite(ta).all(),(hour,'missing ERA5 t2m')
    data=np.array([cz,sc,dni,.5*dhi*(1-f1),dhi*f1/np.maximum(cz,np.cos(np.deg2rad(85))),dhi*f2,.125*gg,ta],dtype=np.float64)
    return pos,np.ascontiguousarray(data),g

@njit(cache=False)
def ac_value(f,j,cs,sn):
    proj=max(f[0,j]*cs+f[1,j]*sn,0.)
    sky=max(f[3,j]*(1+cs)+f[4,j]*proj+f[5,j]*sn,0.)
    poa=f[2,j]*proj+sky+f[6,j]*(1-cs)
    if not np.isfinite(poa):return 0.
    # PVsyst defaults alpha_absorption=.9, module_efficiency=.1, u_c=29,u_v=0.
    tc=f[7,j]+poa*.81/29.
    z=poa*.001*(1-.003*(tc-25))
    if z<=0:return 0.
    # Algebraically identical to inverter.pvwatts; rated DC=1000, eta_nom=.96.
    pac=(.96/.9637)*(-.0162*z*z-.0059+.9858*z)
    return min(max(pac,0.),.96)*.86

@njit(parallel=True,cache=False)
def accumulate(sums,pos,f,cs,sn):
    for k in prange(len(cs)):
        for j in range(len(pos)):sums[k,pos[j]]+=ac_value(f,j,cs[k],sn[k])

@njit(cache=False)
def varying(pos,f,beta):
    vals=np.empty(len(pos),np.float64)
    for j in range(len(pos)):
        q=beta[pos[j]]*np.pi/180.
        vals[j]=ac_value(f,j,np.cos(q),np.sin(q))
    return vals

@njit(cache=False)
def diagnostic(pos,f,beta,weights):
    vals=np.empty(len(pos),np.float64);sums=np.zeros(5,np.float64)
    for j in range(len(pos)):
        q=beta[pos[j]]*np.pi/180.;cs=np.cos(q);sn=np.sin(q)
        proj=max(f[0,j]*cs+f[1,j]*sn,0.)
        sky=max(f[3,j]*(1+cs)+f[4,j]*proj+f[5,j]*sn,0.)
        poa=f[2,j]*proj+sky+f[6,j]*(1-cs)
        if not np.isfinite(poa):poa=0.
        tc=f[7,j]+poa*.81/29.;z=poa*.001*(1-.003*(tc-25))
        ac=0. if z<=0 else min(max((.96/.9637)*(-.0162*z*z-.0059+.9858*z),0.),.96)
        vals[j]=ac*.86;w=weights[pos[j]]
        sums[0]+=w*f[6,j]*.008  # GHI=8*ground; W->kW.
        sums[1]+=w*poa*.001
        sums[2]+=w*z
        sums[3]+=w*ac
        sums[4]+=w*vals[j]
    return vals,sums

def validate():
    init();checks=[]
    for hour in ['2018010106','2018010509','2018062904','2018123105']:
        pos,f,g=features(hour)
        keep=np.arange(0,len(pos),max(1,len(pos)//1300));ps=pos[keep];ff=np.ascontiguousarray(f[:,keep])
        m=STATE['old'].STATE['m'];ta=temperature(hour)[ps]
        dt=datetime.strptime(hour,'%Y%m%d%H')
        for beta in [0.,10.,35.,60.]:
            m.TILT_MODE='const';m.TILT_CONST_DEG=beta
            ref=m.compute_cf_window(g[ps],STATE['lon'][ps],STATE['lat'][ps],dt,temp_win_c=ta)
            ours=varying(np.arange(len(ps)),ff,np.full(len(ps),beta))
            diag_values,_=diagnostic(np.arange(len(ps)),ff,np.full(len(ps),beta),np.ones(len(ps)))
            np.testing.assert_array_equal(diag_values,ours)
            err=float(np.max(abs(ref-ours)))
            np.testing.assert_allclose(ours,ref,atol=2e-7,rtol=1e-6)
            checks.append(dict(hour=hour,beta=beta,samples=len(ps),max_error=err))
        m.TILT_MODE='lat'
    (STAGE/'pvlib_equivalence.json').write_text(json.dumps(dict(pvlib=pvlib.__version__,checks=checks,status='PASS'),indent=2))
    print('VALIDATION_PASS',max(x['max_error'] for x in checks),flush=True)

def month_run(month):
    path=STAGE/('annual_search_month_%02d.npy'%month)
    if path.exists():return str(path)
    started=time.monotonic();n=int(np.prod(STATE['shape']))
    sums=np.zeros((63,n),np.float64)
    files=sorted(GHI.glob('2018%02d*.tif'%month))
    cs=np.cos(np.deg2rad(BETAS));sn=np.sin(np.deg2rad(BETAS))
    for i,p in enumerate(files):
        pos,f,_=features(p.stem)
        accumulate(sums[:61],pos,f,cs,sn)
        sums[61,pos]+=varying(pos,f,STATE['lat'])
        sums[62,pos]+=varying(pos,f,STATE['jacobson'])
        if i%24==0:print('OPTIMIZE',month,i,len(files),round(time.monotonic()-started),flush=True)
    part=path.with_suffix('.part')
    with part.open('wb') as out:np.save(out,sums)
    os.replace(part,path)
    print('MONTH_COMPLETE',month,round(time.monotonic()-started),flush=True)
    return str(path)

def optimize(workers):
    assert (STAGE/'pvlib_equivalence.json').exists()
    with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
        list(pool.map(month_run,range(1,13)))
    init();total=np.zeros((63,int(np.prod(STATE['shape']))),np.float64)
    for month in range(1,13):total+=np.load(STAGE/('annual_search_month_%02d.npy'%month),mmap_mode='r')
    # Match the paper's BJT-2018 integration, not the UTC calendar boundary.
    outside=[p for p in GHI.glob('2018*.tif') if (datetime.strptime(p.stem,'%Y%m%d%H')+timedelta(hours=8)).year!=2018]
    for p in outside:
        pos,f,_=features(p.stem)
        correction=np.zeros_like(total)
        accumulate(correction[:61],pos,f,np.cos(np.deg2rad(BETAS)),np.sin(np.deg2rad(BETAS)))
        correction[61,pos]+=varying(pos,f,STATE['lat'])
        correction[62,pos]+=varying(pos,f,STATE['jacobson'])
        total-=correction
    np.save(STAGE/'annual_CF_all_tilts.npy',total)
    # Include the exact latitude and literature tilts as additional candidates.
    # This prevents sub-degree discretization from making the selected annual CF lower than either control.
    best=np.argmax(total,axis=0);zero=np.max(total,axis=0)<=0
    beta=best.astype(np.float64)
    beta[best==61]=np.clip(STATE['lat'][best==61],0,60)
    beta[best==62]=STATE['jacobson'][best==62]
    beta[zero]=np.clip(STATE['lat'][zero],0,60)
    prof=STATE['profile'];prof.update(dtype='float32',count=1,nodata=-9999,compress='deflate',predictor=3,tiled=True,blockxsize=256,blockysize=256)
    for name,a in [('optimal_tilt_degrees',beta),('Jacobson2018_tilt_degrees',STATE['jacobson']),('annual_CF_optimal',total[best,np.arange(len(best))]),('annual_CF_latitude',total[61]),('annual_CF_Jacobson2018',total[62])]:
        with rasterio.open(STAGE/(name+'.tif'),'w',**prof) as dst:dst.write(a.reshape(STATE['shape']).astype('float32'),1)
    (STAGE/'optimization_complete.json').write_text(json.dumps(dict(status='complete',tilt_step_degrees=1,lower=0,upper=60,
        objective='maximize annual AC kWh per kWdc in 2018, PF excluded from objective',azimuth=180,
        additional_candidate_fields=['latitude','Jacobson2018 northern polynomial'],
        selected_latitude_candidate=int(((best==61)&~zero).sum()),selected_literature_candidate=int(((best==62)&~zero).sum()),
        objective_calendar='BJT 2018; same 5891 observed productive-hour files as paper national integration',
        excluded_UTC_files=[p.name for p in outside],
        no_productive_hours=int(zero.sum()),productive_at_upper_bound=int(((best==60)&~zero).sum()),
        productive_at_zero_bound=int(((best==0)&~zero).sum()),new_CF_rasters_complete=False),indent=2))
    print('OPTIMIZATION_COMPLETE',flush=True)

def render_one(path):
    hour=Path(path).stem;dst=CF/(hour+'_CF.tif')
    ref_dst=CF_REF/(hour+'_CF.tif')
    diagnostic_path=STAGE/'hourly_diagnostics'/(hour+'.json')
    if all((folder/(hour+'_CF.tif')).exists() for folder in [CF,CF_REF,CF_LM,CF_35]) and diagnostic_path.exists():
        try:return json.loads(diagnostic_path.read_text())
        except json.JSONDecodeError:pass
    if 'beta' not in STATE:
        with rasterio.open(STAGE/'optimal_tilt_degrees.tif') as ds:STATE['beta']=ds.read(1).ravel()
    pos,f,g=features(hour)
    if 'city_cache_config' in STATE:
        sample=np.asarray(STATE['city_cache_config']['fine_sample_indices'],dtype=int)
        index=np.searchsorted(pos,sample);valid=index<len(pos)
        valid[valid]&=pos[index[valid]]==sample[valid]
        fine=np.zeros((8,len(sample)),np.float64);fine[:,valid]=f[:,index[valid]]
        folder=STAGE/'fine_sample_features';folder.mkdir(exist_ok=True)
        np.save(folder/(hour+'.npy'),fine)
    prof=STATE['profile'];prof.update(dtype='float32',count=1,nodata=-9999,compress='deflate',predictor=3,tiled=True,blockxsize=256,blockysize=256)
    records=[]
    for destination,beta,description in [(dst,STATE['beta'],'2018 annual AC-yield optimum, 1-degree search'),
        (ref_dst,STATE['jacobson'],'Shi geometry; Jacobson2018 northern polynomial tilt approximation'),
        (CF_LM/(hour+'_CF.tif'),np.clip(STATE['lat']-10,0,60),'latitude minus10; coherent PF/CF sensitivity'),
        (CF_35/(hour+'_CF.tif'),np.full(len(STATE['lat']),35.),'fixed35; coherent PF/CF sensitivity')]:
        scheme={CF:'annual_yield_optimal_2018',CF_REF:'Shi_geometry_Jacobson2018',CF_LM:'latitude_minus10',CF_35:'fixed35'}[destination.parent]
        weights=STATE['weight_'+scheme]
        vals,sums=diagnostic(pos,f,beta,weights)
        raw=np.maximum(np.nan_to_num(g,nan=0.,posinf=0.,neginf=0.),0.)
        records.append(dict(utc=hour,scheme=scheme,GHI_raw_kWh=float(np.dot(weights,raw)*.001),
            GHI_sun_up_kWh=float(sums[0]),POA_equivalent_kWh=float(sums[1]),DC_temperature_kWh=float(sums[2]),
            AC_no_systemloss_kWh=float(sums[3]),AC_final_kWh=float(sums[4])))
        if destination.exists():continue
        a=np.where(np.isfinite(g),0.,-9999.).astype('float32');a[pos]=vals.astype('float32')
        with rasterio.open(destination.with_suffix('.part'),'w',**prof) as ds:
            ds.write(a.reshape(STATE['shape']),1)
            ds.update_tags(TILT=description,AZIMUTH='180',TEMPERATURE='ERA5 t2m; PVsyst',TIME_BASIS='UTC')
        if 'city_cache_config' in STATE:
            config=STATE['city_cache_config'];index=config['index'].get(hour)
            if index is not None:
                image=a.reshape(STATE['shape'])
                for city,window in config['windows'].items():
                    y,x,ny,nx=window
                    STATE['city_cache_arrays'][scheme][city][index]=image[y:y+ny,x:x+nx]
        os.replace(destination.with_suffix('.part'),destination)
    diagnostic_path.parent.mkdir(exist_ok=True)
    scratch=diagnostic_path.with_suffix('.part')
    scratch.write_text(json.dumps(records),encoding='utf-8');os.replace(scratch,diagnostic_path)
    return records

def render(workers):
    paths=sorted(GHI.glob('2018*.tif'));assert len(paths)==5892
    # Extract city weather caches from the very arrays being written, avoiding a second raster pass.
    if not (STAGE/'city_cache_config.json').exists():
        root=OUT.parents[1]
        sys.path.insert(0,str(root/'uncertainty_bcd_common_baseline/code'))
        import protocol as protocol
        from rasterio.windows import from_bounds
        from rasterio.transform import Affine,array_bounds
        wa=np.load(OUT/'PF/native_capacity_weights_Shi_geometry_Jacobson2018.npy')
        cumulative=np.cumsum(wa);nodes=np.searchsorted(cumulative,np.linspace(.0001,.9999,96)*cumulative[-1])
        config={'index':{k:i for i,k in enumerate(protocol.KEY)},'windows':{},'paths':{},'fine_sample_indices':np.unique(nodes).tolist()}
        with rasterio.open(paths[0]) as ref:
            for scheme in ['Shi_geometry_Jacobson2018','annual_yield_optimal_2018','latitude_minus10','fixed35']:
                config['paths'][scheme]={}
                for city in [c for c in protocol.CITIES if c!='四平市']:
                    folder=protocol.OLD/'weather'/city
                    shape=np.load(folder/'CF.npy',mmap_mode='r').shape[1:]
                    tr=Affine(*np.load(folder/'support.npz')['transform'][:6])
                    w=from_bounds(*array_bounds(*shape,tr),ref.transform).round_offsets().round_lengths()
                    assert (int(w.height),int(w.width))==shape and ref.window_transform(w).almost_equals(tr)
                    config['windows'][city]=[int(w.row_off),int(w.col_off),int(w.height),int(w.width)]
                    dest=OUT/'city_cf'/scheme/(city+'.npy');dest.parent.mkdir(parents=True,exist_ok=True)
                    a=np.lib.format.open_memmap(dest,mode='w+',dtype='float32',shape=(8760,*shape));a[:]=-9999;a.flush();del a
                    config['paths'][scheme][city]=str(dest)
        (STAGE/'city_cache_config.json').write_text(json.dumps(config,ensure_ascii=False),encoding='utf-8')
    with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
        records=[]
        for i,result in enumerate(pool.map(render_one,map(str,paths))):
            records.extend(result)
            if i%64==0:print('CF_RENDER',i+1,len(paths),result[0]['utc'],flush=True)
    pd.DataFrame(records).to_csv(STAGE/'hourly_CF_cascade_diagnostics.csv',index=False,encoding='utf-8-sig')
    assert len(list(CF.glob('*_CF.tif')))==5892
    assert len(list(CF_REF.glob('*_CF.tif')))==5892
    assert len(list(CF_LM.glob('*_CF.tif')))==5892 and len(list(CF_35.glob('*_CF.tif')))==5892
    config=json.loads((STAGE/'city_cache_config.json').read_text(encoding='utf-8'))
    for paths in config['paths'].values():
        for path in paths.values():np.load(path,mmap_mode='r+').flush()
    (STAGE/'CF_complete.json').write_text(json.dumps(dict(status='complete',rasters_per_scheme=5892,main_schemes=2,sensitivity_CF_fields=2,
        existing_latitude_CF_reused=True,solar_decomposition_computed_once_for_all_four_fields=True),indent=2))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');p=argparse.ArgumentParser();p.add_argument('mode',choices=['validate','optimize','render']);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.mode=='validate':validate()
    elif a.mode=='optimize':optimize(a.workers)
    else:render(a.workers)
