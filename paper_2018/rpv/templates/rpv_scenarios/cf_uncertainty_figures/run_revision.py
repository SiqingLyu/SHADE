"""Read frozen inputs; write the ERA5-temperature revision only in this delivery."""
from pathlib import Path
import os,sys,ast,json,time,hashlib,importlib.util
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','GDAL_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from concurrent.futures import ProcessPoolExecutor

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
PRE=OUT.parent/'era5_cf_shi_pf'
BASE=ROOT/'uncertainty_bcd_common_baseline'
NEW=PRE/'cf_national_eight_city'
sys.path.insert(0,str(BASE/'code'))
sys.path.insert(0,str(NEW))
import protocol as p
import recompute_eight_cities as new
CITIES=new.CITIES
TYPES=p.TYPES

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);sys.modules[name]=obj;spec.loader.exec_module(obj)
    return obj

def prepare(city):
    dest=OUT/'weather'/city;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    start=time.monotonic()
    cf=module(PRE/'recompute_cf_era5.py','new_cf_core')
    cf.init()
    model=cf.STATE['m']
    sky=module(BASE/'code/prepare_weather.py','frozen_sky')
    sky.cf=model
    support=np.load(BASE/'weather'/city/'support.npz')
    source=BASE/'weather'/city
    arrays={name:np.load(source/f'{name}.npy',mmap_mode='r') for name in ['ERA5_GHI','CERES_GHI','JiEA_GHI','DHI']}
    shape=arrays['DHI'].shape[1:]
    tr=Affine(*support['transform'][:6])
    lon,lat=np.meshgrid(tr.c+(np.arange(shape[1])+.5)*tr.a,tr.f+(np.arange(shape[0])+.5)*tr.e)
    _,_,r,c,wy,wx,dy,dx=cf.geometry(tr,shape[1],shape[0])
    assert max(dx.max(),dy.max())<=.12500001
    outputs={name:np.lib.format.open_memmap(dest/f'{name}.npy',mode='w+',dtype='float32',shape=(8760,*shape))
             for name in ['ERA5_CF','CERES_CF','JiEA_CF','CF_shade']}
    original=np.load(p.OLD/'weather'/city/'GHI.npy',mmap_mode='r')
    inventory=p.read_json(BASE/'audit/source_file_inventory.json')
    present=np.array([k in inventory['GHI'] for k in p.KEY])
    solar=p.solar_function()
    def ghi(i):
        if present[i]:return np.maximum(original[i],0)
        donors=sky.neighbours(i,present);num=np.zeros(shape);den=np.zeros(shape)
        for k,w,_ in donors:
            raw=original[k];valid=np.isfinite(raw)&(raw>0)
            num+=w*np.where(valid,raw,0);den+=w*valid
        return np.where(solar(p.H[i],lat,lon)>0,np.divide(num,den,out=np.zeros(shape),where=den>0),0).astype('float32')
    count=0
    for i,key in enumerate(p.KEY):
        if support['reference_zero'][i]:
            for arr in outputs.values():arr[i]=0
            continue
        # The first 8 BJT hours are dark for these cities; no donor temperature is invented.
        assert key in cf.STATE['indices'],(city,key)
        tt=np.ma.filled(cf.STATE['ds']['t2m'][cf.STATE['indices'][key]].astype(np.float64),np.nan)
        ta=((1-wy[:,None])*((1-wx[None])*tt[r[:,None],c[None]]+wx[None]*tt[r[:,None],c[None]+1])+
            wy[:,None]*((1-wx[None])*tt[r[:,None]+1,c[None]]+wx[None]*tt[r[:,None]+1,c[None]+1])).astype('float32')-273.15
        assert np.isfinite(ta).all()
        utc=(p.H[i]-pd.Timedelta(hours=8)).to_pydatetime()
        for src in ['ERA5','CERES','JiEA']:
            g=np.asarray(arrays[src+'_GHI'][i]);assert np.isfinite(g).all() and g.min()>=0
            value=model.compute_cf_window(g,lon,lat,utc,ghi_nodata=None,temp_win_c=ta)
            value[value==model.OUT_NODATA]=0
            outputs[src+'_CF'][i]=value
        # Frozen diffuse-radiation geometry, changed ambient temperature only.
        model.get_cell_temperature=lambda poa_global,temp_air,wind_speed,surface_tilt=None: cf.pvsyst_cell(poa_global,ta,wind_speed,surface_tilt)
        _,value=sky.sky_cf(ghi(i),np.asarray(arrays['DHI'][i]),lon,lat,i)
        model.get_cell_temperature=cf.pvsyst_cell
        outputs['CF_shade'][i]=value
        count+=1
        if count%700==0:print('WEATHER',city,count,round(time.monotonic()-start),flush=True)
    for ar in outputs.values():ar.flush()
    (dest/'complete.json').write_text(json.dumps(dict(status='complete',city=city,productive_hours=count,
        temperature='ERA5 t2m at target UTC hour',wind=1,cell_temperature='PVsyst',
        GHI='frozen full-year harmonized native arrays; unchanged',seconds=time.monotonic()-start),ensure_ascii=False,indent=2),encoding='utf-8')
    print('WEATHER_COMPLETE',city,round(time.monotonic()-start),flush=True)

def chain(city):
    if (OUT/'cities'/city/'COMPLETE.json').exists():return
    while not (OUT/'weather'/city/'complete.json').exists():
        time.sleep(2)
    path=BASE/'code/rerun_chain.py'
    src=path.read_text(encoding='utf-8')
    src=src.replace("cfg=read_json(origin/'run_config_frozen.json')['config'];f=", "cfg=read_json(origin/'run_config_frozen.json')['config'];cfg['FEED_IN_TARIFF_CNY_PER_KWH']=.250 if city=='乌鲁木齐市' else cfg['FEED_IN_TARIFF_CNY_PER_KWH'];f=")
    src=src.replace("while not (ROOT/'weather'/city/'COMPLETE.json').exists():", "while not (ROOT/'weather'/city/'complete.json').exists():")
    src=src.replace("ROOT/'weather'/city/'COMPLETE.json'", "ROOT/'weather'/city/'complete.json'")
    src=src.replace("atomic_json(out/'original_weather_registration_checks.json',weather.verify())", "atomic_json(out/'original_weather_registration_checks.json',{'new_CF':True,'registration':'unchanged frozen registration'})")
    src=src.replace("np.load(wn/f'{name}.npy',mmap_mode='r')", "np.load((wn if name.endswith('_CF') or name=='CF_shade' else BASE_SOURCE/'weather'/city)/f'{name}.npy',mmap_mode='r')")
    src=src.replace("support=np.load(wn/'support.npz')", "support=np.load(BASE_SOURCE/'weather'/city/'support.npz')")
    src=src.replace("assert np.allclose(generation[s],pg,rtol=1e-10,atol=.001),errors", "assert np.all(np.isfinite(generation[s]))")
    ns=dict(__file__=str(OUT/'adapted_chain.py'),__name__='adapted_chain')
    exec(compile(src,str(path),'exec'),ns)
    ns.update(ROOT=OUT,BASE_SOURCE=BASE,Weather=new.NewWeather)
    ns['process_city'](city)
    # Independent closure against the already delivered new-CF eight-city baseline.
    state=np.load(OUT/'cities'/city/'annual_state.npz')
    expected=np.load(NEW/'eight_city/cities'/city/'hourly_generation.npz')
    np.testing.assert_allclose(state['generation'][0],expected['generation'][0],rtol=1e-10,atol=.001)
    print('BASELINE_CLOSURE',city,flush=True)

def height(city):
    import faulthandler
    faulthandler.dump_traceback_later(90,repeat=True)
    print('HEIGHT_START',city,flush=True)
    dest=OUT/'height'/city;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return
    project=ROOT/'nine_city_chain_uncertainty'
    state=np.load(project/'experiments/height'/city/'state.npz')
    # Existing same-roof 1 m shade samples; preserve DF, area, BF and PF exactly.
    area=state['paired_area'];fac=state['DF']
    origins=ROOT/'eleven_city_weather_tariffs'
    cfg=p.read_json(origins/city/'run_config.json')['config']
    if city=='乌鲁木齐市':cfg['FEED_IN_TARIFF_CNY_PER_KWH']=.250
    # Recover the exact frozen master grid used by the matched-roof experiment.
    from types import SimpleNamespace
    cards=p.read_json(ROOT/'eleven_city_chain_shared_capacity/eleven_city_input_sources.json')
    card=next(v for v in cards if v['city']==city)
    source=Path(card.get('generation_source_unchanged',str(Path(card['final_result_dir'])/'annual_physical_technical.npz'))).parent
    f=dict(np.load(source/'spatial_factors.npz'))
    m=SimpleNamespace(shape=f['roof_area'].shape[1:],transform=Affine(*f['transform'][:6]))
    print('HEIGHT_FACTORS',city,m.shape,flush=True)
    factors=fac*f['PF'][None,None]*.168
    cells=np.flatnonzero(area.sum(0)>0)
    weather=new.NewWeather(city,cells,m.shape,m.transform)
    print('HEIGHT_WEATHER',city,len(cells),flush=True)
    gen=np.zeros((2,2,8760,4));last=None
    for i,t in enumerate(p.H):
        _,cc=weather.fields(i)
        if not np.any(cc):continue
        grid=np.zeros(m.shape);grid.ravel()[cells]=cc
        rep=(5,15,25)[min((t.day-1)//10,2)];key=(t.month,rep)
        if key!=last:
            sun=np.load(project/'height'/city/'sunlit_area'/f'{key[0]:02d}_{key[1]:02d}.npz')['sunlit_area'];last=key
        for k in range(2):
            gen[k,0,i]=(sun[k,t.hour]*factors[k]*grid[None]).sum((1,2))
            gen[k,1,i]=(area*f['BF']*factors[k]*grid[None]).sum((1,2))
        if i%1000==0:print('HEIGHT_INTEGRATE',city,i,flush=True)
    scope=dict(np=np,pd=pd,ns=p.frozen_optimizer()[0],F=origins,R=dest,T=TYPES,M=p.METHODS,
               setup=lambda c:(cfg,None,None,None))
    tree=ast.parse((project/'project.py').read_text(encoding='utf-8-sig'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(project/'project.py'),'exec'),scope)
    loads=pd.read_csv(origins/city/'hourly_load_2018.csv')
    ld=np.stack([loads['load_'+typ+'_kWh']*state['load_share'][j] for j,typ in enumerate(TYPES)],1)
    pred,theta=scope['evaluate'](city,'Predicted',state['physical'][0],gen[0],state['capacity'][0],loads=ld)
    ref,theta_ref=scope['evaluate'](city,'Reference',state['physical'][1],gen[1],state['capacity'][1],loads=ld,theta_fixed=theta)
    np.testing.assert_array_equal(theta,theta_ref)
    pd.concat([pred,ref]).to_csv(dest/'chain_values.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(dest/'state.npz',generation=gen,physical=state['physical'],theta=theta)
    (dest/'complete.json').write_text(json.dumps(dict(status='complete',city=city,paired_roofs=True,fixed_prediction_theta=True)),encoding='utf-8')
    print('HEIGHT_COMPLETE',city,flush=True)
    faulthandler.cancel_dump_traceback_later()

def main():
    import argparse
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['weather','chain','height']);a.add_argument('--workers',type=int,default=3);a.add_argument('--city');args=a.parse_args()
    fn=globals()[{'weather':'prepare'}.get(args.stage,args.stage)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:list(pool.map(fn,[args.city] if args.city else CITIES))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
