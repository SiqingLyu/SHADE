"""Extend audited source fields to all original productive hours of the year."""
from protocol import *
import importlib.util
import time
import h5py
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.windows import from_bounds
from concurrent.futures import ThreadPoolExecutor
import pvlib
import warnings
warnings.filterwarnings('ignore', message="Parameter 'g_poa_effective'.*")

spec = importlib.util.spec_from_file_location('identical_cf', Path(r'__ROOT_DRIVE_D__\PythonProjects\Shadow_new\Part4_Method\CapacityFactorMap.py'))
cf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cf)

def file_inventory():
    dest=ROOT/'audit/source_file_inventory.json'
    if dest.exists():return read_json(dest)
    dirs=dict(GHI='__ROOT_DRIVE_N__/1.SourceData/SunRadiaton/stage2_results_CBRAROI',
              CF='__ROOT_DRIVE_N__/2.Statistic/Capacity/CF_maps',ERA5='__ROOT_DRIVE_N__/1.SourceData/SunRadiaton/ERA5',
              DHI='__ROOT_DRIVE_L__/PV_Review/Data/2018',JiEA='__ROOT_DRIVE_L__/PV_Review/Radiation/JiEA')
    result={}
    for kind,folder in dirs.items():
        files=Path(folder).glob('*.h5' if kind=='JiEA' else '*.tif')
        result[kind]={p.stem[4:] if kind=='JiEA' else p.name[:10]:str(p) for p in files}
    result['CERES']={'file':str(next(Path('__ROOT_DRIVE_L__/PV_Review/Radiation/CERES').glob('*.nc')))}
    atomic_json(dest,result)
    return result

def neighbours(i,present):
    i=int(i)
    found=[]
    for sign in [-1,1]:
        for d in range(1,32):
            k=i+sign*d*24
            if 0<=k<8760 and present[k]:found.append((k,d));break
    if not found:raise ValueError(('No same-hour donors within 31 days',str(H[i])))
    w=np.array([1/d for _,d in found]);w/=w.sum()
    return [(k,float(weight),d) for (k,d),weight in zip(found,w)]

def sky_cf(ghi,dhi,lon,lat,i):
    ts=(H[i]-pd.Timedelta(hours=8)).tz_localize('UTC')
    sp=pvlib.solarposition.spa_python(pd.DatetimeIndex(np.repeat(ts.value,lon.size),tz='UTC'),latitude=lat.ravel(),longitude=lon.ravel())
    zen=sp.zenith.to_numpy().reshape(lon.shape);az=sp.azimuth.to_numpy().reshape(lon.shape)
    good=(zen<90)&(ghi>0)
    dhi=np.where(good,np.clip(dhi,0,np.maximum(ghi,0)),0)
    dni=np.divide(ghi-dhi,np.cos(np.deg2rad(zen)),out=np.zeros(lon.shape),where=good)
    sky=np.zeros(lon.shape);tilt=np.clip(abs(lat),0,60)
    if good.any():
        sky[good]=pvlib.irradiance.get_sky_diffuse(tilt[good],180,zen[good],az[good],np.maximum(dni[good],0),ghi[good],dhi[good],
            dni_extra=float(pvlib.irradiance.get_extra_radiation(ts)),airmass=pvlib.atmosphere.get_relative_airmass(zen[good]),model='perez')
    sky=np.maximum(np.nan_to_num(sky),0)
    tc=cf.get_cell_temperature(sky,np.full(lon.shape,cf.TEMP_CONST_C),np.full(lon.shape,cf.WIND_CONST_MS),tilt)
    shaded=np.clip(pvlib.inverter.pvwatts(cf.pvwatts_dc_safe(sky,tc),pdc0=cf.P_RATED_W)*(1-cf.PVWATTS_LOSSES)/cf.P_RATED_W,0,1)
    return dhi.astype('float32'),shaded.astype('float32')

def prepare_city(city):
    out=ROOT/'weather'/city;out.mkdir(parents=True,exist_ok=True)
    if (out/'COMPLETE.json').exists():return read_json(out/'COMPLETE.json')
    begin=time.monotonic();inventory=file_inventory();old=OLD/'weather'/city
    support=np.load(old/'support.npz');common=support['common'];tr=rasterio.Affine(*support['transform'][:6])
    original=np.load(old/'GHI.npy',mmap_mode='r');shape=original.shape[1:]
    lon,lat=np.meshgrid(tr.c+(np.arange(shape[1])+.5)*tr.a,tr.f+(np.arange(shape[0])+.5)*tr.e)
    prior=np.load(TEMPORAL/'cities'/city/'annual_state.npz')
    zero=prior['generation'][1,1].sum(1)==0
    extension=np.flatnonzero(~common&~zero)
    replacements={};native={};checks=[];logs=[];hashes={}
    for src in ['ERA5','CERES','JiEA']:
        folder=RADOLD/('era5_common_basis/weather' if src=='ERA5' else 'weather')/city
        replacements[src]={}
        for kind in ['GHI','CF']:
            path=folder/f'{src}_{kind}.npy';hashes[str(path)]=sha(path)
            oldarr=np.load(path,mmap_mode='r')
            arr=np.lib.format.open_memmap(out/f'{src}_{kind}.npy',mode='w+',dtype='float32',shape=oldarr.shape)
            arr[:]=oldarr;arr[zero]=0;replacements[src][kind]=arr
    for kind in ['DHI','CF_shade']:
        path=old/f'{kind}.npy';hashes[str(path)]=sha(path)
        native[kind]=np.lib.format.open_memmap(out/f'{kind}.npy',mode='w+',dtype='float32',shape=original.shape)
        native[kind][:]=np.load(path,mmap_mode='r')
    present={src:np.array([key in inventory[src] for key in KEY]) for src in ['ERA5','JiEA','GHI','DHI']}
    solar=solar_function()
    with h5py.File(inventory['CERES']['file']) as ceres:
        times=(pd.Timestamp('2000-03-01')+pd.to_timedelta(ceres['time'][:],unit='D')).floor('h')
        lookup={t.strftime('%Y%m%d%H'):i for i,t in enumerate(times)}
        ctr=rasterio.transform.from_origin(float(ceres['lon'][0]-.5),float(ceres['lat'][-1]+.5),1,1)
        jtr=rasterio.transform.from_origin(71,60,.05,.05)
        jr=int(round((jtr.f-tr.f)/.05));jc=int(round((tr.c-jtr.c)/.05))
        def read_source(src,i):
            if src=='CERES':
                a=ceres['ini_sfc_sw_down_all_1h'][lookup[KEY[i]],:,:][::-1,:]
                dest=np.zeros(shape,'float32')
                reproject(a,dest,src_transform=ctr,src_crs='EPSG:4326',src_nodata=-999,dst_transform=tr,dst_crs='EPSG:4326',dst_nodata=np.nan,resampling=Resampling.bilinear)
            elif src=='JiEA':
                with h5py.File(inventory[src][KEY[i]]) as fh:
                    raw=fh['global radiation'][jr:jr+shape[0],jc:jc+shape[1]]
                    dest=raw.view(np.dtype('u2').newbyteorder(raw.dtype.byteorder)).astype('float32')/np.float32(36.)
                assert dest.max()<=1600
            else:
                with rasterio.open(inventory[src][KEY[i]]) as ds:
                    # Read the small native bounding window, then apply the frozen registration.
                    bounds=rasterio.transform.array_bounds(*shape,tr)
                    win=from_bounds(*bounds,ds.transform).round_offsets().round_lengths()
                    from rasterio.windows import Window
                    win=Window(win.col_off-2,win.row_off-2,win.width+4,win.height+4)
                    raw=ds.read(1,window=win,boundless=True,fill_value=0)
                    dest=np.zeros(shape,'float32')
                    reproject(raw,dest,src_transform=ds.window_transform(win),src_crs=ds.crs,src_nodata=None,
                              dst_transform=tr,dst_crs='EPSG:4326',dst_nodata=0,resampling=Resampling.bilinear)
                    dest*=np.float32(1e6/3600)
            assert dest.shape==shape and np.isfinite(dest).all() and dest.min()>=0
            return dest
        for src in ['ERA5','CERES','JiEA']:
            for i in extension:
                if src=='CERES' or present[src][i]:g=read_source(src,i)
                else:
                    ds=neighbours(i,present[src]);g=sum(weight*read_source(src,k) for k,weight,_ in ds)
                    g=np.where(solar(H[i],lat,lon)>0,g,0)
                    logs.append(dict(city=city,source=src,index=int(i),time=str(H[i]),donors=[dict(index=k,days=d,weight=w) for k,w,d in ds]))
                v=cf.compute_cf_window(g,lon,lat,(H[i]-pd.Timedelta(hours=8)).to_pydatetime(),ghi_nodata=None,temp_win_c=None)
                v[v==cf.OUT_NODATA]=0
                replacements[src]['GHI'][i]=g;replacements[src]['CF'][i]=v
            # Verify inherited cache against raw native values at three observed productive hours.
            candidates=np.flatnonzero(common&~zero&(present[src] if src!='CERES' else np.ones(8760,bool)))
            for i in candidates[np.linspace(0,len(candidates)-1,3,dtype=int)]:
                raw=read_source(src,int(i));cached=replacements[src]['GHI'][i]
                err=float(np.max(abs(raw-cached)))
                assert err<.01,(city,src,int(i),'raw/cache mismatch',err)
                actual=cf.compute_cf_window(cached,lon,lat,(H[i]-pd.Timedelta(hours=8)).to_pydatetime(),ghi_nodata=None,temp_win_c=None)
                actual[actual==cf.OUT_NODATA]=0
                cferr=float(np.max(abs(actual-replacements[src]['CF'][i])))
                assert cferr==0,(city,src,'CF model/cache changed',cferr)
                checks.append(dict(source=src,index=int(i),native_GHI_error=err,CF_error=cferr))
            for arr in replacements[src].values():arr.flush()
            print('SOURCE_WEATHER_COMPLETE',city,src,'extended_productive_hours',len(extension),flush=True)
    # DHI retains the observed fields; absent productive hours use the same clock-hour repair.
    missing=np.flatnonzero(~support['diffuse']&~zero)
    def filled_ghi(i):
        if present['GHI'][i]:return np.maximum(original[i],0)
        ds=neighbours(i,present['GHI']);num=np.zeros(shape);den=np.zeros(shape)
        for k,w,_ in ds:
            raw=original[k];valid=np.isfinite(raw)&(raw>0);num+=w*np.where(valid,raw,0);den+=w*valid
        return np.where(solar(H[i],lat,lon)>0,np.divide(num,den,out=np.zeros(shape),where=den>0),0).astype('float32')
    for i in missing:
        ds=neighbours(i,support['diffuse']);dhi=sum(w*np.load(old/'DHI.npy',mmap_mode='r')[k] for k,w,_ in ds)
        g=filled_ghi(int(i));dhi,scf=sky_cf(g,dhi,lon,lat,int(i))
        native['DHI'][i]=dhi;native['CF_shade'][i]=scf
        logs.append(dict(city=city,source='DHI',index=int(i),time=str(H[i]),donors=[dict(index=k,days=d,weight=w) for k,w,d in ds]))
    for arr in native.values():arr.flush()
    np.savez_compressed(out/'support.npz',transform=list(tr),legacy_common=common,reference_zero=zero,
                        extension_indices=extension,diffuse_repaired_indices=missing)
    atomic_json(out/'repairs.json',logs)
    report=dict(status='complete',city=city,year_hours=8760,legacy_cached_hours=int(common.sum()),
                replacement_extended_productive_hours=len(extension),diffuse_extended_productive_hours=len(missing),
                same_CF_model_checks=checks,source_cache_SHA256=hashes,CF_code_SHA256=sha(cf.__file__),
                reference_zero_hours=int(zero.sum()),pvlib_version=pvlib.__version__,seconds=time.monotonic()-begin)
    atomic_json(out/'COMPLETE.json',report)
    print('FULL_YEAR_WEATHER_COMPLETE',city,round(report['seconds'],1),flush=True)
    return report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--city',choices=CITIES);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    contract();file_inventory()
    if a.city:prepare_city(a.city)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(prepare_city,CITIES))
