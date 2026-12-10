"""Frozen native GHI/CF observations, exact master-cell registration and repair."""
from __future__ import annotations
import ast
import functools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject,Resampling
from rasterio.transform import Affine
from bitmap_io import read_json,atomic_json
from settings import *

H=pd.date_range('2018-01-01',periods=8760,freq='h')
KEY=(H-pd.Timedelta(hours=8)).strftime('%Y%m%d%H')

def solar_function():
    source=FINAL/'fill_weather.py';scope=dict(np=np,pd=pd)
    tree=ast.parse(source.read_text(encoding='utf-8'))
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='solar_cos'],type_ignores=[]),str(source),'exec'),scope)
    return scope['solar_cos']

def registration(source_transform,source_shape,master_transform,master_shape,cells):
    rr=cells//master_shape[1];cc=cells%master_shape[1]
    x=master_transform.c+(cc+.5)*master_transform.a;y=master_transform.f+(rr+.5)*master_transform.e
    sx=(x-source_transform.c)/source_transform.a-.5;sy=(y-source_transform.f)/source_transform.e-.5
    c=np.floor(sx).astype(int);r=np.floor(sy).astype(int);fx=sx-c;fy=sy-r
    nearc=np.floor(sx+.5).astype(int);nearr=np.floor(sy+.5).astype(int)
    if np.any((c<0)|(r<0)|(c+1>=source_shape[1])|(r+1>=source_shape[0])):raise ValueError('Insufficient native weather margin')
    idx=np.stack([r*source_shape[1]+c,r*source_shape[1]+c+1,(r+1)*source_shape[1]+c,(r+1)*source_shape[1]+c+1],1)
    weights=np.stack([(1-fy)*(1-fx),(1-fy)*fx,fy*(1-fx),fy*fx],1)
    near=nearr*source_shape[1]+nearc
    return dict(index=idx,weights=weights,near=near,lon=x,lat=y)

def interpolate(raw,reg,kind):
    flat=np.asarray(raw).ravel()
    if kind=='GHI':
        a=flat[reg['near']].astype(np.float64);bad=~np.isfinite(a)|(a<=0)
        return np.where(bad,0,a)*.001,bad
    values=flat[reg['index']].astype(np.float64);good=np.isfinite(values)&(values!=-9999)
    weights=reg['weights']*good
    den=weights.sum(1);a=np.divide(np.sum(np.where(good,values,0)*weights,axis=1),den,out=np.zeros(len(den)),where=den>0)
    # GDAL bilinear also requires the source pixel containing the target centre
    # to be valid. Empirical parity is checked before city integration.
    centre=flat[reg['near']];bad=(den<=0)|~np.isfinite(centre)|(centre==-9999)
    a=np.where(bad,0,a).astype(np.float32).astype(np.float64)
    bad|=~np.isfinite(a)|(a<0)
    return np.clip(np.where(bad,0,a),0,1),bad

class Weather:
    def __init__(self,city,cells,master_shape,master_transform):
        self.city=city;self.cells=cells;self.shape=master_shape;self.transform=master_transform
        self.root=OLD/'weather'/city
        support=np.load(self.root/'support.npz');self.tr=Affine(*support['transform'][:6])
        self.arrays={kind:np.load(self.root/(kind+'.npy'),mmap_mode='r') for kind in ['GHI','CF']}
        self.reg=registration(self.tr,self.arrays['GHI'].shape[1:],master_transform,master_shape,cells)
        self.files={'GHI':{p.name[:10]:str(p) for p in RAD.glob('*.tif')},'CF':{p.name[:10]:str(p) for p in CF.glob('*_CF.tif')}}
        self.present={kind:np.array([key in paths for key in KEY]) for kind,paths in self.files.items()}
        self.solar=solar_function();self.logs=[];self.observed=functools.lru_cache(maxsize=96)(self._observed)

    def _observed(self,kind,i):return interpolate(self.arrays[kind][i],self.reg,kind)

    def fields(self,i):
        missing=[kind for kind in ['GHI','CF'] if not self.present[kind][i]]
        if not missing:return self.observed('GHI',i)[0],self.observed('CF',i)[0]
        day=self.solar(H[i],self.reg['lat'],self.reg['lon'])>0
        values={}
        for kind in ['GHI','CF']:
            if kind not in missing:values[kind]=self.observed(kind,i)[0];continue
            if not np.any(day):values[kind]=np.zeros(len(self.cells));continue
            donors=[]
            for sign in [-1,1]:
                for distance in range(1,32):
                    k=i+sign*distance*24
                    if 0<=k<8760 and self.present[kind][k]:donors.append((k,distance));break
            if not donors:raise ValueError(f'No same-hour weather donors for {self.city} {H[i]} {kind}')
            ww=np.array([1/d for _,d in donors]);ww/=ww.sum();num=np.zeros(len(self.cells));den=num.copy()
            for (k,distance),weight in zip(donors,ww):
                a,bad=self.observed(kind,k);num+=weight*np.where(bad,0,a);den+=weight*(~bad)
            if np.any(day&(den<=0)):raise ValueError('Daylight weather donor support missing')
            values[kind]=np.divide(num,den,out=np.zeros_like(num),where=den>0);values[kind][~day]=0
            self.logs.append(dict(city=self.city,time_local=str(H[i]),utc_key=KEY[i],kind=kind,status='same_clock_neighbour_day_interpolation',
                             donors=json.dumps([dict(utc_key=KEY[k],distance_days=d,weight=float(w)) for (k,d),w in zip(donors,ww)])))
        return values['GHI'],values['CF']

    def verify(self):
        rows=[]
        for i in [4*24+12,194*24+12,298*24+12]:
            for kind in ['GHI','CF']:
                if not self.present[kind][i]:continue
                raw=self.arrays[kind][i];dst=np.full(self.shape,np.nan,np.float32)
                reproject(raw,dst,src_transform=self.tr,src_crs='EPSG:4326',src_nodata=0 if kind=='GHI' else -9999,
                          dst_transform=self.transform,dst_crs='EPSG:4326',dst_nodata=np.nan,
                          resampling=Resampling.nearest if kind=='GHI' else Resampling.bilinear,num_threads=1)
                expected=dst.ravel()[self.cells].astype(np.float64);bad=~np.isfinite(expected)|(expected<0)
                expected=np.where(bad,0,expected)
                if kind=='GHI':expected*=.001
                else:expected=np.clip(expected,0,1)
                actual=self.observed(kind,i)[0];error=float(np.max(abs(expected-actual)))
                if error>2e-7:raise AssertionError(f'GDAL interpolation parity failed: {self.city} {kind} {error}')
                # Match native cache to the actual requested raster source.
                with rasterio.open(self.files[kind][KEY[i]]) as ds:
                    from rasterio.windows import from_bounds
                    bounds=rasterio.transform.array_bounds(*raw.shape,self.tr);win=from_bounds(*bounds,ds.transform)
                    original=ds.read(1,window=win.round_offsets().round_lengths())
                    if original.shape!=raw.shape or not np.array_equal(original,raw):raise AssertionError('Native weather cache no longer matches original source')
                rows.append(dict(city=self.city,utc_key=KEY[i],kind=kind,max_abs_GDAL_error=error,native_cache_matches_source=True))
        return rows
