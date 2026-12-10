"""Check figure-level statistics against the paper's companion Source Data.zip."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin, rowcol, xy

def table(archive, name, series):
    with ZipFile(archive) as z, z.open(name+'.csv') as raw:
        rows=csv.reader(io.TextIOWrapper(raw,encoding='utf-8-sig'))
        for r in rows:
            if r[:2]==['Series',series]: break
        else: raise KeyError(series)
        header=next(rows)
        body=[]
        for r in rows:
            if not r or r[0]=='Series': break
            body.append(r)
    return pd.DataFrame(body,columns=header)

def check(data, archive):
    with rasterio.open(data/'physical_DR.tif') as ds:
        dr=ds.read(1,masked=True)
        i,j=np.where(~np.ma.getmaskarray(dr))
        transform=ds.transform
        dr=dr.data[i,j].astype(float)
    def read(name):
        with rasterio.open(data/(name+'.tif')) as s:
            assert s.transform==transform
            return s.read(1)[i,j].astype(float)
    lon,lat=xy(transform,i,j)
    row,col=rowcol(from_origin(67.9,54.7,.1,.1),lon,lat)
    ids=row*687+col
    target=table(archive,'Fig2','Fig2a_0p1deg').astype(float)
    keys=(target.row*687+target.col).astype(int)
    np.testing.assert_array_equal(np.bincount(ids)[keys],target.native_cells)
    for path,col in [('physical_dynamic','dynamic_kWh'),('physical_static','static_kWh')]:
        np.testing.assert_allclose(np.bincount(ids,weights=read(path))[keys],target[col],rtol=1.5e-7,atol=.025)
    edges=table(archive,'Fig4','urban_density_cutpoints').upper.astype(float).values[:-1]
    groups={'density':np.where(read('urban')==1,np.searchsorted(edges,read('building_density'),side='right')+1,0),
            'terrain':np.where(read('Fig4c_support')==1,np.searchsorted([100,200,300,400],read('terrain_relief'),side='right')+1,0)}
    for r in table(archive,'Fig4','Fig4_statistics').itertuples():
        if r.indicator in groups:
            v=dr[groups[r.indicator]==int(r.code)]
            assert len(v)==int(r.n),(r.indicator,r.code,len(v),r.n)
            np.testing.assert_allclose([v.mean(),*np.quantile(v,[.25,.5,.75])],
                      100*np.array([r.mean,r.p25,r.median,r.p75],dtype=float),rtol=2e-6,atol=1e-6)
    print(f'Fig. 2a: {len(target):,} map bins. Fig. 4: ten class counts, means and quartiles verified.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('archive',type=Path)
    check(**vars(p.parse_args()))
