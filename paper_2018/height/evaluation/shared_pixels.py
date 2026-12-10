"""Reproduce pooled SI Fig. 4 errors from pre-aligned, licensed city rasters."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

PRODUCTS = ('Ours','CNBH','CMAB','GABLE','3DGloBFP')
HERE=Path(__file__).resolve().parent

def city_arrays(row):
    names=('truth',)+PRODUCTS
    batches=[]
    with ExitStack() as stack:
        ds=[stack.enter_context(rasterio.open(row[k])) for k in names]
        for item in ds:
            if (item.shape,item.crs,item.transform)!=(ds[0].shape,ds[0].crs,ds[0].transform):
                raise ValueError('Grid mismatch: '+row['city'])
        for top in range(0,ds[0].height,256):
            win=Window(0,top,ds[0].width,min(256,ds[0].height-top))
            a=np.stack([x.read(1,window=win,masked=True,out_dtype='float32').filled(np.nan) for x in ds])
            a[:2]*=3  # Reference and continuous model predictions are in storeys.
            valid=np.all(np.isfinite(a)&(a>0)&(a<255),axis=0)
            batches.append(a[:,valid])
    return np.concatenate(batches,axis=1)

def evaluate(inputs,output):
    manifest=pd.read_csv(inputs)
    split=pd.read_csv(HERE.parent/'city_split.csv')
    assert manifest.city.is_unique and len(manifest)==20
    expected=set(split.loc[split.Role.str.lower().str.contains('held|test'),'City'])
    assert set(manifest.city)==expected
    pooled=[]
    for _,row in manifest.iterrows():
        a=city_arrays(row)
        if a.shape[1]>=30: pooled.append(a)
    a=np.concatenate(pooled,axis=1).astype(np.float64)
    truth=a[0]
    metrics=[]
    for name,x in zip(PRODUCTS,a[1:]):
        error=x-truth
        metrics.append((name,len(x),np.sqrt(np.mean(error**2)),np.mean(abs(error)),error.mean(),np.corrcoef(x,truth)[0,1]))
    result=pd.DataFrame(metrics,columns=['Product','n','RMSE_m','MAE_m','Bias_m','Pearson_r'])
    result.to_csv(output,index=False)
    print(result.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path,help='CSV columns: city,truth,Ours,CNBH,CMAB,GABLE,3DGloBFP. Use absolute raster paths.')
    p.add_argument('output',type=Path)
    evaluate(**vars(p.parse_args()))
