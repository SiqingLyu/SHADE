"""Recompute Table/Fig. 2 national totals using GDAL block windows and a shared valid mask."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import rasterio

def verify(root):
    names=['physical_dynamic','physical_static','physical_DR','technical_dynamic','technical_static','technical_DR',
           'DR_B_temporal_mismatch','DR_T_terrain_omission','DR_R_interaction']
    count=0
    total=np.zeros((2,2),dtype=np.float64)
    with ExitStack() as stack:
        layers=[stack.enter_context(rasterio.open(root/(n+'.tif'))) for n in names]
        ref=layers[0]
        for ds in layers:
            assert (ds.crs,ds.transform,ds.shape,ds.nodata)==(ref.crs,ref.transform,ref.shape,-9999)
        for _,win in ref.block_windows(1):
            block=[ds.read(1,window=win) for ds in layers]
            mask=block[0]!=ref.nodata
            for a in block: np.testing.assert_array_equal(a!=ref.nodata,mask)
            if not mask.any():continue
            d,s,dr,td,ts,tdr,b,t,r=[a[mask].astype('float64') for a in block]
            np.testing.assert_allclose(b+t+r,dr,atol=2e-5,rtol=2e-6)
            for a,e,res in [(d,s,dr),(td,ts,tdr)]:
                valid=a>0
                np.testing.assert_allclose(100*(e[valid]/a[valid]-1),res[valid],atol=4e-5,rtol=3e-6)
            count+=int(mask.sum())
            total+=[[d.sum(),s.sum()],[td.sum(),ts.sum()]]
    assert count==2260409
    twh=total/1e9
    np.testing.assert_allclose(twh,[[94130.98216,86948.04173],[3640.03873,3326.36565]],atol=.0001,rtol=0)
    for name,(d,s) in zip(('physical','technical'),twh):
        print(f'{name}: {count:,} cells | dynamic {d:.5f}, static {s:.5f} TWh/year | DR {100*(s/d-1):.5f}%')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    verify(p.parse_args().data)
