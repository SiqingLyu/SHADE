"""Validate actual weather-hour closure on full 1-km cells within the Beijing production tile."""
from physical import OUT,PRE
from pathlib import Path
import json,sys
from datetime import date
from zipfile import ZipFile
import numpy as np,pandas as pd,rasterio
from rasterio.windows import Window
from rasterio.transform import rowcol
sys.path.insert(0,str(PRE/'code'))
from integrate import SOURCE
from eligibility import PACKAGE,masks
from job import AREA,DATES,save
def main():
    key='116p0_39p8'
    geom=Path('__ROOT_GRID_ARCHIVE__/V100_joint_v4/geometry')/('CBRA_2018_'+key+'.npz')
    spec=json.loads((PACKAGE/'roof_area_2018_v3/grids.json').read_text('utf8'))[key]
    gt=rasterio.Affine(*spec['transform'][:6]);west,south,east,north=rasterio.transform.array_bounds(*spec['shape'],gt)
    with np.load(SOURCE/'national_analysis_index.npz') as z:r,c=z['row'],z['col']
    with rasterio.open(AREA/'Annual/2018_roof_area_total.tif') as ds:
        tr=ds.transform;roof=ds.read(1)[r,c].astype(float)
    x=tr.c+c*tr.a;y=tr.f+r*tr.e
    use=(x>=west)&(x+tr.a<=east)&(y<=north)&(y+tr.e>=south)
    idx=np.flatnonzero(use);xr,xc=r[idx],c[idx];ro,co=xr.min(),xc.min();win=Window(int(co),int(ro),int(xc.max()-co+1),int(xr.max()-ro+1))
    with np.load(geom) as z:
        keep=(z['cell']>=0)&use[np.maximum(z['cell'],0)]
        group=np.searchsorted(idx,z['cell'][keep]);flat=z['flat'][keep];pr,pc=np.divmod(flat,spec['shape'][1])
    x0,y0,dx,dy=json.loads(ZipFile(PACKAGE/'national_terrain_patch_check/terrain_roof_demand_2018.zip').read('index.json'))['reference']
    px,py=gt*(pc+.5,pr+.5)
    px=x0+(np.floor((px-x0)/dx)+.5)*dx;py=y0-(np.floor((y0-py)/dy)+.5)*dy
    codes=(np.floor(px*2)*1000+np.floor(py*2)).astype(int);tags,which=np.unique(codes,return_inverse=True)
    top=gt.f+pr*gt.e;area=(6378137.**2*np.deg2rad(gt.a)*(np.sin(np.deg2rad(top))-np.sin(np.deg2rad(gt.f+(pr+1)*gt.e)))).astype('float32').astype(float)
    np.testing.assert_allclose(np.bincount(group,weights=area),roof[idx],rtol=2e-7,atol=.12)
    tx,ty=tr*(xc+.5,xr+.5)
    weather=pd.read_csv(PRE/'qa/weather_inputs.csv').query("kind=='GHI'").copy()
    weather['utc']=pd.to_datetime(weather.path.map(lambda p:Path(p).stem),format='%Y%m%d%H')
    local=weather.utc+pd.Timedelta(hours=8);weather['month']=local.dt.month;weather['day']=np.select([local.dt.day<=10,local.dt.day<=20],[5,15],default=25)
    samples=[];grid_info=None
    def values(ds,band):return ds.read(band,window=win)[xr-ro,xc-co].astype(float)
    for m,d in DATES:
        dt=date(2018,m,d);folder=AREA/str(m)/str(d)
        source=PACKAGE/'beijing_uint8_36/building_bjt24'/key/(dt.strftime('%Y%m%d')+'.tif')
        with rasterio.open(source) as ds:
            bw=ds.read(1).ravel()[flat];be=int(ds.tags()['ELIGIBLE_BJT_BITMASK'])
        dummy=dict(terrain=tags,building=np.zeros(len(tags),int),centres=np.array([[116.25,40.05]]))
        bm,tm=masks(dummy,dt);assert int(bm[0])==be
        for h,met in weather[(weather.month==m)&(weather.day==d)].groupby(weather.utc.dt.hour):
            bit=1<<((h+8)%24)
            with rasterio.open(folder/f'{h:02}_mechanism_area_4band.tif') as f:
                terrain_sun,overlap,gate=[values(f,i) for i in [2,3,4]]
            with rasterio.open(folder/f'{h:02}_valid_area.tif') as f:joint=values(f,1)
            eligible=((tm&bit)!=0)[which] if be&bit else np.zeros(len(flat),bool)
            measured=np.bincount(group[eligible],weights=area[eligible],minlength=len(idx))
            np.testing.assert_allclose(measured,gate,rtol=2e-7,atol=.12)
            obs=eligible&(bw&bit==0)
            loss_b=np.bincount(group[obs],weights=area[obs],minlength=len(idx))
            loss_t=gate-(terrain_sun if be&bit else 0)
            loss=gate-joint;eps=loss-(loss_b+loss_t-overlap)
            for row in met.itertuples():
                with rasterio.open(row.path) as f:
                    if grid_info is None:
                        ry,cx=rowcol(f.transform,tx,ty);ry=np.asarray(ry);cx=np.asarray(cx);grid_info=f.transform
                        rw,cw=int(ry.min()),int(cx.min());box=Window(cw,rw,int(cx.max()-cw+1),int(ry.max()-rw+1))
                    assert grid_info==f.transform
                    v=f.read(1 if f.count<24 else h+1,window=box)[ry-rw,cx-cw]
                    flux=np.maximum(v,0).astype(float)*.001
                samples.append(dict(UTC=row.utc,signed_epsilon_kWh=float(eps@flux),sum_absolute_cell_epsilon_kWh=float(abs(eps)@flux),joint_loss_kWh=float(loss@flux),cells=len(idx)))
    f=pd.DataFrame(samples);assert len(f)==5891
    f.to_csv(OUT/'source_data/beijing_actual_hourly_closure.csv',index=False,encoding='utf-8-sig')
    k=f.signed_epsilon_kWh.abs().idxmax()
    rec=dict(geography='full master cells inside Beijing tile 116p0_39p8; excludes tile-edge cells',cells=len(idx),actual_weather_hours=len(f),peak_hour_UTC=str(f.loc[k,'UTC']),max_abs_hourly_signed_epsilon_kWh=float(abs(f.loc[k,'signed_epsilon_kWh'])),annual_epsilon_kWh=f.signed_epsilon_kWh.sum(),joint_loss_kWh=f.joint_loss_kWh.sum(),epsilon_pct_of_joint_loss=100*f.signed_epsilon_kWh.sum()/f.joint_loss_kWh.sum())
    pd.DataFrame([rec]).to_csv(OUT/'source_data/beijing_tile_interior_closure.csv',index=False,encoding='utf-8-sig')
    save(OUT/'qa/beijing_actual_hourly.json',rec)
if __name__=='__main__':main()

