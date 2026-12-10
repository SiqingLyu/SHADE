"""Rebuild Fig. 1b data using the common hours and the national spherical grid."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

OUT=Path(__file__).resolve().parents[1]
PRE=OUT.parent/'fig1_fig4'
C=OUT.parent/'common_time_domain'
SRC=OUT/'source_data'
QA=OUT/'qa'
for folder in [SRC,QA,OUT/'figures',OUT/'numbers']:folder.mkdir(exist_ok=True)
def read(name):return pd.read_csv(PRE/'source_data'/(name+'.csv'))
def temporal():
    v=read('AB_national_36_hourly')
    v['valid']=v.both_eligible_m2.gt(0)
    assert np.array_equal(v.valid,v.affected_fraction.notna())
    assert len(v)==720 and not v.duplicated(['site','date_UTC','hour_UTC']).any()
    np.testing.assert_allclose(v.loc[v.valid,'affected_fraction'],1-v.loc[v.valid,'joint_sunlit_m2']/v.loc[v.valid,'both_eligible_m2'],atol=1e-12)
    allowed=v.groupby('hour_UTC').valid.all()
    hours=allowed.index[allowed].tolist()
    assert hours==list(range(1,9))
    v['used_in_fixed8_comparison']=v.hour_UTC.isin(hours)
    fixed=v[v.used_in_fixed8_comparison].copy()
    assert len(fixed)==576 and fixed.valid.all()
    np.testing.assert_allclose(fixed.roof_m2,fixed.both_eligible_m2,rtol=1e-7)
    v.to_csv(QA/'hourly_window_audit.csv',index=False)
    fixed.drop(columns=['valid','used_in_fixed8_comparison']).to_csv(QA/'UTC01_08_observed_hourly.csv',index=False)
    keys=['site','date_UTC']
    def stats(frame):return frame.groupby(keys).affected_fraction.agg(['mean','min','max','count'])
    variable=stats(v);daily=stats(fixed)
    np.testing.assert_allclose(variable,read('AB_national_36_date_summary').set_index(keys).loc[variable.index],atol=1e-13)
    assert daily['count'].eq(8).all()
    daily.to_csv(QA/'UTC01_08_observed_date_summary.csv')
    comp=variable.add_prefix('variable_').join(daily.add_prefix('fixed_'))
    edges=v[v.hour_UTC.isin([0,9])].pivot(index=keys,columns='hour_UTC',values='affected_fraction')
    comp['UTC00_fraction']=edges[0];comp['UTC09_fraction']=edges[9]
    comp['variable_minus_fixed_pp']=100*(comp.variable_mean-comp.fixed_mean)
    comp.to_csv(QA/'AB_36_variable_vs_fixed.csv')
    changes=[]
    for site,frame in v.groupby('site'):
        groups=[(date,part.set_index('hour_UTC').loc[lambda x:x.valid,'affected_fraction']) for date,part in frame.groupby('date_UTC')]
        for (before,old),(after,new) in zip(groups,groups[1:]):
            shared=old.index.intersection(new.index);difference=100*(new.mean()-old.mean())
            common=100*(new.loc[shared].mean()-old.loc[shared].mean())
            fixed_change=100*(new.loc[hours].mean()-old.loc[hours].mean())
            changes.append(dict(site=site,start=before,end=after,start_n=len(old),end_n=len(new),common_hours=','.join(map(str,shared)),variable_change_pp=difference,same_hours_change_pp=common,hour_set_contribution_pp=difference-common,fixed_8_change_pp=fixed_change))
    pd.DataFrame(changes).to_csv(QA/'adjacent_day_decomposition.csv',index=False)
    for site,part in comp.groupby(level='site'):
        print(site,'fixed winter extreme, summer minimum, extrema days',part.fixed_mean.max()*100,part.fixed_mean.min()*100,part.fixed_mean.idxmax(),part.fixed_mean.idxmin())
        print(part.loc[(site,['2018-01-25','2018-02-05','2018-10-15','2018-10-25','2018-12-05','2018-12-15','2018-12-25']),['variable_mean','fixed_mean']].to_string())
    return hours

def spatial():
    profile=read('profile_all_grid_cells')
    r=profile.grid_row.to_numpy(int);c=profile.grid_col.to_numpy(int)
    window=Window(int(c.min()),int(r.min()),int(c.max()-c.min()+1),int(r.max()-r.min()+1))
    with rasterio.open(C/'raster/cell_area_m2.tif') as ds:
        tr=ds.transform
        north=tr.f+r*tr.e
        area=6378137.**2*abs(np.deg2rad(tr.a))*(np.sin(np.deg2rad(north))-np.sin(np.deg2rad(north+tr.e)))
        local=ds.read(1,window=window)[r-r.min(),c-c.min()]
        valid=profile.roof_area_m2.to_numpy()>0
        np.testing.assert_allclose(local[valid],area[valid],rtol=6e-8)
    profile['grid_area_m2']=area
    profile['building_density_pct']=100*profile.roof_area_m2/area
    with rasterio.open(C/'raster/density.tif') as ds:
        assert tr==ds.transform
        reference=ds.read(1,window=window)[r-r.min(),c-c.min()]
        np.testing.assert_allclose(reference[valid]*100,profile.building_density_pct[valid],rtol=3e-7,atol=1e-6)
    profile.to_csv(SRC/'profile_all_grid_cells.csv',index=False)
    strip=profile[profile.valid_relief].groupby('longitude').agg(mean_terrain_relief_m=('terrain_relief_m','mean'),mean_building_density_pct=('building_density_pct','mean'),valid_grid_cells=('grid_row','size'),roof_grid_cells=('roof_area_m2',lambda v:(v>0).sum())).reset_index()
    strip.to_csv(SRC/'longitude_relief_density_profiles.csv',index=False)
    for name in ['Jan05_UTC01to07_b1_roof_grid_samples','AB_grid_values']:
        old=read(name)
        new=old.drop(columns='building_density_pct').merge(profile[['grid_row','grid_col','grid_area_m2','building_density_pct']],on=['grid_row','grid_col'],validate='one_to_one')
        assert len(new)==len(old) and new.affected_roof_fraction.equals(old.affected_roof_fraction)
        new.to_csv(SRC/(name+'.csv'),index=False)
        if name=='AB_grid_values':print(new[['label','grid_area_m2','building_density_pct']].to_string(index=False))
    print('Max profile/scatter density',strip.mean_building_density_pct.max(),profile.building_density_pct.max())
if __name__=='__main__':
    temporal();spatial()
