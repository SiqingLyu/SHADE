from probe import *
from concurrent.futures import ThreadPoolExecutor
from datetime import date
def main():
    sites=pd.read_csv(OLD/'AB_grid_values.csv').set_index('label')
    with rio.open(M/'Annual/2018_roof_area_total.tif') as ds:
        xy=[ds.index(v.longitude,v.latitude) for v in sites.itertuples()]
        roof=[float(v[0]) for v in ds.sample([(v.longitude,v.latitude) for v in sites.itertuples()])]
        tr=ds.transform
    days=[date(2018,m,d) for m in range(1,13) for d in [5,15,25]]
    def read(dt):
        records=[]
        for hour in range(10):
            folder=M/str(dt.month)/str(dt.day)
            with rio.open(folder/f'{hour:02}_mechanism_area_4band.tif') as a,rio.open(folder/f'{hour:02}_valid_area.tif') as b:
                assert tr==a.transform==b.transform
                for (site,(r,c),total) in zip(sites.index,xy,roof):
                    win=Window(c,r,1,1)
                    gate=float(a.read(4,window=win).item());sun=float(b.read(1,window=win).item())
                    assert 0<=sun<=gate+.03 and 0<=gate<=total+.03
                    records.append(dict(site=site,date_UTC=dt.isoformat(),hour_UTC=hour,grid_row=r,grid_col=c,roof_m2=total,both_eligible_m2=gate,joint_sunlit_m2=sun,affected_fraction=(1-sun/gate) if gate>0 else np.nan))
        return records
    with ThreadPoolExecutor(max_workers=6) as pool:
        allv=pd.DataFrame([v for call in pool.map(read,days) for v in call])
    dest=OUT/'source_data'
    allv.to_csv(dest/'AB_national_36_hourly.csv',index=False)
    both=allv.both_eligible_m2>0
    np.testing.assert_allclose(allv.loc[both,'both_eligible_m2'],allv.loc[both,'roof_m2'],atol=.05)
    daily=allv.groupby(['site','date_UTC']).affected_fraction.agg(['mean','min','max','count']).reset_index()
    daily.to_csv(dest/'AB_national_36_date_summary.csv',index=False)
    audits=[]
    for site in sites.index:
        old=pd.read_csv(OLD/(site+'_hourly_UTC00to09_3650.csv'))
        selected=allv.query('site==@site').merge(old,on=['date_UTC','hour_UTC'],validate='one_to_one')
        elig=selected.both_eligible_m2.gt(0)&selected.original_eligible_simulated_daylight
        delta=(selected.affected_fraction-selected.combined_affected_roof_area_ratio)[elig]
        audits.append(dict(site=site,n_old_full_shadow_assumptions=int(old.assumed_full_shadow_missing_selected_hour.sum()),annual_selected_hours=len(old),national_dates=len(days),national_hours=len(selected),national_kept=int(selected.both_eligible_m2.gt(0).sum()),common_comparable_hours=int(elig.sum()),different_by_more_than_0_1_pp=int((abs(delta)>.001).sum()),maximum_difference_pp=float(100*abs(delta).max()),old_roof_m2=float(sites.loc[site,'roof_area_m2']),new_roof_m2=float(selected.roof_m2.iloc[0])))
    pd.DataFrame(audits).to_csv(OUT/'qa/AB_temporal_source_comparison.csv',index=False)
    print(audits)
if __name__=='__main__':main()
