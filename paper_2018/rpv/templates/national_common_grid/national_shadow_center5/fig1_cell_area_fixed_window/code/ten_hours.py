"""Sensitivity of a fixed 10-clock-hour denominator to assigning all excluded roofs 100%."""
from data import OUT,PRE,QA,SRC
from datetime import datetime,timezone
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, dates as md
ROOT=OUT/'ten_hour_assumption_comparison'
ROOT.mkdir(exist_ok=True)
sys.path.insert(0,str(OUT.parents[2]/'National_Shadow_2018_center5/roof_area_2018_v3'))
from solar_utc import sun_vector_utc

def main():
    v=pd.read_csv(QA/'hourly_window_audit.csv')
    sites=pd.read_csv(OUT/'source_data/AB_grid_values.csv').set_index('label')
    with np.load(OUT.parent/'qa/final_cells.npz') as z:
        positions={s:np.flatnonzero((z['row']==p.grid_row)&(z['col']==p.grid_col)).item() for s,p in sites.iterrows()}
    geo={}
    with np.load(OUT.parent/'qa/roof_solar_locations.npz') as z:
        cell=z['cell'];building=z['building'];terrain=z['terrain'];centres=z['centres']
        for site,idx in positions.items():
            ids=np.flatnonzero(cell==idx)
            assert len(ids)>0
            b=centres[building[ids]]
            tag=terrain[ids];t=np.column_stack([(tag//1000)/2+.25,(tag%1000)/2+.25])
            geo[site]=np.vstack((b,t))
    limits=[]
    for r in v.itertuples():
        time=datetime.strptime(r.date_UTC,'%Y-%m-%d').replace(hour=int(r.hour_UTC),tzinfo=timezone.utc)
        loc=geo[r.site]
        angle=np.rad2deg(np.arcsin(sun_vector_utc(time,loc[:,1],loc[:,0])[:,2]))
        assert (angle.min()>5)==r.valid
        limits.append([angle.min(),angle.max()])
    v[['min_product_centre_elevation_deg','max_product_centre_elevation_deg']]=limits
    v['value_source']=np.where(v.valid,'product','assumed_100pct')
    v['assumed_fraction']=v.affected_fraction.fillna(1.)
    v['lower_fraction']=v.affected_fraction.fillna(0.)
    v['excluded_angle_class']=np.select([v.valid,v.max_product_centre_elevation_deg.le(0),v.min_product_centre_elevation_deg.gt(0)],['eligible','below_horizon_both','above_horizon_low_sun'],default='product_centres_straddle_horizon')
    v.to_csv(ROOT/'UTC00_09_hourly.csv',index=False)
    print(v.loc[~v.valid].groupby(['site','excluded_angle_class']).size())
    s=v.groupby(['site','date_UTC']).agg(ten_hour_mean=('assumed_fraction','mean'),ten_hour_min=('assumed_fraction','min'),ten_hour_max=('assumed_fraction','max'),ten_hour_mean_lower_bound=('lower_fraction','mean'),observations=('valid','sum')).reset_index()
    s['imputed_hours']=10-s.observations
    comp=pd.read_csv(QA/'AB_36_variable_vs_fixed.csv')[['site','date_UTC','variable_mean','fixed_mean']]
    s=s.merge(comp,on=['site','date_UTC'],validate='one_to_one')
    assert (s.imputed_hours.between(0,2)).all()
    np.testing.assert_allclose(s.ten_hour_mean-s.ten_hour_mean_lower_bound,s.imputed_hours/10,atol=1e-14)
    s.to_csv(ROOT/'UTC00_09_36_dates.csv',index=False)
    official=v.drop(columns=['used_in_fixed8_comparison','lower_fraction']).rename(columns={'affected_fraction':'product_affected_fraction','assumed_fraction':'figure_affected_fraction'})
    official.to_csv(SRC/'AB_national_36_hourly.csv',index=False)
    summary=s.rename(columns={'ten_hour_mean':'mean','ten_hour_max':'max','ten_hour_min':'min','observations':'product_hours'})
    summary['count']=summary.product_hours+summary.imputed_hours
    assert summary['count'].eq(10).all()
    summary[['site','date_UTC','mean','min','max','count','product_hours','imputed_hours','ten_hour_mean_lower_bound']].to_csv(SRC/'AB_national_36_date_summary.csv',index=False)
    for site,t in s.groupby('site'):
        print(site,t[t.date_UTC.isin(['2018-01-25','2018-02-05','2018-10-15','2018-10-25','2018-12-05','2018-12-15','2018-12-25'])][['date_UTC','variable_mean','fixed_mean','ten_hour_mean','imputed_hours']].to_string(index=False))
        print('max',t.loc[t.ten_hour_mean.idxmax(),['date_UTC','ten_hour_mean']].to_dict())
    plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.spines.right':False,'axes.spines.top':False})
    fig,axs=plt.subplots(2,1,figsize=(7.7,4.9),sharex=True,sharey=True,layout='constrained')
    for (site,t),ax in zip(s.groupby('site'),axs):
        x=pd.to_datetime(t.date_UTC)
        ax.fill_between(x,100*t.ten_hour_mean_lower_bound.to_numpy(),100*t.ten_hour_mean.to_numpy(),color='#e8bb79',alpha=.30,lw=0,label='10 h: bounds for unsimulated hours')
        ax.plot(x,100*t.variable_mean,color='#878c92',ls=':',lw=1.45,label='Original: eligible hours (8–10)')
        ax.plot(x,100*t.fixed_mean,color='#336b55',marker='.',lw=1.45,label='Fixed 8 h: product')
        ax.plot(x,100*t.ten_hour_mean,color='#ad5917',marker='.',lw=1.45,label='Fixed 10 h: 100% assumption')
        ax.text(.02,.92,'Site '+site,ha='left',va='top',transform=ax.transAxes,fontweight='bold')
        ax.grid(axis='y',alpha=.2);ax.set_ylim(-1,53)
        ax.set_ylabel('Mean affected roof area (%)')
    axs[-1].xaxis.set_major_locator(md.MonthLocator())
    axs[-1].xaxis.set_major_formatter(md.DateFormatter('%b'))
    axs[-1].set_xlim(pd.Timestamp('2018-01-01'),pd.Timestamp('2018-12-31'))
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',frameon=False,ncol=2,fontsize=8)
    fig.savefig(ROOT/'window_assumption_comparison.png',dpi=300);plt.close(fig)
if __name__=='__main__':main()
