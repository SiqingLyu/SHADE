"""Final national domain, spherical land area, benchmark and paired shadow decomposition."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
BASE = OUT.parent / 'national_aggregation/national_results_2260409_cells'
SRC = BASE / 'source_data'
ANNUAL = OUT/'raster'
A = 'Shi_geometry_Jacobson2018'
SC = OUT/'source_data'
R = OUT/'raster'
TYPES = ['rural','urban_residential','industry','public']
used = set()
def usedfile(path):
    p=Path(path)
    used.add(str(p.resolve()))
    return p
def table(name, data):
    pd.DataFrame(data).to_csv(SC/(name+'.csv'),index=False,encoding='utf-8-sig')
def rate(s,d):
    return 100*(s-d)/d

def main():
    with np.load(usedfile(SRC/'national_grid_attributes.npz')) as z:
        row,col,lat,lon,roof,urban,relief,admin,old_density = [z[k] for k in ['row','col','lat_deg','lon_deg','roof_m2','GUB_urban','relief_m','admin_code','density_fraction']]
        areas=np.array([z[t+'_roof_m2'] for t in TYPES],dtype=float)
        old_area=z['grid_area_km2']
    with np.load(usedfile(SRC/'national_analysis_index.npz')) as z:
        np.testing.assert_array_equal(row,z['row'])
        np.testing.assert_array_equal(col,z['col'])
    with rasterio.open(usedfile(BASE/'grids/roof_m2.tif')) as ds:
        transform,profile=ds.transform,ds.profile
        np.testing.assert_array_equal(ds.read(1)[row,col],roof)
    assert len(np.unique(row.astype('int64')*profile['width']+col))==2260409
    assert urban.sum()==178875 and abs(roof.sum()/1e6-68969.080095)<1e-6
    def read(path):
        with rasterio.open(usedfile(path)) as f:
            assert (f.transform, f.crs,f.height,f.width)==(transform,profile['crs'],profile['height'],profile['width']),path
            v=f.read(1)[row,col].astype(float)
            assert np.isfinite(v).all() and (f.nodata is None or (v!=f.nodata).all()),path
            return v
    def grid(name,values,unit):
        with rasterio.open(R/(name+'.tif'),'w',**dict(profile,dtype='float32',compress='deflate',predictor=3,nodata=-9999,count=1)) as f:
            a=np.full((f.height,f.width),-9999,np.float32)
            a[row,col]=values
            f.write(a,1)
            f.update_tags(units=unit,domain_cells=2260409,radius_m=6378137)
    # Recover official accumulated double precision for figure class assignment near zero.
    keys=['theory','joint_observed','building_sunlit','terrain_shadow','overlap_shadow']
    e={k:np.zeros(len(row)) for k in keys}
    batches=sorted((OUT/'periods').glob('*/energy_kWh.npz'))
    assert len(batches)==36
    for path in batches:
        with np.load(usedfile(path)) as z:
            for k in keys:e[k]+=z[k]
    theory,d,building,terrain,overlap=(e[k] for k in keys)
    for k in keys:np.testing.assert_allclose(e[k],read(ANNUAL/(k+'.tif')),rtol=6e-8)
    with np.load(usedfile(SRC/'national_corrected_source.npz')) as z:
        np.testing.assert_array_equal(z['row'],row)
        np.testing.assert_array_equal(z['col'],col)
        baseline_theory=z['theory']
        old_static=z['static_physical']
        old_dynamic=z['physical']
    north=transform.f+row*transform.e
    area=6378137.**2*abs(np.deg2rad(transform.a))*(np.sin(np.deg2rad(north))-np.sin(np.deg2rad(north+transform.e)))
    density=roof/area
    assert (density>=0).all() and (density<=1).all()
    edges=np.r_[0.,np.quantile(density[urban],[.2,.4,.6,.8]),1.]
    group=np.searchsorted(edges[1:-1],density,side='left')
    weights=areas/areas.sum(axis=0)
    dfdir=Path('__ROOT_DRIVE_N__/3.Analysis/PV_Potential/National_Ours_Dynamic_Technical_from_CF_TypeArea/ours/mid_products')
    dfs=np.array([read(dfdir/f'DF_{t}_1km.tif') for t in TYPES])
    low=np.array([1,.95,1,.90])[:,None]
    high=np.array([.85,.70,.90,.60])[:,None]
    bf=low+(high-low)*np.clip((density-.05)/.35,0,1)
    weighted=(bf*weights).sum(axis=0)
    suitable=roof*(weights*bf*dfs).sum(axis=0)
    # Keep the annual GHI input of the static benchmark fixed. The separate hourly theory is for shadow loss.
    s=baseline_theory*weighted
    dr=rate(s,d)
    temporal=100*(s-building)/d
    tdr=100*terrain/d
    inter=dr-temporal-tdr
    residual=(theory-d)-(theory-building+terrain-overlap)
    np.testing.assert_allclose(d*inter/100, residual-overlap,atol=1e-6)
    for name,v,u in [('cell_area_m2',area,'m2'),('density',density,'fraction'),('weighted_BF',weighted,'fraction'),('classified_suitable_m2',suitable,'m2'),('static_physical',s,'kWh'),('physical_DR',dr,'percent'),('temporal_DR',temporal,'percent'),('terrain_DR',tdr,'percent'),('interaction_DR',inter,'percent'),('static_loss',theory-s,'kWh')]:
        grid(name,v,u)
    records=[]; pf_contrast=[]; ranges=[]; si=[]; tall=[]
    allcells=np.ones(len(row),bool)
    for label,m in [('National',allcells),('GUB urban',urban),('GUB nonurban',~urban)]:
        ranges.append(dict(scope=label,cells=m.sum(),roof_km2=roof[m].sum()/1e6,ellipsoid_area_km2=old_area[m].sum(),sphere_area_km2=area[m].sum()/1e6,old_mean_density=old_density[m].mean(),new_mean_density=density[m].mean(),old_mean_BF=(old_static[m]/baseline_theory[m]).mean(),new_mean_BF=weighted[m].mean(),unshaded_integrated_TWh=theory[m].sum()/1e9,joint_loss_TWh=(theory[m]-d[m]).sum()/1e9,v9_joint_loss_TWh=(baseline_theory[m]-old_dynamic[m]).sum()/1e9,residual_TWh=residual[m].sum()/1e9))
    def sums(stage,static,dynamic,prior):
        for label,m in [('National',allcells),('GUB urban',urban),('GUB nonurban',~urban)]:
            S,D=static[m].sum()/1e9,dynamic[m].sum()/1e9
            records.append(dict(stage=stage,scope=label,cells=m.sum(),roof_km2=roof[m].sum()/1e6,static_TWh=S,dynamic_TWh=D,DR_pct=rate(S,D),old_static_TWh=prior[m].sum()/1e9))
    sums('physical',s,d,old_static)
    scenarios=pd.read_csv(usedfile(SRC/'class_and_scenario_sources.csv')).set_index('scenario')
    previous25=pd.read_csv(usedfile(SRC/'SI_Table25.csv')).set_index('scenario')
    for key,source in scenarios.iterrows():
        if key=='submitted':continue
        pf,cf=read(source.PF),read(source.annual_CF)
        dt=read(R/f'{key}.tif')
        st=suitable*pf*.168*cf
        old=read(BASE/'grids'/f'{key}_static_kWh.tif')
        sums(key,st,dt,old)
        grid(key+'_static',st,'kWh');grid(key+'_DR',rate(st,dt),'percent')
        prior=previous25.loc[key]
        if isinstance(prior,pd.DataFrame):prior=prior.query("domain=='complete_shadow_tiles'").iloc[0]
        si.append(dict(scenario=key,cells=len(row),static_TWh=st.sum()/1e9,dynamic_TWh=dt.sum()/1e9,national_DR=rate(st.sum(),dt.sum()),**{n:prior[n] for n in ['eight_city_technical','eight_city_deployable','eight_city_net_revenue']}))
        if key!=A:continue
        oldpf=read(scenarios.loc['submitted','PF'])
        for name,p in [('old calibrated 4820',oldpf),('geometric A',pf)]:
            sv=suitable*p*.168*cf;dv=dt*(p/pf)
            pf_contrast.append(dict(PF=name,CF=A,static_TWh=sv.sum()/1e9,dynamic_TWh=dv.sum()/1e9,DR_pct=rate(sv.sum(),dv.sum())))
        residential=weights[:2].sum(axis=0)
        methods=[('Shi',suitable),('Zhang_35',.35*roof),('Kakoulaki_25_40',roof*(.25*residential+.40*(1-residential)))]
        methods += [(f'r{p:02}',(p/100)*roof) for p in range(0,71,5)]
        for method,available in methods:
            sv=available*pf*.168*cf
            for i,mask in [(-1,allcells)]+[(v,group==v) for v in range(5)]:
                static,dynamic=sv[mask].sum()/1e9,dt[mask].sum()/1e9
                tall.append(dict(method=method,group=i+1,lower=0 if i<0 else edges[i],upper=1 if i<0 else edges[i+1],
                    cells=mask.sum(),roof_km2=roof[mask].sum()/1e6,usable_km2=available[mask].sum()/1e6,
                    static_TWh=static,dynamic_TWh=dynamic,technical_DR_pct=rate(static,dynamic)))
    table('national',records);table('sphere_area_audit',ranges);table('SI_Table23',si);table('PF_only',pf_contrast);table('technical_comparison_trace',tall)
    tab=pd.DataFrame(tall); labels=['Very Sparse','Sparse','Moderate','Dense','Very Dense','Overall']
    names=['Shi','Zhang_35','Kakoulaki_25_40']
    one=tab[tab.method.isin(names)].pivot(index='group',columns='method',values='technical_DR_pct')[names].reindex([1,2,3,4,5,0])
    one.insert(0,'Interval',[f"{'[' if i==0 else '('}{edges[i]:.6f}, {edges[i+1]:.6f}]" for i in range(5)]+['All'])
    one.insert(0,'group',labels);one['cells']=[(group==i).sum() for i in range(5)]+[len(row)]
    table('SI_Table1',one)
    two=tab[tab.method.str.match('^r')].pivot(index='method',columns='group',values='technical_DR_pct')[[1,2,3,4,5,0]]
    two.columns=labels;two.insert(0,'Usable roof ratio',[int(x[1:])/100 for x in two.index]);table('SI_Table2',two)
    table('urban_density_cutpoints',[dict(group=i+1,lower=edges[i],upper=edges[i+1],urban_cells=(urban&(group==i)).sum()) for i in range(5)])
    # Preserve the audited residual separately from the geometric overlap; aggregate by integer degree.
    rb=pd.DataFrame(dict(lon=np.floor(lon).astype(int),lat=np.floor(lat).astype(int),residual_kWh=residual,absolute_kWh=abs(residual),joint_loss_kWh=theory-d))
    table('union_residual_1deg',rb.groupby(['lon','lat']).agg(cells=('residual_kWh','size'),signed_kWh=('residual_kWh','sum'),absolute_kWh=('absolute_kWh','sum'),joint_loss_kWh=('joint_loss_kWh','sum')).reset_index())
    np.savez(OUT/'qa/final_cells.npz',row=row,col=col,lat=lat,lon=lon,roof=roof,gub=urban,admin=admin,density=density,relief=relief,area=area,group=group,physical=d,static_physical=s,dr_physical=dr,temporal=temporal,terrain=tdr,interaction=inter,building_loss=theory-building,terrain_loss=terrain,theory=theory,overlap=overlap)
    (OUT/'qa/national_inputs.json').write_text(json.dumps(sorted(used),ensure_ascii=False,indent=2),encoding='utf8')
    print(pd.DataFrame(records).query("scope=='National'").to_string(index=False),flush=True)
if __name__=='__main__': main()
