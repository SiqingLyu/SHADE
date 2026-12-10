"""Collect common-domain keys and scientific denominators for all downstream joins."""
import geopandas as gpd
from rasterio.features import rasterize
from master import *
from release_domain import SRC,support
from figure1_revised import ORIGINAL

def main():
    m=support()
    idx=np.load(SRC/'national_analysis_index.npz')
    rr,cc=row[m],col[m]
    np.testing.assert_array_equal(idx['row'],rr);np.testing.assert_array_equal(idx['col'],cc)
    key=rr.astype('int64')*profile['width']+cc
    assert np.unique(key).size==len(key)
    with np.load(WORK/'national_native_source.npz') as native, np.load(META/'unified_static_factors.npz') as f:
        raw=f['roof'][m]; area=native['area_km2'][m]
        dens=f['model_density'][m]
        np.testing.assert_allclose(dens,np.clip(raw/(area*1e6),0,1),atol=1e-12)
        joined=dict(grid_id=key,row=rr,col=cc,lon_deg=native['lon'][m],lat_deg=native['lat'][m],grid_area_km2=area,
                    roof_m2=raw,GUB_urban=native['gub'][m],relief_m=native['relief'][m],density_fraction=dens,
                    density_before_cap=raw/(area*1e6),weighted_BF=f['bf'][m],classified_suitable_m2=f['classified_suitable'][m])
    shapes=gpd.read_file(ORIGINAL/'source_data/national/loss_cities_total.shp').to_crs(crs)
    ids=rasterize(((g,int(code)) for g,code in zip(shapes.geometry,shapes.ct_adcode)),out_shape=(profile['height'],profile['width']),transform=transform,dtype='int32',all_touched=False)
    joined['admin_code']=ids[rr,cc] # 0 means unassigned by the polygon centre rule
    for i,t in enumerate(TYPES,1):joined[t+'_roof_m2']=read(SPLIT,i)[m]
    np.testing.assert_allclose(sum(joined[t+'_roof_m2'] for t in TYPES),raw,atol=.125,rtol=2e-7)
    save_npz(SRC/'national_grid_attributes.npz',**joined)
    csv(SRC/'class_and_scenario_sources.csv',[dict(scenario=k,PF=str(v[1]),annual_CF=str(v[2]),hourly_CF=str(v[0]),dynamic_archive=str(v[3]),
        static_rule='classified' if k!=HIST else 'historical shared',verification='national_static.csv') for k,v in SCHEMES.items()])
    finite=np.isfinite(joined['relief_m'])
    write_json(SRC/'grid_attributes_QA.json',dict(cells=len(key),width=profile['width'],grid_id_rule='zero-based row * width + col',
        area_km2=raw.sum()/1e6,urban=int(joined['GUB_urban'].sum()),rural=int((~joined['GUB_urban']).sum()),relief_nonfinite=int((~finite).sum()),
        relief_negative=int((finite&(joined['relief_m']<0)).sum()),capped_density_cells=int((joined['density_before_cap']>1).sum()),
        no_admin=int((joined['admin_code']==0).sum()),output_sha256=digest(SRC/'national_grid_attributes.npz'),
        caveat='admin_code=0 retained for national totals; modelling subsets record their own exclusions.'))
    print('attributes verified',len(key),flush=True)
if __name__=='__main__':main()

