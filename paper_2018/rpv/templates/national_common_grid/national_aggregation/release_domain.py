"""Publish exactly one national analysis domain, separate from the retained inventory."""
from master import *
from rasterio.windows import Window
PUB=HERE/'national_results_2260409_cells'
SRC=PUB/'source_data'
GRID=PUB/'grids'
for folder in (PUB,SRC,GRID):folder.mkdir(exist_ok=True)

def support():
    ok=np.ones(len(row),bool)
    g=np.load(META/'possible_incomplete_mechanism_cells.npz')
    np.testing.assert_array_equal(row[g['ids']],g['row'])
    np.testing.assert_array_equal(col[g['ids']],g['col'])
    ok[g['ids']]=False
    assert ok.sum()==2260409
    return ok

def keep_layer(path,dest,ok,units):
    with rasterio.open(path) as src:
        assert src.transform==transform and src.crs==crs
        coverage=np.zeros(src.shape,bool);coverage[row[ok],col[ok]]=True
        tmp=dest.with_suffix('.tmp.tif')
        with rasterio.open(tmp,'w',**dict(src.profile,nodata=-9999,dtype='float32',compress='deflate',predictor=3)) as dst:
            for start in range(0,src.height,256):
                stop=min(start+256,src.height)
                win=Window(0,start,src.width,stop-start)
                a=src.read(window=win,masked=True).astype('float32').filled(-9999)
                a[:,~coverage[start:stop]]=-9999
                dst.write(a,window=win)
            dst.update_tags(statistical_domain='2260409 complete-shadow cells',units=units,roof_source=str(ROOF),analysis_scope='all national quantitative results')
        os.replace(tmp,dest)

def static():
    ok=support()
    save_npz(SRC/'national_analysis_index.npz',row=row[ok],col=col[ok],parent_positions=np.flatnonzero(ok))
    keep_layer(ROOF,GRID/'roof_m2.tif',ok,'m2')
    keep_layer(SPLIT,GRID/'roof_four_types_m2.tif',ok,'m2; bands rural, urban residential, industrial, public')
    for path in [*RASTERS.glob('*_static_kWh.tif'),RASTERS/'physical_unshaded_kWh.tif',RASTERS/'roof_density_wgs84_fraction.tif',RASTERS/'static_weighted_BF.tif',RASTERS/'classified_suitable_area_m2.tif']:
        units='fraction' if ('fraction' in path.name or 'BF' in path.name) else 'm2' if 'area' in path.name else 'kWh'
        keep_layer(path,GRID/path.name,ok,units)
    area=pd.read_csv(META/'national_roof_register.csv').query("scope=='complete_shadow_tiles'")
    table=pd.read_csv(META/'national_static_by_support.csv').query("scope=='complete_shadow_tiles'")
    csv(SRC/'national_roof_area.csv',area);csv(SRC/'national_static.csv',table)
    with rasterio.open(GRID/'roof_m2.tif') as ds:
        v=ds.read(1,masked=True)
        assert v.count()==ok.sum()
        np.testing.assert_allclose(v.sum(dtype='float64')/1e6,68969.08009499594,atol=1e-8,rtol=0)
    write_json(SRC/'area_contract.json',dict(statistical_cells=int(ok.sum()),rooftop_km2=float(v.sum(dtype='float64')/1e6),
        parent_cells=len(ok),parent_rooftop_km2=float(read(ROOF).sum()/1e6),excluded_cells=int((~ok).sum()),source_master=str(ROOF),source_index_sha256=digest(IDX),
        analysis_index_sha256=digest(SRC/'national_analysis_index.npz'),analysis_roof_sha256=digest(GRID/'roof_m2.tif'),
        analysis_four_types_sha256=digest(GRID/'roof_four_types_m2.tif'),zero_policy='Outside sample stored as NoData. Within-sample observed zero retained.'))

def physical(method):
    ok=support()
    raw=np.load(WORK/'national_native_source.npz')
    with np.load(META/'unified_static_factors.npz') as f:
        source={k:raw[k][ok] for k in ['row','col','gub','lat','lon','area_km2','relief']}
        for key,k in [('roof','roof'),('density','model_density'),('nominal_density','nominal_density'),('static_physical','physical_static'),('theory','theory')]:
            source[key]=f[k][ok]
    if method=='independent':
        orig=read(DATA/'physical_dynamic_true_coordinates_common_domain_kWh.tif')
        archive=np.load(BATCHES/'01_05_archive.npz')['physical']
        added=np.load(WORK/'mechanism_batches/01_5.npz')['combined_sunlit']
        source['physical']=(orig-archive+added)[ok]
    else:
        with np.load(META/'national_corrected_source.npz') as z:
            source['physical']=z['physical'][ok]
            source.update({k:z[k][ok] for k in ('technical','static_technical','dr_technical')})
    d=source['physical'];s=source['static_physical']
    assert (d>0).all()
    source['dr_physical']=100*(s-d)/d
    target=SRC/('physical_independent_check.npz' if method=='independent' else 'national_corrected_source.npz')
    save_npz(target,**source)
    return target

def annual():
    ok=support()
    for glob,unit in [('*_dynamic_kWh.tif','kWh'),('*_DR_pct.tif','%'),('physical_loss_kWh.tif','kWh'),('physical_loss_per_roof_kWh_m2.tif','kWh/m2')]:
        for p in RASTERS.glob(glob):keep_layer(p,GRID/p.name,ok,unit)
    for n in ['national_and_GUB_potential_DR.csv','SI_Table25.csv','january_replacement_by_scenario.csv']:
        f=pd.read_csv(META/n)
        csv(SRC/n,f.loc[f.domain=='complete_shadow_tiles'])
    physical('direct')
    stages=pd.read_csv(SRC/'national_and_GUB_potential_DR.csv')
    assert np.all(stages.loc[stages.group=='National','cells']==ok.sum())
    tabs=pd.read_csv(SRC/'SI_Table25.csv')
    assert len(tabs)==5 and (tabs.used_cells==ok.sum()).all()

if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='static':static()
        elif arg=='independent':print(physical(arg),flush=True)
        elif arg=='annual':annual()
        else:raise ValueError(arg)

