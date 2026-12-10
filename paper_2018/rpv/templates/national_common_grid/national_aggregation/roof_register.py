"""Produce stage-independent roof denominators for paper, SI, figures and raw exports."""
from master import *

def main():
    roof=read(ROOF)
    full=np.ones(len(roof),bool)
    support=full.copy()
    with np.load(META/'possible_incomplete_mechanism_cells.npz') as gap:
        support[gap['ids']]=False
    with np.load(WORK/'national_native_source.npz') as native:
        urban=native['gub']
        np.testing.assert_array_equal(native['roof'],roof)
    with np.load(META/'unified_static_factors.npz') as f:
        classified=f['classified_suitable'];historical=f['shared_suitable'];physical=f['physical_static']
    types=[read(SPLIT,i) for i in range(1,5)]
    rows=[];static=[]
    roofhash=digest(ROOF)
    for label,mask in [('parent',full),('complete_shadow_tiles',support),('incomplete_shadow_tiles',~support)]:
        for region,sub in [('National',full),('GUB urban',urban),('GUB nonurban',~urban)]:
            sel=mask&sub
            parts=[t[sel].sum()/1e6 for t in types]
            rows.append(dict(scope=label,region=region,cells=int(sel.sum()),all_roof_km2=roof[sel].sum()/1e6,
                             **dict(zip([t+'_km2' for t in TYPES],parts)),four_types_sum_minus_total_m2=(sum(parts)-roof[sel].sum()/1e6)*1e6,roof_sha256=roofhash))
        for key,(_,pfpath,cfpath,_) in SCHEMES.items():
            capacity=(historical if key==HIST else classified)[mask]*read(pfpath)[mask]*.168
            energy=capacity*read(cfpath)[mask]
            static.append(dict(scope=label,scenario=key,cells=int(mask.sum()),roof_km2=roof[mask].sum()/1e6,
                physical_static_TWh=physical[mask].sum()/1e9,static_technical_TWh=energy.sum()/1e9,capacity_GW=capacity.sum()/1e6,
                equivalent_hours=energy.sum()/capacity.sum(),roof_sha256=roofhash))
    df=pd.DataFrame(rows); national=df[df.region=='National'].set_index('scope')
    for field in ['cells','all_roof_km2',*[t+'_km2' for t in TYPES]]:
        np.testing.assert_allclose(national.loc['parent',field],national.loc[['complete_shadow_tiles','incomplete_shadow_tiles'],field].sum(),rtol=1e-12)
        for label,group in df.groupby('scope'):
            np.testing.assert_allclose(group.iloc[0][field],group.iloc[1:][field].sum(),rtol=1e-12)
    csv(META/'national_roof_register.csv',rows)
    csv(META/'national_static_by_support.csv',static)
    write_grid(RASTERS/'complete_shadow_tile_coverage.tif',support.astype(float),'1 = full archived tile coverage; 0 = missing whole or part')
    print(national.to_string(),flush=True)
if __name__=='__main__':main()

