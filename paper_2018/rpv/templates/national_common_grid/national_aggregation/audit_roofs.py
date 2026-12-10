"""Reproduce archived coefficients before substituting the canonical roof."""
from master import *
from pyproj import Geod

def main():
    roof = read(ROOF)
    raw = read(CFG['roof_rebuild']['path'])
    with np.load(WORK/'national_native_source.npz') as native:
        np.testing.assert_array_equal(native['row'],row)
        np.testing.assert_array_equal(native['col'],col)
        np.testing.assert_array_equal(native['roof'],roof)
        land = native['area_km2']*1e6
        nominal = native['density']
        np.testing.assert_allclose(nominal,np.clip(roof/1e6,0,1),atol=0,rtol=0)
    assert (raw>0).all() and (land>0).all()
    old_density = read(REB/'Dp_roofdensity_1km.tif')
    old_bf = read(REB/'BF_blockscale_1km.tif')
    old_suitable = read(REB/'deployable_roof_area_1km.tif')
    fr = np.stack([read(CFG['FR_'+t]['path']) for t in TYPES])
    class_area = np.stack([read(SPLIT,i) for i in range(1,5)])
    df = np.stack([read(MID/('DF_'+t+'_1km.tif')) for t in TYPES])
    df_old = read(MID/'DF_weighted_1km.tif')
    np.testing.assert_allclose(class_area.sum(0),roof,atol=.125,rtol=2e-7)
    norm_fr = fr/fr.sum(0)
    np.testing.assert_allclose(class_area,roof*norm_fr,atol=.04,rtol=1e-7)
    np.testing.assert_allclose(old_density,np.clip(raw/land,0,1),rtol=1e-6,atol=1e-6)
    corrected_density = np.clip(roof/land,0,1)
    low = np.array([1.,.95,1.,.90])[:,None]
    high = np.array([.85,.70,.90,.60])[:,None]
    def by_type(d):
        return low+(high-low)*np.clip((d-.05)/.35,0,1)
    bf_old_rebuilt = (by_type(old_density)*fr).sum(0).clip(0,1)
    errors = []
    def compare(name,x,y):
        diff = np.abs(x-y)
        errors.append(dict(comparison=name,source_sum=float(y.sum()),candidate_sum=float(x.sum()),max=float(diff.max()),rms=float(np.sqrt(np.mean(diff**2))),mean_abs=float(diff.mean()),q99=float(np.quantile(diff,.99)),rel_l1=float(diff.sum()/np.abs(y).sum())))
    compare('old BF from original density and FR',bf_old_rebuilt,old_bf)
    compare('old weighted DF',np.sum(fr*df,axis=0),df_old)
    compare('old suitable area, product of weighted BF and DF',raw*old_bf*df_old,old_suitable)
    compare('old suitable area, weighted per-type BF x DF',raw*np.sum(fr*by_type(old_density)*df,axis=0),old_suitable)
    np.testing.assert_allclose(bf_old_rebuilt,old_bf,atol=4e-7,rtol=0)
    new_bfs = by_type(corrected_density)
    bf = np.sum(norm_fr*new_bfs,axis=0).clip(0,1)
    weighted_df = np.sum(norm_fr*df,axis=0)
    candidate_classified = roof*np.sum(norm_fr*new_bfs*df,axis=0)
    candidate_shared = roof*bf*weighted_df
    theory = roof*read(CFG['GHI']['path'])
    old_A_static = read(NAT/(A+'_static_1km.tif'))
    conversion = .168*read(SCHEMES[A][1])*read(SCHEMES[A][2])
    compare('archived A generation, original classified suitable',old_suitable*conversion,old_A_static)
    compare('archived A generation, original shared BF x weighted DF',raw*old_bf*df_old*conversion,old_A_static)
    compare('Intermediate static A on master, old shared BF x weighted DF',roof*old_bf*df_old*conversion,np.load(WORK/'grid_alignment/source_data/static_technical_A_master.npy'))
    csv(META/'static_formula_reproduction.csv',errors)
    assert np.abs(old_suitable*conversion-old_A_static).sum()/old_A_static.sum()<2e-6
    formula = {name:float(x.sum()/1e9) for name,x in {
        'A_old_archived_on_M':old_A_static,
        'A_canonical_roof_archived_shared_factors':roof*old_bf*df_old*conversion,
        'A_canonical_roof_recomputed_shared_BF':candidate_shared*conversion,
        'A_canonical_roof_recomputed_typewise_BF_DF':candidate_classified*conversion,
        'physical_archived_BF_with_new_roof':theory*old_bf.clip(0,1),
        'physical_unified_BF_and_roof':theory*bf,
    }.items()}
    full = DATA/'roof_area_true_coordinates_full_m2.tif'
    with rasterio.open(full) as ds:
        a=ds.read(1)
        full_count=int((a>0).sum())
        full_sum=a[a>0].sum(dtype='float64')/1e6
        np.testing.assert_array_equal(a[row,col],roof)
    checks=dict(parent_cells=len(row),roof_km2=roof.sum()/1e6,raw_full_positive_n=full_count,raw_full_km2=full_sum,
        outside_parent_roof_km2=full_sum-roof.sum()/1e6,outside_parent_positive_n=full_count-len(row),
        type_km2=dict(zip(TYPES,(class_area.sum(1)/1e6).tolist())),type_float32_max_closure_m2=float(abs(class_area.sum(0)-roof).max()),
        old_rebuild_roof_same_cells_km2=raw.sum()/1e6,old_vs_new_bf_max=float(abs(old_bf-bf).max()),
        old_vs_new_bf_cells_gt_1e_minus6=int((abs(old_bf-bf)>1e-6).sum()),old_new_density_corr=float(np.corrcoef(old_density,corrected_density)[0,1]),
        formula_sensitivity_TWh=formula,raw_roof=str(ROOF),sha256={str(p):digest(p) for p in (ROOF,SPLIT,IDX,MASK)},
        note='All scenarios use identical parent cells. Functional areas use archived normalized FR applied to master CBRA. Figure 2 nominal density and model BF geographic land denominator have separate documented definitions.')
    write_json(META/'national_roof_contract.json',checks)
    save_npz(META/'unified_static_factors.npz',roof=roof,model_density=corrected_density,nominal_density=nominal,bf=bf,weighted_df=weighted_df,
             classified_suitable=candidate_classified,shared_suitable=candidate_shared,theory=theory,physical_static=theory*bf)
    print(pd.DataFrame(errors).to_string(index=False),json.dumps(checks,ensure_ascii=False,indent=2),sep='\n')
if __name__=='__main__':
    main()

