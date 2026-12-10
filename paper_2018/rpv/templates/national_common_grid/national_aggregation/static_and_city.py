"""Release area-dependent static quantities independently of January weather."""
from datetime import datetime
from master import *

def main():
    data=np.load(META/'unified_static_factors.npz')
    roof,area=data['roof'],data['classified_suitable']
    assert (area<=roof).all() and (area>0).all()
    write_grid(RASTERS/'roof_density_wgs84_fraction.tif',data['model_density'],'fraction')
    write_grid(RASTERS/'static_weighted_BF.tif',data['bf'],'fraction')
    write_grid(RASTERS/'physical_static_kWh.tif',data['physical_static'],'kWh')
    write_grid(RASTERS/'physical_unshaded_kWh.tif',data['theory'],'kWh')
    write_grid(RASTERS/'classified_suitable_area_m2.tif',area,'m2')
    rows=[]
    for key,(_,pp,cp,_) in SCHEMES.items():
        pf=read(pp)
        cf=read(cp)
        assert (pf>0).all() and (pf<=1).all() and (cf>0).all()
        suitable=area if key!=HIST else data['shared_suitable']
        capacity=suitable*pf*.168
        energy=capacity*cf
        write_grid(RASTERS/(key+'_static_kWh.tif'),energy,'kWh')
        rows.append(dict(scheme=key,static_formula=('classified' if key!=HIST else 'submitted shared BF × weighted DF'),cells=len(row),raw_roof_km2=roof.sum()/1e6,
            suitable_area_km2=suitable.sum()/1e6,pf_area_weighted=(pf*suitable).sum()/suitable.sum(),
            static_capacity_GW=capacity.sum()/1e6,static_TWh=energy.sum()/1e9,static_yield_h=energy.sum()/capacity.sum(),
            old_A_or_sensitivity_TWh=(read(NAT/(key+'_static_1km.tif')).sum()/1e9 if key in (A,B,'latitude_minus10','fixed35') else np.nan),
            input_roof_sha256=digest(ROOF),pf_path=str(pp),annual_cf_path=str(cp)))
    csv(META/'national_static_capacity_yield_all_scenarios.csv',rows)
    blueprints=ROOT/'TreeOmission_FullChain_CBRAFullRoof_2018_20261027/audit/patch_blueprints.json'
    tasks=json.loads(blueprints.read_text(encoding='utf-8'))
    city_checks=[]
    for folder in sorted((PFROOT/'schemes'/A/'cities').iterdir()):
        if not folder.is_dir():continue
        city=folder.name
        configs=[json.loads((PFROOT/'schemes'/k/'cities'/city/'COMPLETE.json').read_text(encoding='utf-8')) for k in (A,B)]
        assert all(a['hours']==8760 and a['original_roof_support_reconstructed'] for a in configs)
        patches=[t for t in tasks if t['city']==city]
        assert patches
        jan=0.;raw=0.;entries=[]
        for t in patches:
            p=ROOT/'NineCity_Daily_Dekad_FullChain_2018/patches'/t['site']/'COMPLETE.json'
            audit=json.loads(p.read_text(encoding='utf-8'))
            assert audit['status']=='complete' and audit['days']==366 and digest(t['geometry'])==audit['fingerprint']['geometry_sha256']
            arr=np.load(audit['array'],mmap_mode='r')
            assert arr.shape[0]>=365 and arr.shape[1]==24,(p,arr.shape)
            # Annual cache spans civil dates, see temporal_index for the leading boundary.
            with np.load(t['geometry']) as g:
                raw+=g['area'].sum(dtype='float64')
            entries.append((str(p),arr.shape))
            # chain.py temporal_index stores UTC days starting at 2017-12-31.
            day=(pd.Timestamp('2018-01-05')-pd.Timestamp('2017-12-31')).days
            jan+=arr[day-1,16:24].sum(dtype='float64')+arr[day,:16].sum(dtype='float64')
        np.testing.assert_allclose(raw,configs[0]['roof_pixels_area_m2'],rtol=1e-9,atol=.01)
        assert jan>0
        city_checks.append(dict(city=city,patches=len(patches),hours=8760,local_roof_km2=raw/1e6,
                january_cache_sum_24_hour_m2=jan,common_A_B_roof=bool(configs[0]['roof_pixels_area_m2']==configs[1]['roof_pixels_area_m2']),
                annual_shadow_source=str(ROOT/'NineCity_Daily_Dekad_FullChain_2018/patches'),fingerprints_checked=len(entries),
                source_A=str(folder/'COMPLETE.json'),source_B=str(PFROOT/'schemes'/B/'cities'/city/'COMPLETE.json')))
    assert len(city_checks)==8
    csv(META/'eight_city_dependency_checks.csv',city_checks)
    print(pd.DataFrame(rows)[['scheme','static_TWh','static_capacity_GW','static_yield_h']].to_string(index=False))
    print(pd.DataFrame(city_checks)[['city','patches','local_roof_km2','january_cache_sum_24_hour_m2']].to_string(index=False))
if __name__=='__main__': main()

