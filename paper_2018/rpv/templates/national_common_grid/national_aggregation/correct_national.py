"""Deduct the degraded 1/5 contribution and insert its exact replacement."""
from master import *

def integrated_pair(source,tag):
    path=BATCHES/f'01_{source:02}_{tag}.npz'
    meta=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    assert meta['sha256']==digest(path) and meta['cells']==len(row) and meta['index_sha256']==digest(IDX)
    return np.load(path)

def dr(d,s):
    return np.divide(100*(s-d),d,out=np.full(len(d),np.nan),where=d>0)

def main():
    old=integrated_pair(5,'archive')
    new=integrated_pair(5,'patch')
    original=read(DATA/'physical_dynamic_true_coordinates_common_domain_kWh.tif')
    complete=np.ones(len(row),dtype=bool)
    with np.load(META/'possible_incomplete_mechanism_cells.npz') as gap:
        np.testing.assert_array_equal(row[gap['ids']],gap['row'])
        np.testing.assert_array_equal(col[gap['ids']],gap['col'])
        complete[gap['ids']]=False
    domains={'parent_archive_observed_partial':np.ones(len(row),bool),'complete_shadow_tiles':complete}
    additions=[]
    def repair(key,annual):
        removed=old[key];added=new[key]
        delta=added-removed
        corrected=annual+delta
        tol=np.maximum(1e-5,annual*1e-6)
        assert np.all(corrected>=-tol),(key,corrected.min())
        corrected=np.maximum(corrected,0)
        for domain,m in domains.items():
            additions.append(dict(key=key,domain=domain,cells=int(m.sum()),original_TWh=annual[m].sum()/1e9,
                remove_TWh=removed[m].sum()/1e9,insert_TWh=added[m].sum()/1e9,change_TWh=delta[m].sum()/1e9,corrected_TWh=corrected[m].sum()/1e9,
                positive_before=int(((annual>0)&m).sum()),positive_after=int(((corrected>0)&m).sum()),net_negative_patch_cells=int(((delta< -tol)&m).sum())))
        return corrected
    physical=repair('physical',original)
    with np.load(META/'unified_static_factors.npz') as factors:
        static=factors['physical_static']
        theory=factors['theory']
        areas={'submitted':factors['shared_suitable'],'classified':factors['classified_suitable']}
    roof=read(ROOF)
    ratio=dr(physical,static)
    write_grid(RASTERS/'physical_dynamic_kWh.tif',physical,'kWh')
    write_grid(RASTERS/'physical_DR_pct.tif',ratio,'%')
    loss=theory-physical
    tolerance=np.maximum(4.,theory*.000025)
    exceed=loss< -tolerance
    write_grid(RASTERS/'physical_loss_kWh.tif',loss,'kWh')
    write_grid(RASTERS/'physical_loss_per_roof_kWh_m2.tif',loss/roof,'kWh/m2')
    source=WORK/'national_native_source.npz'
    with np.load(source) as z:
        np.testing.assert_array_equal(z['roof'],roof)
        aux={k:z[k] for k in ['lat','lon','area_km2','gub','relief']}
    with np.load(META/'unified_static_factors.npz') as f:
        density=f['model_density']
        nominal=f['nominal_density']
    # Use the single true cell area required by manuscript Methods P65 for the
    # primary density metric. Save the nominal-area reproduction for comparison.
    master_fields=dict(row=row,col=col,roof=roof,density=density,density_nominal=nominal,physical=physical,
        static_physical=static,dr_physical=ratio,theory=theory,complete_shadow_tiles=complete,**aux)
    write_grid(RASTERS/'complete_shadow_tile_coverage.tif',complete.astype(float),'1 = all roof pixels have archived building and joint tiles; 0 = incomplete')
    table=[]
    old_tab=pd.read_csv(PFROOT/'source_data/SI_Table23_consistent_CF.csv').set_index('scenario')
    def summarize(stage,d,s):
        groups={'National':np.ones(len(d),dtype=bool),'GUB urban':aux['gub'],'GUB nonurban':~aux['gub']}
        for domain,group in ((k,g) for k in domains for g in groups):
            m=domains[domain]&groups[group]
            v=m&(d>0)
            table.append(dict(stage=stage,group=group,domain=domain,parent_n=len(d),cells=int(m.sum()),defined_DR_cells=int(v.sum()),
                group_roof_km2=roof[m].sum()/1e6,DR_roof_km2=roof[v].sum()/1e6,static_TWh=s[m].sum()/1e9,dynamic_TWh=d[m].sum()/1e9,
                national_or_group_DR=100*(s[m].sum()/d[m].sum()-1),positive_only_summed_DR=100*(s[v].sum()/d[v].sum()-1),
                over_roof_pct=100*roof[v&(s>d)].sum()/roof[v].sum(),under_roof_pct=100*roof[v&(s<d)].sum()/roof[v].sum(),equal_roof_pct=100*roof[v&(s==d)].sum()/roof[v].sum()))
    summarize('physical',physical,static)
    tilt=[]
    for key,(_,pf,cf,dynamic_path) in SCHEMES.items():
        baseline=submitted_degraded_baseline() if key==HIST else read(dynamic_path)
        if key=='ref12_lat':
            baseline*=read(pf)/read(P0)
        assert (baseline>=0).all()
        d=repair(key,baseline)
        s=areas['submitted' if key==HIST else 'classified']*read(pf)*.168*read(cf)
        write_grid(RASTERS/(key+'_dynamic_kWh.tif'),d,'kWh')
        write_grid(RASTERS/(key+'_DR_pct.tif'),dr(d,s),'%')
        summarize(key,d,s)
        if key==A:
            master_fields['technical']=d;master_fields['static_technical']=s;master_fields['dr_technical']=dr(d,s)
        if key!=HIST:
            prior=old_tab.loc[key]
            for domain,m in domains.items():
                tilt.append(dict(scenario=key,domain=domain,master_cells=len(row),used_cells=int(m.sum()),roof_km2=roof[m].sum()/1e6,
                                 dynamic_TWh=d[m].sum()/1e9,static_TWh=s[m].sum()/1e9,national_DR=100*(s[m].sum()/d[m].sum()-1),
                                 prior_v8_dynamic_TWh=prior.dynamic_TWh,prior_v8_static_TWh=prior.static_TWh,
                                 eight_city_technical=prior.technical,eight_city_deployable=prior.deployable,eight_city_net_revenue=prior.net_revenue))
    csv(META/'january_replacement_by_scenario.csv',additions)
    csv(META/'national_and_GUB_potential_DR.csv',table)
    csv(META/'SI_Table25.csv',tilt)
    save_npz(META/'national_corrected_source.npz',**master_fields)
    write_json(META/'annual_replacement_checks.json',dict(parent_cells=len(row),cells_physical_above_theory_tolerance=int(exceed.sum()),
        max_dynamic_minus_theory_kWh=float((-loss).max()),total_absolute_excess_TWh=float(np.maximum(-loss,0).sum()/1e9),
        tolerances='max(4 kWh, 0.0025% of theoretical cell energy); raw excess is retained for inspection',
        source_index_sha256=digest(IDX),source_roof_sha256=digest(ROOF),corrected_native_source_sha256=digest(META/'national_corrected_source.npz'),
        submitted_degraded_control_sha256=digest(META/'submitted_degraded_control_parent.npz'),
        january_reference_days='BJT 2018, local day 1–10; observed met hours only; 129 source hours'))
    print(pd.DataFrame(additions).to_string(index=False),flush=True)
if __name__=='__main__':main()

