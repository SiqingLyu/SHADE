"""Create reviewable common roof layers on the submitted physical grid.

No old pixel values are shifted, no missing energy is filled with zero.
Correct coordinate-aggregated v4 areas / physical outputs are reused.
The submitted physical and technical products remain immutable controls.
"""
from pathlib import Path
from contextlib import ExitStack
import json,sys
import numpy as np,pandas as pd,rasterio
from rasterio.windows import Window
OUT=Path(__file__).resolve().parent
DEST=OUT/'common_grid_base_data';DEST.mkdir(exist_ok=True)
V4=Path('__ROOT_DRIVE_N__/2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v4_utc_EULUC4_GUB_use255_stream/OverallArea/Annual')
PHY=Path('__ROOT_DRIVE_N__/2.Statistic/Capacity/PV_PHYSICAL_National_from_Radiation_TypeArea')
BASE=OUT.parent/'geometric_pf_chain'
REB=Path('__ROOT_DRIVE_N__/3.Analysis/Comparison/Shi et.al.,2025/RebuildResults_v2')
paths={
 'physical_submitted':Path('__ROOT_DRIVE_N__/3.Analysis/PV_Potential/Physical/Ours.tif'),
 'roof_v2':Path('__ROOT_DRIVE_N__/2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v2_utc_EULUC/OverallArea/Annual/2018_roof_area_total.tif'),
 'roof_v4':V4/'2018_roof_area_total.tif',
 'roof_classified':V4/'2018_roof_area_total_from_typesum.tif',
 'roof_types':V4/'2018_roof_area_type_4band.tif',
 'roof_rebuild':REB/'roof_area_1km_from_cbra.tif',
 'physical_v4':PHY/'physical/1000m/physical_actual_validarea_1000m.tif',
 'physical_v4_type_sum':PHY/'physical/1000m/physical_ours_dynamic_total_1000m.tif',
 'physical_v4_valid':PHY/'physical/1000m/physical_actual_validarea_1000m.tif',
 'GHI':PHY/'mid_products/annual_radiation_sum_kwh_m2_1km.tif',
 'technical_submitted':Path('__ROOT_DRIVE_N__/3.Analysis/PV_Potential/National_Ours_Dynamic_Technical_from_CF_TypeArea/ours/technical/1000m/tech_ours_dynamic_total_1000m.tif'),
 'technical_A':BASE/'national/Shi_geometry_Jacobson2018_dynamic_1km.tif',
 'annual_CF_A':BASE/'national/Shi_geometry_Jacobson2018_annual_cf_sum_1km.tif',
 'PF_A':BASE/'PF/PF_Shi_geometry_Jacobson2018.tif',
 'density_legacy':Path('__ROOT_DRIVE_N__/2.Statistic/RoofArea/National_1km.tif'),
 'Hp':REB/'Hp_meanheight_1km.tif',
 **{f'physical_v4_{t}':PHY/f'physical/1000m/physical_ours_dynamic_{t}_1000m.tif' for t in ['rural','urban_residential','industry','public']},
 **{f'FR_{t}':REB/f'FR_{t}_1km.tif' for t in ['rural','urban_residential','industry','public']},
}

def main():
 sys.stdout.reconfigure(encoding='utf-8')
 stats=dict(common_cells=0,physical_v4_cells=0,technical_cells=0,technical_only=0,physical_only=0,common_physical_zero_cells=0,common_technical_zero_cells=0,common_both_positive_cells=0,common_roof_m2=0.,common_raw_roof_m2=0.,common_rebuild_roof_m2=0.,roof_type_sum_max_abs_error_m2=0.,physical_type_sum_max_relative_error=0.,physical_type_sum_max_abs_error_kWh=0.,physical_type_sum_kWh=0.,common_min_lon=999.,common_max_lon=-999.,common_west80_cells=0)
 totals={k:0. for k in ['physical_submitted','physical_v4','physical_v4_valid','physical_v4_type_sum','technical_submitted','technical_A']}
 differences=[];roofbins=[];metadata={}
 with ExitStack() as stack:
  ds={k:stack.enter_context(rasterio.open(p)) for k,p in paths.items()}
  ref=ds['physical_submitted'];shape=ref.shape;tr=ref.transform
  for k,v in ds.items():
   assert v.shape==shape and v.crs==ref.crs and v.transform==tr,k
   metadata[k]=dict(path=str(paths[k]),shape=list(v.shape),transform=list(v.transform)[:6],crs=str(v.crs),nodata=v.nodata)
  profile=ref.profile.copy();profile.update(dtype='float32',count=1,nodata=-9999.,compress='deflate',predictor=3,tiled=True,blockxsize=256,blockysize=256,BIGTIFF='IF_SAFER')
  outputs={
   'roof_v4':'roof_area_true_coordinates_full_m2.tif',
   'roof_v4_common':'roof_area_common_domain_cbra_m2.tif',
   'physical_v4':'physical_dynamic_true_coordinates_common_domain_kWh.tif',
   'technical_submitted':'technical_dynamic_baseline_common_domain_kWh.tif',
   'technical_A':'technical_dynamic_schemeA_common_domain_kWh.tif',
  }
  writers={k:stack.enter_context(rasterio.open(DEST/name,'w',**profile)) for k,name in outputs.items()}
  p4=profile.copy();p4['count']=4
  wt=stack.enter_context(rasterio.open(DEST/'roof_area_common_domain_four_types_m2.tif','w',**p4))
  pm=profile.copy();pm.update(dtype='uint8',nodata=0,predictor=2)
  wm=stack.enter_context(rasterio.open(DEST/'national_physical_technical_common_domain.tif','w',**pm))
  wp=stack.enter_context(rasterio.open(DEST/'physical_dr_positive_denominator.tif','w',**pm))
  wq=stack.enter_context(rasterio.open(DEST/'technical_dr_positive_denominator.tif','w',**pm))
  for k,w in writers.items():w.update_tags(GRID_ANCHOR=str(paths['physical_submitted']),ROLE=k,ADOPTION_STATUS='reviewable corrected-grid candidate; submitted files unchanged')
  for row in range(0,shape[0],128):
   win=Window(0,row,shape[1],min(128,shape[0]-row))
   a={k:v.read([1,2,3,4] if k=='roof_types' else 1,window=win).astype('float64') for k,v in ds.items()}
   pdv=a['physical_v4'];td=a['technical_A']
   pv=np.isfinite(pdv)&(pdv>0);tv=np.isfinite(td)&(td>0)
   fr=np.stack([np.maximum(a['FR_'+t],0) for t in ['rural','urban_residential','industry','public']]);fr_sum=fr.sum(axis=0)
   # Define validity by INPUT coverage, not by energy>0. Genuine fully shaded
   # or zero-AC-output roofs remain valid observations on the national domain.
   common=(a['roof_v4']>0)&(a['roof_rebuild']>0)&(fr_sum>0)&(a['GHI']>0)&(a['annual_CF_A']>0)&(a['PF_A']>0)&(a['PF_A']<=1)
   common &= np.isfinite(pdv)&(pdv>=0)&np.isfinite(td)&(td>=0)
   fr_norm=np.divide(fr,fr_sum[None,:,:],out=np.zeros_like(fr),where=fr_sum[None,:,:]>0)
   # Canonical raw roof area is the coordinate-aggregated CBRA v4 total.
   # Per-type raw areas use the existing classified FR, with no category filling.
   # The archived hourly-max-derived annual type layer is diagnostic only.
   types=a['roof_v4'][None,:,:]*fr_norm;type_sum=types.sum(axis=0)
   assert np.all(a['GHI'][common]>0) and np.all(a['annual_CF_A'][common]>0)
   assert np.all(a['technical_submitted'][common]>=0)
   stats['roof_type_sum_max_abs_error_m2']=max(stats['roof_type_sum_max_abs_error_m2'],float(np.max(np.abs(type_sum[common]-a['roof_v4'][common]))) if common.any() else 0.)
   ps=sum(a['physical_v4_'+t] for t in ['rural','urban_residential','industry','public'])
   if (common&pv).any():
    saved_type_total=a['physical_v4_type_sum']
    stats['physical_type_sum_max_relative_error']=max(stats['physical_type_sum_max_relative_error'],float(np.max(np.abs(ps[common&pv]/saved_type_total[common&pv]-1))))
    stats['physical_type_sum_max_abs_error_kWh']=max(stats['physical_type_sum_max_abs_error_kWh'],float(np.max(np.abs(ps[common]-saved_type_total[common]))))
    stats['physical_type_sum_kWh']+=float(ps[common].sum())
   stats['common_cells']+=int(common.sum());stats['physical_v4_cells']+=int(pv.sum());stats['technical_cells']+=int(tv.sum());stats['technical_only']+=int((tv&~pv).sum());stats['physical_only']+=int((pv&~tv).sum())
   stats['common_physical_zero_cells']+=int((common&(pdv==0)).sum());stats['common_technical_zero_cells']+=int((common&(td==0)).sum());stats['common_both_positive_cells']+=int((common&pv&tv).sum())
   stats['common_roof_m2']+=float(type_sum[common].sum());stats['common_raw_roof_m2']+=float(a['roof_v4'][common].sum())
   stats['common_rebuild_roof_m2']+=float(a['roof_rebuild'][common].sum())
   for k in totals:
    # Submitted physical is retained as a diagnostic, not declared valid on this corrected mask.
    vals=a[k];totals[k]+=float(vals[common & np.isfinite(vals)&(vals>0)].sum())
   rr,cc=np.nonzero(common)
   if len(rr):
    lon=tr.c+(cc+.5)*tr.a;stats['common_min_lon']=min(stats['common_min_lon'],float(lon.min()));stats['common_max_lon']=max(stats['common_max_lon'],float(lon.max()));stats['common_west80_cells']+=int((lon<80).sum())
   for label,m in [('technical_only',tv&~pv),('physical_only',pv&~tv)]:
    rr,cc=np.nonzero(m)
    for i,j in zip(rr,cc):
     differences.append(dict(set=label,row=int(row+i),col=int(j),longitude=tr.c+(j+.5)*tr.a,latitude=tr.f+(row+i+.5)*tr.e,**{k:float(a[k][i,j]) for k in ['roof_v2','roof_v4','roof_classified','roof_rebuild','physical_submitted','physical_v4','technical_submitted','technical_A','GHI','annual_CF_A','density_legacy','Hp']},FR_sum=float(sum(a['FR_'+t][i,j] for t in ['rural','urban_residential','industry','public']))))
   wm.write(common.astype('uint8'),1,window=win)
   wp.write((common&pv).astype('uint8'),1,window=win);wq.write((common&tv).astype('uint8'),1,window=win)
   for k,w in writers.items():
    selected=(a[k]>0)&np.isfinite(a[k]) if k=='roof_v4' else common
    value=a['roof_v4'] if k=='roof_v4_common' else a[k]
    w.write(np.where(selected,value,-9999).astype('float32'),1,window=win)
   wt.write(np.where(common[None,:,:],types,-9999).astype('float32'),window=win)
  stats['total_TWh_on_common_domain']={k:v/1e9 for k,v in totals.items()}
  stats['grid_anchor']=dict(path=str(paths['physical_submitted']),shape=list(shape),transform=list(tr)[:6],crs=str(ref.crs))
  stats['technical_overlap_after_correct_physical_aggregation']=stats['common_both_positive_cells']/stats['technical_cells']
  stats['physical_overlap_after_correct_physical_aggregation']=stats['common_both_positive_cells']/stats['physical_v4_cells']
  stats['canonical_raw_roof_definition']='v4 coordinate-aggregated 2018 CBRA==255 roof area; FR from existing rebuild, normalized only to its sum'
  assert stats['common_cells']==2261431 and stats['common_both_positive_cells']==2260503 and stats['technical_only']==148 and stats['physical_only']==2,stats
  # The saved annual total and four separately accumulated type products are
  # float32 exports of 5891-hour sums; retain their measured closure error.
  assert stats['physical_type_sum_max_relative_error']<1e-5,stats
 pd.DataFrame(differences).to_csv(OUT/'remaining_150_cells_inputs.csv',index=False,encoding='utf-8-sig')
 (OUT/'common_grid_results.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'common_grid_inputs.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(stats,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
