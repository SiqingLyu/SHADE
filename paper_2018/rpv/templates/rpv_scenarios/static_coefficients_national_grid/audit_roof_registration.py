"""Read-only roof footprint / metadata / integer displacement audit."""
from pathlib import Path
from contextlib import ExitStack
import sys,json
import numpy as np,pandas as pd,rasterio
sys.stdout.reconfigure(encoding='utf-8')
OUT=Path(__file__).resolve().parent
BASE=OUT.parent/'geometric_pf_chain'
P=Path('__ROOT_DRIVE_N__/2.Statistic/Shadows_fixed/ShadowResults_1km_truearea')
R=Path('__ROOT_DRIVE_N__/3.Analysis/Comparison/Shi et.al.,2025/RebuildResults_v2')
paths={
 'physical_dynamic':Path('__ROOT_DRIVE_N__/3.Analysis/PV_Potential/Physical/Ours.tif'),
 'technical_dynamic':BASE/'national/Shi_geometry_Jacobson2018_dynamic_1km.tif',
 'roof_physical_v2':P/'ShadowMaskedSunRadiation_Both_v2_utc_EULUC/OverallArea/Annual/2018_roof_area_total.tif',
 'roof_rebuild':R/'roof_area_1km_from_cbra.tif',
 'roof_density':Path('__ROOT_DRIVE_N__/2.Statistic/RoofArea/National_1km.tif'),
 'fr_public':R/'FR_public_1km.tif',
}

def slices(shape,dy,dx):
 # Compare fixed A[r,c] against B[r+dy,c+dx]; no wrap or fill.
 h,w=shape
 ar=slice(max(0,-dy),min(h,h-dy));ac=slice(max(0,-dx),min(w,w-dx))
 br=slice(max(0,dy),min(h,h+dy));bc=slice(max(0,dx),min(w,w+dx))
 return (ar,ac),(br,bc)

def main():
 meta={};a={}
 for k,p in paths.items():
  with rasterio.open(p) as ds:
   a[k]=ds.read(1)
   meta[k]=dict(path=str(p),shape=list(ds.shape),transform=list(ds.transform)[:6],crs=str(ds.crs),nodata=ds.nodata,count=ds.count)
 (OUT/'roof_grid_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
 masks={k:np.isfinite(v)&(v>1e-8) for k,v in a.items()}
 shape=a['physical_dynamic'].shape
 assert all(v.shape==shape for v in a.values())
 rows=[]
 for key,mask in masks.items():
  pm=masks['physical_dynamic'];tm=masks['technical_dynamic']
  rows.append(dict(input=key,cells=int(mask.sum()),overlap_physical=int((mask&pm).sum()),overlap_technical=int((mask&tm).sum()),input_not_physical=int((mask&~pm).sum()),physical_not_input=int((pm&~mask).sum()),total_positive=float(a[key][mask].sum(dtype='float64'))))
 pd.DataFrame(rows).to_csv(OUT/'roof_footprint_counts.csv',index=False,encoding='utf-8-sig')
 print(pd.DataFrame(rows).to_string(index=False),flush=True)
 result=[]
 for fixed,moving in [('physical_dynamic','technical_dynamic'),('roof_physical_v2','roof_rebuild'),('roof_physical_v2','roof_density')]:
  ma=masks[fixed];mb=masks[moving]
  for dy in range(-3,4):
   for dx in range(-3,4):
    sa,sb=slices(shape,dy,dx)
    intersection=int(np.count_nonzero(ma[sa]&mb[sb]))
    result.append(dict(fixed=fixed,moving=moving,dy=dy,dx=dx,intersection=intersection,fixed_coverage=intersection/ma.sum(),moving_coverage=intersection/mb.sum()))
  best=max((r for r in result if r['fixed']==fixed and r['moving']==moving),key=lambda x:x['intersection'])
  print('BEST_TRANSLATION',best,flush=True)
 pd.DataFrame(result).to_csv(OUT/'integer_translation_tests.csv',index=False,encoding='utf-8-sig')
 # Value equality is stronger evidence than footprint overlap.
 checks=[]
 tests=pd.DataFrame(result)
 for moving in ['roof_rebuild','roof_density']:
  best=tests[(tests.fixed=='roof_physical_v2')&(tests.moving==moving)].sort_values('intersection').iloc[-1]
  for dy,dx in [(0,0),(int(best.dy),int(best.dx))]:
   sa,sb=slices(shape,dy,dx);va=a['roof_physical_v2'][sa];vb=a[moving][sb]
   both=(va>0)&(vb>0)&np.isfinite(va)&np.isfinite(vb)
   av=va[both].astype('float64');bv=vb[both].astype('float64')*(1e6 if moving=='roof_density' else 1)
   checks.append(dict(moving=moving,dy=dy,dx=dx,cells=len(av),exactly_equal_fraction=float((av==bv).mean()),close_rtol1e5_fraction=float(np.isclose(av,bv,rtol=1e-5,atol=.01).mean()),median_ratio=float(np.median(bv/av)),sum_ratio=float(bv.sum()/av.sum()),correlation=float(np.corrcoef(av,bv)[0,1])))
 pd.DataFrame(checks).to_csv(OUT/'roof_value_translation_controls.csv',index=False,encoding='utf-8-sig')
 print(pd.DataFrame(checks).to_string(index=False),flush=True)
if __name__=='__main__':main()
