"""Common input definitions for the corrected national products."""
from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import rasterio

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = WORK.parent
sys.path.insert(0, str(WORK))
from summarize import DATA, CORE, CFG, row, col, read, profile, transform, crs

PFROOT = CORE.parent / 'geometric_pf_chain'
PRE = CORE.parent / 'era5_cf_shi_pf'
NAT = PFROOT / 'national'
MID = Path('__ROOT_DRIVE_N__/3.Analysis/PV_Potential/National_Ours_Dynamic_Technical_from_CF_TypeArea/ours/mid_products')
V4 = Path(CFG['roof_v4']['path']).parent.parent
PATCH = WORK / 'grid_alignment/v4_patch_0105'
RAD = Path('__ROOT_DRIVE_N__/1.SourceData/SunRadiaton/stage2_results_CBRAROI')
REB = Path(CFG['roof_rebuild']['path']).parent
TYPES = ('rural', 'urban_residential', 'industry', 'public')
A = 'Shi_geometry_Jacobson2018'
B = 'annual_yield_optimal_2018'
HIST = 'submitted'
P0 = Path('__ROOT_DRIVE_N__/3.Analysis/PV_Potential/rebuild_ByShi/PF/PF_aligned_shi2025_4820.tif')
LATDIR = PRE / 'cf_national_eight_city/national_fast'
# hourly CF, PF, annual CF, archived dynamic energy before correction
SCHEMES = {
    HIST: (Path('__ROOT_DRIVE_N__/2.Statistic/Capacity/CF_maps'), P0, MID/'annual_cf_sum_1km.tif', Path(CFG['technical_submitted']['path'])),
    A: (PFROOT/('CF_maps_'+A), PFROOT/'PF'/('PF_'+A+'.tif'), NAT/(A+'_annual_cf_sum_1km.tif'), NAT/(A+'_dynamic_1km.tif')),
    B: (PFROOT/'CF_maps_optimal_2018', PFROOT/'PF'/('PF_'+B+'.tif'), NAT/(B+'_annual_cf_sum_1km.tif'), NAT/(B+'_dynamic_1km.tif')),
    'latitude_minus10': (PFROOT/'CF_maps_latitude_minus10', PRE/'PF/PF_ref12_lat_minus_10.tif', NAT/'latitude_minus10_annual_cf_sum_1km.tif', NAT/'latitude_minus10_dynamic_1km.tif'),
    'fixed35': (PFROOT/'CF_maps_fixed35', PFROOT/'PF/PF_ref12_fixed35.tif', NAT/'fixed35_annual_cf_sum_1km.tif', NAT/'fixed35_dynamic_1km.tif'),
    'ref12_lat': (PRE/'CF_maps_ERA5_t2m_2018', PRE/'PF/PF_ref12_lat.tif', LATDIR/'ERA5_annual_cf_sum_1km.tif', LATDIR/'ERA5_dynamic_1km.tif'),
}
ROOF = DATA/'roof_area_common_domain_cbra_m2.tif'
SPLIT = DATA/'roof_area_common_domain_four_types_m2.tif'
MASK = DATA/'national_physical_technical_common_domain.tif'
IDX = DATA/'national_grid_index.npz'
META = HERE/'source_data'
RASTERS = HERE/'national_layers'
BATCHES = HERE/'dekad_energy'
for folder in (META, RASTERS, BATCHES):
    folder.mkdir(exist_ok=True)

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def write_json(path, data):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)

def write_grid(path, values, units):
    out = np.full((profile['height'],profile['width']),-9999,dtype='float32')
    out[row,col] = np.where(np.isfinite(values),values,-9999)
    options = dict(profile,dtype='float32',count=1,nodata=-9999,compress='deflate',predictor=3)
    tmp = path.with_suffix('.tmp.tif')
    with rasterio.open(tmp,'w',**options) as ds:
        ds.write(out,1)
        ds.update_tags(roof_source=str(ROOF),mask_source=str(MASK),units=units)
    os.replace(tmp,path)

def csv(path, values):
    pd.DataFrame(values).to_csv(path,index=False,encoding='utf-8-sig')

def save_npz(path, **arrays):
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**arrays)
    os.replace(tmp,path)

def submitted_degraded_baseline():
    path = META/'submitted_degraded_control_parent.npz'
    record = json.loads((META/'submitted_annual_source_check.json').read_text(encoding='utf8'))
    assert record['status']=='passed' and record['hours']==5891
    assert record['parent_index_sha256']==digest(IDX) and record['sha256']==digest(path)
    with np.load(path) as source:
        values = source[HIST]
    assert values.shape==row.shape and np.isfinite(values).all() and (values>=0).all()
    return values

