"""One frozen nine-city full-year chain; no tree-shadow data are read."""
from pathlib import Path
import os
import sys
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'GDAL_NUM_THREADS']:
    os.environ.setdefault(key, '1')
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
TEMPORAL = BASE / 'NineCity_Daily_Dekad_FullChain_2018'
FROZEN = BASE / 'TreeOmission_FullChain_CBRAFullRoof_2018_20261027'
OLD = BASE / 'nine_city_chain_uncertainty'
RADOLD = BASE / 'xian_xixian_boundary_chain/radiation_sources_ceres_jiea'
sys.path.insert(0, str(TEMPORAL / 'code'))
sys.path.append(r'__ROOT_DRIVE_D__\Anaconda3\envs\Dataprocess\Lib\site-packages')
import numpy as np
import pandas as pd
import json
import hashlib
from bitmap_io import read_json, atomic_json
from settings import CITIES, TYPES
from weather import H, KEY, Weather, registration, interpolate, solar_function
from chain import temporal_index, frozen_optimizer

SCENARIOS = ['Study_baseline', 'ERA5', 'CERES', 'JiEA', 'Diffuse_added', 'Daily_shadows']
METHODS = ['dynamic', 'static']
STAGES = ['physical', 'technical', 'deployable', 'net_revenue']

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def write_csv(frame, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding='utf-8-sig')

def contract():
    ROOT.mkdir(exist_ok=True)
    for name in ['audit', 'results', 'weather', 'cities', 'figures']:
        (ROOT/name).mkdir(exist_ok=True)
    data = dict(
        objective='Recalculate b/c/d from one identical full-year nine-city baseline; retain height test separately.',
        year=2018, hours=8760, time_zone='BJT UTC+8', cities=CITIES,
        roofs='All original CBRA roof receivers, including NoS=0; frozen true areas, BF, DF, PF and four functional types.',
        shadow='New validated building AND terrain production. Baseline: BJT representative days 5/15/25; daily alternative from same production.',
        baseline='Study_baseline is calculated ONCE and shared, byte-for-byte, by radiation, diffuse and temporal comparisons.',
        weather='Frozen original native GHI/CF with same-hour previous/next day inverse-distance repair, maximum 31 days. Existing observed hours unchanged.',
        radiation='Retain existing validated 0.05-degree registered replacement GHI/CF inside original 5890-hour cache; extend to the full year from raw inputs and the same missing-data rules. Retain frozen reference zero-generation city-hour mask for replacements.',
        radiation_CF='Same original pvlib Erbs/Perez/PVWatts model, temperature20C, wind1m/s. Native GHI sampled nearest and CF bilinear to common master-cell centres.',
        diffuse='Original unshaded generation retained; add DHI and Perez sky-only CF to shaded roof area using the SAME master-cell sampling as the baseline. Repair absent DHI from same-hour neighbours. This supersedes old direct fine-roof sampling for this harmonized run.',
        capacity='Common unshaded C0 for static/dynamic and all scenarios, no BF in capacity.',
        economics='Identical 8760 loads and 2018 local prices; original 1001-point theta optimizer re-executed for each changed generation series; identical static series reuse identical computed result.',
        net_revenue='Annual revenue minus investment times capital-recovery factor.',
        pooled='Sum absolute city quantities before DR=100*(static-dynamic)/dynamic.',
        exclusions='No tree shadow inputs or tree sensitivity results. No manuscript files edited.',
        exports='Separate TNR panels; three translucent dashed stage separators; SVG one flattened non-text art object plus editable text.'
    )
    atomic_json(ROOT/'audit/PROTOCOL.json', data)
    return data

if __name__ == '__main__':
    contract()
    print(json.dumps(dict(status='protocol_saved', root=str(ROOT)), ensure_ascii=False))
