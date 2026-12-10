"""Run the paper's archived deployment optimizer on a supplied city/type hourly curve."""
import argparse
import ast
import json
from pathlib import Path
from typing import Dict,Tuple
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('hourly',type=Path)
    p.add_argument('settings',type=Path)
    p.add_argument('output_scan',type=Path)
    p.add_argument('--type',default='public',choices=['public','rural','industry','urban_residential'])
    args=p.parse_args()
    script=next((Path(__file__).parent/'templates').glob('**/originals/dynamic.py'))
    roots={'top5_mean','capital_recovery_factor','evaluate_theta','optimize_single_case'}
    nodes=[v for v in ast.parse(script.read_text('utf-8-sig')).body if isinstance(v,ast.FunctionDef) and v.name in roots]
    assert len(nodes)==len(roots)
    scope=dict(np=np,pd=pd,Dict=Dict,Tuple=Tuple)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(script),'exec'),scope)
    data=pd.read_csv(args.hourly,float_precision='round_trip')
    if len(data)!=8760: p.error('Provide a complete 2018 hourly series.')
    conf=json.loads(args.settings.read_text())
    best,_,scan=scope['optimize_single_case'](conf['config'],args.type,data.generation_kWh.to_numpy(),
            data.load_kWh.to_numpy(),data.price_CNY_per_kWh.to_numpy(),conf['capacity_kw'])
    scan.to_csv(args.output_scan,index=False)
    print(f"Optimal deployment fraction {best['theta']:.3f} across {len(scan)} candidates")

if __name__=='__main__':
    main()
