"""Complete the one-off long computation, refreshing explicitly partial results."""
from datetime import datetime
import time,traceback
import pandas as pd
from settings import *
from bitmap_io import read_json,atomic_json
from report import main as final_report,MAIN

def interim():
    complete=[c for c in CITIES if (ROOT/'cities'/c/'COMPLETE.json').exists()]
    rows=[]
    for city in complete:
        p=pd.read_csv(ROOT/'cities'/city/'chain_values.csv')
        p=p[(p.type=='total')&p.stage.isin(MAIN)].pivot(index='stage',columns=['scene','method'],values='value')
        for stage,r in p.iterrows():
            d=r['daily','dynamic'];k=r['dekad','dynamic'];s=r['daily','static']
            rows.append(dict(city=city,stage=stage,daily_dynamic=d,dekad_dynamic=k,static=s,
                temporal_relative_bias_percent=100*(k/d-1) if d else None,
                DR_daily_percent=100*(s/d-1) if d else None,DR_dekad_percent=100*(s/k-1) if k else None,
                delta_DR_pp=100*(s/k-s/d) if d and k else None))
    if rows:pd.DataFrame(rows).to_csv(ROOT/'results/INTERIM_primary_city_results.csv',index=False,encoding='utf-8-sig')
    agg=read_json(ROOT/'audit/aggregate_progress.json') if (ROOT/'audit/aggregate_progress.json').exists() else {}
    status=dict(updated_local=datetime.now().isoformat(),status='running',complete_cities=complete,pending_cities=[c for c in CITIES if c not in complete],aggregation=agg,
        interim_result_note='Only validated completed cities; no provisional 9-city pooled number. Final report requires all nine cities.')
    atomic_json(ROOT/'audit/CURRENT_STATUS.json',status)
    (ROOT/'INTERIM_STATUS.md').write_text('# Nine-city dekadal full chain: in progress\n\n'+
        'Updated: '+status['updated_local']+'\n\n'+f'Verified cities: {len(complete)}/9 ('+ ', '.join(complete)+').\n\n'+
        f'Daily rooftop aggregation: {agg.get("complete",0)}/150 patches, {agg.get("failed",0)} failed.\n\n'+
        'Completed-city table: results/INTERIM_primary_city_results.csv (interim; not the pooled nine-city result).\n\n'+
        'RESULTS_CN.md and audit/FINAL_VERIFICATION.json are written after all checks pass.',encoding='utf-8')
    return status

def main():
    previous=None
    while True:
        status=interim();now=(tuple(status['complete_cities']),status['aggregation'].get('complete'),status['aggregation'].get('failed'))
        if now!=previous:print(status,flush=True);previous=now
        p=ROOT/'audit/CHAIN_COMPLETE.json'
        if p.exists():
            done=read_json(p)
            if done['status']=='complete':
                final_report();atomic_json(ROOT/'audit/CURRENT_STATUS.json',dict(status='complete',completed_local=datetime.now().isoformat(),cities=9,final_report=str(ROOT/'RESULTS_CN.md')))
                (ROOT/'INTERIM_STATUS.md').write_text('# Nine-city dekadal full chain: complete\n\nFinal report: RESULTS_CN.md. Verification: audit/FINAL_VERIFICATION.json. Interim tables are retained for traceability; the final report takes precedence.',encoding='utf-8')
                return
            atomic_json(ROOT/'audit/CURRENT_STATUS.json',dict(status='incomplete',details=done));raise RuntimeError('Some city chains incomplete; see audit/CHAIN_COMPLETE.json')
        time.sleep(10)

if __name__=='__main__':
    try:main()
    except Exception:
        atomic_json(ROOT/'audit/FINALIZATION_ERROR.json',dict(error=traceback.format_exc()));raise
