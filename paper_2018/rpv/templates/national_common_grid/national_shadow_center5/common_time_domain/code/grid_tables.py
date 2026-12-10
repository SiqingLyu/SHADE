from city_chain import OLD,OUT,runner,read_json,atomic_json
import pandas as pd
import numpy as np
import sys,time
from pathlib import Path
def main():
    directory=OUT/'eight_city/amplification_decomposition'
    city_source=OLD/'decompose_deployable_to_net.py'
    city_text=city_source.read_text('utf8').split("if __name__")[0]
    city_text=city_text.replace("MAIN/'schemes'/scheme","CURRENT/scheme")
    city_ns=dict(__file__=str(city_source),__name__='city_decomposition',CURRENT=OUT/'eight_city')
    exec(compile(city_text,str(city_source),'exec'),city_ns)
    city_ns['OUT']=directory
    city_ns['main']()
    defns=(OLD/'summarize_public_urban_amplification.py').read_text('utf8')
    defns=defns[:defns.index("if __name__")]
    ns={'__file__':str(OLD/'summarize_public_urban_amplification.py'),'__name__':'grid_contributions'}
    # Original method; compare common grids against the exact earlier same-scheme result.
    defns=defns.replace("f=pd.read_csv(path);old=pd.read_csv(oldroot/'grid_1km/cities'/(city+'.csv.gz'))","f=pd.read_csv(path).query(\"type in ['public','urban_residential']\").copy();old=pd.read_csv(MAIN/'schemes'/scheme/'grid_1km/cities'/(city+'.csv.gz'))")
    assert 'f=pd.read_csv(path).query' in defns
    exec(compile(defns,'grid_contributions','exec'),ns);ns['OUT']=directory
    for scheme in runner.SCHEMES:
        for city in runner.CITIES:
            stamp=directory/'grid_annual'/scheme/(city+'_verification.json')
            while not stamp.is_file():
                failure=OUT/'qa/grid_failure.json'
                if failure.is_file():raise RuntimeError(failure.read_text('utf8'))
                time.sleep(10)
    ns['main']()
    import conditional_public_urban_mechanisms as cond
    cond.OUT=directory;cond.main()
    tests=pd.read_csv(directory/'A_B_public_urban_grid_contributions_by_city.csv')
    subset=pd.read_csv(directory/'A_B_Fig5d_conditioned_mechanism_contributions.csv')
    assert len(tests)==len(subset)==36
    checks=[]
    for scope,frame in [('all',tests),('conditioned',subset)]:
        for r in frame[frame.city.eq('Eight cities pooled')].itertuples():
            checks.append(dict(population=scope,scenario=r.scheme,type=r.type,eligible=r.eligible_grids,amplified=r.amplified_grids,denominator_pct=r.denominator_positive_allocation_pct,extra_cost_pct=r.extra_cost_positive_allocation_pct))
    pd.DataFrame(checks).to_csv(OUT/'source_data/eight_city_pooled_mechanism_check.csv',index=False,encoding='utf-8-sig')
    atomic_json(OUT/'qa/acceptance_city_mechanisms.json',dict(status='accepted',rows_per_population=36,pooled=checks,unit='positive contribution share in amplified grids'))
if __name__=='__main__':main()

