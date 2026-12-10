"""Evaluate Figure 5's two amplification mechanisms on the native nominal 1 km grid."""
import argparse
from pathlib import Path
import sys
import time

import numba as nb
import numpy as np
import pandas as pd
from rasterio.transform import Affine

OUT = Path('__ROOT_PROJECT__\\rpv_scenarios\\geometric_pf_chain\\schemes\\Shi_geometry_Jacobson2018\\grid_1km')
ROOT = Path('__ROOT_PROJECT__')
sys.path.insert(0, str(ROOT / 'uncertainty_bcd_common_baseline/code'))
from protocol import FROZEN, TEMPORAL, H, Weather, frozen_optimizer, read_json, temporal_index

CITIES = ['南京', '上海', '重庆', '北京', '沈阳市', '广州市', '乌鲁木齐市', '西安市']
TYPES = ['rural', 'urban_residential', 'industry', 'public']
ANALYZED = [0, 1, 3]
MONEY_ATOL = 1e-7


@nb.njit(inline='always')
def insert_top5(top, value):
    if value > top[0]:
        idx = 0
        while idx < 4 and value > top[idx+1]:
            top[idx] = top[idx+1]
            idx += 1
        top[idx] = value


@nb.njit(cache=False)
def feasible(theta, generation, load, min_self_use, ramp_limit, export_limit):
    """Theta=0 is feasible. The intersection of all feasible theta sets is an interval."""
    ramp_top = np.zeros(5)
    export_top = np.zeros(5)
    total = 0.0
    exported = 0.0
    previous = load[0]-theta*generation[0]
    for hour in range(generation.size):
        g = theta*generation[hour]
        net_load = load[hour]-g
        export = max(0.0, -net_load)
        total += g
        exported += export
        insert_top5(export_top, export)
        insert_top5(ramp_top, abs(net_load-previous))
        previous = net_load
    self_use = (total-exported)/total if total > 0 else 1.0
    return self_use >= min_self_use and ramp_top.mean() <= ramp_limit and export_top.mean() <= export_limit


@nb.njit(cache=False)
def optimal_case(generation, load, prices, full_cost, export_tariff, n, min_self_use,
                 ramp_limit, export_limit):
    """Exact original discrete search using cumulative, tariff-weighted export breakpoints."""
    lo, hi = 0, n+1
    if feasible(1., generation, load, min_self_use, ramp_limit, export_limit):
        lo = n
    while hi-lo > 1:
        index = (hi+lo)//2
        if feasible(index/n, generation, load, min_self_use, ramp_limit, export_limit):
            lo = index
        else:
            hi = index
    slope = np.zeros(lo+1)
    intercept = np.zeros(lo+1)
    full_retail = 0.0
    for hour in range(generation.size):
        g = generation[hour]
        l = load[hour]
        p = prices[hour]
        full_retail += g*p
        if g > l and lo:
            start = int(n*l/g)+1
            if start <= lo:
                slope[start] += g*(export_tariff-p)
                intercept[start] -= l*(export_tariff-p)
    current_intercept, current_slope = 0.0, full_retail
    best_net, best = 0.0, 0
    for index in range(1, lo+1):
        current_slope += slope[index]
        current_intercept += intercept[index]
        net = (index/n)*(current_slope-full_cost)+current_intercept
        if net > best_net:
            best, best_net = index, net
    theta = best/n
    income = 0.0
    for hour in range(generation.size):
        g = theta*generation[hour]
        income += min(g, load[hour])*prices[hour]+max(g-load[hour], 0)*export_tariff
    cost = theta*full_cost
    return theta, income, cost, income-cost, lo/n


@nb.njit(cache=False, parallel=True)
def solve_block(generation, class_load, weights, capacity, prices, full_cost_per_kw,
                export_tariff, n, min_self_use, ramp_limit, export_limit):
    result = np.zeros((capacity.size, 5))
    for cell in nb.prange(capacity.size):
        if capacity[cell] > 0.0:
            load = class_load*weights[cell]
            result[cell] = optimal_case(generation[cell], load, prices, capacity[cell]*full_cost_per_kw,
                                        export_tariff, n, min_self_use,
                                        ramp_limit*weights[cell], export_limit*weights[cell])
    return result


def grid_generation(city, cases, f, cfg, transform, tasks):
    codes = cases['group_codes']
    size = f['density'].size
    types, cell = codes//size, codes%size
    unique, inv = np.unique(cell, return_inverse=True)
    weather = Weather(city, unique, f['density'].shape, transform)
    factor = (f['DF']*f['PF'][None]*cfg['POWER_DENSITY_KW_M2']).ravel()[codes]
    area = f['roof_area'].ravel()[codes]
    bf_static_area = area*f['BF'].ravel()[codes]
    capacity = area*factor
    np.testing.assert_allclose(np.bincount(types, weights=capacity), cases['capacity_kw'], rtol=1e-12)

    selected = np.isin(types, ANALYZED)
    kept = np.flatnonzero(selected)
    target = np.full(codes.size, -1, dtype=int)
    target[kept] = np.arange(kept.size)
    partials = []
    for task in tasks:
        if task['city'] != city:
            continue
        status = read_json(TEMPORAL/'patches'/task['site']/'COMPLETE.json')
        assert status['status'] == 'complete' and status['days'] == 366
        with np.load(task['geometry']) as geom:
            patch_codes = geom['group_codes']
            patch_roof = np.bincount(geom['group'],weights=geom['area'],minlength=len(patch_codes))
        position = np.searchsorted(codes, patch_codes)
        np.testing.assert_array_equal(codes[position], patch_codes)
        keep = selected[position]
        partials.append((target[position[keep]], keep, np.load(status['array'], mmap_mode='r'),patch_roof[keep],status['eligible_UTC']))
    assert partials
    dynamic = np.zeros((8760, kept.size))
    static = np.zeros_like(dynamic)
    area, factor, bf_static_area, capacity, cell, types, inv = [
        v[kept] for v in [area, factor, bf_static_area, capacity, cell, types, inv]]
    sun_by_date = {}; gate_by_date = {}
    for i, time_local in enumerate(H):
        _, cf = weather.fields(i)
        if not np.any(cf):
            continue
        day, hour = temporal_index(time_local, representative=True)
        if (day,hour) not in sun_by_date:
            sun = np.zeros(kept.size)
            gate = np.zeros(kept.size)
            for indexes, in_patch, array, patch_roof, bits in partials:
                if bits[day] & (1<<hour):gate[indexes]+=patch_roof
                sun[indexes] += array[day,hour,in_patch]
            assert np.all(sun <= area+1e-4)
            assert np.all(sun<=gate+1e-4) and np.all(gate<=area+1e-4)
            gate_by_date[day,hour] = gate/area
            sun_by_date[day,hour] = sun
        irradiation = factor*cf[inv]
        dynamic[i] = sun_by_date[day,hour]*irradiation
        static[i] = bf_static_area*irradiation*gate_by_date[day,hour]
    expected = cases['generation'][list(cases['scenarios']).index('Study_baseline')]
    for method, values in enumerate([dynamic, static]):
        for tp in ANALYZED:
            reconstructed = values[:,types == tp].sum(axis=1)
            np.testing.assert_allclose(reconstructed, expected[method,:,tp], rtol=1e-10, atol=.001)
    return dynamic, static, capacity, area, cell, types


def classify(frame):
    gross_ref = frame['gross_income_dynamic_CNY']
    net_ref = frame['net_revenue_dynamic_CNY']
    gross_gap = frame['gross_income_static_CNY']-gross_ref
    cost_gap = frame['annualized_cost_static_CNY']-frame['annualized_cost_dynamic_CNY']
    frame['eligible_DR'] = net_ref > MONEY_ATOL
    gross_dr = 100*gross_gap/gross_ref.where(frame.eligible_DR)
    fixed_cost_dr = 100*gross_gap/net_ref.where(frame.eligible_DR)
    net_dr = 100*(gross_gap-cost_gap)/net_ref.where(frame.eligible_DR)
    frame['gross_DR_pct'] = gross_dr
    frame['net_DR_pct'] = net_dr
    frame['equal_cost_net_DR_pct'] = fixed_cost_dr
    frame['pure_denominator_event'] = (
        frame.eligible_DR & frame.theta_static.eq(1) & frame.theta_dynamic.eq(1)
        & (cost_gap.abs() <= MONEY_ATOL) & (fixed_cost_dr.abs()-gross_dr.abs() > 1e-9))
    frame['static_extra_capacity_and_cost'] = (
        (frame.theta_static > frame.theta_dynamic) & (cost_gap > MONEY_ATOL))
    frame['cost_amplification_event'] = (
        frame.eligible_DR & frame.static_extra_capacity_and_cost
        & (net_dr.abs()-fixed_cost_dr.abs() > 1e-9))
    np.testing.assert_allclose(frame.net_revenue_static_CNY-net_ref, gross_gap-cost_gap, atol=1e-6)
    return frame


def run_city(city, optimizer, tasks):
    start = time.monotonic()
    print(city, 'reconstructing 1 km hourly generation', flush=True)
    origin = FROZEN/'cities'/city
    path = Path('__ROOT_PROJECT__\\national_common_grid\\national_shadow_center5\\common_time_domain\\eight_city\\Shi_geometry_Jacobson2018\\cities')/city/'annual_state.npz'
    cfg = read_json(origin/'run_config_frozen.json')['config'];cfg['FEED_IN_TARIFF_CNY_PER_KWH']=.250 if city=='乌鲁木齐市' else cfg['FEED_IN_TARIFF_CNY_PER_KWH']
    ld = pd.read_csv(origin/'hourly_load_2018.csv')
    retails = pd.read_csv(origin/'retail_prices_used_2018.csv')
    with np.load(path) as cases, np.load(origin/'frozen_factors.npz') as f:
        f=update_factors(dict(f))
        transform = Affine(*f['transform'][:6])
        shape = f['density'].shape
        dynamic, static, capacity, area, cell, types = grid_generation(city, cases, f, cfg, transform, tasks)
    print(city, 'hourly sums match Figure 5', flush=True)
    crf = optimizer['capital_recovery_factor'](cfg['DISCOUNT_RATE'], cfg['LIFETIME_YEARS'])
    full_cost_per_kw = 1000*cfg['INVESTMENT_COST_CNY_PER_W']*crf
    assert cfg['RAMP_MULTIPLIER_UR_PB_RR']>=1
    frames = []
    for index in ANALYZED:
        typ = TYPES[index]
        load, price = ld['load_'+typ+'_kWh'].to_numpy(), retails[typ].to_numpy()
        subset = np.flatnonzero(types==index)
        assert np.all(np.diff(subset)==1)
        use = slice(subset[0], subset[-1]+1)
        weights = area[use]/area[use].sum()
        np.testing.assert_allclose(np.sum(weights), 1, rtol=1e-13)
        result = []
        large = int(np.argmax(area[use]))
        for method, gen in [('dynamic', dynamic), ('static', static)]:
            cols = np.ascontiguousarray(gen[:,use].T)
            solution = solve_block(
                cols, load, weights, capacity[use], price, full_cost_per_kw,
                cfg['FEED_IN_TARIFF_CNY_PER_KWH'], int(cfg['THETA_GRID_SIZE'])-1,
                cfg['SELF_CONSUMPTION_MIN'],
                cfg['RAMP_MULTIPLIER_UR_PB_RR']*optimizer['top5_mean'](np.abs(np.diff(load))),
                cfg['FEEDIN_PEAK_MULTIPLIER']*optimizer['top5_mean'](load))
            ref, _, scan = optimizer['optimize_single_case'](
                cfg, typ, cols[large], load*weights[large], price, capacity[use][large])
            expected = [ref[k] for k in ['theta','annual_revenue_cny','annualized_cost_cny','vos_total_cny_per_year']]
            expected.append(scan.loc[scan.feasible.eq(1),'theta'].max())
            np.testing.assert_allclose(solution[large], expected, atol=1e-6, rtol=1e-10)
            result.append((method, solution))
            del cols
        row, col = np.unravel_index(cell[use], shape)
        longitude, latitude = transform*(col+.5,row+.5)
        frame = pd.DataFrame(dict(city=city,type=typ,row=row,col=col,longitude=longitude,
                                  latitude=latitude,roof_area_m2=area[use],capacity_kw=capacity[use],
                                  annual_allocated_load_kWh=weights*load.sum()))
        for method, vals in result:
            for j, key in enumerate(['theta','gross_income','annualized_cost','net_revenue','max_feasible_theta']):
                frame[key+'_'+method+('_CNY' if 1<=j<=3 else '')] = vals[:,j]
        for name,gen in [('dynamic',dynamic),('static',static)]:
            frame['technical_'+name+'_kWh']=gen[:,use].sum(axis=0)
            frame['deployable_'+name+'_kWh']=frame['theta_'+name]*frame['technical_'+name+'_kWh']
        frames.append(classify(frame))
        print(city, typ, len(frame), 'grids', round(time.monotonic()-start,1), 's', flush=True)
    dest = OUT/'cities'/f'{city}.csv.gz'
    temporary = dest.with_suffix('.tmp')
    pd.concat(frames,ignore_index=True).to_csv(temporary,index=False,compression='gzip',float_format='%.17g')
    temporary.replace(dest)


def count_rates(data):
    events = []
    for (city, typ), block in data.groupby(['city','type'], sort=False):
        events.append((city, typ, block))
    residential = data[data.type.isin(['rural','urban_residential'])]
    for city, block in [('Eight cities', data), *data.groupby('city',sort=False)]:
        for typ, sub in block.groupby('type', sort=False):
            if city == 'Eight cities':
                events.append((city, typ, sub))
        subset = residential if city == 'Eight cities' else residential[residential.city.eq(city)]
        columns = ['eligible_DR','pure_denominator_event','cost_amplification_event','static_extra_capacity_and_cost']
        union = subset.groupby(['city','row','col'],sort=False)[columns].any()
        events.append((city, 'residential_unique_grids', union))
    rows = []
    for city, typ, block in events:
        total = len(block)
        valid = int(block.eligible_DR.sum())
        n_pure = int(block.pure_denominator_event.sum())
        n_cost = int(block.cost_amplification_event.sum())
        n_higher_static = int(block.static_extra_capacity_and_cost.sum())
        assert n_pure <= valid and n_cost <= valid and n_cost <= n_higher_static
        rows.append(dict(city=city,type=typ,roof_grids=total,eligible_DR_grids=valid,
                         pure_denominator_count=n_pure,cost_amplification_count=n_cost,
                         extra_static_cost_count=n_higher_static,
                         pure_denominator_pct_valid=100*n_pure/valid,
                         cost_amplification_pct_valid=100*n_cost/valid,
                         pure_denominator_pct_all_roof_grids=100*n_pure/total,
                         cost_amplification_pct_all_roof_grids=100*n_cost/total))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', choices=CITIES)
    args = parser.parse_args()
    (OUT/'cities').mkdir(parents=True,exist_ok=True)
    nb.set_num_threads(min(nb.get_num_threads(), 8))
    tasks = read_json(FROZEN/'audit/patch_blueprints.json')
    optimizer, _ = frozen_optimizer()
    for city in [args.city] if args.city else CITIES:
        if not (OUT/'cities'/f'{city}.csv.gz').exists():
            run_city(city, optimizer, tasks)
    if all((OUT/'cities'/f'{city}.csv.gz').exists() for city in CITIES):
        data = pd.concat([pd.read_csv(OUT/'cities'/f'{city}.csv.gz') for city in CITIES],ignore_index=True)
        assert not data.duplicated(['city','type','row','col']).any()
        result = count_rates(data)
        result.to_csv(OUT/'mechanism_frequency_by_city_and_function.csv',encoding='utf-8-sig',index=False)
        print(result[result.city.eq('Eight cities')].to_string(index=False),flush=True)


