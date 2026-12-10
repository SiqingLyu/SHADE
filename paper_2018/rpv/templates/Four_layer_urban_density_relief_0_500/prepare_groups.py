"""Fixed 0–500 m reference bins; pool all relief above 500 m into R5."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
GROUP_NAMES = {
    'density': ['very sparse', 'sparse', 'normal', 'dense', 'very dense'],
    'relief': ['very flat', 'flat', 'normal', 'rugged', 'very rugged']}
for name in ['source_data', 'artwork', 'previews', 'qa']:
    (OUT/name).mkdir(exist_ok=True)
native = np.load(ROOT/'Contribution_validation_significance/source_data/native_samples.npz')
signed = native['signed_component_DR']
total = signed.sum(axis=1)
relief = native['relief'].astype(float)
N = len(total)
di = native['density_bin'].astype(int)
de = np.array([0, .05073578655719757, .10410782694816591, .16870124638080597, .26488984227180484, 1.])
re = np.linspace(0., 500., 6)
ri = np.searchsorted(re[1:-1], relief, side='right')
assert N == 1868615 and np.isfinite(signed).all() and np.isfinite(relief).all()
assert np.array_equal(di, np.searchsorted(de[1:-1], native['density'], side='right'))
ids = ri*5+di
counts = np.bincount(ids, minlength=25)
sums = np.stack([np.bincount(ids, weights=signed[:, j], minlength=25) for j in range(3)], axis=1)
means = np.divide(sums, counts[:, None], out=np.full_like(sums, np.nan), where=counts[:, None] > 0)
shares = 100*np.abs(means)/np.abs(means).sum(axis=1)[:, None]


def closed_round(values, decimals=1):
    factor = 10**decimals
    units = np.floor(values*factor).astype(int)
    remaining = 100*factor-int(units.sum())
    assert 0 <= remaining <= len(values)
    order = np.argsort(-(values*factor-units), kind='stable')
    units[order[:remaining]] += 1
    assert units.sum() == 100*factor
    return units/factor


records = []
for r in range(5):
    for d in range(5):
        i = r*5+d
        display = closed_round(shares[i]) if counts[i] else [np.nan]*3
        records.append(dict(density_bin=d+1, relief_bin=r+1, n=int(counts[i]),
            density_group=GROUP_NAMES['density'][d], relief_group=GROUP_NAMES['relief'][r],
            mean_total_DR_percent=float(means[i].sum()),
            mean_temporal_DR_percent=means[i, 0], mean_terrain_DR_percent=means[i, 1], mean_interaction_DR_percent=means[i, 2],
            temporal_contribution_percent=shares[i, 0], terrain_contribution_percent=shares[i, 1], interaction_contribution_percent=shares[i, 2],
            temporal_display_percent=display[0], terrain_display_percent=display[1], interaction_display_percent=display[2],
            density_lower_percent=de[d]*100, density_upper_percent=de[d+1]*100,
            relief_lower_m=re[r], relief_upper_m=re[r+1] if r < 4 else np.inf,
            relief_reference_lower_m=re[r], relief_reference_upper_m=re[r+1],
            relief_range_lower_percent=r*20, relief_range_upper_percent=(r+1)*20,
            support='empty' if not counts[i] else 'n < 30' if counts[i] < 30 else 'n >= 30'))
heat = pd.DataFrame(records)
heat.to_csv(OUT/'source_data/Joint_heatmap_values.csv', index=False, encoding='utf-8-sig')
heat.pivot(index='relief_bin', columns='density_bin', values='n').to_csv(OUT/'source_data/Joint_sample_counts.csv', encoding='utf-8-sig')
profile_records, ring_records, edge_records = [], [], []
columns = ['mean_total_DR_percent', 'temporal_contribution_percent', 'terrain_contribution_percent', 'interaction_contribution_percent']
max_dr_error = 0.
for axis, bin_ids, edges in [('density', di, de*100), ('relief', ri, re)]:
    axis_counts = np.bincount(bin_ids, minlength=5)
    display = closed_round(100*axis_counts/N, decimals=1 if axis == 'density' else 3)
    for b in range(5):
        h = heat.loc[heat[f'{axis}_bin'].eq(b+1) & heat.n.gt(0)]
        weighted = np.average(h[columns].to_numpy(), axis=0, weights=h.n)
        direct = float(total[bin_ids == b].mean())
        max_dr_error = max(max_dr_error, abs(direct-weighted[0]))
        assert np.isclose(weighted[1:].sum(), 100, atol=1e-10)
        common = dict(axis=axis, bin=b+1, lower=edges[b],
            upper=np.inf if axis == 'relief' and b == 4 else edges[b+1], n=int(axis_counts[b]),
            group_name=GROUP_NAMES[axis][b])
        profile_records.append(dict(**common, mean_DR_percent=weighted[0], direct_native_mean_DR_percent=direct,
            temporal_mean_share_percent=weighted[1], terrain_mean_share_percent=weighted[2], interaction_mean_share_percent=weighted[3]))
        ring_records.append(dict(**common, sample_share_percent=100*axis_counts[b]/N, sample_share_display_percent=display[b]))
        edge_records.append(dict(**common, label=GROUP_NAMES[axis][b],
            variable_name='Urban building density' if axis == 'density' else 'Terrain relief',
            grouping='original unchanged density groups' if axis == 'density' else 'fixed 0-500m reference; overflow pooled into R5',
            unit='density_percent' if axis == 'density' else 'metres',
            boundary_rule=('lower <= value < upper; final upper inclusive' if axis == 'density'
                else 'lower <= value < upper; R5 includes all values >= 400m'),
            reference_lower=np.nan if axis == 'density' else re[b],
            reference_upper=np.nan if axis == 'density' else re[b+1],
            range_lower_percent=np.nan if axis == 'density' else 20*b,
            range_upper_percent=np.nan if axis == 'density' else 20*(b+1)))
profiles = pd.DataFrame(profile_records)
rings = pd.DataFrame(ring_records)
profiles.to_csv(OUT/'source_data/Marginal_mean_profiles.csv', index=False, encoding='utf-8-sig')
rings.to_csv(OUT/'source_data/Grouping_sample_shares.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(edge_records).to_csv(OUT/'source_data/Group_edges.csv', index=False, encoding='utf-8-sig')
np.savez_compressed(OUT/'source_data/Bin_ids.npz', density_bin=di.astype('uint8'), relief_bin=ri.astype('uint8'))
old_profiles = pd.read_csv(ROOT/'Four_layer_urban_density_relief_quintiles_20261119/source_data/Marginal_mean_profiles.csv')
old_rings = pd.read_csv(ROOT/'Four_layer_urban_density_relief_quintiles_20261119/source_data/Grouping_sample_shares.csv')
assert np.array_equal(rings.loc[rings.axis.eq('density'), 'n'], old_rings.loc[old_rings.axis.eq('density'), 'n'])
density_dr_error = float(np.max(np.abs(profiles.loc[profiles.axis.eq('density'), 'mean_DR_percent'].to_numpy()-old_profiles.loc[old_profiles.axis.eq('density'), 'mean_DR_percent'].to_numpy())))
nonempty = counts > 0
assert max_dr_error < 1e-9 and density_dr_error < 1e-9 and counts.sum() == N
assert np.allclose(shares[nonempty].sum(axis=1), 100)
assert np.all((shares[nonempty] >= 0) & (shares[nonempty] < 100))
assert heat.loc[~nonempty, columns].isna().all().all()
assert np.allclose(heat.loc[nonempty, ['temporal_display_percent', 'terrain_display_percent', 'interaction_display_percent']].sum(axis=1), 100)
audit = dict(native_n=N, density_assignment_unchanged=True, density_marginal_counts_unchanged=True,
    density_edges_percent=(de*100).tolist(), relief_reference_edges_m=re.tolist(),
    relief_scaled_definition='clip((relief - 0)/(500 - 0), 0, 1), for grouping only',
    overflow_policy='all relief > 500m pooled into R5; original measurements unchanged',
    overflow_n=int((relief > 500).sum()), overflow_share_percent=float(100*(relief > 500).sum()/N),
    original_relief_min_m=float(relief.min()), original_relief_max_m=float(relief.max()),
    actual_last_group_lower_m=400., actual_last_group_upper_m=None,
    relief_range_edges_percent=list(range(0, 101, 20)), reference_intervals_equal_width=True,
    new_urban_or_GUB_filter=False, all_native_cells_retained=True,
    nonempty_groups=int(nonempty.sum()), empty_groups=int((counts == 0).sum()),
    sparse_nonempty_groups_n_below_30=int(((counts > 0) & (counts < 30)).sum()), minimum_nonempty_n=int(counts[nonempty].min()),
    all_nonempty_shares_sum_100=True, all_nonempty_shares_below_100=True, display_shares_sum_100=True,
    marginal_DR_maximum_error_pp=max_dr_error, unchanged_density_marginal_DR_maximum_error_pp=density_dr_error,
    mean_DR_range=[float(heat.mean_total_DR_percent.min()), float(heat.mean_total_DR_percent.max())],
    DR_above_colourbar_maximum=heat.loc[heat.mean_total_DR_percent.gt(10), ['density_bin', 'relief_bin', 'n', 'mean_total_DR_percent']].to_dict('records'),
    interaction_share_maximum_percent=float(heat.interaction_contribution_percent.max()), new_significance_tests=False)
(OUT/'qa/calculation_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(audit, ensure_ascii=False, indent=2))
print(rings.round(6).to_string(index=False))

