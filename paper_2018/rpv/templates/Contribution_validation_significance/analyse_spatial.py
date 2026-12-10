"""Spatial block bootstrap, planned exploratory contrasts and sensitivity analyses."""
from pathlib import Path
import json
import sys
import os

for variable in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[variable] = "4"

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent
CACHE = np.load(OUT / "source_data/native_samples.npz")
DI = CACHE["density_bin"].astype(int)
RI = CACHE["relief_bin"].astype(int)
JOINT = RI*5+DI
X, Y = CACHE["x_m"], CACHE["y_m"]
SIGNED = CACHE["signed_component_DR"]
KEYS = ["temporal", "terrain", "interaction"]
N_GROUPS = 43
GROUP_NAMES = ([f"joint_d{di+1}_r{ri+1}" for ri in range(5) for di in range(5)]
               + [f"density_{i+1}" for i in range(5)] + [f"relief_{i+1}" for i in range(5)]
               + ["lowD_flat", "higherD_flat", "lowD_rugged", "higherD_rugged"]
               + ["low_density", "higher_density", "flat", "rugged"])
MEMBERSHIP = np.zeros((25, N_GROUPS))
for j in range(25):
    ri, di = divmod(j, 5)
    groups = [j, 25+di, 30+ri, 35+int(di > 0)+2*int(ri > 0), 39+int(di > 0), 41+int(ri > 0)]
    MEMBERSHIP[j, groups] = 1
CONTRASTS = [
    ("T_dense_minus_sparse", "Temporal: higher density − low density", 0, 40, 39),
    ("O_rugged_minus_flat", "Omission: rugged − flat", 1, 42, 41),
    ("I_both_minus_neither", "Interaction: both − low D / flat", 2, 38, 35),
    ("I_both_minus_density_only", "Interaction: both − higher D / flat", 2, 38, 36),
    ("I_both_minus_relief_only", "Interaction: both − low D / rugged", 2, 38, 37),
]


def sufficient_statistics(block_km):
    coords = np.column_stack([np.floor(X/(block_km*1000)).astype("int32"), np.floor(Y/(block_km*1000)).astype("int32")])
    unique, block = np.unique(coords, axis=0, return_inverse=True)
    nb = len(unique)
    code = block*25+JOINT
    stats = np.zeros((nb, 25, 7))
    stats[:, :, 0] = np.bincount(code, minlength=nb*25).reshape(nb, 25)
    for k in range(3):
        stats[:, :, 1+k] = np.bincount(code, weights=SIGNED[:, k], minlength=nb*25).reshape(nb, 25)
        stats[:, :, 4+k] = np.bincount(code, weights=np.abs(SIGNED[:, k]), minlength=nb*25).reshape(nb, 25)
    all_stats = np.einsum("bjs,jg->bgs", stats, MEMBERSHIP, optimize=True)
    # Diagnostics of block-level intensity residuals after removing joint-bin means.
    pooled = stats.sum(axis=0)
    joint_means = np.divide(pooled[:, 4:7], pooled[:, 0, None], out=np.zeros((25, 3)), where=pooled[:, 0, None] > 0)
    n_block = stats[:, :, 0].sum(axis=1)
    residual = (stats[:, :, 4:7].sum(axis=1)-stats[:, :, 0] @ joint_means)/n_block[:, None]
    lookup = {tuple(coord): i for i, coord in enumerate(unique)}
    pairs = [(i, lookup[(a+da, b+db)]) for i, (a, b) in enumerate(unique)
             for da, db in [(1, 0), (0, 1)] if (a+da, b+db) in lookup]
    adjacency = []
    if pairs:
        ii, jj = np.asarray(pairs).T
        for k, key in enumerate(KEYS):
            v = residual[:, k]-residual[:, k].mean()
            moran = nb * (2*np.sum(v[ii]*v[jj]))/(2*len(pairs)*np.sum(v*v))
            adjacency.append({"block_km": block_km, "component": key,
                              "adjacent_block_residual_Moran_I": float(moran), "neighbour_pairs": len(pairs)})
    return all_stats, unique, adjacency


def estimands(stats):
    n = stats[..., 0]
    means = np.divide(stats[..., 4:7], n[..., None], out=np.full(stats[..., 4:7].shape, np.nan), where=n[..., None] > 0)
    signed_sums = stats[..., 1:4]
    denominator = np.abs(signed_sums).sum(axis=-1)
    shares = np.divide(100*np.abs(signed_sums), denominator[..., None], out=np.full(signed_sums.shape, np.nan), where=denominator[..., None] > 0)
    return means, shares


def compute_contrasts(estimates):
    return np.stack([estimates[..., a, k]-estimates[..., b, k] for _, _, k, a, b in CONTRASTS], axis=-1)


def contrast_table(point, replications, sufficient, kind, block_km):
    estimates = compute_contrasts(point)
    samples = compute_contrasts(replications)
    records = []
    for j, (code, label, component, a, b) in enumerate(CONTRASTS):
        observed = float(estimates[j])
        boot = samples[:, j]
        boot = boot[np.isfinite(boot)]
        error = boot-observed
        lower_tail = (1+np.count_nonzero(error <= observed))/(len(boot)+1)
        upper_tail = (1+np.count_nonzero(error >= observed))/(len(boot)+1)
        p = min(1., 2*min(lower_tail, upper_tail))
        low, high = 2*observed-np.quantile(boot, [.975, .025])
        records.append(dict(contrast=code, label=label, component=KEYS[component], estimand=kind,
                            block_km=block_km, effect=observed, ci_low=float(low), ci_high=float(high),
                            p_raw=float(p), bootstrap_replicates=len(boot),
                            n_target=int(sufficient[:, a, 0].sum()), n_reference=int(sufficient[:, b, 0].sum()),
                            blocks_target=int(np.count_nonzero(sufficient[:, a, 0])), blocks_reference=int(np.count_nonzero(sufficient[:, b, 0]))))
    table = pd.DataFrame(records)
    table["p_holm"] = multipletests(table.p_raw, method="holm")[1]
    table["significant_holm_0p05"] = table.p_holm < .05
    table["supports_positive_direction"] = (table.effect > 0) & table.significant_holm_0p05
    return table, samples


def run(block_km, replicates, seed):
    sufficient, block_coords, autocorrelation = sufficient_statistics(block_km)
    nb = len(sufficient)
    totals = sufficient.sum(axis=0)
    point_intensity, point_share = estimands(totals)
    boot_intensity = np.empty((replicates, N_GROUPS, 3))
    boot_share = np.empty_like(boot_intensity)
    rng = np.random.default_rng(seed)
    flattened = sufficient.reshape(nb, -1)
    for start in range(0, replicates, 128):
        count = min(128, replicates-start)
        weights = rng.multinomial(nb, np.full(nb, 1/nb), size=count).astype(float)
        drawn = (weights @ flattened).reshape(count, N_GROUPS, 7)
        boot_intensity[start:start+count], boot_share[start:start+count] = estimands(drawn)
    records = []
    for group in range(N_GROUPS):
        for k, key in enumerate(KEYS):
            # Sparse joint cells remain descriptive and do not receive inferential intervals.
            supported = totals[group, 0] >= 30 and np.count_nonzero(sufficient[:, group, 0]) >= 10
            for kind, point, draws in [("mean_absolute_component_DR_pp", point_intensity, boot_intensity),
                                       ("normalized_absolute_group_mean_share_percent", point_share, boot_share)]:
                if supported:
                    low, high = np.nanquantile(draws[:, group, k], [.025, .975])
                else:
                    low = high = np.nan
                records.append(dict(group_id=group, group=GROUP_NAMES[group], component=key, estimand=kind,
                                    block_km=block_km, n=int(totals[group, 0]),
                                    occupied_blocks=int(np.count_nonzero(sufficient[:, group, 0])),
                                    estimate=float(point[group, k]), ci_low=float(low), ci_high=float(high),
                                    interval_supported=bool(supported)))
    group_table = pd.DataFrame(records)
    intensity_tests, intensity_contrasts = contrast_table(point_intensity, boot_intensity, sufficient, "mean_absolute_component_DR_pp", block_km)
    share_tests, share_contrasts = contrast_table(point_share, boot_share, sufficient, "normalized_absolute_group_mean_share_percent", block_km)
    if block_km == 100:
        group_table.to_csv(OUT / "source_data/Group_estimates_100km.csv", index=False)
        intensity_tests.to_csv(OUT / "source_data/Primary_intensity_contrasts.csv", index=False)
        share_tests.to_csv(OUT / "source_data/Secondary_share_contrasts.csv", index=False)
        np.savez_compressed(OUT / "source_data/Bootstrap_replicates_100km.npz", intensity=boot_intensity, share=boot_share,
                            intensity_contrasts=intensity_contrasts, share_contrasts=share_contrasts,
                            group_names=np.array(GROUP_NAMES))
        block_records = pd.DataFrame(block_coords, columns=["block_x", "block_y"])
        block_records["n"] = sufficient[:, :25, 0].sum(axis=1).astype(int)
        for k, key in enumerate(KEYS):
            block_records[f"{key}_absolute_sum_pp"] = sufficient[:, :25, 4+k].sum(axis=1)
        block_records.to_csv(OUT / "source_data/Occupied_100km_blocks.csv", index=False)
    summary = {"block_km": block_km, "occupied_blocks": nb, "bootstrap_replicates": replicates,
               "seed": seed, "total_n": int(totals[:25, 0].sum()),
               "adjacent_block_residual_autocorrelation": autocorrelation}
    print(f"Completed {block_km} km: {nb} occupied blocks, {replicates} replicates", flush=True)
    print(intensity_tests[["contrast", "effect", "ci_low", "ci_high", "p_holm"]].to_string(index=False), flush=True)
    return pd.concat([intensity_tests, share_tests], ignore_index=True), summary


if __name__ == "__main__":
    results, audits = [], []
    for block_km, replicates, seed in [(100, 9999, 2026111901), (50, 3999, 2026111902), (200, 3999, 2026111903), (500, 9999, 2026111904), (1000, 9999, 2026111905)]:
        table, summary = run(block_km, replicates, seed)
        results.append(table)
        audits.append(summary)
    all_tests = pd.concat(results, ignore_index=True)
    all_tests.to_csv(OUT / "source_data/Block_size_sensitivity.csv", index=False)
    (OUT / "qa/spatial_bootstrap_audit.json").write_text(json.dumps(dict(
        design="Exploratory contrasts on existing national samples; no independent validation or causal inference",
        primary_block_km=100, primary_replicates=9999, sensitivity_block_km=[50, 200, 500, 1000],
        resampling="Non-overlapping equal-area spatial blocks sampled with replacement, whole block retained",
        test="Two-sided equal-tailed null-centred block-bootstrap contrast errors; empirical plus-one P-values",
        confidence_intervals="Group means/shares: percentile 95%; contrasts: basic bootstrap 95%; pointwise intervals",
        multiplicity="Holm correction across the five primary intensity contrasts; secondary share contrasts corrected separately",
        analyses=audits,
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    print("Secondary composition contrasts (100 km):", flush=True)
    print(all_tests.loc[(all_tests.block_km == 100) & (all_tests.estimand.str.startswith("normalized")), ["contrast", "effect", "ci_low", "ci_high", "p_holm"]].to_string(index=False))
