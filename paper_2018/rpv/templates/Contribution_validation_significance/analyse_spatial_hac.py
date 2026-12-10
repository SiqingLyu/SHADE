"""Additional spatial covariance correction for dependence between 100 km blocks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

import analyse_spatial as analysis

OUT = Path(__file__).resolve().parent
SUFF, COORDS, _ = analysis.sufficient_statistics(100)
TOTAL = SUFF.sum(axis=0)
N = TOTAL[:, 0]
POINT, SHARE = analysis.estimands(TOTAL)
SCORES = np.divide(SUFF[:, :, 4:7]-SUFF[:, :, 0, None]*np.nan_to_num(POINT)[None, :, :],
                   N[None, :, None], out=np.zeros_like(SUFF[:, :, 4:7]), where=N[None, :, None] > 0)
SHARE_SCORES = np.zeros_like(SCORES)
for group in range(analysis.N_GROUPS):
    signed = TOTAL[group, 1:4]
    magnitude_sum = np.abs(signed).sum()
    if magnitude_sum == 0:
        continue
    for k in range(3):
        grad = -100*abs(signed[k])*np.sign(signed)/(magnitude_sum*magnitude_sum)
        grad[k] += 100*np.sign(signed[k])/magnitude_sum
        SHARE_SCORES[:, group, k] = SUFF[:, group, 1:4] @ grad

assert np.max(np.abs(SCORES.sum(axis=0))) < 1e-9
assert np.max(np.abs(SHARE_SCORES.sum(axis=0))) < 1e-8
CENTRES = (COORDS+.5)*100000
DX = np.abs(CENTRES[:, 0, None]-CENTRES[None, :, 0])
DY = np.abs(CENTRES[:, 1, None]-CENTRES[None, :, 1])
all_groups, all_tests, audits = [], [], []
for bandwidth in [500, 1000, 1500]:
    distance = bandwidth*1000
    kernel = np.maximum(0., 1-DX/distance)*np.maximum(0., 1-DY/distance)
    macro = np.unique(np.column_stack([np.floor(analysis.X/distance), np.floor(analysis.Y/distance)]), axis=0)
    df = len(macro)-1
    critical = t.ppf(.975, df)
    for kind, point, scores in [("mean_absolute_component_DR_pp", POINT, SCORES),
                                 ("normalized_absolute_group_mean_share_percent", SHARE, SHARE_SCORES)]:
        flat = scores.reshape(len(scores), -1)
        variance = np.sum(flat*(kernel @ flat), axis=0)*len(scores)/(len(scores)-1)
        assert np.min(variance) > -1e-9
        se = np.sqrt(np.maximum(variance, 0)).reshape(analysis.N_GROUPS, 3)
        for group in range(analysis.N_GROUPS):
            supported = N[group] >= 30 and np.count_nonzero(SUFF[:, group, 0]) >= 10
            for k, component in enumerate(analysis.KEYS):
                all_groups.append(dict(group_id=group, group=analysis.GROUP_NAMES[group], component=component,
                    estimand=kind, bandwidth_km=bandwidth, n=int(N[group]),
                    occupied_100km_blocks=int(np.count_nonzero(SUFF[:, group, 0])),
                    estimate=float(point[group, k]), se=float(se[group, k]) if supported else np.nan,
                    ci_low=float(point[group, k]-critical*se[group, k]) if supported else np.nan,
                    ci_high=float(point[group, k]+critical*se[group, k]) if supported else np.nan,
                    interval_supported=bool(supported), reference_df=df))
        records = []
        for name, label, k, a, b in analysis.CONTRASTS:
            influence = scores[:, a, k]-scores[:, b, k]
            var = influence @ kernel @ influence * len(scores)/(len(scores)-1)
            standard_error = np.sqrt(max(float(var), 0))
            effect = point[a, k]-point[b, k]
            p = 2*t.sf(abs(effect/standard_error), df)
            records.append(dict(contrast=name, label=label, component=analysis.KEYS[k], estimand=kind,
                bandwidth_km=bandwidth, effect=float(effect), se=standard_error,
                ci_low=float(effect-critical*standard_error), ci_high=float(effect+critical*standard_error),
                p_raw=float(p), reference_df=df,
                n_target=int(N[a]), n_reference=int(N[b])))
        tests = pd.DataFrame(records)
        tests["p_holm"] = multipletests(tests.p_raw, method="holm")[1]
        tests["significant_holm_0p05"] = tests.p_holm < .05
        tests["supports_positive_direction"] = (tests.effect > 0) & tests.significant_holm_0p05
        all_tests.append(tests)
        if kind.startswith("mean_absolute"):
            print(f"Spatial HAC bandwidth {bandwidth} km; reference df {df}")
            print(tests[["contrast", "effect", "ci_low", "ci_high", "p_holm"]].to_string(index=False))
    audits.append(dict(bandwidth_km=bandwidth, occupied_macroblocks=len(macro), reference_df=df,
                       kernel="Product Bartlett: max(0,1-|dx|/L) * max(0,1-|dy|/L)",
                       analysis_units="928 occupied 100 km blocks, retaining exact native-cell counts/sums"))

groups = pd.DataFrame(all_groups)
tests = pd.concat(all_tests, ignore_index=True)
groups.to_csv(OUT / "source_data/Spatial_HAC_group_estimates.csv", index=False)
tests.to_csv(OUT / "source_data/Spatial_HAC_contrasts.csv", index=False)
(OUT / "qa/spatial_HAC_audit.json").write_text(json.dumps(dict(
    rationale="Adjacent-block residual autocorrelation remains in the ordinary block-bootstrap diagnostics; account for between-block covariance explicitly.",
    primary_bandwidth_km=1000,
    covariance="Conley-style positive-semidefinite product Bartlett spatial HAC on native-sample influence sums aggregated to 100 km units",
    inference="Two-sided t reference, df = occupied bandwidth-sized macroblocks - 1; conservative finite-region reference, not an exact finite-sample test",
    intervals="Pointwise 95% t intervals; mean intensity uses mean(abs(native signed component DR))",
    multiplicity="Holm across five absolute-intensity contrasts; secondary share family is separate",
    limitations="Exploratory observational associations; bandwidth and finite-domain approximation matter. No causal or independent confirmation claim.",
    analyses=audits,
    sources=["https://doi.org/10.1016/S0304-4076(98)00084-0", "https://www.stata.com/meeting/sandiego12/materials/sd12_jeanty.pdf"],
), indent=2), encoding="utf-8")
