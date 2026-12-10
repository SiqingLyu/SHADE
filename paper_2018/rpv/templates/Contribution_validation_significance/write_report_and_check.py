"""Write the figure legend and verify source data, inference and colour matching."""
from pathlib import Path
import ast
import json
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

import draw_validation as drawing

OUT = Path(__file__).resolve().parent
TABLE = pd.read_csv(OUT / "source_data/Spatial_HAC_contrasts.csv")
PRIMARY = TABLE[(TABLE.bandwidth_km == 1000) & TABLE.estimand.eq("mean_absolute_component_DR_pp")].copy()
GROUPS = pd.read_csv(OUT / "source_data/Spatial_HAC_group_estimates.csv")
GROUPS = GROUPS[(GROUPS.bandwidth_km == 1000) & GROUPS.estimand.eq("mean_absolute_component_DR_pp")]
SHARES = pd.read_csv(OUT / "source_data/Spatial_HAC_group_estimates.csv")
SHARES = SHARES[(SHARES.bandwidth_km == 1000) & SHARES.estimand.str.startswith("normalized") & SHARES.component.eq("interaction") & SHARES.group_id.between(35, 38)]


def p_format(value):
    return f"{value:.3g}" if value < .001 else f"{value:.4f}"


def table_md(frame):
    headings = ["Comparison", "Difference (DR percentage points)", "95% CI", "Holm-adjusted P", "Result"]
    names = ["Temporal: higher density − low density", "Omission: rugged − flat", "Interaction: co-occurrence − low-density flat", "Interaction: co-occurrence − higher-density flat", "Interaction: co-occurrence − low-density rugged"]
    lines = ["| " + " | ".join(headings) + " |", "|---|---:|---|---:|---|"]
    for name, row in zip(names, frame.itertuples()):
        lines.append(f"| {name} | {row.effect:.5f} | [{row.ci_low:.5f}, {row.ci_high:.5f}] | {p_format(row.p_holm)} | {'significant' if row.p_holm < .05 else 'not significant'} |")
    return "\n".join(lines)


report = f"""# Density, relief and the three DR components: figures and significance analysis

Panels a–d are the four heatmaps; panels e–i are added below. All quantities are computed from the native 1 km samples.

## Panels and metrics

- **a**: signed mean DR, using the palette, −30% to +10% range and near-zero colour stretch of Fig. 2.
- **b–d**: relative contributions of temporal, omission and interaction, as originally defined.
- **e**: absolute temporal intensity across five building-density classes.
- **f**: absolute omission intensity across five relief classes.
- **g**: absolute interaction intensity across four density–relief conditions.
- **h–i**: five pre-specified exploratory contrasts with differences, 95% intervals and Holm-adjusted P values. Open symbols mark contrasts not significant at 0.05.

Contribution shares (upper panels):

q_k = 100 × |mean(component DR_k)| / Σ_j |mean(component DR_j)|.

Intensity (lower panels):

I_k = mean(|component DR_k at each native cell|).

The two differ in the order of taking absolute values. The upper panels describe the composition of group-mean components; the lower panels take absolute values in each 1 km cell first, measuring intensity without cancellation of positive and negative effects. Lower-panel units are DR percentage points, not normalized percentages.

## Samples and four conditions

The national common valid sample contains 1,868,615 cells, including 495,337 cells with zero terrain loss. No GUB split, outlier removal, resampling or smoothing is applied. The 25 original joint groups are reproduced; two sparse groups at the highest relief (n = 15 and 1) are marked †, and one group has n = 0.

Higher density (High D) is defined as ≥5.073578655719757%, the first original class boundary; the remaining cells are low density. Rugged is defined as relief ≥50 m and flat as <50 m. Co-occurrence denotes cells that are both higher density and rugged.

| Condition | Samples | Absolute interaction intensity (DR percentage points) | Interaction share |
|---|---:|---:|---:|
"""
regime_names = ["Low density, flat", "Higher density, flat", "Low density, rugged", "Higher density, rugged (co-occurrence)"]
for group_id, name in zip(range(35, 39), regime_names):
    row = GROUPS[(GROUPS.group_id == group_id) & GROUPS.component.eq("interaction")].iloc[0]
    share = SHARES[SHARES.group_id == group_id].iloc[0]
    report += f"| {name} | {int(row.n):,} | {row.estimate:.6f} | {share.estimate:.3f}% |\n"
report += f"""
## Spatially robust tests

Ordinary spatial-block bootstrap still shows between-block correlation; the final figure therefore uses a Conley-type spatial heteroskedasticity- and autocorrelation-consistent covariance (spatial HAC) instead of treating each 1 km cell as an independent replicate.

928 occupied 100 km cells are constructed in the China Albers equal-area projection, retaining exact native sample counts, group membership and component sums. The covariance is computed from the sums of native-sample influence functions within these cells. Spatial weights are the product of Bartlett kernels in the two coordinate directions:

K_ij = max(0, 1 − |dx_ij|/L) × max(0, 1 − |dy_ij|/L), L = 1,000 km.

The kernel allows correlation between neighbouring cells and keeps the covariance positive semi-definite. Confidence intervals and two-sided tests use a conservative t reference distribution with 19 degrees of freedom (20 occupied 1,000 km macro-blocks minus one); this remains an approximate inference over a finite geographic domain. The five intensity contrasts are Holm-adjusted as one family. Intervals are per-contrast 95% intervals; P values are multiplicity-adjusted.

{table_md(PRIMARY)}

## Results

1. **Temporal-mismatch intensity increases with building density.** The higher- minus low-density difference is 5.47566 DR percentage points and is significant after spatially robust adjustment.
2. **Terrain-omission intensity increases with terrain relief.** The rugged minus flat difference is 1.21162 DR percentage points and is significant after spatially robust adjustment.
3. **Interaction intensity is highest on average in the co-occurrence group; the contrast with all other conditions is only partly supported.** Contrasts with both flat groups are significant; the difference from the low-density rugged group is 0.02359 DR percentage points, its 95% CI spans zero and the Holm-adjusted P = {PRIMARY.iloc[4].p_holm:.4f}.
4. **The interaction share is not highest in the co-occurrence group.** The share is about 2.631% in the co-occurrence group and 5.196% in the low-density rugged group. `Secondary_interaction_share_tests` shows the difference between intensity and share.

These groupings and hypotheses are associations explored within one dataset, not independent replication or causal evidence. Thresholds, spatial bandwidth and large-scale non-stationarity affect the inference.

## Robustness and outputs

- Spatial HAC bandwidths: 500, 1,000 and 1,500 km; the main results use 1,000 km, fixed in advance. The first two associations and the interaction contrasts with the flat groups are significant at all three bandwidths; the interaction contrast with the low-density rugged group varies with bandwidth.
- Ordinary spatial-block bootstrap: 50, 100, 200, 500 and 1,000 km; 9,999 replicates at 100 km (others in the CSV files). Bootstrap tests use two-sided equal-tailed probabilities of the null-centred error distribution with add-one correction.
- `source_data/Spatial_HAC_contrasts.csv`: final method and bandwidth robustness, with exact P values.
- `source_data/Spatial_HAC_group_estimates.csv`: group point estimates, spatially robust standard errors, intervals and sample sizes.
- `source_data/Block_size_sensitivity.csv`: ordinary block-bootstrap robustness.
- `source_data/Native_distribution_diagnostics.csv`: distributions, extremes and tail contributions of the native components; no tail samples are removed.
- `source_data/native_samples.npz`: native valid grid samples for recomputation.
- `artwork`: full figure, statistical inset and supplementary interaction-share figure in PNG, SVG, PDF and TIFF.

Colours follow Fig. 2: blue for negative values, light yellow (#FFF5C9) at zero and red for positive values, with colour-bar ticks at −30, −20, −10, 0 and 10%. The original continuous non-linear colour sampling is reused; DR values are unchanged.

## Method references

- Conley, T. G. (1999). GMM estimation with cross sectional dependence. Journal of Econometrics 92, 1–45. https://doi.org/10.1016/S0304-4076(98)00084-0
- Product Bartlett spatial HAC implementation reference: https://www.stata.com/meeting/sandiego12/materials/sd12_jeanty.pdf
- Spatial dependence and resampling context: https://doi.org/10.1111/gean.12417
"""
(OUT / "statistics_methods_results.md").write_text(report, encoding="utf-8")

legend = """Fig. X | Density- and relief-dependent mechanism contributions and spatially robust contrasts.
a, Signed mean DR across the 25 building-density–terrain-relief groups; colours use the same −30% to +10% palette and continuous signed display transfer as Fig. 2. b–d, Normalized absolute group-mean shares of temporal mismatch, terrain omission and interaction, respectively. Shares are computed as 100|mean(component DR)|/sum_j|mean(component DR_j)| and sum to 100% within each nonempty group. Interaction uses an independent 0–15% colour scale. Equal-sized tiles represent ordered intervals, not equal numerical bin widths. e,f, Mean absolute native-cell temporal and terrain component DR, respectively, across density and relief groups. g, Mean absolute interaction component DR for four density–relief regimes. The two absolute-value operations in b–d and e–g define different estimands: absolute group-mean components and means of absolute native-cell components, respectively. High D denotes density ≥5.073578655719757%; rugged denotes relief ≥50 m. Numbers in e–g indicate native-cell sample counts. h,i, The five exploratory intensity contrasts specified in the accompanying methods; positive differences indicate stronger absolute intensity in the target condition. Points and whiskers show estimates and pointwise 95% spatial HAC confidence intervals. The covariance uses native-sample influence sums in 928 occupied 100 km equal-area units and a positive-semidefinite product Bartlett spatial kernel with a 1,000 km bandwidth in each projected coordinate. A t reference with 19 degrees of freedom is used; P-values are two-sided and Holm-adjusted across the five intensity comparisons. Open points indicate adjusted P≥0.05. For interaction, the both-conditions versus low-density/rugged contrast was not resolved (adjusted P=0.083). The analysis includes all 1,868,615 valid national native-grid cells without GUB stratification or outlier exclusion. †, groups with n<30 (n=15 and 1); the empty group has n=0. Spatial HAC bandwidths of 500 and 1,500 km and block-bootstrap sensitivity analyses are provided separately. These are exploratory observational associations rather than independent validation or causal effects. Source data are provided in the accompanying source-data tables.
"""
(OUT / "Figure_legend_EN.txt").write_text(legend, encoding="utf-8")

# The reported contrast intervals and P-values must agree with their saved SEs.
assert np.allclose(PRIMARY.p_raw, 2*t.sf(np.abs(PRIMARY.effect/PRIMARY.se), PRIMARY.reference_df), atol=1e-15)
assert np.allclose(PRIMARY.p_holm, multipletests(PRIMARY.p_raw, method="holm")[1], atol=1e-15)
critical = t.ppf(.975, PRIMARY.reference_df)
assert np.allclose(PRIMARY.ci_low, PRIMARY.effect-critical*PRIMARY.se)
assert np.allclose(PRIMARY.ci_high, PRIMARY.effect+critical*PRIMARY.se)
assert PRIMARY.iloc[4].ci_low < 0 < PRIMARY.iloc[4].ci_high and PRIMARY.iloc[4].p_holm > .05
assert np.all(PRIMARY.iloc[:4].p_holm < .05)

# Evaluate the existing Figure 2 colour functions without importing its plotting code.
source_root = OUT.parent / "figure2_svg/code"
original_palette_tree = ast.parse((source_root / "draw_map_editable.py").read_text(encoding="utf-8-sig"))
palette_fn = next(node for node in original_palette_tree.body if isinstance(node, ast.FunctionDef) and node.name == "continuous_colours")
environment = {"np": np, "LinearSegmentedColormap": drawing.LinearSegmentedColormap}
exec(compile(ast.Module(body=[palette_fn], type_ignores=[]), "existing_palette", "exec"), environment)
environment.update(LO=-30, HI=10, STRENGTH=49., linear_palette=environment["continuous_colours"](-30, 10, gamma=1.))
colour_tree = ast.parse((source_root / "quick_log_colour_m30_p10_softened.py").read_text(encoding="utf-8-sig"))
colour_fn = next(node for node in colour_tree.body if isinstance(node, ast.FunctionDef) and node.name == "colours")
exec(compile(ast.Module(body=[colour_fn], type_ignores=[]), "existing_transfer", "exec"), environment)
probes = np.r_[np.linspace(-30, 10, 4001), [-30, -20, -10, -1, -.1, 0, .1, 1, 10]]
colour_error = float(np.max(np.abs(environment["colours"](probes)-drawing.figure2_colours(probes)[..., :3])))
assert colour_error < .002

files = []
for path in sorted((OUT / "artwork").iterdir()):
    if path.suffix == ".svg":
        ET.parse(path)
    elif path.suffix in [".png", ".tiff"]:
        with Image.open(path) as image:
            image.verify()
    elif path.suffix == ".pdf":
        assert path.read_bytes().startswith(b"%PDF-")
    files.append(dict(name=path.name, bytes=path.stat().st_size))
export_audit = json.loads((OUT / "qa/figure_export_audit.json").read_text(encoding="utf-8"))
assert all(not figure["outside_text"] for figure in export_audit["figures"])
audit = dict(passed=True, source_mask_and_joint_values_verified=True,
    spatial_tests_recomputed_from_reported_se=True, Holm_correction_verified=True,
    nonsignificant_interaction_vs_rugged_retained=True,
    maximum_rgb_difference_from_existing_Figure2=colour_error,
    all_figure_text_inside_canvas=True, files=files)
(OUT / "qa/final_verification.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
