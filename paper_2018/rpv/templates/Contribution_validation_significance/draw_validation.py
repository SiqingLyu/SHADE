"""Extend four measured heatmaps with spatially robust mechanism comparisons."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.ticker import FormatStrFormatter
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent
HEAT = pd.read_csv(OUT / "source_data/Joint_density_relief_contributions.csv")
GROUPS = pd.read_csv(OUT / "source_data/Spatial_HAC_group_estimates.csv")
TESTS = pd.read_csv(OUT / "source_data/Spatial_HAC_contrasts.csv")
GROUPS = GROUPS.loc[(GROUPS.bandwidth_km == 1000) & GROUPS.estimand.eq("mean_absolute_component_DR_pp")]
TESTS = TESTS.loc[(TESTS.bandwidth_km == 1000) & TESTS.estimand.eq("mean_absolute_component_DR_pp")].reset_index(drop=True)
COLOURS = ["#287DB1", "#4D9855", "#666666"]
XLABELS = ["0–5.07", "5.07–10.41", "10.41–16.87", "16.87–26.49", "26.49–100"]
YLABELS = ["0–50", "50–100", "100–200", "200–500", "500–10,000"]
mpl.rcParams.update({"font.family": "Arial", "font.size": 6.8, "axes.labelsize": 6.8,
    "axes.linewidth": .55, "xtick.major.width": .5, "ytick.major.width": .5,
    "xtick.major.size": 2, "ytick.major.size": 2, "svg.fonttype": "none", "pdf.fonttype": 42,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white"})

# Figure 2 uses these exact seven stops and separate signed log1p display sampling.
FIG2_PALETTE = LinearSegmentedColormap.from_list("Figure2_original_palette", [
    (0, "#173E72"), (.23, "#7794B5"), (.43, "#D9DED2"), (.5, "#FFF5C9"),
    (.67, "#F1D1B7"), (.83, "#D99C9C"), (1, "#BE6380")], N=4096)


def figure2_colours(dr):
    values = np.clip(np.asarray(dr, dtype=float), -30, 10)
    endpoint = np.where(values < 0, 30., 10.)
    fraction = np.log1p(49*np.abs(values)/endpoint)/np.log(50)
    position = np.where(values < 0, .5-.5*fraction, .5+.5*fraction)
    return FIG2_PALETTE(position)


DR_CMAP = ListedColormap(figure2_colours(np.linspace(-30, 10, 32769)), name="Figure2_DR_transfer")
DR_NORM = Normalize(-30, 10)
FIGURES = []


def axes_mm(fig, width, height, x, y, w, h):
    return fig.add_axes([x/width, 1-(y+h)/height, w/width, h/height])


def label(fig, width, height, x, y, text, size=7.4, bold=False, **kwargs):
    return fig.text(x/width, 1-y/height, text, fontsize=size, weight="bold" if bold else "normal", va="top", **kwargs)


def matrix(column):
    return HEAT.pivot(index="relief_bin", columns="density_bin", values=column).reindex(index=range(1, 6), columns=range(1, 6)).to_numpy(float)


def ink(rgba):
    return "white" if np.dot(np.array(rgba[:3]), [.2126, .7152, .0722]) < .50 else "#18212A"


def heat_panel(fig, w, h, x, y, panel, title, values, display, cmap, norm, ctitle, ticks):
    label(fig, w, h, x-6, y-13, panel, 9, True)
    label(fig, w, h, x, y-13, title, 7.5, True)
    ax = axes_mm(fig, w, h, x, y, 67, 34)
    mesh = ax.pcolormesh(np.arange(6)-.5, np.arange(6)-.5, np.ma.masked_invalid(values),
                         cmap=cmap, norm=norm, edgecolors="white", linewidth=.55)
    ax.set(xlim=(-.5, 4.5), ylim=(-.5, 4.5), xticks=range(5), yticks=range(5),
           xticklabels=XLABELS, yticklabels=YLABELS,
           xlabel="Building density (%)", ylabel="Terrain relief (m)")
    ax.tick_params(axis="x", labelrotation=31, labelsize=6.2, pad=1.5)
    ax.tick_params(axis="y", labelsize=6.2, pad=1.5)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.spines[["top", "right"]].set_visible(False)
    counts = matrix("n")
    for row in range(5):
        for col in range(5):
            value = values[row, col]
            if not np.isfinite(value):
                text = "No\ndata"
                colour = "#737D84"
            else:
                text = f"{display[row, col]:+.1f}" if panel == "a" else f"{display[row, col]:.1f}"
                if counts[row, col] < 30:
                    text += "†"
                colour = ink(cmap(norm(value)))
            ax.text(col, row, text, ha="center", va="center", fontsize=6.7, color=colour)
    cax = axes_mm(fig, w, h, x, y-7, 67, 1.65)
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=ticks)
    cb.ax.tick_params(labelsize=5.8, pad=1, length=1.6)
    cb.outline.set_linewidth(.4)
    # The title is above the bar and below the panel title.
    cb.ax.set_title(ctitle, fontsize=5.8, pad=2)
    return ax


def n_format(n):
    return f"{n/1e6:.2f}M" if n >= 1e6 else f"{n/1e3:.0f}k"


def intensity_panel(fig, w, h, x, y, panel, title, ids, component, ticklabels, ylim, yticks, xlabel):
    label(fig, w, h, x-5.5, y-9, panel, 9, True)
    label(fig, w, h, x, y-9, title, 7.4, True)
    ax = axes_mm(fig, w, h, x, y, 43, 33)
    table = GROUPS.loc[(GROUPS.group_id.isin(ids)) & GROUPS.component.eq(component)].set_index("group_id").loc[ids]
    values = table.estimate.to_numpy()
    ci_low, ci_high = table.ci_low.to_numpy(), table.ci_high.to_numpy()
    index = ["temporal", "terrain", "interaction"].index(component)
    if component == "interaction":
        ax.add_patch(Rectangle((2.5, ylim[0]), 1, ylim[1]-ylim[0], fc="#F0F1F2", ec="none", zorder=0))
    else:
        ax.plot(range(len(ids)), values, color=COLOURS[index], lw=.85, zorder=2)
    ax.errorbar(range(len(ids)), values, yerr=[values-ci_low, ci_high-values],
                fmt="o", ms=3.6, mfc=COLOURS[index], mec="white", mew=.4,
                color=COLOURS[index], ecolor=COLOURS[index], elinewidth=.85, capsize=2, zorder=3)
    ax.set(xlim=(-.5, len(ids)-.5), ylim=ylim, xticks=range(len(ids)), xticklabels=ticklabels,
           yticks=yticks, xlabel=xlabel, ylabel="Mean |component DR| (pp)")
    ax.tick_params(axis="both", labelsize=5.9, pad=1.7)
    if component != "interaction":
        ax.tick_params(axis="x", labelrotation=40)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
    else:
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.spines[["top", "right"]].set_visible(False)
    for i, row in enumerate(table.itertuples()):
        ax.text(i, .98, n_format(row.n), transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=5.3, color="#68747E")
    return ax


def p_label(value):
    return "<0.001" if value < .001 else f"{value:.3f}"


def forest_panel(fig, w, h, x, y, panel, title, indices, axis_x, axis_w, xlim, ticks, labels):
    label(fig, w, h, x-5.5, y-10, panel, 9, True)
    label(fig, w, h, x, y-10, title, 7.3, True)
    ax = axes_mm(fig, w, h, axis_x, y, axis_w, 23)
    ax.axvline(0, color="#75808A", lw=.6, ls=(0, (3, 2)), zorder=0)
    table = TESTS.iloc[indices]
    positions = np.arange(len(table))[::-1]
    for position, row in zip(positions, table.itertuples()):
        colour = COLOURS[["temporal", "terrain", "interaction"].index(row.component)]
        solid = row.p_holm < .05
        ax.errorbar(row.effect, position, xerr=[[row.effect-row.ci_low], [row.ci_high-row.effect]],
                    fmt="o", ms=3.8, color=colour, ecolor=colour, capsize=2,
                    mfc=colour if solid else "white", mec=colour, mew=.75, elinewidth=.9)
        ax.text(1.05, position, p_label(row.p_holm)+( " ns" if not solid else ""),
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.3,
                color="#202B33")
    ax.set(xlim=xlim, ylim=(-.6, len(table)-.4), xticks=ticks,
           yticks=positions, yticklabels=labels, xlabel="Intensity difference (pp)")
    ax.tick_params(axis="both", labelsize=6.1, pad=1.6)
    ax.tick_params(axis="y", length=0)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.text(1.05, 1.04, "P (Holm)", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.1)
    return ax


def validation_rows(fig, w, h, top=173, forest_top=245):
    intensity_panel(fig, w, h, 16, top, "e", "Temporal mismatch", list(range(25, 30)), "temporal", XLABELS,
                    (0, 25), [0, 10, 20], "Building density (%)")
    intensity_panel(fig, w, h, 76, top, "f", "Terrain omission", list(range(30, 35)), "terrain", YLABELS,
                    (0, 7), [0, 2, 4, 6], "Terrain relief (m)")
    intensity_panel(fig, w, h, 136, top, "g", "Interaction", list(range(35, 39)), "interaction",
                    ["Low D\nFlat", "High D\nFlat", "Low D\nRugged", "High D\nRugged"],
                    (0, .2), [0, .05, .10, .15, .20], "Density–relief regime")
    forest_panel(fig, w, h, 16, forest_top, "h", "Temporal and omission contrasts", [0, 1], 49, 31,
                 (-.3, 7), [0, 2, 4, 6], ["Temporal:" "\nhigh D − low D", "Omission:" "\nrugged − flat"])
    forest_panel(fig, w, h, 107, forest_top, "i", "Interaction contrasts", [2, 3, 4], 139, 27,
                 (-.015, .18), [0, .05, .10, .15], ["Both − low D / flat", "Both − high D / flat", "Both − low D / rugged"])


def export(fig, stem):
    for extension in ["png", "svg", "pdf", "tiff"]:
        kwargs = {"dpi": 400}
        if extension == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(OUT / "artwork" / f"{stem}.{extension}", **kwargs)
    fig.savefig(OUT / "previews" / f"{stem}.png", dpi=230)
    # Text bounding boxes are recorded for auditing crop and font sizes.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    for obj in fig.findobj(mpl.text.Text):
        if obj.get_visible() and obj.get_text().strip():
            bounds = obj.get_window_extent(renderer)
            if bounds.x0 < -1 or bounds.y0 < -1 or bounds.x1 > fig.bbox.width+1 or bounds.y1 > fig.bbox.height+1:
                outside.append(obj.get_text())
    FIGURES.append(dict(stem=stem, width_mm=float(fig.get_size_inches()[0]*25.4), height_mm=float(fig.get_size_inches()[1]*25.4), outside_text=outside))
    plt.close(fig)


def full_figure():
    w, h = 183, 295
    fig = plt.figure(figsize=(w/25.4, h/25.4))
    label(fig, w, h, 10, 5, "Mechanism contributions across density and relief", 10, True)
    label(fig, w, h, 10, 11, "National 1 km samples (n = 1,868,615): composition and exploratory spatial tests", 6.5, color="#53606A")
    specifications = [
        (19, 34, "a", "Signed mean DR", "mean_total_DR_percent", DR_CMAP, DR_NORM, "DR (%) · Figure 2 colours", [-30, -20, -10, 0, 10]),
        (110, 34, "b", "Temporal mismatch share", "temporal_contribution_percent", mpl.colormaps["Blues"], Normalize(0, 100), "Share (%)", [0, 50, 100]),
        (19, 106, "c", "Terrain omission share", "terrain_contribution_percent", mpl.colormaps["Greens"], Normalize(0, 100), "Share (%)", [0, 50, 100]),
        (110, 106, "d", "Interaction share", "interaction_contribution_percent", mpl.colormaps["Greys"], Normalize(0, 15), "Share (%); 0–15 scale", [0, 5, 10, 15]),
    ]
    for x, y, panel, title, column, cmap, norm, ctitle, ticks in specifications:
        values = matrix(column)
        display = values if panel == "a" else matrix(column.replace("contribution_percent", "display_percent"))
        heat_panel(fig, w, h, x, y, panel, title, values, display, cmap, norm, ctitle, ticks)
    label(fig, w, h, 10, 158, "a: mean DR. b–d: relative shares. e–g: absolute intensity; points and whiskers show means and spatial 95% CIs.", 6.1, color="#53606A")
    validation_rows(fig, w, h)
    label(fig, w, h, 10, 227, "High D: density ≥5.0736%; rugged: relief ≥50 m. Numbers above e–g are sample counts (k = 1,000; M = 1,000,000).", 5.9, color="#53606A")
    label(fig, w, h, 10, 283, "Spatial HAC: 1,000 km bandwidth; two-sided tests; Holm correction across five contrasts. Open point: not significant.", 5.8)
    label(fig, w, h, 10, 288, "† n < 30; empty group: n = 0. These exploratory spatial associations do not establish causality.", 5.8, color="#53606A")
    export(fig, "Mechanism_relationships_with_spatial_tests")


def statistics_detail():
    w, h = 183, 150
    fig = plt.figure(figsize=(w/25.4, h/25.4))
    label(fig, w, h, 10, 5, "Absolute mechanism intensity and spatially robust contrasts", 10, True)
    label(fig, w, h, 10, 12, "Mean absolute native-cell DR components (percentage points); spatial HAC 95% intervals", 6.7, color="#53606A")
    validation_rows(fig, w, h, top=30, forest_top=105)
    label(fig, w, h, 10, 83, "High D ≥5.0736%; rugged ≥50 m. Interaction in both conditions exceeds flat groups; its contrast with low-D rugged is uncertain.", 6.0)
    label(fig, w, h, 10, 140, "1,000 km spatial bandwidth; t reference df = 19; Holm-corrected two-sided P-values. Open point: P ≥0.05.", 6.0)
    label(fig, w, h, 10, 145, "Exploratory associations; 500–1,500 km covariance sensitivity and 50–1,000 km block-bootstrap sensitivity are archived.", 6.0, color="#53606A")
    export(fig, "Spatial_tests_detail")


def secondary_share_detail():
    table = pd.read_csv(OUT / "source_data/Spatial_HAC_contrasts.csv")
    table = table.loc[(table.bandwidth_km == 1000) & table.estimand.str.startswith("normalized")].iloc[2:].reset_index(drop=True)
    estimates = pd.read_csv(OUT / "source_data/Spatial_HAC_group_estimates.csv")
    estimates = estimates.loc[(estimates.bandwidth_km == 1000) & estimates.estimand.str.startswith("normalized") & estimates.component.eq("interaction") & estimates.group_id.between(35, 38)].sort_values("group_id")
    fig, ax = plt.subplots(figsize=(180/25.4, 84/25.4))
    fig.subplots_adjust(left=.23, right=.78, bottom=.23, top=.78)
    fig.suptitle("Interaction share: a different conclusion from absolute intensity", fontsize=10, y=.96, weight="bold")
    for i, row in enumerate(table.itertuples()):
        pos = 2-i
        ax.errorbar(row.effect, pos, xerr=[[row.effect-row.ci_low], [row.ci_high-row.effect]], fmt="o",
                    color="#666666", mfc="#666666" if row.p_holm < .05 else "white", ms=4, capsize=3)
        value = p_label(row.p_holm)
        ptext = f"P {value}" if value.startswith("<") else f"P = {value}"
        ax.text(1.04, pos, ptext, transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    ax.axvline(0, color="#87919A", lw=.7, ls="--")
    ax.set(ylim=(-.5, 2.5), xlim=(-5, 5), yticks=[2, 1, 0],
           yticklabels=["Both − low D / flat", "Both − high D / flat", "Both − low D / rugged"],
           xlabel="Difference in normalized interaction share (percentage points)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    regime_labels = ["Low D / flat", "High D / flat", "Low D / rugged", "Both"]
    text = "; ".join(f"{name}: {row.estimate:.2f}%" for name, row in zip(regime_labels, estimates.itertuples()))
    fig.text(.04, .06, text, fontsize=6.5)
    export(fig, "Secondary_interaction_share_tests")


if __name__ == "__main__":
    full_figure()
    statistics_detail()
    secondary_share_detail()
    probes = np.array([-30., -20., -10., -1., 0., 1., 10.])
    audit = dict(figures=FIGURES, dr_range_percent=[-30, 10], zero_colour=mpl.colors.to_hex(figure2_colours(0)),
        dr_colours_source="Existing Figure 2 palette and signed log1p display transfer, strength 49",
        matched_probe_colours=[dict(DR_percent=float(v), colour=mpl.colors.to_hex(figure2_colours(v))) for v in probes],
        data_recomputed_from_native_samples=True, primary_covariance_bandwidth_km=1000,
        primary_adjustment="Holm across five planned exploratory intensity contrasts")
    (OUT / "qa/figure_export_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
