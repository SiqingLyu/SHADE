"""Compact orthographic four-plane heatmaps with registered marginal area profiles."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.colors import Normalize, LinearSegmentedColormap, ListedColormap
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
HEAT = pd.read_csv(OUT / "source_data/Joint_heatmap_values.csv")
PROFILES = pd.read_csv(OUT / "source_data/Marginal_mean_profiles.csv")
RINGS = pd.read_csv(OUT / "source_data/Grouping_sample_shares.csv")
W, H = 210., 225.
BASE_X = 32.
LAYER_BASES = np.array([170., 126., 82., 38.])
EX = np.array([11., -2.2])
EY = np.array([6., 5.2])
PROFILE_HEIGHT = 6.
AXLABEL_X = ["very sparse", "sparse", "normal", "dense", "very dense"]
AXLABEL_Y = ["very flat", "flat", "normal", "rugged", "very rugged"]
RING_LABELS = {
    "density": AXLABEL_X,
    "relief": AXLABEL_Y}
LAYER_NAMES = ["Signed mean DR", "Temporal mismatch", "Terrain omission", "Interaction"]
VALUE_COLUMNS = ["mean_total_DR_percent", "temporal_contribution_percent", "terrain_contribution_percent", "interaction_contribution_percent"]
PROFILE_COLUMNS = ["mean_DR_percent", "temporal_mean_share_percent", "terrain_mean_share_percent", "interaction_mean_share_percent"]
DR_PALETTE = LinearSegmentedColormap.from_list("Figure2_DR_palette", [
    (0, "#173E72"), (.23, "#7794B5"), (.43, "#D9DED2"), (.5, "#FFF5C9"),
    (.67, "#F1D1B7"), (.83, "#D99C9C"), (1, "#BE6380")], N=4096)


def dr_colours(values):
    values = np.clip(np.asarray(values, dtype=float), -30, 10)
    endpoint = np.where(values < 0, 30., 10.)
    fraction = np.log1p(49*np.abs(values)/endpoint)/np.log(50)
    position = np.where(values < 0, .5-.5*fraction, .5+.5*fraction)
    return DR_PALETTE(position)


DR_CMAP = ListedColormap(dr_colours(np.linspace(-30, 10, 32769)), name="Figure2_DR_transfer")
CMAPS = [DR_CMAP, mpl.colormaps["Blues"], mpl.colormaps["Greens"], mpl.colormaps["Greys"]]
RANGES = [(-30, 10), (0, 100), (0, 100), (0, 15)]
PROFILE_RANGES = RANGES.copy()
LINE_COLOURS = ["#4C6D8C", "#287DB1", "#438A4D", "#666666"]
mpl.rcParams.update({"font.family": "Arial", "font.size": 6.8,
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.linewidth": .5, "figure.facecolor": "white", "savefig.facecolor": "white"})


def project(x, y, layer, height=0.):
    x, y, height = np.broadcast_arrays(x, y, height)
    return np.stack([BASE_X+EX[0]*x+EY[0]*y,
                     LAYER_BASES[layer]+EX[1]*x+EY[1]*y+height], axis=-1)


def matrix(column):
    return HEAT.pivot(index="relief_bin", columns="density_bin", values=column).reindex(index=range(1, 6), columns=range(1, 6)).to_numpy(float)


def contrast_ink(colour):
    return "white" if np.dot(np.array(colour[:3]), [.2126, .7152, .0722]) < .5 else "#17222B"


def profile_point(position, height, layer, orientation):
    return project(position, 5.25, layer, height) if orientation == "density" else project(-.62, position, layer, height)


def marginal_profile(ax, layer, orientation, zorder):
    values = PROFILES.loc[PROFILES.axis.eq(orientation)].sort_values("bin")[PROFILE_COLUMNS[layer]].to_numpy()
    lo, hi = PROFILE_RANGES[layer]
    heights = PROFILE_HEIGHT*(values-lo)/(hi-lo)
    zero = PROFILE_HEIGHT*(0-lo)/(hi-lo)
    positions = np.arange(5)+.5
    baseline = profile_point(np.array([0., 5.]), zero, layer, orientation)
    ax.plot(baseline[:, 0], baseline[:, 1], color="#8F9AA3", lw=.45, zorder=zorder)
    for j in range(4):
        p1, p2 = positions[j:j+2]
        v1, v2 = values[j:j+2]
        breaks = [(p1, v1), (p2, v2)]
        if layer == 0 and v1*v2 < 0:
            p0 = p1+(p2-p1)*(-v1)/(v2-v1)
            breaks.insert(1, (p0, 0.))
        for first, last in zip(breaks[:-1], breaks[1:]):
            s, t = first[0], last[0]
            a, b = PROFILE_HEIGHT*(np.array([first[1], last[1]])-lo)/(hi-lo)
            path = np.array([profile_point(s, zero, layer, orientation),
                             profile_point(s, a, layer, orientation),
                             profile_point(t, b, layer, orientation),
                             profile_point(t, zero, layer, orientation)])
            colour = LINE_COLOURS[layer]
            if layer == 0:
                colour = "#B6546E" if first[1]+last[1] >= 0 else "#315D8B"
            ax.add_patch(Polygon(path, closed=True, fc=colour, ec="none", alpha=.24, zorder=zorder))
            line = np.array([profile_point(s, a, layer, orientation), profile_point(t, b, layer, orientation)])
            ax.plot(line[:, 0], line[:, 1], color=colour, lw=.85, zorder=zorder+1)
    points = profile_point(positions, heights, layer, orientation)
    for point, value in zip(points, values):
        colour = LINE_COLOURS[layer]
        if layer == 0:
            colour = "#B6546E" if value >= 0 else "#315D8B"
        ax.plot(point[0], point[1], "o", ms=2.1, mfc=colour, mec="white", mew=.35, zorder=zorder+2)
    for j in [0, 4]:
        point, value = points[j], values[j]
        text = f"{value:+.1f}" if layer == 0 else f"{value:.1f}"
        offset = (0, 3.0) if orientation == "density" else (-3.2, 0)
        ax.annotate(text, xy=point, xytext=offset, textcoords="offset points",
                    fontsize=5.1, color="#3B4C58", ha="center" if orientation == "density" else "right",
                    va="bottom" if orientation == "density" else "center", zorder=zorder+3)
    if orientation == "density":
        scale = profile_point(0., np.array([0., PROFILE_HEIGHT]), layer, orientation)
        ax.plot(scale[:, 0], scale[:, 1], color="#8F9AA3", lw=.45, zorder=zorder)
        for endpoint, position in zip([lo, hi], scale):
            ax.plot([position[0]-.5, position[0]], [position[1]]*2, color="#8F9AA3", lw=.45, zorder=zorder)
            ax.text(position[0]-.85, position[1], f"{endpoint:g}", fontsize=5.3,
                    ha="right", va="center", color="#60707B", zorder=zorder+2)
        title = project(2.5, 5.25, layer, 9.0)
        ax.text(*title, "Urban density mean", ha="center", va="center", fontsize=5.8,
                color="#53636E", zorder=zorder+2)
    else:
        title = project(-1.55, 2.4, layer, 3.7)
        ax.text(*title, "Relief mean", ha="center", va="center", fontsize=5.8,
                rotation=np.degrees(np.arctan2(EY[1], EY[0])),
                color="#53636E", zorder=zorder+2)


def heat_layer(ax, layer):
    zorder = 10+(3-layer)*10
    norm = Normalize(*RANGES[layer])
    values = matrix(VALUE_COLUMNS[layer])
    display = values if layer == 0 else matrix(VALUE_COLUMNS[layer].replace("contribution_percent", "display_percent"))
    counts = matrix("n")
    for row in range(5):
        for col in range(5):
            corners = project(np.array([col, col+1, col+1, col]), np.array([row, row, row+1, row+1]), layer)
            val = values[row, col]
            colour = CMAPS[layer](norm(val)) if np.isfinite(val) else "#F7F7F7"
            ax.add_patch(Polygon(corners, closed=True, fc=colour, ec="white", lw=.55, zorder=zorder))
            if not np.isfinite(val):
                ax.add_patch(Polygon(corners, closed=True, fc="none", ec="#DCE1E4", lw=0, hatch="///", zorder=zorder+.1))
            centre = project(col+.5, row+.5, layer)
            if np.isfinite(val):
                text = f"{display[row, col]:+.1f}" if layer == 0 else f"{display[row, col]:.1f}"
                if counts[row, col] < 30:
                    text += "†"
                text_colour = contrast_ink(colour)
            else:
                text, text_colour = "NA", "#7A858E"
            ax.text(*centre, text, fontsize=6.1, color=text_colour, ha="center", va="center", zorder=zorder+2)
    outline = project(np.array([0, 5, 5, 0, 0]), np.array([0, 0, 5, 5, 0]), layer)
    ax.plot(outline[:, 0], outline[:, 1], color="#87949E", lw=.5, zorder=zorder+1)
    marginal_profile(ax, layer, "density", zorder+3)
    marginal_profile(ax, layer, "relief", zorder+3)
    ax.text(12, LAYER_BASES[layer]+34.5, f"{'abcd'[layer]}  {LAYER_NAMES[layer]}",
            fontsize=8.0, weight="bold", ha="left", va="center", zorder=100)


def colourbar(fig, layer):
    centre_y = LAYER_BASES[layer]+7.5
    cax = fig.add_axes([134/W, (centre_y-8)/H, 2.7/W, 16/H])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(*RANGES[layer]), cmap=CMAPS[layer]),
                     cax=cax, extend="max" if layer == 0 and HEAT.mean_total_DR_percent.max() > 10 else "neither")
    cb.set_ticks([[-30, -10, 0, 10], [0, 50, 100], [0, 50, 100], [0, 5, 10, 15]][layer])
    cb.ax.tick_params(labelsize=5.8, length=1.6, pad=2)
    cb.outline.set_linewidth(.4)
    cax.set_title("DR (%)" if layer == 0 else "Share (%)", fontsize=6.2, pad=4)
    return cax


def grouping_ring(fig, ax, axis, centre_y, title_y, legend_y):
    rows = RINGS.loc[RINGS.axis.eq(axis)].sort_values("bin")
    cmap = mpl.colormaps["Blues" if axis == "density" else "Greens"]
    colours = cmap(np.linspace(.28, .9, 5))
    circle = fig.add_axes([(174-13)/W, (centre_y-13)/H, 26/W, 26/H])
    wedges, _ = circle.pie(rows.n, colors=colours, startangle=90, counterclock=False,
                          wedgeprops=dict(width=.31, edgecolor="white", linewidth=.65), radius=1)
    circle.text(0, 0, "1 km\nsamples", fontsize=6.4, ha="center", va="center", color="#364650")
    circle.set_aspect("equal")
    label = "e  Building density" if axis == "density" else "f  Terrain-relief range groups"
    ax.text(148, title_y, label, fontsize=7.5, weight="bold", va="center")
    ax.text(154, legend_y, "Building density (%)" if axis == "density" else "Relief (m) / Range (%)", fontsize=6.2, weight="bold", va="center")
    ax.text(199, legend_y, "Share", fontsize=6.2, weight="bold", ha="right", va="center")
    labels = RING_LABELS[axis]
    for j, (row, colour, label) in enumerate(zip(rows.itertuples(), colours, labels)):
        y = legend_y-4.5-j*(6.2 if axis == "density" else 7.1)
        ax.add_patch(Rectangle((148, y-1.05), 2.6, 2.1, fc=colour, ec="none", zorder=100))
        ax.text(153, y, label, fontsize=6.0, va="center", zorder=100)
        precision = 1
        ax.text(199, y, f"{row.sample_share_display_percent:.{precision}f}%", fontsize=6.0, va="center", ha="right", zorder=100)
        if axis == "density":
            interval = f"{row.lower:.2f}–{row.upper:.2f}%"
        else:
            interval = (f"{row.lower:g}–{row.upper:g} m / {20*j}–{20*(j+1)}%"
                        if row.bin < 5 else "≥400 m / 80–100% (incl. >500 m)")
        ax.text(153, y-2.4, interval, fontsize=5.2,
                color="#53636E", va="center", zorder=100)
    return wedges


def shared_axes(ax):
    layer = 3
    base = project(np.array([0., 5.]), -.28, layer)
    ax.plot(base[:, 0], base[:, 1], color="#778590", lw=.5, zorder=90)
    for j, label in enumerate(AXLABEL_X):
        p = project(j+.5, -.28, layer)
        ax.plot([p[0]]*2, [p[1], p[1]-.6], color="#778590", lw=.45, zorder=90)
        ax.text(p[0], p[1]-2.0, label, ha="center", va="top", rotation=-11.3, fontsize=5.65, zorder=100)
    ax.text(74.5, 15.5, "Building density", fontsize=7.1, ha="center", rotation=-11.3, va="center", zorder=100)
    side = project(5.16, np.array([0., 5.]), layer)
    ax.plot(side[:, 0], side[:, 1], color="#778590", lw=.5, zorder=90)
    for j, label in enumerate(AXLABEL_Y):
        p = project(5.16, j+.5, layer)
        ax.plot([p[0], p[0]+.65], [p[1]]*2, color="#778590", lw=.45, zorder=90)
        ax.text(p[0]+1.0, p[1], label, ha="left", va="center", fontsize=5.65, zorder=100)
    ax.text(116, 26, "Terrain-relief range group", fontsize=7.0, rotation=41, ha="center", va="center", zorder=100)


def main():
    fig = plt.figure(figsize=(W/25.4, H/25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H), aspect="equal")
    ax.axis("off")
    for x, y in [(0, 0), (0, 5), (5, 0), (5, 5)]:
        a, b = project(x, y, 0), project(x, y, 3)
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#B5C0C8", lw=.5, ls=(0, (3, 3)), zorder=0)
    for layer in [3, 2, 1, 0]:
        heat_layer(ax, layer)
        colourbar(fig, layer)
    grouping_ring(fig, ax, "density", centre_y=178, title_y=198, legend_y=163)
    grouping_ring(fig, ax, "relief", centre_y=108, title_y=128, legend_y=90)
    shared_axes(ax)
    ax.text(148, 47, "Relief reference: 0–500 m.\n>500 m pooled into very rugged.\nAll 2,260,409 grids included.\nProfiles: count-weighted means.\nAll 25 groups contain samples.\n†: n < 30 (3 groups).", fontsize=5.7,
            va="top", linespacing=1.5, color="#53636E", zorder=100)
    ax.text(12, 8, "Profiles use local linear scales matching the colourbars. Rings show sample shares. DR colours match Fig. 2.", fontsize=5.8, va="center")
    ax.text(12, 4, "Relief: 0–20–40–60–80–100% of a fixed 0–500 m range; values >500 m enter very rugged (≥400 m).", fontsize=5.8, va="center", color="#53636E")
    stem = "Four_layers_Urban_density_original_Relief_0_500m"
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    for text in fig.findobj(mpl.text.Text):
        if text.get_visible() and text.get_text().strip():
            bounds = text.get_window_extent(renderer)
            if bounds.x0 < -1 or bounds.y0 < -1 or bounds.x1 > fig.bbox.width+1 or bounds.y1 > fig.bbox.height+1:
                outside.append(text.get_text())
    for extension in ["png", "svg", "pdf", "tiff"]:
        kwargs = dict(dpi=600)
        if extension == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(OUT / "artwork" / f"{stem}.{extension}", **kwargs)
    fig.savefig(OUT / "previews" / f"{stem}.png", dpi=260)
    plt.close(fig)
    ET.parse(OUT / "artwork" / f"{stem}.svg")
    with Image.open(OUT / "artwork" / f"{stem}.png") as image:
        pixels = image.size
        image.verify()
    audit = dict(width_mm=W, height_mm=H, heatmap_layers=4, marginal_profiles=8, sample_group_donuts=2,
        plane_pitch_mm=44., projected_heatmap_vertical_span_mm=37.,
        empty_vertical_gap_between_heatmap_rectangles_mm=7., profile_height_mm=PROFILE_HEIGHT,
        density_projection_vector=EX.tolist(), relief_projection_vector=EY.tolist(),
        identical_heatmap_and_profile_registration=True, unified_cells=2260409,
        spherical_grouping=True, density_axis_name="Building density",
        density_group_names=AXLABEL_X, relief_group_names=AXLABEL_Y,
        relief_uses_fixed_0_500m_reference_groups=True, relief_above_500m_pooled_in_R5=True,
        heatmap_values_recomputed=True,
        dr_range_percent=[-30, 10], interaction_range_percent=[0, 15],
        profile_summary="Sample-count-weighted marginal means of each heatmap statistic",
        profile_height_scale="Linear values; each profile scale matches its colourbar",
        empty_cells_hatched=True, sparse_cells_dagger=True,
        DR_colourbar_upper_extension=bool(HEAT.mean_total_DR_percent.max() > 10), outside_text=outside,
        pixels=pixels, editable_vector_text=True)
    (OUT / "qa/figure_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()