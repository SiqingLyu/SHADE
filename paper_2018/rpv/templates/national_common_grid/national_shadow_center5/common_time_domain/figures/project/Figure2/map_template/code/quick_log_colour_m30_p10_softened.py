"""Preserve the original DR range and geometry; change only colour sampling."""
from common import *
from draw_map_editable import continuous_colours, map_frame, colourbar
from ppt_annotations import annotations

# Figure contract: improve national DR separation near zero, using unchanged
# source values, original map layout, editable text and the same endpoint palette.
LO, HI, STRENGTH = -30, 10, 49.0
linear_palette = continuous_colours(LO, HI, gamma=1.0)

def colours(values):
    values = np.clip(np.asarray(values, dtype=float), LO, HI)
    endpoint = np.where(values < 0, -LO, HI)
    fraction = np.log1p(STRENGTH * np.abs(values) / endpoint) / np.log1p(STRENGTH)
    # This temporary coordinate changes display colours only, never source DR.
    sampled = np.where(values < 0, -endpoint * fraction, endpoint * fraction)
    return linear_palette(sampled)

q = SLOTS['a']
w, h = q['width_mm'], q['height_mm']
lx, ty, fw, fh = 43/1750*w, 61/2475*h, 1684/1750*w, 2352/2475*h
origin_x, origin_y, aw, ah = 96, 6.5, 94.5, 137.5
slot = dict(x_mm=origin_x, y_mm=origin_y, width_mm=aw, height_mm=ah, crop={})
fig = plt.figure(figsize=(aw/25.4, ah/25.4), dpi=240)
map_frame(fig, q['x_mm']+lx-origin_x, q['y_mm']+ty-origin_y,
          fw, fh, colours, coordinates=True)
bar = colourbar(fig, colours, 106.50038888888889-origin_x,
                132.93908333333334-origin_y, 80.92747222222222,
                1.9657777777777778, lo=LO, hi=HI)
annotations(fig, origin_x, origin_y)

# Keep the colourbar axis linear in physical DR units; its colours carry the
# identical continuous nonlinear transfer used for the map (no discontinuity).
assert bar.get_xlim() == (LO, HI)
assert np.allclose(colours([LO, 0, HI]), linear_palette([LO, 0, HI]))
samples = np.linspace(LO, HI, 10001)
endpoints = np.where(samples < 0, -LO, HI)
fraction = np.log1p(STRENGTH*np.abs(samples)/endpoints)/np.log1p(STRENGTH)
coordinates = np.where(samples < 0, .5-.5*fraction, .5+.5*fraction)
assert np.all(np.diff(coordinates) > 0)
name = 'Figure2a_DR_m30_p10_log_colour_softened'
check_export(fig, None, name, slot=slot, transparent=True)
(ROOT/'build'/f'{name}_provenance.json').write_text(json.dumps(dict(
    vmin_pct=LO, vmax_pct=HI, stretch='separate signed log1p', strength=STRENGTH,
    formula='t=log1p(49*abs(DR)/side_endpoint)/log(50); colour_position=0.5+sign(DR)*0.5*t',
    colourbar_axis='linear DR percentages, nonlinear colour sampling',
    palette_and_endpoint_colours_unchanged=True, layout_unchanged=True,
    source_values_unchanged=True, same_transfer_for_map_and_colourbar=True,
    continuity_and_monotonicity_verified=True), indent=2), encoding='utf-8')
print(OUT/f'{name}.svg')
