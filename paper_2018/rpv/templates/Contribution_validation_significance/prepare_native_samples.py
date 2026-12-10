"""Reproduce the existing national mask and archive original-grid analysis samples."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from pyproj import Transformer

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
for name in ["source_data", "qa", "artwork", "previews"]:
    (OUT / name).mkdir(exist_ok=True)
MANIFEST = ROOT / "National_mechanism_maps_heatmaps_20261119/source_data/input_manifest.json"
INPUTS = json.loads(MANIFEST.read_text(encoding="utf-8"))
PATHS = {item["role"]: Path(item["path"]) for item in INPUTS}
EDGES = ROOT / "national_density_relief_groups/data"
DENSITY_EDGES = pd.read_csv(EDGES / "density_density_bin_edges.csv").bin_edge_fraction.to_numpy()
RELIEF_EDGES = pd.read_csv(EDGES / "terrain_terrain_bin_edges.csv").bin_edge.to_numpy()
OLD = pd.read_csv(ROOT / "National_mechanism_abs_normalized_20261119/source_data/Joint_density_relief_contributions.csv")
OLD.to_csv(OUT / "source_data/Joint_density_relief_contributions.csv", index=False, encoding="utf-8-sig")
sources = {key: rasterio.open(path) for key, path in PATHS.items()}
reference = sources["dynamic"]
for key, source in sources.items():
    assert source.shape == reference.shape and source.crs == reference.crs and source.transform == reference.transform, key

parts = {key: [] for key in ["row", "col", "density", "relief", "density_bin", "relief_bin", "signed_component_DR"]}
terrain_zero_count = 0
for start in range(0, reference.height, 256):
    window = Window(0, start, reference.width, min(256, reference.height-start))
    raw = {key: source.read(1, window=window) for key, source in sources.items()}
    static = raw["static"].astype(float)
    dynamic = raw["dynamic"].astype(float)
    temporal = -raw["temporal"].astype(float)
    terrain = raw["terrain"].astype(float)
    interaction = static-dynamic-temporal-terrain
    valid = (raw["country_roof"] > 0) & np.isfinite(raw["density"]) & (raw["density"] > 0)
    valid &= np.isfinite(static) & (static >= 0) & np.isfinite(dynamic) & (dynamic > 0)
    valid &= np.isfinite(temporal) & np.isfinite(terrain) & np.isfinite(interaction) & (terrain >= 0)
    valid &= np.isfinite(raw["relief"]) & (raw["relief"] >= 0) & (raw["relief"] <= RELIEF_EDGES[-1])
    rows, cols = np.nonzero(valid)
    if not len(rows):
        continue
    density = np.clip(raw["density"][valid]*np.float32(1e6)/np.float32(1e6), 0, 1)
    relief = raw["relief"][valid]
    di = np.searchsorted(DENSITY_EDGES[1:-1].astype("float32"), density, side="right").astype("uint8")
    ri = np.searchsorted(RELIEF_EDGES[1:-1], relief, side="right").astype("uint8")
    components = np.column_stack([100*temporal[valid]/dynamic[valid], 100*terrain[valid]/dynamic[valid], 100*interaction[valid]/dynamic[valid]])
    parts["row"].append((rows+start).astype("int32"))
    parts["col"].append(cols.astype("int32"))
    parts["density"].append(density.astype("float32"))
    parts["relief"].append(relief.astype("float32"))
    parts["density_bin"].append(di)
    parts["relief_bin"].append(ri)
    parts["signed_component_DR"].append(components)
    terrain_zero_count += int(np.count_nonzero(terrain[valid] == 0))

samples = {key: np.concatenate(values, axis=0) for key, values in parts.items()}
transform = reference.transform
longitude = transform.c+(samples["col"]+.5)*transform.a
latitude = transform.f+(samples["row"]+.5)*transform.e
projector = Transformer.from_crs(4326, "+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +datum=WGS84 +units=m +no_defs", always_xy=True)
samples["x_m"], samples["y_m"] = projector.transform(longitude, latitude)
for source in sources.values():
    source.close()

joint_id = samples["relief_bin"].astype(int)*5+samples["density_bin"]
n = np.bincount(joint_id, minlength=25)
sums = np.column_stack([np.bincount(joint_id, weights=samples["signed_component_DR"][:,k], minlength=25) for k in range(3)])
means = np.divide(sums, n[:, None], out=np.full((25, 3), np.nan), where=n[:, None] > 0)
old_means = OLD[[f"mean_{key}_DR_percent" for key in ["temporal", "terrain", "interaction"]]].to_numpy()
share = 100*np.abs(means)/np.sum(np.abs(means), axis=1)[:, None]
old_share = OLD[[f"{key}_contribution_percent" for key in ["temporal", "terrain", "interaction"]]].to_numpy()
assert int(n.sum()) == 1868615
assert np.array_equal(n, OLD.n.to_numpy())
assert np.allclose(means, old_means, atol=1e-10, rtol=0, equal_nan=True)
assert np.allclose(share, old_share, atol=1e-8, rtol=0, equal_nan=True)
np.savez_compressed(OUT / "source_data/native_samples.npz", **samples)

diagnostics = []
for k, key in enumerate(["temporal", "terrain", "interaction"]):
    signed = samples["signed_component_DR"][:, k]
    intensity = np.abs(signed)
    cutoff = np.quantile(intensity, .99)
    diagnostics.append({
        "component": key,
        **{f"signed_q{p:g}": float(np.percentile(signed, p)) for p in [0, 1, 25, 50, 75, 99, 100]},
        **{f"absolute_q{p:g}": float(np.percentile(intensity, p)) for p in [0, 1, 25, 50, 75, 99, 99.9, 100]},
        "absolute_mean": float(intensity.mean()),
        "upper_one_percent_share_of_absolute_sum": float(intensity[intensity >= cutoff].sum()/intensity.sum()),
    })
pd.DataFrame(diagnostics).to_csv(OUT / "source_data/Native_distribution_diagnostics.csv", index=False)
provenance = {
    "sample_n": int(n.sum()), "zero_terrain_loss_included_n": terrain_zero_count,
    "native_grid_shape": list(reference.shape), "native_transform": list(transform)[:6],
    "joint_counts_match": True,
    "maximum_signed_component_mean_difference_pp": float(np.nanmax(np.abs(means-old_means))),
    "maximum_share_difference_pp": float(np.nanmax(np.abs(share-old_share))),
    "density_edges_fraction": DENSITY_EDGES.tolist(), "relief_edges_m": RELIEF_EDGES.tolist(),
    "density_split_percent": float(DENSITY_EDGES[1]*100), "relief_split_m": float(RELIEF_EDGES[1]),
    "block_projection": projector.target_crs.to_string(), "no_GUB_filter": True,
    "outlier_exclusion": "None", "intensity_definition": "mean(abs(100 * signed component numerator / dynamic_full))",
    "source_inputs": [{"role": key, "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for key, path in PATHS.items()],
}
(OUT / "qa/native_reproduction.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({key: value for key, value in provenance.items() if key != "source_inputs"}, indent=2, ensure_ascii=False))
print(pd.DataFrame(diagnostics)[["component", "absolute_mean", "absolute_q99", "absolute_q100", "upper_one_percent_share_of_absolute_sum"]].to_string(index=False))
