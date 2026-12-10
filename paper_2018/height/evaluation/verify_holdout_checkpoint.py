"""Check the original PyTorch checkpoint against its original run manifest and loss history."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    weight = args.run / "checkpoints/best_validation.tar"
    scalar = np.core.multiarray.scalar
    globals_for_numpy_scalars = [(scalar, "numpy.core.multiarray.scalar"),
                                 np.dtype, type(np.dtype(np.float64)), type(np.dtype(np.float32))]
    with torch.serialization.safe_globals(globals_for_numpy_scalars):
        state = torch.load(weight, map_location="cpu", weights_only=True)
    manifest = json.loads((args.run/"split_manifest.json").read_text())
    with (args.run/"training_history.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))
    best = min(history, key=lambda r: float(r["val_loss"]))
    assert manifest["heldout_cities"] == state["heldout_cities"]
    assert len(history) == manifest["epochs"] == 100
    assert state["epoch"] == int(best["epoch"])
    loss = float(state["eval_loss"])
    assert math.isclose(loss, float(best["val_loss"])) and math.isclose(loss, manifest["best_validation_loss"])
    name, shape = next((n, list(v.shape)) for n,v in state["state_dict"].items() if v.ndim == 4)
    assert shape[1] == 4
    sha = hashlib.sha256()
    with weight.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            sha.update(chunk)
    report = dict(sha256=sha.hexdigest(), size_bytes=weight.stat().st_size, best_epoch=state["epoch"],
                  validation_loss=loss, state_dict_entries=len(state["state_dict"]),
                  first_convolution_name=name, first_convolution_shape=shape,
                  heldout_cities_match_original_split=True, weights_only=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
