"""Recompute the two held-out-city accuracy estimates from the original aligned TIFFs.

Run with --help for the four required paths. Outputs are per-city and pooled metrics.
"""
import argparse
import csv
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window


PRODUCTS = ("Ours", "3DGloBFP", "CMAB", "CNBH", "GABLE")


def sums(y, p):
    y, p = y.astype("float64"), p.astype("float64")
    e = p - y
    return np.array([y.size, y.sum(), p.sum(), (y*y).sum(), (p*p).sum(),
                     (y*p).sum(), (e*e).sum(), np.abs(e).sum(), e.sum()])


def metrics(values):
    n, sy, sp, sy2, sp2, syp, sse, sae, se = values
    vy, vp = sy2-sy*sy/n, sp2-sp*sp/n
    return [int(n), np.sqrt(sse/n), sae/n, se/n,
            (syp-sy*sp/n)/np.sqrt(vy*vp) if vy*vp > 0 else "",
            1-sse/vy if vy > 0 else ""]


def run_city(args, city):
    paths = {"truth": args.labels / f"{city}.tif",
             "Ours": args.predictions / f"{city}_floor_raw.tif"}
    for product in PRODUCTS[1:]:
        paths[product] = args.aligned / f"{city}_{product}_height_aligned_to_truth.tif"
    total = defaultdict(lambda: np.zeros(9))
    with ExitStack() as stack:
        datasets = {key: stack.enter_context(rasterio.open(path)) for key, path in paths.items()}
        ref = datasets["truth"]
        if not ref.crs or any((d.crs, d.transform, d.shape) != (ref.crs, ref.transform, ref.shape)
                              for d in datasets.values()):
            raise ValueError(f"{city}: reference grid mismatch")
        for row in range(0, ref.height, 256):
            window = Window(0, row, ref.width, min(256, ref.height-row))
            # Direct evaluation includes finite zero predictions on positive reference buildings.
            y = ref.read(1, window=window, out_dtype="float32")
            p = datasets["Ours"].read(1, window=window, out_dtype="float32")
            keep = np.isfinite(p) & (y > 0) & (y < 255)
            if not keep.any():
                continue
            total["all_reference", "Ours"] += sums(y[keep].astype("float64")*3,
                                                   p[keep].astype("float64")*3)
            # The cross-product protocol applies the original SI validity rule in metres.
            arrays = {key: ds.read(1, window=window, out_dtype="float32", masked=True).filled(np.nan)
                      for key, ds in datasets.items()}
            arrays["truth"] *= 3
            arrays["Ours"] *= 3
            common = np.logical_and.reduce([(a > 0) & (a < 255) for a in arrays.values()])
            for key in PRODUCTS:
                total["five_products", key] += sums(arrays["truth"][common], arrays[key][common])
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "labels", "aligned", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    cities = sorted(p.name.removesuffix("_floor_raw.tif")
                    for p in args.predictions.glob("*_floor_raw.tif"))
    if len(cities) != 20:
        raise ValueError(f"Expected 20 continuous prediction rasters, found {len(cities)}")
    pooled = defaultdict(lambda: np.zeros(9))
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["City", "Sample", "Product", "n", "RMSE_m", "MAE_m", "Bias_m",
                         "Pearson_r", "Predictive_R2"])
        for city in cities:
            for key, values in run_city(args, city).items():
                if key[0] == "five_products" and values[0] < 30:
                    continue
                pooled[key] += values
                writer.writerow([city, *key, *metrics(values)])
        for key, values in pooled.items():
            writer.writerow(["All", *key, *metrics(values)])


if __name__ == "__main__":
    main()
