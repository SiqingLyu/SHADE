"""Evaluate 41-city-model predictions for the 20 held-out cities.

The script compares both continuous (``*_floor_raw.tif``) and rounded
(``*.tif``) predictions with the best-matching label directory.  It requires
only NumPy and tifffile; GDAL/rasterio are not used.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile


HOLDOUT_CITIES = (
    "Beijing", "Changchun", "Changsha", "Chengdu", "Fuzhou", "Guiyang",
    "Haikou", "Hangzhou", "Hefei", "Jinan", "Kunming", "Lanzhou",
    "Nanjing", "Ningbo", "Shanghai", "Shenyang", "Suzhou", "Wuhan",
    "Xiamen", "Zhuhai",
)
GEO_TAGS = (33550, 33922, 34264, 34735, 34736, 34737)


def parse_args() -> argparse.Namespace:
    base = Path(".")
    parser = argparse.ArgumentParser(description="Compare held-out city floor predictions with labels.")
    parser.add_argument("--prediction-dir", type=Path, default=base / "test_predictions_floor")
    parser.add_argument("--label-dir", type=Path, default=None,
                        help="Optional explicit label directory. If omitted, choose the best spatial match.")
    parser.add_argument("--label-candidates", type=Path, nargs="*", default=[
        base / "Label_bk0_nodata0_wgs84", base / "Label_bk0_nodata0",
    ])
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Default: <prediction-dir>/heldout20_comparison")
    return parser.parse_args()


def tiff_signature(path: Path) -> tuple[tuple[int, int], tuple[object | None, ...]]:
    """Return raster size and GeoTIFF tag values without loading raster pixels."""
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        tags = page.tags
        return (page.imagelength, page.imagewidth), tuple(
            tags[code].value if code in tags else None for code in GEO_TAGS
        )


def choose_label_dir(prediction_dir: Path, candidates: list[Path]) -> Path:
    """Select the candidate with the most matching image sizes/georeference tags."""
    raw_predictions = [prediction_dir / f"{city}_floor_raw.tif" for city in HOLDOUT_CITIES]
    available = [path for path in raw_predictions if path.exists()]
    if not available:
        raise FileNotFoundError(f"No '*_floor_raw.tif' files found in {prediction_dir}")
    scores: dict[Path, int] = {}
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        score = 0
        for prediction in available:
            city = prediction.name.removesuffix("_floor_raw.tif")
            label = candidate / f"{city}.tif"
            if not label.exists():
                continue
            pred_shape, pred_geo = tiff_signature(prediction)
            label_shape, label_geo = tiff_signature(label)
            if pred_shape == label_shape:
                score += 10
            score += sum(a is not None and a == b for a, b in zip(pred_geo, label_geo))
        scores[candidate] = score
    if not scores:
        raise FileNotFoundError("None of the candidate label directories exists.")
    selected = max(scores, key=scores.get)
    print("[LABEL SCORE] " + "; ".join(f"{path}: {score}" for path, score in scores.items()))
    print(f"[LABEL SELECTED] {selected}")
    return selected


def metrics(prediction: np.ndarray, label: np.ndarray) -> dict[str, float | int]:
    valid = np.isfinite(prediction) & np.isfinite(label) & (label > 0) & (label < 255)
    count = int(valid.sum())
    if count == 0:
        raise ValueError("No valid building pixels after masking label values outside 1..254.")
    error = prediction[valid].astype(np.float64) - label[valid].astype(np.float64)
    truth = label[valid].astype(np.float64)
    sse = float(np.dot(error, error))
    sae = float(np.abs(error).sum())
    sum_y, sum_y2 = float(truth.sum()), float(np.dot(truth, truth))
    sst = sum_y2 - sum_y * sum_y / count
    return {
        "valid_pixels": count, "sse": sse, "sae": sae, "sum_error": float(error.sum()),
        "sum_y": sum_y, "sum_y2": sum_y2, "RMSE_floors": float(np.sqrt(sse / count)),
        "MAE_floors": sae / count, "Bias_floors": float(error.mean()),
        "R2": float(1 - sse / sst) if sst > 0 else float("nan"),
    }


def summary(records: list[dict[str, object]]) -> dict[str, float | int]:
    pixels = sum(int(row["valid_pixels"]) for row in records)
    sse = sum(float(row["sse"]) for row in records)
    sae = sum(float(row["sae"]) for row in records)
    bias_sum = sum(float(row["sum_error"]) for row in records)
    sum_y = sum(float(row["sum_y"]) for row in records)
    sum_y2 = sum(float(row["sum_y2"]) for row in records)
    sst = sum_y2 - sum_y * sum_y / pixels
    return {
        "cities": len(records), "valid_pixels": pixels,
        "RMSE_floors": float(np.sqrt(sse / pixels)), "MAE_floors": sae / pixels,
        "Bias_floors": bias_sum / pixels, "R2": float(1 - sse / sst) if sst > 0 else float("nan"),
        "RMSE_m": float(np.sqrt(sse / pixels) * 3), "MAE_m": sae / pixels * 3,
        "Bias_m": bias_sum / pixels * 3,
    }


def main() -> None:
    args = parse_args()
    prediction_dir = args.prediction_dir.resolve()
    label_dir = args.label_dir.resolve() if args.label_dir else choose_label_dir(prediction_dir, args.label_candidates)
    output_dir = (args.output_dir or prediction_dir / "heldout20_comparison").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    missing: list[str] = []
    for city in HOLDOUT_CITIES:
        label_path = label_dir / f"{city}.tif"
        for kind, prediction_path in (("raw", prediction_dir / f"{city}_floor_raw.tif"),
                                      ("rounded", prediction_dir / f"{city}.tif")):
            if not prediction_path.exists() or not label_path.exists():
                missing.append(f"{city} ({kind})")
                continue
            prediction, label = tifffile.imread(prediction_path), tifffile.imread(label_path)
            if prediction.shape != label.shape:
                raise ValueError(f"Shape mismatch for {city}: prediction={prediction.shape}, label={label.shape}")
            row: dict[str, object] = {"city": city, "prediction": kind, **metrics(prediction, label)}
            row["RMSE_m"] = float(row["RMSE_floors"]) * 3
            row["MAE_m"] = float(row["MAE_floors"]) * 3
            row["Bias_m"] = float(row["Bias_floors"]) * 3
            rows.append(row)
            print(f"[CITY] {city:10s} {kind:7s} RMSE={row['RMSE_floors']:.4f}, MAE={row['MAE_floors']:.4f}, R2={row['R2']:.4f}")
    if missing:
        print("[MISSING] " + ", ".join(missing))
    if not rows:
        raise RuntimeError("No prediction/label pairs were evaluated.")
    fieldnames = list(rows[0])
    with (output_dir / "per_city_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "prediction_dir": str(prediction_dir), "label_dir": str(label_dir), "missing_pairs": missing,
        "micro_average": {kind: summary([row for row in rows if row["prediction"] == kind])
                          for kind in ("raw", "rounded") if any(row["prediction"] == kind for row in rows)},
    }
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("[SUMMARY] " + json.dumps(report["micro_average"], ensure_ascii=False, indent=2, allow_nan=False))
    print(f"[DONE] {output_dir}")


if __name__ == "__main__":
    main()
