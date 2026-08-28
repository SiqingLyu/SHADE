"""CPU/GPU inference for the self-contained SEASONet reviewer demo."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

for _candidate in [Path(sys.prefix) / "Library" / "share" / "gdal", Path(sys.prefix) / "share" / "gdal"]:
    if (_candidate / "gdalvrt.xsd").exists():
        os.environ.setdefault("GDAL_DATA", str(_candidate))
        break
import rasterio
import torch

from model import SEASON_UNET


EXPECTED_CHANNELS = 4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preprocess(array: np.ndarray) -> np.ndarray:
    """Reproduce ImageProcessor.Images(...).normalize(method='mean_std')."""
    array = np.nan_to_num(array.astype(np.float32, copy=True))
    array[(array >= 10000) | (array <= -10000)] = 0.0
    array[array == 255] = 0.0
    mean = float(array.mean())
    std = float(array.std(ddof=1))
    return (array - mean) / (std + 1e-6)


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[SEASON_UNET, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["state_dict"]
    checkpoint_channels = int(state_dict["body.uencoder1.layer0.conv1.weight"].shape[1])
    if checkpoint_channels != EXPECTED_CHANNELS:
        raise ValueError(
            f"Checkpoint expects {checkpoint_channels} channels; this release expects "
            f"{EXPECTED_CHANNELS}."
        )
    model = SEASON_UNET(in_channels=checkpoint_channels).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, checkpoint


def write_geotiff(path: Path, data: np.ndarray, profile: dict, dtype: str) -> None:
    output_profile = profile.copy()
    output_profile.update(count=1, dtype=dtype, nodata=None, compress="deflate")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **output_profile) as dst:
        dst.write(data.astype(dtype, copy=False), 1)


def run(input_path: Path, checkpoint_path: Path, output_dir: Path, device_name: str) -> dict:
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    with rasterio.open(input_path) as src:
        image = src.read()
        profile = src.profile
    if image.shape[0] != EXPECTED_CHANNELS:
        raise ValueError(
            f"Input has {image.shape[0]} bands, but the supplied checkpoint requires "
            f"{EXPECTED_CHANNELS}."
        )
    if image.shape[1] % 32 or image.shape[2] % 32:
        raise ValueError("Input height and width must each be divisible by 32.")

    normalized = preprocess(image)
    tensor = torch.from_numpy(normalized[None]).to(device)
    model, checkpoint = load_model(checkpoint_path, device)
    with torch.inference_mode():
        raw = model(tensor).squeeze(0).squeeze(0).cpu().numpy()

    rounded = np.clip(np.rint(raw), 0, 255).astype(np.uint8)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "demo_output_raw.tif"
    rounded_path = output_dir / "demo_output_rounded.tif"
    write_geotiff(raw_path, raw, profile, "float32")
    write_geotiff(rounded_path, rounded, profile, "uint8")

    summary = {
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "device": str(device),
        "input_file": input_path.name,
        "input_sha256": sha256(input_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "input_shape_chw": list(image.shape),
        "raw_output_shape": list(raw.shape),
        "raw_min": float(raw.min()),
        "raw_max": float(raw.max()),
        "raw_mean": float(raw.mean()),
        "raw_std": float(raw.std()),
        "rounded_unique_values": [int(value) for value in np.unique(rounded)],
        "raw_output_sha256": sha256(raw_path),
        "rounded_output_sha256": sha256(rounded_path),
        "torch_version": torch.__version__,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "data" / "demo_input_4band.tif")
    parser.add_argument(
        "--checkpoint", type=Path, default=root / "weights" / "Best_finetune_65.tar"
    )
    parser.add_argument("--output-dir", type=Path, default=root / "output")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.input, args.checkpoint, args.output_dir, args.device)
