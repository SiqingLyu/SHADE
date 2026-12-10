# -*- coding: utf-8 -*-
"""City-held-out training and test for the whole-year SEASONet U-Net.

This is a replacement workflow for ``train_61cities_forWhole.py`` when a
city-independent test is required.  It trains only on 41 cities, selects the
best checkpoint by mean validation loss, and writes georeferenced predictions
and per-city metrics for 20 held-out cities.

Run from the Unet project root on the server, for example:

python train_val_test/train_41cities_holdout20_forWhole.py \
  --config configs/Unet_61cities.yml \
  --dataset-root ./dataset \
  --output-root ./heldout_run \
  --epochs 100 --stage all
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Data.ImageProcessor import Images
from Data.empatches022 import EMPatches
from dataloaders.dataloaders import UnetDataloader_for_61cities_whole
from models import get_model
from tools import file_name_tif, read_tif


# These cities are all in the submitted 46-city comparison and were selected
# from the historical comparison set with 3DGloBFP/CMAB/CNBH/GABLE coverage.
HOLDOUT_CITIES = [
    "Beijing", "Changchun", "Changsha", "Chengdu", "Fuzhou",
    "Guiyang", "Haikou", "Hangzhou", "Hefei", "Jinan",
    "Kunming", "Lanzhou", "Nanjing", "Ningbo", "Shanghai",
    "Shenyang", "Suzhou", "Wuhan", "Xiamen", "Zhuhai",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="41-city train / 20-city held-out test")
    parser.add_argument("--config", default="configs/Unet_61cities.yml")
    parser.add_argument("--dataset-root", default=None,
                        help="Defaults to data.path in the YAML configuration.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0,
                        help="Default 0 avoids DataLoader IPC failures in the server's legacy PyTorch.")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--gpu", default=None,
                        help="Optional CUDA_VISIBLE_DEVICES value, e.g. 0.")
    parser.add_argument("--stage", choices=("train", "test", "all"), default="all")
    parser.add_argument("--checkpoint", default=None,
                        help="For --stage test; defaults to output-root/checkpoints/best_validation.tar.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def valid_city_names(dataset_root: Path) -> list[str]:
    _, names = file_name_tif(str(dataset_root / "Label_bk0_nodata0"))
    return sorted(set(names))


def city_split(dataset_root: Path) -> tuple[list[str], list[str]]:
    available = valid_city_names(dataset_root)
    missing = sorted(set(HOLDOUT_CITIES) - set(available))
    if missing:
        raise RuntimeError("Hold-out cities missing from Label_bk0_nodata0: " + ", ".join(missing))
    train_cities = sorted(set(available) - set(HOLDOUT_CITIES))
    if len(available) != 61 or len(train_cities) != 41:
        raise RuntimeError(
            f"Expected 61 available cities and 41 training cities, got "
            f"{len(available)} and {len(train_cities)}. Check dataset_root and city names."
        )
    return train_cities, list(HOLDOUT_CITIES)


def read_city_arrays(dataset_root: Path, city: str) -> tuple[np.ndarray, np.ndarray]:
    label_path = dataset_root / "Label_bk0_nodata0" / f"{city}.tif"
    image_path = dataset_root / "SSNs_UTM_confirm" / "all" / f"{city}.tif"
    if not label_path.exists() or not image_path.exists():
        raise FileNotFoundError(f"Missing label or whole-year image for {city}")
    label = np.nan_to_num(read_tif(str(label_path)))
    image = np.nan_to_num(read_tif(str(image_path)))
    if image.shape[:2] != label.shape[:2]:
        raise ValueError(f"Shape mismatch for {city}: image={image.shape}, label={label.shape}")
    return label, image


def collect_train_val_patches(dataset_root: Path, cities: list[str], patch_size: int,
                              val_fraction: float, seed: int) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], dict]:
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    emp = EMPatches()
    train_labels, train_images, val_labels, val_images = [], [], [], []
    counts: dict[str, dict[str, int]] = {}
    for city_idx, city in enumerate(cities):
        label, image = read_city_arrays(dataset_root, city)
        label_patches, _ = emp.extract_patches(label, patchsize=patch_size, overlap=0.1)
        image_patches, _ = emp.extract_patches(image, patchsize=patch_size, overlap=0.1)
        # EMPatches returns lists in the server environment; convert before
        # applying a NumPy boolean mask.
        label_patches = np.asarray(label_patches)
        image_patches = np.asarray(image_patches)
        keep = np.asarray([np.max(patch) > 0 for patch in label_patches])
        label_patches, image_patches = label_patches[keep], image_patches[keep]
        if len(label_patches) < 2:
            raise RuntimeError(f"{city} has fewer than two non-empty patches")
        rng = np.random.default_rng(seed + city_idx)
        order = rng.permutation(len(label_patches))
        n_val = max(1, int(round(len(order) * val_fraction)))
        val_idx, train_idx = order[:n_val], order[n_val:]
        train_labels.append(label_patches[train_idx])
        train_images.append(image_patches[train_idx])
        val_labels.append(label_patches[val_idx])
        val_images.append(image_patches[val_idx])
        counts[city] = {"all_positive_patches": int(len(order)), "train_patches": int(len(train_idx)), "val_patches": int(len(val_idx))}
        print(f"[DATA] {city}: {counts[city]}")
    return (
        list(np.concatenate(train_labels, axis=0)), list(np.concatenate(train_images, axis=0)),
        list(np.concatenate(val_labels, axis=0)), list(np.concatenate(val_images, axis=0)), counts,
    )


def loss_fn(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    pred, label = pred.squeeze(1), label.squeeze(1)
    building = label > 0
    all_loss = F.mse_loss(pred, label)
    building_loss = F.mse_loss(pred[building], label[building]) if building.any() else all_loss
    return (all_loss + 4.0 * building_loss) / 5.0


def adjust_learning_rate(optimizer: torch.optim.Optimizer, epoch: int, cfg: dict) -> float:
    """Apply the complete learning-rate schedule used by the 61-city script."""
    base_lr = float(cfg["training"]["lr"])
    if epoch <= 80:
        lr = base_lr
    elif epoch <= 100:
        lr = base_lr * np.power(0.5, epoch - 80)
    elif epoch <= 150:
        lr = base_lr * np.power(0.5, 80) * np.power(0.1, epoch - 100)
    else:
        lr = base_lr * np.power(0.5, 80) * np.power(0.1, 20) * np.power(0.05, epoch - 150)
    print(lr)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return float(lr)


def to_device(items: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    return torch.stack(items, dim=0).to(device, non_blocking=True)


def evaluate_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = to_device(images, device), to_device(labels, device)
            losses.append(float(loss_fn(model(images), labels).item()))
    return float(np.mean(losses)) if losses else float("nan")


def train(cfg: dict, args: argparse.Namespace, dataset_root: Path, output_root: Path,
          train_cities: list[str], heldout_cities: list[str]) -> Path:
    patch_size = int(cfg["model"]["img_res"])
    batch_size = int(args.batch_size or cfg["training"]["batch_size"])
    device = torch.device(cfg["training"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Config requests CUDA but CUDA is not available.")
    train_lab, train_img, val_lab, val_img, patch_counts = collect_train_val_patches(
        dataset_root, train_cities, patch_size, args.val_fraction, args.seed
    )
    train_dataset = UnetDataloader_for_61cities_whole(train_lab, train_img, train_cities,
                                                       augmentations=True, patch_size=patch_size)
    val_dataset = UnetDataloader_for_61cities_whole(val_lab, val_img, train_cities,
                                                     augmentations=False, patch_size=patch_size)
    # The server's legacy PyTorch intermittently crashes in the pinned-memory
    # IPC thread; ordinary CPU-to-GPU transfer is stable and has no effect on
    # the trained model or split.
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=args.num_workers,
                              pin_memory=False, collate_fn=train_dataset.collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=args.num_workers,
                            pin_memory=False, collate_fn=val_dataset.collate_fn)
    model = get_model(cfg).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=float(cfg["training"]["lr"]), momentum=0.9)
    ckpt_dir = output_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best_validation.tar"
    history_path = output_root / "training_history.csv"
    best_val = float("inf")
    with history_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["epoch", "learning_rate", "train_loss", "val_loss"])
        writer.writeheader()
        for epoch in range(args.epochs):
            lr = adjust_learning_rate(optimizer, epoch, cfg)
            model.train()
            train_losses = []
            for images, labels in tqdm(train_loader, desc=f"Train {epoch + 1}/{args.epochs}"):
                images, labels = to_device(images, device), to_device(labels, device)
                # Compatible with the older PyTorch version on the server.
                optimizer.zero_grad()
                loss = loss_fn(model(images), labels)
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.item()))
            val_loss = evaluate_loader(model, val_loader, device)
            train_loss = float(np.mean(train_losses))
            writer.writerow({"epoch": epoch + 1, "learning_rate": lr, "train_loss": train_loss, "val_loss": val_loss})
            fp.flush()
            print(f"[EPOCH] {epoch + 1:03d} train={train_loss:.6f} val={val_loss:.6f}")
            if np.isfinite(val_loss) and val_loss < best_val:
                best_val = val_loss
                torch.save({"epoch": epoch + 1, "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "train_loss": train_loss, "eval_loss": val_loss, "heldout_cities": heldout_cities}, best_path)
                print(f"[BEST] {best_path} (val={best_val:.6f})")
    (output_root / "split_manifest.json").write_text(json.dumps({
        "training_cities": train_cities, "heldout_cities": heldout_cities,
        "patch_counts": patch_counts, "validation_fraction_within_training_cities": args.val_fraction,
        "seed": args.seed, "epochs": args.epochs, "best_validation_loss": best_val,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return best_path


class InferenceDataset(Dataset):
    def __init__(self, patches: np.ndarray, indices: list[tuple[int, int, int, int]]):
        self.patches, self.indices = patches, indices
    def __len__(self) -> int:
        return len(self.patches)
    def __getitem__(self, index: int):
        image = Images(img_data=self.patches[index])
        image.normalize(method="mean_std")
        return torch.tensor(image.img_data.transpose(2, 0, 1).copy(), dtype=torch.float32), self.indices[index]


def inference_collate(batch):
    """Keep EMPatches indices as row-wise tuples rather than transposing them."""
    images, indices = zip(*batch)
    return list(images), list(indices)


def write_geotiff(reference_path: Path, output_path: Path, array: np.ndarray) -> None:
    """Write a single-band GeoTIFF without importing or requiring GDAL.

    GeoTIFF coordinate-system tags are copied from the label image.  ``tifffile``
    is used directly, so saving predictions does not rely on ``osgeo.gdal``.
    """
    try:
        import tifffile
    except ImportError as exc:
        raise RuntimeError("Saving predictions requires the Python package 'tifffile'.") from exc

    # GeoTIFF tags describing the coordinate transform and CRS.  Preserve any
    # tag present in the reference image and replace the NoData tag with 0.
    geotiff_tags = (
        (33550, "d"),  # ModelPixelScaleTag
        (33922, "d"),  # ModelTiepointTag
        (34264, "d"),  # ModelTransformationTag
        (34735, "H"),  # GeoKeyDirectoryTag
        (34736, "d"),  # GeoDoubleParamsTag
        (34737, "s"),  # GeoAsciiParamsTag
    )
    extratags = []
    with tifffile.TiffFile(reference_path) as reference:
        tags = reference.pages[0].tags
        for code, dtype in geotiff_tags:
            tag = tags.get(code)
            if tag is not None:
                extratags.append((code, dtype, tag.count, tag.value, False))
    extratags.append((42113, "s", 2, "0", False))  # GDAL_NODATA

    tifffile.imwrite(
        output_path,
        np.ascontiguousarray(array),
        photometric="minisblack",
        compression="deflate",
        metadata=None,
        extratags=extratags,
    )


def predict_city(model: torch.nn.Module, city: str, dataset_root: Path, patch_size: int,
                 batch_size: int, device: torch.device, prediction_dir: Path) -> dict:
    label, image = read_city_arrays(dataset_root, city)
    emp = EMPatches()
    patches, indices = emp.extract_patches(image, patchsize=patch_size, overlap=0.1)
    dataset = InferenceDataset(patches, indices)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                        pin_memory=False, collate_fn=inference_collate)
    predictions, all_indices = [], []
    model.eval()
    with torch.no_grad():
        for images, patch_indices in tqdm(loader, desc=f"Test {city}"):
            image_batch = torch.stack(images, dim=0).to(device, non_blocking=True)
            pred = model(image_batch).squeeze(1).cpu().numpy()
            predictions.extend(pred)
            all_indices.extend([tuple(int(v) for v in item) for item in patch_indices])
    predicted = emp.merge_patches(predictions, all_indices, mode="max")
    predicted = predicted[:label.shape[0], :label.shape[1]].astype(np.float32)
    rounded = np.clip(np.rint(predicted), 0, 254).astype(np.uint8)
    valid = np.isfinite(label) & (label > 0) & (label < 255)
    err = predicted[valid] - label[valid]
    reference = dataset_root / "Label_bk0_nodata0" / f"{city}.tif"
    write_geotiff(reference, prediction_dir / f"{city}_floor_raw.tif", predicted)
    write_geotiff(reference, prediction_dir / f"{city}.tif", rounded)
    return {"city": city, "valid_building_pixels": int(valid.sum()),
            "RMSE_floors": float(np.sqrt(np.mean(err ** 2))), "MAE_floors": float(np.mean(np.abs(err))),
            "Bias_floors": float(np.mean(err)), "RMSE_m": float(np.sqrt(np.mean(err ** 2)) * 3.0),
            "MAE_m": float(np.mean(np.abs(err)) * 3.0), "Bias_m": float(np.mean(err) * 3.0)}


def test(cfg: dict, args: argparse.Namespace, dataset_root: Path, output_root: Path,
         heldout_cities: list[str], checkpoint_path: Path) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    device = torch.device(cfg["training"]["device"])
    model = get_model(cfg).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    prediction_dir = output_root / "test_predictions_floor"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    rows = [predict_city(model, city, dataset_root, int(cfg["model"]["img_res"]),
                         int(args.batch_size or cfg["training"]["batch_size"]), device, prediction_dir)
            for city in heldout_cities]
    with (output_root / "test_metrics.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print(f"[DONE] Predictions: {prediction_dir}")


def main() -> None:
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    with open(args.config, encoding="utf-8") as fp:
        cfg = yaml.load(fp, Loader=yaml.FullLoader)
    cfg["training"]["epochs"] = args.epochs
    dataset_root = Path(args.dataset_root or cfg["data"]["path"])
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, output_root / "config_used.yml")
    set_seed(args.seed)
    train_cities, heldout_cities = city_split(dataset_root)
    print("[HOLDOUT] " + ", ".join(heldout_cities))
    checkpoint = Path(args.checkpoint) if args.checkpoint else output_root / "checkpoints" / "best_validation.tar"
    if args.stage in ("train", "all"):
        checkpoint = train(cfg, args, dataset_root, output_root, train_cities, heldout_cities)
    if args.stage in ("test", "all"):
        test(cfg, args, dataset_root, output_root, heldout_cities, checkpoint)


if __name__ == "__main__":
    main()
