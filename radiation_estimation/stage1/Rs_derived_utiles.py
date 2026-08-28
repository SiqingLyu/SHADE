"""Training routines retained for the Stage-1 reviewer package."""

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from Rs_derived_dataset import RS_VALIDATION_STATIONS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RDIF_VALIDATION_STATIONS = [51463, 56187, 59287, 50953, 54511]
MJ_TO_W = 1_000_000.0 / 3600.0


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _metrics(prediction, target):
    error = prediction - target
    return {
        "rmse_w_m2": float(torch.sqrt(torch.mean(error.square())).item() * MJ_TO_W),
        "mae_w_m2": float(torch.mean(error.abs()).item() * MJ_TO_W),
        "mbe_w_m2": float(torch.mean(error).item() * MJ_TO_W),
    }


def _loader(dataset, indices, batch_size, shuffle, num_workers):
    return DataLoader(
        Subset(dataset, np.asarray(indices, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def _run_rs_epoch(model, loader, device, optimizer=None, scaler=None, description=""):
    training = optimizer is not None
    model.train(training)
    predictions = []
    targets = []
    loop = tqdm(loader, desc=description, leave=False)
    for features, mask, label in loop:
        features = features.to(device, dtype=torch.float32, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                output = model(features, mask)
                loss = F.mse_loss(output, label)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        predictions.append(output.detach().cpu())
        targets.append(label.detach().cpu())
        loop.set_postfix(loss=float(loss.detach().cpu()))
    return torch.cat(predictions), torch.cat(targets)


def _run_kd_epoch(model, loader, device, optimizer=None, description=""):
    training = optimizer is not None
    model.train(training)
    predictions = []
    targets = []
    loop = tqdm(loader, desc=description, leave=False)
    for features, mask, rs_input, rdif_label, kd_label, sample_weight in loop:
        features = features.to(device, dtype=torch.float32, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        rs_input = rs_input.to(device, non_blocking=True)
        rdif_label = rdif_label.to(device, non_blocking=True)
        kd_label = kd_label.to(device, non_blocking=True)
        sample_weight = sample_weight.to(device, non_blocking=True).reshape(-1, 1)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            kd_output = model(features, mask)
            loss = ((kd_output - kd_label).square() * sample_weight).mean()
            if training:
                loss.backward()
                optimizer.step()
        predictions.append((kd_output * rs_input).detach().cpu())
        targets.append(rdif_label.detach().cpu())
        loop.set_postfix(loss=float(loss.detach().cpu()))
    return torch.cat(predictions), torch.cat(targets)


def _fit_rs_split(
    dataset,
    model,
    train_indices,
    val_indices,
    epochs,
    output_dir,
    checkpoint_name,
    batch_size,
    num_workers,
):
    device = _device()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, threshold=0.01, cooldown=5
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    train_loader = _loader(dataset, train_indices, batch_size, True, num_workers)
    val_loader = _loader(dataset, val_indices, batch_size, False, num_workers)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_rmse = float("inf")
    history = []

    for epoch in range(epochs):
        train_pred, train_target = _run_rs_epoch(
            model, train_loader, device, optimizer, scaler, f"Rs train {epoch + 1}/{epochs}"
        )
        with torch.no_grad():
            val_pred, val_target = _run_rs_epoch(
                model, val_loader, device, description=f"Rs val {epoch + 1}/{epochs}"
            )
        train_metrics = _metrics(train_pred, train_target)
        val_metrics = _metrics(val_pred, val_target)
        scheduler.step(val_metrics["rmse_w_m2"])
        history.append({"epoch": epoch + 1, "train": train_metrics, "validation": val_metrics})
        if val_metrics["rmse_w_m2"] < best_rmse:
            best_rmse = val_metrics["rmse_w_m2"]
            torch.save(model.state_dict(), output_dir / checkpoint_name)

    (output_dir / f"{Path(checkpoint_name).stem}_metrics.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    return best_rmse


def _fit_kd_split(
    dataset,
    model,
    train_indices,
    val_indices,
    epochs,
    output_dir,
    checkpoint_name,
    batch_size,
    num_workers,
):
    device = _device()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, threshold=0.01, cooldown=5
    )
    train_loader = _loader(dataset, train_indices, batch_size, True, num_workers)
    val_loader = _loader(dataset, val_indices, batch_size, False, num_workers)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_rmse = float("inf")
    history = []

    for epoch in range(epochs):
        train_pred, train_target = _run_kd_epoch(
            model, train_loader, device, optimizer, f"Kd train {epoch + 1}/{epochs}"
        )
        with torch.no_grad():
            val_pred, val_target = _run_kd_epoch(
                model, val_loader, device, description=f"Kd val {epoch + 1}/{epochs}"
            )
        train_metrics = _metrics(train_pred, train_target)
        val_metrics = _metrics(val_pred, val_target)
        scheduler.step(val_metrics["rmse_w_m2"])
        history.append({"epoch": epoch + 1, "train": train_metrics, "validation": val_metrics})
        if val_metrics["rmse_w_m2"] < best_rmse:
            best_rmse = val_metrics["rmse_w_m2"]
            torch.save(model.state_dict(), output_dir / checkpoint_name)

    (output_dir / f"{Path(checkpoint_name).stem}_metrics.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    return best_rmse


def train_self_attention_Rs_Kfold(
    stage2_dataset,
    stage2_model,
    epoch_per_fold=200,
    output_dir=PROJECT_ROOT / "outputs" / "stage1" / "rs_kfold",
    batch_size=2048,
    num_workers=0,
):
    """Train the Rs estimator with 10-fold sample-based cross-validation."""
    splitter = KFold(n_splits=10, shuffle=True, random_state=2024)
    scores = []
    for fold, (train_indices, val_indices) in enumerate(splitter.split(stage2_dataset)):
        score = _fit_rs_split(
            stage2_dataset,
            copy.deepcopy(stage2_model),
            train_indices,
            val_indices,
            epoch_per_fold,
            output_dir,
            f"fold_{fold}.pth",
            batch_size,
            num_workers,
        )
        scores.append(score)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    (Path(output_dir) / "cross_validation_summary.json").write_text(
        json.dumps({"rmse_w_m2": scores, "mean_rmse_w_m2": float(np.mean(scores))}, indent=2),
        encoding="utf-8",
    )
    return scores


def train_self_attention_JiEA(
    stage2_dataset,
    stage2_model,
    epoch_per_fold=200,
    output_dir=PROJECT_ROOT / "outputs" / "stage1" / "rs_station_validation",
    batch_size=2048,
    num_workers=0,
):
    """Train the Rs estimator with the 13-station independent validation split."""
    stations = stage2_dataset.Rs_df["Station"].to_numpy()
    val_mask = np.isin(stations, RS_VALIDATION_STATIONS)
    train_indices = np.flatnonzero(~val_mask)
    val_indices = np.flatnonzero(val_mask)
    if not len(train_indices) or not len(val_indices):
        raise ValueError("The Rs station split produced an empty training or validation set.")
    return _fit_rs_split(
        stage2_dataset,
        stage2_model,
        train_indices,
        val_indices,
        epoch_per_fold,
        output_dir,
        "best.pth",
        batch_size,
        num_workers,
    )


def _kd_valid_indices(dataset):
    indices = np.arange(len(dataset), dtype=np.int64)
    if "Rdif" not in dataset.Rdif_df.columns:
        return indices
    outlier = (
        (dataset.Rdif_df["Station"].to_numpy() == 55591)
        & (dataset.Rdif_df["Rdif"].to_numpy() >= 625)
    )
    print(f"Excluded Rdif outliers: {int(outlier.sum())}")
    return indices[~outlier]


def train_self_attention_Kd_Kfold(
    stage2_dataset,
    stage2_model,
    epoch_per_fold=200,
    output_dir=PROJECT_ROOT / "outputs" / "stage1" / "kd_kfold",
    batch_size=2048,
    num_workers=0,
):
    """Train the Kd estimator with 10-fold sample-based cross-validation."""
    valid_indices = _kd_valid_indices(stage2_dataset)
    splitter = KFold(n_splits=10, shuffle=True, random_state=2025)
    scores = []
    for fold, (train_local, val_local) in enumerate(splitter.split(valid_indices)):
        score = _fit_kd_split(
            stage2_dataset,
            copy.deepcopy(stage2_model),
            valid_indices[train_local],
            valid_indices[val_local],
            epoch_per_fold,
            output_dir,
            f"fold_{fold}.pth",
            batch_size,
            num_workers,
        )
        scores.append(score)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    (Path(output_dir) / "cross_validation_summary.json").write_text(
        json.dumps({"rmse_w_m2": scores, "mean_rmse_w_m2": float(np.mean(scores))}, indent=2),
        encoding="utf-8",
    )
    return scores


def train_self_attention_Kd_JiEA(
    stage2_dataset,
    stage2_model,
    epoch_per_fold=200,
    output_dir=PROJECT_ROOT / "outputs" / "stage1" / "kd_station_validation",
    batch_size=2048,
    num_workers=0,
):
    """Train the Kd estimator with the five-station independent validation split."""
    valid_indices = _kd_valid_indices(stage2_dataset)
    stations = stage2_dataset.Rdif_df["Station"].to_numpy()
    val_mask = np.isin(stations, RDIF_VALIDATION_STATIONS)
    train_indices = np.intersect1d(np.flatnonzero(~val_mask), valid_indices)
    val_indices = np.intersect1d(np.flatnonzero(val_mask), valid_indices)
    if not len(train_indices) or not len(val_indices):
        raise ValueError("The Kd station split produced an empty training or validation set.")
    return _fit_kd_split(
        stage2_dataset,
        stage2_model,
        train_indices,
        val_indices,
        epoch_per_fold,
        output_dir,
        "best.pth",
        batch_size,
        num_workers,
    )


__all__ = [
    "train_self_attention_JiEA",
    "train_self_attention_Rs_Kfold",
    "train_self_attention_Kd_Kfold",
    "train_self_attention_Kd_JiEA",
]
