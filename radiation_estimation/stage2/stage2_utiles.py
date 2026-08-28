"""Training routines retained for the Stage-2 reviewer package."""

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RS_VALIDATION_STATIONS = [
    54511, 51463, 51828, 56187, 53704, 57516, 57181,
    59287, 57687, 50953, 58238, 55228, 52818,
]
RDIF_VALIDATION_STATIONS = [51463, 56187, 59287, 50953, 54511]
MJ_TO_W = 1_000_000.0 / 3600.0


class PhysicsKdLoss_Hybrid(nn.Module):
    """Joint Rs, Kd, and reconstructed-Rdif loss with day/night handling."""

    def __init__(
        self,
        rs_max=4.1611,
        rdif_max=3.9600,
        lambda_kd=1.0,
        lambda_recon=1.0,
        threshold_day=10.0 * 3600.0 / 1_000_000.0,
        threshold_kd=20.0 * 3600.0 / 1_000_000.0,
        lambda_night=0.05,
    ):
        super().__init__()
        self.rs_max = rs_max
        self.rdif_max = rdif_max
        self.lambda_kd = lambda_kd
        self.lambda_recon = lambda_recon
        self.threshold_day = threshold_day
        self.threshold_kd = threshold_kd
        self.lambda_night = lambda_night
        self.criterion = nn.SmoothL1Loss(reduction="none")

    @staticmethod
    def _masked_mean(values, mask):
        return values[mask].mean() if mask.any() else values.sum() * 0.0

    def forward(self, pred_rs, pred_kd, target_rs, target_rdif, weight_rs, weight_rdif):
        day = target_rs > self.threshold_day
        night = ~day
        kd_valid = target_rs > self.threshold_kd

        rs_loss_map = self.criterion(pred_rs / self.rs_max, target_rs / self.rs_max)
        rs_loss_map = rs_loss_map * weight_rs
        rs_loss = self._masked_mean(rs_loss_map, day)
        rs_loss = rs_loss + self.lambda_night * self._masked_mean(rs_loss_map, night)

        target_kd = torch.clamp(target_rdif / (target_rs + 1.0e-6), 0.0, 1.0)
        kd_loss_map = self.criterion(pred_kd, target_kd) * weight_rdif
        kd_loss = self._masked_mean(kd_loss_map, kd_valid)

        pred_rdif = pred_rs * pred_kd
        recon_map = self.criterion(
            pred_rdif / self.rdif_max, target_rdif / self.rdif_max
        ) * weight_rdif
        recon_loss = self._masked_mean(recon_map, day)
        recon_loss = recon_loss + self.lambda_night * self._masked_mean(recon_map, night)
        return rs_loss + self.lambda_kd * kd_loss + self.lambda_recon * recon_loss


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _loader(dataset, indices, batch_size, shuffle, num_workers):
    return DataLoader(
        Subset(dataset, np.asarray(indices, dtype=np.int64)),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def _metric(prediction, target):
    error = prediction - target
    return {
        "rmse_w_m2": float(torch.sqrt(torch.mean(error.square())).item() * MJ_TO_W),
        "mae_w_m2": float(torch.mean(error.abs()).item() * MJ_TO_W),
        "mbe_w_m2": float(torch.mean(error).item() * MJ_TO_W),
    }


def _train_epoch(model, loader, device, optimizer, scaler, loss_function, epoch, epochs):
    model.train()
    loop = tqdm(loader, desc=f"Stage 2 train {epoch}/{epochs}", leave=False)
    for features, label_rs, label_rdif, weight_rs, weight_rdif, _ in loop:
        features = features.to(device, dtype=torch.float32, non_blocking=True)
        label_rs = label_rs.to(device, non_blocking=True).unsqueeze(1)
        label_rdif = label_rdif.to(device, non_blocking=True).unsqueeze(1)
        weight_rs = weight_rs.to(device, non_blocking=True).unsqueeze(1)
        weight_rdif = weight_rdif.to(device, non_blocking=True).unsqueeze(1)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            pred_rs, pred_kd = model(features)
            loss = loss_function(
                pred_rs, pred_kd, label_rs, label_rdif, weight_rs, weight_rdif
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loop.set_postfix(loss=float(loss.detach().cpu()))


def _predict(model, loader, device):
    model.eval()
    rs_predictions = []
    rdif_predictions = []
    rs_targets = []
    rdif_targets = []
    indices = []
    with torch.no_grad():
        for features, label_rs, label_rdif, _, _, index in tqdm(
            loader, desc="Stage 2 validation", leave=False
        ):
            pred_rs, pred_kd = model(features.to(device, dtype=torch.float32))
            rs_predictions.append(pred_rs.cpu())
            rdif_predictions.append((pred_rs * pred_kd).cpu())
            rs_targets.append(label_rs.unsqueeze(1))
            rdif_targets.append(label_rdif.unsqueeze(1))
            indices.append(index)
    return {
        "rs_prediction": torch.cat(rs_predictions),
        "rdif_prediction": torch.cat(rdif_predictions),
        "rs_target": torch.cat(rs_targets),
        "rdif_target": torch.cat(rdif_targets),
        "indices": torch.cat(indices).numpy(),
    }


def _validation_report(dataset, prediction, station_only):
    report = {
        "all_rs": _metric(prediction["rs_prediction"], prediction["rs_target"]),
        "all_rdif": _metric(
            prediction["rdif_prediction"], prediction["rdif_target"]
        ),
    }
    indices = prediction["indices"]
    if station_only:
        stations = dataset.stations[indices]
        rs_mask = np.isin(stations, RS_VALIDATION_STATIONS) & (dataset.Rs_obs[indices] >= 0)
        rdif_mask = np.isin(stations, RDIF_VALIDATION_STATIONS) & (
            dataset.Rdif_obs[indices] >= 0
        )
    else:
        rs_mask = dataset.Rs_obs[indices] >= 0
        rdif_mask = dataset.Rdif_obs[indices] >= 0

    if rs_mask.any():
        rs_mask = torch.from_numpy(rs_mask)
        report["observed_rs"] = _metric(
            prediction["rs_prediction"][rs_mask], prediction["rs_target"][rs_mask]
        )
    if rdif_mask.any():
        rdif_mask = torch.from_numpy(rdif_mask)
        report["observed_rdif"] = _metric(
            prediction["rdif_prediction"][rdif_mask],
            prediction["rdif_target"][rdif_mask],
        )
    return report


def _selection_score(report):
    values = []
    for key in ("observed_rs", "observed_rdif"):
        if key in report:
            values.append(report[key]["rmse_w_m2"])
    if not values:
        values = [report["all_rs"]["rmse_w_m2"], report["all_rdif"]["rmse_w_m2"]]
    return float(np.mean(values))


def _fit_split(
    dataset,
    model,
    train_indices,
    val_indices,
    epochs,
    output_dir,
    checkpoint_name,
    batch_size,
    num_workers,
    station_only,
):
    device = _device()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.7, patience=10, threshold=0.01, cooldown=5
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda", init_scale=8192.0)
    loss_function = PhysicsKdLoss_Hybrid(lambda_kd=1.0)
    train_loader = _loader(dataset, train_indices, batch_size, True, num_workers)
    val_loader = _loader(dataset, val_indices, batch_size, False, num_workers)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        _train_epoch(
            model, train_loader, device, optimizer, scaler, loss_function, epoch, epochs
        )
        prediction = _predict(model, val_loader, device)
        report = _validation_report(dataset, prediction, station_only)
        score = _selection_score(report)
        scheduler.step(score)
        history.append({"epoch": epoch, "selection_rmse_w_m2": score, **report})
        if score < best_score:
            best_score = score
            torch.save(model.state_dict(), output_dir / checkpoint_name)

    (output_dir / f"{Path(checkpoint_name).stem}_metrics.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    return best_score


def train_Kd_RsRdif_Kfold_obsweighted(
    stage2_dataset,
    stage2_model,
    epoch_per_fold=100,
    output_dir=PROJECT_ROOT / "outputs" / "stage2" / "kfold",
    batch_size=8192,
    num_workers=0,
):
    """Train Stage 2 with 10-fold sample-based cross-validation."""
    splitter = KFold(n_splits=10, shuffle=True, random_state=42)
    scores = []
    for fold, (train_indices, val_indices) in enumerate(splitter.split(stage2_dataset)):
        score = _fit_split(
            stage2_dataset,
            copy.deepcopy(stage2_model),
            train_indices,
            val_indices,
            epoch_per_fold,
            output_dir,
            f"fold_{fold}.pth",
            batch_size,
            num_workers,
            station_only=False,
        )
        scores.append(score)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    (Path(output_dir) / "cross_validation_summary.json").write_text(
        json.dumps({"rmse_w_m2": scores, "mean_rmse_w_m2": float(np.mean(scores))}, indent=2),
        encoding="utf-8",
    )
    return scores


def train_Kd_RsRdif_JiEA_obsweighted(
    stage2_dataset,
    stage2_model,
    epoch_per_fold=100,
    output_dir=PROJECT_ROOT / "outputs" / "stage2" / "station_validation",
    batch_size=8192,
    num_workers=0,
):
    """Train Stage 2 with the independent station validation split."""
    val_mask = np.isin(stage2_dataset.stations, RS_VALIDATION_STATIONS)
    train_indices = np.flatnonzero(~val_mask)
    val_indices = np.flatnonzero(val_mask)
    if not len(train_indices) or not len(val_indices):
        raise ValueError("The Stage-2 station split produced an empty training or validation set.")
    return _fit_split(
        stage2_dataset,
        stage2_model,
        train_indices,
        val_indices,
        epoch_per_fold,
        output_dir,
        "best.pth",
        batch_size,
        num_workers,
        station_only=True,
    )


__all__ = [
    "PhysicsKdLoss_Hybrid",
    "train_Kd_RsRdif_Kfold_obsweighted",
    "train_Kd_RsRdif_JiEA_obsweighted",
]
