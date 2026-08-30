"""Run Stage-2 Rs, Kd, and Rdif inference on the bundled demo pixels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from stage2_dataset import Rs_stage2_res_Optimized_obsweighted
from stage2_model import OptimizedResModel_BigData


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DATA = PROJECT_ROOT / "demo_data"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=DEMO_DATA / "Stage2_samplebased.feather"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "stage2" / "kfold" / "fold_0.pth",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "stage2",
    )
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Rs_stage2_res_Optimized_obsweighted(args.data)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = OptimizedResModel_BigData(hidden_dim=1024)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device).eval()

    rs_predictions = np.empty(len(dataset), dtype=np.float32)
    kd_predictions = np.empty(len(dataset), dtype=np.float32)
    rdif_predictions = np.empty(len(dataset), dtype=np.float32)
    with torch.no_grad():
        for features, _, _, _, _, indices in tqdm(loader, desc="Stage 2 inference"):
            pred_rs, pred_kd = model(features.to(device, dtype=torch.float32))
            pred_rdif = pred_rs * pred_kd
            positions = indices.numpy()
            rs_predictions[positions] = pred_rs.squeeze(1).cpu().numpy()
            kd_predictions[positions] = pred_kd.squeeze(1).cpu().numpy()
            rdif_predictions[positions] = pred_rdif.squeeze(1).cpu().numpy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "Rs_predictions.npy", rs_predictions)
    np.save(args.output_dir / "Kd_predictions.npy", kd_predictions)
    np.save(args.output_dir / "Rdif_predictions.npy", rdif_predictions)
    print(f"Saved {len(dataset)} Stage-2 predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
