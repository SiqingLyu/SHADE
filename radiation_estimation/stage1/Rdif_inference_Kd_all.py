"""Run Stage-1 Kd and Rdif inference on the reviewer-demo target/base pair."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from Rs_derived_dataset import Rdif_Kd_uniform
from Rs_derived_model import self_attention_model_Rdif


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DATA = PROJECT_ROOT / "demo_data"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-data", type=Path, default=DEMO_DATA / "Stage1_Rdif_target.feather"
    )
    parser.add_argument(
        "--base-data", type=Path, default=DEMO_DATA / "Stage1_Rdif_base.feather"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "stage1" / "kd_kfold" / "fold_0.pth",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "stage1",
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Rdif_Kd_uniform(args.target_data, args.base_data, inference=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = self_attention_model_Rdif(
        depth=4,
        drop_path_rate=0.3,
        attn_drop_rate=0.2,
    )
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device).eval()

    kd_predictions = np.empty(len(dataset), dtype=np.float32)
    rdif_predictions = np.empty(len(dataset), dtype=np.float32)
    with torch.no_grad():
        for features, mask, rs_input, indices in tqdm(loader, desc="Rdif inference"):
            kd = model(features.to(device), mask.to(device)).squeeze(1)
            rdif = kd * rs_input.to(device).squeeze(1)
            positions = indices.numpy()
            kd_predictions[positions] = kd.cpu().numpy()
            rdif_predictions[positions] = rdif.cpu().numpy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "Kd_predictions.npy", kd_predictions)
    np.save(args.output_dir / "Rdif_predictions.npy", rdif_predictions)
    print(f"Saved {len(dataset)} Kd and Rdif predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
