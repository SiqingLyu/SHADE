"""Run Stage-1 Rs inference on the reviewer-demo target/base pair."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from Rs_derived_dataset import Rs_uniform
from Rs_derived_model import self_attention_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DATA = PROJECT_ROOT / "demo_data"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-data", type=Path, default=DEMO_DATA / "Stage1_Rs_target.feather"
    )
    parser.add_argument(
        "--base-data", type=Path, default=DEMO_DATA / "Stage1_Rs_base.feather"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "stage1" / "rs_kfold" / "fold_0.pth",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "stage1" / "Rs_predictions.npy",
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Rs_uniform(
        args.target_data,
        args.base_data,
        inference=True,
        kfold=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = self_attention_model(
        depth=4,
        drop_path_rate=0.3,
        attn_drop_rate=0.2,
    )
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device).eval()

    predictions = np.empty(len(dataset), dtype=np.float32)
    with torch.no_grad():
        for features, mask, indices in tqdm(loader, desc="Rs inference"):
            output = model(features.to(device), mask.to(device)).squeeze(1)
            predictions[indices.numpy()] = output.cpu().numpy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, predictions)
    print(f"Saved {len(predictions)} Rs predictions to {args.output}")


if __name__ == "__main__":
    main()
