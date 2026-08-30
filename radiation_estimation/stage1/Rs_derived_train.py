"""Train the Stage-1 total-radiation estimator on the bundled demo data."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from Rs_derived_dataset import Rs_uniform
from Rs_derived_model import self_attention_model
from Rs_derived_utiles import train_self_attention_JiEA, train_self_attention_Rs_Kfold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DATA = PROJECT_ROOT / "demo_data"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-data",
        type=Path,
        default=DEMO_DATA / "Stage1_Rs_target.feather",
    )
    parser.add_argument(
        "--base-data",
        type=Path,
        default=DEMO_DATA / "Stage1_Rs_base.feather",
    )
    parser.add_argument("--validation", choices=["kfold", "station"], default="kfold")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "stage1",
    )
    return parser.parse_args()


def set_seed(seed=2025):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed()
    dataset = Rs_uniform(
        args.target_data,
        args.base_data,
        inference=False,
        kfold=args.validation == "kfold",
    )
    model = self_attention_model(
        depth=4,
        drop_path_rate=0.3,
        attn_drop_rate=0.2,
    )
    if args.validation == "kfold":
        train_self_attention_Rs_Kfold(
            dataset,
            model,
            epoch_per_fold=args.epochs,
            output_dir=args.output_dir / "rs_kfold",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    else:
        train_self_attention_JiEA(
            dataset,
            model,
            epoch_per_fold=args.epochs,
            output_dir=args.output_dir / "rs_station_validation",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
