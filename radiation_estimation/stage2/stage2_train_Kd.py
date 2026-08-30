"""Train the Stage-2 Rs/Kd estimator on the bundled demo data."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from stage2_dataset import Rs_stage2_res_Optimized_obsweighted
from stage2_model import OptimizedResModel_BigData
from stage2_utiles import (
    train_Kd_RsRdif_JiEA_obsweighted,
    train_Kd_RsRdif_Kfold_obsweighted,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DATA = PROJECT_ROOT / "demo_data"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEMO_DATA / "Stage2_samplebased.feather",
    )
    parser.add_argument("--validation", choices=["kfold", "station"], default="kfold")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "stage2",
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
    dataset = Rs_stage2_res_Optimized_obsweighted(args.data)
    model = OptimizedResModel_BigData(hidden_dim=1024)
    if args.validation == "kfold":
        train_Kd_RsRdif_Kfold_obsweighted(
            dataset,
            model,
            epoch_per_fold=args.epochs,
            output_dir=args.output_dir / "kfold",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    else:
        train_Kd_RsRdif_JiEA_obsweighted(
            dataset,
            model,
            epoch_per_fold=args.epochs,
            output_dir=args.output_dir / "station_validation",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
