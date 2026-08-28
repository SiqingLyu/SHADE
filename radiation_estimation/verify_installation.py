"""Fast CPU smoke test for the published two-stage radiation-estimation code."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from stage1.Rs_derived_model import self_attention_model, self_attention_model_Rdif
from stage2.stage2_model import OptimizedResModel_BigData


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "demo_data"
REQUIRED = (
    "Stage1_Rs_target.feather",
    "Stage1_Rs_base.feather",
    "Stage1_Rdif_target.feather",
    "Stage1_Rdif_base.feather",
    "Stage2_samplebased.feather",
)


def check_data() -> None:
    for name in REQUIRED:
        path = DATA / name
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_feather(path, columns=None)
        if frame.empty:
            raise ValueError(f"Demo data file is empty: {path}")
        print(f"DATA OK: {name} ({len(frame):,} rows)")


def check_models() -> None:
    torch.manual_seed(2026)
    with torch.inference_mode():
        rs = self_attention_model(depth=1, embed_dim=64, num_heads=4).eval()
        rs_out = rs(torch.zeros(2, 3, 17), torch.ones(2, 3))
        kd = self_attention_model_Rdif(depth=1, embed_dim=64, num_heads=4).eval()
        kd_out = kd(torch.zeros(2, 3, 18), torch.ones(2, 3))
        stage2 = OptimizedResModel_BigData(hidden_dim=64, num_blocks=1).eval()
        stage2_rs, stage2_kd = stage2(torch.zeros(2, 33))
    for name, output in {
        "Stage-1 Rs": rs_out,
        "Stage-1 Kd": kd_out,
        "Stage-2 Rs": stage2_rs,
        "Stage-2 Kd": stage2_kd,
    }.items():
        if not torch.isfinite(output).all():
            raise ValueError(f"Non-finite {name} output")
        print(f"MODEL OK: {name} {tuple(output.shape)}")


if __name__ == "__main__":
    check_data()
    check_models()
    print("PASS: radiation-estimation data and model smoke test completed.")

