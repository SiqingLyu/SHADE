"""Run inference and compare numerical statistics with the bundled reference."""

from __future__ import annotations

import json
from pathlib import Path

from infer import run


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "expected" / "summary.json"
TOLERANCE = 1e-4


def main() -> None:
    actual = run(
        ROOT / "data" / "demo_input_4band.tif",
        ROOT / "weights" / "Best_finetune_65.tar",
        ROOT / "output",
        "cpu",
    )
    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))
    assert actual["input_sha256"] == expected["input_sha256"]
    assert actual["checkpoint_sha256"] == expected["checkpoint_sha256"]
    assert actual["input_shape_chw"] == expected["input_shape_chw"]
    assert actual["raw_output_shape"] == expected["raw_output_shape"]
    assert actual["rounded_unique_values"] == expected["rounded_unique_values"]
    for key in ("raw_min", "raw_max", "raw_mean", "raw_std"):
        assert abs(actual[key] - expected[key]) <= TOLERANCE, (key, actual[key], expected[key])
    print("PASS: output matches the bundled numerical reference.")


if __name__ == "__main__":
    main()
