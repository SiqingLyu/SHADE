"""Inspect target rows and the Stage-1 base rows referenced by Matching_Indices."""

import argparse
from pathlib import Path

import pandas as pd

from Rs_derived_dataset import MATCHING_COLUMN, _matching_positions


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DATA = PROJECT_ROOT / "demo_data"
DATASETS = {
    "rs": (
        DEMO_DATA / "Stage1_Rs_target.feather",
        DEMO_DATA / "Stage1_Rs_base.feather",
    ),
    "rdif": (
        DEMO_DATA / "Stage1_Rdif_target.feather",
        DEMO_DATA / "Stage1_Rdif_base.feather",
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="rs")
    parser.add_argument(
        "--target-indices",
        default=None,
        help="Comma-separated target iloc positions. Rows with matches are used by default.",
    )
    parser.add_argument("--num-targets", type=int, default=3)
    parser.add_argument("--max-matches", type=int, default=5)
    parser.add_argument("--save-csv", type=Path, default=None)
    return parser.parse_args()


def requested_indices(value):
    if value is None:
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def select_indices(target_df, requested, count):
    if requested is not None:
        return requested
    selected = []
    for index, value in enumerate(target_df[MATCHING_COLUMN]):
        if _matching_positions(value):
            selected.append(index)
        if len(selected) == count:
            break
    return selected


def build_report(target_df, base_df, target_indices, max_matches):
    records = []
    for target_index in target_indices:
        if not 0 <= target_index < len(target_df):
            raise IndexError(
                f"Target iloc {target_index} is outside [0, {len(target_df) - 1}]."
            )
        target = target_df.iloc[target_index]
        positions = _matching_positions(target[MATCHING_COLUMN])
        invalid = [position for position in positions if not 0 <= position < len(base_df)]
        if invalid:
            raise IndexError(
                f"Target iloc {target_index} contains invalid base positions: {invalid}."
            )

        target_time = pd.to_datetime(target["DateTime"], errors="coerce")
        records.append(
            {
                "TargetIloc": target_index,
                "Role": "target",
                "BaseIloc": pd.NA,
                "Station": target["Station"],
                "DateTime": target["DateTime"],
                "SameDateTime": True,
            }
        )
        for position in positions[:max_matches]:
            base = base_df.iloc[position]
            records.append(
                {
                    "TargetIloc": target_index,
                    "Role": "matched_base",
                    "BaseIloc": position,
                    "Station": base["Station"],
                    "DateTime": base["DateTime"],
                    "SameDateTime": (
                        pd.to_datetime(base["DateTime"], errors="coerce") == target_time
                    ),
                }
            )
        print(
            f"Target iloc {target_index}: {len(positions)} total matches; "
            f"showing {min(len(positions), max_matches)}."
        )
    return pd.DataFrame.from_records(records)


def main():
    args = parse_args()
    target_path, base_path = DATASETS[args.dataset]
    target_df = pd.read_feather(target_path).reset_index(drop=True)
    base_df = pd.read_feather(base_path).reset_index(drop=True)
    target_indices = select_indices(
        target_df,
        requested_indices(args.target_indices),
        args.num_targets,
    )
    if not target_indices:
        raise RuntimeError("No target rows with matching base positions were found.")

    report = build_report(target_df, base_df, target_indices, args.max_matches)
    print()
    print(report.to_string(index=False))
    mismatch_count = int((~report["SameDateTime"]).sum())
    print()
    print(f"Displayed matched rows with different DateTime values: {mismatch_count}")

    if args.save_csv is not None:
        output_path = args.save_csv
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(output_path, index=False)
        print(f"Saved report to: {output_path}")


if __name__ == "__main__":
    main()
