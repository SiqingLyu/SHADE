"""Run all short checks in the SHADE reviewer reproducibility package."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(directory: str, script: str) -> None:
    print(f"\n==> {directory}/{script}", flush=True)
    subprocess.run([sys.executable, script], cwd=ROOT / directory, check=True)


def main() -> None:
    run("storey_estimation", "verify_demo.py")
    run("radiation_estimation", "verify_installation.py")
    run("statistical_analysis", "run_demo.py")
    run("statistical_analysis", "verify_demo.py")
    print("\nPASS: all SHADE demos completed successfully.")


if __name__ == "__main__":
    main()
