"""Run the short reproducibility checks for both public SHADE demos."""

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
    print("\nPASS: both SHADE demos completed successfully.")


if __name__ == "__main__":
    main()

