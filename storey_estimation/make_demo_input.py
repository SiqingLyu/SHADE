"""Extract a georeferenced four-band 128 x 128 demonstration patch."""

from __future__ import annotations

import argparse
from pathlib import Path

import rasterio
from rasterio.windows import Window


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--row", type=int, default=None)
    parser.add_argument("--col", type=int, default=None)
    args = parser.parse_args()

    with rasterio.open(args.source) as src:
        if src.count != 4:
            raise ValueError(f"Expected a 4-band source, found {src.count} bands.")
        row = args.row if args.row is not None else (src.height - 128) // 2
        col = args.col if args.col is not None else (src.width - 128) // 2
        window = Window(col, row, 128, 128)
        patch = src.read(window=window)
        profile = src.profile.copy()
        profile.update(
            width=128,
            height=128,
            count=4,
            transform=src.window_transform(window),
            compress="deflate",
        )

    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.destination, "w", **profile) as dst:
        dst.write(patch)
        dst.update_tags(
            SOURCE_BANDS="4",
            SOURCE_WINDOW=f"row={row}, col={col}, height=128, width=128",
        )
    print(f"Wrote {args.destination} with shape {patch.shape} at row={row}, col={col}.")


if __name__ == "__main__":
    main()
