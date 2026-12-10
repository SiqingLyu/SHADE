"""Plot Fig. 4's two grouped DR distributions from the journal's companion Source Data."""

import argparse
import csv
import io
from zipfile import ZipFile
import matplotlib.pyplot as plt


def load_rows(archive):
    with ZipFile(archive) as zipped:
        text = zipped.read("Fig4.csv").decode("utf-8-sig").replace("\r\r\n", "\n")
    rows = iter(csv.reader(io.StringIO(text)))
    for row in rows:
        if row[:2] == ["Series", "Fig4_boxplot_DR_percent"]:
            fields = next(rows)
            break
    else:
        raise ValueError("Missing Fig4_boxplot_DR_percent")
    result = []
    for row in rows:
        if not row or row[0] == "Series":
            break
        result.append(dict(zip(fields, row)))
    if len(result) != 10:
        raise ValueError("Expected five density and five relief classes")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_data")
    parser.add_argument("output")
    args = parser.parse_args()
    rows = load_rows(args.source_data)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    for ax, indicator, xlabel in zip(
        axes, ("density", "terrain"), ("Building density class", "Terrain relief class")
    ):
        group = sorted(
            (r for r in rows if r["indicator"] == indicator),
            key=lambda r: int(r["code"]),
        )
        if len(group) != 5:
            raise ValueError(f"Missing {indicator} groups")
        boxes = [
            dict(
                label=r["code"],
                whislo=float(r["p05_pct"]),
                q1=float(r["p25_pct"]),
                med=float(r["median_pct"]),
                q3=float(r["p75_pct"]),
                whishi=float(r["p95_pct"]),
                mean=float(r["mean_pct"]),
                fliers=[],
            )
            for r in group
        ]
        ax.bxp(boxes, showmeans=True, showfliers=False)
        ax.axhline(0, color="gray", lw=0.7)
        ax.set(xlabel=xlabel, ylabel="DR (%)")
    fig.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
