"""Create black-and-white Dolan--Moré profiles from instance medians."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_profile(
    source: Path,
    algorithms: tuple[str, ...],
    output: Path,
    *,
    include_failures: bool = False,
    logarithmic_axis: bool = False,
) -> None:
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    matrix = []
    for row in rows:
        values = []
        for algorithm in algorithms:
            raw = row.get(f"{algorithm}_median_total_time", "")
            values.append(float(raw) if raw != "" else np.inf)
        if include_failures or all(np.isfinite(values)):
            matrix.append(values)
    if not matrix:
        raise RuntimeError(f"no usable instances in {source}")
    times = np.asarray(matrix, dtype=float)
    row_minimum = times.min(axis=1, keepdims=True)
    ratios = np.full_like(times, np.inf)
    np.divide(times, row_minimum, out=ratios, where=np.isfinite(row_minimum))
    finite_ratios = ratios[np.isfinite(ratios)]
    maximum = max(2.0, float(np.ceil(finite_ratios.max() * 10) / 10))
    tau = (
        np.geomspace(1.0, maximum, 500)
        if logarithmic_axis
        else np.linspace(1.0, maximum, 400)
    )
    styles = ("-", "--", "-.", ":", (0, (5, 2, 1, 2)))
    markers = ("o", "s", "^", "D", "x")
    fig, axis = plt.subplots(figsize=(6.4, 4.2))
    for index, algorithm in enumerate(algorithms):
        profile = np.asarray([(ratios[:, index] <= value).mean() for value in tau])
        axis.plot(
            tau, profile, color="black", linestyle=styles[index], linewidth=1.5,
            marker=markers[index], markevery=55, markersize=4,
            label=algorithm.replace("_", "-").upper(),
        )
    axis.set_xlabel(r"Performance ratio $\tau$")
    axis.set_ylabel(r"Proportion $\rho(\tau)$")
    if logarithmic_axis:
        axis.set_xscale("log")
    axis.set_xlim(1.0, maximum)
    axis.set_ylim(0.0, 1.02)
    axis.grid(True, color="0.85", linewidth=0.6)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)
    scope = "all attempted" if include_failures else "common"
    print(f"Performance profile ({len(matrix)} {scope} instances): {output}")


def main() -> None:
    root = Path(__file__).resolve().parent
    results = root / "results"
    plot_profile(
        results / "established_study_54_instance_summary.csv",
        ("yeh_2015", "ncm_2023", "rala_b", "rala_c", "rala_q"),
        results / "established_performance_profile.png",
    )
    plot_profile(
        results / "controlled_study_1080_instance_summary.csv",
        ("ncm_2023", "rala_b", "rala_c", "rala_q"),
        results / "controlled_performance_profile.png",
        include_failures=True,
        logarithmic_axis=True,
    )


if __name__ == "__main__":
    main()
