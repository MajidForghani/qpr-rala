"""Revision analyses for the final controlled QPRP study.

The script uses only the frozen 1080-instance summary.  It produces paired
bootstrap intervals, a PAR-2 sensitivity analysis, component-time and scan-depth
summaries, tie-aware fastest counts, and a timeout-aware performance profile.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ALGORITHMS = ("ncm_2023", "rala_b", "rala_c", "rala_q")
LABELS = ("NCM-2023", "RALA-B", "RALA-C", "RALA-Q")
TIMEOUT = 600.0
BOOTSTRAP_REPLICATIONS = 20_000
BOOTSTRAP_SEED = 20261021


def number(row: dict[str, str], field: str) -> float | None:
    value = row.get(field, "")
    return None if value == "" else float(value)


def quantile_interval(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.quantile(values, (0.025, 0.5, 0.975))]


def main() -> None:
    root = Path(__file__).resolve().parent
    source = root / "results" / "controlled_study_1080_instance_summary.csv"
    with source.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))

    common = [row for row in rows if row["common_completion"] == "True"]
    c_times = np.asarray([number(row, "rala_c_median_total_time") for row in common])
    q_times = np.asarray([number(row, "rala_q_median_total_time") for row in common])
    paired_ratios = c_times / q_times

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    aggregate_samples = np.empty(BOOTSTRAP_REPLICATIONS)
    median_samples = np.empty(BOOTSTRAP_REPLICATIONS)
    for repetition in range(BOOTSTRAP_REPLICATIONS):
        sample = rng.integers(0, len(common), len(common))
        aggregate_samples[repetition] = c_times[sample].sum() / q_times[sample].sum()
        median_samples[repetition] = np.median(paired_ratios[sample])

    par2 = {}
    for algorithm in ALGORITHMS:
        penalized = np.asarray([
            number(row, f"{algorithm}_median_total_time")
            if number(row, f"{algorithm}_median_total_time") is not None
            else 2.0 * TIMEOUT
            for row in rows
        ])
        par2[algorithm] = {
            "sum": float(penalized.sum()),
            "mean": float(penalized.mean()),
        }

    component_rows = []
    scan_rows = []
    for capacity_count in (4, 8, 16, 32):
        subset = [row for row in common if int(row["capacity_level_count"]) == capacity_count]
        for algorithm in ("rala_b", "rala_c", "rala_q"):
            component_rows.append({
                "capacity_levels": capacity_count,
                "algorithm": algorithm,
                "instances": len(subset),
                "median_preprocessing_time": float(np.median([
                    number(row, f"{algorithm}_median_preprocessing_time") for row in subset
                ])),
                "median_enumeration_time": float(np.median([
                    number(row, f"{algorithm}_median_enumeration_time") for row in subset
                ])),
                "median_total_time": float(np.median([
                    number(row, f"{algorithm}_median_total_time") for row in subset
                ])),
            })
        examined = sum(int(number(row, "rala_c_capacity_levels_examined")) for row in subset)
        queries = sum(int(number(row, "rala_q_capacity_queries")) for row in subset)
        scan_rows.append({
            "capacity_levels": capacity_count,
            "instances": len(subset),
            "levels_examined": examined,
            "queries": queries,
            "levels_per_query": examined / queries,
            "aggregate_c_over_q": (
                sum(number(row, "rala_c_median_total_time") for row in subset)
                / sum(number(row, "rala_q_median_total_time") for row in subset)
            ),
        })

    credits = {algorithm: 0.0 for algorithm in ALGORITHMS}
    tie_instances = 0
    unsolved_instances = 0
    for row in rows:
        completed = {
            algorithm: number(row, f"{algorithm}_median_total_time")
            for algorithm in ALGORITHMS
            if number(row, f"{algorithm}_median_total_time") is not None
        }
        if not completed:
            unsolved_instances += 1
            continue
        best = min(completed.values())
        winners = [
            algorithm for algorithm, value in completed.items()
            if np.isclose(value, best, rtol=1e-12, atol=1e-12)
        ]
        if len(winners) > 1:
            tie_instances += 1
        for algorithm in winners:
            credits[algorithm] += 1.0 / len(winners)

    report = {
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "replications": BOOTSTRAP_REPLICATIONS,
            "paired_instances": len(common),
            "aggregate_c_over_q": float(c_times.sum() / q_times.sum()),
            "aggregate_c_over_q_percentile_95_ci": quantile_interval(aggregate_samples),
            "median_paired_c_over_q": float(np.median(paired_ratios)),
            "median_paired_c_over_q_percentile_95_ci": quantile_interval(median_samples),
            "q_faster_count": int(np.sum(q_times < c_times)),
        },
        "par2": par2,
        "component_times": component_rows,
        "scan_depth": scan_rows,
        "fastest_credit": credits,
        "fastest_percentage_of_all_1080": {
            algorithm: 100.0 * credit / len(rows) for algorithm, credit in credits.items()
        },
        "tie_instances": tie_instances,
        "unsolved_by_all": unsolved_instances,
    }
    (root / "results" / "revision_analysis.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    ratios = np.full((len(rows), len(ALGORITHMS)), np.inf)
    for row_index, row in enumerate(rows):
        values = [number(row, f"{algorithm}_median_total_time") for algorithm in ALGORITHMS]
        completed = [value for value in values if value is not None]
        if not completed:
            continue
        best = min(completed)
        for algorithm_index, value in enumerate(values):
            if value is not None:
                ratios[row_index, algorithm_index] = value / best

    finite = ratios[np.isfinite(ratios)]
    maximum = float(np.ceil(finite.max()))
    tau = np.geomspace(1.0, maximum, 500)
    styles = ("--", "-", ":", "-.")
    markers = ("s", "^", "D", "x")
    figure, axis = plt.subplots(figsize=(6.5, 4.3))
    for index, label in enumerate(LABELS):
        profile = np.asarray([(ratios[:, index] <= value).mean() for value in tau])
        axis.plot(
            tau, profile, color="black", linestyle=styles[index], linewidth=1.5,
            marker=markers[index], markevery=70, markersize=4, label=label,
        )
    axis.set_xscale("log")
    axis.set_xlabel(r"Performance ratio $\tau$ (log scale)")
    axis.set_ylabel(r"Proportion $\rho(\tau)$")
    axis.set_xlim(1.0, maximum)
    axis.set_ylim(0.0, 1.02)
    axis.grid(True, which="both", color="0.85", linewidth=0.6)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(root / "results" / "controlled_performance_profile.pdf")
    figure.savefig(root / "results" / "controlled_performance_profile.png", dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    main()
