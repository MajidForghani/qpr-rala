"""Produce prespecified factor and algorithm-positioning summaries."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np


ALGORITHMS = ("ncm_2023", "rala_b", "rala_c", "rala_q")
FACTORS = (
    "size", "density", "capacity_level_count", "capacity_shape",
    "demand_tightness", "time_tightness", "budget_tightness",
)


def _float(value):
    return None if value in (None, "") else float(value)


def analyze(instance_summary: Path) -> tuple[Path, Path]:
    with instance_summary.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError("the controlled instance summary is empty")

    observed_counts = [float(row["solution_count"]) for row in rows if row["solution_count"] != ""]
    if observed_counts:
        q1, q2, q3 = np.quantile(np.asarray(observed_counts), (0.25, 0.50, 0.75))
        for row in rows:
            if row["solution_count"] == "":
                row["boundary_set_size_class"] = "unknown"
                continue
            value = float(row["solution_count"])
            row["boundary_set_size_class"] = (
                "Q1" if value <= q1 else "Q2" if value <= q2 else "Q3" if value <= q3 else "Q4"
            )
    else:
        for row in rows:
            row["boundary_set_size_class"] = "unknown"

    factor_rows = []
    for factor in FACTORS + ("boundary_set_size_class",):
        groups = defaultdict(list)
        for row in rows:
            groups[row[factor]].append(row)
        for level, subset in sorted(groups.items()):
            record = {"factor": factor, "level": level, "instances": len(subset)}
            for algorithm in ALGORITHMS:
                values = [
                    _float(row[f"{algorithm}_median_total_time"])
                    for row in subset
                ]
                completed = [value for value in values if value is not None]
                record[f"{algorithm}_completed_instances"] = len(completed)
                record[f"{algorithm}_completion_rate"] = len(completed) / len(subset)
                record[f"{algorithm}_median_total_time"] = median(completed) if completed else ""
            common = [row for row in subset if row.get("common_completion") == "True"]
            record["common_completions"] = len(common)
            for numerator, denominator, label in (
                ("rala_c", "rala_q", "c_over_q"),
                ("rala_b", "rala_q", "b_over_q"),
                ("ncm_2023", "rala_b", "ncm_over_b"),
            ):
                ratios = []
                for row in common:
                    left = _float(row[f"{numerator}_median_total_time"])
                    right = _float(row[f"{denominator}_median_total_time"])
                    if left is not None and right not in (None, 0):
                        ratios.append(left / right)
                record[f"median_{label}"] = median(ratios) if ratios else ""
            factor_rows.append(record)

    factor_path = instance_summary.with_name(instance_summary.stem + "_factor_analysis.csv")
    with factor_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(factor_rows[0]))
        writer.writeheader()
        writer.writerows(factor_rows)

    common = [row for row in rows if row.get("common_completion") == "True"]
    q_faster_b = sum(
        _float(row["rala_q_median_total_time"]) < _float(row["rala_b_median_total_time"])
        for row in common
    )
    q_faster_c = sum(
        _float(row["rala_q_median_total_time"]) < _float(row["rala_c_median_total_time"])
        for row in common
    )
    capacity_active = [
        row for row in rows
        if (_float(row.get("rala_q_pruned_by_capacity_lookahead")) or 0) > 0
    ]
    positioning = {
        "instances": len(rows),
        "common_completions": len(common),
        "all_common_boundary_sets_match": all(
            row.get("all_boundary_sets_match") == "True" for row in common
        ),
        "all_common_rala_c_q_search_counters_match": all(
            row.get("scan_query_exact_match") == "True" for row in common
        ),
        "rala_q_faster_than_rala_c_count": q_faster_c,
        "rala_q_faster_than_rala_b_count": q_faster_b,
        "capacity_aware_pruning_active_instances": len(capacity_active),
        "interpretation_note": (
            "Use the prespecified factor table and completion/timeout results; "
            "do not select an algorithm from this JSON alone. RALA-H remains "
            "excluded unless stable, practically meaningful switching regimes emerge."
        ),
    }
    positioning_path = instance_summary.with_name(instance_summary.stem + "_positioning.json")
    positioning_path.write_text(json.dumps(positioning, indent=2), encoding="utf-8")
    print(f"Factor analysis: {factor_path}")
    print(f"Positioning evidence: {positioning_path}")
    return factor_path, positioning_path


def main() -> None:
    root = Path(__file__).resolve().parent
    analyze(root / "results" / "controlled_study_1080_instance_summary.csv")


if __name__ == "__main__":
    main()
