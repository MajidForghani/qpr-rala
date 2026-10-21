"""Summarize completed NCM/RALA-B/C/Q runs using per-instance medians."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


ALGORITHMS = ("ncm_2023", "rala_b", "rala_c", "rala_q")
FACTOR_COLUMNS = (
    "size", "density", "capacity_level_count", "capacity_shape",
    "demand_tightness", "time_tightness", "budget_tightness",
)


def _number(value):
    return None if value in (None, "") else float(value)


def _quartiles(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    ordered = sorted(values)
    def percentile(p: float) -> float:
        position = (len(ordered) - 1) * p
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] * (1 - fraction) + ordered[upper] * fraction
    return percentile(0.25), percentile(0.75)


def summarize(input_csv: Path, output_csv: Path):
    with input_csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError("the result file is empty")
    identifier = "cell_id" if "cell_id" in rows[0] else "instance_id"
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[identifier]].append(row)

    instances = []
    for name, repetitions in grouped.items():
        first = repetitions[0]
        record = {identifier: name}
        for factor in FACTOR_COLUMNS:
            if factor in first:
                record[factor] = first[factor]
        record["number_of_nodes"] = first.get("number_of_nodes", "")
        record["solution_count"] = next(
            (
                row.get(f"{algorithm}_solution_count", "")
                for row in repetitions for algorithm in ALGORITHMS
                if row.get(f"{algorithm}_status") == "ok"
                and row.get(f"{algorithm}_solution_count", "") != ""
            ),
            "",
        )
        record["all_boundary_sets_match"] = all(
            row.get("all_boundary_sets_match") == "True"
            for row in repetitions
            if all(row.get(f"{algorithm}_status") == "ok" for algorithm in ALGORITHMS)
        )
        record["scan_query_exact_match"] = all(
            row.get("scan_query_exact_match") == "True"
            for row in repetitions
            if row.get("rala_c_status") == row.get("rala_q_status") == "ok"
        )
        common = all(
            any(row.get(f"{algorithm}_status") == "ok" for row in repetitions)
            for algorithm in ALGORITHMS
        )
        record["common_completion"] = common
        for algorithm in ALGORITHMS:
            record[f"{algorithm}_completed_repetitions"] = sum(
                row.get(f"{algorithm}_status") == "ok" for row in repetitions
            )
            record[f"{algorithm}_timeout_repetitions"] = sum(
                row.get(f"{algorithm}_status") == "timeout" for row in repetitions
            )
            for timing in ("preprocessing_time", "enumeration_time", "total_time"):
                times = [
                    _number(row.get(f"{algorithm}_{timing}"))
                    for row in repetitions
                    if row.get(f"{algorithm}_status") == "ok"
                ]
                times = [value for value in times if value is not None]
                q1, q3 = _quartiles(times)
                record[f"{algorithm}_median_{timing}"] = median(times) if times else None
                record[f"{algorithm}_{timing}_q1"] = q1
                record[f"{algorithm}_{timing}_q3"] = q3
            completed_row = next(
                (row for row in repetitions if row.get(f"{algorithm}_status") == "ok"), None
            )
            for metric in (
                "recursive_calls", "examined_partial_paths", "accepted_partial_paths",
                "total_pruned", "pruned_by_capacity_lookahead",
                "capacity_levels_examined", "capacity_queries",
                "number_of_capacity_levels", "filtered_shortest_path_runs",
                "filtered_arc_retention_mean", "filtered_arc_retention_minimum",
                "filtered_arc_retention_maximum",
            ):
                record[f"{algorithm}_{metric}"] = (
                    completed_row.get(f"{algorithm}_{metric}", "") if completed_row else ""
                )
        if common:
            record["c_over_q"] = (
                record["rala_c_median_total_time"] / record["rala_q_median_total_time"]
            )
            record["b_over_q"] = (
                record["rala_b_median_total_time"] / record["rala_q_median_total_time"]
            )
        else:
            record["c_over_q"] = record["b_over_q"] = None
        instances.append(record)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(instances[0])
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(instances)

    common = [row for row in instances if row["common_completion"]]
    print(f"instances: {len(instances)}")
    print(f"common completions: {len(common)}")
    print(f"all completed C/Q equivalence checks pass: {all(row['scan_query_exact_match'] for row in common)}")
    print(f"all commonly completed boundary-set checks pass: {all(row['all_boundary_sets_match'] for row in common)}")
    if common:
        for algorithm in ALGORITHMS:
            values = [row[f"{algorithm}_median_total_time"] for row in common]
            print(f"{algorithm}: aggregate mean of instance medians = {mean(values):.6g} s")
        print(f"mean RALA-C/RALA-Q ratio = {mean(row['c_over_q'] for row in common):.4f}")
        print(f"mean RALA-B/RALA-Q ratio = {mean(row['b_over_q'] for row in common):.4f}")
    print(f"instance-level summary: {output_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.input_csv.with_name(args.input_csv.stem + "_instance_summary.csv")
    summarize(args.input_csv.resolve(), output.resolve())


if __name__ == "__main__":
    main()
