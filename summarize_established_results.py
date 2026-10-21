"""Create instance- and group-level summaries for the SNDlib experiment."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


ALGORITHMS = ("yeh_2015", "ncm_2023", "rala_b", "rala_c", "rala_q")


def _quartiles(values: list[float]) -> tuple[float | str, float | str]:
    if not values:
        return "", ""
    ordered = sorted(values)
    def percentile(p: float) -> float:
        position = (len(ordered) - 1) * p
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] * (1 - fraction) + ordered[upper] * fraction
    return percentile(0.25), percentile(0.75)


def summarize(source: Path) -> tuple[Path, Path]:
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError("the result file is empty")
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["instance_id"], row["algorithm"])].append(row)
    metadata = {}
    for row in rows:
        metadata.setdefault(row["instance_id"], row)
    instances = []
    for instance_id in sorted(metadata):
        first = metadata[instance_id]
        record = {name: first[name] for name in (
            "instance_id", "topology", "pair_index", "source", "source_name",
            "sink", "sink_name", "distance_class", "hop_distance",
            "multiplicity_class", "shortest_path_count", "edge_connectivity",
            "degree_class", "source_degree", "sink_degree", "operating_regime",
            "demand", "budget", "time_limit",
        )}
        counts = set()
        hashes = set()
        for algorithm in ALGORITHMS:
            values = grouped.get((instance_id, algorithm), [])
            completed = [row for row in values if row["status"] == "ok"]
            record[f"{algorithm}_completed_repetitions"] = len(completed)
            record[f"{algorithm}_timeout_repetitions"] = sum(row["status"] == "timeout" for row in values)
            for timing in ("preprocessing_time", "enumeration_time", "total_time"):
                times = [float(row[timing]) for row in completed if row[timing]]
                q1, q3 = _quartiles(times)
                record[f"{algorithm}_median_{timing}"] = median(times) if times else ""
                record[f"{algorithm}_{timing}_q1"] = q1
                record[f"{algorithm}_{timing}_q3"] = q3
            if completed:
                counts.add(completed[0]["solution_count"])
                hashes.add(completed[0]["boundary_set_hash"])
        record["completed_solution_counts_match"] = len(counts) <= 1
        record["completed_boundary_sets_match"] = len(hashes) <= 1
        if record["rala_c_median_total_time"] != "" and record["rala_q_median_total_time"] != "":
            record["rala_c_over_rala_q"] = (
                record["rala_c_median_total_time"] / record["rala_q_median_total_time"]
            )
        else:
            record["rala_c_over_rala_q"] = ""
        instances.append(record)
    instance_path = source.with_name(source.stem + "_instance_summary.csv")
    with instance_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(instances[0]))
        writer.writeheader()
        writer.writerows(instances)

    group_rows = []
    for topology in sorted({row["topology"] for row in instances}):
        for regime in sorted({row["operating_regime"] for row in instances}):
            subset = [row for row in instances if row["topology"] == topology and row["operating_regime"] == regime]
            entry = {"topology": topology, "operating_regime": regime, "instances": len(subset)}
            for algorithm in ALGORITHMS:
                times = [row[f"{algorithm}_median_total_time"] for row in subset if row[f"{algorithm}_median_total_time"] != ""]
                entry[f"{algorithm}_completed_instances"] = len(times)
                entry[f"{algorithm}_median_of_instance_medians"] = median(times) if times else ""
            group_rows.append(entry)
    group_path = source.with_name(source.stem + "_group_summary.csv")
    with group_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(group_rows[0]))
        writer.writeheader()
        writer.writerows(group_rows)
    print(f"Instance summary: {instance_path}")
    print(f"Group summary: {group_path}")
    return instance_path, group_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    summarize(root / "results" / "established_study_54.csv")
