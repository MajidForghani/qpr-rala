"""Run the frozen Janos-US-CA and Giul39 benchmark study.

The output is checkpointed after every algorithm run.  Restarting this script
continues from the last completed run after a shutdown or interruption.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
from dataclasses import fields
from pathlib import Path

import numpy as np

from established_common import ALGORITHMS, run_isolated, scan_query_match
from generate_established_instances import main as generate_instances
from ncm_2023.ncm_2023 import NCMStatistics
from ncm_2023.rala_b import RALABStatistics
from ncm_2023.rala_c import RALACStatistics
from ncm_2023.rala_q import RALAQStatistics
from ncm_2023.sndlib_instances import record_to_arguments
from ncm_2023.yeh_2015 import Yeh2015Statistics


STATISTICS = {
    "yeh_2015": Yeh2015Statistics,
    "ncm_2023": NCMStatistics,
    "rala_b": RALABStatistics,
    "rala_c": RALACStatistics,
    "rala_q": RALAQStatistics,
}
ALGORITHM_NAMES = tuple(ALGORITHMS)


def _fieldnames():
    columns = [
        "instance_id", "instance_sha256", "topology", "pair_index", "source",
        "source_name", "sink", "sink_name", "distance_class", "hop_distance",
        "multiplicity_class", "shortest_path_count", "edge_connectivity",
        "route_multiplicity_score", "degree_class", "source_degree", "sink_degree",
        "operating_regime", "demand", "budget", "time_limit", "algorithm",
        "timing_repetition", "execution_position", "status", "external_elapsed",
        "error_message", "solution_count", "boundary_set_hash", "edge_order_hash", "wall_time",
        "total_time", "total_pruned",
    ]
    metric_names = set()
    for cls in STATISTICS.values():
        metric_names.update(field.name for field in fields(cls))
    columns.extend(sorted(metric_names - set(columns)))
    return columns


def run(
    output: Path,
    *,
    timing_repetitions: int = 3,
    timeout_seconds: float = 120.0,
    instance_limit: int | None = None,
    instance_indices: tuple[int, ...] | None = None,
) -> None:
    root = Path(__file__).resolve().parent
    manifest = root / "instances" / "sndlib_established_54.jsonl"
    if not manifest.exists():
        generate_instances()
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    manifest_sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if instance_indices is not None:
        records = [records[index] for index in instance_indices]
    elif instance_limit is not None:
        records = records[:instance_limit]
    configuration = {
        "design": "frozen_sndlib_established_54",
        "manifest": manifest.name,
        "manifest_sha256": manifest_sha256,
        "algorithms": list(ALGORITHM_NAMES),
        "timing_repetitions": timing_repetitions,
        "timeout_seconds": timeout_seconds,
        "instance_indices": list(instance_indices) if instance_indices is not None else None,
        "execution_order": "deterministic cyclic rotation by instance and repetition",
        "timeout_repetition_policy": "one censored timeout; later repetitions skipped",
        "topology_use": "undirected",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    config_path = output.with_suffix(".config.json")
    columns = _fieldnames()
    completed = set()
    known_timeouts: set[tuple[str, str]] = set()
    if output.exists():
        stored = json.loads(config_path.read_text(encoding="utf-8"))
        if stored.get("experiment") != configuration:
            raise RuntimeError("existing output uses a different experiment configuration; choose a new filename")
        with output.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != columns:
                raise RuntimeError("existing output has an incompatible header")
            existing_rows = list(reader)
            completed = {
                (row["instance_id"], row["algorithm"], int(row["timing_repetition"]))
                for row in existing_rows
            }
            known_timeouts = {
                (row["instance_id"], row["algorithm"])
                for row in existing_rows if row["status"] == "timeout"
            }
    else:
        with output.open("w", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=columns).writeheader()
        config_path.write_text(json.dumps({
            "experiment": configuration,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
        }, indent=2), encoding="utf-8")

    with output.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        for instance_index, record in enumerate(records):
            arguments = record_to_arguments(record)
            for repetition in range(1, timing_repetitions + 1):
                shift = (instance_index * timing_repetitions + repetition - 1) % len(ALGORITHM_NAMES)
                order = ALGORITHM_NAMES[shift:] + ALGORITHM_NAMES[:shift]
                for position, name in enumerate(order, start=1):
                    key = (record["instance_id"], name, repetition)
                    if key in completed:
                        continue
                    if (record["instance_id"], name) in known_timeouts:
                        status = "skipped_after_timeout"
                        payload = {"error_message": "not repeated after an earlier timeout"}
                        elapsed = 0.0
                    else:
                        status, payload, elapsed = run_isolated(name, arguments, timeout_seconds)
                        if status == "timeout":
                            known_timeouts.add((record["instance_id"], name))
                    row = {column: "" for column in columns}
                    for column in (
                        "instance_id", "topology", "pair_index", "source", "source_name",
                        "sink", "sink_name", "distance_class", "hop_distance",
                        "multiplicity_class", "shortest_path_count", "edge_connectivity",
                        "route_multiplicity_score", "degree_class", "source_degree",
                        "sink_degree", "operating_regime", "demand", "budget", "time_limit",
                    ):
                        row[column] = record[column]
                    row.update({
                        "instance_sha256": record["sha256"],
                        "algorithm": name,
                        "timing_repetition": repetition,
                        "execution_position": position,
                        "status": status,
                        "external_elapsed": elapsed,
                    })
                    if status == "ok":
                        for metric, value in payload.items():
                            if metric in row:
                                row[metric] = value
                    else:
                        row["error_message"] = payload["error_message"]
                    writer.writerow(row)
                    stream.flush()
                    completed.add(key)
                    print(f"{record['instance_id']}: {name}, repetition {repetition}: {status}")

    # A separate deterministic validation file avoids confusing correctness
    # checks with timing observations.
    validate_results(output)


def validate_results(output: Path) -> None:
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    grouped = {}
    for row in rows:
        grouped.setdefault((row["instance_id"], int(row["timing_repetition"])), {})[row["algorithm"]] = row
    validation = []
    for (instance_id, repetition), group in sorted(grouped.items()):
        completed = {name: row for name, row in group.items() if row["status"] == "ok"}
        counts = {row["solution_count"] for row in completed.values()}
        hashes = {row["boundary_set_hash"] for row in completed.values()}
        item = {
            "instance_id": instance_id,
            "timing_repetition": repetition,
            "completed_algorithms": sorted(completed),
            "all_completed_solution_counts_match": len(counts) <= 1,
            "all_completed_boundary_sets_match": len(hashes) <= 1,
            "rala_c_q_deterministic_match": "",
        }
        if "rala_c" in completed and "rala_q" in completed:
            ignored = {
                "algorithm", "timing_repetition", "execution_position", "status",
                "external_elapsed", "wall_time", "total_time", "preprocessing_time",
                "enumeration_time", "capacity_levels_examined", "capacity_queries",
                "cost_binary_searches", "envelope_lookups", "error_message",
            }
            common = (set(completed["rala_c"]) & set(completed["rala_q"])) - ignored
            metric_names = {
                name for name in common
                if name in {"solution_count", "boundary_set_hash", "edge_order_hash", "total_pruned"}
                or name.endswith("paths") or name.startswith("pruned_")
                or name in {"recursive_calls", "filtered_shortest_path_runs", "number_of_capacity_levels"}
            }
            item["rala_c_q_deterministic_match"] = all(
                completed["rala_c"][name] == completed["rala_q"][name] for name in metric_names
            )
        validation.append(item)
    path = output.with_name(output.stem + "_validation.json")
    path.write_text(json.dumps(validation, indent=2), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent
    run(root / "results" / "established_study_54.csv")


if __name__ == "__main__":
    main()
