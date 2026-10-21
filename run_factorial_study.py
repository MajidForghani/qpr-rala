"""Generate and solve the controlled factorial RALA-B/C/Q experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
from dataclasses import fields
from itertools import permutations
from pathlib import Path

import numpy as np

from benchmark_common import ALGORITHMS, exact_scan_query_match, run_isolated
from generate_controlled_manifest import generate as generate_manifest
from ncm_2023.factorial_instances import (
    generate_controlled_qpr_instance,
    iter_factorial_cells,
)
from ncm_2023.ncm_2023 import NCMStatistics
from ncm_2023.rala_b import RALABStatistics
from ncm_2023.rala_c import RALACStatistics
from ncm_2023.rala_q import RALAQStatistics
from ncm_2023.verification import instance_sha256


STATISTICS = {
    "ncm_2023": NCMStatistics,
    "rala_b": RALABStatistics,
    "rala_c": RALACStatistics,
    "rala_q": RALAQStatistics,
}
ORDERS = tuple(permutations(ALGORITHMS))


def _derive_seed(master_seed: int, cell_index: int) -> int:
    sequence = np.random.SeedSequence([int(master_seed), int(cell_index)])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def _columns():
    result = [
        "cell_id", "cell_index", "instance_seed", "instance_sha256", "timing_repetition",
        "size", "density", "capacity_level_count", "capacity_shape",
        "demand_tightness", "time_tightness", "budget_tightness",
        "number_of_nodes", "number_of_edges", "realized_average_degree",
        "generation_attempts", "original_source", "original_sink",
        "source_sink_distance", "source_degree", "sink_degree",
        "minimum_degree", "maximum_degree",
        "realized_capacity_level_count", "capacity_coefficient_of_variation",
        "demand", "budget", "time_limit", "reference_path_hops",
        "reference_capacity", "reference_unit_cost", "reference_lead_time",
        "reference_total_time", "execution_order", "scan_query_exact_match",
        "all_solution_counts_match", "all_boundary_sets_match",
    ]
    for name in ALGORITHMS:
        result.extend((f"{name}_status", f"{name}_external_elapsed", f"{name}_error_message"))
        metric_names = {
            "solution_count", "boundary_set_hash", "edge_order_hash", "wall_time", "total_time",
            "total_pruned", "pruned_by_basic_lookahead",
            *(field.name for field in fields(STATISTICS[name])),
        }
        result.extend(f"{name}_{metric}" for metric in sorted(metric_names))
    return result


def run(output: Path, design: str, design_replicates: int, timing_repetitions: int,
        timeout: float, master_seed: int, limit: int | None):
    fieldnames = _columns()
    output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    frozen_manifest = root / "instances" / "controlled_random_1080.jsonl"
    frozen_digests: dict[str, str] = {}
    manifest_digest = ""
    if design == "oa27" and design_replicates == 10 and master_seed == 20261014:
        if not frozen_manifest.exists():
            generate_manifest(frozen_manifest)
        manifest_bytes = frozen_manifest.read_bytes()
        manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
        frozen_records = [json.loads(line) for line in manifest_bytes.splitlines()]
        frozen_digests = {
            str(record["cell_id"]): str(record["instance_sha256"])
            for record in frozen_records
        }
        if len(frozen_digests) != 1080:
            raise RuntimeError("the frozen controlled manifest must contain 1,080 unique instances")
    configuration = {
        "constraint_design": design,
        "design_replicates": design_replicates,
        "timing_repetitions": timing_repetitions,
        "timeout_seconds": timeout,
        "master_seed": master_seed,
        "seed_rule": "NumPy SeedSequence([master_seed, zero_based_cell_index])",
        "timeout_repetition_policy": "one censored timeout; later repetitions skipped",
        "terminal_rule": "uniform oriented pair among all diametral node pairs",
        "time_slack_levels": {"tight": 0.50, "moderate": 1.00, "loose": 2.00},
        "budget_slack_levels": {"tight": 0.50, "moderate": 1.00, "loose": 2.00},
        "solution_count_role": "measured response; classified after solving",
        "size_levels": {"small": 60, "medium": 80, "large": 100},
        "target_average_degrees": {"sparse": 4.0, "medium": 6.0, "dense": 8.0},
        "capacity_level_counts": [4, 8, 16, 32],
        "frozen_instance_manifest": frozen_manifest.name if frozen_digests else None,
        "frozen_manifest_sha256": manifest_digest or None,
    }
    config_path = output.with_suffix(".config.json")
    checkpoint_path = output.with_suffix(".checkpoint.json")
    completed = set()
    known_timeouts: set[tuple[str, str]] = set()
    if output.exists():
        if not config_path.exists():
            raise RuntimeError("configuration file is missing; use a new output name")
        stored = json.loads(config_path.read_text(encoding="utf-8"))
        if stored.get("experiment") != configuration:
            raise RuntimeError("existing output uses a different experiment configuration")
        with output.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != fieldnames:
                raise RuntimeError("existing output has an incompatible header")
            existing_rows = list(reader)
            completed = {(row["cell_id"], int(row["timing_repetition"])) for row in existing_rows}
            known_timeouts = {
                (row["cell_id"], algorithm)
                for row in existing_rows for algorithm in ALGORITHMS
                if row.get(f"{algorithm}_status") == "timeout"
            }
    else:
        with output.open("w", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=fieldnames).writeheader()
        config_path.write_text(
            json.dumps({
                "experiment": configuration,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "platform": platform.platform(),
                "processor": platform.processor(),
                "logical_cpu_count": os.cpu_count(),
            }, indent=2),
            encoding="utf-8",
        )

    cells = iter_factorial_cells(constraint_design=design, replicates=design_replicates)
    with output.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        for cell_index, cell in enumerate(cells):
            if limit is not None and cell_index >= limit:
                return
            seed = _derive_seed(master_seed, cell_index)
            instance = generate_controlled_qpr_instance(cell, seed=seed)
            arguments = instance.as_ncm_kwargs()
            digest = instance_sha256(arguments)
            if frozen_digests and frozen_digests.get(cell.cell_id) != digest:
                raise RuntimeError(f"frozen-instance digest mismatch for {cell.cell_id}")
            for timing_repetition in range(1, timing_repetitions + 1):
                key = (cell.cell_id, timing_repetition)
                if key in completed:
                    continue
                order = ORDERS[(cell_index * timing_repetitions + timing_repetition - 1) % len(ORDERS)]
                checkpoint = None
                if checkpoint_path.exists():
                    candidate = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                    if candidate.get("cell_id") == cell.cell_id and int(candidate.get("timing_repetition", -1)) == timing_repetition:
                        checkpoint = candidate
                row = (
                    checkpoint["row"] if checkpoint is not None
                    else {column: "" for column in fieldnames}
                )
                row.update({
                    "cell_id": cell.cell_id,
                    "cell_index": cell_index,
                    "instance_seed": seed,
                    "instance_sha256": digest,
                    "timing_repetition": timing_repetition,
                    "size": cell.size,
                    "density": cell.density,
                    "capacity_level_count": cell.capacity_level_count,
                    "capacity_shape": cell.capacity_shape,
                    "demand_tightness": cell.demand_tightness,
                    "time_tightness": cell.time_tightness,
                    "budget_tightness": cell.budget_tightness,
                    "number_of_nodes": instance.number_of_nodes,
                    "number_of_edges": instance.number_of_edges,
                    "realized_average_degree": instance.realized_average_degree,
                    "generation_attempts": instance.generation_attempts,
                    "original_source": instance.original_source,
                    "original_sink": instance.original_sink,
                    "source_sink_distance": instance.source_sink_distance,
                    "source_degree": instance.source_degree,
                    "sink_degree": instance.sink_degree,
                    "minimum_degree": instance.minimum_degree,
                    "maximum_degree": instance.maximum_degree,
                    "realized_capacity_level_count": len(instance.realized_capacity_levels),
                    "capacity_coefficient_of_variation": instance.capacity_coefficient_of_variation,
                    "demand": instance.demand,
                    "budget": instance.budget,
                    "time_limit": instance.time_limit,
                    "reference_path_hops": len(instance.reference_path) - 1,
                    "reference_capacity": instance.reference_capacity,
                    "reference_unit_cost": instance.reference_unit_cost,
                    "reference_lead_time": instance.reference_lead_time,
                    "reference_total_time": instance.reference_total_time,
                    "execution_order": ">".join(order),
                })
                collected = checkpoint.get("collected", {}) if checkpoint else {}
                finished_algorithms = set(checkpoint.get("finished_algorithms", ())) if checkpoint else set()
                for name in order:
                    if name in finished_algorithms:
                        continue
                    if (cell.cell_id, name) in known_timeouts:
                        status = "skipped_after_timeout"
                        payload = {"error_message": "not repeated after an earlier timeout"}
                        elapsed = 0.0
                    else:
                        status, payload, elapsed = run_isolated(name, arguments, timeout)
                        if status == "timeout":
                            known_timeouts.add((cell.cell_id, name))
                    row[f"{name}_status"] = status
                    row[f"{name}_external_elapsed"] = elapsed
                    if status == "ok":
                        collected[name] = payload
                        for metric, value in payload.items():
                            column = f"{name}_{metric}"
                            if column in row:
                                row[column] = value
                    else:
                        row[f"{name}_error_message"] = payload["error_message"]
                    finished_algorithms.add(name)
                    checkpoint_path.write_text(json.dumps({
                        "cell_id": cell.cell_id,
                        "timing_repetition": timing_repetition,
                        "row": row,
                        "collected": collected,
                        "finished_algorithms": sorted(finished_algorithms),
                    }), encoding="utf-8")
                if "rala_c" in collected and "rala_q" in collected:
                    row["scan_query_exact_match"] = exact_scan_query_match(
                        collected["rala_c"], collected["rala_q"]
                    )
                if len(collected) == len(ALGORITHMS):
                    row["all_solution_counts_match"] = len(
                        {metrics["solution_count"] for metrics in collected.values()}
                    ) == 1
                    row["all_boundary_sets_match"] = len(
                        {metrics["boundary_set_hash"] for metrics in collected.values()}
                    ) == 1
                writer.writerow(row)
                stream.flush()
                if checkpoint_path.exists():
                    checkpoint_path.unlink()
                print(f"completed {cell.cell_id}, timing repetition {timing_repetition}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/factorial_ralaq.csv"))
    parser.add_argument("--design", choices=("pilot36", "oa27", "full"), default="oa27")
    parser.add_argument("--design-replicates", type=int, default=10)
    parser.add_argument("--timing-repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--master-seed", type=int, default=20261014)
    parser.add_argument("--limit", type=int, default=None, help="pilot: number of design cells")
    args = parser.parse_args()
    run(args.output.resolve(), args.design, args.design_replicates,
        args.timing_repetitions, args.timeout, args.master_seed, args.limit)


if __name__ == "__main__":
    main()
