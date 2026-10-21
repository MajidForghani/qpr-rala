"""Shared isolated-run utilities for the RALA-B/C/Q experiments."""

from __future__ import annotations

import gc
import hashlib
import multiprocessing as mp
from dataclasses import fields
from time import perf_counter

from ncm_2023.ncm_2023 import ncm_2023
from ncm_2023.rala_b import rala_b
from ncm_2023.rala_c import rala_c
from ncm_2023.rala_q import rala_q


ALGORITHMS = {
    "ncm_2023": ncm_2023,
    "rala_b": rala_b,
    "rala_c": rala_c,
    "rala_q": rala_q,
}


def _worker(name, arguments, connection):
    try:
        gc.disable()
        wall_start = perf_counter()
        result = ALGORITHMS[name](**arguments)
        wall_time = perf_counter() - wall_start
        statistics = result.statistics
        metrics = {
            "solution_count": result.number_of_solutions,
            "boundary_set_hash": result.boundary_set_hash,
            "edge_order_hash": hashlib.sha256(
                repr(result.edge_order).encode("ascii")
            ).hexdigest(),
            "wall_time": wall_time,
            "total_time": statistics.total_time,
            "total_pruned": statistics.total_pruned,
            "pruned_by_basic_lookahead": getattr(
                statistics, "pruned_by_basic_lookahead", 0
            ),
        }
        metrics.update(
            {field.name: getattr(statistics, field.name) for field in fields(statistics)}
        )
        connection.send(("ok", metrics))
    except Exception as error:  # pragma: no cover - exercised by worker failures
        connection.send(("error", {"error_message": f"{type(error).__name__}: {error}"}))
    finally:
        connection.close()


def run_isolated(name: str, arguments: dict, timeout_seconds: float):
    """Run one solver in a spawned process and return status, metrics, elapsed."""
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(name, arguments, child))
    start = perf_counter()
    process.start()
    child.close()
    ready = mp.connection.wait((parent, process.sentinel), timeout=timeout_seconds)
    elapsed = perf_counter() - start
    if parent in ready or parent.poll():
        try:
            status, payload = parent.recv()
        except EOFError:
            status, payload = "error", {"error_message": "worker closed its result pipe unexpectedly"}
        process.join()
        parent.close()
        return status, payload, elapsed
    if process.sentinel in ready:
        code = process.exitcode
        process.join()
        parent.close()
        return "error", {"error_message": f"worker exited with code {code}"}, elapsed
    process.terminate()
    process.join()
    parent.close()
    return "timeout", {"error_message": f"exceeded {timeout_seconds:g} seconds"}, elapsed


def exact_scan_query_match(c_metrics: dict, q_metrics: dict) -> bool:
    """Verify the deterministic consequences of exact RALA-C/Q equivalence."""
    names = (
        "solution_count",
        "boundary_set_hash",
        "edge_order_hash",
        "recursive_calls",
        "examined_partial_paths",
        "accepted_partial_paths",
        "pruned_cycles",
        "pruned_by_budget",
        "pruned_by_time",
        "pruned_by_zero_capacity",
        "pruned_basic_unreachable",
        "pruned_basic_zero_capacity",
        "pruned_basic_budget",
        "pruned_basic_time_capacity",
        "pruned_by_capacity_lookahead",
        "number_of_capacity_levels",
        "filtered_shortest_path_runs",
        "filtered_arc_retention_mean",
        "filtered_arc_retention_minimum",
        "filtered_arc_retention_maximum",
        "removed_arcs_preprocessing",
    )
    return all(c_metrics.get(name) == q_metrics.get(name) for name in names)


__all__ = ["ALGORITHMS", "exact_scan_query_match", "run_isolated"]
