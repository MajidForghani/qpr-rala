"""Isolated execution utilities for the five-algorithm SNDlib comparison."""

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
from ncm_2023.yeh_2015 import yeh_2015_budget_filtered


ALGORITHMS = {
    "yeh_2015": yeh_2015_budget_filtered,
    "ncm_2023": ncm_2023,
    "rala_b": rala_b,
    "rala_c": rala_c,
    "rala_q": rala_q,
}


def _worker(name, arguments, connection):
    try:
        gc.disable()
        start = perf_counter()
        result = ALGORITHMS[name](**arguments)
        wall_time = perf_counter() - start
        statistics = result.statistics
        metrics = {
            "solution_count": result.number_of_solutions,
            "boundary_set_hash": result.boundary_set_hash,
            "edge_order_hash": hashlib.sha256(repr(result.edge_order).encode("ascii")).hexdigest(),
            "wall_time": wall_time,
            "total_time": statistics.total_time,
            "total_pruned": statistics.total_pruned,
        }
        metrics.update({field.name: getattr(statistics, field.name) for field in fields(statistics)})
        connection.send(("ok", metrics))
    except Exception as error:  # pragma: no cover
        connection.send(("error", {"error_message": f"{type(error).__name__}: {error}"}))
    finally:
        connection.close()


def run_isolated(name: str, arguments: dict, timeout_seconds: float):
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


def scan_query_match(c_metrics: dict, q_metrics: dict) -> bool:
    ignored = {
        "wall_time", "total_time", "preprocessing_time", "enumeration_time",
        "capacity_levels_examined", "capacity_queries", "cost_binary_searches",
        "envelope_lookups",
    }
    common = (set(c_metrics) & set(q_metrics)) - ignored
    return all(c_metrics[name] == q_metrics[name] for name in common)


__all__ = ["ALGORITHMS", "run_isolated", "scan_query_match"]
