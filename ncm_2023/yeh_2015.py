"""Faithful DFS of Yeh (2015), with terminal filtering for the later budget model.

Yeh's original algorithm enumerates all simple (d,T)-quickest paths and prunes
a partial path P as soon as

    L(P) + ceil(d / W(P)) > T.

The 2015 problem has no budget.  To use the method as an exact comparator for
the later (d,T,b) problem, this implementation preserves Yeh's original search
tree and filters a completed (d,T)-quickest path at the destination whenever
``d * C(P) > b``.  It deliberately does not prune a prefix by cost; doing so
would incorporate the defining NCM-2023 extension and would cease to be an
independent implementation of the 2015 search.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

from .ncm_2023 import Edge, _prepare_network
from .verification import BoundarySetFingerprint


@dataclass(slots=True)
class Yeh2015Statistics:
    preprocessing_time: float = 0.0
    enumeration_time: float = 0.0
    recursive_calls: int = 0
    examined_partial_paths: int = 0
    accepted_partial_paths: int = 0
    pruned_cycles: int = 0
    pruned_by_time_capacity: int = 0
    completed_dt_quickest_paths: int = 0
    rejected_by_budget_at_sink: int = 0

    @property
    def total_time(self) -> float:
        return self.preprocessing_time + self.enumeration_time

    @property
    def total_pruned(self) -> int:
        return (
            self.pruned_cycles
            + self.pruned_by_time_capacity
            + self.rejected_by_budget_at_sink
        )


@dataclass(frozen=True, slots=True)
class Yeh2015Result:
    solution_count: int
    boundary_set_hash: str
    edge_order: tuple[Edge, ...]
    statistics: Yeh2015Statistics

    @property
    def number_of_solutions(self) -> int:
        return self.solution_count


def yeh_2015_budget_filtered(
    adjacency: ArrayLike,
    capacities: ArrayLike,
    costs: ArrayLike,
    lead_times: ArrayLike,
    demand: int,
    budget: int,
    time_limit: int,
    *,
    source: int = 0,
    sink: int | None = None,
    directed: bool = False,
) -> Yeh2015Result:
    """Count exact (d,T,b) vectors using Yeh's original time-capacity DFS.

    Budget infeasibility is tested only at the sink so that the generated
    search tree remains the one defined by Yeh (2015).
    """
    for name, value, positive in (
        ("demand", demand, True),
        ("budget", budget, False),
        ("time_limit", time_limit, True),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        if (positive and value <= 0) or (not positive and value < 0):
            qualifier = "positive" if positive else "nonnegative"
            raise ValueError(f"{name} must be {qualifier}")

    stats = Yeh2015Statistics()
    start = perf_counter()
    network = _prepare_network(
        adjacency, capacities, costs, lead_times, directed=directed
    )
    number_of_nodes = len(network.adjacency)
    actual_sink = number_of_nodes - 1 if sink is None else sink
    if (
        isinstance(source, (bool, np.bool_))
        or isinstance(actual_sink, (bool, np.bool_))
        or not isinstance(source, (int, np.integer))
        or not isinstance(actual_sink, (int, np.integer))
    ):
        raise TypeError("source and sink must be integers")
    source, actual_sink = int(source), int(actual_sink)
    if not (0 <= source < number_of_nodes and 0 <= actual_sink < number_of_nodes):
        raise ValueError("source and sink must be valid node indices")
    if source == actual_sink:
        raise ValueError("source and sink must be different nodes")
    stats.preprocessing_time = perf_counter() - start

    solution_count = 0
    fingerprint = BoundarySetFingerprint()
    path_edge_ids: list[int] = []
    visited = [False] * number_of_nodes
    visited[source] = True

    def visit(node: int, path_cost: int, path_lead: int, bottleneck: float) -> None:
        nonlocal solution_count
        stats.recursive_calls += 1
        for child, edge_id in network.adjacency[node]:
            stats.examined_partial_paths += 1
            if visited[child]:
                stats.pruned_cycles += 1
                continue

            new_lead = path_lead + int(network.lead_times[node, child])
            new_bottleneck = min(bottleneck, int(network.capacities[node, child]))
            capacity = int(new_bottleneck)
            transmission_time = new_lead + (demand + capacity - 1) // capacity
            if transmission_time > time_limit:
                stats.pruned_by_time_capacity += 1
                continue

            new_cost = path_cost + int(network.costs[node, child])
            stats.accepted_partial_paths += 1
            if child == actual_sink:
                stats.completed_dt_quickest_paths += 1
                if demand * new_cost <= budget:
                    solution_count += 1
                    alpha = (demand + (time_limit - new_lead) - 1) // (time_limit - new_lead)
                    fingerprint.add(path_edge_ids + [edge_id], alpha)
                else:
                    stats.rejected_by_budget_at_sink += 1
                continue

            visited[child] = True
            path_edge_ids.append(edge_id)
            visit(child, new_cost, new_lead, new_bottleneck)
            path_edge_ids.pop()
            visited[child] = False

    enumeration_start = perf_counter()
    visit(source, 0, 0, inf)
    stats.enumeration_time = perf_counter() - enumeration_start
    return Yeh2015Result(solution_count, fingerprint.hexdigest(), network.edge_order, stats)


__all__ = ["Yeh2015Result", "Yeh2015Statistics", "yeh_2015_budget_filtered"]

