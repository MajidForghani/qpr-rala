"""RALA-C: capacity-aware resource look-ahead for the QPRP."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .ncm_2023 import Edge, _PreparedNetwork, _prepare_network
from .rala_b import (_destination_shortest_paths, _destination_widest_paths,
                     _reachability_reduction, _reverse_neighbors)
from .verification import BoundarySetFingerprint


@dataclass(slots=True)
class RALACStatistics:
    preprocessing_time: float = 0.0
    enumeration_time: float = 0.0
    recursive_calls: int = 0
    examined_partial_paths: int = 0
    accepted_partial_paths: int = 0
    pruned_cycles: int = 0
    pruned_by_budget: int = 0
    pruned_by_time: int = 0
    pruned_by_zero_capacity: int = 0
    pruned_basic_unreachable: int = 0
    pruned_basic_zero_capacity: int = 0
    pruned_basic_budget: int = 0
    pruned_basic_time_capacity: int = 0
    pruned_by_capacity_lookahead: int = 0
    capacity_levels_examined: int = 0
    number_of_capacity_levels: int = 0
    filtered_shortest_path_runs: int = 0
    filtered_arc_retention_mean: float = 0.0
    filtered_arc_retention_minimum: float = 0.0
    filtered_arc_retention_maximum: float = 0.0
    removed_arcs_preprocessing: int = 0

    @property
    def pruned_by_basic_lookahead(self) -> int:
        return (self.pruned_basic_unreachable + self.pruned_basic_zero_capacity
                + self.pruned_basic_budget + self.pruned_basic_time_capacity)

    @property
    def total_pruned(self) -> int:
        return (self.pruned_cycles + self.pruned_by_budget + self.pruned_by_time
                + self.pruned_by_zero_capacity + self.pruned_by_basic_lookahead
                + self.pruned_by_capacity_lookahead)

    @property
    def total_time(self) -> float:
        return self.preprocessing_time + self.enumeration_time


@dataclass(frozen=True, slots=True)
class RALACResult:
    solution_count: int
    boundary_set_hash: str
    edge_order: tuple[Edge, ...]
    shortest_lead_to_sink: tuple[float, ...]
    least_cost_to_sink: tuple[float, ...]
    widest_capacity_to_sink: tuple[float, ...]
    capacity_levels: tuple[int, ...]
    filtered_shortest_lead_to_sink: tuple[tuple[float, ...], ...]
    filtered_least_cost_to_sink: tuple[tuple[float, ...], ...]
    statistics: RALACStatistics

    @property
    def number_of_solutions(self) -> int:
        return self.solution_count


def _filtered_destination_shortest_paths(
    network: _PreparedNetwork, sink: int, weights: NDArray[np.int64],
    capacity_level: int, *, directed: bool,
) -> tuple[float, ...]:
    """Reverse Dijkstra in the network containing arcs with M_i >= lambda."""
    predecessors = _reverse_neighbors(network, directed=directed)
    distances = [inf] * len(network.adjacency)
    distances[sink] = 0.0
    heap: list[tuple[float, int]] = [(0.0, sink)]
    while heap:
        distance, node = heappop(heap)
        if distance != distances[node]:
            continue
        for predecessor in predecessors[node]:
            if int(network.capacities[predecessor, node]) < capacity_level:
                continue
            candidate = distance + int(weights[predecessor, node])
            if candidate < distances[predecessor]:
                distances[predecessor] = candidate
                heappush(heap, (candidate, predecessor))
    return tuple(distances)


def _capacity_levels(network: _PreparedNetwork) -> tuple[int, ...]:
    return tuple(sorted({
        int(network.capacities[node, child])
        for node, row in enumerate(network.adjacency)
        for child, _ in row
        if int(network.capacities[node, child]) > 0
    }))


def rala_c(
    adjacency: ArrayLike, capacities: ArrayLike, costs: ArrayLike,
    lead_times: ArrayLike, demand: int, budget: int, time_limit: int, *,
    source: int = 0, sink: int | None = None, directed: bool = False,
) -> RALACResult:
    """Count all lower-boundary vectors using capacity-aware look-ahead."""
    for name, value, positive in (("demand", demand, True),
                                  ("budget", budget, False),
                                  ("time_limit", time_limit, True)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        if (positive and value <= 0) or (not positive and value < 0):
            raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")

    stats = RALACStatistics()
    start = perf_counter()
    network = _prepare_network(adjacency, capacities, costs, lead_times,
                               directed=directed)
    n = len(network.adjacency)
    actual_sink = n - 1 if sink is None else sink
    if (isinstance(source, (bool, np.bool_)) or
            isinstance(actual_sink, (bool, np.bool_)) or
            not isinstance(source, (int, np.integer)) or
            not isinstance(actual_sink, (int, np.integer))):
        raise TypeError("source and sink must be integers")
    source, actual_sink = int(source), int(actual_sink)
    if not (0 <= source < n and 0 <= actual_sink < n):
        raise ValueError("source and sink must be valid node indices")
    if source == actual_sink:
        raise ValueError("source and sink must be different nodes")

    network, stats.removed_arcs_preprocessing = _reachability_reduction(
        network, source, actual_sink, directed=directed)
    shortest_lead = _destination_shortest_paths(
        network, actual_sink, network.lead_times, directed=directed)
    least_cost = _destination_shortest_paths(
        network, actual_sink, network.costs, directed=directed)
    widest_capacity = _destination_widest_paths(
        network, actual_sink, directed=directed)

    levels = _capacity_levels(network)
    filtered_lead = tuple(
        _filtered_destination_shortest_paths(
            network, actual_sink, network.lead_times, level, directed=directed)
        for level in levels)
    filtered_cost = tuple(
        _filtered_destination_shortest_paths(
            network, actual_sink, network.costs, level, directed=directed)
        for level in levels)
    stats.number_of_capacity_levels = len(levels)
    stats.filtered_shortest_path_runs = 2 * len(levels)
    if levels and network.edge_order:
        retentions = [
            sum(int(network.capacities[u, v]) >= level for u, v in network.edge_order)
            / len(network.edge_order)
            for level in levels
        ]
        stats.filtered_arc_retention_mean = sum(retentions) / len(retentions)
        stats.filtered_arc_retention_minimum = min(retentions)
        stats.filtered_arc_retention_maximum = max(retentions)
    stats.preprocessing_time = perf_counter() - start

    solution_count = 0
    fingerprint = BoundarySetFingerprint()
    path_edge_ids: list[int] = []
    visited = [False] * n
    visited[source] = True

    def fails_basic(node: int, cost_q: int, lead_q: int, capacity_q: float) -> bool:
        lead_bound = shortest_lead[node]
        if lead_bound == inf:
            stats.pruned_basic_unreachable += 1
            return True
        attainable = min(capacity_q, widest_capacity[node])
        if attainable == 0:
            stats.pruned_basic_zero_capacity += 1
            return True
        cost_bound = least_cost[node]
        if cost_bound == inf or demand * (cost_q + int(cost_bound)) > budget:
            stats.pruned_basic_budget += 1
            return True
        attainable_int = int(attainable)
        batches = (demand + attainable_int - 1) // attainable_int
        if lead_q + int(lead_bound) + batches > time_limit:
            stats.pruned_basic_time_capacity += 1
            return True
        return False

    def fails_capacity_aware(
        node: int, cost_q: int, lead_q: int, capacity_q: float
    ) -> bool:
        for index in range(bisect_right(levels, capacity_q)):
            stats.capacity_levels_examined += 1
            level = levels[index]
            lead_bound = filtered_lead[index][node]
            cost_bound = filtered_cost[index][node]
            if lead_bound == inf or cost_bound == inf:
                continue
            batches = (demand + level - 1) // level
            if lead_q + int(lead_bound) + batches > time_limit:
                continue
            if demand * (cost_q + int(cost_bound)) > budget:
                continue
            return False
        stats.pruned_by_capacity_lookahead += 1
        return True

    def visit(node: int, cost_q: int, lead_q: int, capacity_q: float) -> None:
        nonlocal solution_count
        stats.recursive_calls += 1
        if node == actual_sink:
            remaining = time_limit - lead_q
            if remaining <= 0 or demand * cost_q > budget:
                return
            alpha = (demand + remaining - 1) // remaining
            if alpha > capacity_q:
                return
            solution_count += 1
            fingerprint.add(path_edge_ids, alpha)
            return

        if fails_basic(node, cost_q, lead_q, capacity_q):
            return
        if fails_capacity_aware(node, cost_q, lead_q, capacity_q):
            return

        for child, edge_id in network.adjacency[node]:
            stats.examined_partial_paths += 1
            if visited[child]:
                stats.pruned_cycles += 1
                continue
            new_cost = cost_q + int(network.costs[node, child])
            if demand * new_cost > budget:
                stats.pruned_by_budget += 1
                continue
            new_lead = lead_q + int(network.lead_times[node, child])
            if new_lead >= time_limit:
                stats.pruned_by_time += 1
                continue
            new_capacity = min(capacity_q, int(network.capacities[node, child]))
            if new_capacity <= 0:
                stats.pruned_by_zero_capacity += 1
                continue
            stats.accepted_partial_paths += 1
            visited[child] = True
            path_edge_ids.append(edge_id)
            visit(child, new_cost, new_lead, new_capacity)
            path_edge_ids.pop()
            visited[child] = False

    enumeration_start = perf_counter()
    visit(source, 0, 0, inf)
    stats.enumeration_time = perf_counter() - enumeration_start
    return RALACResult(
        solution_count, fingerprint.hexdigest(), network.edge_order,
        shortest_lead, least_cost, widest_capacity, levels,
        filtered_lead, filtered_cost, stats)


__all__ = ["RALACResult", "RALACStatistics", "rala_c"]
