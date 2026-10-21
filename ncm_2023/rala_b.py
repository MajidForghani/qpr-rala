"""RALA-B: resource-aware look-ahead with basic destination bounds."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .ncm_2023 import Edge, _PreparedNetwork, _prepare_network
from .verification import BoundarySetFingerprint


@dataclass(slots=True)
class RALABStatistics:
    """Timing and search counters for one RALA-B execution."""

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
    removed_arcs_preprocessing: int = 0

    @property
    def pruned_by_basic_lookahead(self) -> int:
        return (
            self.pruned_basic_unreachable
            + self.pruned_basic_zero_capacity
            + self.pruned_basic_budget
            + self.pruned_basic_time_capacity
        )

    @property
    def total_pruned(self) -> int:
        return (
            self.pruned_cycles
            + self.pruned_by_budget
            + self.pruned_by_time
            + self.pruned_by_zero_capacity
            + self.pruned_by_basic_lookahead
        )

    @property
    def total_time(self) -> float:
        return self.preprocessing_time + self.enumeration_time


@dataclass(frozen=True, slots=True)
class RALABResult:
    """Solution count, look-ahead bounds, and statistics returned by RALA-B."""

    solution_count: int
    boundary_set_hash: str
    edge_order: tuple[Edge, ...]
    shortest_lead_to_sink: tuple[float, ...]
    least_cost_to_sink: tuple[float, ...]
    widest_capacity_to_sink: tuple[float, ...]
    statistics: RALABStatistics

    @property
    def number_of_solutions(self) -> int:
        return self.solution_count


def _reverse_neighbors(
    network: _PreparedNetwork, *, directed: bool
) -> tuple[tuple[int, ...], ...]:
    n = len(network.adjacency)
    if not directed:
        return tuple(tuple(child for child, _ in row) for row in network.adjacency)
    predecessors: list[list[int]] = [[] for _ in range(n)]
    for node, row in enumerate(network.adjacency):
        for child, _ in row:
            predecessors[child].append(node)
    return tuple(tuple(sorted(row)) for row in predecessors)


def _reachability_reduction(
    network: _PreparedNetwork, source: int, sink: int, *, directed: bool
) -> tuple[_PreparedNetwork, int]:
    """Apply the draft's safe forward/backward reachability screening."""
    n = len(network.adjacency)
    reverse = _reverse_neighbors(network, directed=directed)

    def reached(start: int, rows: tuple[tuple[int, ...], ...]) -> list[bool]:
        seen = [False] * n
        seen[start] = True
        stack = [start]
        while stack:
            node = stack.pop()
            for child in rows[node]:
                if not seen[child]:
                    seen[child] = True
                    stack.append(child)
        return seen

    forward_rows = tuple(tuple(child for child, _ in row) for row in network.adjacency)
    forward = reached(source, forward_rows)
    backward = reached(sink, reverse)
    reduced_rows: list[tuple[tuple[int, int], ...]] = []
    retained_edge_ids: set[int] = set()
    for node, row in enumerate(network.adjacency):
        retained = tuple(
            (child, edge_id)
            for child, edge_id in row
            if forward[node] and backward[child]
        )
        reduced_rows.append(retained)
        retained_edge_ids.update(edge_id for _, edge_id in retained)
    reduced = _PreparedNetwork(
        adjacency=tuple(reduced_rows),
        capacities=network.capacities,
        costs=network.costs,
        lead_times=network.lead_times,
        edge_order=network.edge_order,
        edge_index=network.edge_index,
    )
    return reduced, len(network.edge_order) - len(retained_edge_ids)


def _destination_shortest_paths(
    network: _PreparedNetwork,
    sink: int,
    weights: NDArray[np.int64],
    *,
    directed: bool,
) -> tuple[float, ...]:
    """Compute shortest distances to the sink using reverse Dijkstra."""
    predecessors = _reverse_neighbors(network, directed=directed)
    distances = [inf] * len(network.adjacency)
    distances[sink] = 0.0
    heap: list[tuple[float, int]] = [(0.0, sink)]
    while heap:
        distance, node = heappop(heap)
        if distance != distances[node]:
            continue
        for predecessor in predecessors[node]:
            candidate = distance + int(weights[predecessor, node])
            if candidate < distances[predecessor]:
                distances[predecessor] = candidate
                heappush(heap, (candidate, predecessor))
    return tuple(distances)


def _destination_widest_paths(
    network: _PreparedNetwork, sink: int, *, directed: bool
) -> tuple[float, ...]:
    """Compute maximum bottleneck capacities to the sink."""
    predecessors = _reverse_neighbors(network, directed=directed)
    widths = [0.0] * len(network.adjacency)
    widths[sink] = inf
    heap: list[tuple[float, int]] = [(-inf, sink)]
    while heap:
        negative_width, node = heappop(heap)
        width = -negative_width
        if width != widths[node]:
            continue
        for predecessor in predecessors[node]:
            candidate = min(width, int(network.capacities[predecessor, node]))
            if candidate > widths[predecessor]:
                widths[predecessor] = float(candidate)
                heappush(heap, (-candidate, predecessor))
    return tuple(widths)


def rala_b(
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
) -> RALABResult:
    """Count all lower-boundary vectors using basic RALA look-ahead."""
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

    stats = RALABStatistics()
    preprocessing_start = perf_counter()
    network = _prepare_network(
        adjacency, capacities, costs, lead_times, directed=directed
    )
    n = len(network.adjacency)
    actual_sink = n - 1 if sink is None else sink
    if (
        isinstance(source, (bool, np.bool_))
        or isinstance(actual_sink, (bool, np.bool_))
        or not isinstance(source, (int, np.integer))
        or not isinstance(actual_sink, (int, np.integer))
    ):
        raise TypeError("source and sink must be integers")
    source, actual_sink = int(source), int(actual_sink)
    if not (0 <= source < n and 0 <= actual_sink < n):
        raise ValueError("source and sink must be valid node indices")
    if source == actual_sink:
        raise ValueError("source and sink must be different nodes")

    network, stats.removed_arcs_preprocessing = _reachability_reduction(
        network, source, actual_sink, directed=directed
    )

    shortest_lead = _destination_shortest_paths(
        network, actual_sink, network.lead_times, directed=directed
    )
    least_cost = _destination_shortest_paths(
        network, actual_sink, network.costs, directed=directed
    )
    widest_capacity = _destination_widest_paths(
        network, actual_sink, directed=directed
    )
    stats.preprocessing_time = perf_counter() - preprocessing_start

    solution_count = 0
    fingerprint = BoundarySetFingerprint()
    path_edge_ids: list[int] = []
    visited = [False] * n
    visited[source] = True

    def fails_basic_lookahead(
        node: int,
        accumulated_cost: int,
        accumulated_lead: int,
        bottleneck: float,
    ) -> bool:
        lead_bound = shortest_lead[node]
        if lead_bound == inf:
            stats.pruned_basic_unreachable += 1
            return True
        attainable_capacity = min(bottleneck, widest_capacity[node])
        if attainable_capacity == 0:
            stats.pruned_basic_zero_capacity += 1
            return True
        cost_bound = least_cost[node]
        if cost_bound == inf or demand * (accumulated_cost + int(cost_bound)) > budget:
            stats.pruned_basic_budget += 1
            return True
        capacity = int(attainable_capacity)
        batches = (demand + capacity - 1) // capacity
        if accumulated_lead + int(lead_bound) + batches > time_limit:
            stats.pruned_basic_time_capacity += 1
            return True
        return False

    def visit(
        node: int,
        accumulated_cost: int,
        accumulated_lead: int,
        bottleneck: float,
    ) -> None:
        nonlocal solution_count
        stats.recursive_calls += 1
        if node == actual_sink:
            remaining_time = time_limit - accumulated_lead
            if remaining_time <= 0 or demand * accumulated_cost > budget:
                return
            alpha = (demand + remaining_time - 1) // remaining_time
            if alpha > bottleneck:
                return
            solution_count += 1
            fingerprint.add(path_edge_ids, alpha)
            return

        if fails_basic_lookahead(node, accumulated_cost, accumulated_lead, bottleneck):
            return

        for child, edge_id in network.adjacency[node]:
            stats.examined_partial_paths += 1
            if visited[child]:
                stats.pruned_cycles += 1
                continue
            new_cost = accumulated_cost + int(network.costs[node, child])
            if demand * new_cost > budget:
                stats.pruned_by_budget += 1
                continue
            new_lead = accumulated_lead + int(network.lead_times[node, child])
            if new_lead >= time_limit:
                stats.pruned_by_time += 1
                continue
            new_bottleneck = min(bottleneck, int(network.capacities[node, child]))
            if new_bottleneck <= 0:
                stats.pruned_by_zero_capacity += 1
                continue

            stats.accepted_partial_paths += 1
            visited[child] = True
            path_edge_ids.append(edge_id)
            visit(child, new_cost, new_lead, new_bottleneck)
            path_edge_ids.pop()
            visited[child] = False

    enumeration_start = perf_counter()
    visit(source, 0, 0, inf)
    stats.enumeration_time = perf_counter() - enumeration_start

    return RALABResult(
        solution_count=solution_count,
        boundary_set_hash=fingerprint.hexdigest(),
        edge_order=network.edge_order,
        shortest_lead_to_sink=shortest_lead,
        least_cost_to_sink=least_cost,
        widest_capacity_to_sink=widest_capacity,
        statistics=stats,
    )


__all__ = ["RALABResult", "RALABStatistics", "rala_b"]
