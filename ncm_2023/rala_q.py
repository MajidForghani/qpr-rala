"""RALA-Q: exact indexed evaluation of the RALA-C capacity-aware test."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import inf
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

from .ncm_2023 import Edge, _prepare_network
from .rala_b import (
    _destination_shortest_paths,
    _destination_widest_paths,
    _reachability_reduction,
)
from .rala_c import _capacity_levels, _filtered_destination_shortest_paths
from .verification import BoundarySetFingerprint


@dataclass(slots=True)
class RALAQStatistics:
    """Timing, search, and indexed-query counters for one RALA-Q run."""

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
    capacity_queries: int = 0
    cost_binary_searches: int = 0
    envelope_lookups: int = 0
    number_of_capacity_levels: int = 0
    filtered_shortest_path_runs: int = 0
    filtered_arc_retention_mean: float = 0.0
    filtered_arc_retention_minimum: float = 0.0
    filtered_arc_retention_maximum: float = 0.0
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
            + self.pruned_by_capacity_lookahead
        )

    @property
    def total_time(self) -> float:
        return self.preprocessing_time + self.enumeration_time


@dataclass(frozen=True, slots=True)
class RALAQResult:
    solution_count: int
    boundary_set_hash: str
    edge_order: tuple[Edge, ...]
    shortest_lead_to_sink: tuple[float, ...]
    least_cost_to_sink: tuple[float, ...]
    widest_capacity_to_sink: tuple[float, ...]
    capacity_levels: tuple[int, ...]
    filtered_shortest_lead_to_sink: tuple[tuple[float, ...], ...]
    filtered_least_cost_to_sink: tuple[tuple[float, ...], ...]
    adjusted_time_bounds: tuple[tuple[float, ...], ...]
    prefix_minimum_envelopes: tuple[tuple[float, ...], ...]
    statistics: RALAQStatistics

    @property
    def number_of_solutions(self) -> int:
        return self.solution_count


def _node_major_rows(
    level_major: tuple[tuple[float, ...], ...], number_of_nodes: int
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(level_major[index][node] for index in range(len(level_major)))
        for node in range(number_of_nodes)
    )


def _query_tables(
    levels: tuple[int, ...],
    filtered_lead: tuple[tuple[float, ...], ...],
    number_of_nodes: int,
    demand: int,
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
    """Return node-major phi and prefix-minimum rows."""
    adjusted_rows: list[tuple[float, ...]] = []
    envelope_rows: list[tuple[float, ...]] = []
    for node in range(number_of_nodes):
        adjusted: list[float] = []
        envelope: list[float] = []
        current = inf
        for index, level in enumerate(levels):
            lead_bound = filtered_lead[index][node]
            value = (
                inf
                if lead_bound == inf
                else lead_bound + (demand + level - 1) // level
            )
            adjusted.append(value)
            current = min(current, value)
            envelope.append(current)
        adjusted_rows.append(tuple(adjusted))
        envelope_rows.append(tuple(envelope))
    return tuple(adjusted_rows), tuple(envelope_rows)


def rala_q(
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
) -> RALAQResult:
    """Count all lower-boundary vectors using the exact RALA-Q query."""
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

    stats = RALAQStatistics()
    start = perf_counter()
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

    levels = _capacity_levels(network)
    filtered_lead = tuple(
        _filtered_destination_shortest_paths(
            network, actual_sink, network.lead_times, level, directed=directed
        )
        for level in levels
    )
    filtered_cost = tuple(
        _filtered_destination_shortest_paths(
            network, actual_sink, network.costs, level, directed=directed
        )
        for level in levels
    )
    cost_rows = _node_major_rows(filtered_cost, n)
    adjusted_rows, envelope_rows = _query_tables(
        levels, filtered_lead, n, int(demand)
    )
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
    unit_budget = int(budget) // int(demand)
    # Every finite bottleneck encountered by the DFS is the capacity of an
    # edge and is therefore one of ``levels``.  Resolve its admissible prefix
    # length by an O(1) dictionary lookup instead of a second binary search at
    # every partial path.  The root, whose bottleneck is +infinity, admits all
    # levels.
    level_prefix_count = {level: index + 1 for index, level in enumerate(levels)}
    all_level_count = len(levels)
    visited = [False] * n
    visited[source] = True

    # Keep the high-frequency query counters as local integers.  Updating
    # dataclass attributes inside every recursive call is measurably more
    # expensive in CPython; the totals are copied to ``stats`` after the DFS.
    capacity_queries = 0
    cost_binary_searches = 0
    envelope_lookups = 0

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
        capacity = int(attainable)
        batches = (demand + capacity - 1) // capacity
        if lead_q + int(lead_bound) + batches > time_limit:
            stats.pruned_basic_time_capacity += 1
            return True
        return False

    def fails_capacity_query(
        node: int, cost_q: int, lead_q: int, capacity_q: float
    ) -> bool:
        nonlocal capacity_queries, cost_binary_searches, envelope_lookups
        capacity_queries += 1
        bottleneck_count = (
            all_level_count
            if capacity_q == inf
            else level_prefix_count[int(capacity_q)]
        )
        residual_unit_cost = unit_budget - cost_q
        cost_binary_searches += 1
        # Searching only the bottleneck-admissible prefix gives directly the
        # largest index satisfying both the bottleneck and budget conditions.
        # It is equivalent to min(bisect(levels, U(Q)), bisect(C_v, r_b)), but
        # avoids inspecting the excluded suffix and removes the final minimum.
        admissible_count = bisect_right(
            cost_rows[node], residual_unit_cost, 0, bottleneck_count
        )
        if admissible_count == 0:
            stats.pruned_by_capacity_lookahead += 1
            return True
        envelope_lookups += 1
        fails = envelope_rows[node][admissible_count - 1] > time_limit - lead_q
        if fails:
            stats.pruned_by_capacity_lookahead += 1
        return fails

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
        if fails_capacity_query(node, cost_q, lead_q, capacity_q):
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
    stats.capacity_queries = capacity_queries
    stats.cost_binary_searches = cost_binary_searches
    stats.envelope_lookups = envelope_lookups
    return RALAQResult(
        solution_count=solution_count,
        boundary_set_hash=fingerprint.hexdigest(),
        edge_order=network.edge_order,
        shortest_lead_to_sink=shortest_lead,
        least_cost_to_sink=least_cost,
        widest_capacity_to_sink=widest_capacity,
        capacity_levels=levels,
        filtered_shortest_lead_to_sink=filtered_lead,
        filtered_least_cost_to_sink=filtered_cost,
        adjusted_time_bounds=adjusted_rows,
        prefix_minimum_envelopes=envelope_rows,
        statistics=stats,
    )


__all__ = ["RALAQResult", "RALAQStatistics", "rala_q"]
