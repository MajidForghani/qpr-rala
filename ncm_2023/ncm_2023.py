"""NCM-2023 algorithm for the cost-constrained quickest-path reliability problem.

The algorithm enumerates feasible simple source-sink paths by depth-first search
and counts their associated lower-boundary state vectors without storing them.
Node and edge indices in this Python implementation are zero-based.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf
from time import perf_counter
import numpy as np
from numpy.typing import ArrayLike, NDArray

from .verification import BoundarySetFingerprint


Edge = tuple[int, int]


@dataclass(slots=True)
class NCMStatistics:
    """Timing and search counters for one NCM-2023 execution."""

    preprocessing_time: float = 0.0
    enumeration_time: float = 0.0
    recursive_calls: int = 0
    examined_partial_paths: int = 0
    accepted_partial_paths: int = 0
    pruned_cycles: int = 0
    pruned_by_budget: int = 0
    pruned_by_time: int = 0
    pruned_by_capacity: int = 0

    @property
    def total_time(self) -> float:
        return self.preprocessing_time + self.enumeration_time

    @property
    def total_pruned(self) -> int:
        return (
            self.pruned_cycles
            + self.pruned_by_budget
            + self.pruned_by_time
            + self.pruned_by_capacity
        )


@dataclass(frozen=True, slots=True)
class NCMResult:
    """Solution count and metadata returned by :func:`ncm_2023`."""

    solution_count: int
    boundary_set_hash: str
    edge_order: tuple[Edge, ...]
    statistics: NCMStatistics

    @property
    def number_of_solutions(self) -> int:
        """Number of generated lower-boundary vectors."""
        return self.solution_count


@dataclass(frozen=True, slots=True)
class _PreparedNetwork:
    adjacency: tuple[tuple[tuple[int, int], ...], ...]
    capacities: NDArray[np.int64]
    costs: NDArray[np.int64]
    lead_times: NDArray[np.int64]
    edge_order: tuple[Edge, ...]
    edge_index: dict[Edge, int]


def _integer_matrix(name: str, values: ArrayLike, n: int | None = None) -> NDArray[np.int64]:
    raw = np.asarray(values)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
        raise ValueError(f"{name} must be a square two-dimensional matrix")
    if n is not None and raw.shape != (n, n):
        raise ValueError(f"{name} must have shape ({n}, {n})")
    if not np.issubdtype(raw.dtype, np.number) or not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} must contain finite numerical values")
    if np.any(raw < 0) or np.any(raw != np.floor(raw)):
        raise ValueError(f"{name} must contain nonnegative integers")
    return raw.astype(np.int64, copy=True)


def _prepare_network(
    adjacency: ArrayLike,
    capacities: ArrayLike,
    costs: ArrayLike,
    lead_times: ArrayLike,
    *,
    directed: bool,
) -> _PreparedNetwork:
    topology_raw = np.asarray(adjacency)
    if topology_raw.ndim != 2 or topology_raw.shape[0] != topology_raw.shape[1]:
        raise ValueError("adjacency must be a square two-dimensional matrix")
    if topology_raw.shape[0] < 2:
        raise ValueError("the network must contain at least two nodes")
    if not np.issubdtype(topology_raw.dtype, np.number) and topology_raw.dtype != np.bool_:
        raise ValueError("adjacency must contain numerical or Boolean values")
    if np.issubdtype(topology_raw.dtype, np.number) and not np.all(np.isfinite(topology_raw)):
        raise ValueError("adjacency must contain finite values")

    topology = topology_raw != 0
    n = topology.shape[0]
    if np.any(np.diag(topology)):
        raise ValueError("self-loops are not supported")

    cap = _integer_matrix("capacities", capacities, n)
    cost = _integer_matrix("costs", costs, n)
    lead = _integer_matrix("lead_times", lead_times, n)

    if not directed:
        for name, matrix in (
            ("adjacency", topology),
            ("capacities", cap),
            ("costs", cost),
            ("lead_times", lead),
        ):
            if not np.array_equal(matrix, matrix.T):
                raise ValueError(f"{name} must be symmetric for an undirected network")

    if np.any(cap[topology] <= 0):
        raise ValueError("every existing arc must have a positive maximum capacity")
    for name, matrix in (("capacities", cap), ("costs", cost), ("lead_times", lead)):
        if np.any(matrix[~topology] != 0):
            raise ValueError(f"{name} must be zero wherever adjacency is zero")

    if directed:
        edge_order = tuple(
            (u, v) for u in range(n) for v in range(n) if topology[u, v]
        )
        key = lambda u, v: (u, v)
    else:
        edge_order = tuple(
            (u, v) for u in range(n - 1) for v in range(u + 1, n) if topology[u, v]
        )
        key = lambda u, v: (u, v) if u < v else (v, u)

    edge_index = {edge: index for index, edge in enumerate(edge_order)}
    ordered_adjacency: list[tuple[tuple[int, int], ...]] = []
    for u in range(n):
        children = tuple(
            (v, edge_index[key(u, v)]) for v in range(n) if topology[u, v]
        )
        ordered_adjacency.append(children)

    return _PreparedNetwork(
        adjacency=tuple(ordered_adjacency),
        capacities=cap,
        costs=cost,
        lead_times=lead,
        edge_order=edge_order,
        edge_index=edge_index,
    )


def ncm_2023(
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
) -> NCMResult:
    """Count all lower-boundary vectors using NCM-2023.

    Parameters
    ----------
    adjacency:
        Square topology matrix. A nonzero entry denotes an existing arc.
    capacities, costs, lead_times:
        Square matrices aligned with ``adjacency``. For undirected networks,
        all four matrices must be symmetric.
    demand:
        Positive integer amount ``d`` to transmit.
    budget:
        Nonnegative total transmission-cost limit ``b``.
    time_limit:
        Positive integer time limit ``T``.
    source, sink:
        Zero-based terminal nodes. ``sink`` defaults to the last node.
    directed:
        If false (default), treat every edge as undirected.

    Returns
    -------
    NCMResult
        Solution count, stable edge order, and statistics. Boundary vectors and
        paths are deliberately not retained, so solution storage is constant.

    Notes
    -----
    For a partial path with updated lead time ``L``, per-unit cost ``C``, and
    bottleneck capacity ``K``, the extension survives exactly when

    ``L < T``, ``d*C <= b``, and ``ceil(d/(T-L)) <= K``.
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

    stats = NCMStatistics()
    preprocessing_start = perf_counter()
    network = _prepare_network(
        adjacency, capacities, costs, lead_times, directed=directed
    )
    n = len(network.adjacency)
    actual_sink = n - 1 if sink is None else sink
    if not isinstance(source, int) or not isinstance(actual_sink, int):
        raise TypeError("source and sink must be integers")
    if not (0 <= source < n and 0 <= actual_sink < n):
        raise ValueError("source and sink must be valid node indices")
    if source == actual_sink:
        raise ValueError("source and sink must be different nodes")
    stats.preprocessing_time = perf_counter() - preprocessing_start

    solution_count = 0
    fingerprint = BoundarySetFingerprint()
    path_edge_ids: list[int] = []
    visited = [False] * n
    visited[source] = True

    def visit(node: int, accumulated_cost: int, accumulated_lead: int, bottleneck: float) -> None:
        nonlocal solution_count
        stats.recursive_calls += 1

        if node == actual_sink:
            remaining_time = time_limit - accumulated_lead
            alpha = (demand + remaining_time - 1) // remaining_time
            solution_count += 1
            fingerprint.add(path_edge_ids, alpha)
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
            remaining_time = time_limit - new_lead
            alpha = (demand + remaining_time - 1) // remaining_time
            if alpha > new_bottleneck:
                stats.pruned_by_capacity += 1
                continue

            stats.accepted_partial_paths += 1
            visited[child] = True
            path_edge_ids.append(edge_id)
            visit(child, new_cost, new_lead, new_bottleneck)
            path_edge_ids.pop()
            visited[child] = False

    enumeration_start = perf_counter()
    visit(source, accumulated_cost=0, accumulated_lead=0, bottleneck=inf)
    stats.enumeration_time = perf_counter() - enumeration_start

    return NCMResult(
        solution_count=solution_count,
        boundary_set_hash=fingerprint.hexdigest(),
        edge_order=network.edge_order,
        statistics=stats,
    )


__all__ = ["NCMResult", "NCMStatistics", "ncm_2023"]
