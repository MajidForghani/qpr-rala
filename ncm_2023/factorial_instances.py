"""Controlled random QPR instances for factorial sensitivity experiments.

The topology and every attribute are generated before the resource limits are
calibrated.  A deterministic set of network-derived candidate paths is then
used to select a balanced feasible reference path.  This avoids privileging
the spanning-tree path used only to construct a connected topology.
"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import product
from math import ceil, inf
from typing import Iterator

import numpy as np
from numpy.typing import NDArray

from .random_instances import Edge, IntMatrix, _path_edges
from .verification import instance_sha256


SIZE_LEVELS = {"small": 60, "medium": 80, "large": 100}
DENSITY_LEVELS = {"sparse": 4.0, "medium": 6.0, "dense": 8.0}
CAPACITY_LEVEL_COUNTS = (4, 8, 16, 32)
CAPACITY_SHAPES = ("nearly_homogeneous", "uniform", "highly_heterogeneous")
DEMAND_RATIOS = {"low": 0.75, "medium": 1.50, "high": 3.00}
TIME_SLACKS = {"tight": 0.50, "moderate": 1.00, "loose": 2.00}
BUDGET_SLACKS = {"tight": 0.50, "moderate": 1.00, "loose": 2.00}

def _oa27_rows() -> tuple[tuple[int, ...], ...]:
    """OA(27, 6, 3, 2) generated from linear columns over GF(3)."""
    return tuple(
        (a, b, c, (a + b) % 3, (a + c) % 3, (b + c) % 3)
        for a, b, c in product(range(3), repeat=3)
    )


OA27_ROWS = _oa27_rows()

# A marginally balanced nine-row subset of OA27 used only to calibrate the
# difficulty of the final experiment.  Every level of each three-level factor
# occurs exactly three times.  Crossing it with the four capacity-count levels
# gives a compact 36-instance pilot without selecting instances by runtime.
PILOT9_INDICES = (5, 6, 7, 9, 10, 17, 20, 21, 22)


@dataclass(frozen=True, slots=True)
class FactorialCell:
    size: str
    density: str
    capacity_level_count: int
    capacity_shape: str
    demand_tightness: str
    time_tightness: str
    budget_tightness: str
    replicate: int = 1

    @property
    def number_of_nodes(self) -> int:
        return SIZE_LEVELS[self.size]

    @property
    def target_average_degree(self) -> float:
        return DENSITY_LEVELS[self.density]

    @property
    def cell_id(self) -> str:
        return (
            f"n-{self.size}_den-{self.density}_k-{self.capacity_level_count}_"
            f"cap-{self.capacity_shape}_d-{self.demand_tightness}_"
            f"t-{self.time_tightness}_b-{self.budget_tightness}_r{self.replicate:02d}"
        )


@dataclass(frozen=True, slots=True)
class ControlledQPRInstance:
    adjacency: IntMatrix
    capacities: IntMatrix
    costs: IntMatrix
    lead_times: IntMatrix
    demand: int
    budget: int
    time_limit: int
    source: int
    sink: int
    seed: int
    generation_attempts: int
    original_source: int
    original_sink: int
    edge_order: tuple[Edge, ...]
    cell: FactorialCell
    realized_average_degree: float
    source_sink_distance: int
    source_degree: int
    sink_degree: int
    minimum_degree: int
    maximum_degree: int
    realized_capacity_levels: tuple[int, ...]
    capacity_coefficient_of_variation: float
    reference_path: tuple[int, ...]
    reference_capacity: int
    reference_unit_cost: int
    reference_lead_time: int
    reference_total_time: int

    @property
    def number_of_nodes(self) -> int:
        return int(self.adjacency.shape[0])

    @property
    def number_of_edges(self) -> int:
        return len(self.edge_order)

    def as_ncm_kwargs(self) -> dict[str, object]:
        return {
            "adjacency": self.adjacency,
            "capacities": self.capacities,
            "costs": self.costs,
            "lead_times": self.lead_times,
            "demand": self.demand,
            "budget": self.budget,
            "time_limit": self.time_limit,
            "source": self.source,
            "sink": self.sink,
        }

    def reference_is_feasible(self) -> bool:
        return (
            self.reference_total_time <= self.time_limit
            and self.demand * self.reference_unit_cost <= self.budget
        )


def controlled_instance_record(instance: ControlledQPRInstance) -> dict[str, object]:
    """Serialize one controlled instance sparsely for the frozen manifest."""
    cell = instance.cell
    return {
        "cell_id": cell.cell_id,
        "size": cell.size,
        "density": cell.density,
        "capacity_level_count": cell.capacity_level_count,
        "capacity_shape": cell.capacity_shape,
        "demand_tightness": cell.demand_tightness,
        "time_tightness": cell.time_tightness,
        "budget_tightness": cell.budget_tightness,
        "replicate": cell.replicate,
        "instance_seed": instance.seed,
        "instance_sha256": instance_sha256(instance.as_ncm_kwargs()),
        "number_of_nodes": instance.number_of_nodes,
        "number_of_edges": instance.number_of_edges,
        "realized_average_degree": instance.realized_average_degree,
        "generation_attempts": instance.generation_attempts,
        "original_source": instance.original_source,
        "original_sink": instance.original_sink,
        "source": instance.source,
        "sink": instance.sink,
        "source_sink_distance": instance.source_sink_distance,
        "source_degree": instance.source_degree,
        "sink_degree": instance.sink_degree,
        "minimum_degree": instance.minimum_degree,
        "maximum_degree": instance.maximum_degree,
        "realized_capacity_levels": list(instance.realized_capacity_levels),
        "capacity_coefficient_of_variation": instance.capacity_coefficient_of_variation,
        "demand": instance.demand,
        "budget": instance.budget,
        "time_limit": instance.time_limit,
        "reference_path": list(instance.reference_path),
        "reference_capacity": instance.reference_capacity,
        "reference_unit_cost": instance.reference_unit_cost,
        "reference_lead_time": instance.reference_lead_time,
        "reference_total_time": instance.reference_total_time,
        "edges": [
            [u, v, int(instance.capacities[u, v]), int(instance.costs[u, v]),
             int(instance.lead_times[u, v])]
            for u, v in instance.edge_order
        ],
    }


def controlled_record_to_arguments(record: dict[str, object]) -> dict[str, object]:
    """Reconstruct solver matrices from one frozen controlled record."""
    n = int(record["number_of_nodes"])
    adjacency = np.zeros((n, n), dtype=np.int64)
    capacities = np.zeros_like(adjacency)
    costs = np.zeros_like(adjacency)
    leads = np.zeros_like(adjacency)
    for raw in record["edges"]:
        u, v, capacity, cost, lead = map(int, raw)
        adjacency[u, v] = adjacency[v, u] = 1
        capacities[u, v] = capacities[v, u] = capacity
        costs[u, v] = costs[v, u] = cost
        leads[u, v] = leads[v, u] = lead
    return {
        "adjacency": adjacency,
        "capacities": capacities,
        "costs": costs,
        "lead_times": leads,
        "demand": int(record["demand"]),
        "budget": int(record["budget"]),
        "time_limit": int(record["time_limit"]),
        "source": int(record["source"]),
        "sink": int(record["sink"]),
        "directed": False,
    }


def iter_factorial_cells(
    *,
    sizes: tuple[str, ...] = tuple(SIZE_LEVELS),
    densities: tuple[str, ...] = tuple(DENSITY_LEVELS),
    capacity_level_counts: tuple[int, ...] = CAPACITY_LEVEL_COUNTS,
    capacity_shapes: tuple[str, ...] = CAPACITY_SHAPES,
    constraint_design: str = "oa27",
    replicates: int = 1,
) -> Iterator[FactorialCell]:
    """Yield an OA27 screening design crossed with capacity-count levels."""
    if replicates < 1:
        raise ValueError("replicates must be positive")
    if constraint_design in {"oa27", "pilot36"}:
        size_values = tuple(SIZE_LEVELS)
        density_values = tuple(DENSITY_LEVELS)
        shape_values = CAPACITY_SHAPES
        demand_values = tuple(DEMAND_RATIOS)
        time_values = tuple(TIME_SLACKS)
        budget_values = tuple(BUDGET_SLACKS)
        selected_rows = (
            OA27_ROWS if constraint_design == "oa27"
            else tuple(OA27_ROWS[index] for index in PILOT9_INDICES)
        )
        profiles = (
            (
                size_values[row[0]], density_values[row[1]], shape_values[row[2]],
                demand_values[row[3]], time_values[row[4]], budget_values[row[5]],
            )
            for row in selected_rows
        )
        profiles = tuple(
            profile for profile in profiles
            if profile[0] in sizes and profile[1] in densities and profile[2] in capacity_shapes
        )
    elif constraint_design == "full":
        profiles = tuple(product(
            sizes, densities, capacity_shapes,
            tuple(DEMAND_RATIOS), tuple(TIME_SLACKS), tuple(BUDGET_SLACKS),
        ))
    else:
        raise ValueError("constraint_design must be 'pilot36', 'oa27', or 'full'")
    for capacity_level_count in capacity_level_counts:
        for size, density, shape, demand_label, time_label, budget_label in profiles:
            for replicate in range(1, replicates + 1):
                yield FactorialCell(
                    size, density, capacity_level_count, shape, demand_label,
                    time_label, budget_label, replicate,
                )


def _validate_cell(cell: FactorialCell) -> None:
    if cell.size not in SIZE_LEVELS:
        raise ValueError(f"unknown size level: {cell.size}")
    if cell.density not in DENSITY_LEVELS:
        raise ValueError(f"unknown density level: {cell.density}")
    if cell.capacity_level_count not in CAPACITY_LEVEL_COUNTS:
        raise ValueError("capacity_level_count must be one of 4, 8, 16, or 32")
    if cell.capacity_shape not in CAPACITY_SHAPES:
        raise ValueError(f"unknown capacity shape: {cell.capacity_shape}")
    if cell.demand_tightness not in DEMAND_RATIOS:
        raise ValueError(f"unknown demand level: {cell.demand_tightness}")
    if cell.time_tightness not in TIME_SLACKS:
        raise ValueError(f"unknown time tightness: {cell.time_tightness}")
    if cell.budget_tightness not in BUDGET_SLACKS:
        raise ValueError(f"unknown budget tightness: {cell.budget_tightness}")


def _is_connected(n: int, edges: tuple[Edge, ...]) -> bool:
    neighbors = [[] for _ in range(n)]
    for u, v in edges:
        neighbors[u].append(v)
        neighbors[v].append(u)
    reached = {0}
    stack = [0]
    while stack:
        node = stack.pop()
        for child in neighbors[node]:
            if child not in reached:
                reached.add(child)
                stack.append(child)
    return len(reached) == n


def _connected_topology(n: int, average_degree: float, rng: np.random.Generator):
    """Sample G(n,m) uniformly and reject until the graph is connected."""
    maximum_edges = n * (n - 1) // 2
    edge_count = min(maximum_edges, max(n - 1, int(round(n * average_degree / 2))))
    possible = tuple((u, v) for u in range(n - 1) for v in range(u + 1, n))
    attempts = 0
    while True:
        attempts += 1
        selected = rng.choice(len(possible), size=edge_count, replace=False)
        edges = tuple(sorted(possible[int(index)] for index in selected))
        if _is_connected(n, edges):
            return edges, attempts


def _diametral_terminals_and_relabel(
    n: int, edges: tuple[Edge, ...], rng: np.random.Generator
) -> tuple[tuple[Edge, ...], int, int]:
    """Choose a uniformly random oriented pair among all diametral pairs."""
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        neighbors[u].append(v)
        neighbors[v].append(u)
    diameter = -1
    candidates: list[tuple[int, int]] = []
    for start in range(n):
        distance = [-1] * n
        distance[start] = 0
        queue = [start]
        for node in queue:
            for child in neighbors[node]:
                if distance[child] < 0:
                    distance[child] = distance[node] + 1
                    queue.append(child)
        for finish in range(start + 1, n):
            value = distance[finish]
            if value > diameter:
                diameter = value
                candidates = [(start, finish)]
            elif value == diameter:
                candidates.append((start, finish))
    original_source, original_sink = candidates[int(rng.integers(len(candidates)))]
    if int(rng.integers(2)):
        original_source, original_sink = original_sink, original_source
    remaining = [node for node in range(n) if node not in (original_source, original_sink)]
    rng.shuffle(remaining)
    mapping = {original_source: 0, original_sink: n - 1}
    mapping.update({node: label for label, node in enumerate(remaining, start=1)})
    relabeled = [
        tuple(sorted((mapping[u], mapping[v])))
        for u, v in edges
    ]
    rng.shuffle(relabeled)
    return tuple(relabeled), original_source, original_sink


def _capacity_probabilities(count: int, shape: str) -> NDArray[np.float64]:
    positions = np.linspace(-1.0, 1.0, count)
    if shape == "nearly_homogeneous":
        weights = np.exp(-8.0 * positions**2)
    elif shape == "uniform":
        weights = np.ones(count)
    else:
        weights = 0.25 + 3.0 * np.abs(positions) ** 2
    return weights / weights.sum()


def _sample_capacities(
    edge_count: int, count: int, shape: str, rng: np.random.Generator
) -> tuple[NDArray[np.int64], tuple[int, ...]]:
    if count > edge_count:
        raise ValueError("capacity_level_count cannot exceed the number of edges")
    # Fixed integer levels make the requested number of levels comparable across cells.
    # All cells use the same [2, 64] range, so changing the number of distinct
    # levels does not simultaneously change the maximum capacity.
    levels = tuple(int(value) for value in np.rint(np.linspace(2, 64, count)))
    probabilities = _capacity_probabilities(count, shape)
    sampled = rng.choice(np.asarray(levels), size=edge_count, p=probabilities).astype(np.int64)
    # Force exact support while randomizing which edges carry the compulsory levels.
    positions = rng.choice(edge_count, size=count, replace=False)
    sampled[positions] = rng.permutation(np.asarray(levels, dtype=np.int64))
    rng.shuffle(sampled)
    return sampled, levels


def _dijkstra_path(
    adjacency_rows: tuple[tuple[int, ...], ...],
    weights: IntMatrix,
    capacities: IntMatrix,
    source: int,
    sink: int,
    minimum_capacity: int = 0,
) -> tuple[int, ...] | None:
    n = len(adjacency_rows)
    distance = [inf] * n
    parent = [-1] * n
    distance[source] = 0.0
    heap = [(0.0, source)]
    while heap:
        value, node = heappop(heap)
        if value != distance[node]:
            continue
        if node == sink:
            break
        for child in adjacency_rows[node]:
            if int(capacities[node, child]) < minimum_capacity:
                continue
            candidate = value + int(weights[node, child])
            if candidate < distance[child]:
                distance[child] = candidate
                parent[child] = node
                heappush(heap, (candidate, child))
    if distance[sink] == inf:
        return None
    path = [sink]
    while path[-1] != source:
        path.append(parent[path[-1]])
    return tuple(reversed(path))


def _widest_path(
    adjacency_rows: tuple[tuple[int, ...], ...],
    capacities: IntMatrix,
    source: int,
    sink: int,
) -> tuple[tuple[int, ...], int]:
    widths = [0] * len(adjacency_rows)
    parent = [-1] * len(adjacency_rows)
    widths[source] = 10**18
    heap = [(-widths[source], source)]
    while heap:
        negative, node = heappop(heap)
        width = -negative
        if width != widths[node]:
            continue
        if node == sink:
            break
        for child in adjacency_rows[node]:
            candidate = min(width, int(capacities[node, child]))
            if candidate > widths[child]:
                widths[child] = candidate
                parent[child] = node
                heappush(heap, (-candidate, child))
    path = [sink]
    while path[-1] != source:
        path.append(parent[path[-1]])
    return tuple(reversed(path)), int(widths[sink])


def _unweighted_distance(
    adjacency_rows: tuple[tuple[int, ...], ...], source: int, sink: int
) -> int:
    distance = [-1] * len(adjacency_rows)
    distance[source] = 0
    queue = [source]
    for node in queue:
        if node == sink:
            break
        for child in adjacency_rows[node]:
            if distance[child] < 0:
                distance[child] = distance[node] + 1
                queue.append(child)
    if distance[sink] < 0:
        raise RuntimeError("internal topology error: disconnected terminals")
    return distance[sink]


def _path_measures(path, capacities, costs, lead_times):
    edges = tuple(_path_edges(path))
    bottleneck = min(int(capacities[u, v]) for u, v in edges)
    unit_cost = sum(int(costs[u, v]) for u, v in edges)
    lead = sum(int(lead_times[u, v]) for u, v in edges)
    return bottleneck, unit_cost, lead


def _reference_path(
    rows, capacities, costs, lead_times, levels, source, sink, demand
):
    candidates: set[tuple[int, ...]] = set()
    widest, _ = _widest_path(rows, capacities, source, sink)
    candidates.add(widest)
    for level in (0, *levels):
        for weights in (lead_times, costs):
            path = _dijkstra_path(
                rows, weights, capacities, source, sink, minimum_capacity=level
            )
            if path is not None:
                candidates.add(path)
    measured = []
    for path in candidates:
        bottleneck, unit_cost, lead = _path_measures(
            path, capacities, costs, lead_times
        )
        total_time = lead + ceil(demand / bottleneck)
        measured.append((path, bottleneck, unit_cost, lead, total_time))
    minimum_time = min(item[4] for item in measured)
    minimum_cost = min(item[2] for item in measured)
    return min(
        measured,
        key=lambda item: (
            item[4] / minimum_time + item[2] / minimum_cost,
            item[4],
            item[2],
            item[0],
        ),
    )


def generate_controlled_qpr_instance(
    cell: FactorialCell,
    *,
    seed: int,
    cost_range: tuple[int, int] = (1, 10),
    lead_time_range: tuple[int, int] = (1, 10),
) -> ControlledQPRInstance:
    """Generate one reproducible instance from a declared factorial cell."""
    _validate_cell(cell)
    n = cell.number_of_nodes
    rng = np.random.default_rng(seed)
    raw_edges, generation_attempts = _connected_topology(
        n, cell.target_average_degree, rng
    )
    edge_order, original_source, original_sink = _diametral_terminals_and_relabel(
        n, raw_edges, rng
    )
    source, actual_sink = 0, n - 1
    edge_count = len(edge_order)
    capacity_values, requested_levels = _sample_capacities(
        edge_count, cell.capacity_level_count, cell.capacity_shape, rng
    )
    cost_values = rng.integers(cost_range[0], cost_range[1] + 1, size=edge_count)
    lead_values = rng.integers(
        lead_time_range[0], lead_time_range[1] + 1, size=edge_count
    )

    adjacency = np.zeros((n, n), dtype=np.int64)
    capacities = np.zeros_like(adjacency)
    costs = np.zeros_like(adjacency)
    lead_times = np.zeros_like(adjacency)
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for index, (u, v) in enumerate(edge_order):
        adjacency[u, v] = adjacency[v, u] = 1
        capacities[u, v] = capacities[v, u] = int(capacity_values[index])
        costs[u, v] = costs[v, u] = int(cost_values[index])
        lead_times[u, v] = lead_times[v, u] = int(lead_values[index])
        neighbors[u].append(v)
        neighbors[v].append(u)
    rows = tuple(tuple(sorted(row)) for row in neighbors)

    _widest, widest_capacity = _widest_path(
        rows, capacities, source, actual_sink
    )
    demand = max(1, int(round(DEMAND_RATIOS[cell.demand_tightness] * widest_capacity)))
    path, ref_capacity, ref_cost, ref_lead, ref_time = _reference_path(
        rows,
        capacities,
        costs,
        lead_times,
        requested_levels,
        source,
        actual_sink,
        demand,
    )
    time_limit = int(ceil(ref_time * (1.0 + TIME_SLACKS[cell.time_tightness])))
    base_budget = demand * ref_cost
    budget = int(ceil(base_budget * (1.0 + BUDGET_SLACKS[cell.budget_tightness])))
    realized = tuple(sorted({int(value) for value in capacity_values}))
    coefficient = float(np.std(capacity_values) / np.mean(capacity_values))
    result = ControlledQPRInstance(
        adjacency=adjacency,
        capacities=capacities,
        costs=costs,
        lead_times=lead_times,
        demand=demand,
        budget=budget,
        time_limit=time_limit,
        source=source,
        sink=actual_sink,
        seed=int(seed),
        generation_attempts=generation_attempts,
        original_source=original_source,
        original_sink=original_sink,
        edge_order=edge_order,
        cell=cell,
        realized_average_degree=2.0 * edge_count / n,
        source_sink_distance=_unweighted_distance(rows, source, actual_sink),
        source_degree=len(rows[source]),
        sink_degree=len(rows[actual_sink]),
        minimum_degree=min(map(len, rows)),
        maximum_degree=max(map(len, rows)),
        realized_capacity_levels=realized,
        capacity_coefficient_of_variation=coefficient,
        reference_path=path,
        reference_capacity=ref_capacity,
        reference_unit_cost=ref_cost,
        reference_lead_time=ref_lead,
        reference_total_time=ref_time,
    )
    if realized != requested_levels:
        raise RuntimeError("the generated capacity support is incomplete")
    if not result.reference_is_feasible():
        raise RuntimeError("internal error: the reference path is infeasible")
    return result


__all__ = [
    "BUDGET_SLACKS",
    "CAPACITY_LEVEL_COUNTS",
    "CAPACITY_SHAPES",
    "ControlledQPRInstance",
    "DEMAND_RATIOS",
    "DENSITY_LEVELS",
    "FactorialCell",
    "OA27_ROWS",
    "PILOT9_INDICES",
    "SIZE_LEVELS",
    "TIME_SLACKS",
    "controlled_instance_record",
    "controlled_record_to_arguments",
    "generate_controlled_qpr_instance",
    "iter_factorial_cells",
]
