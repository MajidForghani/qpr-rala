"""Reproducible random instances for quickest-path reliability experiments."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil, floor
from typing import Iterator

import numpy as np
from numpy.typing import NDArray


Edge = tuple[int, int]
IntMatrix = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class RandomQPRInstance:
    """One connected undirected random QPR instance and its feasibility witness."""

    adjacency: IntMatrix
    capacities: IntMatrix
    costs: IntMatrix
    lead_times: IntMatrix
    demand: int
    budget: int
    time_limit: int
    source: int
    sink: int
    seed: int | None
    edge_order: tuple[Edge, ...]
    spanning_tree_edges: tuple[Edge, ...]
    witness_path: tuple[int, ...]
    witness_capacity: int
    witness_cost: int
    witness_lead_time: int

    @property
    def number_of_nodes(self) -> int:
        return int(self.adjacency.shape[0])

    @property
    def number_of_edges(self) -> int:
        return len(self.edge_order)

    @property
    def witness_required_capacity(self) -> int:
        remaining = self.time_limit - self.witness_lead_time
        return (self.demand + remaining - 1) // remaining

    def as_ncm_kwargs(self) -> dict[str, object]:
        """Return keyword arguments accepted directly by ``ncm_2023``."""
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

    def witness_is_feasible(self) -> bool:
        """Check the mathematical feasibility conditions of the witness path."""
        transmission_time = self.witness_lead_time + ceil(
            self.demand / self.witness_capacity
        )
        return (
            self.demand * self.witness_cost <= self.budget
            and transmission_time <= self.time_limit
            and self.witness_required_capacity <= self.witness_capacity
        )


def _validate_integer_range(name: str, limits: tuple[int, int], *, minimum: int) -> None:
    if len(limits) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    low, high = limits
    if isinstance(low, bool) or isinstance(high, bool):
        raise TypeError(f"{name} values must be integers")
    if not isinstance(low, (int, np.integer)) or not isinstance(high, (int, np.integer)):
        raise TypeError(f"{name} values must be integers")
    if low < minimum or high < low:
        raise ValueError(f"{name} must satisfy {minimum} <= low <= high")


def _uniform_random_tree(number_of_nodes: int, rng: np.random.Generator) -> tuple[Edge, ...]:
    """Generate a uniform random labeled tree by decoding a Prüfer sequence."""
    if number_of_nodes == 2:
        return ((0, 1),)

    prufer = rng.integers(0, number_of_nodes, size=number_of_nodes - 2)
    degree = np.ones(number_of_nodes, dtype=np.int64)
    for node in prufer:
        degree[int(node)] += 1

    edges: list[Edge] = []
    for node_value in prufer:
        node = int(node_value)
        leaf = int(np.flatnonzero(degree == 1)[0])
        edges.append((leaf, node) if leaf < node else (node, leaf))
        degree[leaf] -= 1
        degree[node] -= 1

    remaining = np.flatnonzero(degree == 1)
    u, v = int(remaining[0]), int(remaining[1])
    edges.append((u, v) if u < v else (v, u))
    return tuple(edges)


def _tree_path(
    number_of_nodes: int,
    tree_edges: tuple[Edge, ...],
    source: int,
    sink: int,
) -> tuple[int, ...]:
    neighbors: list[list[int]] = [[] for _ in range(number_of_nodes)]
    for u, v in tree_edges:
        neighbors[u].append(v)
        neighbors[v].append(u)

    parent = [-1] * number_of_nodes
    parent[source] = source
    queue = deque([source])
    while queue:
        node = queue.popleft()
        if node == sink:
            break
        for child in neighbors[node]:
            if parent[child] == -1:
                parent[child] = node
                queue.append(child)

    path = [sink]
    while path[-1] != source:
        path.append(parent[path[-1]])
    path.reverse()
    return tuple(path)


def _path_edges(path: tuple[int, ...]) -> Iterator[Edge]:
    for u, v in zip(path, path[1:]):
        yield (u, v) if u < v else (v, u)


def generate_random_qpr_instance(
    number_of_nodes: int,
    *,
    seed: int | None = None,
    edge_count_range: tuple[int, int] | None = None,
    extra_edge_ratio: tuple[float, float] = (0.25, 1.0),
    capacity_range: tuple[int, int] = (5, 20),
    cost_range: tuple[int, int] = (5, 15),
    lead_time_range: tuple[int, int] = (3, 10),
    demand_range: tuple[int, int] = (5, 20),
    budget_slack_ratio: float = 0.10,
    time_slack_ratio: float = 0.25,
    source: int = 0,
    sink: int | None = None,
) -> RandomQPRInstance:
    """Generate a sparse, connected, reproducible QPR test instance.

    A uniform random labeled spanning tree guarantees connectivity. For more
    than two nodes, rejection sampling conditions the tree on the source and
    sink not being adjacent, so the feasibility witness is not a trivial
    one-edge path. Additional
    edges are sampled uniformly without replacement. Unless ``edge_count_range``
    is supplied, the number of extra edges is between ``ceil(0.25*n)`` and
    ``floor(1.0*n)`` (subject to the complete-graph limit). Thus the default
    edge count grows linearly rather than quadratically with network size.

    The unique source-sink path in the initial spanning tree is retained as a
    feasibility witness. Budget and time limits equal that path's requirements
    plus small independently randomized nonnegative margins, guaranteeing that
    at least one lower-boundary vector exists without enumerating all paths.
    """
    if isinstance(number_of_nodes, bool) or not isinstance(number_of_nodes, (int, np.integer)):
        raise TypeError("number_of_nodes must be an integer")
    if number_of_nodes < 2:
        raise ValueError("number_of_nodes must be at least 2")
    number_of_nodes = int(number_of_nodes)
    actual_sink = number_of_nodes - 1 if sink is None else sink
    if not isinstance(source, int) or not isinstance(actual_sink, int):
        raise TypeError("source and sink must be integers")
    if not (0 <= source < number_of_nodes and 0 <= actual_sink < number_of_nodes):
        raise ValueError("source and sink must be valid node indices")
    if source == actual_sink:
        raise ValueError("source and sink must be different")

    for name, limits, minimum in (
        ("capacity_range", capacity_range, 1),
        ("cost_range", cost_range, 0),
        ("lead_time_range", lead_time_range, 0),
        ("demand_range", demand_range, 1),
    ):
        _validate_integer_range(name, limits, minimum=minimum)

    if len(extra_edge_ratio) != 2:
        raise ValueError("extra_edge_ratio must contain exactly two values")
    ratio_low, ratio_high = extra_edge_ratio
    if not np.isfinite(ratio_low) or not np.isfinite(ratio_high):
        raise ValueError("extra_edge_ratio values must be finite")
    if ratio_low < 0 or ratio_high < ratio_low:
        raise ValueError("extra_edge_ratio must satisfy 0 <= low <= high")
    for name, value in (
        ("budget_slack_ratio", budget_slack_ratio),
        ("time_slack_ratio", time_slack_ratio),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number")

    max_edges = number_of_nodes * (number_of_nodes - 1) // 2
    if edge_count_range is None:
        minimum_edges = min(
            max_edges,
            number_of_nodes - 1 + ceil(ratio_low * number_of_nodes),
        )
        maximum_edges = min(
            max_edges,
            number_of_nodes - 1 + floor(ratio_high * number_of_nodes),
        )
        maximum_edges = max(minimum_edges, maximum_edges)
    else:
        _validate_integer_range("edge_count_range", edge_count_range, minimum=number_of_nodes - 1)
        minimum_edges, maximum_edges = map(int, edge_count_range)
        if maximum_edges > max_edges:
            raise ValueError(f"edge_count_range cannot exceed {max_edges} for this network size")

    rng = np.random.default_rng(seed)
    edge_count = int(rng.integers(minimum_edges, maximum_edges + 1))
    while True:
        tree_edges = _uniform_random_tree(number_of_nodes, rng)
        if number_of_nodes == 2 or (
            (min(source, actual_sink), max(source, actual_sink)) not in tree_edges
        ):
            break
    witness_path = _tree_path(number_of_nodes, tree_edges, source, actual_sink)
    tree_set = set(tree_edges)
    non_tree_edges = [
        (u, v)
        for u in range(number_of_nodes - 1)
        for v in range(u + 1, number_of_nodes)
        if (u, v) not in tree_set
    ]
    number_to_add = edge_count - (number_of_nodes - 1)
    if number_to_add:
        chosen = rng.choice(len(non_tree_edges), size=number_to_add, replace=False)
        additional_edges = tuple(non_tree_edges[int(index)] for index in chosen)
    else:
        additional_edges = ()
    edge_order = tuple(sorted((*tree_edges, *additional_edges)))

    adjacency = np.zeros((number_of_nodes, number_of_nodes), dtype=np.int64)
    capacities = np.zeros_like(adjacency)
    costs = np.zeros_like(adjacency)
    lead_times = np.zeros_like(adjacency)

    capacity_values = rng.integers(capacity_range[0], capacity_range[1] + 1, size=edge_count)
    cost_values = rng.integers(cost_range[0], cost_range[1] + 1, size=edge_count)
    lead_values = rng.integers(lead_time_range[0], lead_time_range[1] + 1, size=edge_count)
    for index, (u, v) in enumerate(edge_order):
        adjacency[u, v] = adjacency[v, u] = 1
        capacities[u, v] = capacities[v, u] = int(capacity_values[index])
        costs[u, v] = costs[v, u] = int(cost_values[index])
        lead_times[u, v] = lead_times[v, u] = int(lead_values[index])

    witness_edges = tuple(_path_edges(witness_path))
    witness_capacity = min(int(capacities[u, v]) for u, v in witness_edges)
    witness_cost = sum(int(costs[u, v]) for u, v in witness_edges)
    witness_lead = sum(int(lead_times[u, v]) for u, v in witness_edges)
    demand = int(rng.integers(demand_range[0], demand_range[1] + 1))

    base_budget = demand * witness_cost
    maximum_budget_slack = ceil(base_budget * budget_slack_ratio)
    budget_slack = int(rng.integers(0, maximum_budget_slack + 1))
    budget = base_budget + budget_slack

    transmission_batches = ceil(demand / witness_capacity)
    maximum_time_slack = ceil(transmission_batches * time_slack_ratio)
    time_slack = int(rng.integers(0, maximum_time_slack + 1))
    time_limit = witness_lead + transmission_batches + time_slack

    instance = RandomQPRInstance(
        adjacency=adjacency,
        capacities=capacities,
        costs=costs,
        lead_times=lead_times,
        demand=demand,
        budget=budget,
        time_limit=time_limit,
        source=source,
        sink=actual_sink,
        seed=seed,
        edge_order=edge_order,
        spanning_tree_edges=tree_edges,
        witness_path=witness_path,
        witness_capacity=witness_capacity,
        witness_cost=witness_cost,
        witness_lead_time=witness_lead,
    )
    if not instance.witness_is_feasible():
        raise RuntimeError("internal error: generated witness path is infeasible")
    return instance


__all__ = ["RandomQPRInstance", "generate_random_qpr_instance"]
