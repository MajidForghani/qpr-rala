"""Deterministic QPR instances on the SNDlib Janos-US-CA and Giul39 topologies.

The topology files are bundled snapshots from TopoHub 1.5.1, whose SNDlib
collection is derived from the published SNDlib data.  Link capacities, unit
costs, and lead times are synthetic and reproducibly assigned; they must not
be interpreted as operational SNDlib attributes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from json import dumps, load
from math import ceil, log1p
from pathlib import Path

import numpy as np

from .factorial_instances import _reference_path, _sample_capacities


TOPOLOGY_FILES = {
    "janos-us-ca": "janos-us-ca.json",
    "giul39": "giul39.json",
}

OPERATING_REGIMES = {
    "low_loose": {"demand_ratio": 0.75, "time_slack": 1.00, "budget_slack": 1.00},
    "medium_moderate": {"demand_ratio": 1.50, "time_slack": 0.50, "budget_slack": 0.50},
    "high_tight": {"demand_ratio": 3.00, "time_slack": 0.15, "budget_slack": 0.15},
}


@dataclass(frozen=True, slots=True)
class Topology:
    name: str
    node_names: tuple[str, ...]
    edges: tuple[tuple[int, int], ...]
    distances_km: tuple[float, ...]

    @property
    def number_of_nodes(self) -> int:
        return len(self.node_names)


def load_topology(name: str, data_directory: Path) -> Topology:
    if name not in TOPOLOGY_FILES:
        raise ValueError(f"unknown SNDlib topology: {name}")
    path = data_directory / TOPOLOGY_FILES[name]
    with path.open(encoding="utf-8") as stream:
        raw = load(stream)
    if raw.get("directed") or raw.get("multigraph"):
        raise ValueError(f"{name} must be a simple undirected topology")
    nodes = sorted(raw["nodes"], key=lambda item: int(item["id"]))
    names = tuple(str(item["name"]) for item in nodes)
    edge_records = sorted(
        (
            min(int(item["source"]), int(item["target"])),
            max(int(item["source"]), int(item["target"])),
            float(item.get("dist", 0.0)),
        )
        for item in raw["edges"]
    )
    edges = tuple((u, v) for u, v, _ in edge_records)
    if len(edges) != len(set(edges)):
        raise ValueError(f"{name} contains parallel links after conversion")
    return Topology(name, names, edges, tuple(value for _, _, value in edge_records))


def _neighbors(topology: Topology) -> tuple[tuple[int, ...], ...]:
    rows = [[] for _ in range(topology.number_of_nodes)]
    for u, v in topology.edges:
        rows[u].append(v)
        rows[v].append(u)
    return tuple(tuple(sorted(row)) for row in rows)


def _distance_and_shortest_path_count(rows, source: int, sink: int) -> tuple[int, int]:
    distance = [-1] * len(rows)
    count = [0] * len(rows)
    distance[source] = 0
    count[source] = 1
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for child in rows[node]:
            if distance[child] < 0:
                distance[child] = distance[node] + 1
                queue.append(child)
            if distance[child] == distance[node] + 1:
                count[child] += count[node]
    return distance[sink], count[sink]


def _edge_connectivity(rows, source: int, sink: int) -> int:
    """Unit-capacity Edmonds--Karp; sufficient for the 39-node topologies."""
    capacity = {(u, v): 1 for u, row in enumerate(rows) for v in row}
    residual = dict(capacity)
    value = 0
    while True:
        parent = {source: -1}
        queue = deque([source])
        while queue and sink not in parent:
            node = queue.popleft()
            for child in rows[node]:
                if child not in parent and residual.get((node, child), 0) > 0:
                    parent[child] = node
                    queue.append(child)
        if sink not in parent:
            return value
        node = sink
        while node != source:
            previous = parent[node]
            residual[previous, node] = residual.get((previous, node), 0) - 1
            residual[node, previous] = residual.get((node, previous), 0) + 1
            node = previous
        value += 1


def select_terminal_pairs(
    topology: Topology, *, pairs_per_stratum: int = 2
) -> tuple[dict[str, object], ...]:
    """Select pairs by distance, route multiplicity, and terminal degree.

    All unordered pairs are divided into short/moderate/long distance thirds.
    Within each distance class they are divided at the median route-multiplicity
    score. With two pairs per stratum, the lowest- and highest-degree terminal
    pairs are selected. With one pair per stratum, the pair closest to the
    median terminal-degree sum is selected. Ties are resolved by node
    identifiers, so selection uses topology only and is fully reproducible.
    """
    rows = _neighbors(topology)
    candidates = []
    for source in range(topology.number_of_nodes - 1):
        for sink in range(source + 1, topology.number_of_nodes):
            hops, shortest_count = _distance_and_shortest_path_count(rows, source, sink)
            connectivity = _edge_connectivity(rows, source, sink)
            candidates.append({
                "source": source,
                "sink": sink,
                "hop_distance": hops,
                "shortest_path_count": shortest_count,
                "edge_connectivity": connectivity,
                "route_multiplicity_score": connectivity * (1.0 + log1p(shortest_count)),
                "terminal_degree_sum": len(rows[source]) + len(rows[sink]),
                "source_degree": len(rows[source]),
                "sink_degree": len(rows[sink]),
            })
    hop_values = np.asarray([item["hop_distance"] for item in candidates], dtype=float)
    q1, q2 = np.quantile(hop_values, (1 / 3, 2 / 3), method="nearest")
    for item in candidates:
        hops = item["hop_distance"]
        item["distance_class"] = "short" if hops <= q1 else ("moderate" if hops <= q2 else "long")
    selected = []
    for distance_class in ("short", "moderate", "long"):
        distance_group = [item for item in candidates if item["distance_class"] == distance_class]
        median = float(np.median([item["route_multiplicity_score"] for item in distance_group]))
        for multiplicity_class in ("low", "high"):
            group = [
                item for item in distance_group
                if (item["route_multiplicity_score"] <= median) == (multiplicity_class == "low")
            ]
            group.sort(key=lambda item: (
                item["terminal_degree_sum"], item["source"], item["sink"]
            ))
            if pairs_per_stratum == 2:
                choices = (("low", group[0]), ("high", group[-1]))
            elif pairs_per_stratum == 1:
                middle = float(np.median([item["terminal_degree_sum"] for item in group]))
                item = min(group, key=lambda candidate: (
                    abs(candidate["terminal_degree_sum"] - middle),
                    candidate["source"], candidate["sink"],
                ))
                choices = (("representative", item),)
            else:
                raise ValueError("pairs_per_stratum must be one or two")
            for degree_class, item in choices:
                chosen = dict(item)
                chosen["multiplicity_class"] = multiplicity_class
                chosen["degree_class"] = degree_class
                selected.append(chosen)
    expected = 6 * pairs_per_stratum
    if len(selected) != expected:
        raise RuntimeError(f"expected {expected} stratified pairs for {topology.name}, found {len(selected)}")
    return tuple(selected)


def _widest_capacity(rows, capacities, source, sink) -> int:
    widths = [0] * len(rows)
    widths[source] = 10**18
    pending = {source}
    while pending:
        node = max(pending, key=lambda item: widths[item])
        pending.remove(node)
        for child in rows[node]:
            candidate = min(widths[node], int(capacities[node, child]))
            if candidate > widths[child]:
                widths[child] = candidate
                pending.add(child)
    return int(widths[sink])


def generate_records(data_directory: Path, master_seed: int = 20261017) -> tuple[dict, ...]:
    records = []
    for topology_index, topology_name in enumerate(("janos-us-ca", "giul39")):
        topology = load_topology(topology_name, data_directory)
        rows = _neighbors(topology)
        n = topology.number_of_nodes
        rng = np.random.default_rng(np.random.SeedSequence([master_seed, topology_index]))
        capacities_vector, levels = _sample_capacities(
            len(topology.edges), 16, "highly_heterogeneous", rng
        )
        costs_vector = rng.integers(1, 11, size=len(topology.edges))
        lead_vector = rng.integers(1, 11, size=len(topology.edges))
        capacities = np.zeros((n, n), dtype=np.int64)
        costs = np.zeros_like(capacities)
        leads = np.zeros_like(capacities)
        attributed_edges = []
        for index, (u, v) in enumerate(topology.edges):
            capacity = int(capacities_vector[index])
            cost = int(costs_vector[index])
            lead = int(lead_vector[index])
            capacities[u, v] = capacities[v, u] = capacity
            costs[u, v] = costs[v, u] = cost
            leads[u, v] = leads[v, u] = lead
            attributed_edges.append([u, v, capacity, cost, lead])
        pairs_per_stratum = 2 if topology_name == "janos-us-ca" else 1
        for pair_index, pair in enumerate(
            select_terminal_pairs(topology, pairs_per_stratum=pairs_per_stratum), start=1
        ):
            source, sink = int(pair["source"]), int(pair["sink"])
            widest = _widest_capacity(rows, capacities, source, sink)
            for regime_name, regime in OPERATING_REGIMES.items():
                demand = max(1, int(round(regime["demand_ratio"] * widest)))
                path, ref_capacity, ref_cost, ref_lead, ref_time = _reference_path(
                    rows, capacities, costs, leads, levels, source, sink, demand
                )
                time_limit = int(ceil(ref_time * (1.0 + regime["time_slack"])))
                budget = int(ceil(demand * ref_cost * (1.0 + regime["budget_slack"])))
                record = {
                    "instance_id": f"{topology_name}_p{pair_index:02d}_{regime_name}",
                    "topology": topology_name,
                    "topology_source": "SNDlib snapshot distributed by TopoHub 1.5.1",
                    "attribute_interpretation": "synthetic reproducible QPR attributes",
                    "master_seed": master_seed,
                    "number_of_nodes": n,
                    "number_of_edges": len(topology.edges),
                    "source": source,
                    "sink": sink,
                    "source_name": topology.node_names[source],
                    "sink_name": topology.node_names[sink],
                    "pair_index": pair_index,
                    **pair,
                    "operating_regime": regime_name,
                    **regime,
                    "capacity_level_count": len(levels),
                    "capacity_levels": list(levels),
                    "demand": demand,
                    "budget": budget,
                    "time_limit": time_limit,
                    "widest_capacity": widest,
                    "reference_path": list(path),
                    "reference_capacity": ref_capacity,
                    "reference_unit_cost": ref_cost,
                    "reference_lead_time": ref_lead,
                    "reference_total_time": ref_time,
                    "edges": attributed_edges,
                }
                canonical = dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
                record["sha256"] = sha256(canonical).hexdigest()
                records.append(record)
    return tuple(records)


def record_to_arguments(record: dict) -> dict[str, object]:
    n = int(record["number_of_nodes"])
    adjacency = np.zeros((n, n), dtype=np.int64)
    capacities = np.zeros_like(adjacency)
    costs = np.zeros_like(adjacency)
    leads = np.zeros_like(adjacency)
    for u, v, capacity, cost, lead in record["edges"]:
        adjacency[u, v] = adjacency[v, u] = 1
        capacities[u, v] = capacities[v, u] = int(capacity)
        costs[u, v] = costs[v, u] = int(cost)
        leads[u, v] = leads[v, u] = int(lead)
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


__all__ = [
    "OPERATING_REGIMES", "Topology", "generate_records", "load_topology",
    "record_to_arguments", "select_terminal_pairs",
]
