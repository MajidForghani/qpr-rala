"""Independent correctness tests for the count-only implementations."""

import unittest
from math import inf

import numpy as np

from ncm_2023.ncm_2023 import ncm_2023
from ncm_2023.rala_b import rala_b
from ncm_2023.rala_c import rala_c
from ncm_2023.random_instances import generate_random_qpr_instance


def exhaustive_feasible_path_count(
    adjacency, capacities, costs, lead_times, demand, budget, time_limit,
    *, source=0, sink=None,
):
    """Count feasible simple paths without using NCM/RALA pruning rules."""
    n = len(adjacency)
    sink = n - 1 if sink is None else sink
    visited = [False] * n
    visited[source] = True
    count = 0

    def enumerate_paths(node, path_cost, path_lead, path_capacity):
        nonlocal count
        if node == sink:
            if path_lead >= time_limit or demand * path_cost > budget:
                return
            remaining_time = time_limit - path_lead
            required_capacity = (
                demand + remaining_time - 1
            ) // remaining_time
            if required_capacity <= path_capacity:
                count += 1
            return

        for child in range(n):
            if adjacency[node, child] == 0 or visited[child]:
                continue
            visited[child] = True
            enumerate_paths(
                child,
                path_cost + int(costs[node, child]),
                path_lead + int(lead_times[node, child]),
                min(path_capacity, int(capacities[node, child])),
            )
            visited[child] = False

    enumerate_paths(source, 0, 0, inf)
    return count


class CountOnlyTests(unittest.TestCase):
    def test_all_algorithms_match_independent_oracle(self):
        for seed in range(100):
            instance = generate_random_qpr_instance(7, seed=10_000 + seed)
            arguments = instance.as_ncm_kwargs()
            expected = exhaustive_feasible_path_count(**arguments)

            for name, algorithm in (
                ("NCM-2023", ncm_2023),
                ("RALA-B", rala_b),
                ("RALA-C", rala_c),
            ):
                result = algorithm(**arguments)
                self.assertEqual(
                    result.number_of_solutions,
                    expected,
                    msg=f"{name} count mismatch for seed {10_000 + seed}",
                )

    def test_results_do_not_retain_solution_collections(self):
        instance = generate_random_qpr_instance(7, seed=121)
        for algorithm in (ncm_2023, rala_b, rala_c):
            result = algorithm(**instance.as_ncm_kwargs())
            self.assertIsInstance(result.solution_count, int)
            self.assertFalse(hasattr(result, "boundary_vectors"))
            self.assertFalse(hasattr(result, "paths"))
            self.assertFalse(hasattr(result, "boundary_matrix"))


if __name__ == "__main__":
    unittest.main()
