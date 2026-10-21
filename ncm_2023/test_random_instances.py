import unittest

import numpy as np

from ncm_2023 import generate_random_qpr_instance, ncm_2023


class RandomInstanceTests(unittest.TestCase):
    def test_same_seed_reproduces_every_input(self):
        first = generate_random_qpr_instance(20, seed=20260902)
        second = generate_random_qpr_instance(20, seed=20260902)
        for name in ("adjacency", "capacities", "costs", "lead_times"):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        self.assertEqual(first.demand, second.demand)
        self.assertEqual(first.budget, second.budget)
        self.assertEqual(first.time_limit, second.time_limit)
        self.assertEqual(first.witness_path, second.witness_path)

    def test_different_seeds_produce_different_instances(self):
        first = generate_random_qpr_instance(20, seed=1)
        second = generate_random_qpr_instance(20, seed=2)
        self.assertFalse(np.array_equal(first.capacities, second.capacities))

    def test_default_edge_count_is_sparse_and_bounded(self):
        for n in (2, 5, 20, 50):
            instance = generate_random_qpr_instance(n, seed=n)
            complete = n * (n - 1) // 2
            expected_low = min(complete, n - 1 + ceil_int(0.25 * n))
            expected_high = min(complete, n - 1 + int(np.floor(n)))
            self.assertGreaterEqual(instance.number_of_edges, expected_low)
            self.assertLessEqual(instance.number_of_edges, expected_high)

    def test_exact_edge_interval(self):
        instance = generate_random_qpr_instance(15, seed=7, edge_count_range=(25, 25))
        self.assertEqual(instance.number_of_edges, 25)

    def test_witness_and_ncm_solution_are_guaranteed(self):
        for seed in range(50):
            instance = generate_random_qpr_instance(10, seed=seed)
            self.assertTrue(instance.witness_is_feasible())
            self.assertGreaterEqual(len(instance.witness_path) - 1, 2)
            result = ncm_2023(**instance.as_ncm_kwargs())
            self.assertGreaterEqual(result.number_of_solutions, 1)

    def test_matrices_are_symmetric_and_topology_is_connected(self):
        instance = generate_random_qpr_instance(30, seed=1234)
        for matrix in (
            instance.adjacency,
            instance.capacities,
            instance.costs,
            instance.lead_times,
        ):
            np.testing.assert_array_equal(matrix, matrix.T)
        reached = {0}
        frontier = [0]
        while frontier:
            node = frontier.pop()
            for child in np.flatnonzero(instance.adjacency[node]):
                child = int(child)
                if child not in reached:
                    reached.add(child)
                    frontier.append(child)
        self.assertEqual(len(reached), 30)


def ceil_int(value):
    return int(np.ceil(value))


if __name__ == "__main__":
    unittest.main()
