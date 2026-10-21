import unittest

import numpy as np

from ncm_2023 import generate_random_qpr_instance, ncm_2023, rala_b


def matrix_from_edges(n, edges, values):
    matrix = np.zeros((n, n), dtype=int)
    for (u, v), value in zip(edges, values, strict=True):
        matrix[u, v] = matrix[v, u] = value
    return matrix


class RALABTests(unittest.TestCase):
    def test_published_five_node_example(self):
        edges = [
            (0, 1), (0, 2), (0, 3), (1, 3),
            (1, 4), (2, 3), (2, 4), (3, 4),
        ]
        adjacency = matrix_from_edges(5, edges, [1] * 8)
        capacities = matrix_from_edges(5, edges, [4, 2, 5, 4, 3, 3, 4, 5])
        lead_times = matrix_from_edges(5, edges, [3, 1, 2, 3, 4, 3, 2, 3])
        costs = matrix_from_edges(5, edges, [2, 3, 4, 3, 2, 3, 2, 1])
        result = rala_b(adjacency, capacities, costs, lead_times, 7, 63, 9)
        self.assertEqual(result.edge_order, tuple(edges))
        self.assertEqual(result.number_of_solutions, 2)
        self.assertEqual(result.shortest_lead_to_sink, (3.0, 4.0, 2.0, 3.0, 0.0))
        self.assertEqual(result.least_cost_to_sink, (4.0, 2.0, 2.0, 1.0, 0.0))
        self.assertEqual(result.widest_capacity_to_sink[:4], (5.0, 4.0, 4.0, 5.0))

    def test_matches_ncm_on_random_instances(self):
        for seed in range(100):
            instance = generate_random_qpr_instance(8, seed=seed)
            ncm_result = ncm_2023(**instance.as_ncm_kwargs())
            rala_result = rala_b(**instance.as_ncm_kwargs())
            self.assertEqual(
                rala_result.number_of_solutions,
                ncm_result.number_of_solutions,
                msg=f"count mismatch for seed {seed}",
            )
            self.assertEqual(rala_result.edge_order, ncm_result.edge_order)

    def test_unreachable_destination_is_pruned_at_root(self):
        adjacency = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
        capacities = adjacency * 5
        costs = adjacency * 2
        lead_times = adjacency
        result = rala_b(adjacency, capacities, costs, lead_times, 3, 20, 10)
        self.assertEqual(result.number_of_solutions, 0)
        self.assertEqual(result.statistics.recursive_calls, 1)
        self.assertEqual(result.statistics.pruned_basic_unreachable, 1)
        self.assertEqual(result.statistics.examined_partial_paths, 0)

    def test_basic_budget_lookahead(self):
        adjacency = np.array([
            [0, 1, 1, 0], [0, 0, 0, 1],
            [0, 0, 0, 1], [0, 0, 0, 0],
        ])
        capacities = adjacency * 5
        costs = np.array([
            [0, 1, 1, 0], [0, 0, 0, 20],
            [0, 0, 0, 1], [0, 0, 0, 0],
        ])
        lead_times = adjacency
        result = rala_b(
            adjacency, capacities, costs, lead_times, 2, 10, 10, directed=True
        )
        self.assertEqual(result.number_of_solutions, 1)
        self.assertGreaterEqual(result.statistics.pruned_basic_budget, 1)


if __name__ == "__main__":
    unittest.main()
