import unittest
from collections import Counter
from itertools import combinations

import numpy as np

from ncm_2023.factorial_instances import (
    FactorialCell,
    generate_controlled_qpr_instance,
    iter_factorial_cells,
)
from ncm_2023.rala_b import rala_b
from ncm_2023.rala_c import rala_c
from ncm_2023.rala_q import rala_q


class ControlledGeneratorTests(unittest.TestCase):
    def test_oa27_design_is_pairwise_balanced(self):
        cells = list(iter_factorial_cells(capacity_level_counts=(4,)))
        self.assertEqual(len(cells), 27)
        names = (
            "size", "density", "capacity_shape", "demand_tightness",
            "time_tightness", "budget_tightness",
        )
        for first, second in combinations(names, 2):
            counts = Counter((getattr(cell, first), getattr(cell, second)) for cell in cells)
            self.assertEqual(len(counts), 9)
            self.assertEqual(set(counts.values()), {3})

    def test_pilot36_is_marginally_balanced(self):
        cells = list(iter_factorial_cells(constraint_design="pilot36"))
        self.assertEqual(len(cells), 36)
        three_level_factors = (
            "size", "density", "capacity_shape", "demand_tightness",
            "time_tightness", "budget_tightness",
        )
        for name in three_level_factors:
            counts = Counter(getattr(cell, name) for cell in cells)
            self.assertEqual(set(counts.values()), {12})
        capacity_counts = Counter(cell.capacity_level_count for cell in cells)
        self.assertEqual(set(capacity_counts.values()), {9})

    def test_factors_are_realized_and_reference_is_feasible(self):
        for index, shape in enumerate(
            ("nearly_homogeneous", "uniform", "highly_heterogeneous")
        ):
            cell = FactorialCell(
                "small", "medium", 16, shape,
                "high", "tight", "tight",
            )
            instance = generate_controlled_qpr_instance(cell, seed=800 + index)
            self.assertEqual(len(instance.realized_capacity_levels), 16)
            self.assertAlmostEqual(instance.realized_average_degree, 6.0)
            self.assertTrue(instance.reference_is_feasible())
            self.assertGreaterEqual(instance.generation_attempts, 1)
            self.assertEqual(instance.source, 0)
            self.assertEqual(instance.sink, instance.number_of_nodes - 1)
            self.assertGreaterEqual(instance.source_sink_distance, 1)
            np.testing.assert_array_equal(instance.adjacency, instance.adjacency.T)

    def test_same_seed_reproduces_instance(self):
        cell = FactorialCell(
            "small", "sparse", 8, "uniform",
            "medium", "moderate", "loose",
        )
        first = generate_controlled_qpr_instance(cell, seed=12345)
        second = generate_controlled_qpr_instance(cell, seed=12345)
        for name in ("adjacency", "capacities", "costs", "lead_times"):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        self.assertEqual(first.demand, second.demand)
        self.assertEqual(first.budget, second.budget)
        self.assertEqual(first.time_limit, second.time_limit)

    def test_three_rala_variants_agree_on_small_controlled_cases(self):
        cells = (
            FactorialCell("small", "sparse", 4, "nearly_homogeneous", "low", "tight", "loose"),
            FactorialCell("small", "sparse", 8, "uniform", "medium", "moderate", "moderate"),
            FactorialCell("small", "sparse", 16, "highly_heterogeneous", "high", "loose", "tight"),
        )
        for seed, cell in enumerate(cells, start=901):
            instance = generate_controlled_qpr_instance(cell, seed=seed)
            arguments = instance.as_ncm_kwargs()
            b = rala_b(**arguments)
            c = rala_c(**arguments)
            q = rala_q(**arguments)
            self.assertEqual(b.number_of_solutions, c.number_of_solutions)
            self.assertEqual(c.number_of_solutions, q.number_of_solutions)
            self.assertEqual(c.statistics.recursive_calls, q.statistics.recursive_calls)

if __name__ == "__main__":
    unittest.main()
