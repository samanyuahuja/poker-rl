"""Tests for historical-opponent selection rules."""

import unittest

import numpy as np

from poker_rl.opponent_selection import (
    select_opponent,
    selection_probabilities,
)


class SelectionProbabilityTests(unittest.TestCase):
    def test_rejects_sampling_probabilities_that_do_not_sum_to_one(self):
        with self.assertRaisesRegex(ValueError, "sum to one"):
            select_opponent([0.2, 0.3], np.random.default_rng(42))

    def test_rejects_nonfinite_tuning_values(self):
        for setting in ("beta", "temperature"):
            for value in (float("nan"), float("inf")):
                with self.subTest(setting=setting, value=value):
                    with self.assertRaisesRegex(ValueError, f"{setting} must be finite"):
                        selection_probabilities(
                            "uncertainty", [0.5], [2], **{setting: value}
                        )

    def test_latest_selects_newest_opponent(self):
        probabilities = selection_probabilities(
            strategy="latest",
            loss_rates=[0.9, 0.2, 0.5],
            evaluation_counts=[10, 10, 10],
        )

        np.testing.assert_allclose(
            probabilities,
            [0.0, 0.0, 1.0],
        )

    def test_uniform_assigns_equal_probability(self):
        probabilities = selection_probabilities(
            strategy="uniform",
            loss_rates=[0.9, 0.2, 0.5],
            evaluation_counts=[10, 10, 10],
        )

        np.testing.assert_allclose(
            probabilities,
            [1 / 3, 1 / 3, 1 / 3],
        )

    def test_pfsp_falls_back_to_uniform_when_all_losses_are_zero(self):
        probabilities = selection_probabilities(
            strategy="pfsp",
            loss_rates=[0.0, 0.0, 0.0],
            evaluation_counts=[1, 10, 100],
            epsilon=0,
        )
        np.testing.assert_allclose(probabilities, [1 / 3] * 3)

    def test_pfsp_prioritizes_larger_weakness(self):
        probabilities = selection_probabilities(
            strategy="pfsp",
            loss_rates=[0.1, 0.8],
            evaluation_counts=[100, 100],
            epsilon=0,
        )

        self.assertGreater(
            probabilities[1],
            probabilities[0],
        )
        self.assertAlmostEqual(
            float(probabilities.sum()),
            1.0,
        )

    def test_uncertainty_prioritizes_less_evaluated_opponent(self):
        probabilities = selection_probabilities(
            strategy="uncertainty",
            loss_rates=[0.5, 0.5],
            evaluation_counts=[100, 1],
            beta=1.0,
            epsilon=0,
        )

        self.assertGreater(
            probabilities[1],
            probabilities[0],
        )
        self.assertAlmostEqual(
            float(probabilities.sum()),
            1.0,
        )

    def test_uncertainty_accepts_counts_with_an_overflowing_float_sum(self):
        probabilities = selection_probabilities(
            strategy="uncertainty",
            loss_rates=[0.0, 1.0],
            evaluation_counts=[10**308, 10**308],
            epsilon=0,
        )

        np.testing.assert_allclose(probabilities, [0.26894142, 0.73105858])

    def test_uncertainty_rejects_overflowing_priorities(self):
        with self.assertRaisesRegex(ValueError, "priorities must be finite"):
            selection_probabilities(
                strategy="uncertainty",
                loss_rates=[0.0, 1.0],
                evaluation_counts=[0, 100],
                beta=1e308,
            )

    def test_uncertainty_with_tiny_temperature(self):
        probabilities = selection_probabilities(
            strategy="uncertainty",
            loss_rates=[0.5, 1.0, 1.0],
            evaluation_counts=[1, 1, 1],
            beta=0,
            epsilon=0,
            temperature=1e-310,
        )

        np.testing.assert_array_equal(probabilities, [0.0, 0.5, 0.5])

    def test_uniform_mixture_keeps_probability_positive(self):
        probabilities = selection_probabilities(
            strategy="pfsp",
            loss_rates=[0.0, 1.0],
            evaluation_counts=[100, 100],
            epsilon=0.1,
        )

        self.assertGreater(probabilities[0], 0)
        self.assertGreater(probabilities[1], 0)

    def test_rejects_non_finite_matchup_statistics(self):
        invalid_inputs = [
            ([float("nan"), 0.5], [10, 10]),
            ([0.5, 0.5], [10, float("inf")]),
        ]

        for loss_rates, evaluation_counts in invalid_inputs:
            with self.subTest(
                loss_rates=loss_rates,
                evaluation_counts=evaluation_counts,
            ):
                with self.assertRaises(ValueError):
                    selection_probabilities(
                        strategy="uncertainty",
                        loss_rates=loss_rates,
                        evaluation_counts=evaluation_counts,
                    )

    def test_rejects_non_finite_sampling_probabilities(self):
        random_generator = np.random.default_rng(42)

        with self.assertRaises(ValueError):
            select_opponent(
                [float("nan"), float("nan")],
                random_generator,
            )

    def test_rejects_fractional_evaluation_counts(self):
        with self.assertRaises(ValueError):
            selection_probabilities(
                strategy="uncertainty",
                loss_rates=[0.5, 0.5],
                evaluation_counts=[10, 2.5],
            )

    def test_sampling_accepts_rounded_probabilities(self):
        index = select_opponent(
            [0.0, 0.999999],
            np.random.default_rng(42),
        )

        self.assertEqual(index, 1)

    def test_seeded_sampling_is_reproducible(self):
        first_generator = np.random.default_rng(42)
        second_generator = np.random.default_rng(42)

        first_samples = [
            select_opponent(
                [0.2, 0.8],
                first_generator,
            )
            for _ in range(20)
        ]
        second_samples = [
            select_opponent(
                [0.2, 0.8],
                second_generator,
            )
            for _ in range(20)
        ]

        self.assertEqual(
            first_samples,
            second_samples,
        )


if __name__ == "__main__":
    unittest.main()
