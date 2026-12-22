"""Tests for the reproducible experiment interface."""
import csv
import tempfile

from poker_rl.benchmark import (
    read_training_manifest,
    run_baseline_benchmark,
)
import unittest
from pathlib import Path
from unittest.mock import patch

from poker_rl.cli import build_parser
from poker_rl.config import TrainConfig
from poker_rl.evaluation import confidence_interval_95, evaluate_matchup


class TrainConfigTests(unittest.TestCase):
    def test_valid_configuration(self):
        config = TrainConfig(
            algorithm="dqn",
            seed=42,
            budget_seconds=60,
        )

        self.assertEqual(config.algorithm, "dqn")
        self.assertEqual(config.seed, 42)
        self.assertEqual(config.budget_seconds, 60)

    def test_rejects_unknown_algorithm(self):
        with self.assertRaises(ValueError):
            TrainConfig(
                algorithm="unknown",
                seed=42,
                budget_seconds=60,
            )

    def test_rejects_nonpositive_budget(self):
        with self.assertRaises(ValueError):
            TrainConfig(
                algorithm="dqn",
                seed=42,
                budget_seconds=0,
            )

    def test_rejects_non_finite_budget(self):
        for budget_seconds in [float("nan"), float("inf")]:
            with self.subTest(budget_seconds=budget_seconds):
                with self.assertRaises(ValueError):
                    TrainConfig(
                        algorithm="dqn",
                        seed=42,
                        budget_seconds=budget_seconds,
                    )

    def test_rejects_invalid_integer_settings(self):
        invalid_settings = [
            {"seed": -1},
            {"seed": True},
            {"max_units": 2.5},
            {"log_every": False},
        ]

        for settings in invalid_settings:
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    arguments = dict(
                        algorithm="dqn",
                        seed=42,
                        budget_seconds=60,
                    )
                    arguments.update(settings)
                    TrainConfig(**arguments)

    def test_rejects_nested_run_name(self):
        with self.assertRaises(ValueError):
            TrainConfig(
                algorithm="dqn",
                seed=42,
                budget_seconds=60,
                run_name="../outside-project",
            )


class ConfidenceIntervalTests(unittest.TestCase):
    def test_empty_sample_has_no_confidence_interval(self):
        self.assertIsNone(confidence_interval_95([]))

    def test_constant_samples_have_zero_interval_width(self):
        self.assertEqual(confidence_interval_95([0.25, 0.25, 0.25]), 0.0)

    def test_rejects_non_finite_single_sample(self):
        with self.assertRaisesRegex(ValueError, "must be finite"):
            confidence_interval_95([float("nan")])

    def test_single_value_has_no_interval(self):
        self.assertIsNone(
            confidence_interval_95([1.0])
        )

    def test_five_value_interval(self):
        interval = confidence_interval_95(
            [1.0, 2.0, 3.0, 4.0, 5.0]
        )

        self.assertAlmostEqual(
            interval,
            1.963,
            places=3,
        )

    def test_rejects_non_finite_values(self):
        for value in [float("nan"), float("inf")]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError,
                    "must be finite",
                ):
                    confidence_interval_95([0.1, value])


class EvaluationInputTests(unittest.TestCase):
    def test_nonfinite_payoffs_do_not_overwrite_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "matchup.csv"
            output.write_text("previous evaluation\n")
            with patch("poker_rl.evaluation.tournament", side_effect=[[0.0], [0.0, float("nan")]]):
                with self.assertRaisesRegex(ValueError, "Seat payoffs must be finite"):
                    evaluate_matchup("random", "random", [17], 2, output)
            self.assertEqual(output.read_text(), "previous evaluation\n")

    def test_seeded_matchup_writes_reproducible_results(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.csv"
            second = Path(directory) / "second.csv"
            evaluate_matchup("random", "random", [17], 8, first)
            evaluate_matchup("random", "random", [17], 8, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_empty_seed_list_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "matchup.csv"
            with self.assertRaisesRegex(ValueError, "At least one evaluation seed"):
                evaluate_matchup("random", "random", [], 2, output)
            self.assertFalse(output.exists())

    def test_rejects_invalid_game_counts(self):
        for games_per_seat in [0, True, 1.5]:
            with self.subTest(games_per_seat=games_per_seat):
                with self.assertRaisesRegex(
                    ValueError,
                    "positive integer",
                ):
                    evaluate_matchup(
                        agent_a_spec="random",
                        agent_b_spec="random",
                        seeds=[11],
                        games_per_seat=games_per_seat,
                        output_path=Path("unused.csv"),
                    )

    def test_rejects_invalid_evaluation_seeds(self):
        for seed in [-1, True, 1.5]:
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(
                    ValueError,
                    "non-negative integers",
                ):
                    evaluate_matchup(
                        agent_a_spec="random",
                        agent_b_spec="random",
                        seeds=[seed],
                        games_per_seat=10,
                        output_path=Path("unused.csv"),
                    )

    def test_rejects_seed_outside_numpy_range_before_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "matchup.csv"
            with self.assertRaisesRegex(ValueError, "seeds must be less than"):
                evaluate_matchup("random", "random", [17, 2**32], 2, output)
            self.assertFalse(output.exists())

    def test_rejects_duplicate_evaluation_seeds(self):
        with self.assertRaises(ValueError):
            evaluate_matchup(
                agent_a_spec="random",
                agent_b_spec="random",
                seeds=[11, 11],
                games_per_seat=10,
                output_path=Path("unused.csv"),
            )

class BenchmarkManifestTests(unittest.TestCase):
    def test_empty_manifest_reports_missing_header(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            manifest.touch()
            with self.assertRaisesRegex(ValueError, "has no header"):
                read_training_manifest(manifest)

    def test_reports_missing_manifest_column(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            manifest.write_text("algorithm,training_seed,budget_seconds\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing fields: run_directory"):
                read_training_manifest(manifest)

    def test_rejects_mismatched_seed_sets(self):
        row = {
            "algorithm": "dqn",
            "training_seed": 1,
            "budget_seconds": 300,
            "run_directory": "run",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_manifest(directory, [row, dict(row, algorithm="nfsp", training_seed=2),
                     dict(row, algorithm="cfr")])
            with self.assertRaisesRegex(ValueError, "same training seeds"):
                read_training_manifest(path)

    def test_rejects_duplicate_training_run(self):
        row = {
            "algorithm": "dqn",
            "training_seed": 1,
            "budget_seconds": 300,
            "run_directory": "run",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_manifest(directory, [row, row])
            with self.assertRaisesRegex(ValueError, "Duplicate training run"):
                read_training_manifest(path)

    def test_rejects_negative_training_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_manifest(directory, [{
                "algorithm": algorithm,
                "training_seed": -1,
                "budget_seconds": 300,
                "run_directory": algorithm,
            } for algorithm in ("dqn", "nfsp", "cfr")])
            with self.assertRaisesRegex(ValueError, "non-negative"):
                read_training_manifest(path)

    def test_rejects_invalid_training_budgets(self):
        with tempfile.TemporaryDirectory() as directory:
            for budget in (0, -1, float("inf"), float("nan")):
                with self.subTest(budget=budget):
                    path = self.write_manifest(directory, [{
                        "algorithm": "dqn",
                        "training_seed": 1,
                        "budget_seconds": budget,
                        "run_directory": "run",
                    }])
                    with self.assertRaisesRegex(ValueError, "finite and positive"):
                        read_training_manifest(path)

    def write_manifest(self, directory, rows):
        manifest_path = Path(directory) / "manifest.csv"

        with manifest_path.open(
            "w",
            newline="",
        ) as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=[
                    "algorithm",
                    "training_seed",
                    "budget_seconds",
                    "run_directory",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

        return manifest_path

    def test_accepts_matched_training_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [
                {
                    "algorithm": algorithm,
                    "training_seed": 1,
                    "budget_seconds": 300,
                    "run_directory": (
                        Path(directory) / algorithm
                    ),
                }
                for algorithm in ("dqn", "nfsp", "cfr")
            ]

            manifest_path = self.write_manifest(
                directory,
                rows,
            )

            runs, seeds, budget = read_training_manifest(
                manifest_path
            )

            self.assertEqual(seeds, [1])
            self.assertEqual(budget, 300)
            self.assertEqual(len(runs), 3)

    def test_rejects_unequal_training_budgets(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [
                {
                    "algorithm": "dqn",
                    "training_seed": 1,
                    "budget_seconds": 300,
                    "run_directory": (
                        Path(directory) / "dqn"
                    ),
                },
                {
                    "algorithm": "nfsp",
                    "training_seed": 1,
                    "budget_seconds": 300,
                    "run_directory": (
                        Path(directory) / "nfsp"
                    ),
                },
                {
                    "algorithm": "cfr",
                    "training_seed": 1,
                    "budget_seconds": 600,
                    "run_directory": (
                        Path(directory) / "cfr"
                    ),
                },
            ]

            manifest_path = self.write_manifest(
                directory,
                rows,
            )

            with self.assertRaises(ValueError):
                read_training_manifest(manifest_path)

    def test_rejects_invalid_evaluation_seeds(self):
        for evaluation_seeds in [[-1], [True], [1.5], [11, 11]]:
            with self.subTest(evaluation_seeds=evaluation_seeds):
                with self.assertRaises(ValueError):
                    run_baseline_benchmark(
                        manifest_path=Path("unused.csv"),
                        evaluation_seeds=evaluation_seeds,
                        games_per_seat=10,
                        raw_output_path=Path("unused-raw.csv"),
                        summary_output_path=Path("unused-summary.csv"),
                    )

    def test_rejects_invalid_baseline_game_counts(self):
        for games_per_seat in [0, True, 1.5]:
            with self.subTest(games_per_seat=games_per_seat):
                with self.assertRaisesRegex(
                    ValueError,
                    "positive integer",
                ):
                    run_baseline_benchmark(
                        manifest_path=Path("unused.csv"),
                        evaluation_seeds=[11],
                        games_per_seat=games_per_seat,
                        raw_output_path=Path("unused-raw.csv"),
                        summary_output_path=Path("unused-summary.csv"),
                    )

class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.parser = build_parser()

    def test_train_command(self):
        args = self.parser.parse_args(
            [
                "train",
                "--algorithm",
                "nfsp",
                "--seed",
                "7",
                "--budget-seconds",
                "30",
            ]
        )

        self.assertEqual(args.command, "train")
        self.assertEqual(args.algorithm, "nfsp")
        self.assertEqual(args.seed, 7)
        self.assertEqual(args.budget_seconds, 30)

    def test_evaluate_command(self):
        args = self.parser.parse_args(
            [
                "evaluate",
                "--agent-a",
                "artifacts/agent-a",
                "--agent-b",
                "random",
                "--output",
                "results/test.csv",
            ]
        )

        self.assertEqual(args.command, "evaluate")
        self.assertEqual(
            args.agent_a,
            "artifacts/agent-a",
        )
        self.assertEqual(args.agent_b, "random")
        self.assertEqual(
            args.output,
            Path("results/test.csv"),
        )
        self.assertEqual(
            args.seeds,
            [11, 22, 33, 44, 55],
        )

    def test_suite_command(self):
        args = self.parser.parse_args(
            [
                "suite",
                "--algorithms",
                "dqn",
                "nfsp",
                "cfr",
                "--seeds",
                "1",
                "2",
                "3",
                "--budget-seconds",
                "300",
                "--output",
                "results/training_manifest.csv",
            ]
        )

        self.assertEqual(args.command, "suite")
        self.assertEqual(
            args.algorithms,
            ["dqn", "nfsp", "cfr"],
        )
        self.assertEqual(args.seeds, [1, 2, 3])
        self.assertEqual(args.budget_seconds, 300)
        self.assertEqual(
            args.output,
            Path("results/training_manifest.csv"),
        )
    def test_benchmark_command(self):
        args = self.parser.parse_args(
            [
                "benchmark",
                "--manifest",
                "artifacts/suite.csv",
                "--evaluation-seeds",
                "11",
                "22",
                "--games-per-seat",
                "1000",
                "--raw-output",
                "results/raw.csv",
                "--summary-output",
                "results/summary.csv",
            ]
        )

        self.assertEqual(args.command, "benchmark")
        self.assertEqual(
            args.manifest,
            Path("artifacts/suite.csv"),
        )
        self.assertEqual(
            args.evaluation_seeds,
            [11, 22],
        )
        self.assertEqual(args.games_per_seat, 1000)

    def test_pool_train_command(self):
        args = self.parser.parse_args(
            [
                "pool-train",
                "--strategy",
                "uncertainty",
                "--seed",
                "9",
                "--budget-seconds",
                "300",
                "--checkpoint-seconds",
                "30",
                "--evaluation-games",
                "100",
                "--max-pool-size",
                "10",
            ]
        )

        self.assertEqual(args.command, "pool-train")
        self.assertEqual(
            args.strategy,
            "uncertainty",
        )
        self.assertEqual(args.seed, 9)
        self.assertEqual(args.budget_seconds, 300)
        self.assertEqual(args.checkpoint_seconds, 30)
        self.assertEqual(args.evaluation_games, 100)
        self.assertEqual(args.max_pool_size, 10)
    def test_pool_suite_command(self):
        args = self.parser.parse_args(
            [
                "pool-suite",
                "--strategies",
                "latest",
                "uniform",
                "pfsp",
                "uncertainty",
                "--seeds",
                "1",
                "2",
                "--budget-seconds",
                "300",
                "--checkpoint-seconds",
                "30",
                "--evaluation-games",
                "100",
                "--max-pool-size",
                "10",
                "--output",
                "results/pool_suite.csv",
            ]
        )

        self.assertEqual(
            args.command,
            "pool-suite",
        )
        self.assertEqual(
            args.strategies,
            [
                "latest",
                "uniform",
                "pfsp",
                "uncertainty",
            ],
        )
        self.assertEqual(args.seeds, [1, 2])
        self.assertEqual(
            args.budget_seconds,
            300,
        )
        self.assertEqual(
            args.checkpoint_seconds,
            30,
        )
        self.assertEqual(
            args.evaluation_games,
            100,
        )
        self.assertEqual(
            args.max_pool_size,
            10,
        )
        self.assertEqual(
            args.output,
            Path("results/pool_suite.csv"),
        )

    def test_pool_benchmark_command(self):
        args = self.parser.parse_args(
            [
                "pool-benchmark",
                "--pool-manifest",
                "artifacts/pool.csv",
                "--baseline-manifest",
                "results/baseline.csv",
                "--evaluation-seeds",
                "11",
                "22",
                "--games-per-seat",
                "2000",
                "--raw-output",
                "results/pool_raw.csv",
                "--summary-output",
                "results/pool_summary.csv",
                "--aggregate-output",
                "results/pool_aggregate.csv",
            ]
        )

        self.assertEqual(
            args.command,
            "pool-benchmark",
        )
        self.assertEqual(
            args.pool_manifest,
            Path("artifacts/pool.csv"),
        )
        self.assertEqual(
            args.baseline_manifest,
            Path("results/baseline.csv"),
        )
        self.assertEqual(
            args.evaluation_seeds,
            [11, 22],
        )
        self.assertEqual(
            args.games_per_seat,
            2000,
        )
        self.assertEqual(
            args.raw_output,
            Path("results/pool_raw.csv"),
        )
        self.assertEqual(
            args.summary_output,
            Path("results/pool_summary.csv"),
        )
        self.assertEqual(
            args.aggregate_output,
            Path("results/pool_aggregate.csv"),
        )

    def test_pool_analyze_command(self):
        args = self.parser.parse_args(
            [
                "pool-analyze",
                "--raw-input",
                "results/pool_benchmark_raw.csv",
                "--output",
                "results/pool_benchmark_paired.csv",
            ]
        )

        self.assertEqual(
            args.command,
            "pool-analyze",
        )
        self.assertEqual(
            args.raw_input,
            Path(
                "results/"
                "pool_benchmark_raw.csv"
            ),
        )
        self.assertEqual(
            args.output,
            Path(
                "results/"
                "pool_benchmark_paired.csv"
            ),
        )

    def test_ablation_suite_command(self):
        args = self.parser.parse_args(
            [
                "ablation-suite",
                "--labels",
                "beta-0",
                "beta-2",
                "pool-5",
                "pool-10",
                "pool-20",
                "--seeds",
                "1",
                "2",
                "--budget-seconds",
                "300",
                "--evaluation-games",
                "100",
                "--output",
                "artifacts/ablation_manifest.csv",
            ]
        )

        self.assertEqual(
            args.command,
            "ablation-suite",
        )
        self.assertEqual(
            args.labels,
            [
                "beta-0",
                "beta-2",
                "pool-5",
                "pool-10",
                "pool-20",
            ],
        )
        self.assertEqual(
            args.seeds,
            [1, 2],
        )
        self.assertEqual(
            args.budget_seconds,
            300,
        )
        self.assertEqual(
            args.evaluation_games,
            100,
        )
        self.assertEqual(
            args.output,
            Path(
                "artifacts/"
                "ablation_manifest.csv"
            ),
        )
    def test_ablation_benchmark_command(self):
        args = self.parser.parse_args(
            [
                "ablation-benchmark",
                "--ablation-manifest",
                "artifacts/ablation_manifest.csv",
                "--baseline-manifest",
                "artifacts/baseline_manifest.csv",
                "--evaluation-seeds",
                "11",
                "22",
                "--games-per-seat",
                "2000",
                "--raw-output",
                "results/ablation_raw.csv",
                "--summary-output",
                "results/ablation_summary.csv",
                "--aggregate-output",
                "results/ablation_aggregate.csv",
            ]
        )

        self.assertEqual(
            args.command,
            "ablation-benchmark",
        )
        self.assertEqual(
            args.ablation_manifest,
            Path("artifacts/ablation_manifest.csv"),
        )
        self.assertEqual(
            args.baseline_manifest,
            Path("artifacts/baseline_manifest.csv"),
        )
        self.assertEqual(
            args.evaluation_seeds,
            [11, 22],
        )
        self.assertEqual(
            args.games_per_seat,
            2000,
        )
        self.assertEqual(
            args.raw_output,
            Path("results/ablation_raw.csv"),
        )
        self.assertEqual(
            args.summary_output,
            Path("results/ablation_summary.csv"),
        )
        self.assertEqual(
            args.aggregate_output,
            Path("results/ablation_aggregate.csv"),
        )

    def test_ablation_analyze_command(self):
        args = self.parser.parse_args(
            [
                "ablation-analyze",
                "--ablation-raw-input",
                "results/ablation_raw.csv",
                "--primary-raw-input",
                "results/pool_raw.csv",
                "--output",
                "results/ablation_paired.csv",
            ]
        )

        self.assertEqual(
            args.command,
            "ablation-analyze",
        )
        self.assertEqual(
            args.ablation_raw_input,
            Path("results/ablation_raw.csv"),
        )
        self.assertEqual(
            args.primary_raw_input,
            Path("results/pool_raw.csv"),
        )
        self.assertEqual(
            args.output,
            Path("results/ablation_paired.csv"),
        )

if __name__ == "__main__":
    unittest.main()
