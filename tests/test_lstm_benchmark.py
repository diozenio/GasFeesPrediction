from __future__ import annotations

import contextlib
import io
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.experiments.run_lstm_benchmark import build_parser
from src.experiments.lstm_benchmark import (
    FeatureSpec,
    aggregate_benchmark_results,
    aggregate_epoch_history_dataframe,
    build_scaled_splits,
    inverse_transform_target,
    r2_accuracy_pct,
    run_single_benchmark,
    selected_training_window,
    temporal_sample_split,
    write_benchmark_csv_outputs,
)
from src.features.build_features import SequenceConfig


class LstmBenchmarkSplitTests(unittest.TestCase):
    def test_temporal_split_uses_70_15_15(self) -> None:
        train_end, val_end, sample_end = temporal_sample_split(100)

        self.assertEqual(train_end, 70)
        self.assertEqual(val_end, 85)
        self.assertEqual(sample_end, 100)

    def test_selected_training_window_uses_recent_tail(self) -> None:
        self.assertEqual(
            selected_training_window(
                original_train_samples=70,
                train_fraction=0.25,
            ),
            (53, 70),
        )
        self.assertEqual(
            selected_training_window(
                original_train_samples=70,
                train_fraction=0.50,
            ),
            (35, 70),
        )
        self.assertEqual(
            selected_training_window(
                original_train_samples=70,
                train_fraction=1.00,
            ),
            (0, 70),
        )

    def test_fraction_changes_train_only_and_preserves_val_test(self) -> None:
        df = pd.DataFrame({"Mean": np.arange(130, dtype=float)})
        feature_spec = FeatureSpec(feature_columns=["Mean"], target_column="Mean")
        config = SequenceConfig(target_column="Mean", window_size=10, forecast_horizon=1)

        split_25 = build_scaled_splits(
            df,
            feature_spec,
            config,
            train_fraction=0.25,
        )
        split_100 = build_scaled_splits(
            df,
            feature_spec,
            config,
            train_fraction=1.0,
        )

        self.assertLess(
            split_25.metadata.selected_train_samples,
            split_100.metadata.selected_train_samples,
        )
        self.assertEqual(split_25.metadata.val_samples, split_100.metadata.val_samples)
        self.assertEqual(split_25.metadata.test_samples, split_100.metadata.test_samples)
        self.assertEqual(split_25.X_val.shape, split_100.X_val.shape)
        self.assertEqual(split_25.X_test.shape, split_100.X_test.shape)

    def test_scaler_is_fit_on_effective_training_rows_only(self) -> None:
        df = pd.DataFrame({"Mean": np.arange(130, dtype=float)})
        feature_spec = FeatureSpec(feature_columns=["Mean"], target_column="Mean")
        config = SequenceConfig(target_column="Mean", window_size=10, forecast_horizon=1)

        split = build_scaled_splits(
            df,
            feature_spec,
            config,
            train_fraction=0.25,
        )

        self.assertEqual(split.scaler.data_min_[0], split.metadata.fit_start_row)
        self.assertEqual(split.scaler.data_max_[0], split.metadata.fit_end_row - 1)


class LstmBenchmarkMetricTests(unittest.TestCase):
    def test_inverse_transform_target_restores_original_scale(self) -> None:
        scaler = MinMaxScaler()
        scaler.fit(np.array([[10.0], [20.0], [30.0]]))

        restored = inverse_transform_target(np.array([0.0, 0.5, 1.0]), scaler, 0)

        np.testing.assert_allclose(restored, np.array([10.0, 20.0, 30.0]))

    def test_r2_accuracy_pct(self) -> None:
        y_true = np.array([1.0, 2.0, 3.0])

        self.assertEqual(r2_accuracy_pct(y_true, y_true), 100.0)


def _fake_benchmark_result(
    *,
    repeat_index: int,
    rmse: float,
    mae: float,
    train_seconds: float,
    history: dict[str, list[float]],
) -> dict[str, object]:
    return {
        "run_id": f"batch_u32_train025_r{repeat_index:03d}",
        "batch_id": "batch",
        "created_at": "2026-01-01T00:00:00+00:00",
        "units": 32,
        "train_fraction": 0.25,
        "train_fraction_pct": 25.0,
        "repeat_index": repeat_index,
        "repeat_count": 2,
        "best_repeat": None,
        "aggregation_level": "repeat",
        "batch_size": 8,
        "max_epochs": 10,
        "epochs_ran": len(history.get("loss", [])),
        "train_seconds": train_seconds,
        "accuracy_pct": 90.0 - rmse,
        "r2_score": (90.0 - rmse) / 100.0,
        "mae": mae,
        "rmse": rmse,
        "mse": rmse**2,
        "final_train_loss": history["loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "best_val_loss": min(history["val_loss"]),
        "peak_rss_mb": 100.0 + repeat_index,
        "avg_cpu_percent": 10.0 + repeat_index,
        "peak_cpu_percent": 20.0 + repeat_index,
        "peak_gpu_memory_mb": None,
        "avg_gpu_utilization_percent": None,
        "peak_gpu_utilization_percent": None,
        "model_path": f"/tmp/model_{repeat_index}.h5",
        "scaler_path": f"/tmp/scaler_{repeat_index}.pkl",
        "history_path": f"/tmp/history_{repeat_index}.csv",
        "metrics_path": f"/tmp/metrics_{repeat_index}.csv",
        "feature_columns": ["Mean"],
        "target_column": "Mean",
        "window_size": 5,
        "forecast_horizon": 1,
        "history": history,
        "total_sequences": 100,
        "original_train_samples": 70,
        "selected_train_samples": 17,
        "val_samples": 15,
        "test_samples": 15,
        "train_start_sample": 53,
        "train_end_sample": 70,
        "val_start_sample": 70,
        "val_end_sample": 85,
        "test_start_sample": 85,
        "test_end_sample": 100,
        "fit_start_row": 48,
        "fit_end_row": 70,
    }


class LstmBenchmarkAggregationTests(unittest.TestCase):
    def test_aggregate_results_averages_metrics_and_selects_best_repeat(self) -> None:
        results = [
            _fake_benchmark_result(
                repeat_index=1,
                rmse=4.0,
                mae=2.0,
                train_seconds=10.0,
                history={"loss": [2.0, 1.0], "val_loss": [3.0, 2.0]},
            ),
            _fake_benchmark_result(
                repeat_index=2,
                rmse=2.0,
                mae=1.0,
                train_seconds=14.0,
                history={"loss": [4.0], "val_loss": [5.0]},
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            summary = aggregate_benchmark_results(results, output_root=tmp)

        self.assertEqual(summary["run_id"], "batch_u32_train025")
        self.assertEqual(summary["repeat_count"], 2)
        self.assertEqual(summary["best_repeat"], 2)
        self.assertEqual(summary["model_path"], "/tmp/model_2.h5")
        self.assertEqual(summary["scaler_path"], "/tmp/scaler_2.pkl")
        self.assertAlmostEqual(summary["rmse"], 3.0)
        self.assertAlmostEqual(summary["std_rmse"], 1.0)
        self.assertAlmostEqual(summary["mae"], 1.5)
        self.assertEqual(summary["epochs_ran"], 2)
        self.assertAlmostEqual(summary["avg_epochs_ran"], 1.5)
        self.assertEqual(summary["history"]["loss"], [3.0, 1.0])

    def test_aggregate_epoch_history_handles_different_history_lengths(self) -> None:
        results = [
            _fake_benchmark_result(
                repeat_index=1,
                rmse=4.0,
                mae=2.0,
                train_seconds=10.0,
                history={"loss": [2.0, 1.0], "val_loss": [3.0, 2.0]},
            ),
            _fake_benchmark_result(
                repeat_index=2,
                rmse=2.0,
                mae=1.0,
                train_seconds=14.0,
                history={"loss": [4.0], "val_loss": [5.0]},
            ),
        ]

        frame = aggregate_epoch_history_dataframe(results)

        self.assertEqual(list(frame["epoch"]), [1, 2])
        self.assertEqual(list(frame["repeats_at_epoch"]), [2, 1])
        self.assertAlmostEqual(float(frame.loc[0, "loss"]), 3.0)
        self.assertAlmostEqual(float(frame.loc[0, "std_loss"]), 1.0)
        self.assertAlmostEqual(float(frame.loc[1, "loss"]), 1.0)

    def test_write_benchmark_csv_outputs_creates_google_studio_files(self) -> None:
        results = [
            _fake_benchmark_result(
                repeat_index=1,
                rmse=4.0,
                mae=2.0,
                train_seconds=10.0,
                history={"loss": [2.0, 1.0], "val_loss": [3.0, 2.0]},
            ),
            _fake_benchmark_result(
                repeat_index=2,
                rmse=2.0,
                mae=1.0,
                train_seconds=14.0,
                history={"loss": [4.0], "val_loss": [5.0]},
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            summary = aggregate_benchmark_results(results, output_root=tmp)
            paths = write_benchmark_csv_outputs(
                output_root=tmp,
                batch_id="batch",
                run_results=results,
                summary_results=[summary],
            )

            for path in paths.values():
                self.assertTrue(path.exists())
            runs = pd.read_csv(paths["runs"])
            summary_frame = pd.read_csv(paths["summary"])
            summary_history = pd.read_csv(paths["summary_epoch_history"])

        self.assertEqual(len(runs), 2)
        self.assertEqual(len(summary_frame), 1)
        self.assertEqual(summary_frame.loc[0, "feature_columns"], "Mean")
        self.assertEqual(list(summary_history["repeats_at_epoch"]), [2, 1])


class LstmBenchmarkCliTests(unittest.TestCase):
    def test_repeats_defaults_to_ten(self) -> None:
        args = build_parser().parse_args([])

        self.assertEqual(args.repeats, 10)

    def test_repeats_must_be_positive(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["--repeats", "0"])


@unittest.skipUnless(
    importlib.util.find_spec("tensorflow") is not None,
    "tensorflow is not installed",
)
class LstmBenchmarkSmokeTests(unittest.TestCase):
    def test_single_run_writes_artifacts_without_postgres(self) -> None:
        df = pd.DataFrame({"Mean": np.linspace(1.0, 100.0, 90)})
        feature_spec = FeatureSpec(feature_columns=["Mean"], target_column="Mean")
        config = SequenceConfig(target_column="Mean", window_size=5, forecast_horizon=1)

        with tempfile.TemporaryDirectory() as tmp:
            result = run_single_benchmark(
                df=df,
                feature_spec=feature_spec,
                config=config,
                batch_id="test_batch",
                output_root=tmp,
                units=4,
                train_fraction=0.25,
                epochs=1,
                batch_size=8,
                seed=7,
                verbose_training=0,
            )

            self.assertEqual(result["epochs_ran"], 1)
            self.assertTrue(Path(result["metrics_path"]).exists())
            self.assertTrue(Path(result["history_path"]).exists())
            self.assertEqual(Path(result["metrics_path"]).suffix, ".csv")
            self.assertEqual(Path(result["history_path"]).suffix, ".csv")
            self.assertTrue(Path(result["scaler_path"]).exists())


if __name__ == "__main__":
    unittest.main()
