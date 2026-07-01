"""Benchmark utilities for comparing LSTM gas-fee models.

The functions in this module keep the temporal split explicit so benchmark
runs can compare different training volumes without changing validation and
test windows.
"""

from __future__ import annotations

import math
import os
import random
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

from src.features.build_features import SequenceConfig, clean_data, load_raw_data


DEFAULT_DATA_PATH = Path("data/EthereumGasFee.csv")
DEFAULT_UNITS = (32, 64, 128, 256)
DEFAULT_TRAIN_FRACTIONS = (0.25, 0.5, 1.0)
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO = 0.15
DEFAULT_WINDOW_SIZE = 30
DEFAULT_FORECAST_HORIZON = 1


@dataclass(frozen=True)
class FeatureSpec:
    feature_columns: list[str]
    target_column: str


@dataclass(frozen=True)
class SplitMetadata:
    total_sequences: int
    original_train_samples: int
    selected_train_samples: int
    val_samples: int
    test_samples: int
    train_fraction: float
    train_fraction_pct: float
    train_start_sample: int
    train_end_sample: int
    val_start_sample: int
    val_end_sample: int
    test_start_sample: int
    test_end_sample: int
    fit_start_row: int
    fit_end_row: int


@dataclass
class PreparedBenchmarkData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: MinMaxScaler
    target_feature_index: int
    metadata: SplitMetadata


def utc_batch_id(prefix: str = "benchmark") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:8]}"


def parse_int_csv(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_float_csv(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def load_benchmark_dataframe(path: str | Path) -> pd.DataFrame:
    df = load_raw_data(path)
    return clean_data(df)


def detect_feature_spec(df: pd.DataFrame) -> FeatureSpec:
    """Detect the feature and target columns used by current project datasets."""
    if "Mean" in df.columns:
        return FeatureSpec(feature_columns=["Mean"], target_column="Mean")

    feature_columns: list[str] = []
    target_column = "gas_used"
    for col in ("gas_used", "gas_limit", "base_fee", "tx_count"):
        if col in df.columns and bool(df[col].notna().any()):
            feature_columns.append(col)

    if not feature_columns:
        for col in ("avgGasPrice_Gwei", "gasLimit", "gasUsed"):
            if col in df.columns and bool(df[col].notna().any()):
                feature_columns.append(col)
        if feature_columns:
            target_column = (
                "avgGasPrice_Gwei"
                if "avgGasPrice_Gwei" in df.columns
                else feature_columns[0]
            )

    if not feature_columns:
        raise RuntimeError(
            "No feature columns found. Expected EthereumGasFee.csv with Mean, "
            "GoldRush columns, or the legacy avgGasPrice_Gwei/gasLimit/gasUsed schema."
        )

    if target_column not in feature_columns:
        target_column = feature_columns[0]

    return FeatureSpec(feature_columns=feature_columns, target_column=target_column)


def _numeric_feature_frame(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    result = df.loc[:, list(feature_columns)].copy()
    for column in feature_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result.ffill(inplace=True)
    result.bfill(inplace=True)
    if result.isna().any().any():
        missing = result.columns[result.isna().any()].tolist()
        raise ValueError(f"Feature columns still contain NaN after fill: {missing}")
    return result.astype(float)


def sequence_end_indices(n_rows: int, config: SequenceConfig) -> np.ndarray:
    min_required = config.window_size + config.forecast_horizon
    if n_rows < min_required:
        raise ValueError(
            f"Insufficient rows for window_size={config.window_size} and "
            f"forecast_horizon={config.forecast_horizon}: got {n_rows}, "
            f"need at least {min_required}."
        )
    return np.arange(config.window_size, n_rows - config.forecast_horizon + 1)


def temporal_sample_split(
    n_samples: int,
    *,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
) -> tuple[int, int, int]:
    train_end = int(n_samples * train_ratio)
    val_end = train_end + int(n_samples * val_ratio)
    if train_end < 1:
        raise ValueError("Temporal split produced an empty training set.")
    if val_end <= train_end:
        raise ValueError("Temporal split produced an empty validation set.")
    if val_end >= n_samples:
        raise ValueError("Temporal split produced an empty test set.")
    return train_end, val_end, n_samples


def selected_training_window(
    *,
    original_train_samples: int,
    train_fraction: float,
) -> tuple[int, int]:
    if not 0 < train_fraction <= 1:
        raise ValueError("train_fraction must be in the interval (0, 1].")
    selected = max(1, int(original_train_samples * train_fraction))
    return original_train_samples - selected, original_train_samples


def inverse_transform_target(
    scaled_values: np.ndarray | Sequence[float],
    scaler: MinMaxScaler,
    target_feature_index: int,
) -> np.ndarray:
    arr = np.asarray(scaled_values, dtype=np.float64)
    return (arr - scaler.min_[target_feature_index]) / scaler.scale_[target_feature_index]


def r2_accuracy_pct(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    return float(r2_score(y_true, y_pred) * 100.0)


def build_scaled_splits(
    df: pd.DataFrame,
    feature_spec: FeatureSpec,
    config: SequenceConfig,
    *,
    train_fraction: float,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
) -> PreparedBenchmarkData:
    feature_frame = _numeric_feature_frame(df, feature_spec.feature_columns)
    raw_values = feature_frame.to_numpy(dtype=np.float64)
    target_index = feature_spec.feature_columns.index(feature_spec.target_column)

    ends = sequence_end_indices(len(feature_frame), config)
    n_samples = len(ends)
    train_end, val_end, sample_end = temporal_sample_split(
        n_samples,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
    train_start, selected_train_end = selected_training_window(
        original_train_samples=train_end,
        train_fraction=train_fraction,
    )

    selected_ends = ends[train_start:selected_train_end]
    fit_start_row = int(selected_ends[0] - config.window_size)
    fit_end_row = int(selected_ends[-1] + config.forecast_horizon)

    scaler = MinMaxScaler()
    scaler.fit(raw_values[fit_start_row:fit_end_row])
    scaled_values = scaler.transform(raw_values)

    X = np.stack(
        [
            scaled_values[end_idx - config.window_size : end_idx]
            for end_idx in ends
        ],
        axis=0,
    ).astype(np.float32)
    target_rows = ends + config.forecast_horizon - 1
    y = scaled_values[target_rows, target_index].astype(np.float32)

    metadata = SplitMetadata(
        total_sequences=n_samples,
        original_train_samples=train_end,
        selected_train_samples=selected_train_end - train_start,
        val_samples=val_end - train_end,
        test_samples=sample_end - val_end,
        train_fraction=train_fraction,
        train_fraction_pct=train_fraction * 100.0,
        train_start_sample=train_start,
        train_end_sample=selected_train_end,
        val_start_sample=train_end,
        val_end_sample=val_end,
        test_start_sample=val_end,
        test_end_sample=sample_end,
        fit_start_row=fit_start_row,
        fit_end_row=fit_end_row,
    )

    return PreparedBenchmarkData(
        X_train=X[train_start:selected_train_end],
        y_train=y[train_start:selected_train_end],
        X_val=X[train_end:val_end],
        y_val=y[train_end:val_end],
        X_test=X[val_end:sample_end],
        y_test=y[val_end:sample_end],
        scaler=scaler,
        target_feature_index=target_index,
        metadata=metadata,
    )


def _jsonable_history(history: dict[str, Sequence[Any]]) -> dict[str, list[float]]:
    return {
        key: [float(value) for value in values]
        for key, values in history.items()
    }


def _last(history: dict[str, list[float]], key: str) -> float | None:
    values = history.get(key) or []
    return float(values[-1]) if values else None


def _best(history: dict[str, list[float]], key: str) -> float | None:
    values = history.get(key) or []
    return float(min(values)) if values else None


AGGREGATE_MEAN_FIELDS = (
    "train_seconds",
    "accuracy_pct",
    "r2_score",
    "mae",
    "rmse",
    "mse",
    "final_train_loss",
    "final_val_loss",
    "best_val_loss",
    "peak_rss_mb",
    "avg_cpu_percent",
    "peak_cpu_percent",
    "peak_gpu_memory_mb",
    "avg_gpu_utilization_percent",
    "peak_gpu_utilization_percent",
)


def _csv_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple, set)):
        return "|".join(str(item) for item in value)
    if isinstance(value, dict):
        return "|".join(f"{key}={value[key]}" for key in sorted(value))
    return value


def _result_csv_row(result: dict[str, Any]) -> dict[str, Any]:
    return {
        key: _csv_scalar(value)
        for key, value in result.items()
        if key != "history"
    }


def results_to_csv_frame(results: Sequence[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([_result_csv_row(result) for result in results])


def history_to_csv_frame(results: Sequence[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for result in results:
        history = result.get("history") or {}
        if not history:
            continue
        max_epochs = max((len(values) for values in history.values()), default=0)
        base = {
            "run_id": result.get("run_id"),
            "batch_id": result.get("batch_id"),
            "units": result.get("units"),
            "train_fraction": result.get("train_fraction"),
            "train_fraction_pct": result.get("train_fraction_pct"),
            "repeat_index": result.get("repeat_index"),
            "repeat_count": result.get("repeat_count"),
            "aggregation_level": result.get("aggregation_level"),
        }
        for epoch_index in range(max_epochs):
            row = {**base, "epoch": epoch_index + 1}
            for key, values in history.items():
                row[key] = values[epoch_index] if epoch_index < len(values) else None
            rows.append(row)
    return pd.DataFrame(rows)


def batch_csv_paths(output_root: str | Path, batch_id: str) -> dict[str, Path]:
    batch_dir = Path(output_root) / batch_id
    return {
        "runs": batch_dir / "runs.csv",
        "summary": batch_dir / "summary.csv",
        "epoch_history": batch_dir / "epoch_history.csv",
        "summary_epoch_history": batch_dir / "summary_epoch_history.csv",
    }


def _write_result_csv(result: dict[str, Any], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_to_csv_frame([result]).to_csv(output_path, index=False)


def _write_history_csv(result: dict[str, Any], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    history_to_csv_frame([result]).to_csv(output_path, index=False)


def _finite_values(results: Sequence[dict[str, Any]], field: str) -> list[float]:
    values: list[float] = []
    for result in results:
        value = result.get(field)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isnan(numeric):
            continue
        values.append(numeric)
    return values


def _mean_field(results: Sequence[dict[str, Any]], field: str) -> float | None:
    values = _finite_values(results, field)
    return float(np.mean(values)) if values else None


def _std_field(results: Sequence[dict[str, Any]], field: str) -> float | None:
    values = _finite_values(results, field)
    return float(np.std(values, ddof=0)) if values else None


def _aggregate_history(results: Sequence[dict[str, Any]]) -> dict[str, list[float]]:
    keys: list[str] = []
    for result in results:
        for key in (result.get("history") or {}):
            if key not in keys:
                keys.append(key)

    aggregated: dict[str, list[float]] = {}
    for key in keys:
        max_epochs = max(
            (len((result.get("history") or {}).get(key, [])) for result in results),
            default=0,
        )
        values_by_epoch: list[float] = []
        for epoch_index in range(max_epochs):
            values = []
            for result in results:
                history_values = (result.get("history") or {}).get(key, [])
                if epoch_index < len(history_values):
                    value = history_values[epoch_index]
                    if value is not None and not math.isnan(float(value)):
                        values.append(float(value))
            if values:
                values_by_epoch.append(float(np.mean(values)))
        aggregated[key] = values_by_epoch
    return aggregated


def _task_key(result: dict[str, Any]) -> tuple[Any, Any, Any]:
    return (
        result.get("batch_id"),
        result.get("units"),
        result.get("train_fraction"),
    )


def aggregate_benchmark_results(
    results: Sequence[dict[str, Any]],
    *,
    output_root: str | Path,
) -> dict[str, Any]:
    if not results:
        raise ValueError("Cannot aggregate an empty benchmark result list.")
    task_keys = {_task_key(result) for result in results}
    if len(task_keys) != 1:
        raise ValueError("All results must belong to the same benchmark task.")

    first = results[0]
    pct_label = f"{int(round(float(first['train_fraction']) * 100)):03d}"
    best = min(
        results,
        key=lambda result: (
            float("inf")
            if result.get("rmse") is None or math.isnan(float(result["rmse"]))
            else float(result["rmse"]),
            int(result.get("repeat_index") or 0),
        ),
    )
    paths = batch_csv_paths(output_root, str(first["batch_id"]))

    summary: dict[str, Any] = {
        "run_id": f"{first['batch_id']}_u{first['units']}_train{pct_label}",
        "batch_id": first["batch_id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "units": first["units"],
        "train_fraction": first["train_fraction"],
        "train_fraction_pct": first["train_fraction_pct"],
        "repeat_index": None,
        "repeat_count": len(results),
        "best_repeat": best.get("repeat_index"),
        "aggregation_level": "mean",
        "batch_size": first["batch_size"],
        "max_epochs": first["max_epochs"],
        "model_path": best["model_path"],
        "scaler_path": best["scaler_path"],
        "history_path": str(paths["summary_epoch_history"].resolve()),
        "metrics_path": str(paths["summary"].resolve()),
        "feature_columns": first["feature_columns"],
        "target_column": first["target_column"],
        "window_size": first["window_size"],
        "forecast_horizon": first["forecast_horizon"],
        "history": _aggregate_history(results),
    }

    for field in (
        "total_sequences",
        "original_train_samples",
        "selected_train_samples",
        "val_samples",
        "test_samples",
        "train_start_sample",
        "train_end_sample",
        "val_start_sample",
        "val_end_sample",
        "test_start_sample",
        "test_end_sample",
        "fit_start_row",
        "fit_end_row",
    ):
        summary[field] = first[field]

    for field in AGGREGATE_MEAN_FIELDS:
        summary[field] = _mean_field(results, field)
        summary[f"std_{field}"] = _std_field(results, field)

    avg_epochs = _mean_field(results, "epochs_ran")
    summary["avg_epochs_ran"] = avg_epochs
    summary["std_epochs_ran"] = _std_field(results, "epochs_ran")
    summary["epochs_ran"] = (
        int(round(avg_epochs)) if avg_epochs is not None else int(first["epochs_ran"])
    )

    return summary


def aggregate_epoch_history_dataframe(
    results: Sequence[dict[str, Any]],
) -> pd.DataFrame:
    grouped: dict[tuple[Any, Any, Any], list[dict[str, Any]]] = {}
    for result in results:
        grouped.setdefault(_task_key(result), []).append(result)

    rows: list[dict[str, Any]] = []
    for task_results in grouped.values():
        first = task_results[0]
        keys: list[str] = []
        max_epochs = 0
        for result in task_results:
            history = result.get("history") or {}
            max_epochs = max(max_epochs, max((len(v) for v in history.values()), default=0))
            for key in history:
                if key not in keys:
                    keys.append(key)

        pct_label = f"{int(round(float(first['train_fraction']) * 100)):03d}"
        base = {
            "run_id": f"{first['batch_id']}_u{first['units']}_train{pct_label}",
            "batch_id": first["batch_id"],
            "units": first["units"],
            "train_fraction": first["train_fraction"],
            "train_fraction_pct": first["train_fraction_pct"],
            "repeat_count": len(task_results),
            "aggregation_level": "mean",
        }
        for epoch_index in range(max_epochs):
            row = {
                **base,
                "epoch": epoch_index + 1,
                "repeats_at_epoch": sum(
                    any(epoch_index < len(values) for values in (result.get("history") or {}).values())
                    for result in task_results
                ),
            }
            for key in keys:
                values = []
                for result in task_results:
                    history_values = (result.get("history") or {}).get(key, [])
                    if epoch_index < len(history_values):
                        value = history_values[epoch_index]
                        if value is not None and not math.isnan(float(value)):
                            values.append(float(value))
                row[key] = float(np.mean(values)) if values else None
                row[f"std_{key}"] = float(np.std(values, ddof=0)) if values else None
            rows.append(row)

    return pd.DataFrame(rows)


def write_benchmark_csv_outputs(
    *,
    output_root: str | Path,
    batch_id: str,
    run_results: Sequence[dict[str, Any]],
    summary_results: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    paths = batch_csv_paths(output_root, batch_id)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    results_to_csv_frame(run_results).to_csv(paths["runs"], index=False)
    results_to_csv_frame(summary_results).to_csv(paths["summary"], index=False)
    history_to_csv_frame(run_results).to_csv(paths["epoch_history"], index=False)
    aggregate_epoch_history_dataframe(run_results).to_csv(
        paths["summary_epoch_history"],
        index=False,
    )
    return paths


class ResourceMonitor:
    """Sample current process CPU/RAM and optional nvidia-smi metrics."""

    def __init__(self, interval_seconds: float = 0.5) -> None:
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[dict[str, float]] = []
        self._nvidia_smi = shutil.which("nvidia-smi")
        try:
            import psutil  # type: ignore[import-not-found]
        except Exception:
            psutil = None  # type: ignore[assignment]
        self._psutil = psutil
        self._process = psutil.Process(os.getpid()) if psutil else None

    def __enter__(self) -> "ResourceMonitor":
        if self._process is not None:
            self._process.cpu_percent(interval=None)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 2))

    def _sample_process(self) -> dict[str, float]:
        sample: dict[str, float] = {}
        if self._process is not None:
            try:
                sample["rss_mb"] = self._process.memory_info().rss / (1024 * 1024)
                sample["cpu_percent"] = self._process.cpu_percent(interval=None)
            except Exception:
                pass
        return sample

    def _sample_gpu(self) -> dict[str, float]:
        if not self._nvidia_smi:
            return {}
        try:
            completed = subprocess.run(
                [
                    self._nvidia_smi,
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
        except Exception:
            return {}
        if completed.returncode != 0:
            return {}
        util_values: list[float] = []
        memory_values: list[float] = []
        for line in completed.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                util_values.append(float(parts[0]))
                memory_values.append(float(parts[1]))
            except ValueError:
                continue
        sample: dict[str, float] = {}
        if util_values:
            sample["gpu_util_percent"] = max(util_values)
        if memory_values:
            sample["gpu_memory_mb"] = max(memory_values)
        return sample

    def _run(self) -> None:
        last_gpu_sample = 0.0
        while not self._stop.is_set():
            sample = self._sample_process()
            now = time.monotonic()
            if now - last_gpu_sample >= 1.0:
                sample.update(self._sample_gpu())
                last_gpu_sample = now
            if sample:
                self._samples.append(sample)
            self._stop.wait(self.interval_seconds)

    def summary(self) -> dict[str, float | None]:
        rss = [sample["rss_mb"] for sample in self._samples if "rss_mb" in sample]
        cpu = [
            sample["cpu_percent"]
            for sample in self._samples
            if "cpu_percent" in sample
        ]
        gpu_memory = [
            sample["gpu_memory_mb"]
            for sample in self._samples
            if "gpu_memory_mb" in sample
        ]
        gpu_util = [
            sample["gpu_util_percent"]
            for sample in self._samples
            if "gpu_util_percent" in sample
        ]
        return {
            "peak_rss_mb": max(rss) if rss else None,
            "avg_cpu_percent": float(np.mean(cpu)) if cpu else None,
            "peak_cpu_percent": max(cpu) if cpu else None,
            "peak_gpu_memory_mb": max(gpu_memory) if gpu_memory else None,
            "avg_gpu_utilization_percent": float(np.mean(gpu_util)) if gpu_util else None,
            "peak_gpu_utilization_percent": max(gpu_util) if gpu_util else None,
        }


def _set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf  # type: ignore[import-not-found]

        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def run_single_benchmark(
    *,
    df: pd.DataFrame,
    feature_spec: FeatureSpec,
    config: SequenceConfig,
    batch_id: str,
    output_root: str | Path,
    units: int,
    train_fraction: float,
    epochs: int,
    batch_size: int,
    learning_rate: float | None = None,
    seed: int | None = 42,
    verbose_training: int = 0,
    repeat_index: int = 1,
    repeat_count: int = 1,
) -> dict[str, Any]:
    from src.models.lstm_model import build_lstm_model, save_model, train_lstm

    if repeat_index < 1:
        raise ValueError("repeat_index must be greater than or equal to 1.")
    if repeat_count < 1:
        raise ValueError("repeat_count must be greater than or equal to 1.")

    run_seed = (
        None
        if seed is None
        else seed + units * 1000 + int(train_fraction * 100) + repeat_index
    )
    _set_seed(run_seed)

    prepared = build_scaled_splits(
        df,
        feature_spec,
        config,
        train_fraction=train_fraction,
    )
    pct_label = f"{int(round(train_fraction * 100)):03d}"
    repeat_label = f"{repeat_index:03d}"
    run_id = f"{batch_id}_u{units}_train{pct_label}_r{repeat_label}"
    run_dir = (
        Path(output_root)
        / batch_id
        / f"units_{units}_train_{pct_label}"
        / f"repeat_{repeat_label}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    model_kwargs: dict[str, Any] = {"input_shape": (prepared.X_train.shape[1], prepared.X_train.shape[2]), "units": units}
    if learning_rate is not None:
        model_kwargs["learning_rate"] = learning_rate
    model = build_lstm_model(**model_kwargs)

    start = time.perf_counter()
    with ResourceMonitor() as monitor:
        history_obj = train_lstm(
            model,
            prepared.X_train,
            prepared.y_train,
            prepared.X_val,
            prepared.y_val,
            batch_size=batch_size,
            epochs=epochs,
            verbose=verbose_training,
        )
    train_seconds = time.perf_counter() - start
    resource_summary = monitor.summary()

    y_pred_scaled = model.predict(prepared.X_test, verbose=0).squeeze()
    y_true = inverse_transform_target(
        prepared.y_test,
        prepared.scaler,
        prepared.target_feature_index,
    )
    y_pred = inverse_transform_target(
        y_pred_scaled,
        prepared.scaler,
        prepared.target_feature_index,
    )

    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(math.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else float("nan")
    history = _jsonable_history(history_obj.history)

    model_path = save_model(model, run_dir / "model.h5")
    scaler_path = run_dir / "scaler.pkl"
    history_path = run_dir / "history.csv"
    metrics_path = run_dir / "metrics.csv"

    joblib.dump(
        {
            "scaler": prepared.scaler,
            "feature_columns": feature_spec.feature_columns,
            "sequence_config": config,
            "target_column": feature_spec.target_column,
            "target_feature_index": prepared.target_feature_index,
            "split_metadata": prepared.metadata,
        },
        scaler_path,
    )

    result: dict[str, Any] = {
        "run_id": run_id,
        "batch_id": batch_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "units": units,
        "train_fraction": train_fraction,
        "train_fraction_pct": train_fraction * 100.0,
        "repeat_index": repeat_index,
        "repeat_count": repeat_count,
        "best_repeat": None,
        "aggregation_level": "repeat",
        "batch_size": batch_size,
        "max_epochs": epochs,
        "epochs_ran": len(history.get("loss", [])),
        "train_seconds": float(train_seconds),
        "accuracy_pct": r2 * 100.0,
        "r2_score": r2,
        "mae": mae,
        "rmse": rmse,
        "mse": mse,
        "final_train_loss": _last(history, "loss"),
        "final_val_loss": _last(history, "val_loss"),
        "best_val_loss": _best(history, "val_loss"),
        "model_path": str(model_path.resolve()),
        "scaler_path": str(scaler_path.resolve()),
        "history_path": str(history_path.resolve()),
        "metrics_path": str(metrics_path.resolve()),
        "feature_columns": feature_spec.feature_columns,
        "target_column": feature_spec.target_column,
        "window_size": config.window_size,
        "forecast_horizon": config.forecast_horizon,
        "history": history,
        **resource_summary,
        **prepared.metadata.__dict__,
    }
    _write_history_csv(result, history_path)
    _write_result_csv(result, metrics_path)

    try:
        import tensorflow as tf  # type: ignore[import-not-found]

        tf.keras.backend.clear_session()
    except Exception:
        pass

    return result


def build_batch_metadata(
    *,
    batch_id: str,
    data_path: str | Path,
    df: pd.DataFrame,
    feature_spec: FeatureSpec,
    config: SequenceConfig,
    units: Iterable[int],
    train_fractions: Iterable[float],
) -> dict[str, Any]:
    return {
        "batch_id": batch_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_path": str(Path(data_path).resolve()),
        "dataset_rows": int(len(df)),
        "feature_columns": feature_spec.feature_columns,
        "target_column": feature_spec.target_column,
        "window_size": config.window_size,
        "forecast_horizon": config.forecast_horizon,
        "train_ratio": DEFAULT_TRAIN_RATIO,
        "val_ratio": DEFAULT_VAL_RATIO,
        "test_ratio": 1.0 - DEFAULT_TRAIN_RATIO - DEFAULT_VAL_RATIO,
        "units_list": list(units),
        "train_fractions": list(train_fractions),
    }
