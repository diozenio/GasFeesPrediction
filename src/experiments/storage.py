"""Postgres persistence for LSTM benchmark results."""

from __future__ import annotations

import json
import os
from typing import Any


DEFAULT_DATABASE_URL = os.getenv(
    "BENCHMARK_DATABASE_URL",
    "postgresql://gas_benchmark:gas_benchmark@127.0.0.1:55433/gas_benchmark",
)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS benchmark_batches (
    batch_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    data_path TEXT NOT NULL,
    dataset_rows INTEGER NOT NULL,
    feature_columns JSONB NOT NULL,
    target_column TEXT NOT NULL,
    window_size INTEGER NOT NULL,
    forecast_horizon INTEGER NOT NULL,
    train_ratio DOUBLE PRECISION NOT NULL,
    val_ratio DOUBLE PRECISION NOT NULL,
    test_ratio DOUBLE PRECISION NOT NULL,
    units_list JSONB NOT NULL,
    train_fractions JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS lstm_benchmark_runs (
    run_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES benchmark_batches(batch_id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    units INTEGER NOT NULL,
    train_fraction DOUBLE PRECISION NOT NULL,
    train_fraction_pct DOUBLE PRECISION NOT NULL,
    original_train_samples INTEGER NOT NULL,
    selected_train_samples INTEGER NOT NULL,
    val_samples INTEGER NOT NULL,
    test_samples INTEGER NOT NULL,
    total_sequences INTEGER NOT NULL,
    train_start_sample INTEGER NOT NULL,
    train_end_sample INTEGER NOT NULL,
    val_start_sample INTEGER NOT NULL,
    val_end_sample INTEGER NOT NULL,
    test_start_sample INTEGER NOT NULL,
    test_end_sample INTEGER NOT NULL,
    fit_start_row INTEGER NOT NULL,
    fit_end_row INTEGER NOT NULL,
    batch_size INTEGER NOT NULL,
    max_epochs INTEGER NOT NULL,
    epochs_ran INTEGER NOT NULL,
    train_seconds DOUBLE PRECISION NOT NULL,
    accuracy_pct DOUBLE PRECISION,
    r2_score DOUBLE PRECISION,
    mae DOUBLE PRECISION,
    rmse DOUBLE PRECISION,
    mse DOUBLE PRECISION,
    final_train_loss DOUBLE PRECISION,
    final_val_loss DOUBLE PRECISION,
    best_val_loss DOUBLE PRECISION,
    peak_rss_mb DOUBLE PRECISION,
    avg_cpu_percent DOUBLE PRECISION,
    peak_cpu_percent DOUBLE PRECISION,
    peak_gpu_memory_mb DOUBLE PRECISION,
    avg_gpu_utilization_percent DOUBLE PRECISION,
    peak_gpu_utilization_percent DOUBLE PRECISION,
    model_path TEXT NOT NULL,
    scaler_path TEXT NOT NULL,
    history_path TEXT NOT NULL,
    metrics_path TEXT NOT NULL,
    feature_columns JSONB NOT NULL,
    target_column TEXT NOT NULL,
    window_size INTEGER NOT NULL,
    forecast_horizon INTEGER NOT NULL,
    repeat_count INTEGER NOT NULL DEFAULT 1,
    best_repeat INTEGER,
    aggregation_level TEXT NOT NULL DEFAULT 'single',
    avg_epochs_ran DOUBLE PRECISION,
    std_epochs_ran DOUBLE PRECISION,
    std_train_seconds DOUBLE PRECISION,
    std_accuracy_pct DOUBLE PRECISION,
    std_r2_score DOUBLE PRECISION,
    std_mae DOUBLE PRECISION,
    std_rmse DOUBLE PRECISION,
    std_mse DOUBLE PRECISION,
    std_final_train_loss DOUBLE PRECISION,
    std_final_val_loss DOUBLE PRECISION,
    std_best_val_loss DOUBLE PRECISION,
    std_peak_rss_mb DOUBLE PRECISION,
    std_avg_cpu_percent DOUBLE PRECISION,
    std_peak_cpu_percent DOUBLE PRECISION,
    std_peak_gpu_memory_mb DOUBLE PRECISION,
    std_avg_gpu_utilization_percent DOUBLE PRECISION,
    std_peak_gpu_utilization_percent DOUBLE PRECISION
);

ALTER TABLE lstm_benchmark_runs
    ADD COLUMN IF NOT EXISTS repeat_count INTEGER NOT NULL DEFAULT 1,
    ADD COLUMN IF NOT EXISTS best_repeat INTEGER,
    ADD COLUMN IF NOT EXISTS aggregation_level TEXT NOT NULL DEFAULT 'single',
    ADD COLUMN IF NOT EXISTS avg_epochs_ran DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_epochs_ran DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_train_seconds DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_accuracy_pct DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_r2_score DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_mae DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_rmse DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_mse DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_final_train_loss DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_final_val_loss DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_best_val_loss DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_peak_rss_mb DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_avg_cpu_percent DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_peak_cpu_percent DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_peak_gpu_memory_mb DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_avg_gpu_utilization_percent DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS std_peak_gpu_utilization_percent DOUBLE PRECISION;

CREATE TABLE IF NOT EXISTS lstm_epoch_metrics (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES lstm_benchmark_runs(run_id) ON DELETE CASCADE,
    epoch INTEGER NOT NULL,
    loss DOUBLE PRECISION,
    mae DOUBLE PRECISION,
    val_loss DOUBLE PRECISION,
    val_mae DOUBLE PRECISION,
    learning_rate DOUBLE PRECISION,
    UNIQUE (run_id, epoch)
);

CREATE INDEX IF NOT EXISTS idx_lstm_benchmark_runs_batch
    ON lstm_benchmark_runs(batch_id);
CREATE INDEX IF NOT EXISTS idx_lstm_benchmark_runs_units_fraction
    ON lstm_benchmark_runs(units, train_fraction_pct);

CREATE OR REPLACE VIEW v_latest_lstm_benchmark_runs AS
SELECT r.*
FROM lstm_benchmark_runs r
JOIN (
    SELECT batch_id
    FROM benchmark_batches
    ORDER BY created_at DESC
    LIMIT 1
) latest ON latest.batch_id = r.batch_id;
"""


def connect(database_url: str = DEFAULT_DATABASE_URL):
    import psycopg2  # type: ignore[import-not-found]

    return psycopg2.connect(database_url)


def ensure_schema(conn: Any) -> None:
    with conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)
    conn.commit()


def insert_batch(conn: Any, batch: dict[str, Any]) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO benchmark_batches (
                batch_id, created_at, data_path, dataset_rows, feature_columns,
                target_column, window_size, forecast_horizon, train_ratio,
                val_ratio, test_ratio, units_list, train_fractions
            )
            VALUES (
                %(batch_id)s, %(created_at)s, %(data_path)s, %(dataset_rows)s,
                %(feature_columns)s::jsonb, %(target_column)s, %(window_size)s,
                %(forecast_horizon)s, %(train_ratio)s, %(val_ratio)s,
                %(test_ratio)s, %(units_list)s::jsonb, %(train_fractions)s::jsonb
            )
            ON CONFLICT (batch_id) DO UPDATE SET
                created_at = EXCLUDED.created_at,
                data_path = EXCLUDED.data_path,
                dataset_rows = EXCLUDED.dataset_rows,
                feature_columns = EXCLUDED.feature_columns,
                target_column = EXCLUDED.target_column,
                window_size = EXCLUDED.window_size,
                forecast_horizon = EXCLUDED.forecast_horizon,
                train_ratio = EXCLUDED.train_ratio,
                val_ratio = EXCLUDED.val_ratio,
                test_ratio = EXCLUDED.test_ratio,
                units_list = EXCLUDED.units_list,
                train_fractions = EXCLUDED.train_fractions
            """,
            {
                **batch,
                "feature_columns": json.dumps(batch["feature_columns"]),
                "units_list": json.dumps(batch["units_list"]),
                "train_fractions": json.dumps(batch["train_fractions"]),
            },
        )
    conn.commit()


def _optional_float(value: Any) -> Any:
    return None if value is None else float(value)


def insert_run(conn: Any, result: dict[str, Any]) -> None:
    from psycopg2.extras import Json  # type: ignore[import-not-found]

    fields = [
        "run_id",
        "batch_id",
        "created_at",
        "units",
        "train_fraction",
        "train_fraction_pct",
        "original_train_samples",
        "selected_train_samples",
        "val_samples",
        "test_samples",
        "total_sequences",
        "train_start_sample",
        "train_end_sample",
        "val_start_sample",
        "val_end_sample",
        "test_start_sample",
        "test_end_sample",
        "fit_start_row",
        "fit_end_row",
        "batch_size",
        "max_epochs",
        "epochs_ran",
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
        "model_path",
        "scaler_path",
        "history_path",
        "metrics_path",
        "feature_columns",
        "target_column",
        "window_size",
        "forecast_horizon",
        "repeat_count",
        "best_repeat",
        "aggregation_level",
        "avg_epochs_ran",
        "std_epochs_ran",
        "std_train_seconds",
        "std_accuracy_pct",
        "std_r2_score",
        "std_mae",
        "std_rmse",
        "std_mse",
        "std_final_train_loss",
        "std_final_val_loss",
        "std_best_val_loss",
        "std_peak_rss_mb",
        "std_avg_cpu_percent",
        "std_peak_cpu_percent",
        "std_peak_gpu_memory_mb",
        "std_avg_gpu_utilization_percent",
        "std_peak_gpu_utilization_percent",
    ]
    placeholders = ", ".join(f"%({field})s" for field in fields)
    updates = ", ".join(
        f"{field} = EXCLUDED.{field}" for field in fields if field != "run_id"
    )
    payload = {field: result.get(field) for field in fields}
    payload["feature_columns"] = Json(result["feature_columns"])
    payload["repeat_count"] = int(result.get("repeat_count") or 1)
    payload["best_repeat"] = result.get("best_repeat")
    payload["aggregation_level"] = result.get("aggregation_level") or "single"
    for field in (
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
        "avg_epochs_ran",
        "std_epochs_ran",
        "std_train_seconds",
        "std_accuracy_pct",
        "std_r2_score",
        "std_mae",
        "std_rmse",
        "std_mse",
        "std_final_train_loss",
        "std_final_val_loss",
        "std_best_val_loss",
        "std_peak_rss_mb",
        "std_avg_cpu_percent",
        "std_peak_cpu_percent",
        "std_peak_gpu_memory_mb",
        "std_avg_gpu_utilization_percent",
        "std_peak_gpu_utilization_percent",
    ):
        payload[field] = _optional_float(payload[field])

    with conn.cursor() as cur:
        cur.execute(
            f"""
            INSERT INTO lstm_benchmark_runs ({", ".join(fields)})
            VALUES ({placeholders})
            ON CONFLICT (run_id) DO UPDATE SET {updates}
            """,
            payload,
        )
    conn.commit()


def insert_epoch_metrics(conn: Any, result: dict[str, Any]) -> None:
    history = result.get("history") or {}
    max_epochs = max((len(values) for values in history.values()), default=0)
    if max_epochs == 0:
        return
    rows = []
    for index in range(max_epochs):
        rows.append(
            {
                "run_id": result["run_id"],
                "epoch": index + 1,
                "loss": _history_value(history, "loss", index),
                "mae": _history_value(history, "mae", index),
                "val_loss": _history_value(history, "val_loss", index),
                "val_mae": _history_value(history, "val_mae", index),
                "learning_rate": _history_value(history, "learning_rate", index),
            }
        )
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO lstm_epoch_metrics (
                run_id, epoch, loss, mae, val_loss, val_mae, learning_rate
            )
            VALUES (
                %(run_id)s, %(epoch)s, %(loss)s, %(mae)s, %(val_loss)s,
                %(val_mae)s, %(learning_rate)s
            )
            ON CONFLICT (run_id, epoch) DO UPDATE SET
                loss = EXCLUDED.loss,
                mae = EXCLUDED.mae,
                val_loss = EXCLUDED.val_loss,
                val_mae = EXCLUDED.val_mae,
                learning_rate = EXCLUDED.learning_rate
            """,
            rows,
        )
    conn.commit()


def _history_value(history: dict[str, list[float]], key: str, index: int) -> float | None:
    values = history.get(key) or []
    if index >= len(values):
        return None
    return float(values[index])
