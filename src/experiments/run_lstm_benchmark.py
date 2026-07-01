"""CLI runner for LSTM benchmark experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.experiments.lstm_benchmark import (
    DEFAULT_DATA_PATH,
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_TRAIN_FRACTIONS,
    DEFAULT_UNITS,
    DEFAULT_WINDOW_SIZE,
    aggregate_benchmark_results,
    build_batch_metadata,
    detect_feature_spec,
    load_benchmark_dataframe,
    parse_float_csv,
    parse_int_csv,
    run_single_benchmark,
    utc_batch_id,
    write_benchmark_csv_outputs,
)
from src.experiments.storage import (
    DEFAULT_DATABASE_URL,
    connect,
    ensure_schema,
    insert_batch,
    insert_epoch_metrics,
    insert_run,
)
from src.features.build_features import SequenceConfig


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run comparative LSTM benchmarks for the Metabase dashboard."
    )
    parser.add_argument(
        "--data-path",
        default=str(DEFAULT_DATA_PATH),
        help="Input CSV path. Default: data/EthereumGasFee.csv",
    )
    parser.add_argument(
        "--units",
        default=",".join(str(value) for value in DEFAULT_UNITS),
        help="Comma-separated LSTM unit counts. Default: 32,64,128,256",
    )
    parser.add_argument(
        "--train-fractions",
        default=",".join(str(value) for value in DEFAULT_TRAIN_FRACTIONS),
        help="Comma-separated fractions of the original 70%% train window. Default: 0.25,0.5,1.0",
    )
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--repeats",
        type=positive_int,
        default=10,
        help="Number of repeated runs per units/train-fraction task. Default: 10",
    )
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument(
        "--forecast-horizon",
        type=int,
        default=DEFAULT_FORECAST_HORIZON,
    )
    parser.add_argument(
        "--output-root",
        default="models/benchmarks",
        help="Directory where benchmark artifacts are written.",
    )
    parser.add_argument(
        "--batch-id",
        default=None,
        help="Optional stable batch id. Defaults to a timestamped id.",
    )
    parser.add_argument(
        "--database-url",
        default=DEFAULT_DATABASE_URL,
        help="Postgres URL for dashboard metrics.",
    )
    parser.add_argument(
        "--skip-db",
        action="store_true",
        help="Do not persist results to Postgres.",
    )
    parser.add_argument(
        "--require-db",
        action="store_true",
        help="Fail if Postgres persistence is unavailable.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Optional Adam learning rate override.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed. Use --seed -1 to disable explicit seeding.",
    )
    parser.add_argument(
        "--verbose-training",
        action="store_true",
        help="Show Keras epoch logs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    units = parse_int_csv(args.units)
    train_fractions = parse_float_csv(args.train_fractions)
    seed = None if args.seed < 0 else args.seed
    data_path = Path(args.data_path)
    batch_id = args.batch_id or utc_batch_id()
    config = SequenceConfig(
        target_column="",
        window_size=args.window_size,
        forecast_horizon=args.forecast_horizon,
    )

    print(f"Loading dataset: {data_path}")
    df = load_benchmark_dataframe(data_path)
    feature_spec = detect_feature_spec(df)
    config.target_column = feature_spec.target_column
    print(
        "Benchmark setup: "
        f"batch_id={batch_id}, rows={len(df)}, features={feature_spec.feature_columns}, "
        f"target={feature_spec.target_column}"
    )

    batch = build_batch_metadata(
        batch_id=batch_id,
        data_path=data_path,
        df=df,
        feature_spec=feature_spec,
        config=config,
        units=units,
        train_fractions=train_fractions,
    )

    conn = None
    if not args.skip_db:
        try:
            conn = connect(args.database_url)
            ensure_schema(conn)
            insert_batch(conn, batch)
            print("Postgres persistence enabled.")
        except Exception as exc:
            if args.require_db:
                raise
            print(f"Warning: Postgres unavailable, continuing with local artifacts only: {exc}")
            conn = None

    total_runs = len(units) * len(train_fractions) * args.repeats
    completed = 0
    all_results = []
    summary_results = []
    for unit_count in units:
        for train_fraction in train_fractions:
            task_results = []
            for repeat_index in range(1, args.repeats + 1):
                completed += 1
                print(
                    f"[{completed}/{total_runs}] Training units={unit_count}, "
                    f"train_fraction={train_fraction:.2f}, "
                    f"repeat={repeat_index}/{args.repeats}"
                )
                result = run_single_benchmark(
                    df=df,
                    feature_spec=feature_spec,
                    config=config,
                    batch_id=batch_id,
                    output_root=args.output_root,
                    units=unit_count,
                    train_fraction=train_fraction,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    seed=seed,
                    verbose_training=1 if args.verbose_training else 0,
                    repeat_index=repeat_index,
                    repeat_count=args.repeats,
                )
                print(
                    f"  repeat_accuracy_pct={result['accuracy_pct']:.4f}, "
                    f"mae={result['mae']:.4f}, rmse={result['rmse']:.4f}, "
                    f"seconds={result['train_seconds']:.2f}"
                )
                task_results.append(result)
                all_results.append(result)

            summary = aggregate_benchmark_results(
                task_results,
                output_root=args.output_root,
            )
            summary_results.append(summary)
            write_benchmark_csv_outputs(
                output_root=args.output_root,
                batch_id=batch_id,
                run_results=all_results,
                summary_results=summary_results,
            )
            print(
                f"  mean_accuracy_pct={summary['accuracy_pct']:.4f}, "
                f"mean_mae={summary['mae']:.4f}, "
                f"mean_rmse={summary['rmse']:.4f}, "
                f"mean_seconds={summary['train_seconds']:.2f}, "
                f"best_repeat={summary['best_repeat']}"
            )
            if conn is not None:
                insert_run(conn, summary)
                insert_epoch_metrics(conn, summary)

    if conn is not None:
        conn.close()
    print(f"Benchmark complete. Artifacts: {Path(args.output_root).resolve() / batch_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
