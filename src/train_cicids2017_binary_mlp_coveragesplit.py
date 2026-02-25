from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

from tensorflow import keras

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.coverage_pipeline import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATA_DIR,
    DEFAULT_EPOCHS,
    DEFAULT_FAIL_ON_MISSING_RATIO,
    DEFAULT_FIXED_THRESHOLD,
    DEFAULT_MAX_TEST_ROWS,
    DEFAULT_MAX_TRAIN_ROWS,
    DEFAULT_MAX_VAL_ROWS,
    DEFAULT_SEED,
    DEFAULT_THRESHOLD_STRATEGY,
    build_schema_summary,
    export_summary_pdf,
    fit_scaler_train_only,
    get_default_split_patterns,
    load_files,
    make_model_report_dir,
    make_run_id,
    prepare_coverage_data,
    print_prob_diagnostics,
    resolve_split_files,
    save_common_artifacts,
    save_joblib_artifacts,
    save_keras_model_artifacts,
    select_threshold,
    set_global_determinism,
    setup_logging,
    write_markdown_report,
    write_run_config,
    write_run_manifest,
    compute_train_imbalance,
)


MODEL_STABLE_OUT = Path("models") / "cicids2017_binary_mlp_coverage_split.keras"
PREPROCESS_STABLE_OUT = Path("models") / "cicids2017_binary_preprocess_coverage_split.pkl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CICIDS2017 binary MLP with robust schema alignment and reporting."
    )
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--threshold_strategy",
        type=str,
        choices=["f1", "recall80", "youden", "fixed"],
        default=DEFAULT_THRESHOLD_STRATEGY,
    )
    parser.add_argument("--fixed_threshold", type=float, default=DEFAULT_FIXED_THRESHOLD)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--fail_on_missing_ratio", type=float, default=DEFAULT_FAIL_ON_MISSING_RATIO)
    parser.add_argument("--run_id", type=str, default=None, help="Optional external run id for orchestrators.")
    return parser.parse_args()


def build_mlp(input_dim: int, output_bias: float | None = None) -> keras.Model:
    bias_init = keras.initializers.Constant(output_bias) if output_bias is not None else "zeros"
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(1, activation="sigmoid", bias_initializer=bias_init),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    return model


def main() -> None:
    args = parse_args()
    run_id = args.run_id or make_run_id()
    report_dir = make_model_report_dir("mlp", run_id)
    Path("models").mkdir(parents=True, exist_ok=True)

    logger = setup_logging("cicids.coverage_split.mlp", report_dir)
    logger.info("Starting MLP run_id=%s", run_id)
    logger.info("CLI args: %s", vars(args))
    set_global_determinism(logger, args.seed)

    split_patterns = get_default_split_patterns(test_split="thu_afternoon")
    train_files, val_files, test_files = resolve_split_files(args.data_dir, split_patterns)
    logger.info("Train files: %s", [f.name for f in train_files])
    logger.info("Val files: %s", [f.name for f in val_files])
    logger.info("Test files: %s", [f.name for f in test_files])

    train_raw = load_files(train_files, DEFAULT_MAX_TRAIN_ROWS, args.seed, split_name="TRAIN", logger=logger)
    val_raw = load_files(val_files, DEFAULT_MAX_VAL_ROWS, args.seed, split_name="VAL", logger=logger)
    test_raw = load_files(test_files, DEFAULT_MAX_TEST_ROWS, args.seed, split_name="TEST", logger=logger)

    prepared = prepare_coverage_data(
        train_raw=train_raw,
        val_raw=val_raw,
        test_raw=test_raw,
        fail_on_missing_ratio=args.fail_on_missing_ratio,
        logger=logger,
    )
    x_train, x_val, x_test, scaler = fit_scaler_train_only(
        prepared.x_train_df,
        prepared.x_val_df,
        prepared.x_test_df,
        logger=logger,
    )
    class_weight, output_bias = compute_train_imbalance(prepared.y_train)
    logger.info(
        "TRAIN negatives=%d positives=%d class_weight=%s",
        int((prepared.y_train == 0).sum()),
        int((prepared.y_train == 1).sum()),
        class_weight,
    )

    model = build_mlp(x_train.shape[1], output_bias=output_bias)
    model_tmp_ckpt = report_dir / "mlp_best_checkpoint.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_pr_auc",
            mode="max",
            patience=3,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_tmp_ckpt),
            monitor="val_pr_auc",
            mode="max",
            save_best_only=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_pr_auc",
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
        ),
    ]

    logger.info("Training model ...")
    history = model.fit(
        x_train,
        prepared.y_train,
        validation_data=(x_val, prepared.y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=1,
        callbacks=callbacks,
        class_weight=class_weight,
        shuffle=True,
    )

    val_prob = model.predict(x_val, batch_size=args.batch_size).reshape(-1)
    selected_threshold, selected_strategy, val_candidates_df = select_threshold(
        threshold_strategy=args.threshold_strategy,
        fixed_threshold=args.fixed_threshold,
        y_val=prepared.y_val,
        val_prob=val_prob,
    )
    logger.info(
        "Selected threshold strategy=%s requested=%s threshold=%.6f",
        selected_strategy,
        args.threshold_strategy,
        selected_threshold,
    )

    test_prob = model.predict(x_test, batch_size=args.batch_size).reshape(-1)
    print_prob_diagnostics(prepared.y_test, test_prob, title="TEST", logger=logger)

    _, cm, _, metrics = save_common_artifacts(
        report_dir=report_dir,
        history_dict=history.history,
        y_val=prepared.y_val,
        val_prob=val_prob,
        y_test=prepared.y_test,
        test_prob=test_prob,
        selected_threshold=selected_threshold,
        selected_strategy=selected_strategy,
        val_candidates_df=val_candidates_df,
        model_plot_title="Coverage-Split MLP",
        logger=logger,
    )

    ts_model_out, stable_model_out = save_keras_model_artifacts(model, run_id, MODEL_STABLE_OUT)
    schema_summary = build_schema_summary(
        prepared.cleaner,
        prepared.train_schema,
        prepared.val_schema,
        prepared.test_schema,
    )

    preprocess_obj: dict[str, Any] = {
        "run_id": run_id,
        "model_type": "mlp",
        "seed": args.seed,
        "data_dir": str(args.data_dir),
        "train_files": [f.name for f in train_files],
        "val_files": [f.name for f in val_files],
        "test_files": [f.name for f in test_files],
        "feature_names": prepared.cleaner["canonical_features"],
        "dropped_train_features": prepared.cleaner["dropped_features"],
        "medians": prepared.cleaner["medians"],
        "scaler": scaler,
        "class_weight": class_weight,
        "threshold_strategy_requested": args.threshold_strategy,
        "threshold_strategy_selected": selected_strategy,
        "threshold_candidates_val": val_candidates_df.to_dict(orient="records"),
        "best_threshold": float(selected_threshold),
        "fixed_threshold": float(args.fixed_threshold),
        "schema_stats": schema_summary,
        "report_dir": str(report_dir),
        "model_stable_path": str(stable_model_out),
        "model_timestamped_path": str(ts_model_out),
    }
    ts_preprocess_out, stable_preprocess_out = save_joblib_artifacts(preprocess_obj, run_id, PREPROCESS_STABLE_OUT)

    write_markdown_report(
        out_path=report_dir / "summary_report.md",
        model_display_name="MLP",
        report_dir=report_dir,
        run_id=run_id,
        cli_args=vars(args),
        train_files=train_files,
        val_files=val_files,
        test_files=test_files,
        metrics=metrics,
        cm=cm,
        selected_strategy=selected_strategy,
        selected_threshold=selected_threshold,
        val_candidates_df=val_candidates_df,
        schema_summary=schema_summary,
        stable_model_path=stable_model_out,
        stable_preprocess_path=stable_preprocess_out,
        timestamped_model_path=ts_model_out,
        timestamped_preprocess_path=ts_preprocess_out,
    )
    summary_pdf_path = export_summary_pdf(report_dir / "summary_report.md", report_dir)

    manifest = {
        "model_type": "mlp",
        "model_display_name": "MLP",
        "run_id": run_id,
        "report_dir": str(report_dir),
        "metrics_path": str(report_dir / "metrics_test.json"),
        "summary_md": str(report_dir / "summary_report.md"),
        "summary_pdf": str(summary_pdf_path),
        "plots": {
            "training_curves": str(report_dir / "training_curves.png"),
            "evaluation_panels": str(report_dir / "evaluation_panels.png"),
            "threshold_sweep": str(report_dir / "threshold_sweep.png"),
        },
        "selected_threshold": float(selected_threshold),
        "threshold_strategy_selected": selected_strategy,
        "threshold_strategy_requested": args.threshold_strategy,
        "schema_stats": schema_summary,
        "train_files": [f.name for f in train_files],
        "val_files": [f.name for f in val_files],
        "test_files": [f.name for f in test_files],
        "threshold_candidates_val_csv": str(report_dir / "threshold_candidates_val.csv"),
        "threshold_sweep_test_csv": str(report_dir / "threshold_sweep_test.csv"),
        "classification_report_path": str(report_dir / "classification_report_test.txt"),
        "confusion_matrix_path": str(report_dir / "confusion_matrix_test.csv"),
        "model_stable_path": str(stable_model_out),
        "model_timestamped_path": str(ts_model_out),
        "preprocess_stable_path": str(stable_preprocess_out),
        "preprocess_timestamped_path": str(ts_preprocess_out),
    }
    manifest_path = write_run_manifest(report_dir, manifest)

    run_config = {
        "args": vars(args),
        "run_id": run_id,
        "report_dir": str(report_dir),
        "manifest_path": str(manifest_path),
        "summary_pdf": str(summary_pdf_path),
        "schema_summary": schema_summary,
    }
    write_run_config(report_dir, run_config)

    logger.info("Saved model timestamped: %s", ts_model_out)
    logger.info("Saved model stable latest: %s", stable_model_out)
    logger.info("Saved preprocess timestamped: %s", ts_preprocess_out)
    logger.info("Saved preprocess stable latest: %s", stable_preprocess_out)
    logger.info("Report folder: %s", report_dir)
    logger.info("Summary report: %s", report_dir / "summary_report.md")
    logger.info("Summary PDF: %s", summary_pdf_path)
    logger.info("Run manifest: %s", manifest_path)
    logger.info("Done.")


if __name__ == "__main__":
    main()
