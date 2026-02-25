from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
from xgboost import XGBClassifier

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
    get_default_split_patterns,
    load_files,
    make_model_report_dir,
    make_run_id,
    prepare_coverage_data,
    print_prob_diagnostics,
    resolve_split_files,
    save_common_artifacts,
    save_joblib_artifacts,
    select_threshold,
    set_global_determinism,
    setup_logging,
    write_markdown_report,
    write_run_config,
    write_run_manifest,
)


MODEL_STABLE_OUT = Path("models") / "cicids2017_binary_xgboost_coverage_split.pkl"
PREPROCESS_STABLE_OUT = Path("models") / "cicids2017_binary_xgboost_preprocess_coverage_split.pkl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CICIDS2017 binary XGBoost with robust schema alignment and reporting."
    )
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Mapped to boosting rounds (~epochs*50).")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Unused for XGBoost; kept for CLI parity.")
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


def _history_from_xgb(model: XGBClassifier) -> dict[str, list[float]]:
    hist: dict[str, list[float]] = {}
    if hasattr(model, "evals_result"):
        try:
            evals = model.evals_result()
        except Exception:
            evals = {}
        if isinstance(evals, dict):
            train_aucpr = evals.get("validation_0", {}).get("aucpr", [])
            val_aucpr = evals.get("validation_1", {}).get("aucpr", [])
            if train_aucpr:
                hist["pr_auc"] = [float(v) for v in train_aucpr]
            if val_aucpr:
                hist["val_pr_auc"] = [float(v) for v in val_aucpr]
    if not hist:
        hist = {"pr_auc": [0.0], "val_pr_auc": [0.0]}
    return hist


def main() -> None:
    args = parse_args()
    run_id = args.run_id or make_run_id()
    report_dir = make_model_report_dir("xgboost", run_id)
    Path("models").mkdir(parents=True, exist_ok=True)

    logger = setup_logging("cicids.coverage_split.xgboost", report_dir)
    logger.info("Starting XGBoost run_id=%s", run_id)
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

    x_train = prepared.x_train_df.values.astype(np.float32)
    x_val = prepared.x_val_df.values.astype(np.float32)
    x_test = prepared.x_test_df.values.astype(np.float32)

    n_neg = int((prepared.y_train == 0).sum())
    n_pos = int((prepared.y_train == 1).sum())
    scale_pos_weight = float(n_neg / max(n_pos, 1))
    logger.info("TRAIN negatives=%d positives=%d scale_pos_weight=%.6f", n_neg, n_pos, scale_pos_weight)

    n_estimators = max(50, int(args.epochs) * 50)
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        random_state=args.seed,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
    )
    logger.info("Training model with n_estimators=%d ...", n_estimators)
    model.fit(
        x_train,
        prepared.y_train,
        eval_set=[(x_train, prepared.y_train), (x_val, prepared.y_val)],
        verbose=False,
    )

    val_prob = model.predict_proba(x_val)[:, 1]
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

    test_prob = model.predict_proba(x_test)[:, 1]
    print_prob_diagnostics(prepared.y_test, test_prob, title="TEST", logger=logger)

    history_dict = _history_from_xgb(model)
    _, cm, _, metrics = save_common_artifacts(
        report_dir=report_dir,
        history_dict=history_dict,
        y_val=prepared.y_val,
        val_prob=val_prob,
        y_test=prepared.y_test,
        test_prob=test_prob,
        selected_threshold=selected_threshold,
        selected_strategy=selected_strategy,
        val_candidates_df=val_candidates_df,
        model_plot_title="Coverage-Split XGBoost",
        logger=logger,
    )

    ts_model_out, stable_model_out = save_joblib_artifacts(model, run_id, MODEL_STABLE_OUT)
    schema_summary = build_schema_summary(
        prepared.cleaner,
        prepared.train_schema,
        prepared.val_schema,
        prepared.test_schema,
    )

    preprocess_obj: dict[str, Any] = {
        "run_id": run_id,
        "model_type": "xgboost",
        "seed": args.seed,
        "data_dir": str(args.data_dir),
        "train_files": [f.name for f in train_files],
        "val_files": [f.name for f in val_files],
        "test_files": [f.name for f in test_files],
        "feature_names": prepared.cleaner["canonical_features"],
        "dropped_train_features": prepared.cleaner["dropped_features"],
        "medians": prepared.cleaner["medians"],
        "scale_pos_weight": scale_pos_weight,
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
        model_display_name="XGBoost",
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
        "model_type": "xgboost",
        "model_display_name": "XGBoost",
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
