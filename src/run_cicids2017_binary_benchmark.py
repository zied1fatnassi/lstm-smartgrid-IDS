from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.coverage_pipeline import DEFAULT_DATA_DIR, DEFAULT_FAIL_ON_MISSING_RATIO, DEFAULT_FIXED_THRESHOLD, export_summary_pdf


MODEL_SCRIPTS = {
    "mlp": SRC_DIR / "train_cicids2017_binary_mlp_coveragesplit.py",
    "transformer": SRC_DIR / "train_cicids2017_binary_transformer_coveragesplit.py",
    "xgboost": SRC_DIR / "train_cicids2017_binary_xgboost_coveragesplit.py",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CICIDS2017 coverage-split benchmark for MLP + Transformer + XGBoost."
    )
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument(
        "--threshold_strategy",
        type=str,
        choices=["f1", "recall80", "youden", "fixed"],
        default="f1",
    )
    parser.add_argument("--fixed_threshold", type=float, default=DEFAULT_FIXED_THRESHOLD)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fail_on_missing_ratio", type=float, default=DEFAULT_FAIL_ON_MISSING_RATIO)
    parser.add_argument("--run_id", type=str, default=None)
    return parser.parse_args()


def make_benchmark_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def setup_logger(report_dir: Path) -> logging.Logger:
    logger = logging.getLogger("cicids.coverage.benchmark")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(report_dir / "benchmark.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def _run_model(
    model_key: str,
    script_path: Path,
    args: argparse.Namespace,
    bench_id: str,
    report_dir: Path,
    logger: logging.Logger,
) -> dict[str, Any]:
    model_run_id = f"{bench_id}_{model_key}"
    model_log_path = report_dir / f"{model_key}.log"
    cmd = [
        sys.executable,
        str(script_path),
        "--data_dir",
        str(args.data_dir),
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
        "--threshold_strategy",
        str(args.threshold_strategy),
        "--fixed_threshold",
        str(args.fixed_threshold),
        "--seed",
        str(args.seed),
        "--fail_on_missing_ratio",
        str(args.fail_on_missing_ratio),
        "--run_id",
        model_run_id,
    ]

    logger.info("Running %s with command: %s", model_key, " ".join(cmd))
    with model_log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=False)
    rc = int(proc.returncode)
    logger.info("%s finished with return code=%d", model_key, rc)

    model_report_dir = Path("reports") / f"cicids2017_binary_{model_key}_coveragesplit_{model_run_id}"
    manifest_path = model_report_dir / "run_manifest.json"
    metrics: dict[str, Any] = {}
    manifest: dict[str, Any] = {}

    status = "failed"
    if rc == 0 and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            metrics_path = Path(manifest.get("metrics_path", model_report_dir / "metrics_test.json"))
            if metrics_path.exists():
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            status = "ok"
        except Exception as exc:
            status = f"failed_manifest_parse: {exc}"
    elif rc != 0:
        status = f"failed_rc_{rc}"

    return {
        "model": model_key,
        "status": status,
        "return_code": rc,
        "log_path": str(model_log_path),
        "report_dir": str(model_report_dir),
        "manifest_path": str(manifest_path),
        "manifest": manifest,
        "metrics": metrics,
    }


def _build_summary_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for r in results:
        m = r.get("metrics", {})
        rows.append(
            {
                "model": r["model"],
                "status": r["status"],
                "accuracy": m.get("accuracy"),
                "precision_attack": m.get("precision_attack"),
                "recall_attack": m.get("recall_attack"),
                "f1_attack": m.get("f1_attack"),
                "roc_auc": m.get("roc_auc"),
                "pr_auc": m.get("pr_auc"),
                "selected_threshold": m.get("selected_threshold"),
                "selected_strategy": m.get("selected_strategy"),
                "report_dir": r.get("report_dir"),
                "log_path": r.get("log_path"),
            }
        )
    return pd.DataFrame(rows)


def _save_benchmark_comparison_plot(summary_df: pd.DataFrame, out_path: Path) -> None:
    ok = summary_df[summary_df["status"] == "ok"].copy()
    if ok.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No successful model runs", ha="center", va="center", fontsize=12)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = range(len(ok))
    labels = ok["model"].tolist()

    axes[0].bar(x, ok["f1_attack"], label="F1 ATTACK", alpha=0.8)
    axes[0].bar(x, ok["recall_attack"], label="Recall ATTACK", alpha=0.6)
    axes[0].set_xticks(list(x), labels)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Attack-class metrics")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].bar(x, ok["roc_auc"], label="ROC AUC", alpha=0.8)
    axes[1].bar(x, ok["pr_auc"], label="PR AUC", alpha=0.6)
    axes[1].set_xticks(list(x), labels)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Probability ranking metrics")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle("CICIDS2017 Coverage-Split Benchmark")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _to_markdown_table(df: pd.DataFrame) -> str:
    headers = df.columns.tolist()
    header = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = []
    for _, row in df.iterrows():
        body.append("| " + " | ".join(str(row[c]) for c in headers) + " |")
    return "\n".join([header, sep] + body)


def _write_benchmark_summary_md(
    out_path: Path,
    bench_id: str,
    args: argparse.Namespace,
    summary_df: pd.DataFrame,
) -> None:
    view_df = summary_df[
        [
            "model",
            "status",
            "accuracy",
            "precision_attack",
            "recall_attack",
            "f1_attack",
            "roc_auc",
            "pr_auc",
            "selected_threshold",
            "selected_strategy",
        ]
    ].copy()
    md_table = _to_markdown_table(view_df)
    text = f"""# CICIDS2017 Coverage-Split Benchmark Report

## Run Metadata / Metadonnees
- Benchmark run id: {bench_id}
- Seed: {args.seed}
- Epochs: {args.epochs}
- Batch size: {args.batch_size}
- Threshold strategy: {args.threshold_strategy}
- Data dir: {args.data_dir}

## Models / Modeles
- MLP
- Tabular Transformer
- XGBoost

## Comparison Table / Tableau comparaison
{md_table}

## Interpretation / Interpretation
- Compare ATTACK precision/recall/F1 first for detection behavior.
- Check ROC/PR AUC for ranking quality independent of threshold.
- Use per-model report folders for confusion matrix, threshold sweep, and plots.

## Artifacts
- `benchmark_summary.csv`
- `benchmark_manifest.json`
- `benchmark_comparison.png`
- `benchmark_summary_with_figures.pdf`
"""
    out_path.write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    bench_id = args.run_id or make_benchmark_id()
    report_dir = Path("reports") / f"cicids2017_binary_benchmark_{bench_id}"
    report_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(report_dir)
    logger.info("Starting benchmark run_id=%s", bench_id)
    logger.info("CLI args: %s", vars(args))

    results: list[dict[str, Any]] = []
    for model_key, script_path in MODEL_SCRIPTS.items():
        result = _run_model(model_key, script_path, args, bench_id, report_dir, logger)
        results.append(result)

    summary_df = _build_summary_table(results)
    summary_csv = report_dir / "benchmark_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    comparison_plot = report_dir / "benchmark_comparison.png"
    _save_benchmark_comparison_plot(summary_df, comparison_plot)
    # Reuse shared PDF export naming convention by duplicating comparison image.
    (report_dir / "training_curves.png").write_bytes(comparison_plot.read_bytes())

    summary_md = report_dir / "benchmark_summary.md"
    _write_benchmark_summary_md(summary_md, bench_id, args, summary_df)
    summary_pdf_tmp = export_summary_pdf(summary_md, report_dir)
    summary_pdf = report_dir / "benchmark_summary_with_figures.pdf"
    shutil.copy2(summary_pdf_tmp, summary_pdf)

    benchmark_manifest = {
        "benchmark_id": bench_id,
        "report_dir": str(report_dir),
        "summary_csv": str(summary_csv),
        "summary_md": str(summary_md),
        "summary_pdf": str(summary_pdf),
        "comparison_plot": str(comparison_plot),
        "results": [
            {
                "model": r["model"],
                "status": r["status"],
                "return_code": r["return_code"],
                "log_path": r["log_path"],
                "report_dir": r["report_dir"],
                "manifest_path": r["manifest_path"],
            }
            for r in results
        ],
    }
    manifest_path = report_dir / "benchmark_manifest.json"
    manifest_path.write_text(json.dumps(benchmark_manifest, indent=2, default=str), encoding="utf-8")

    logger.info("Benchmark summary csv: %s", summary_csv)
    logger.info("Benchmark summary md: %s", summary_md)
    logger.info("Benchmark summary pdf: %s", summary_pdf)
    logger.info("Benchmark manifest: %s", manifest_path)

    ok_count = int((summary_df["status"] == "ok").sum())
    if ok_count == 0:
        logger.error("All benchmark model runs failed.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
