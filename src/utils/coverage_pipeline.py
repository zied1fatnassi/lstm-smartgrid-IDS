from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Iterable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen import canvas
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

from .data_io import normalize_col_name, safe_read_csv
from .metrics import (
    compute_binary_metrics_at_threshold,
    evaluate_threshold_candidates,
    format_threshold_table,
    pick_threshold_f1,
    pick_threshold_recall_floor,
    pick_threshold_youden,
)


DEFAULT_TRAIN_PATTERNS: list[str] = [
    "Monday-WorkingHours*.csv",
    "Tuesday-WorkingHours*.csv",
    "Wednesday-workingHours*.csv",
    "Wednesday-WorkingHours*.csv",
]
DEFAULT_VAL_PATTERNS: list[str] = ["Thursday-WorkingHours-Morning-WebAttacks*.csv"]
DEFAULT_TEST_PATTERNS: dict[str, list[str]] = {
    "thu_afternoon": ["Thursday-WorkingHours-Afternoon-Infilteration*.csv"],
    "friday": ["Friday-WorkingHours*.csv"],
}

DEFAULT_MAX_TRAIN_ROWS = 1_200_000
DEFAULT_MAX_VAL_ROWS = 200_000
DEFAULT_MAX_TEST_ROWS = 300_000
DEFAULT_BATCH_SIZE = 2048
DEFAULT_EPOCHS = 12
DEFAULT_SEED = 42
DEFAULT_FAIL_ON_MISSING_RATIO = 0.10
DEFAULT_FIXED_THRESHOLD = 0.5
DEFAULT_THRESHOLD_STRATEGY = "f1"
DEFAULT_RECALL_FLOOR = 0.80
DEFAULT_DATA_DIR = Path("data") / "TrafficLabelling"


@dataclass(frozen=True)
class CoverageSplitPatterns:
    train_patterns: list[str]
    val_patterns: list[str]
    test_patterns: list[str]
    test_split: str


@dataclass(frozen=True)
class CoveragePreparedData:
    x_train_df: pd.DataFrame
    x_val_df: pd.DataFrame
    x_test_df: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    cleaner: dict[str, Any]
    train_schema: dict[str, Any]
    val_schema: dict[str, Any]
    test_schema: dict[str, Any]


def get_default_split_patterns(test_split: str = "thu_afternoon") -> CoverageSplitPatterns:
    if test_split not in DEFAULT_TEST_PATTERNS:
        raise ValueError(f"Unsupported test_split={test_split}. Valid={list(DEFAULT_TEST_PATTERNS)}")
    return CoverageSplitPatterns(
        train_patterns=list(DEFAULT_TRAIN_PATTERNS),
        val_patterns=list(DEFAULT_VAL_PATTERNS),
        test_patterns=list(DEFAULT_TEST_PATTERNS[test_split]),
        test_split=test_split,
    )


def make_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def make_model_report_dir(model_key: str, run_id: str) -> Path:
    out = Path("reports") / f"cicids2017_binary_{model_key}_coveragesplit_{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def setup_logging(logger_name: str, report_dir: Path) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(report_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def set_global_determinism(logger: logging.Logger, seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        logger.info("TensorFlow deterministic ops toggle not available; continuing.")


def pick_files(data_dir: Path, patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(data_dir.glob(pattern)))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No files matched patterns={patterns} under {data_dir}")
    return files


def resolve_split_files(
    data_dir: Path,
    split_patterns: CoverageSplitPatterns,
) -> tuple[list[Path], list[Path], list[Path]]:
    train_files = pick_files(data_dir, split_patterns.train_patterns)
    val_files = pick_files(data_dir, split_patterns.val_patterns)
    test_files = pick_files(data_dir, split_patterns.test_patterns)
    return train_files, val_files, test_files


def load_files(
    files: list[Path],
    max_rows: int | None,
    seed: int,
    split_name: str,
    logger: logging.Logger,
) -> pd.DataFrame:
    dfs: list[pd.DataFrame] = []
    remaining = max_rows if max_rows is not None else None
    for file_path in files:
        if remaining is not None and remaining <= 0:
            break

        df, meta = safe_read_csv(file_path, sep=",")
        logger.info(
            "[%s] Read %s | rows=%d | cols=%d | encoding=%s | engine=%s | first10=%s",
            split_name,
            file_path.name,
            len(df),
            meta["column_count"],
            meta["encoding"],
            meta["engine"],
            meta["first_10_columns"],
        )

        if remaining is not None and len(df) > remaining:
            df = df.sample(n=remaining, random_state=seed)
            logger.info("[%s] Sampled %s down to %d rows for max_rows cap.", split_name, file_path.name, len(df))
        if remaining is not None:
            remaining -= len(df)
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)
    logger.info("[%s] Loaded rows total: %d", split_name, len(out))
    return out


def detect_label_column(df: pd.DataFrame) -> str:
    direct = [c for c in df.columns if c == "label"]
    if len(direct) == 1:
        return direct[0]
    if len(direct) > 1:
        raise ValueError("Multiple normalized 'label' columns detected after parsing.")

    fuzzy = [c for c in df.columns if normalize_col_name(c).replace(" ", "") == "label"]
    if len(fuzzy) == 1:
        return fuzzy[0]
    if len(fuzzy) > 1:
        raise ValueError(f"Ambiguous label candidates: {fuzzy}")

    preview = ", ".join(df.columns[:10])
    raise ValueError(f"Could not find label column. Columns preview: {preview}")


def extract_binary_labels(df: pd.DataFrame, label_col: str, split_name: str, logger: logging.Logger) -> np.ndarray:
    raw = df[label_col].astype(str).str.replace("\xa0", " ", regex=False).str.strip()
    counts = raw.value_counts().to_dict()
    logger.info("[%s] Raw label counts (top 12): %s", split_name, dict(list(counts.items())[:12]))
    y = (raw.str.upper() != "BENIGN").astype(np.int32).values
    y_counts = pd.Series(y).value_counts().to_dict()
    logger.info("[%s] Binary label counts: %s", split_name, y_counts)
    return y


def fit_cleaner_on_train(
    train_raw: pd.DataFrame,
    logger: logging.Logger,
    drop_na_ratio: float = 0.50,
) -> dict[str, Any]:
    label_col = detect_label_column(train_raw)
    y_train = extract_binary_labels(train_raw, label_col=label_col, split_name="TRAIN", logger=logger)

    x = train_raw.drop(columns=[label_col]).copy()
    x.replace([np.inf, -np.inf], np.nan, inplace=True)
    for col in x.columns:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x.replace([np.inf, -np.inf], np.nan, inplace=True)

    na_ratio = x.isna().mean()
    canonical_features = na_ratio[na_ratio < drop_na_ratio].index.tolist()
    dropped_features = na_ratio[na_ratio >= drop_na_ratio].index.tolist()
    if len(canonical_features) < 10:
        raise ValueError(
            "Too few canonical features retained from TRAIN. "
            "Likely parsing/schema issue. Check CSV separator/encoding and headers."
        )

    medians = x[canonical_features].median(numeric_only=True)
    return {
        "label_col": label_col,
        "canonical_features": canonical_features,
        "dropped_features": dropped_features,
        "medians": medians,
        "train_binary_labels": y_train,
    }


def align_split_to_schema(
    raw_df: pd.DataFrame,
    cleaner: dict[str, Any],
    split_name: str,
    fail_on_missing_ratio: float,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    label_col = detect_label_column(raw_df)
    y = extract_binary_labels(raw_df, label_col=label_col, split_name=split_name, logger=logger)

    x_raw = raw_df.drop(columns=[label_col]).copy()
    canonical = cleaner["canonical_features"]
    medians: pd.Series = cleaner["medians"]

    raw_cols = list(x_raw.columns)
    missing = [c for c in canonical if c not in raw_cols]
    extras = [c for c in raw_cols if c not in canonical]
    missing_ratio = len(missing) / max(len(canonical), 1)

    logger.info(
        "[%s] Schema alignment | canonical=%d | raw=%d | missing=%d | extra=%d | missing_ratio=%.4f",
        split_name,
        len(canonical),
        len(raw_cols),
        len(missing),
        len(extras),
        missing_ratio,
    )
    if missing:
        logger.info("[%s] Missing canonical features sample: %s", split_name, missing[:15])
    if extras:
        logger.info("[%s] Extra raw features sample (dropped): %s", split_name, extras[:15])

    if missing_ratio > fail_on_missing_ratio:
        raise ValueError(
            f"[{split_name}] Missing canonical feature ratio {missing_ratio:.3f} "
            f"exceeds threshold {fail_on_missing_ratio:.3f}. "
            "Likely parsing/header mismatch. Validate separator, encoding, and column normalization."
        )

    x_aligned = x_raw.reindex(columns=canonical)
    for col in canonical:
        x_aligned[col] = pd.to_numeric(x_aligned[col], errors="coerce")
    x_aligned.replace([np.inf, -np.inf], np.nan, inplace=True)
    x_aligned = x_aligned.fillna(medians).fillna(0.0)

    if list(x_aligned.columns) != canonical:
        raise RuntimeError(f"[{split_name}] Canonical feature ordering was not preserved.")

    schema_stats = {
        "missing_features": missing,
        "extra_features_dropped": extras,
        "missing_ratio": float(missing_ratio),
        "raw_feature_count": len(raw_cols),
        "canonical_feature_count": len(canonical),
    }
    return x_aligned, y, schema_stats


def prepare_coverage_data(
    train_raw: pd.DataFrame,
    val_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    fail_on_missing_ratio: float,
    logger: logging.Logger,
) -> CoveragePreparedData:
    cleaner = fit_cleaner_on_train(train_raw, logger=logger, drop_na_ratio=0.50)
    logger.info("Canonical feature count: %d", len(cleaner["canonical_features"]))
    logger.info("Dropped high-NaN TRAIN features count: %d", len(cleaner["dropped_features"]))
    if cleaner["dropped_features"]:
        logger.info("Dropped feature sample: %s", cleaner["dropped_features"][:15])

    x_train_df, y_train, train_schema = align_split_to_schema(
        train_raw,
        cleaner,
        split_name="TRAIN",
        fail_on_missing_ratio=fail_on_missing_ratio,
        logger=logger,
    )
    x_val_df, y_val, val_schema = align_split_to_schema(
        val_raw,
        cleaner,
        split_name="VAL",
        fail_on_missing_ratio=fail_on_missing_ratio,
        logger=logger,
    )
    x_test_df, y_test, test_schema = align_split_to_schema(
        test_raw,
        cleaner,
        split_name="TEST",
        fail_on_missing_ratio=fail_on_missing_ratio,
        logger=logger,
    )

    return CoveragePreparedData(
        x_train_df=x_train_df,
        x_val_df=x_val_df,
        x_test_df=x_test_df,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        cleaner=cleaner,
        train_schema=train_schema,
        val_schema=val_schema,
        test_schema=test_schema,
    )


def fit_scaler_train_only(
    x_train_df: pd.DataFrame,
    x_val_df: pd.DataFrame,
    x_test_df: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    logger.info("Scaling features with TRAIN-fitted StandardScaler.")
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_df.values.astype(np.float32)).astype(np.float32)
    x_val = scaler.transform(x_val_df.values.astype(np.float32)).astype(np.float32)
    x_test = scaler.transform(x_test_df.values.astype(np.float32)).astype(np.float32)
    return x_train, x_val, x_test, scaler


def compute_train_imbalance(y_train: np.ndarray) -> tuple[dict[int, float], float]:
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    class_weight = {0: 1.0, 1: float(n_neg / max(n_pos, 1))}
    output_bias = float(np.log((n_pos + 1e-6) / (n_neg + 1e-6)))
    return class_weight, output_bias


def select_threshold(
    threshold_strategy: str,
    fixed_threshold: float,
    y_val: np.ndarray,
    val_prob: np.ndarray,
    recall_floor: float = DEFAULT_RECALL_FLOOR,
) -> tuple[float, str, pd.DataFrame]:
    thresholds = {
        "f1": pick_threshold_f1(y_val, val_prob),
        "recall80": pick_threshold_recall_floor(y_val, val_prob, min_recall=recall_floor),
        "youden": pick_threshold_youden(y_val, val_prob),
        "fixed_0_5": 0.5,
    }
    if threshold_strategy == "fixed":
        thresholds["fixed_user"] = float(fixed_threshold)

    df = evaluate_threshold_candidates(y_val, val_prob, thresholds).copy()
    for col in ["threshold", "precision", "recall", "f1"]:
        df[col] = df[col].map(float)
    df = df.sort_values(by="strategy").reset_index(drop=True)

    if threshold_strategy == "fixed":
        return float(fixed_threshold), "fixed_user", df
    if threshold_strategy == "f1":
        return float(thresholds["f1"]), "f1", df
    if threshold_strategy == "recall80":
        return float(thresholds["recall80"]), "recall80", df
    if threshold_strategy == "youden":
        return float(thresholds["youden"]), "youden", df
    raise ValueError(f"Unknown threshold strategy: {threshold_strategy}")


def print_prob_diagnostics(y_true: np.ndarray, y_prob: np.ndarray, title: str, logger: logging.Logger) -> None:
    quantiles = [0.0, 0.5, 0.9, 0.99, 0.999]
    benign = y_prob[y_true == 0]
    attack = y_prob[y_true == 1]
    logger.info("%s probability diagnostics:", title)
    if len(benign) == 0 or len(attack) == 0:
        logger.info("[%s] Missing one class in y_true, skipping quantiles.", title)
        return
    benign_q = np.quantile(benign, quantiles)
    attack_q = np.quantile(attack, quantiles)
    logger.info("  BENIGN quantiles [0,50,90,99,99.9]: %s", benign_q)
    logger.info("  ATTACK quantiles [0,50,90,99,99.9]: %s", attack_q)


def build_threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    selected_threshold: float,
    base_thresholds: list[float] | None = None,
) -> pd.DataFrame:
    if base_thresholds is None:
        base_thresholds = [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]
    thresholds = sorted(set(base_thresholds + [float(selected_threshold)]), reverse=True)
    rows = [compute_binary_metrics_at_threshold(y_true, y_prob, thr) for thr in thresholds]
    return pd.DataFrame(rows)


def log_threshold_sweep(sweep_df: pd.DataFrame, logger: logging.Logger, split_name: str = "TEST") -> None:
    for _, row in sweep_df.iterrows():
        logger.info(
            "Threshold sweep %s | thr=%.6f precision=%.4f recall=%.4f f1=%.4f TP=%d FP=%d",
            split_name,
            float(row["threshold"]),
            float(row["precision"]),
            float(row["recall"]),
            float(row["f1"]),
            int(row["tp"]),
            int(row["fp"]),
        )


def compute_model_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, selected_strategy: str) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int32)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_attack": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_attack": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_attack": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "selected_threshold": float(threshold),
        "selected_strategy": selected_strategy,
    }
    return metrics


def compute_roc_point_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> tuple[float, float]:
    stats = compute_binary_metrics_at_threshold(y_true, y_prob, threshold)
    tpr = float(stats["recall"])
    fp = float(stats["fp"])
    tn = float(stats["tn"])
    fpr = fp / (fp + tn + 1e-12)
    return fpr, tpr


def save_training_curves(history_dict: dict[str, list[float]], out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    if "loss" in history_dict and history_dict["loss"]:
        x = np.arange(1, len(history_dict["loss"]) + 1)
        ax.plot(x, history_dict["loss"], label="Train", linewidth=2)
    if "val_loss" in history_dict and history_dict["val_loss"]:
        x = np.arange(1, len(history_dict["val_loss"]) + 1)
        ax.plot(x, history_dict["val_loss"], label="Val", linewidth=2)
    ax.set_title("Binary Cross-Entropy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    if ax.lines:
        ax.legend(loc="best")

    ax = axes[1]
    if "pr_auc" in history_dict and history_dict["pr_auc"]:
        x = np.arange(1, len(history_dict["pr_auc"]) + 1)
        ax.plot(x, history_dict["pr_auc"], label="Train", linewidth=2)
    if "val_pr_auc" in history_dict and history_dict["val_pr_auc"]:
        x = np.arange(1, len(history_dict["val_pr_auc"]) + 1)
        ax.plot(x, history_dict["val_pr_auc"], label="Val", linewidth=2)
    if "val_aucpr" in history_dict and history_dict["val_aucpr"]:
        x = np.arange(1, len(history_dict["val_aucpr"]) + 1)
        ax.plot(x, history_dict["val_aucpr"], label="Val", linewidth=2)
    ax.set_title("PR-AUC")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("AUC(PR)")
    ax.grid(alpha=0.3)
    if ax.lines:
        ax.legend(loc="best")

    ax = axes[2]
    if "precision" in history_dict and history_dict["precision"]:
        x = np.arange(1, len(history_dict["precision"]) + 1)
        ax.plot(x, history_dict["precision"], label="Train Precision", linewidth=2)
    if "val_precision" in history_dict and history_dict["val_precision"]:
        x = np.arange(1, len(history_dict["val_precision"]) + 1)
        ax.plot(x, history_dict["val_precision"], label="Val Precision", linewidth=2)
    if "recall" in history_dict and history_dict["recall"]:
        x = np.arange(1, len(history_dict["recall"]) + 1)
        ax.plot(x, history_dict["recall"], label="Train Recall", linewidth=2)
    if "val_recall" in history_dict and history_dict["val_recall"]:
        x = np.arange(1, len(history_dict["val_recall"]) + 1)
        ax.plot(x, history_dict["val_recall"], label="Val Recall", linewidth=2)
    ax.set_title("Precision / Recall")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.grid(alpha=0.3)
    if ax.lines:
        ax.legend(loc="best")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_evaluation_panels(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
    out_path: Path,
    title: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    thr_fpr, thr_tpr = compute_roc_point_at_threshold(y_true, y_prob, threshold)
    benign = y_prob[y_true == 0]
    attack = y_prob[y_true == 1]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"Confusion Matrix\n(threshold={threshold:.6f})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1], labels=["BENIGN", "ATTACK"])
    ax.set_yticks([0, 1], labels=["BENIGN", "ATTACK"])
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > (cm.max() / 2.0) else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1]
    if len(np.unique(y_true)) > 1:
        ax.plot(fpr, tpr, linewidth=2, label=f"ROC (AUC={roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="gray", label="Random")
    ax.scatter([thr_fpr], [thr_tpr], color="red", s=40, zorder=5, label=f"Threshold={threshold:.6f}")
    ax.set_title("ROC Curve (Test)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    ax = axes[2]
    bins = np.linspace(0.0, 1.0, 60)
    ax.hist(benign, bins=bins, alpha=0.55, density=True, label="BENIGN", color="royalblue")
    ax.hist(attack, bins=bins, alpha=0.55, density=True, label="ATTACK", color="crimson")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.2, label=f"Threshold={threshold:.6f}")
    ax.set_title("Predicted Probability Distribution (Test)")
    ax.set_xlabel("Predicted attack probability")
    ax.set_ylabel("Density")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_threshold_curve_plot(sweep_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sweep_df["threshold"], sweep_df["precision"], marker="o", label="Precision")
    ax.plot(sweep_df["threshold"], sweep_df["recall"], marker="o", label="Recall")
    ax.plot(sweep_df["threshold"], sweep_df["f1"], marker="o", label="F1")
    ax.set_title("Threshold Sweep (Test)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def markdown_table_from_df(df: pd.DataFrame) -> str:
    headers = df.columns.tolist()
    head = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join(["---"] * len(headers)) + " |"
    body: list[str] = []
    for _, row in df.iterrows():
        body.append("| " + " | ".join(str(row[c]) for c in headers) + " |")
    return "\n".join([head, sep] + body)


def build_schema_summary(
    cleaner: dict[str, Any],
    train_schema: dict[str, Any],
    val_schema: dict[str, Any],
    test_schema: dict[str, Any],
) -> dict[str, Any]:
    return {
        "canonical_feature_count": len(cleaner["canonical_features"]),
        "train_dropped_features_count": len(cleaner["dropped_features"]),
        "train_missing_ratio": float(train_schema["missing_ratio"]),
        "val_missing_ratio": float(val_schema["missing_ratio"]),
        "test_missing_ratio": float(test_schema["missing_ratio"]),
        "train_missing_features": train_schema["missing_features"],
        "val_missing_features": val_schema["missing_features"],
        "test_missing_features": test_schema["missing_features"],
    }


def write_markdown_report(
    out_path: Path,
    model_display_name: str,
    report_dir: Path,
    run_id: str,
    cli_args: dict[str, Any],
    train_files: list[Path],
    val_files: list[Path],
    test_files: list[Path],
    metrics: dict[str, Any],
    cm: np.ndarray,
    selected_strategy: str,
    selected_threshold: float,
    val_candidates_df: pd.DataFrame,
    schema_summary: dict[str, Any],
    stable_model_path: Path,
    stable_preprocess_path: Path,
    timestamped_model_path: Path,
    timestamped_preprocess_path: Path,
) -> None:
    cm_md = (
        "| Actual / Pred | BENIGN | ATTACK |\n"
        "|---|---:|---:|\n"
        f"| BENIGN | {int(cm[0, 0])} | {int(cm[0, 1])} |\n"
        f"| ATTACK | {int(cm[1, 0])} | {int(cm[1, 1])} |\n"
    )

    val_table = markdown_table_from_df(val_candidates_df)
    threshold_reason = (
        "Selected threshold comes from validation candidates based on requested strategy, "
        "then applied unchanged on test."
    )

    text = f"""# CICIDS2017 Coverage-Split {model_display_name} Report

## Run Metadata / Metadonnees
- Run ID: {run_id}
- Model: {model_display_name}
- Seed: {cli_args.get("seed")}
- Epochs: {cli_args.get("epochs", "n/a")}
- Batch size: {cli_args.get("batch_size", "n/a")}
- Threshold strategy requested: {cli_args.get("threshold_strategy")}
- Threshold selected: {selected_strategy} ({selected_threshold:.6f})

## Split Definition / Definition du split
- Train: Mon + Tue + Wed
- Validation: Thu Morning (WebAttacks)
- Test: Thu Afternoon (Infilteration) by default

## Files Used / Fichiers utilises
- Train files: {", ".join(f.name for f in train_files)}
- Validation files: {", ".join(f.name for f in val_files)}
- Test files: {", ".join(f.name for f in test_files)}

## Schema Alignment Summary / Resume schema
- Canonical features: {schema_summary["canonical_feature_count"]}
- Dropped high-NaN TRAIN features: {schema_summary["train_dropped_features_count"]}
- TRAIN missing ratio: {schema_summary["train_missing_ratio"]:.4f}
- VAL missing ratio: {schema_summary["val_missing_ratio"]:.4f}
- TEST missing ratio: {schema_summary["test_missing_ratio"]:.4f}
- fail_on_missing_ratio threshold: {float(cli_args.get("fail_on_missing_ratio", 0.1)):.4f}

## Validation Threshold Candidates / Candidats seuil validation
{val_table}

## Test Metrics (Professor Summary) / Metriques test
- Accuracy: {metrics["accuracy"]:.4f}
- Precision (ATTACK): {metrics["precision_attack"]:.4f}
- Recall (ATTACK): {metrics["recall_attack"]:.4f}
- F1 (ATTACK): {metrics["f1_attack"]:.4f}
- ROC AUC (probabilities): {metrics["roc_auc"]:.4f}
- PR AUC (ATTACK): {metrics["pr_auc"]:.4f}

## Test Confusion Matrix / Matrice de confusion test
{cm_md}

## Interpretation Notes / Notes interpretation
- {threshold_reason}
- When ATTACK precision is very low with high false positives, this indicates cross-day distribution shift.
- Validate schema health first (missing ratios), then inspect threshold sweep and probability distributions.

## Plots / Graphiques
- Training curves: `training_curves.png`
- Evaluation panels: `evaluation_panels.png`
- Threshold sweep chart: `threshold_sweep.png`

## Artifact Paths / Chemins artefacts
- Report folder: `{report_dir}`
- Combined PDF report: `summary_report_with_figures.pdf`
- Run log: `run.log`
- Threshold candidates (VAL): `threshold_candidates_val.csv`
- Test threshold sweep: `threshold_sweep_test.csv`
- Test classification report: `classification_report_test.txt`
- Test metrics JSON: `metrics_test.json`
- Stable model path: `{stable_model_path}`
- Stable preprocess path: `{stable_preprocess_path}`
- Timestamped model path: `{timestamped_model_path}`
- Timestamped preprocess path: `{timestamped_preprocess_path}`
"""
    out_path.write_text(text, encoding="utf-8")


def _draw_wrapped_lines(
    pdf: canvas.Canvas,
    lines: Iterable[str],
    page_size: tuple[float, float],
    margin: float = 42.0,
) -> None:
    width, height = page_size
    y = height - margin
    body_font = "Helvetica"
    body_size = 10.5
    line_h = 13.5

    for raw in lines:
        line = raw.rstrip()
        if not line:
            y -= line_h
            if y <= margin:
                pdf.showPage()
                pdf.setPageSize(page_size)
                y = height - margin
            continue

        font_name = body_font
        font_size = body_size
        text = line
        if line.startswith("# "):
            font_name = "Helvetica-Bold"
            font_size = 15
            text = line[2:]
        elif line.startswith("## "):
            font_name = "Helvetica-Bold"
            font_size = 12.5
            text = line[3:]
        elif line.startswith("```") or line.startswith("`"):
            text = line.replace("`", "")

        wrapped = simpleSplit(text, font_name, font_size, width - 2 * margin)
        step = line_h if font_size <= body_size else line_h + 2
        for part in wrapped:
            if y <= margin:
                pdf.showPage()
                pdf.setPageSize(page_size)
                y = height - margin
            pdf.setFont(font_name, font_size)
            pdf.drawString(margin, y, part)
            y -= step

        if line.startswith("#"):
            y -= 3


def export_summary_pdf(summary_md_path: Path, report_dir: Path) -> Path:
    pdf_path = report_dir / "summary_report_with_figures.pdf"
    summary_text = summary_md_path.read_text(encoding="utf-8")

    pdf = canvas.Canvas(str(pdf_path), pagesize=A4)
    pdf.setTitle("CICIDS2017 Coverage-Split Report")
    _draw_wrapped_lines(pdf, summary_text.splitlines(), page_size=A4)

    image_files = [
        report_dir / "training_curves.png",
        report_dir / "evaluation_panels.png",
        report_dir / "threshold_sweep.png",
    ]
    for image_path in image_files:
        if not image_path.exists():
            continue
        img = ImageReader(str(image_path))
        iw, ih = img.getSize()
        page_size = landscape(A4) if iw >= ih else A4
        page_w, page_h = page_size
        margin = 36.0
        title_h = 18.0

        pdf.showPage()
        pdf.setPageSize(page_size)
        pdf.setFont("Helvetica-Bold", 13)
        pdf.drawString(margin, page_h - margin + 6, image_path.name)

        avail_w = page_w - 2 * margin
        avail_h = page_h - 2 * margin - title_h
        scale = min(avail_w / iw, avail_h / ih)
        draw_w = iw * scale
        draw_h = ih * scale
        x = (page_w - draw_w) / 2
        y = margin + (avail_h - draw_h) / 2
        pdf.drawImage(img, x, y, width=draw_w, height=draw_h, preserveAspectRatio=True, mask="auto")

    pdf.save()
    return pdf_path


def save_keras_model_artifacts(model: tf.keras.Model, run_id: str, stable_out: Path) -> tuple[Path, Path]:
    ts_out = Path(stable_out.parent) / f"{stable_out.stem}_{run_id}{stable_out.suffix}"
    model.save(ts_out)
    shutil.copy2(ts_out, stable_out)
    return ts_out, stable_out


def save_joblib_artifacts(obj: Any, run_id: str, stable_out: Path) -> tuple[Path, Path]:
    ts_out = Path(stable_out.parent) / f"{stable_out.stem}_{run_id}{stable_out.suffix}"
    joblib.dump(obj, ts_out)
    joblib.dump(obj, stable_out)
    return ts_out, stable_out


def save_common_artifacts(
    report_dir: Path,
    history_dict: dict[str, Any],
    y_val: np.ndarray,
    val_prob: np.ndarray,
    y_test: np.ndarray,
    test_prob: np.ndarray,
    selected_threshold: float,
    selected_strategy: str,
    val_candidates_df: pd.DataFrame,
    model_plot_title: str,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, np.ndarray, str, dict[str, Any]]:
    y_pred = (test_prob >= selected_threshold).astype(np.int32)
    sweep_df = build_threshold_sweep(y_test, test_prob, selected_threshold)
    log_threshold_sweep(sweep_df, logger=logger, split_name="TEST")
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report_text = classification_report(y_test, y_pred, target_names=["BENIGN", "ATTACK"], digits=4)
    metrics = compute_model_metrics(y_test, test_prob, selected_threshold, selected_strategy)

    pd.DataFrame(history_dict).to_csv(report_dir / "training_history.csv", index_label="epoch")
    np.savetxt(report_dir / "confusion_matrix_test.csv", cm, fmt="%d", delimiter=",")
    (report_dir / "classification_report_test.txt").write_text(report_text, encoding="utf-8")
    (report_dir / "metrics_test.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    val_candidates_df.to_csv(report_dir / "threshold_candidates_val.csv", index=False)
    sweep_df.to_csv(report_dir / "threshold_sweep_test.csv", index=False)

    val_precision, val_recall, val_thresholds = precision_recall_curve(y_val, val_prob)
    pd.DataFrame(
        {
            "threshold": val_thresholds,
            "precision": val_precision[:-1],
            "recall": val_recall[:-1],
        }
    ).to_csv(report_dir / "val_precision_recall_curve.csv", index=False)

    save_training_curves(history_dict, report_dir / "training_curves.png", title=f"{model_plot_title} Training Curves")
    save_evaluation_panels(
        y_test,
        test_prob,
        y_pred,
        selected_threshold,
        report_dir / "evaluation_panels.png",
        title=f"{model_plot_title} Evaluation",
    )
    save_threshold_curve_plot(sweep_df, report_dir / "threshold_sweep.png")
    logger.info("Validation threshold candidates:\n%s", format_threshold_table(val_candidates_df))
    logger.info("Confusion matrix:\n%s", cm)
    logger.info("Classification report:\n%s", report_text)
    logger.info("Final test metric summary: %s", metrics)
    return sweep_df, cm, report_text, metrics


def write_run_manifest(report_dir: Path, manifest: dict[str, Any]) -> Path:
    manifest_path = report_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest_path


def write_run_config(report_dir: Path, run_config: dict[str, Any]) -> Path:
    config_path = report_dir / "run_config.json"
    config_path.write_text(json.dumps(run_config, indent=2, default=str), encoding="utf-8")
    return config_path
