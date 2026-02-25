from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve


def compute_binary_metrics_at_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> dict[str, float | int]:
    y_pred = (y_prob >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = (2 * precision * recall) / (precision + recall + 1e-12)
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def pick_threshold_f1(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    p = precision[:-1]
    r = recall[:-1]
    f1 = (2 * p * r) / (p + r + 1e-12)
    if np.all(np.isnan(f1)):
        return 0.5
    idx = int(np.nanargmax(f1))
    return float(thresholds[idx])


def pick_threshold_recall_floor(
    y_true: np.ndarray, y_prob: np.ndarray, min_recall: float = 0.80
) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    p = precision[:-1]
    r = recall[:-1]
    eligible = np.where(r >= min_recall)[0]
    if len(eligible) == 0:
        return pick_threshold_f1(y_true, y_prob)
    best = eligible[np.argmax(p[eligible])]
    return float(thresholds[best])


def pick_threshold_youden(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    fpr_f = fpr[finite]
    tpr_f = tpr[finite]
    thr_f = thresholds[finite]
    j = tpr_f - fpr_f
    idx = int(np.argmax(j))
    return float(thr_f[idx])


def evaluate_threshold_candidates(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: dict[str, float]
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for strategy, thr in thresholds.items():
        row = compute_binary_metrics_at_threshold(y_true, y_prob, thr)
        row["strategy"] = strategy
        rows.append(row)
    df = pd.DataFrame(rows)
    ordered_cols = ["strategy", "threshold", "precision", "recall", "f1", "tp", "fp", "fn", "tn"]
    return df[ordered_cols]


def format_threshold_table(df: pd.DataFrame) -> str:
    """
    Produce a deterministic plain-text table for logs/reports.
    """
    show = df.copy()
    for col in ["threshold", "precision", "recall", "f1"]:
        show[col] = show[col].map(lambda x: f"{float(x):.6f}")
    for col in ["tp", "fp", "fn", "tn"]:
        show[col] = show[col].map(lambda x: str(int(x)))

    headers = show.columns.tolist()
    col_widths: dict[str, int] = {}
    for col in headers:
        max_cell = max([len(str(v)) for v in show[col].tolist()] + [len(col)])
        col_widths[col] = max_cell

    header_line = " | ".join(col.ljust(col_widths[col]) for col in headers)
    sep_line = "-+-".join("-" * col_widths[col] for col in headers)
    body_lines = []
    for _, row in show.iterrows():
        body_lines.append(" | ".join(str(row[col]).ljust(col_widths[col]) for col in headers))
    return "\n".join([header_line, sep_line] + body_lines)
