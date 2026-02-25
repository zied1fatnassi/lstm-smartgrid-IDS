from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve

import tensorflow as tf
from tensorflow import keras


# ---------------------------
# Config
# ---------------------------
DATA_DIR = Path("data") / "TrafficLabelling"
RANDOM_SEED = 42

# âœ… Day-split:
# Train = Mon+Tue, Val = Wed, Test = Thu
TRAIN_PATTERNS = [
    "Monday-WorkingHours*.csv",
    "Tuesday-WorkingHours*.csv",
]
VAL_PATTERNS = [
    "Wednesday-workingHours*.csv",
    "Wednesday-WorkingHours*.csv",
]
TEST_PATTERNS = [
    "Thursday-WorkingHours*.csv",
]

MAX_TRAIN_ROWS = 1_000_000
MAX_VAL_ROWS = 300_000
MAX_TEST_ROWS = 400_000

BATCH_SIZE = 2048
EPOCHS = 12

MODEL_OUT = Path("models") / "cicids2017_binary_mlp_day_split.keras"
PREPROCESS_OUT = Path("models") / "cicids2017_binary_preprocess_day_split.pkl"


# ---------------------------
# Utilities
# ---------------------------
def pick_files(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in patterns:
        files.extend(sorted(DATA_DIR.glob(p)))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No files matched patterns: {patterns}")
    return files


def safe_read_csv(path: Path) -> pd.DataFrame:
    """Robust CICIDS reader for Windows encoding issues."""
    encodings = ["utf-8", "cp1252", "latin1"]
    last_err = None

    for enc in encodings:
        try:
            return pd.read_csv(path, low_memory=False, encoding=enc)
        except Exception as e:
            last_err = e

    # Fallback: python engine + skip bad lines (rare)
    for enc in encodings:
        try:
            return pd.read_csv(
                path,
                low_memory=False,
                encoding=enc,
                engine="python",
                on_bad_lines="skip",
            )
        except Exception as e:
            last_err = e

    raise RuntimeError(f"Failed reading {path.name}. Last error: {last_err}")


def load_files(files: list[Path], max_rows: int | None) -> pd.DataFrame:
    dfs = []
    remaining = max_rows if max_rows is not None else None

    for f in files:
        if remaining is not None and remaining <= 0:
            break

        print(f"Loading: {f.name}")
        df = safe_read_csv(f)

        if remaining is not None:
            if len(df) > remaining:
                df = df.sample(n=remaining, random_state=RANDOM_SEED)
            remaining -= len(df)

        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)
    print(f"Loaded rows: {len(out):,}")
    return out


# ---------------------------
# TRAIN-only cleaner (IMPORTANT)
# ---------------------------
def fit_cleaner(train_raw: pd.DataFrame, drop_na_ratio: float = 0.50) -> tuple[list[str], pd.Series]:
    """
    Fit cleaning artifacts ONLY on TRAIN:
    - Feature columns to keep
    - Medians for filling NaNs
    """
    df = train_raw.copy()
    df.columns = [c.strip() for c in df.columns]

    if "Label" not in df.columns:
        preview = ", ".join(df.columns[:10])
        raise ValueError(f"Missing Label column. Columns preview: {preview}")

    # Replace inf and coerce numeric
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Build binary y for TRAIN fitter only (not returned here)
    y = (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(np.int32)
    df = df.drop(columns=["Label"])
    df["y"] = y

    feature_cols = [c for c in df.columns if c != "y"]

    for c in feature_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Drop columns with too many NaNs (based on TRAIN ONLY)
    na_ratio = df[feature_cols].isna().mean()
    keep_cols = na_ratio[na_ratio < drop_na_ratio].index.tolist()
    if len(keep_cols) < 10:
        raise ValueError("Too many columns dropped; possible parsing issue.")

    # Medians based on TRAIN ONLY
    med = df[keep_cols].median(numeric_only=True)

    return keep_cols, med


def transform_with_cleaner(raw: pd.DataFrame, feature_names: list[str], medians: pd.Series) -> pd.DataFrame:
    """
    Apply TRAIN-fitted cleaner to any split (TRAIN/VAL/TEST).
    """
    df = raw.copy()
    df.columns = [c.strip() for c in df.columns]

    if "Label" not in df.columns:
        preview = ", ".join(df.columns[:10])
        raise ValueError(f"Missing Label column. Columns preview: {preview}")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    y = (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(np.int32)
    df = df.drop(columns=["Label"])

    # Keep ONLY train-selected features; missing columns become NaN
    X = df.reindex(columns=feature_names)

    # Coerce numeric
    for c in feature_names:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    X.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Fill NaNs using TRAIN medians
    X = X.fillna(medians)

    # If still NaN (rare), fill with 0
    X = X.fillna(0)

    X["y"] = y
    return X


# ---------------------------
# Model
# ---------------------------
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


def pick_threshold_by_f1(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = (2 * precision * recall) / (precision + recall + 1e-12)
    best_idx = int(np.nanargmax(f1[:-1])) if len(thresholds) > 0 else 0
    return float(thresholds[best_idx]) if len(thresholds) > 0 else 0.5


def pick_threshold_for_target_recall(y_true: np.ndarray, y_prob: np.ndarray, target_recall: float = 0.90) -> float:
    """
    âœ… Detection-oriented threshold:
    choose threshold that achieves >= target_recall on VAL, and among those, maximize precision.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    recall_t = recall[:-1]  # aligns with thresholds
    ok = np.where(recall_t >= target_recall)[0]

    if len(ok) == 0:
        print(f"[WARN] Could not reach recall {target_recall:.2f} on VAL. Falling back to best F1.")
        return pick_threshold_by_f1(y_true, y_prob)

    best = ok[np.argmax(precision[:-1][ok])]
    return float(thresholds[best])


def print_prob_diagnostics(y_true: np.ndarray, y_prob: np.ndarray, title: str):
    q = [0, 0.5, 0.9, 0.99, 0.999]
    benign = y_prob[y_true == 0]
    attack = y_prob[y_true == 1]
    if len(benign) == 0 or len(attack) == 0:
        print(f"{title}: missing one class; cannot print quantiles.")
        return

    bq = np.quantile(benign, q)
    aq = np.quantile(attack, q)
    print(f"\n{title} probability diagnostics (quantiles):")
    print(f"  BENIGN prob quantiles [min, 50%, 90%, 99%, 99.9%]: {bq}")
    print(f"  ATTACK prob quantiles [min, 50%, 90%, 99%, 99.9%]: {aq}")


def threshold_sweep(y_true: np.ndarray, y_prob: np.ndarray, thresholds: list[float]):
    print("\nThreshold sweep (diagnostic):")
    for thr in thresholds:
        pred = (y_prob >= thr).astype(np.int32)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        print(f"  thr={thr:<5} precision={precision:.4f}  recall={recall:.4f}  TP={tp:<5} FP={fp:<5}")


def main():
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    Path("models").mkdir(parents=True, exist_ok=True)

    train_files = pick_files(TRAIN_PATTERNS)
    val_files = pick_files(VAL_PATTERNS)
    test_files = pick_files(TEST_PATTERNS)

    print("\nTRAIN FILES:")
    for f in train_files:
        print(" -", f.name)

    print("\nVAL FILES:")
    for f in val_files:
        print(" -", f.name)

    print("\nTEST FILES:")
    for f in test_files:
        print(" -", f.name)

    print("\nLoading TRAIN...")
    train_raw = load_files(train_files, MAX_TRAIN_ROWS)

    print("\nLoading VAL...")
    val_raw = load_files(val_files, MAX_VAL_ROWS)

    print("\nLoading TEST...")
    test_raw = load_files(test_files, MAX_TEST_ROWS)

    # âœ… Fit cleaner on TRAIN only
    print("\nFitting cleaner on TRAIN only...")
    feature_names, medians = fit_cleaner(train_raw)
    print(f" - Kept features: {len(feature_names)}")
    missing_train_feats_in_test = sum(c not in test_raw.columns for c in feature_names)
    print(f" - Missing train features in TEST raw: {missing_train_feats_in_test}")

    # âœ… Transform all splits with TRAIN cleaner
    print("\nCleaning TRAIN with TRAIN cleaner...")
    train_df = transform_with_cleaner(train_raw, feature_names, medians)
    print(f"Train rows after cleaning: {len(train_df):,}")
    print("Train label distribution:", pd.Series(train_df["y"]).value_counts().to_dict())

    print("\nCleaning VAL with TRAIN cleaner...")
    val_df = transform_with_cleaner(val_raw, feature_names, medians)
    print(f"Val rows after cleaning: {len(val_df):,}")
    print("Val label distribution:", pd.Series(val_df["y"]).value_counts().to_dict())

    print("\nCleaning TEST with TRAIN cleaner...")
    test_df = transform_with_cleaner(test_raw, feature_names, medians)
    print(f"Test rows after cleaning: {len(test_df):,}")
    print("Test label distribution:", pd.Series(test_df["y"]).value_counts().to_dict())

    # Split arrays
    y_tr = train_df["y"].values.astype(np.int32)
    X_tr_df = train_df.drop(columns=["y"])

    y_val = val_df["y"].values.astype(np.int32)
    X_val_df = val_df.drop(columns=["y"])

    y_test = test_df["y"].values.astype(np.int32)
    X_test_df = test_df.drop(columns=["y"])

    X_tr = X_tr_df.values.astype(np.float32)
    X_val = X_val_df.values.astype(np.float32)
    X_test = X_test_df.values.astype(np.float32)

    print("\nScaling...")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    zero_fraction_test = float((X_test == 0).mean())
    print(f"\nTEST zero fraction (after cleaning + scaling, exact zeros): {zero_fraction_test:.4f}")

    # Class weights from TRAIN only
    n_neg = int((y_tr == 0).sum())
    n_pos = int((y_tr == 1).sum())
    pos_weight = (n_neg / max(n_pos, 1))
    class_weight = {0: 1.0, 1: float(pos_weight)}

    # Output bias init from TRAIN only
    output_bias = float(np.log((n_pos + 1e-6) / (n_neg + 1e-6)))

    print("\nImbalance handling:")
    print(f" - train negatives: {n_neg:,}")
    print(f" - train positives: {n_pos:,}")
    print(f" - class_weight: {class_weight}")
    print(f" - output_bias (log-odds): {output_bias:.6f}")

    preprocess = {
        "scaler": scaler,
        "feature_names": feature_names,
        "train_files": [f.name for f in train_files],
        "val_files": [f.name for f in val_files],
        "test_files": [f.name for f in test_files],
        "class_weight": class_weight,
        "threshold_strategy": "target_recall_on_val",
        "target_recall": 0.90,
    }

    print("\nBuilding model...")
    model = build_mlp(X_tr.shape[1], output_bias=output_bias)
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=3, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(filepath=str(MODEL_OUT), monitor="val_pr_auc", mode="max", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5, patience=2, min_lr=1e-5),
    ]

    print("\nTraining...")
    model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
        callbacks=callbacks,
        class_weight=class_weight,
        shuffle=True,
    )

    # âœ… Threshold tuning on VAL using target recall
    print("\nTuning threshold on VAL (target recall=0.90)...")
    val_prob = model.predict(X_val, batch_size=BATCH_SIZE).reshape(-1)
    best_thr = pick_threshold_for_target_recall(y_val, val_prob, target_recall=0.90)
    print(f"Threshold chosen from VAL: {best_thr:.6f}")

    preprocess["best_threshold"] = best_thr

    print("\nEvaluating on TEST (Thursday)...")
    test_prob = model.predict(X_test, batch_size=BATCH_SIZE).reshape(-1)
    test_pred = (test_prob >= best_thr).astype(np.int32)

    print_prob_diagnostics(y_test, test_prob, title="TEST")
    threshold_sweep(y_test, test_prob, thresholds=[0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01])

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, test_pred, target_names=["BENIGN", "ATTACK"], digits=4))

    print(f"\nSaving preprocess to: {PREPROCESS_OUT}")
    joblib.dump(preprocess, PREPROCESS_OUT)

    print(f"Model saved to: {MODEL_OUT}")
    print("Done.")


if __name__ == "__main__":
    main()
