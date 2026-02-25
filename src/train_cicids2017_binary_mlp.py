from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow import keras


# ---------------------------
# Config
# ---------------------------
DATA_GLOB = Path("data") / "TrafficLabelling" / "*.csv"
RANDOM_SEED = 42

# CICIDS is huge -> start with a sample so it trains fast on CPU
MAX_ROWS_TOTAL = 500_000     # increase later (e.g., 2_000_000)
TEST_SIZE = 0.2

BATCH_SIZE = 2048
EPOCHS = 10

MODEL_OUT = Path("models") / "cicids2017_binary_mlp.keras"
PREPROCESS_OUT = Path("models") / "cicids2017_binary_preprocess.pkl"


def list_csv_files() -> list[Path]:
    files = sorted(Path().glob(str(DATA_GLOB)))
    if not files:
        raise FileNotFoundError(f"No CSV files found at: {DATA_GLOB}")
    return files


def safe_read_csv(path: Path) -> pd.DataFrame:
    """
    CICIDS2017 CSVs usually read fine with default settings,
    but this function is a safe wrapper where we can tweak parsing if needed.
    """
    try:
        df = pd.read_csv(path, low_memory=False)
        return df
    except Exception as e:
        raise RuntimeError(f"Failed reading {path.name}: {e}") from e


def load_cicids_csvs(max_rows_total: int) -> pd.DataFrame:
    files = list_csv_files()

    dfs: list[pd.DataFrame] = []
    remaining = max_rows_total

    for f in files:
        if remaining <= 0:
            break

        print(f"Loading: {f.name}")
        df = safe_read_csv(f)

        # If the file is huge, sample down
        if len(df) > remaining:
            df = df.sample(n=remaining, random_state=RANDOM_SEED)

        dfs.append(df)
        remaining -= len(df)

    full = pd.concat(dfs, ignore_index=True)
    print(f"Loaded total rows: {len(full):,}")
    return full


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Robust cleaning:
    - strip column names
    - create binary label y (BENIGN=0 else=1)
    - coerce features to numeric
    - drop columns with too many NaNs
    - fill remaining NaNs with median
    """
    df = df.copy()

    # Normalize column names
    df.columns = [c.strip() for c in df.columns]

    if "Label" not in df.columns:
        # helpful debug
        preview = ", ".join(df.columns[:10])
        raise ValueError(
            "CICIDS CSV must contain a 'Label' column. "
            f"Columns preview: {preview}"
        )

    # Replace Infinity with NaN (before and after conversion)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Binary target: BENIGN=0, anything else=1
    y = (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(np.int32)
    df = df.drop(columns=["Label"])
    df["y"] = y

    # Convert every feature to numeric
    feature_cols = [c for c in df.columns if c != "y"]
    for c in feature_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Drop columns that are mostly missing (>= 50% NaN)
    na_ratio = df[feature_cols].isna().mean()
    keep_cols = na_ratio[na_ratio < 0.50].index.tolist()

    if len(keep_cols) < 10:
        raise ValueError(
            f"Too many columns dropped (kept {len(keep_cols)}). "
            "This usually means CSV parsing issues."
        )

    df = df[keep_cols + ["y"]]

    # Fill remaining NaNs with column median
    medians = df[keep_cols].median(numeric_only=True)
    df[keep_cols] = df[keep_cols].fillna(medians)

    # Final safety
    df = df.dropna()

    return df


def build_mlp(input_dim: int) -> keras.Model:
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def main():
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    print("Loading CICIDS2017 (sampled)...")
    raw = load_cicids_csvs(MAX_ROWS_TOTAL)

    print("Cleaning...")
    df = clean_df(raw)
    print(f"After cleaning rows: {len(df):,}")

    print("Label distribution:", df["y"].value_counts().to_dict())

    y = df["y"].values.astype(np.int32)
    X_df = df.drop(columns=["y"])
    X = X_df.values.astype(np.float32)

    print("Train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y if len(np.unique(y)) > 1 else None,
    )

    print("Scaling...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    preprocess = {
        "scaler": scaler,
        "feature_names": X_df.columns.tolist(),
    }

    print("Building model...")
    model = build_mlp(X_train.shape[1])
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(filepath=str(MODEL_OUT), monitor="val_loss", save_best_only=True),
    ]

    print("Training...")
    model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
        callbacks=callbacks,
    )

    print("Evaluating...")
    y_prob = model.predict(X_test, batch_size=BATCH_SIZE).reshape(-1)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["BENIGN", "ATTACK"], digits=4))

    print(f"\nSaving preprocess to: {PREPROCESS_OUT}")
    joblib.dump(preprocess, PREPROCESS_OUT)

    print(f"✅ Model saved to: {MODEL_OUT}")
    print("Done.")


if __name__ == "__main__":
    main()