from __future__ import annotations

import os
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
DATA_DIR = Path("data")
TRAIN_PATH = DATA_DIR / "KDDTrain+.txt"
TEST_PATH = DATA_DIR / "KDDTest+.txt"

SEQ_LEN = 10
BATCH_SIZE = 256
EPOCHS = 15
RANDOM_SEED = 42

MODEL_OUT = Path("models") / "nslkdd_lstm.keras"
PREPROCESS_OUT = Path("models") / "nslkdd_preprocess.pkl"


# ---------------------------
# NSL-KDD column names (41 features + label + difficulty)
# ---------------------------
FEATURE_NAMES = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
    "wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised",
    "root_shell","su_attempted","num_root","num_file_creations","num_shells",
    "num_access_files","num_outbound_cmds","is_host_login","is_guest_login",
    "count","srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate",
    "same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count",
    "dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
]
ALL_COLS = FEATURE_NAMES + ["label", "difficulty"]


def ensure_files():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Missing: {TRAIN_PATH}. Put KDDTrain+.txt in /data.")
    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Missing: {TEST_PATH}. Put KDDTest+.txt in /data.")


def load_nslkdd(path: Path) -> pd.DataFrame:
    # NSL-KDD txt is comma-separated, no header
    df = pd.read_csv(path, header=None, names=ALL_COLS)
    return df


def make_binary_labels(df: pd.DataFrame) -> pd.DataFrame:
    # normal vs attack
    df = df.copy()
    df["y"] = (df["label"] != "normal").astype(np.int32)
    return df


def preprocess_fit_transform(train_df: pd.DataFrame, test_df: pd.DataFrame):
    # One-hot encode categoricals based on combined columns
    cat_cols = ["protocol_type", "service", "flag"]
    num_cols = [c for c in FEATURE_NAMES if c not in cat_cols]

    X_train_cat = pd.get_dummies(train_df[cat_cols], drop_first=False)
    X_test_cat = pd.get_dummies(test_df[cat_cols], drop_first=False)

    # align columns so train/test have same one-hot columns
    X_train_cat, X_test_cat = X_train_cat.align(X_test_cat, join="outer", axis=1, fill_value=0)

    X_train_num = train_df[num_cols].astype(np.float32)
    X_test_num = test_df[num_cols].astype(np.float32)

    scaler = StandardScaler()
    X_train_num_scaled = scaler.fit_transform(X_train_num)
    X_test_num_scaled = scaler.transform(X_test_num)

    X_train = np.hstack([X_train_num_scaled, X_train_cat.values]).astype(np.float32)
    X_test = np.hstack([X_test_num_scaled, X_test_cat.values]).astype(np.float32)

    meta = {
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "onehot_columns": X_train_cat.columns.tolist(),
        "scaler": scaler,
        "feature_dim": X_train.shape[1],
    }
    return X_train, X_test, meta


def to_sequences(X: np.ndarray, y: np.ndarray, seq_len: int):
    """
    Sliding window sequences:
      X_seq[i] = X[i-seq_len+1 : i+1]
      y_seq[i] = y[i]
    """
    if len(X) < seq_len:
        raise ValueError(f"Not enough rows ({len(X)}) for seq_len={seq_len}")

    Xs = []
    ys = []
    for i in range(seq_len - 1, len(X)):
        Xs.append(X[i - seq_len + 1 : i + 1])
        ys.append(y[i])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.int32)


def build_model(input_dim: int, seq_len: int) -> keras.Model:
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(seq_len, input_dim)),
            keras.layers.LSTM(128, return_sequences=True),
            keras.layers.Dropout(0.3),
            keras.layers.LSTM(64),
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

    ensure_files()

    print("Loading NSL-KDD...")
    train_df = load_nslkdd(TRAIN_PATH)
    test_df = load_nslkdd(TEST_PATH)

    train_df = make_binary_labels(train_df)
    test_df = make_binary_labels(test_df)

    y_train = train_df["y"].values
    y_test = test_df["y"].values

    print("Preprocessing (one-hot + scaling)...")
    X_train, X_test, meta = preprocess_fit_transform(train_df, test_df)

    print(f"Feature dim after preprocessing: {meta['feature_dim']}")

    print(f"Creating sequences (seq_len={SEQ_LEN})...")
    X_train_seq, y_train_seq = to_sequences(X_train, y_train, SEQ_LEN)
    X_test_seq, y_test_seq = to_sequences(X_test, y_test, SEQ_LEN)

    # Split training into train/val
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_seq, y_train_seq, test_size=0.2, random_state=RANDOM_SEED, stratify=y_train_seq
    )

    print("Building model...")
    model = build_model(input_dim=meta["feature_dim"], seq_len=SEQ_LEN)
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(filepath=str(MODEL_OUT), monitor="val_loss", save_best_only=True),
    ]

    print("Training...")
    history = model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
        callbacks=callbacks,
    )

    print("Evaluating on test set...")
    y_prob = model.predict(X_test_seq, batch_size=BATCH_SIZE).reshape(-1)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test_seq, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test_seq, y_pred, target_names=["normal", "attack"], digits=4))

    print(f"\nSaving preprocess metadata to: {PREPROCESS_OUT}")
    joblib.dump(meta, PREPROCESS_OUT)

    print(f"✅ Model saved to: {MODEL_OUT}")
    print("Done.")


if __name__ == "__main__":
    # Optional: silence oneDNN note
    # os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    main()