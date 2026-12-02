"""
CyberSentry – Model Trainer
Trains RandomForestClassifier and IsolationForest on the generated dataset.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Allow running from any working directory
_THIS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _THIS_DIR.parent
sys.path.insert(0, str(_BACKEND_DIR))

FEATURE_COLS = [
    'amount', 'hour_of_day', 'day_of_week', 'is_weekend',
    'transaction_frequency', 'amount_deviation',
    'transaction_type', 'location',
]
CATEGORICAL_COLS = ['transaction_type', 'location']
MODEL_DIR = _THIS_DIR / 'models'


def load_data(csv_path: str = None) -> pd.DataFrame:
    if csv_path is None:
        csv_path = str(_BACKEND_DIR / 'data' / 'transactions.csv')
    df = pd.read_csv(csv_path)
    print(f"[Trainer] Loaded {len(df)} rows from {csv_path}")
    return df


def encode_features(df: pd.DataFrame) -> tuple:
    """Encode categorical columns and return encoded df + encoders dict."""
    encoders = {}
    df_enc = df.copy()
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df_enc[col] = le.fit_transform(df_enc[col].astype(str))
        encoders[col] = le
    return df_enc, encoders


def train_models(csv_path: str = None) -> dict:
    df = load_data(csv_path)
    df_enc, encoders = encode_features(df)

    X = df_enc[FEATURE_COLS].values
    y = df_enc['is_fraud'].values

    # ── Train / Test split ───────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── RandomForest ─────────────────────────────────────────────────────────
    print("[Trainer] Training RandomForestClassifier …")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[Trainer] RandomForest Accuracy: {acc:.4f}")
    print("[Trainer] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Fraud']))

    # ── IsolationForest ──────────────────────────────────────────────────────
    print("[Trainer] Training IsolationForest …")
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_train)

    # ── Save models ──────────────────────────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    rf_path = str(MODEL_DIR / 'rf_model.pkl')
    iso_path = str(MODEL_DIR / 'iso_model.pkl')
    enc_path = str(MODEL_DIR / 'feature_encoders.pkl')

    joblib.dump(rf, rf_path)
    joblib.dump(iso, iso_path)
    joblib.dump(encoders, enc_path)

    print(f"[Trainer] Models saved -> {MODEL_DIR}")
    return {
        'rf_model': rf,
        'iso_model': iso,
        'encoders': encoders,
        'accuracy': acc,
    }


if __name__ == '__main__':
    train_models()
