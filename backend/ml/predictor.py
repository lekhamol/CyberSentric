"""
CyberSentry – Fraud Predictor
Loads trained models and provides a unified prediction interface.
"""

import joblib
import numpy as np
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
MODEL_DIR = _THIS_DIR / 'models'

FEATURE_COLS = [
    'amount', 'hour_of_day', 'day_of_week', 'is_weekend',
    'transaction_frequency', 'amount_deviation',
    'transaction_type', 'location',
]
CATEGORICAL_COLS = ['transaction_type', 'location']

# Reasonable defaults for missing features
_DEFAULTS = {
    'amount': 500.0,
    'hour_of_day': 12,
    'day_of_week': 1,
    'is_weekend': 0,
    'transaction_frequency': 1,
    'amount_deviation': 0.0,
    'transaction_type': 'UPI',
    'location': 'Mumbai',
}


class FraudPredictor:
    """Load models once and predict risk for individual transactions."""

    def __init__(self):
        self.rf_model = None
        self.iso_model = None
        self.encoders = None
        self._loaded = False
        self._load_models()

    def _load_models(self) -> None:
        rf_path = MODEL_DIR / 'rf_model.pkl'
        iso_path = MODEL_DIR / 'iso_model.pkl'
        enc_path = MODEL_DIR / 'feature_encoders.pkl'

        if not (rf_path.exists() and iso_path.exists() and enc_path.exists()):
            raise FileNotFoundError(
                "Trained model files not found. Run ml/model_trainer.py first."
            )

        self.rf_model = joblib.load(str(rf_path))
        self.iso_model = joblib.load(str(iso_path))
        self.encoders = joblib.load(str(enc_path))
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, transaction: dict) -> dict:
        """
        Analyse a transaction dict and return a risk assessment.

        Parameters
        ----------
        transaction : dict
            Keys matching FEATURE_COLS (missing keys get sensible defaults).

        Returns
        -------
        dict with keys: prediction, risk_score, risk_level, confidence,
                        anomaly_score, flags
        """
        if not self._loaded:
            raise RuntimeError("Models not loaded.")

        tx = {**_DEFAULTS, **transaction}
        features = self._encode(tx)

        # RandomForest probability of fraud
        rf_proba = self.rf_model.predict_proba([features])[0]
        fraud_prob = float(rf_proba[1])          # probability of class=1 (fraud)
        confidence = float(max(rf_proba))

        # IsolationForest: score_samples returns negative values; more negative = more anomalous
        raw_anomaly = float(self.iso_model.score_samples([features])[0])
        # Normalise to 0-1 (typical range -0.6 to 0.1)
        anomaly_norm = max(0.0, min(1.0, (-raw_anomaly - 0.0) / 0.6))
        anomaly_score = round(anomaly_norm, 4)

        # Combined risk score
        rf_contribution = fraud_prob * 100
        anomaly_contribution = anomaly_norm * 100
        risk_score = round(0.6 * rf_contribution + 0.4 * anomaly_contribution, 2)
        risk_score = max(0.0, min(100.0, risk_score))

        # Risk level + prediction
        if risk_score < 35:
            risk_level = 'Low'
            prediction = 'Normal'
        elif risk_score < 65:
            risk_level = 'Medium'
            prediction = 'Suspicious'
        else:
            risk_level = 'High'
            prediction = 'Fraud'

        flags = self._build_flags(tx, fraud_prob, anomaly_norm)

        return {
            'prediction': prediction,
            'risk_score': risk_score,
            'risk_level': risk_level,
            'confidence': round(confidence, 4),
            'anomaly_score': anomaly_score,
            'flags': flags,
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    def _encode(self, tx: dict) -> list:
        """Return a numeric feature vector in FEATURE_COLS order."""
        row = []
        for col in FEATURE_COLS:
            val = tx.get(col, _DEFAULTS.get(col))
            if col in CATEGORICAL_COLS:
                le = self.encoders[col]
                try:
                    val = le.transform([str(val)])[0]
                except ValueError:
                    # Unseen label → use 0
                    val = 0
            row.append(float(val))
        return row

    def _build_flags(self, tx: dict, fraud_prob: float, anomaly_norm: float) -> list:
        flags = []
        amount = float(tx.get('amount', 0))
        hour = int(tx.get('hour_of_day', 12))
        freq = int(tx.get('transaction_frequency', 1))
        deviation = float(tx.get('amount_deviation', 0))

        if amount > 50000:
            flags.append('Very large transaction amount')
        elif amount > 20000:
            flags.append('Unusually high amount')

        if deviation > 3.5:
            flags.append('Amount significantly deviates from account average')
        elif deviation > 2.0:
            flags.append('Amount above account average')

        if 1 <= hour <= 4:
            flags.append('Late-night transaction (1–4 AM)')
        elif 0 <= hour <= 5:
            flags.append('Unusual transaction hour')

        if freq > 8:
            flags.append(f'High transaction frequency ({freq} in 24h)')
        elif freq > 5:
            flags.append('Elevated transaction frequency')

        if anomaly_norm > 0.7:
            flags.append('Anomaly detected by unsupervised model')

        if fraud_prob > 0.8:
            flags.append('High fraud probability from classifier')
        elif fraud_prob > 0.5:
            flags.append('Elevated fraud probability')

        tx_type = str(tx.get('transaction_type', ''))
        if tx_type in ('NEFT', 'IMPS') and amount > 25000:
            flags.append(f'Large {tx_type} transfer')

        return flags


# Singleton instance (lazy-loaded by app.py)
_predictor_instance: FraudPredictor | None = None


def get_predictor() -> FraudPredictor:
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = FraudPredictor()
    return _predictor_instance
