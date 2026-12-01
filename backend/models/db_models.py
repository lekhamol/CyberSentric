"""
CyberSentry – SQLAlchemy Database Models
"""

import json
from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Transaction(db.Model):
    __tablename__ = 'transactions'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    transaction_id = db.Column(db.String(20), unique=True, nullable=False, index=True)
    account_id = db.Column(db.String(20), nullable=False, index=True)
    amount = db.Column(db.Float, nullable=False)
    transaction_type = db.Column(db.String(30), nullable=False)
    merchant = db.Column(db.String(100), nullable=True)
    location = db.Column(db.String(60), nullable=True)
    hour_of_day = db.Column(db.Integer, nullable=False, default=12)
    day_of_week = db.Column(db.Integer, nullable=False, default=0)
    is_weekend = db.Column(db.Integer, nullable=False, default=0)
    transaction_frequency = db.Column(db.Integer, nullable=False, default=1)
    amount_deviation = db.Column(db.Float, nullable=False, default=0.0)

    # ML output
    prediction = db.Column(db.String(20), nullable=True)      # Normal | Suspicious | Fraud
    risk_score = db.Column(db.Float, nullable=True)
    risk_level = db.Column(db.String(10), nullable=True)       # Low | Medium | High
    confidence = db.Column(db.Float, nullable=True)
    anomaly_score = db.Column(db.Float, nullable=True)
    flags = db.Column(db.Text, nullable=True)                  # JSON array string

    timestamp = db.Column(db.String(40), nullable=False, default=_now_iso)
    is_reviewed = db.Column(db.Boolean, nullable=False, default=False)
    review_status = db.Column(db.String(20), nullable=True)    # pending | cleared | confirmed

    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'transaction_id': self.transaction_id,
            'account_id': self.account_id,
            'amount': self.amount,
            'transaction_type': self.transaction_type,
            'merchant': self.merchant,
            'location': self.location,
            'hour_of_day': self.hour_of_day,
            'day_of_week': self.day_of_week,
            'is_weekend': bool(self.is_weekend),
            'transaction_frequency': self.transaction_frequency,
            'amount_deviation': self.amount_deviation,
            'prediction': self.prediction,
            'risk_score': self.risk_score,
            'risk_level': self.risk_level,
            'confidence': self.confidence,
            'anomaly_score': self.anomaly_score,
            'flags': json.loads(self.flags) if self.flags else [],
            'timestamp': self.timestamp,
            'is_reviewed': self.is_reviewed,
            'review_status': self.review_status,
        }


class Alert(db.Model):
    __tablename__ = 'alerts'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    transaction_id = db.Column(db.String(20), nullable=False, index=True)
    account_id = db.Column(db.String(20), nullable=False, index=True)
    amount = db.Column(db.Float, nullable=False)
    risk_level = db.Column(db.String(10), nullable=False)
    risk_score = db.Column(db.Float, nullable=False)
    alert_message = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.String(40), nullable=False, default=_now_iso)
    is_read = db.Column(db.Boolean, nullable=False, default=False)
    is_resolved = db.Column(db.Boolean, nullable=False, default=False)

    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'transaction_id': self.transaction_id,
            'account_id': self.account_id,
            'amount': self.amount,
            'risk_level': self.risk_level,
            'risk_score': self.risk_score,
            'alert_message': self.alert_message,
            'timestamp': self.timestamp,
            'is_read': self.is_read,
            'is_resolved': self.is_resolved,
        }


class ModelStats(db.Model):
    __tablename__ = 'model_stats'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    total_transactions = db.Column(db.Integer, nullable=False, default=0)
    fraud_detected = db.Column(db.Integer, nullable=False, default=0)
    normal_transactions = db.Column(db.Integer, nullable=False, default=0)
    suspicious_transactions = db.Column(db.Integer, nullable=False, default=0)
    avg_risk_score = db.Column(db.Float, nullable=False, default=0.0)
    last_updated = db.Column(db.String(40), nullable=False, default=_now_iso)

    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'total_transactions': self.total_transactions,
            'fraud_detected': self.fraud_detected,
            'normal_transactions': self.normal_transactions,
            'suspicious_transactions': self.suspicious_transactions,
            'avg_risk_score': self.avg_risk_score,
            'last_updated': self.last_updated,
        }
