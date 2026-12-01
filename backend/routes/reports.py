"""
CyberSentry – Reports Blueprint
"""

from datetime import datetime, timezone, timedelta
from flask import Blueprint, request, jsonify
from sqlalchemy import func, case
from models.db_models import db, Transaction

reports_bp = Blueprint('reports', __name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


@reports_bp.route('/api/reports/risk-distribution', methods=['GET'])
def risk_distribution():
    rows = (
        db.session.query(Transaction.risk_level, func.count(Transaction.id))
        .group_by(Transaction.risk_level)
        .all()
    )
    data = {row[0]: row[1] for row in rows if row[0]}
    return jsonify({
        'Low': data.get('Low', 0),
        'Medium': data.get('Medium', 0),
        'High': data.get('High', 0),
    })


@reports_bp.route('/api/reports/transaction-types', methods=['GET'])
def transaction_types_fraud_rate():
    rows = (
        db.session.query(
            Transaction.transaction_type,
            func.count(Transaction.id).label('total'),
            func.sum(
                case((Transaction.prediction == 'Fraud', 1), else_=0)
            ).label('fraud_count'),
        )
        .group_by(Transaction.transaction_type)
        .all()
    )
    result = []
    for tx_type, total, fraud_count in rows:
        fraud_count = fraud_count or 0
        result.append({
            'transaction_type': tx_type,
            'total': total,
            'fraud_count': fraud_count,
            'fraud_rate': round(fraud_count / total * 100, 2) if total > 0 else 0.0,
        })
    return jsonify(result)


@reports_bp.route('/api/reports/hourly', methods=['GET'])
def hourly_distribution():
    rows = (
        db.session.query(
            Transaction.hour_of_day,
            func.count(Transaction.id).label('total'),
            func.sum(
                case((Transaction.prediction == 'Fraud', 1), else_=0)
            ).label('fraud_count'),
        )
        .group_by(Transaction.hour_of_day)
        .order_by(Transaction.hour_of_day)
        .all()
    )
    result = []
    for hour, total, fraud_count in rows:
        result.append({
            'hour': hour,
            'total': total,
            'fraud_count': fraud_count or 0,
        })
    return jsonify(result)


@reports_bp.route('/api/reports/top-flagged-accounts', methods=['GET'])
def top_flagged_accounts():
    limit = min(int(request.args.get('limit', 10)), 50)
    rows = (
        db.session.query(
            Transaction.account_id,
            func.count(Transaction.id).label('suspicious_count'),
            func.avg(Transaction.risk_score).label('avg_risk'),
            func.sum(Transaction.amount).label('total_amount'),
        )
        .filter(Transaction.prediction.in_(['Fraud', 'Suspicious']))
        .group_by(Transaction.account_id)
        .order_by(func.count(Transaction.id).desc())
        .limit(limit)
        .all()
    )
    result = [
        {
            'account_id': row[0],
            'suspicious_count': row[1],
            'avg_risk_score': round(float(row[2]), 2) if row[2] else 0.0,
            'total_amount': round(float(row[3]), 2) if row[3] else 0.0,
        }
        for row in rows
    ]
    return jsonify(result)


@reports_bp.route('/api/reports/daily-trend', methods=['GET'])
def daily_trend():
    days = int(request.args.get('days', 7))
    now = _now()
    result = []

    for i in range(days - 1, -1, -1):
        day_start = (now - timedelta(days=i)).replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + timedelta(days=1)
        day_str = day_start.strftime('%Y-%m-%d')

        total = Transaction.query.filter(
            Transaction.timestamp >= day_start.isoformat(),
            Transaction.timestamp < day_end.isoformat(),
        ).count()

        fraud = Transaction.query.filter(
            Transaction.timestamp >= day_start.isoformat(),
            Transaction.timestamp < day_end.isoformat(),
            Transaction.prediction == 'Fraud',
        ).count()

        normal = Transaction.query.filter(
            Transaction.timestamp >= day_start.isoformat(),
            Transaction.timestamp < day_end.isoformat(),
            Transaction.prediction == 'Normal',
        ).count()

        suspicious = Transaction.query.filter(
            Transaction.timestamp >= day_start.isoformat(),
            Transaction.timestamp < day_end.isoformat(),
            Transaction.prediction == 'Suspicious',
        ).count()

        result.append({
            'date': day_str,
            'total': total,
            'fraud': fraud,
            'normal': normal,
            'suspicious': suspicious,
        })

    return jsonify(result)
