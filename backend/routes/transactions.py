"""
CyberSentry – Transactions Blueprint
"""

import json
import random
import string
from datetime import datetime, timezone

from flask import Blueprint, request, jsonify

from models.db_models import db, Transaction, Alert, ModelStats

transactions_bp = Blueprint('transactions', __name__)

# ── Helpers ───────────────────────────────────────────────────────────────────

TRANSACTION_TYPES = ['UPI', 'NEFT', 'IMPS', 'Card Payment', 'Net Banking', 'ATM Withdrawal']
LOCATIONS = [
    'Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata', 'Hyderabad',
    'Pune', 'Ahmedabad', 'Jaipur', 'Lucknow', 'Surat', 'Kanpur',
    'Nagpur', 'Visakhapatnam', 'Indore', 'Thane', 'Bhopal',
    'Patna', 'Vadodara', 'Coimbatore', 'Agra', 'Madurai', 'Nashik',
]
MERCHANTS = [
    'Amazon India', 'Flipkart', 'Swiggy', 'Zomato', 'BigBasket',
    'PhonePe Merchant', 'Myntra', 'Nykaa', 'BookMyShow',
    'Reliance Digital', 'Croma', 'DMart', 'IRCTC', 'MakeMyTrip',
    'SBI Life Insurance', 'Apollo Pharmacy', 'Petrol Pump',
    'Electricity Board', 'Unknown Merchant', 'Wire Transfer',
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _random_tx_id() -> str:
    suffix = ''.join(random.choices(string.digits, k=6))
    return f"CS{suffix}"


def _get_predictor():
    """Import predictor lazily to avoid circular imports."""
    from ml.predictor import get_predictor
    return get_predictor()


def _create_alert(tx: Transaction, result: dict) -> None:
    """Create an Alert record for high/medium risk transactions."""
    if result['risk_level'] not in ('High', 'Medium'):
        return
    flags_str = ', '.join(result['flags']) if result['flags'] else 'Unusual activity detected'
    msg = (
        f"{result['risk_level']} risk transaction detected on account {tx.account_id}. "
        f"Amount: ₹{tx.amount:,.2f}. Reason: {flags_str}."
    )
    alert = Alert(
        transaction_id=tx.transaction_id,
        account_id=tx.account_id,
        amount=tx.amount,
        risk_level=result['risk_level'],
        risk_score=result['risk_score'],
        alert_message=msg,
        timestamp=_now_iso(),
    )
    db.session.add(alert)


def _update_model_stats(result: dict) -> None:
    stats = ModelStats.query.first()
    if not stats:
        stats = ModelStats(total_transactions=0, fraud_detected=0,
                           normal_transactions=0, suspicious_transactions=0,
                           avg_risk_score=0.0)
        db.session.add(stats)

    prev_total = stats.total_transactions
    stats.total_transactions += 1
    if result['prediction'] == 'Fraud':
        stats.fraud_detected += 1
    elif result['prediction'] == 'Suspicious':
        stats.suspicious_transactions += 1
    else:
        stats.normal_transactions += 1

    # Running average
    stats.avg_risk_score = (
        (stats.avg_risk_score * prev_total + result['risk_score']) / stats.total_transactions
    )
    stats.last_updated = _now_iso()


def _analyse_transaction(data: dict) -> tuple:
    """
    Run prediction on a transaction payload and persist to DB.
    Returns (Transaction, result_dict) or raises.
    """
    predictor = _get_predictor()

    now = datetime.now(timezone.utc)
    hour = data.get('hour_of_day', now.hour)
    dow = data.get('day_of_week', now.weekday())
    is_weekend = data.get('is_weekend', int(dow >= 5))

    tx_input = {
        'amount': float(data.get('amount', 500)),
        'hour_of_day': int(hour),
        'day_of_week': int(dow),
        'is_weekend': int(is_weekend),
        'transaction_frequency': int(data.get('transaction_frequency', 1)),
        'amount_deviation': float(data.get('amount_deviation', 0.0)),
        'transaction_type': data.get('transaction_type', 'UPI'),
        'location': data.get('location', 'Mumbai'),
    }

    result = predictor.predict(tx_input)

    tx = Transaction(
        transaction_id=data.get('transaction_id', _random_tx_id()),
        account_id=data.get('account_id', 'ACC00000'),
        amount=tx_input['amount'],
        transaction_type=tx_input['transaction_type'],
        merchant=data.get('merchant', 'Unknown Merchant'),
        location=tx_input['location'],
        hour_of_day=tx_input['hour_of_day'],
        day_of_week=tx_input['day_of_week'],
        is_weekend=tx_input['is_weekend'],
        transaction_frequency=tx_input['transaction_frequency'],
        amount_deviation=tx_input['amount_deviation'],
        prediction=result['prediction'],
        risk_score=result['risk_score'],
        risk_level=result['risk_level'],
        confidence=result['confidence'],
        anomaly_score=result['anomaly_score'],
        flags=json.dumps(result['flags']),
        timestamp=data.get('timestamp', _now_iso()),
    )
    db.session.add(tx)
    _create_alert(tx, result)
    _update_model_stats(result)
    db.session.commit()

    return tx, result


# ── Routes ────────────────────────────────────────────────────────────────────

@transactions_bp.route('/api/transactions', methods=['GET'])
def list_transactions():
    page = int(request.args.get('page', 1))
    per_page = min(int(request.args.get('per_page', 20)), 100)
    risk_level = request.args.get('risk_level')
    prediction = request.args.get('prediction')
    search = request.args.get('search')
    date_from = request.args.get('date_from')
    date_to = request.args.get('date_to')

    q = Transaction.query

    if risk_level:
        q = q.filter(Transaction.risk_level == risk_level)
    if prediction:
        q = q.filter(Transaction.prediction == prediction)
    if search:
        q = q.filter(Transaction.account_id.ilike(f'%{search}%'))
    if date_from:
        q = q.filter(Transaction.timestamp >= date_from)
    if date_to:
        q = q.filter(Transaction.timestamp <= date_to)

    q = q.order_by(Transaction.id.desc())
    pagination = q.paginate(page=page, per_page=per_page, error_out=False)

    return jsonify({
        'transactions': [t.to_dict() for t in pagination.items],
        'total': pagination.total,
        'page': page,
        'per_page': per_page,
        'pages': pagination.pages,
    })


@transactions_bp.route('/api/transactions/stats', methods=['GET'])
def transaction_stats():
    total = Transaction.query.count()
    fraud_count = Transaction.query.filter_by(prediction='Fraud').count()
    normal_count = Transaction.query.filter_by(prediction='Normal').count()
    suspicious_count = Transaction.query.filter_by(prediction='Suspicious').count()

    scores = db.session.query(db.func.avg(Transaction.risk_score)).scalar() or 0.0
    fraud_rate = (fraud_count / total * 100) if total > 0 else 0.0

    return jsonify({
        'total': total,
        'fraud_count': fraud_count,
        'normal_count': normal_count,
        'suspicious_count': suspicious_count,
        'avg_risk_score': round(float(scores), 2),
        'fraud_rate': round(fraud_rate, 2),
    })


@transactions_bp.route('/api/transactions/<transaction_id>', methods=['GET'])
def get_transaction(transaction_id):
    tx = Transaction.query.filter_by(transaction_id=transaction_id).first()
    if not tx:
        return jsonify({'error': 'Transaction not found'}), 404
    return jsonify(tx.to_dict())


@transactions_bp.route('/api/transactions/<transaction_id>/review', methods=['PUT'])
def review_transaction(transaction_id):
    tx = Transaction.query.filter_by(transaction_id=transaction_id).first()
    if not tx:
        return jsonify({'error': 'Transaction not found'}), 404

    data = request.get_json(force=True, silent=True) or {}
    status = data.get('review_status')
    if status not in ('pending', 'cleared', 'confirmed'):
        return jsonify({'error': "review_status must be 'pending', 'cleared', or 'confirmed'"}), 400

    tx.review_status = status
    tx.is_reviewed = status != 'pending'
    db.session.commit()
    return jsonify(tx.to_dict())


@transactions_bp.route('/api/transactions/analyze', methods=['POST'])
def analyze_transaction():
    data = request.get_json(force=True, silent=True) or {}
    if not data:
        return jsonify({'error': 'Request body required'}), 400

    try:
        tx, result = _analyse_transaction(data)
        return jsonify({'transaction': tx.to_dict(), 'analysis': result}), 201
    except FileNotFoundError as exc:
        return jsonify({'error': str(exc)}), 503
    except Exception as exc:
        db.session.rollback()
        return jsonify({'error': f'Analysis failed: {str(exc)}'}), 500


@transactions_bp.route('/api/transactions/simulate', methods=['POST'])
def simulate_transactions():
    data = request.get_json(force=True, silent=True) or {}
    n = min(int(data.get('n', 20)), 200)

    results = []
    try:
        for _ in range(n):
            now = datetime.now(timezone.utc)
            hour = random.randint(0, 23)
            dow = random.randint(0, 6)
            amount = round(random.choices(
                [random.uniform(100, 5000), random.uniform(10000, 200000)],
                weights=[0.92, 0.08]
            )[0], 2)
            payload = {
                'transaction_id': _random_tx_id(),
                'account_id': f"ACC{random.randint(10000, 10199):05d}",
                'amount': amount,
                'transaction_type': random.choice(TRANSACTION_TYPES),
                'merchant': random.choice(MERCHANTS),
                'location': random.choice(LOCATIONS),
                'hour_of_day': hour,
                'day_of_week': dow,
                'is_weekend': int(dow >= 5),
                'transaction_frequency': random.randint(1, 12),
                'amount_deviation': round(random.uniform(-2, 6), 4),
                'timestamp': now.isoformat(),
            }
            tx, result = _analyse_transaction(payload)
            results.append({'transaction': tx.to_dict(), 'analysis': result})

        db.session.commit()
        return jsonify({'simulated': len(results), 'results': results}), 201

    except FileNotFoundError as exc:
        return jsonify({'error': str(exc)}), 503
    except Exception as exc:
        db.session.rollback()
        return jsonify({'error': f'Simulation failed: {str(exc)}'}), 500
