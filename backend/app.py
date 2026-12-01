"""
CyberSentry – Flask Application Factory
"""

import json
import os
import random
import sys
import string
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify
from flask_cors import CORS

# Ensure backend directory is in path
_BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_BACKEND_DIR))

from models.db_models import db, Transaction, Alert, ModelStats


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _random_tx_id() -> str:
    suffix = ''.join(random.choices(string.digits, k=6))
    return f"CS{suffix}"


def _ensure_models_trained() -> bool:
    """Train models if pkl files don't exist. Returns True if models are ready."""
    model_dir = _BACKEND_DIR / 'ml' / 'models'
    rf_path = model_dir / 'rf_model.pkl'
    iso_path = model_dir / 'iso_model.pkl'
    enc_path = model_dir / 'feature_encoders.pkl'
    csv_path = _BACKEND_DIR / 'data' / 'transactions.csv'

    if rf_path.exists() and iso_path.exists() and enc_path.exists():
        return True

    print("[App] Model files not found — training now …")
    try:
        # Generate data if needed
        if not csv_path.exists():
            from ml.data_generator import generate_transactions, save_dataset
            df = generate_transactions()
            save_dataset(df, str(csv_path))

        from ml.model_trainer import train_models
        train_models(str(csv_path))
        return True
    except Exception as exc:
        print(f"[App] WARNING: Model training failed: {exc}")
        return False


def _seed_database(app: Flask, n: int = 500) -> None:
    """Seed the database with n synthetic transactions."""
    with app.app_context():
        if Transaction.query.count() > 0:
            print("[App] Database already seeded — skipping.")
            return

        print(f"[App] Seeding database with {n} transactions …")
        try:
            from ml.predictor import get_predictor
            predictor = get_predictor()
        except FileNotFoundError:
            print("[App] WARNING: Predictor unavailable during seeding — skipping seed.")
            return

        TRANSACTION_TYPES = ['UPI', 'NEFT', 'IMPS', 'Card Payment', 'Net Banking', 'ATM Withdrawal']
        LOCATIONS = [
            'Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata', 'Hyderabad',
            'Pune', 'Ahmedabad', 'Jaipur', 'Lucknow', 'Surat', 'Kanpur',
            'Nagpur', 'Indore', 'Thane', 'Bhopal', 'Patna', 'Vadodara',
            'Coimbatore', 'Agra', 'Madurai', 'Nashik', 'Chandigarh',
        ]
        MERCHANTS = [
            'Amazon India', 'Flipkart', 'Swiggy', 'Zomato', 'BigBasket',
            'PhonePe Merchant', 'Myntra', 'BookMyShow', 'Reliance Digital',
            'IRCTC', 'Apollo Pharmacy', 'Petrol Pump', 'Electricity Board',
            'Unknown Merchant', 'Wire Transfer', 'Tanishq Jewellers',
        ]

        from datetime import timedelta
        now = datetime.now(timezone.utc)

        stats = ModelStats(
            total_transactions=0,
            fraud_detected=0,
            normal_transactions=0,
            suspicious_transactions=0,
            avg_risk_score=0.0,
            last_updated=_now_iso(),
        )
        db.session.add(stats)

        seeded = 0
        for i in range(n):
            # Spread timestamps over last 7 days
            ts = now - timedelta(seconds=random.randint(0, 7 * 24 * 3600))
            hour = ts.hour
            dow = ts.weekday()
            amount = round(random.choices(
                [random.uniform(100, 5000), random.uniform(10000, 200000)],
                weights=[0.92, 0.08]
            )[0], 2)

            payload = {
                'amount': amount,
                'transaction_type': random.choice(TRANSACTION_TYPES),
                'location': random.choice(LOCATIONS),
                'hour_of_day': hour,
                'day_of_week': dow,
                'is_weekend': int(dow >= 5),
                'transaction_frequency': random.randint(1, 12),
                'amount_deviation': round(random.uniform(-2, 6), 4),
            }

            try:
                result = predictor.predict(payload)
            except Exception:
                continue

            tx = Transaction(
                transaction_id=_random_tx_id(),
                account_id=f"ACC{random.randint(10000, 10199):05d}",
                amount=amount,
                transaction_type=payload['transaction_type'],
                merchant=random.choice(MERCHANTS),
                location=payload['location'],
                hour_of_day=hour,
                day_of_week=dow,
                is_weekend=payload['is_weekend'],
                transaction_frequency=payload['transaction_frequency'],
                amount_deviation=payload['amount_deviation'],
                prediction=result['prediction'],
                risk_score=result['risk_score'],
                risk_level=result['risk_level'],
                confidence=result['confidence'],
                anomaly_score=result['anomaly_score'],
                flags=json.dumps(result['flags']),
                timestamp=ts.isoformat(),
            )
            db.session.add(tx)

            # Create alerts for high/medium
            if result['risk_level'] in ('High', 'Medium'):
                flags_str = ', '.join(result['flags']) if result['flags'] else 'Unusual activity'
                alert = Alert(
                    transaction_id=tx.transaction_id,
                    account_id=tx.account_id,
                    amount=amount,
                    risk_level=result['risk_level'],
                    risk_score=result['risk_score'],
                    alert_message=(
                        f"{result['risk_level']} risk transaction on account {tx.account_id}. "
                        f"Amount: ₹{amount:,.2f}. {flags_str}."
                    ),
                    timestamp=ts.isoformat(),
                )
                db.session.add(alert)

            # Update stats
            stats.total_transactions += 1
            if result['prediction'] == 'Fraud':
                stats.fraud_detected += 1
            elif result['prediction'] == 'Suspicious':
                stats.suspicious_transactions += 1
            else:
                stats.normal_transactions += 1
            prev = stats.total_transactions - 1
            stats.avg_risk_score = (
                (stats.avg_risk_score * prev + result['risk_score']) / stats.total_transactions
            )
            seeded += 1

        stats.last_updated = _now_iso()
        db.session.commit()
        print(f"[App] Seeded {seeded} transactions.")


def create_app(config: dict = None) -> Flask:
    app = Flask(__name__)

    # ── Config ───────────────────────────────────────────────────────────────
    db_path = str(_BACKEND_DIR / 'cybersentry.db')
    app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{db_path}'
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    app.config['JSON_SORT_KEYS'] = False

    if config:
        app.config.update(config)

    # ── Extensions ───────────────────────────────────────────────────────────
    CORS(app, origins=['http://localhost:3000', 'http://127.0.0.1:3000'])
    db.init_app(app)

    # ── Blueprints ───────────────────────────────────────────────────────────
    from routes.transactions import transactions_bp
    from routes.alerts import alerts_bp
    from routes.reports import reports_bp

    app.register_blueprint(transactions_bp)
    app.register_blueprint(alerts_bp)
    app.register_blueprint(reports_bp)

    # ── Health endpoint ───────────────────────────────────────────────────────
    @app.route('/api/health', methods=['GET'])
    def health():
        model_dir = _BACKEND_DIR / 'ml' / 'models'
        model_loaded = (
            (model_dir / 'rf_model.pkl').exists() and
            (model_dir / 'iso_model.pkl').exists()
        )
        return jsonify({'status': 'ok', 'model_loaded': model_loaded})

    # ── Error handlers ────────────────────────────────────────────────────────
    @app.errorhandler(404)
    def not_found(e):
        return jsonify({'error': 'Resource not found', 'code': 404}), 404

    @app.errorhandler(500)
    def internal_error(e):
        return jsonify({'error': 'Internal server error', 'code': 500}), 500

    # ── First-run initialisation ──────────────────────────────────────────────
    with app.app_context():
        db.create_all()
        model_ready = _ensure_models_trained()
        if model_ready:
            _seed_database(app)

    return app


# Entry point for `flask run`
app = create_app()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
