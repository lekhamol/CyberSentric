"""
CyberSentry – Synthetic Banking Transaction Data Generator
Generates 10,000 realistic Indian banking transaction records with fraud labels.
"""

import numpy as np
import pandas as pd
import os
import random
from pathlib import Path

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ── Constants ────────────────────────────────────────────────────────────────

TRANSACTION_TYPES = ['UPI', 'NEFT', 'IMPS', 'Card Payment', 'Net Banking', 'ATM Withdrawal']

MERCHANTS = [
    'Amazon India', 'Flipkart', 'Swiggy', 'Zomato', 'BigBasket',
    'PhonePe Merchant', 'Paytm Mall', 'Myntra', 'Nykaa', 'BookMyShow',
    'Reliance Digital', 'Croma', 'DMart', 'Spencer\'s', 'More Supermarket',
    'IRCTC', 'MakeMyTrip', 'OYO Rooms', 'Uber India', 'Ola Cabs',
    'Jio Recharge', 'Airtel Payments', 'BSNL Recharge', 'Vi Recharge',
    'SBI Life Insurance', 'HDFC Life', 'LIC Premium', 'Star Health',
    'Electricity Board', 'Water Authority', 'Gas Agency', 'Municipal Taxes',
    'PVR Cinemas', 'INOX Leisure', 'Apollo Pharmacy', 'MedPlus', 'Netmeds',
    'Haldirams', 'McDonald\'s India', 'KFC India', 'Dominos Pizza', 'Pizza Hut',
    'Tanishq Jewellers', 'Malabar Gold', 'PC Jeweller', 'Kalyan Jewellers',
    'Petrol Pump', 'Highway Toll', 'Parking Fee', 'Unknown Merchant',
    'International Transfer', 'Wire Transfer', 'Cash Withdrawal ATM',
]

LOCATIONS = [
    'Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata', 'Hyderabad',
    'Pune', 'Ahmedabad', 'Jaipur', 'Lucknow', 'Surat', 'Kanpur',
    'Nagpur', 'Visakhapatnam', 'Indore', 'Thane', 'Bhopal', 'Pimpri-Chinchwad',
    'Patna', 'Vadodara', 'Ghaziabad', 'Ludhiana', 'Coimbatore', 'Agra',
    'Madurai', 'Nashik', 'Faridabad', 'Meerut', 'Rajkot', 'Kalyan-Dombivli',
    'Vasai-Virar', 'Varanasi', 'Srinagar', 'Dhanbad', 'Jodhpur', 'Amritsar',
    'Raipur', 'Allahabad', 'Ranchi', 'Howrah', 'Jabalpur', 'Gwalior',
    'Vijayawada', 'Chandigarh', 'Hubli-Dharwad', 'Mysore', 'Tiruchirappalli',
]

NUM_ACCOUNTS = 200
NUM_TRANSACTIONS = 10_000


# ── Helper functions ─────────────────────────────────────────────────────────

def generate_account_ids(n_accounts: int) -> list:
    return [f"ACC{str(i).zfill(5)}" for i in range(10000, 10000 + n_accounts)]


def generate_transaction_id(index: int) -> str:
    return f"CS{str(index).zfill(6)}"


def build_account_profiles(account_ids: list) -> dict:
    """Create a baseline spending profile per account."""
    profiles = {}
    for acc in account_ids:
        avg_amount = np.random.uniform(500, 8000)
        std_amount = avg_amount * np.random.uniform(0.2, 0.6)
        preferred_location = random.choice(LOCATIONS)
        profiles[acc] = {
            'avg_amount': avg_amount,
            'std_amount': std_amount,
            'home_location': preferred_location,
        }
    return profiles


# ── Main generator ───────────────────────────────────────────────────────────

def generate_transactions(n: int = NUM_TRANSACTIONS) -> pd.DataFrame:
    account_ids = generate_account_ids(NUM_ACCOUNTS)
    profiles = build_account_profiles(account_ids)

    # Track per-account transaction history within a 24-hour window
    # We'll use a simple counter that resets roughly every 24 transactions
    account_tx_counts: dict = {acc: [] for acc in account_ids}

    records = []
    for i in range(n):
        tx_id = generate_transaction_id(i + 1)
        account_id = random.choice(account_ids)
        profile = profiles[account_id]

        # Time features
        hour_of_day = int(np.random.choice(
            range(24),
            p=_hour_distribution()
        ))
        day_of_week = random.randint(0, 6)
        is_weekend = int(day_of_week >= 5)

        # Amount – mostly normal, occasionally high
        is_large_tx = random.random() < 0.05  # 5% chance of large
        if is_large_tx:
            amount = round(np.random.uniform(10000, 200000), 2)
        else:
            amount = round(max(10, np.random.normal(profile['avg_amount'], profile['std_amount'])), 2)
            amount = min(amount, 9999)  # cap normal

        # Amount deviation (z-score from account mean)
        if profile['std_amount'] > 0:
            amount_deviation = round((amount - profile['avg_amount']) / profile['std_amount'], 4)
        else:
            amount_deviation = 0.0

        # Transaction frequency in last 24h (simulated)
        recent_txns = account_tx_counts[account_id]
        # Keep only "recent" window (simulate by keeping last 24 entries)
        recent_window = recent_txns[-24:] if len(recent_txns) >= 24 else recent_txns
        transaction_frequency = len(recent_window) + 1
        account_tx_counts[account_id].append(i)

        # Location – usually home, sometimes different
        if random.random() < 0.85:
            location = profile['home_location']
        else:
            location = random.choice(LOCATIONS)

        tx_type = random.choice(TRANSACTION_TYPES)
        merchant = random.choice(MERCHANTS)

        # ── Fraud labelling ────────────────────────────────────────────────
        fraud_score = 0
        if amount > 50000:
            fraud_score += 2
        if amount_deviation > 3.5:
            fraud_score += 2
        if transaction_frequency > 8:
            fraud_score += 1
        if 1 <= hour_of_day <= 4 and amount > 5000:
            fraud_score += 2
        if location != profile['home_location'] and amount > 20000:
            fraud_score += 1

        # ~2% overall fraud rate; require at least 2 fraud signals
        is_fraud = int(fraud_score >= 2 and random.random() < 0.70)

        # Inject a small number of purely random frauds to reach ~2%
        if not is_fraud and random.random() < 0.005:
            is_fraud = 1

        records.append({
            'transaction_id': tx_id,
            'account_id': account_id,
            'amount': amount,
            'transaction_type': tx_type,
            'merchant': merchant,
            'location': location,
            'hour_of_day': hour_of_day,
            'day_of_week': day_of_week,
            'is_weekend': is_weekend,
            'transaction_frequency': transaction_frequency,
            'amount_deviation': amount_deviation,
            'is_fraud': is_fraud,
        })

    df = pd.DataFrame(records)
    actual_fraud_rate = df['is_fraud'].mean() * 100
    print(f"[DataGenerator] Generated {n} transactions | Fraud rate: {actual_fraud_rate:.2f}%")
    return df


def _hour_distribution() -> list:
    """Return a 24-element probability array weighted toward business hours."""
    weights = np.array([
        0.5, 0.3, 0.2, 0.2, 0.2, 0.3,   # 0–5 (night)
        0.8, 1.5, 2.5, 3.0, 3.5, 4.0,   # 6–11 (morning rush)
        4.5, 4.0, 3.5, 3.5, 4.0, 5.0,   # 12–17 (afternoon)
        5.5, 5.0, 4.0, 3.0, 2.0, 1.0,   # 18–23 (evening)
    ], dtype=float)
    return (weights / weights.sum()).tolist()


def save_dataset(df: pd.DataFrame, path: str = None) -> str:
    if path is None:
        base = Path(__file__).resolve().parent.parent
        path = str(base / 'data' / 'transactions.csv')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[DataGenerator] Saved to {path}")
    return path


if __name__ == '__main__':
    df = generate_transactions()
    save_dataset(df)
    print(df.head())
    print(df['is_fraud'].value_counts())
