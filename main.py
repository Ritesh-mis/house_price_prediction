"""
Main Pipeline: House Price Prediction
Run: python main.py
"""
import sys, os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))

from data.generate_data import generate_house_dataset
from preprocessing import HousePreprocessor
from models.house_models import HouseModels


def main():
    print("=" * 65)
    print("    🏠 HOUSE PRICE PREDICTION PIPELINE")
    print("=" * 65)

    # ── Step 1: Generate Data ─────────────────────────────────
    print("\n📦 Step 1: Generating Dataset...")
    os.makedirs('data', exist_ok=True)
    df = generate_house_dataset(n=1200)
    df.to_csv('data/house_prices.csv', index=False)
    print(f"   Rows: {len(df)} | Avg Price: ${df['price'].mean():,.0f}")

    # ── Step 2: Preprocessing ─────────────────────────────────
    print("\n🔬 Step 2: Preprocessing...")
    prep = HousePreprocessor()
    df_orig = df.copy()
    df = prep.handle_missing_values(df)

    # ── Step 3: Feature Engineering ───────────────────────────
    print("\n⚙️  Step 3: Feature Engineering...")
    df = prep.feature_engineering(df)
    prep.plot_eda(df_orig, save_dir='results')

    # ── Step 4: Prepare Features ──────────────────────────────
    print("\n🧮 Step 4: Preparing Feature Matrix...")
    drop_cols = ['house_id', 'price', 'price_per_sqft', 'year_built']
    X_raw = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df['price']

    # Encode categoricals
    X_raw = prep.encode_categorical(X_raw, fit=True)

    # Drop any remaining non-numeric
    X_raw = X_raw.select_dtypes(include=[np.number])
    feature_names = X_raw.columns.tolist()

    print(f"   Feature matrix: {X_raw.shape}")

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42
    )

    # Scale
    X_train_s, X_test_s = prep.scale_features(X_train.values, X_test.values)

    # ── Step 5: Tune & Train ──────────────────────────────────
    print("\n🔍 Step 5: Tuning Hyperparameters...")
    house_models = HouseModels()
    house_models.tune_regularization(X_train_s, y_train)

    print("\n🤖 Step 6: Training Models...")
    house_models.train_all(X_train_s, y_train)

    # ── Step 6: Cross-Validation ──────────────────────────────
    print("\n🔁 Step 7: Cross-Validation (5-Fold)...")
    house_models.cross_validate_all(X_train_s, y_train)

    # ── Step 7: Evaluate ──────────────────────────────────────
    print("\n📈 Step 8: Evaluating Models...")
    summary = house_models.evaluate_all(X_test_s, y_test, feature_names=feature_names)

    # ── Final Summary ─────────────────────────────────────────
    print("\n" + "=" * 65)
    print("   📊 FINAL RESULTS SUMMARY")
    print("=" * 65)
    print(summary.to_string(index=False))
    print("\n✅ Pipeline complete! Check 'results/' for all plots.")
    print("=" * 65)


if __name__ == '__main__':
    main()
