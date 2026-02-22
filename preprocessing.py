"""
Preprocessing & Feature Engineering Module
House Price Prediction
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')


class HousePreprocessor:
    def __init__(self):
        self.num_imputer = SimpleImputer(strategy='median')
        self.cat_imputer = SimpleImputer(strategy='most_frequent')
        self.scaler = StandardScaler()
        self.ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        self.cat_columns = []
        self.num_columns = []
        self.feature_names_out = []

    # ─────────────────────────────────────────────
    # 1. Load Data
    # ─────────────────────────────────────────────
    def load_data(self, filepath):
        df = pd.read_csv(filepath)
        print(f"✅ Loaded: {df.shape[0]} rows × {df.shape[1]} cols")
        return df

    # ─────────────────────────────────────────────
    # 2. Handle Missing Values
    # ─────────────────────────────────────────────
    def handle_missing_values(self, df):
        print("\n📌 Missing values:")
        missing = df.isnull().sum()
        print(missing[missing > 0])

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=['object']).columns.tolist()
        drop_cols = ['house_id', 'price']
        num_cols = [c for c in num_cols if c not in drop_cols]

        if num_cols:
            df[num_cols] = self.num_imputer.fit_transform(df[num_cols])
        if cat_cols:
            df[cat_cols] = self.cat_imputer.fit_transform(df[cat_cols])

        print("✅ Missing values handled.")
        return df

    # ─────────────────────────────────────────────
    # 3. Feature Engineering
    # ─────────────────────────────────────────────
    def feature_engineering(self, df):
        print("\n🔧 Feature Engineering...")

        # Price per sqft (only if price available)
        if 'price' in df.columns and 'area_sqft' in df.columns:
            df['price_per_sqft'] = df['price'] / df['area_sqft'].replace(0, np.nan)

        # Age group
        if 'property_age' in df.columns:
            df['age_group'] = pd.cut(
                df['property_age'],
                bins=[0, 10, 25, 50, 100],
                labels=['New (0-10)', 'Modern (11-25)', 'Old (26-50)', 'Vintage (51+)']
            ).astype(str)

        # Total rooms
        if 'bedrooms' in df.columns and 'bathrooms' in df.columns:
            df['total_rooms'] = df['bedrooms'] + df['bathrooms']

        # Bedroom-to-bathroom ratio
        if 'bedrooms' in df.columns and 'bathrooms' in df.columns:
            df['bed_bath_ratio'] = df['bedrooms'] / df['bathrooms'].replace(0, 1)

        # Area per room
        if 'area_sqft' in df.columns and 'total_rooms' in df.columns:
            df['area_per_room'] = df['area_sqft'] / df['total_rooms'].replace(0, 1)

        # Amenity score
        amenity_cols = ['nearby_schools', 'nearby_hospitals', 'green_area_nearby']
        available = [c for c in amenity_cols if c in df.columns]
        if available:
            df['amenity_score'] = df[available].sum(axis=1)

        # Log area (reduce skew)
        if 'area_sqft' in df.columns:
            df['log_area'] = np.log1p(df['area_sqft'])

        # Distance category
        if 'distance_to_center_km' in df.columns:
            df['distance_category'] = pd.cut(
                df['distance_to_center_km'],
                bins=[0, 5, 15, 30],
                labels=['Close', 'Medium', 'Far']
            ).astype(str)

        # Crime index (inverted, so higher = safer)
        if 'crime_rate' in df.columns:
            df['safety_score'] = 10 - df['crime_rate']

        print(f"✅ New features: price_per_sqft, age_group, total_rooms, bed_bath_ratio,")
        print(f"   area_per_room, amenity_score, log_area, distance_category, safety_score")
        return df

    # ─────────────────────────────────────────────
    # 4. One-Hot Encode Categorical Features
    # ─────────────────────────────────────────────
    def encode_categorical(self, df, fit=True):
        cat_cols = df.select_dtypes(include=['object']).columns.tolist()
        drop_cols = []
        cat_cols = [c for c in cat_cols if c not in drop_cols]
        self.cat_columns = cat_cols

        print(f"\n🔡 One-Hot Encoding: {cat_cols}")
        if fit:
            encoded = self.ohe.fit_transform(df[cat_cols])
        else:
            encoded = self.ohe.transform(df[cat_cols])

        ohe_cols = self.ohe.get_feature_names_out(cat_cols)
        encoded_df = pd.DataFrame(encoded, columns=ohe_cols, index=df.index)

        df = df.drop(columns=cat_cols)
        df = pd.concat([df, encoded_df], axis=1)
        print(f"✅ Encoded into {len(ohe_cols)} binary columns.")
        return df

    # ─────────────────────────────────────────────
    # 5. Normalize / Standardize
    # ─────────────────────────────────────────────
    def scale_features(self, X_train, X_test):
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s = self.scaler.transform(X_test)
        print("✅ Features standardized (StandardScaler).")
        return X_train_s, X_test_s

    # ─────────────────────────────────────────────
    # 6. EDA Plots
    # ─────────────────────────────────────────────
    def plot_eda(self, df_orig, save_dir='results'):
        import os
        os.makedirs(save_dir, exist_ok=True)

        # Price distribution
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(df_orig['price'], bins=40, color='steelblue', edgecolor='white')
        axes[0].set_title('Price Distribution')
        axes[0].set_xlabel('Price ($)')
        axes[0].set_ylabel('Count')

        axes[1].hist(np.log1p(df_orig['price']), bins=40, color='darkorange', edgecolor='white')
        axes[1].set_title('Log Price Distribution')
        axes[1].set_xlabel('Log(Price)')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/price_distribution.png', dpi=100)
        plt.close()

        # Correlation heatmap (numeric only)
        num_df = df_orig.select_dtypes(include=[np.number]).drop(columns=['house_id'], errors='ignore')
        fig, ax = plt.subplots(figsize=(14, 10))
        sns.heatmap(num_df.corr(), annot=True, fmt='.2f', cmap='coolwarm',
                    ax=ax, linewidths=0.5, cbar_kws={'shrink': 0.8})
        ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/correlation_heatmap.png', dpi=100)
        plt.close()

        # Price by location
        fig, ax = plt.subplots(figsize=(10, 5))
        loc_price = df_orig.groupby('location')['price'].median().sort_values(ascending=False)
        loc_price.plot(kind='bar', ax=ax, color='steelblue', edgecolor='white')
        ax.set_title('Median Price by Location')
        ax.set_ylabel('Median Price ($)')
        ax.set_xlabel('')
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/price_by_location.png', dpi=100)
        plt.close()

        # Area vs price scatter
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(df_orig['area_sqft'], df_orig['price'],
                   alpha=0.3, color='steelblue', s=15)
        ax.set_xlabel('Area (sqft)')
        ax.set_ylabel('Price ($)')
        ax.set_title('Area vs Price')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/area_vs_price.png', dpi=100)
        plt.close()

        print(f"✅ EDA plots saved to '{save_dir}/'")


if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from data.generate_data import generate_house_dataset

    os.makedirs('data', exist_ok=True)
    df = generate_house_dataset(1200)
    df.to_csv('data/house_prices.csv', index=False)

    prep = HousePreprocessor()
    df = prep.handle_missing_values(df)
    df = prep.feature_engineering(df)
    prep.plot_eda(df)
    print("\n✅ Preprocessing complete.")
