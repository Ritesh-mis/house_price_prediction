"""
House Price Prediction — Streamlit Web App
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import joblib
import os
import sys
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso

sys.path.insert(0, os.path.dirname(__file__))

# ─────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🏠 House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.6rem; font-weight: 800;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center; color: #888;
        margin-bottom: 2rem; font-size: 1rem;
    }
    .kpi-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 14px; padding: 1.2rem 1rem;
        text-align: center; color: white;
        box-shadow: 0 6px 20px rgba(102,126,234,0.3);
    }
    .kpi-value { font-size: 1.8rem; font-weight: 800; }
    .kpi-label { font-size: 0.8rem; opacity: 0.9; margin-top: 4px; }
    .price-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        border-radius: 16px; padding: 2rem; text-align: center;
        color: white; box-shadow: 0 8px 25px rgba(17,153,142,0.35);
    }
    .price-value { font-size: 3rem; font-weight: 900; }
    .price-label { font-size: 1rem; opacity: 0.9; }
    .feature-tag {
        display: inline-block; background: #f0f4ff; color: #667eea;
        border-radius: 8px; padding: 3px 10px; margin: 3px;
        font-size: 0.78rem; font-weight: 600;
    }
    div[data-testid="stSidebar"] { background: #f5f7ff; }
    .stTabs [data-baseweb="tab"] { font-weight: 600; border-radius: 8px 8px 0 0; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
@st.cache_data
def load_or_generate():
    path = 'data/house_prices.csv'
    if os.path.exists(path):
        return pd.read_csv(path)
    from data.generate_data import generate_house_dataset
    os.makedirs('data', exist_ok=True)
    df = generate_house_dataset(1200)
    df.to_csv(path, index=False)
    return df

@st.cache_resource
def run_pipeline(df):
    from preprocessing import HousePreprocessor
    from models.house_models import HouseModels

    prep = HousePreprocessor()
    df2 = df.copy()
    df2 = prep.handle_missing_values(df2)
    df2 = prep.feature_engineering(df2)

    drop_cols = ['house_id', 'price', 'price_per_sqft', 'year_built']
    X_raw = df2.drop(columns=[c for c in drop_cols if c in df2.columns])
    y = df2['price']

    X_raw = prep.encode_categorical(X_raw, fit=True)
    X_raw = X_raw.select_dtypes(include=[np.number])
    feature_names = X_raw.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X_raw, y, test_size=0.2, random_state=42)
    X_train_s, X_test_s = prep.scale_features(X_train.values, X_test.values)

    house_models = HouseModels()
    house_models.tune_regularization(X_train_s, y_train)
    house_models.train_all(X_train_s, y_train)

    results = {}
    for name, model in house_models.trained_models.items():
        y_pred = model.predict(X_test_s)
        results[name] = {
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
            'mape': np.mean(np.abs((y_test.values - y_pred) / y_test.values)) * 100,
            'y_pred': y_pred,
            'y_test': y_test.values,
        }

    return prep, house_models, results, feature_names, X_test_s, y_test

def fmt_price(v):
    return f"${v:,.0f}"

# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/home.png", width=70)
    st.title("⚙️ Controls")
    st.markdown("---")

    st.subheader("📂 Data Source")
    data_opt = st.radio("Dataset:", ["Use Generated Dataset", "Upload CSV"])
    uploaded = None
    if data_opt == "Upload CSV":
        uploaded = st.file_uploader("Upload house_prices.csv", type=["csv"])

    st.markdown("---")
    st.subheader("🤖 Model")
    sel_model = st.selectbox("Select model:", [
        "Linear Regression", "Ridge Regression", "Lasso Regression"
    ])

    st.markdown("---")
    st.subheader("🎨 Chart Theme")
    cmap_theme = st.selectbox("Color map:", ["coolwarm", "Blues", "viridis", "RdYlGn"])

    st.markdown("---")
    st.markdown("**🏠 House Price Prediction**")
    st.markdown("Linear · Ridge · Lasso")

# ─────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🏠 House Price Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Feature Engineering · Linear · Ridge · Lasso Regression · RMSE · MAE · R²</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────────────────────
if uploaded:
    df_raw = pd.read_csv(uploaded)
    st.success(f"✅ Uploaded: {df_raw.shape[0]:,} rows")
else:
    df_raw = load_or_generate()

# ─────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Data Overview", "🔬 EDA", "⚙️ Feature Engineering",
    "🤖 Model Results", "📈 Visualizations", "🏠 Predict Price"
])

# ══════════════════════════════════════════════════════════════
# TAB 1 — Data Overview
# ══════════════════════════════════════════════════════════════
with tab1:
    st.header("📊 Dataset Overview")

    c1, c2, c3, c4, c5 = st.columns(5)
    kpis = [
        (f"{df_raw.shape[0]:,}", "Total Houses"),
        (f"{df_raw.shape[1]}", "Raw Features"),
        (fmt_price(df_raw['price'].mean()), "Avg Price"),
        (fmt_price(df_raw['price'].median()), "Median Price"),
        (f"{df_raw.isnull().sum().sum()}", "Missing Values"),
    ]
    for col, (val, lbl) in zip([c1, c2, c3, c4, c5], kpis):
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{val}</div>
            <div class="kpi-label">{lbl}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns([3, 1])
    with col_l:
        st.subheader("Raw Data Preview")
        st.dataframe(df_raw.head(25), use_container_width=True)
    with col_r:
        st.subheader("Column Info")
        info_df = pd.DataFrame({
            'Type': df_raw.dtypes,
            'Non-Null': df_raw.notnull().sum(),
            'Unique': df_raw.nunique()
        })
        st.dataframe(info_df, use_container_width=True)

    st.subheader("📋 Statistical Summary")
    st.dataframe(df_raw.describe().round(2), use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 2 — EDA
# ══════════════════════════════════════════════════════════════
with tab2:
    st.header("🔬 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Price Distribution")
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
        axes[0].hist(df_raw['price'], bins=40, color='steelblue', edgecolor='white')
        axes[0].set_title('Raw Price')
        axes[0].set_xlabel('Price ($)')
        axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1e6:.1f}M'))
        axes[1].hist(np.log1p(df_raw['price']), bins=40, color='darkorange', edgecolor='white')
        axes[1].set_title('Log(Price)')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with col2:
        st.subheader("Median Price by Location")
        loc_p = df_raw.groupby('location')['price'].median().sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(8, 3.5))
        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(loc_p)))
        ax.barh(loc_p.index, loc_p.values, color=colors)
        ax.set_xlabel('Median Price ($)')
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1e6:.1f}M'))
        ax.set_title('Median Price by Location')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Area vs Price")
        fig, ax = plt.subplots(figsize=(7, 4))
        sc = ax.scatter(df_raw['area_sqft'], df_raw['price'],
                        c=df_raw['bedrooms'], cmap='Blues', alpha=0.4, s=18)
        plt.colorbar(sc, ax=ax, label='Bedrooms')
        ax.set_xlabel('Area (sqft)')
        ax.set_ylabel('Price ($)')
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1e6:.1f}M'))
        ax.set_title('Area vs Price (colored by bedrooms)')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with col4:
        st.subheader("Price by Property Type")
        fig, ax = plt.subplots(figsize=(7, 4))
        df_raw.boxplot(column='price', by='property_type', ax=ax,
                       patch_artist=True,
                       boxprops=dict(facecolor='#667eea', alpha=0.6))
        ax.set_title('Price by Property Type')
        ax.set_xlabel('')
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1e6:.1f}M'))
        plt.suptitle('')
        plt.xticks(rotation=20, ha='right')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.subheader("📊 Correlation Heatmap (Numeric Features)")
    num_df = df_raw.select_dtypes(include=[np.number]).drop(columns=['house_id'], errors='ignore')
    fig, ax = plt.subplots(figsize=(13, 8))
    mask = np.triu(np.ones_like(num_df.corr(), dtype=bool))
    sns.heatmap(num_df.corr(), mask=mask, annot=True, fmt='.2f',
                cmap=cmap_theme, ax=ax, linewidths=0.5)
    ax.set_title('Feature Correlation Heatmap', fontsize=13, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # Price by condition
    st.subheader("Price Distribution by Condition")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    conditions = df_raw['condition'].unique()
    colors = ['#667eea', '#4facfe', '#f5576c', '#f093fb']
    for cond, color in zip(conditions, colors):
        subset = df_raw[df_raw['condition'] == cond]['price']
        ax.hist(subset, bins=30, alpha=0.6, label=cond, color=color)
    ax.set_xlabel('Price ($)')
    ax.set_title('Price Distribution by Condition')
    ax.legend()
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1e6:.1f}M'))
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════
# TAB 3 — Feature Engineering
# ══════════════════════════════════════════════════════════════
with tab3:
    st.header("⚙️ Feature Engineering")
    st.markdown("The following engineered features are added to improve model accuracy:")

    features_info = {
        "price_per_sqft": "Price ÷ Area — measures value density (used for EDA only)",
        "age_group": "Property age bucketed: New (0-10), Modern (11-25), Old (26-50), Vintage (51+)",
        "total_rooms": "Bedrooms + Bathrooms — combined room count",
        "bed_bath_ratio": "Bedrooms ÷ Bathrooms — balance indicator",
        "area_per_room": "Area ÷ Total Rooms — spaciousness score",
        "amenity_score": "Sum of nearby_schools + nearby_hospitals + green_area_nearby",
        "log_area": "log(1 + area_sqft) — reduces right-skew in area distribution",
        "distance_category": "Distance grouped: Close (<5km), Medium (5-15km), Far (>15km)",
        "safety_score": "10 − crime_rate — inverted crime index (higher = safer)",
    }

    col1, col2 = st.columns(2)
    items = list(features_info.items())
    for i, (feat, desc) in enumerate(items):
        col = col1 if i % 2 == 0 else col2
        with col:
            st.markdown(f"""
            <div style="background:#f5f7ff; border-left:4px solid #667eea;
                        border-radius:8px; padding:12px 16px; margin-bottom:10px;">
                <b style="color:#667eea;">🔧 {feat}</b><br>
                <span style="color:#555; font-size:0.9rem;">{desc}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📊 Engineered Feature Preview")
    from preprocessing import HousePreprocessor
    prep_preview = HousePreprocessor()
    df_eng = df_raw.copy()
    df_eng = prep_preview.handle_missing_values(df_eng)
    df_eng = prep_preview.feature_engineering(df_eng)

    show_cols = ['area_sqft', 'log_area', 'property_age', 'age_group',
                 'total_rooms', 'bed_bath_ratio', 'amenity_score',
                 'distance_category', 'safety_score', 'price']
    show_cols = [c for c in show_cols if c in df_eng.columns]
    st.dataframe(df_eng[show_cols].head(20), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Age Group vs Median Price")
        if 'age_group' in df_eng.columns:
            ag_p = df_eng.groupby('age_group')['price'].median().reset_index()
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.bar(ag_p['age_group'], ag_p['price'], color=['#667eea','#764ba2','#f5576c','#4facfe'])
            ax.set_ylabel('Median Price ($)')
            ax.set_title('Median Price by Age Group')
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1e6:.1f}M'))
            plt.xticks(rotation=20, ha='right')
            plt.tight_layout()
            st.pyplot(fig); plt.close()

    with col_b:
        st.subheader("Amenity Score vs Price")
        if 'amenity_score' in df_eng.columns:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            am_p = df_eng.groupby('amenity_score')['price'].median()
            ax.bar(am_p.index, am_p.values, color='steelblue')
            ax.set_xlabel('Amenity Score')
            ax.set_ylabel('Median Price ($)')
            ax.set_title('Median Price by Amenity Score')
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1e6:.1f}M'))
            plt.tight_layout()
            st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════
# TAB 4 — Model Results
# ══════════════════════════════════════════════════════════════
with tab4:
    st.header("🤖 Model Training & Evaluation")

    with st.spinner("⚙️ Training Linear, Ridge & Lasso models..."):
        try:
            prep, house_models, results, feature_names, X_test_s, y_test = run_pipeline(df_raw)
            trained_ok = True
        except Exception as e:
            st.error(f"❌ Training failed: {e}")
            import traceback; st.code(traceback.format_exc())
            trained_ok = False

    if trained_ok:
        st.success("✅ All 3 models trained successfully!")

        # Comparison table
        st.subheader("📊 Performance Comparison")
        rows = []
        for name, r in results.items():
            rows.append({
                'Model': name,
                'RMSE ($)': f"{r['rmse']:,.0f}",
                'MAE ($)': f"{r['mae']:,.0f}",
                'R² Score': f"{r['r2']:.4f}",
                'MAPE (%)': f"{r['mape']:.2f}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Metrics for selected model
        st.subheader(f"🎯 {sel_model} — Detailed Metrics")
        r = results[sel_model]
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("RMSE", fmt_price(r['rmse']))
        mc2.metric("MAE", fmt_price(r['mae']))
        mc3.metric("R² Score", f"{r['r2']:.4f}")
        mc4.metric("MAPE", f"{r['mape']:.2f}%")

        # Tuned alphas
        if hasattr(house_models.trained_models.get('Ridge Regression', None), 'alpha'):
            ridge_alpha = house_models.trained_models['Ridge Regression'].alpha
            lasso_alpha = house_models.trained_models['Lasso Regression'].alpha
            st.info(f"⚙️ Tuned hyperparameters — Ridge α: **{ridge_alpha}** | Lasso α: **{lasso_alpha}**")

# ══════════════════════════════════════════════════════════════
# TAB 5 — Visualizations
# ══════════════════════════════════════════════════════════════
with tab5:
    st.header("📈 Model Visualizations")

    if not trained_ok:
        st.info("Go to 'Model Results' tab first.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader(f"Actual vs Predicted — {sel_model}")
            r = results[sel_model]
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(r['y_test'], r['y_pred'], alpha=0.35, color='steelblue', s=18)
            mn = min(r['y_test'].min(), r['y_pred'].min())
            mx = max(r['y_test'].max(), r['y_pred'].max())
            ax.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Perfect Fit')
            ax.set_xlabel('Actual Price ($)')
            ax.set_ylabel('Predicted Price ($)')
            ax.set_title(f'Actual vs Predicted — {sel_model}')
            ax.legend(); ax.grid(alpha=0.3)
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1e6:.1f}M'))
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1e6:.1f}M'))
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        with col2:
            st.subheader(f"Residual Plot — {sel_model}")
            residuals = r['y_test'] - r['y_pred']
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(r['y_pred'], residuals, alpha=0.35, color='darkorange', s=18)
            ax.axhline(0, color='red', lw=2, linestyle='--')
            ax.set_xlabel('Predicted Price ($)')
            ax.set_ylabel('Residual ($)')
            ax.set_title(f'Residuals — {sel_model}')
            ax.grid(alpha=0.3)
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1e6:.1f}M'))
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1e3:.0f}K'))
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        col3, col4 = st.columns(2)

        with col3:
            st.subheader("Metric Comparison — All Models")
            names = list(results.keys())
            x = np.arange(3)
            width = 0.25
            r2s = [results[n]['r2'] for n in names]
            rmses_norm = [results[n]['rmse']/max(results[n]['rmse'] for n in names) for n in names]
            maes_norm = [results[n]['mae']/max(results[n]['mae'] for n in names) for n in names]

            fig, axes = plt.subplots(1, 3, figsize=(9, 3.5))
            colors = ['#667eea','#f5576c','#4facfe']
            for ax_i, (metric, vals, lbl) in enumerate(zip(
                axes,
                [[results[n]['r2'] for n in names],
                 [results[n]['rmse'] for n in names],
                 [results[n]['mae'] for n in names]],
                ['R² Score', 'RMSE ($)', 'MAE ($)']
            )):
                ax_i.bar(names, vals, color=colors)
                ax_i.set_title(lbl, fontsize=9, fontweight='bold')
                plt.setp(ax_i.get_xticklabels(), rotation=15, ha='right', fontsize=7)
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        with col4:
            st.subheader("Residual Distribution — All Models")
            fig, ax = plt.subplots(figsize=(7, 3.5))
            colors = ['#667eea', '#f5576c', '#4facfe']
            for (name, r), color in zip(results.items(), colors):
                residuals = r['y_test'] - r['y_pred']
                ax.hist(residuals, bins=35, alpha=0.5, label=name, color=color)
            ax.axvline(0, color='black', lw=2, linestyle='--')
            ax.set_xlabel('Residual ($)')
            ax.set_title('Residual Distribution')
            ax.legend(fontsize=8)
            plt.tight_layout()
            st.pyplot(fig); plt.close()

        # Coefficient analysis
        st.subheader("🔍 Coefficient Analysis — Top 15 Features")
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        model_names = ['Linear Regression', 'Ridge Regression', 'Lasso Regression']
        bar_colors = ['steelblue', 'darkorange', 'green']
        for ax, name, color in zip(axes, model_names, bar_colors):
            if name not in house_models.trained_models:
                continue
            coef = house_models.trained_models[name].coef_
            top_n = 15
            idx = np.argsort(np.abs(coef))[-top_n:]
            ax.barh([feature_names[i] for i in idx], coef[idx], color=color, alpha=0.8)
            ax.axvline(0, color='black', lw=0.8)
            ax.set_title(name, fontweight='bold', fontsize=9)
            ax.tick_params(axis='y', labelsize=7)
        plt.suptitle('Top Coefficients per Model', fontweight='bold', fontsize=12)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════
# TAB 6 — Predict Price
# ══════════════════════════════════════════════════════════════
with tab6:
    st.header("🏠 Predict House Price")
    st.markdown("Fill in the property details to get an instant price estimate.")

    if not trained_ok:
        st.warning("⚠️ Please go to 'Model Results' tab first to train the models.")
    else:
        with st.form("predict_form"):
            st.subheader("📐 Property Details")
            c1, c2, c3 = st.columns(3)
            with c1:
                area = st.number_input("Area (sqft)", min_value=300, max_value=6000, value=1500, step=50)
                bedrooms = st.slider("Bedrooms", 1, 6, 3)
                bathrooms = st.slider("Bathrooms", 1, 6, 2)
            with c2:
                floors = st.slider("Floors", 1, 3, 1)
                year_built = st.slider("Year Built", 1970, 2023, 2005)
                property_type = st.selectbox("Property Type", ['Apartment','Villa','Townhouse','Condo','Bungalow'])
            with c3:
                condition = st.selectbox("Condition", ['Excellent','Good','Fair','Poor'])
                garage = st.selectbox("Garage", ['Yes','No'])
                furnishing = st.selectbox("Furnishing", ['Furnished','Semi-Furnished','Unfurnished'])

            st.subheader("📍 Location & Surroundings")
            c4, c5, c6 = st.columns(3)
            with c4:
                location = st.selectbox("Location", ['Downtown','Suburbs','Rural','Waterfront','City Center','Uptown'])
                distance = st.slider("Distance to Center (km)", 0.5, 30.0, 10.0, step=0.5)
            with c5:
                nearby_schools = st.slider("Nearby Schools", 0, 5, 2)
                nearby_hospitals = st.slider("Nearby Hospitals", 0, 3, 1)
            with c6:
                crime_rate = st.slider("Crime Rate (1-10)", 1.0, 10.0, 4.0, step=0.5)
                green_area = st.selectbox("Green Area Nearby", [1, 0], format_func=lambda x: "Yes" if x else "No")

            submitted = st.form_submit_button("🏠 Estimate Price", use_container_width=True)

        if submitted:
            property_age = 2024 - year_built

            # Build input row
            raw_input = pd.DataFrame([{
                'area_sqft': area,
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'floors': floors,
                'year_built': year_built,
                'property_age': property_age,
                'location': location,
                'property_type': property_type,
                'condition': condition,
                'garage': garage,
                'furnishing_status': furnishing,
                'distance_to_center_km': distance,
                'nearby_schools': nearby_schools,
                'nearby_hospitals': nearby_hospitals,
                'crime_rate': crime_rate,
                'green_area_nearby': green_area,
            }])

            # Feature engineering
            raw_input = prep.feature_engineering(raw_input)

            # Drop non-feature cols
            drop_cols = ['house_id', 'price', 'price_per_sqft', 'year_built']
            for c in drop_cols:
                if c in raw_input.columns:
                    raw_input = raw_input.drop(columns=[c])

            # Encode
            cat_cols = raw_input.select_dtypes(include=['object']).columns.tolist()
            if cat_cols:
                try:
                    encoded = prep.ohe.transform(raw_input[cat_cols])
                    ohe_cols = prep.ohe.get_feature_names_out(cat_cols)
                    enc_df = pd.DataFrame(encoded, columns=ohe_cols)
                    raw_input = raw_input.drop(columns=cat_cols)
                    raw_input = pd.concat([raw_input.reset_index(drop=True), enc_df], axis=1)
                except:
                    pass

            raw_input = raw_input.select_dtypes(include=[np.number])

            # Align with training features
            for feat in feature_names:
                if feat not in raw_input.columns:
                    raw_input[feat] = 0
            raw_input = raw_input[feature_names]

            raw_input_s = prep.scaler.transform(raw_input.values)

            # Predict with all models
            all_preds = {}
            for name, model in house_models.trained_models.items():
                all_preds[name] = model.predict(raw_input_s)[0]

            main_pred = all_preds[sel_model]

            st.markdown("<br>", unsafe_allow_html=True)
            col_r1, col_r2, col_r3 = st.columns([1, 2, 1])
            with col_r2:
                st.markdown(f"""
                <div class="price-box">
                    <div class="price-label">Estimated House Price ({sel_model})</div>
                    <div class="price-value">{fmt_price(main_pred)}</div>
                    <div class="price-label" style="margin-top:8px;">
                        Price per sqft: {fmt_price(main_pred/area)}
                    </div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("📊 Predictions by All Models")
            pred_cols = st.columns(3)
            for col, (name, pred) in zip(pred_cols, all_preds.items()):
                col.metric(name, fmt_price(pred))

            # Price range bar
            st.subheader("💰 Estimated Price Range")
            low = main_pred * 0.90
            high = main_pred * 1.10
            fig, ax = plt.subplots(figsize=(8, 1.8))
            ax.barh(['Estimated'], [high - low], left=[low], color='#4facfe', height=0.4)
            ax.scatter([main_pred], [0], color='#667eea', s=200, zorder=5, label=f"Estimate: {fmt_price(main_pred)}")
            ax.set_xlabel('Price ($)')
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'${x/1e6:.2f}M'))
            ax.set_title(f'Price Range: {fmt_price(low)} – {fmt_price(high)} (±10%)', fontweight='bold')
            ax.legend(loc='upper right')
            plt.tight_layout()
            st.pyplot(fig); plt.close()

# ─────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#aaa; font-size:0.85rem;'>"
    "🏠 House Price Prediction App · Linear · Ridge · Lasso · Built with Streamlit"
    "</div>",
    unsafe_allow_html=True
)
