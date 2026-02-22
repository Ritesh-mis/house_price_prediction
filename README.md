# 🏠 House Price Prediction with Feature Engineering

A complete ML pipeline to estimate house prices using **Linear**, **Ridge**, and **Lasso** Regression with rich feature engineering.

---

## 📁 Project Structure

```
house_price_prediction/
│
├── data/
│   ├── generate_data.py        # Synthetic 1200-house dataset generator
│   └── house_prices.csv        # Generated dataset (after running main.py)
│
├── models/
│   ├── house_models.py         # LR, Ridge, Lasso training & evaluation
│   ├── Linear_Regression.pkl   # Saved model
│   ├── Ridge_Regression.pkl    # Saved model
│   └── Lasso_Regression.pkl    # Saved model
│
├── results/                    # Auto-generated plots & CSVs
│   ├── price_distribution.png
│   ├── correlation_heatmap.png
│   ├── price_by_location.png
│   ├── area_vs_price.png
│   ├── actual_vs_predicted_*.png
│   ├── residuals_*.png
│   ├── coefficient_analysis.png
│   └── model_comparison.csv
│
├── preprocessing.py            # Full preprocessing & feature engineering
├── main.py                     # 🚀 Run the full pipeline
├── app.py                      # 🌐 Streamlit web app
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt

# Run full pipeline
python main.py

# Launch web app
streamlit run app.py
```

---

## 🔬 Pipeline Steps

| Step | Description |
|------|-------------|
| 1 | Generate 1200-row synthetic housing dataset |
| 2 | Handle missing values (median imputation) |
| 3 | Feature engineering (9 new features) |
| 4 | One-hot encoding for categorical variables |
| 5 | StandardScaler normalization |
| 6 | GridSearchCV to tune Ridge & Lasso alpha |
| 7 | Train Linear, Ridge, Lasso models |
| 8 | 5-Fold Cross-Validation |
| 9 | Evaluate: RMSE, MAE, R², MAPE |

---

## ⚙️ Engineered Features

| Feature | Description |
|---------|-------------|
| `age_group` | New / Modern / Old / Vintage based on property_age |
| `total_rooms` | bedrooms + bathrooms |
| `bed_bath_ratio` | bedrooms ÷ bathrooms |
| `area_per_room` | area ÷ total_rooms |
| `amenity_score` | schools + hospitals + green_area |
| `log_area` | log(1 + area_sqft) to reduce skewness |
| `distance_category` | Close / Medium / Far from center |
| `safety_score` | 10 − crime_rate |
| `price_per_sqft` | price ÷ area (EDA only) |

---

## 📊 Dataset Features

| Category | Features |
|----------|----------|
| Size | area_sqft, bedrooms, bathrooms, floors |
| Age | year_built, property_age |
| Location | location, distance_to_center_km |
| Type | property_type, condition, garage, furnishing_status |
| Surroundings | nearby_schools, nearby_hospitals, crime_rate, green_area_nearby |
| **Target** | **price ($)** |

---

## 📈 Evaluation Metrics

- **RMSE** — Root Mean Squared Error (penalizes large errors)
- **MAE** — Mean Absolute Error (average absolute difference)
- **R²** — Coefficient of Determination (variance explained)
- **MAPE** — Mean Absolute Percentage Error

---

## 🌐 Web App Tabs

1. **📊 Data Overview** — KPIs, raw data, statistics
2. **🔬 EDA** — Price distribution, heatmap, scatter plots
3. **⚙️ Feature Engineering** — Explains all new features with previews
4. **🤖 Model Results** — Trains all models, shows comparison table
5. **📈 Visualizations** — Actual vs Predicted, residuals, coefficients
6. **🏠 Predict Price** — Interactive form → instant estimate with range
