"""
Model Training Module
Linear Regression, Ridge Regression, Lasso Regression
Metrics: RMSE, MAE, R²
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class HouseModels:
    def __init__(self, results_dir='results', models_dir='models'):
        self.results_dir = results_dir
        self.models_dir = models_dir
        os.makedirs(results_dir, exist_ok=True)
        os.makedirs(models_dir, exist_ok=True)

        self.models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=10.0),
            'Lasso Regression': Lasso(alpha=100.0, max_iter=10000),
        }
        self.trained_models = {}
        self.results = {}

    # ─────────────────────────────────────────────
    # Train
    # ─────────────────────────────────────────────
    def train_all(self, X_train, y_train):
        for name, model in self.models.items():
            print(f"\n🔧 Training {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            fname = name.replace(' ', '_')
            joblib.dump(model, f'{self.models_dir}/{fname}.pkl')
            print(f"   ✅ Saved → {self.models_dir}/{fname}.pkl")
        return self.trained_models

    # ─────────────────────────────────────────────
    # Tune Ridge & Lasso with GridSearch
    # ─────────────────────────────────────────────
    def tune_regularization(self, X_train, y_train):
        print("\n🔍 Tuning Ridge & Lasso (GridSearchCV)...")
        results = {}

        for name, ModelClass, param_grid in [
            ('Ridge Regression', Ridge, {'alpha': [0.1, 1, 10, 50, 100, 500]}),
            ('Lasso Regression', Lasso, {'alpha': [0.1, 1, 10, 50, 100, 500]}),
        ]:
            gs = GridSearchCV(ModelClass(max_iter=10000), param_grid, cv=5,
                              scoring='neg_root_mean_squared_error', n_jobs=-1)
            gs.fit(X_train, y_train)
            best_alpha = gs.best_params_['alpha']
            results[name] = best_alpha
            self.models[name] = gs.best_estimator_
            print(f"   {name}: best alpha = {best_alpha}")

        return results

    # ─────────────────────────────────────────────
    # Evaluate
    # ─────────────────────────────────────────────
    def evaluate_all(self, X_test, y_test, feature_names=None):
        summary_rows = []

        for name, model in self.trained_models.items():
            y_pred = model.predict(X_test)

            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

            self.results[name] = {
                'rmse': rmse, 'mae': mae, 'r2': r2, 'mape': mape,
                'y_pred': y_pred, 'y_test': np.array(y_test)
            }

            print(f"\n📊 {name}:")
            print(f"   RMSE : ${rmse:,.0f}")
            print(f"   MAE  : ${mae:,.0f}")
            print(f"   R²   : {r2:.4f}")
            print(f"   MAPE : {mape:.2f}%")

            summary_rows.append({
                'Model': name, 'RMSE ($)': f"{rmse:,.0f}",
                'MAE ($)': f"{mae:,.0f}", 'R²': f"{r2:.4f}", 'MAPE (%)': f"{mape:.2f}"
            })

            self._plot_actual_vs_predicted(y_test, y_pred, name)
            self._plot_residuals(y_test, y_pred, name)

        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(f'{self.results_dir}/model_comparison.csv', index=False)
        self._plot_metric_comparison()
        self._plot_coefficient_analysis(feature_names)
        print(f"\n✅ Summary → {self.results_dir}/model_comparison.csv")
        return summary_df

    # ─────────────────────────────────────────────
    # Cross Validation
    # ─────────────────────────────────────────────
    def cross_validate_all(self, X, y, cv=5):
        print(f"\n📌 Cross-Validation ({cv}-Fold):")
        for name, model in self.models.items():
            scores = cross_val_score(model, X, y, cv=cv, scoring='r2')
            rmse_scores = np.sqrt(-cross_val_score(model, X, y, cv=cv,
                                                    scoring='neg_mean_squared_error'))
            print(f"   {name}: R² = {scores.mean():.4f} ± {scores.std():.4f} | "
                  f"RMSE = ${rmse_scores.mean():,.0f} ± ${rmse_scores.std():,.0f}")

    # ─────────────────────────────────────────────
    # Plots
    # ─────────────────────────────────────────────
    def _plot_actual_vs_predicted(self, y_test, y_pred, name):
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(y_test, y_pred, alpha=0.4, color='steelblue', s=20)
        mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
        ax.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Perfect Prediction')
        ax.set_xlabel('Actual Price ($)')
        ax.set_ylabel('Predicted Price ($)')
        ax.set_title(f'Actual vs Predicted — {name}')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fname = name.replace(' ', '_').lower()
        plt.savefig(f'{self.results_dir}/actual_vs_predicted_{fname}.png', dpi=100)
        plt.close()

    def _plot_residuals(self, y_test, y_pred, name):
        residuals = y_test - y_pred
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].scatter(y_pred, residuals, alpha=0.4, color='darkorange', s=15)
        axes[0].axhline(0, color='red', lw=2, linestyle='--')
        axes[0].set_xlabel('Predicted Price ($)')
        axes[0].set_ylabel('Residual ($)')
        axes[0].set_title(f'Residual Plot — {name}')
        axes[0].grid(alpha=0.3)

        axes[1].hist(residuals, bins=40, color='steelblue', edgecolor='white')
        axes[1].axvline(0, color='red', lw=2, linestyle='--')
        axes[1].set_xlabel('Residual ($)')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title(f'Residual Distribution — {name}')

        plt.tight_layout()
        fname = name.replace(' ', '_').lower()
        plt.savefig(f'{self.results_dir}/residuals_{fname}.png', dpi=100)
        plt.close()

    def _plot_metric_comparison(self):
        if len(self.results) == 0:
            return

        names = list(self.results.keys())
        rmse_vals = [self.results[n]['rmse'] for n in names]
        mae_vals  = [self.results[n]['mae']  for n in names]
        r2_vals   = [self.results[n]['r2']   for n in names]

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        colors = ['#667eea', '#f5576c', '#4facfe']

        axes[0].bar(names, rmse_vals, color=colors)
        axes[0].set_title('RMSE (lower = better)')
        axes[0].set_ylabel('RMSE ($)')
        plt.setp(axes[0].get_xticklabels(), rotation=15, ha='right')

        axes[1].bar(names, mae_vals, color=colors)
        axes[1].set_title('MAE (lower = better)')
        axes[1].set_ylabel('MAE ($)')
        plt.setp(axes[1].get_xticklabels(), rotation=15, ha='right')

        axes[2].bar(names, r2_vals, color=colors)
        axes[2].set_title('R² Score (higher = better)')
        axes[2].set_ylabel('R²')
        axes[2].set_ylim(0, 1.1)
        plt.setp(axes[2].get_xticklabels(), rotation=15, ha='right')

        plt.suptitle('Model Performance Comparison', fontweight='bold', fontsize=13)
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/model_comparison.png', dpi=100)
        plt.close()
        print("✅ Model comparison chart saved.")

    def _plot_coefficient_analysis(self, feature_names):
        if feature_names is None:
            return

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        model_names = ['Linear Regression', 'Ridge Regression', 'Lasso Regression']
        colors = ['steelblue', 'darkorange', 'green']

        for ax, name, color in zip(axes, model_names, colors):
            if name not in self.trained_models:
                continue
            coef = self.trained_models[name].coef_
            top_n = 15
            idx = np.argsort(np.abs(coef))[-top_n:]
            ax.barh([feature_names[i] for i in idx], coef[idx], color=color, alpha=0.8)
            ax.axvline(0, color='black', lw=0.8)
            ax.set_title(f'{name}\nTop {top_n} Coefficients', fontweight='bold')
            ax.set_xlabel('Coefficient Value')

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/coefficient_analysis.png', dpi=100)
        plt.close()
        print("✅ Coefficient analysis chart saved.")
