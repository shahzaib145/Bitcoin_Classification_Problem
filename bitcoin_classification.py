"""
=============================================================================
CSC-44112 | Advanced Applications of AI and ML
Assessment Part 2: Technical Data Science Report
Dataset: Bitcoin Block-Level Transaction Data
=============================================================================
Code is structured to mirror the report sections exactly:
  Section 3  — Exploratory Data Analysis (EDA)
  Section 4  — Methodology (Preprocessing, Model Building, Tuning)
  Section 5  — Results and Evaluation
=============================================================================
"""

# ── Core imports ──────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold,
    RandomizedSearchCV, learning_curve
)
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score, roc_curve, mean_squared_error,
    classification_report
)
from sklearn.ensemble import (
    IsolationForest, RandomForestClassifier, AdaBoostClassifier
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# Consistent figure style throughout
sns.set_theme(style="whitegrid", palette="muted")
RANDOM_STATE = 42


# =============================================================================
# SECTION 3 — EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================

print("=" * 70)
print("SECTION 3 — EXPLORATORY DATA ANALYSIS")
print("=" * 70)

# ── 3.1  Load dataset ─────────────────────────────────────────────────────────
dat = pd.read_csv('dataset.csv')

print("\n[3.1] Dataset shape:", dat.shape)
print("\nFirst 5 rows:")
print(dat.head())

# ── 3.2  Descriptive statistics ───────────────────────────────────────────────
print("\n[3.2] Descriptive Statistics:")
print(dat.describe().T.to_string())

# ── 3.3  Missing value analysis ───────────────────────────────────────────────
print("\n[3.3] Missing Values per Column:")
missing = dat.isnull().sum()
missing_pct = (missing / len(dat) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
print(missing_df[missing_df['Missing Count'] > 0]
      if missing_df['Missing Count'].sum() > 0 else "No missing values found.")

# Fill remaining NaNs with column median (robust to skew)
dat = dat.fillna(dat.median(numeric_only=True))

# ── 3.4  Datetime feature engineering ────────────────────────────────────────
# Timestamp is in milliseconds → convert to datetime for temporal features
dat['date_time'] = pd.to_datetime(dat['timestamp'], unit='ms', errors='coerce')
dat.dropna(subset=['date_time'], inplace=True)
dat['year']  = dat['date_time'].dt.year
dat['month'] = dat['date_time'].dt.month
dat['hour']  = dat['date_time'].dt.hour

# ── 3.5  Outlier detection and removal (IsolationForest) ──────────────────────
# Using 1% contamination assumption; IsolationForest is unsupervised and
# non-parametric — suitable for high-dimensional, skewed financial data.
numeric_cols = dat.select_dtypes(include=[np.number]).drop(
    columns=['timestamp'], errors='ignore').columns
iso = IsolationForest(contamination=0.01, random_state=RANDOM_STATE)
outlier_flags = iso.fit_predict(dat[numeric_cols])
before = len(dat)
dat = dat[outlier_flags == 1].copy()
print(f"\n[3.5] Outlier removal: {before - len(dat)} rows removed "
      f"({(before - len(dat))/before*100:.2f}%). Remaining rows: {len(dat)}")

# ── 3.6  Target variable creation ─────────────────────────────────────────────
# Binarise total_fees at its median: blocks with fees above median → High (1),
# at or below → Low (0). Median split ensures a balanced binary classification.
goal_var = 'total_fees'
threshold = dat[goal_var].median()
dat['target_class'] = np.where(dat[goal_var] > threshold, 1, 0)
print(f"\n[3.6] Target binarisation threshold (median total_fees): {threshold:.4f}")
print("Class distribution:")
print(dat['target_class'].value_counts().rename({0: 'Low Fees (0)', 1: 'High Fees (1)'}))

# ── 3.7  EDA Visualisations ───────────────────────────────────────────────────

# 3.7.1  Target class balance
fig, ax = plt.subplots(figsize=(6, 4))
dat['target_class'].value_counts().plot(kind='bar', ax=ax, color=['steelblue', 'coral'],
                                         edgecolor='black')
ax.set_title('Target Class Distribution (0 = Low Fees, 1 = High Fees)')
ax.set_xlabel('Class'); ax.set_ylabel('Count')
ax.set_xticklabels(['Low (0)', 'High (1)'], rotation=0)
plt.tight_layout(); plt.savefig('plot_class_balance.png', dpi=150); plt.show()

# 3.7.2  Feature distributions (histograms)
feature_cols_plot = ['size', 'tx_count', 'difficulty', 'median_fee_rate',
                     'avg_fee_rate', 'input_count', 'output_count', 'output_amount']
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, col in zip(axes.flatten(), feature_cols_plot):
    if col in dat.columns:
        dat[col].clip(upper=dat[col].quantile(0.99)).plot(
            kind='hist', bins=40, ax=ax, color='steelblue', edgecolor='white', alpha=0.8)
        ax.set_title(col); ax.set_xlabel('Value'); ax.set_ylabel('Frequency')
plt.suptitle('Feature Distributions (clipped at 99th percentile)', fontsize=14, fontweight='bold')
plt.tight_layout(); plt.savefig('plot_feature_distributions.png', dpi=150); plt.show()

# 3.7.3  Box plots by class (show how features differ between classes)
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
plot_df = dat[feature_cols_plot + ['target_class']].copy()
for col in feature_cols_plot:
    plot_df[col] = plot_df[col].clip(upper=plot_df[col].quantile(0.99))
for ax, col in zip(axes.flatten(), feature_cols_plot):
    if col in dat.columns:
        data0 = plot_df[plot_df['target_class'] == 0][col]
        data1 = plot_df[plot_df['target_class'] == 1][col]
        bp = ax.boxplot([data0, data1], labels=['Low(0)', 'High(1)'], patch_artist=True)
        bp['boxes'][0].set_facecolor('steelblue')
        bp['boxes'][1].set_facecolor('coral')
        for med in bp['medians']:
            med.set_color('black'); med.set_linewidth(2)
        ax.set_title(col); ax.set_xlabel('Class')
plt.suptitle('Feature Distribution by Target Class', fontsize=14, fontweight='bold')
plt.tight_layout(); plt.savefig('plot_boxplots_by_class.png', dpi=150); plt.show()

# 3.7.4  Correlation heatmap
corr_cols = [c for c in feature_cols_plot if c in dat.columns] + ['target_class']
corr_matrix = dat[corr_cols].corr()
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, ax=ax, linewidths=0.5)
ax.set_title('Feature Correlation Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('plot_correlation_heatmap.png', dpi=150); plt.show()

# 3.7.5  Total fees over time (temporal trend)
fig, ax = plt.subplots(figsize=(12, 4))
monthly = dat.set_index('date_time')[goal_var].resample('ME').mean()
ax.plot(monthly.index, monthly.values, color='teal', linewidth=1.5)
ax.fill_between(monthly.index, monthly.values, alpha=0.15, color='teal')
ax.set_title('Average Total Fees Over Time (Monthly)'); ax.set_ylabel('Avg Total Fees (satoshis)')
plt.tight_layout(); plt.savefig('plot_fees_over_time.png', dpi=150); plt.show()

print("\n[3.7] All EDA visualisations saved.")


# =============================================================================
# SECTION 4 — METHODOLOGY
# =============================================================================

print("\n" + "=" * 70)
print("SECTION 4 — METHODOLOGY")
print("=" * 70)

# ── 4.1  Feature selection ────────────────────────────────────────────────────
# Drop leakage columns (fee_range_min/max derived from total_fees),
# temporal/identifier columns, and the raw target.
drop_cols = [goal_var, 'date_time', 'timestamp', 'target_class',
             'fee_range_min', 'fee_range_max',   # direct derivates → data leakage
             'year', 'month', 'hour', 'height']  # identifier / temporal columns

featureset = dat.drop(columns=[c for c in drop_cols if c in dat.columns])
goal = dat['target_class']

print(f"\n[4.1] Features used ({len(featureset.columns)}): {list(featureset.columns)}")

# ── 4.2  Train-test split ─────────────────────────────────────────────────────
# Stratified split preserves class ratio in both sets.
# A representative subset is used to ensure efficient execution.
_idx = np.random.RandomState(RANDOM_STATE).choice(len(featureset), size=20000, replace=False)
X_work = featureset.iloc[_idx]
y_work = goal.iloc[_idx]

X_train, X_test, y_train, y_test = train_test_split(
    X_work, y_work, test_size=0.2, random_state=RANDOM_STATE, stratify=y_work
)
print(f"\n[4.2] Train size: {len(X_train)} | Test size: {len(X_test)}")
print(f"      Train class ratio: {y_train.value_counts(normalize=True).to_dict()}")

# ── 4.3  Pipeline design ──────────────────────────────────────────────────────
# Wrapping StandardScaler + classifier in sklearn Pipeline ensures the scaler
# is fit only on training data and applied consistently at inference — preventing
# data leakage from the test set during cross-validation.

pipelines = {
    "XGBoost": Pipeline([
        ('scaler', StandardScaler()),
        ('clf', XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss',
                              verbosity=0, n_jobs=-1))
    ]),
    "AdaBoost": Pipeline([
        ('scaler', StandardScaler()),
        ('clf', AdaBoostClassifier(random_state=RANDOM_STATE))
    ]),
    "Random Forest": Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))
    ])
}

# ── 4.4  Hyperparameter tuning via RandomizedSearchCV ─────────────────────────
# RandomizedSearchCV is preferred over GridSearch for large param spaces:
# it samples a fixed number of candidates, balancing exploration and runtime.
# StratifiedKFold (k=5) preserves class balance in each fold.

param_grids = {
    "XGBoost": {
        'clf__n_estimators':     [100, 200, 300],
        'clf__max_depth':        [3, 5, 7],
        'clf__learning_rate':    [0.01, 0.05, 0.1, 0.2],
        'clf__subsample':        [0.7, 0.8, 1.0],
        'clf__colsample_bytree': [0.7, 0.9, 1.0]
    },
    "AdaBoost": {
        'clf__n_estimators':  [50, 100, 200],
        'clf__learning_rate': [0.5, 1.0, 1.5]
    },
    "Random Forest": {
        'clf__n_estimators':      [100, 200, 300],
        'clf__max_depth':         [None, 10, 20, 30],
        'clf__min_samples_split': [2, 5, 10],
        'clf__max_features':      ['sqrt', 'log2']
    }
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

best_estimators = {}
print("\n[4.4] Hyperparameter tuning (RandomizedSearchCV, 5-fold StratifiedKFold):")
for name, pipe in pipelines.items():
    print(f"  -> Tuning {name}...", end=' ', flush=True)
    search = RandomizedSearchCV(
        pipe, param_grids[name],
        n_iter=15,
        scoring='f1',
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True
    )
    search.fit(X_train, y_train)
    best_estimators[name] = search.best_estimator_
    print(f"Best F1 (CV): {search.best_score_:.4f} | Params: {search.best_params_}")

# ── 4.5  Cross-validation scores (final tuned models) ─────────────────────────
print("\n[4.5] 5-Fold Cross-Validation (tuned models, scoring=F1):")
for name, est in best_estimators.items():
    cv_scores = cross_val_score(est, X_work, y_work, cv=cv, scoring='f1', n_jobs=-1)
    print(f"  {name}: mean={cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")


# =============================================================================
# SECTION 5 — RESULTS AND EVALUATION
# =============================================================================

print("\n" + "=" * 70)
print("SECTION 5 — RESULTS AND EVALUATION")
print("=" * 70)

# ── 5.1  Test-set predictions and metrics ─────────────────────────────────────
results = {}

for name, est in best_estimators.items():
    y_pred = est.predict(X_test)
    y_prob = est.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "F1 Score":  f1_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall":    recall_score(y_test, y_pred),
        "ROC-AUC":   roc_auc_score(y_test, y_prob),
        "MSE":       mean_squared_error(y_test, y_pred)
    }
    results[name] = {**metrics, 'y_pred': y_pred, 'y_prob': y_prob}

    print(f"\n-- {name} --")
    for k, v in metrics.items():
        print(f"   {k}: {v:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Low (0)', 'High (1)']))

# ── 5.2  Confusion matrices ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Low (0)', 'High (1)'],
                yticklabels=['Low (0)', 'High (1)'], cbar=False)
    ax.set_title(f'{name}\nAcc={results[name]["Accuracy"]:.3f}  F1={results[name]["F1 Score"]:.3f}')
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.suptitle('Confusion Matrices — All Models', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('plot_confusion_matrices.png', dpi=150); plt.show()

# ── 5.3  ROC curves ───────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
colors = ['steelblue', 'coral', 'seagreen']
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    auc = res['ROC-AUC']
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves — Model Comparison'); ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig('plot_roc_curves.png', dpi=150); plt.show()

# ── 5.4  Metric comparison bar charts ─────────────────────────────────────────
metrics_to_plot = ['Accuracy', 'F1 Score', 'Precision', 'Recall', 'ROC-AUC']
fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(20, 5))
for ax, metric in zip(axes, metrics_to_plot):
    vals = [results[m][metric] for m in results]
    bars = ax.bar(results.keys(), vals, color=['steelblue', 'coral', 'seagreen'],
                  edgecolor='black', alpha=0.85)
    ax.set_ylim(0.85, 1.02); ax.set_title(metric); ax.set_ylabel('Score')
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    ax.set_xticklabels(results.keys(), rotation=15)
plt.suptitle('Metric Comparison Across Models', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('plot_metric_comparison.png', dpi=150); plt.show()

# ── 5.5  Learning curves ──────────────────────────────────────────────────────
# Learning curves reveal whether models suffer from bias (underfitting)
# or variance (overfitting) as training size increases.
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
train_sizes_pct = np.linspace(0.1, 1.0, 6)

for ax, (name, est) in zip(axes, best_estimators.items()):
    train_sizes, train_scores, val_scores = learning_curve(
        est, X_work, y_work,
        train_sizes=train_sizes_pct,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        scoring='f1', n_jobs=-1
    )
    train_mean = train_scores.mean(axis=1)
    train_std  = train_scores.std(axis=1)
    val_mean   = val_scores.mean(axis=1)
    val_std    = val_scores.std(axis=1)

    ax.plot(train_sizes, train_mean, 'o-', color='steelblue', label='Training F1', linewidth=2)
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                    alpha=0.15, color='steelblue')
    ax.plot(train_sizes, val_mean, 's-', color='coral', label='Validation F1', linewidth=2)
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                    alpha=0.15, color='coral')
    ax.set_title(f'Learning Curve — {name}')
    ax.set_xlabel('Training Set Size'); ax.set_ylabel('F1 Score')
    ax.set_ylim(0.8, 1.02); ax.legend(loc='lower right'); ax.grid(True, alpha=0.3)
plt.suptitle('Learning Curves (Cross-Validated)', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('plot_learning_curves.png', dpi=150); plt.show()

# ── 5.6  Feature importance (Random Forest & XGBoost) ────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, name in zip(axes, ['Random Forest', 'XGBoost']):
    clf = best_estimators[name].named_steps['clf']
    importances = clf.feature_importances_
    feat_df = pd.Series(importances, index=X_train.columns).sort_values(ascending=True)
    colors_fi = ['coral' if v == feat_df.max() else 'steelblue' for v in feat_df.values]
    feat_df.plot(kind='barh', ax=ax, color=colors_fi, edgecolor='black', alpha=0.85)
    ax.set_title(f'{name} — Feature Importances')
    ax.set_xlabel('Importance Score')
    for i, (val, patch) in enumerate(zip(feat_df.values, ax.patches)):
        ax.text(val + 0.001, patch.get_y() + patch.get_height() / 2,
                f'{val:.3f}', va='center', fontsize=9)
plt.suptitle('Feature Importance Comparison', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('plot_feature_importances.png', dpi=150); plt.show()

# ── 5.7  Summary results table ────────────────────────────────────────────────
print("\n[5.7] Final Results Summary Table:")
summary = pd.DataFrame({
    name: {k: round(v, 4) for k, v in res.items() if k not in ('y_pred', 'y_prob')}
    for name, res in results.items()
}).T
print(summary.to_string())
summary.to_csv('results_summary.csv')
print("\nResults saved to results_summary.csv")

print("\n" + "=" * 70)
print("SCRIPT COMPLETE — All plots and results saved.")
print("=" * 70)