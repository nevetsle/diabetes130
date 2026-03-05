# =============================================================================
# HOSPITAL READMISSION RISK ANALYSIS PLATFORM
# Phase 3: Predictive Modeling — Logistic Regression & Random Forest
# =============================================================================
# OVERVIEW OF WHAT THIS FILE DOES:
#   1. LOAD        — Pull cleaned data from the Phase 1 SQLite database
#   2. FEATURES    — Select and engineer the model's input variables
#   3. ENCODE      — Convert categorical strings into numeric values
#   4. SPLIT       — Divide data into train / test sets (stratified)
#   5. SCALE       — Standardize features for Logistic Regression
#   6. LR MODEL    — Train Logistic Regression, evaluate, extract coefficients
#   7. RF MODEL    — Train Random Forest, evaluate, extract feature importances
#   8. COMPARE     — Side-by-side model comparison table
#   9. PLOTS       — 6 model diagnostic charts
#  10. EXPORT      — Write risk scores + feature importances CSVs for Tableau
# =============================================================================

import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection  import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing    import StandardScaler, LabelEncoder
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import (
    accuracy_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score
)
from sklearn.inspection       import permutation_importance
import os, warnings
warnings.filterwarnings('ignore')

# ── Global plot style (same dark theme as Phase 2) ───────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor':   '#1a1d27',
    'axes.edgecolor':   '#3a3d4a',
    'axes.labelcolor':  '#e0e0e0',
    'xtick.color':      '#b0b0b0',
    'ytick.color':      '#b0b0b0',
    'text.color':       '#e0e0e0',
    'grid.color':       '#2a2d3a',
    'grid.linestyle':   '--',
    'grid.alpha':       0.6,
    'font.family':      'DejaVu Sans',
    'font.size':        11,
})
COLOR_LR   = '#4f9cf9'   # Blue  — Logistic Regression
COLOR_RF   = '#f97b4f'   # Orange — Random Forest
COLOR_NEG  = '#4f9cf9'
COLOR_POS  = '#f97b4f'

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DB_PATH    = os.path.join(BASE_DIR, 'readmission.db')
OUTPUT_DIR = BASE_DIR

print("=" * 65)
print("  HOSPITAL READMISSION RISK ANALYSIS — PHASE 3: MODELING")
print("=" * 65)


# =============================================================================
# SECTION 1: LOAD DATA
# =============================================================================
# We pull from the SQLite database built in Phase 1, joining encounters and
# patients so we have both clinical and demographic features in one DataFrame.
# =============================================================================

print("\n[1/10] LOADING DATA FROM DATABASE...")
print("-" * 45)

conn = sqlite3.connect(DB_PATH)

# Pull the full feature set by joining encounters ↔ patients
# We deliberately exclude encounter_id, patient_id, and readmitted (raw)
# because they are identifiers / the raw label — not predictive features.
df = pd.read_sql("""
    SELECT
        e.time_in_hospital,
        e.num_lab_procedures,
        e.num_procedures,
        e.num_medications,
        e.number_outpatient,
        e.number_emergency,
        e.number_inpatient,
        e.number_diagnoses,
        e.medication_intensity,
        e.max_glu_serum,
        e.A1Cresult,
        e.change,
        e.diabetesMed,
        e.admission_type,
        e.discharge_disposition,
        e.readmitted_30d,        -- Our binary target: 0 = not readmitted, 1 = readmitted <30d
        p.age,
        p.race,
        p.gender
    FROM encounters e
    JOIN patients p ON e.patient_id = p.patient_id
""", conn)

conn.close()

print(f"  ✓ Loaded {len(df):,} rows × {df.shape[1]} columns")
print(f"  ✓ Class balance — Not readmitted: {(df['readmitted_30d']==0).sum():,} "
      f"| Readmitted <30d: {(df['readmitted_30d']==1).sum():,}")
print(f"  ✓ Positive class rate: {df['readmitted_30d'].mean()*100:.2f}%")


# =============================================================================
# SECTION 2: FEATURE ENGINEERING
# =============================================================================
# Before encoding, we engineer 3 composite features that capture clinical
# concepts not directly observable in any single column:
#
#   prior_utilization  — total prior healthcare utilization (outpatient +
#                        emergency + inpatient). High utilizers are the
#                        strongest known predictor of readmission.
#
#   is_short_stay      — binary flag: was stay ≤ 2 days? Captures potential
#                        premature discharge (our Phase 2 finding).
#
#   age_numeric        — convert age bracket '[40-50)' to its midpoint (45)
#                        so tree models and LR can use it as a continuous
#                        variable rather than 10 separate dummy columns.
# =============================================================================

print("\n[2/10] FEATURE ENGINEERING...")
print("-" * 45)

# ── Prior utilization composite ───────────────────────────────────────────────
# Summing three prior-visit columns captures total healthcare burden.
# Phase 2 showed prior inpatient visits are the strongest single predictor,
# so combining all three amplifies the signal.
df['prior_utilization'] = (
    df['number_outpatient'] +
    df['number_emergency']  +
    df['number_inpatient']
)

# ── Short-stay flag ───────────────────────────────────────────────────────────
# .astype(int) converts the boolean (True/False) into (1/0) which models
# can treat as a numeric feature directly.
df['is_short_stay'] = (df['time_in_hospital'] <= 2).astype(int)

# ── Age midpoint ──────────────────────────────────────────────────────────────
# '[40-50)' → extract the two numbers → average them → 45.0
# str.extract() uses a regex to pull out one or more capture groups.
# Regex breakdown: \[(\d+)-(\d+)\)
#   \[   → literal '['
#   (\d+) → capture group 1: one or more digits (lower bound)
#   -     → literal '-'
#   (\d+) → capture group 2: one or more digits (upper bound)
#   \)   → literal ')'
age_bounds = df['age'].str.extract(r'\[(\d+)-(\d+)\)').astype(float)
df['age_numeric'] = (age_bounds[0] + age_bounds[1]) / 2
# Fill any bracket that didn't match (edge cases) with the median age
df['age_numeric'].fillna(df['age_numeric'].median(), inplace=True)

print(f"  ✓ Engineered 'prior_utilization'  (range: {df['prior_utilization'].min()}–{df['prior_utilization'].max()})")
print(f"  ✓ Engineered 'is_short_stay'      ({df['is_short_stay'].sum():,} patients flagged)")
print(f"  ✓ Engineered 'age_numeric'        (range: {df['age_numeric'].min():.0f}–{df['age_numeric'].max():.0f})")


# =============================================================================
# SECTION 3: ENCODE CATEGORICAL FEATURES
# =============================================================================
# Machine learning models require all inputs to be numeric. We have several
# categorical (text) columns that need to be converted.
#
# Strategy:
#   Binary / ordinal columns  → LabelEncoder (0, 1, 2, ...)
#   Multi-category columns    → pd.get_dummies() one-hot encoding
#                               (creates one binary column per category)
#
# Why not one-hot everything?
#   admission_type has ~8 values → manageable with dummies
#   discharge_disposition has ~30 values → we simplify to a binary flag
#   to avoid dimensionality explosion ("curse of dimensionality")
# =============================================================================

print("\n[3/10] ENCODING CATEGORICAL FEATURES...")
print("-" * 45)

# ── Binary columns: LabelEncoder ─────────────────────────────────────────────
# LabelEncoder maps each unique string to an integer in alphabetical order.
# Works well for binary or naturally ordered categories.
le = LabelEncoder()

# 'change': 'Ch' (medication changed) or 'No'
df['change_enc'] = le.fit_transform(df['change'].fillna('No'))
print(f"  ✓ change       → {dict(zip(le.classes_, le.transform(le.classes_)))}")

# 'diabetesMed': 'Yes' or 'No'
df['diabetesMed_enc'] = le.fit_transform(df['diabetesMed'].fillna('No'))
print(f"  ✓ diabetesMed  → {dict(zip(le.classes_, le.transform(le.classes_)))}")

# 'gender': 'Female', 'Male', 'Unknown/Invalid'
df['gender_enc'] = le.fit_transform(df['gender'].fillna('Unknown/Invalid'))
print(f"  ✓ gender       → {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ── Ordinal encoding: max_glu_serum and A1Cresult ────────────────────────────
# These have a natural clinical order: None < Normal < >7 < >8
# We manually define the mapping so the model respects the ordering.
glu_map  = {'None': 0, 'Norm': 1, '>200': 2, '>300': 3}
a1c_map  = {'None': 0, 'Norm': 1, '>7': 2,   '>8': 3}

df['max_glu_serum_enc'] = df['max_glu_serum'].map(glu_map).fillna(0).astype(int)
df['A1Cresult_enc']     = df['A1Cresult'].map(a1c_map).fillna(0).astype(int)
print(f"  ✓ max_glu_serum → ordinal {glu_map}")
print(f"  ✓ A1Cresult     → ordinal {a1c_map}")

# ── One-hot encoding: admission_type, race ────────────────────────────────────
# pd.get_dummies() creates a new binary column for each unique category value.
# drop_first=True drops one column per group to avoid the "dummy variable trap"
# (perfect multicollinearity — one column is always predictable from the others).
# prefix= gives each new column a readable name like 'admission_type_Emergency'
df = pd.get_dummies(df, columns=['admission_type', 'race'],
                    drop_first=True, prefix=['adm', 'race'])

print(f"  ✓ admission_type → one-hot encoded")
print(f"  ✓ race           → one-hot encoded")

# ── Simplify discharge_disposition ────────────────────────────────────────────
# With ~30 unique values, one-hot encoding would add too many columns.
# Instead we create a single binary: was the patient discharged home? (vs. any
# other disposition like SNF, rehab, another facility, etc.)
df['discharged_home'] = df['discharge_disposition'].str.contains(
    'home', case=False, na=False
).astype(int)
print(f"  ✓ discharge_disposition → binary 'discharged_home'")


# =============================================================================
# SECTION 4: DEFINE FEATURE SET & SPLIT DATA
# =============================================================================
# We explicitly list every feature column going into the model.
# Being deliberate here is important — accidentally including leaky features
# (data that wouldn't be available at prediction time) inflates performance.
# =============================================================================

print("\n[4/10] SPLITTING INTO TRAIN / TEST SETS...")
print("-" * 45)

# ── Define feature columns ────────────────────────────────────────────────────
# We select columns in 4 logical groups for readability and auditability.
NUMERIC_FEATURES = [
    'time_in_hospital',    # Length of stay (days)
    'num_lab_procedures',  # Lab tests ordered
    'num_procedures',      # Non-lab procedures
    'num_medications',     # Distinct medications
    'number_diagnoses',    # Diagnosis count
    'medication_intensity',# Engineered: composite drug burden score
    'prior_utilization',   # Engineered: outpatient + emergency + inpatient
    'is_short_stay',       # Engineered: stay ≤ 2 days flag
    'age_numeric',         # Engineered: age bracket midpoint
]

CLINICAL_FEATURES = [
    'max_glu_serum_enc',   # Glucose serum test result (ordinal 0-3)
    'A1Cresult_enc',       # HbA1c result (ordinal 0-3)
    'change_enc',          # Medication change made? (binary)
    'diabetesMed_enc',     # On diabetes medication? (binary)
    'gender_enc',          # Gender (label encoded)
    'discharged_home',     # Discharged to home? (binary)
]

# Dynamically grab all one-hot columns created by get_dummies
ONEHOT_FEATURES = [c for c in df.columns
                   if c.startswith('adm_') or c.startswith('race_')]

FEATURE_COLS = NUMERIC_FEATURES + CLINICAL_FEATURES + ONEHOT_FEATURES

print(f"  ✓ Total features selected: {len(FEATURE_COLS)}")
print(f"    Numeric:  {len(NUMERIC_FEATURES)}")
print(f"    Clinical: {len(CLINICAL_FEATURES)}")
print(f"    One-hot:  {len(ONEHOT_FEATURES)}")

# ── Extract feature matrix X and target vector y ─────────────────────────────
# X is a 2D matrix: rows = encounters, columns = features
# y is a 1D vector: one label (0 or 1) per encounter
X = df[FEATURE_COLS].copy()
y = df['readmitted_30d'].copy()

# Convert any remaining boolean columns (from get_dummies) to int
# Some sklearn estimators require numeric types, not bool
bool_cols = X.select_dtypes(include='bool').columns
X[bool_cols] = X[bool_cols].astype(int)

# Final NaN check — fill any remaining NaNs with 0
# (shouldn't be any at this point, but defensive coding is good practice)
X = X.fillna(0)

# ── Stratified train/test split ───────────────────────────────────────────────
# train_test_split divides X and y into training and test sets.
# test_size=0.20 → 80% train, 20% test
# stratify=y → CRITICAL: ensures both splits have the same 11.39% positive
#              class rate. Without this, random splits could give the test
#              set very different class proportions, making evaluation unstable.
# random_state=42 → seeds the random number generator for reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

print(f"\n  ✓ Train set: {len(X_train):,} rows  "
      f"(positives: {y_train.sum():,} = {y_train.mean()*100:.2f}%)")
print(f"  ✓ Test set:  {len(X_test):,} rows  "
      f"(positives: {y_test.sum():,} = {y_test.mean()*100:.2f}%)")


# =============================================================================
# SECTION 5: FEATURE SCALING
# =============================================================================
# Logistic Regression uses gradient descent — an optimization algorithm that
# moves in the direction of steepest descent on the loss surface.
# If features have very different scales (e.g., num_medications: 1-80 vs
# is_short_stay: 0-1), larger-scale features dominate gradient steps,
# causing slow convergence and biased coefficients.
#
# StandardScaler fixes this by transforming each feature to:
#   z = (value - mean) / std_dev
# After scaling, every feature has mean=0 and std=1.
#
# IMPORTANT: We fit the scaler ONLY on training data (fit_transform),
# then apply the learned parameters to test data (transform only).
# Fitting on test data would constitute "data leakage" — the model would
# indirectly see test set statistics during training.
#
# Random Forest doesn't need scaling — it's a tree-based model that splits
# on thresholds, not distances or gradients. Scaling has zero effect on it.
# =============================================================================

print("\n[5/10] SCALING FEATURES FOR LOGISTIC REGRESSION...")
print("-" * 45)

scaler = StandardScaler()

# fit_transform: compute mean/std from X_train AND apply the transformation
X_train_scaled = scaler.fit_transform(X_train)

# transform only: apply the SAME mean/std learned from X_train to X_test
# This simulates production — at inference time you only have new data,
# not the ability to refit the scaler.
X_test_scaled  = scaler.transform(X_test)

print(f"  ✓ StandardScaler fitted on training data")
print(f"  ✓ Example — 'num_medications' before scaling: "
      f"mean={X_train['num_medications'].mean():.2f}, std={X_train['num_medications'].std():.2f}")
print(f"  ✓ After scaling: mean≈0, std≈1 (applied uniformly to all {len(FEATURE_COLS)} features)")


# =============================================================================
# SECTION 6: LOGISTIC REGRESSION
# =============================================================================
# Logistic Regression models the probability that a patient is readmitted
# within 30 days, given their feature vector.
#
# Mathematically: P(y=1 | X) = sigmoid(X · w + b)
#   where sigmoid(z) = 1 / (1 + e^(-z))
#   w = learned weight vector (one weight per feature)
#   b = learned bias term
#
# Key hyperparameters:
#   C=0.1         — regularization strength (inverse of penalty).
#                   Smaller C = stronger regularization = simpler model.
#                   We use C=0.1 because our dataset is imbalanced (11%
#                   positive) and mild regularization prevents overfitting
#                   to the majority class.
#   class_weight='balanced' — automatically adjusts weights inversely
#                   proportional to class frequencies. The minority class
#                   (readmitted) gets upweighted so the model doesn't just
#                   predict "not readmitted" for everything.
#   max_iter=1000 — gradient descent iteration limit (default 100 is too
#                   low for our feature count; we give it room to converge).
#   solver='lbfgs' — the optimization algorithm. L-BFGS is efficient for
#                   small-to-medium datasets with many features.
# =============================================================================

print("\n[6/10] TRAINING LOGISTIC REGRESSION...")
print("-" * 45)

lr = LogisticRegression(
    C=0.1,
    class_weight='balanced',
    max_iter=1000,
    solver='lbfgs',
    random_state=42
)

# .fit() runs gradient descent to find the optimal weights w and bias b
# that minimize log-loss on the training set
lr.fit(X_train_scaled, y_train)
print("  ✓ Model trained")

# ── Predictions ───────────────────────────────────────────────────────────────
# .predict() applies the learned model to X_test and returns class labels (0/1)
# using a default 0.5 probability threshold
lr_preds = lr.predict(X_test_scaled)

# .predict_proba() returns a (n_samples × 2) matrix: [P(y=0), P(y=1)]
# We take column index 1 (the positive class probability) for ROC-AUC
lr_probs = lr.predict_proba(X_test_scaled)[:, 1]

# ── Metrics ───────────────────────────────────────────────────────────────────
lr_accuracy = accuracy_score(y_test, lr_preds)
lr_auc      = roc_auc_score(y_test, lr_probs)

# Cross-validation: train and evaluate on 5 different train/test folds
# to get a more stable AUC estimate than a single split.
# StratifiedKFold preserves class balance in each fold.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lr_cv_auc = cross_val_score(lr, X_train_scaled, y_train,
                             cv=cv, scoring='roc_auc').mean()

print(f"\n  ── Logistic Regression Results ──")
print(f"  Accuracy:          {lr_accuracy:.4f}  ({lr_accuracy*100:.2f}%)")
print(f"  ROC-AUC (test):    {lr_auc:.4f}")
print(f"  ROC-AUC (5-fold CV): {lr_cv_auc:.4f}")
print(f"\n  Classification Report:")
print(classification_report(y_test, lr_preds, target_names=['Not Readmitted', 'Readmitted <30d']))

# ── Extract LR coefficients ───────────────────────────────────────────────────
# Each coefficient tells us: holding all other features constant, a 1-unit
# increase in this feature increases the log-odds of readmission by this amount.
# Positive coefficient → higher value → more likely readmitted
# Negative coefficient → higher value → less likely readmitted
lr_coef = pd.DataFrame({
    'feature':     FEATURE_COLS,
    'coefficient': lr.coef_[0]           # lr.coef_ is shape (1, n_features)
}).sort_values('coefficient', key=abs, ascending=False)
# sort by absolute value — magnitude matters, not sign, for importance ranking

print(f"\n  Top 10 Most Influential Features (by |coefficient|):")
print(lr_coef.head(10).to_string(index=False))


# =============================================================================
# SECTION 7: RANDOM FOREST
# =============================================================================
# Random Forest builds an ensemble of decision trees, each trained on a
# random bootstrap sample of the data with a random subset of features.
# The final prediction averages (for regression) or majority-votes (for
# classification) across all trees.
#
# Why Random Forest alongside LR?
#   - Captures non-linear relationships and interaction effects that LR misses
#   - Robust to outliers and doesn't require feature scaling
#   - Provides feature importances via "mean decrease in impurity"
#   - Generally stronger performance on tabular healthcare data
#
# Key hyperparameters:
#   n_estimators=300   — number of trees. More trees = more stable, but
#                        slower. 300 balances performance and speed.
#   max_depth=8        — maximum depth of each tree. Deeper trees overfit;
#                        limiting depth regularizes the model.
#   min_samples_leaf=20 — each leaf must have ≥20 samples. Prevents the
#                         model from learning noise in tiny subgroups.
#   max_features='sqrt' — at each split, consider sqrt(n_features) features.
#                         This is the "random" in Random Forest — it
#                         decorrelates the trees, improving ensemble diversity.
#   class_weight='balanced' — same rationale as LR: upweight the minority class.
# =============================================================================

print("\n[7/10] TRAINING RANDOM FOREST...")
print("-" * 45)

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=20,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42,
    n_jobs=-1          # Use all available CPU cores in parallel
)

# Random Forest uses the raw (unscaled) features — tree splits are invariant
# to monotonic feature transformations like scaling
rf.fit(X_train, y_train)
print("  ✓ Model trained (300 trees)")

# ── Predictions & Metrics ─────────────────────────────────────────────────────
rf_preds = rf.predict(X_test)
rf_probs = rf.predict_proba(X_test)[:, 1]

rf_accuracy = accuracy_score(y_test, rf_preds)
rf_auc      = roc_auc_score(y_test, rf_probs)
rf_cv_auc   = cross_val_score(rf, X_train, y_train,
                               cv=cv, scoring='roc_auc').mean()

print(f"\n  ── Random Forest Results ──")
print(f"  Accuracy:            {rf_accuracy:.4f}  ({rf_accuracy*100:.2f}%)")
print(f"  ROC-AUC (test):      {rf_auc:.4f}")
print(f"  ROC-AUC (5-fold CV): {rf_cv_auc:.4f}")
print(f"\n  Classification Report:")
print(classification_report(y_test, rf_preds, target_names=['Not Readmitted', 'Readmitted <30d']))

# ── Feature Importances ───────────────────────────────────────────────────────
# Random Forest computes "mean decrease in impurity" (MDI) for each feature:
# how much each feature reduces Gini impurity averaged across all trees and splits.
# Higher importance = feature was used more often and led to purer splits.
rf_importance = pd.DataFrame({
    'feature':    FEATURE_COLS,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n  Top 10 Most Important Features (by MDI):")
print(rf_importance.head(10).to_string(index=False))


# =============================================================================
# SECTION 8: MODEL COMPARISON
# =============================================================================

print("\n[8/10] MODEL COMPARISON SUMMARY")
print("-" * 45)

comparison = pd.DataFrame({
    'Metric': [
        'Accuracy', 'ROC-AUC (test)', 'ROC-AUC (5-fold CV)',
        'Readmitted Recall', 'Readmitted Precision', 'Readmitted F1'
    ],
    'Logistic Regression': [
        f"{lr_accuracy:.4f}",
        f"{lr_auc:.4f}",
        f"{lr_cv_auc:.4f}",
        # Extract recall, precision, F1 for class 1 from classification_report
        f"{classification_report(y_test, lr_preds, output_dict=True)['1']['recall']:.4f}",
        f"{classification_report(y_test, lr_preds, output_dict=True)['1']['precision']:.4f}",
        f"{classification_report(y_test, lr_preds, output_dict=True)['1']['f1-score']:.4f}",
    ],
    'Random Forest': [
        f"{rf_accuracy:.4f}",
        f"{rf_auc:.4f}",
        f"{rf_cv_auc:.4f}",
        f"{classification_report(y_test, rf_preds, output_dict=True)['1']['recall']:.4f}",
        f"{classification_report(y_test, rf_preds, output_dict=True)['1']['precision']:.4f}",
        f"{classification_report(y_test, rf_preds, output_dict=True)['1']['f1-score']:.4f}",
    ]
})

print(comparison.to_string(index=False))
winner = 'Random Forest' if rf_auc > lr_auc else 'Logistic Regression'
print(f"\n  → Best model by ROC-AUC: {winner}")


# =============================================================================
# SECTION 9: VISUALIZATIONS — 6 Model Diagnostic Charts
# =============================================================================

print("\n[9/10] GENERATING MODEL VISUALIZATIONS...")
print("-" * 45)

def save_fig(fig, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches='tight', dpi=150,
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓ Saved: {filename}")

# ── CHART 7: ROC Curves — Both Models ────────────────────────────────────────
# The ROC curve plots True Positive Rate (recall) vs False Positive Rate at
# every possible classification threshold.
# AUC = Area Under the Curve. 0.5 = random guessing, 1.0 = perfect model.
# The curve lets clinicians choose a threshold that balances sensitivity
# (catching readmissions) vs specificity (avoiding false alarms).

fig, ax = plt.subplots(figsize=(8, 6))

for probs, label, color, auc_val in [
    (lr_probs, f'Logistic Regression (AUC={lr_auc:.3f})', COLOR_LR, lr_auc),
    (rf_probs, f'Random Forest       (AUC={rf_auc:.3f})', COLOR_RF, rf_auc),
]:
    # roc_curve() returns arrays of (fpr, tpr) at each threshold
    fpr, tpr, _ = roc_curve(y_test, probs)
    ax.plot(fpr, tpr, color=color, linewidth=2.5, label=label)

# Diagonal line = random classifier baseline (AUC = 0.5)
ax.plot([0, 1], [0, 1], color='#555555', linestyle='--',
        linewidth=1.5, label='Random Baseline (AUC=0.500)')

ax.set_title('ROC Curves — Logistic Regression vs Random Forest',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=11)
ax.set_ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=11)
ax.legend(fontsize=10, loc='lower right')
ax.grid(True)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
fig.tight_layout()
save_fig(fig, 'chart7_roc_curves.png')

# ── CHART 8: Precision-Recall Curves ─────────────────────────────────────────
# With imbalanced classes (11% positive), the PR curve is more informative
# than ROC because it focuses on the minority class (readmitted patients).
# A model that always predicts "readmitted" would have high recall but
# terrible precision — PR curves expose this.

fig, ax = plt.subplots(figsize=(8, 6))

for probs, label, color in [
    (lr_probs, f'Logistic Regression (AP={average_precision_score(y_test, lr_probs):.3f})', COLOR_LR),
    (rf_probs, f'Random Forest       (AP={average_precision_score(y_test, rf_probs):.3f})', COLOR_RF),
]:
    # precision_recall_curve() returns precision and recall arrays
    precision, recall, _ = precision_recall_curve(y_test, probs)
    # AP = Average Precision — weighted mean of precisions at each threshold
    ax.plot(recall, precision, color=color, linewidth=2.5, label=label)

# Baseline: a random classifier would achieve precision = positive rate
baseline = y_test.mean()
ax.axhline(y=baseline, color='#555555', linestyle='--',
           linewidth=1.5, label=f'Baseline (precision={baseline:.3f})')

ax.set_title('Precision-Recall Curves', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Recall (True Positive Rate)', fontsize=11)
ax.set_ylabel('Precision (Positive Predictive Value)', fontsize=11)
ax.legend(fontsize=10)
ax.grid(True)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
fig.tight_layout()
save_fig(fig, 'chart8_precision_recall.png')

# ── CHART 9: Confusion Matrices — Side by Side ───────────────────────────────
# A confusion matrix shows the breakdown of:
#   True Positives  (TP): correctly predicted readmissions
#   True Negatives  (TN): correctly predicted non-readmissions
#   False Positives (FP): predicted readmission, but not actually readmitted
#   False Negatives (FN): missed readmissions (most dangerous in healthcare)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, preds, title in [
    (axes[0], lr_preds, 'Logistic Regression'),
    (axes[1], rf_preds, 'Random Forest'),
]:
    cm = confusion_matrix(y_test, preds)
    # Normalize by row to get rates (what % of actual positives did we catch?)
    cm_norm = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]

    # Draw a color-coded grid manually
    im = ax.imshow(cm_norm, interpolation='nearest',
                   cmap='Blues', vmin=0, vmax=1)

    labels = ['Not Readmitted', 'Readmitted\n<30d']
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label', fontsize=11)
    ax.set_title(f'Confusion Matrix\n{title}', fontsize=13, fontweight='bold')

    # Annotate each cell with raw count AND normalized rate
    for i in range(2):
        for j in range(2):
            color = 'white' if cm_norm[i, j] > 0.6 else '#e0e0e0'
            ax.text(j, i, f'{cm[i, j]:,}\n({cm_norm[i, j]*100:.1f}%)',
                    ha='center', va='center', fontsize=11,
                    fontweight='bold', color=color)

fig.tight_layout()
save_fig(fig, 'chart9_confusion_matrices.png')

# ── CHART 10: Top 15 Feature Importances — Random Forest ─────────────────────
fig, ax = plt.subplots(figsize=(10, 7))

top15 = rf_importance.head(15).sort_values('importance', ascending=True)

colors = [COLOR_RF if i >= len(top15) - 3 else COLOR_LR
          for i in range(len(top15))]
# Highlight top 3 features in the accent color

bars = ax.barh(top15['feature'], top15['importance'],
               color=colors, edgecolor='#2a2d3a', linewidth=0.6, height=0.65)

for bar, val in zip(bars, top15['importance']):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=9)

ax.set_title('Top 15 Feature Importances — Random Forest\n(Mean Decrease in Impurity)',
             fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel('Feature Importance (MDI)', fontsize=11)
ax.grid(axis='x')
ax.set_xlim(0, top15['importance'].max() * 1.2)
fig.tight_layout()
save_fig(fig, 'chart10_feature_importances_rf.png')

# ── CHART 11: Top 15 LR Coefficients ─────────────────────────────────────────
# Shows which features push the model toward predicting readmission (positive)
# vs away from it (negative), on the log-odds scale.
fig, ax = plt.subplots(figsize=(10, 7))

top15_lr = lr_coef.head(15).sort_values('coefficient', ascending=True)

bar_colors = [COLOR_RF if v > 0 else COLOR_LR
              for v in top15_lr['coefficient']]

bars = ax.barh(top15_lr['feature'], top15_lr['coefficient'],
               color=bar_colors, edgecolor='#2a2d3a', linewidth=0.6, height=0.65)

ax.axvline(x=0, color='white', linewidth=1.2, alpha=0.6)

for bar, val in zip(bars, top15_lr['coefficient']):
    offset = 0.005 if val >= 0 else -0.005
    ha     = 'left' if val >= 0 else 'right'
    ax.text(bar.get_width() + offset, bar.get_y() + bar.get_height()/2,
            f'{val:+.3f}', va='center', ha=ha, fontsize=9)

import matplotlib.patches as mpatches
pos_patch = mpatches.Patch(color=COLOR_RF, label='Increases readmission risk')
neg_patch = mpatches.Patch(color=COLOR_LR, label='Decreases readmission risk')
ax.legend(handles=[pos_patch, neg_patch], fontsize=9, loc='lower right')

ax.set_title('Top 15 LR Coefficients — Direction of Risk\n(on log-odds scale, after scaling)',
             fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel('Coefficient Value', fontsize=11)
ax.grid(axis='x')
fig.tight_layout()
save_fig(fig, 'chart11_lr_coefficients.png')

# ── CHART 12: Predicted Risk Score Distribution ───────────────────────────────
# This chart shows how well each model separates the two classes.
# Ideally the two distributions should be far apart — one peaked near 0
# (not readmitted) and one peaked near 1 (readmitted).
# Overlap indicates uncertainty — the harder cases the model struggles with.

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, probs, title, color in [
    (axes[0], lr_probs, 'Logistic Regression', COLOR_LR),
    (axes[1], rf_probs, 'Random Forest', COLOR_RF),
]:
    # Separate probability scores by true label
    probs_neg = probs[y_test == 0]   # Scores for truly non-readmitted patients
    probs_pos = probs[y_test == 1]   # Scores for truly readmitted patients

    # ax.hist() draws a histogram — bins divide the x-axis into intervals,
    # bars show how many observations fall in each interval.
    # alpha=0.7 makes bars semi-transparent so overlapping regions are visible
    ax.hist(probs_neg, bins=40, alpha=0.7, color=COLOR_NEG,
            label='Not Readmitted', density=True)
    ax.hist(probs_pos, bins=40, alpha=0.7, color=COLOR_POS,
            label='Readmitted <30d', density=True)

    # Vertical line at 0.5 — default classification threshold
    ax.axvline(x=0.5, color='white', linestyle='--',
               linewidth=1.5, alpha=0.7, label='Default threshold (0.5)')

    ax.set_title(f'Risk Score Distribution\n{title}',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted Probability of Readmission', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(axis='y')

fig.tight_layout()
save_fig(fig, 'chart12_risk_score_distribution.png')


# =============================================================================
# SECTION 10: EXPORT RISK SCORES & FEATURE IMPORTANCES FOR TABLEAU
# =============================================================================
# We append the model's predicted risk probability back onto the original
# test set rows. Tableau can then plot a "risk score" visualization where
# each patient encounter is colored/sized by their predicted readmission risk.
# =============================================================================

print("\n[10/10] EXPORTING RESULTS FOR TABLEAU...")
print("-" * 45)

# Rebuild the test set rows with original identifiers for joining in Tableau
df_test_export = df.iloc[X_test.index].copy()[['time_in_hospital', 'num_medications', 'number_inpatient', 'age', 'gender', 'readmitted_30d']].copy()

df_test_export['lr_risk_score']  = lr_probs
df_test_export['rf_risk_score']  = rf_probs

# Risk tier bucketing — gives Tableau a categorical field for color coding
# pd.cut() bins continuous probabilities into labeled ranges
df_test_export['risk_tier'] = pd.cut(
    df_test_export['rf_risk_score'],
    bins=[0, 0.10, 0.20, 0.35, 1.0],
    labels=['Low (<10%)', 'Moderate (10-20%)', 'High (20-35%)', 'Very High (>35%)']
)

risk_path = os.path.join(OUTPUT_DIR, 'tableau_risk_scores.csv')
df_test_export.to_csv(risk_path, index=False)
print(f"  ✓ tableau_risk_scores.csv          ({len(df_test_export):,} rows)")

# Feature importance export for Tableau "Risk Factor" chart
fi_path = os.path.join(OUTPUT_DIR, 'tableau_feature_importance.csv')
rf_importance.head(20).to_csv(fi_path, index=False)
print(f"  ✓ tableau_feature_importance.csv   (top 20 features)")

# LR coefficient export
lr_coef_path = os.path.join(OUTPUT_DIR, 'tableau_lr_coefficients.csv')
lr_coef.head(20).to_csv(lr_coef_path, index=False)
print(f"  ✓ tableau_lr_coefficients.csv      (top 20 features)")

# Risk tier summary — how many patients in each bucket?
tier_summary = df_test_export.groupby('risk_tier', observed=True).agg(
    patients=('rf_risk_score', 'count'),
    actual_readmitted=('readmitted_30d', 'sum'),
    avg_risk_score=('rf_risk_score', 'mean')
).reset_index()
tier_summary['capture_rate_pct'] = (
    tier_summary['actual_readmitted'] / tier_summary['patients'] * 100
).round(2)

print(f"\n  Risk Tier Distribution (Random Forest):")
print(tier_summary.to_string(index=False))

tier_path = os.path.join(OUTPUT_DIR, 'tableau_risk_tier_summary.csv')
tier_summary.to_csv(tier_path, index=False)
print(f"\n  ✓ tableau_risk_tier_summary.csv    ({len(tier_summary)} tiers)")

print("\n" + "=" * 65)
print("  PHASE 3 COMPLETE ✓")
print(f"  6 charts + 4 Tableau CSVs written to: {OUTPUT_DIR}")
print(f"\n  Model Summary:")
print(f"    Logistic Regression ROC-AUC: {lr_auc:.4f}")
print(f"    Random Forest       ROC-AUC: {rf_auc:.4f}")
print(f"    Winner: {winner}")
print("\n  Next → Phase 4: Tableau Dashboard design guide")
print("=" * 65)
