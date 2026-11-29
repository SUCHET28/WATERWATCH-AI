import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

# 1. Load data
DATA_PATH = 'data/raw/water_potability.csv'
df = pd.read_csv(DATA_PATH)
FEATURE_NAMES = [
    "ph", "Hardness", "Solids", "Chloramines",
    "Sulfate", "Conductivity", "Organic_carbon",
    "Trihalomethanes", "Turbidity"
]

X = df[FEATURE_NAMES]
y = df['Potability']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 2. Build Tuned Pipeline
tuned_rf = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('classifier', RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=1,
        class_weight='balanced',
        criterion='entropy',
        random_state=42,
        n_jobs=-1
    ))
])

# 3. Fit pipeline
print("Training Tuned Random Forest Pipeline...")
tuned_rf.fit(X_train, y_train)

# 4. Predict on Test Set
y_pred_rf = tuned_rf.predict(X_test)
y_prob_rf = tuned_rf.predict_proba(X_test)[:, 1]

# 5. Metrics
test_acc = accuracy_score(y_test, y_pred_rf)
prec_macro = precision_score(y_test, y_pred_rf, average='macro')
prec_weighted = precision_score(y_test, y_pred_rf, average='weighted')
rec_0 = recall_score(y_test, y_pred_rf, pos_label=0)
rec_1 = recall_score(y_test, y_pred_rf, pos_label=1)
rec_macro = recall_score(y_test, y_pred_rf, average='macro')
f1_macro = f1_score(y_test, y_pred_rf, average='macro')
f1_weighted = f1_score(y_test, y_pred_rf, average='weighted')
roc_auc = roc_auc_score(y_test, y_prob_rf)

cm = confusion_matrix(y_test, y_pred_rf)
dangerous_fps = cm[0, 1]
dangerous_fp_rate = (dangerous_fps / len(y_test)) * 100

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_acc = cross_val_score(tuned_rf, X_train, y_train, cv=cv, scoring='accuracy')
cv_f1 = cross_val_score(tuned_rf, X_train, y_train, cv=cv, scoring='f1_macro')

print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"ROC-AUC:       {roc_auc:.4f}")
print(f"Potable Rec:   {rec_1:.4f} ({rec_1*100:.2f}%)")
print(f"Non-Pot Rec:   {rec_0:.4f} ({rec_0*100:.2f}%)")
print(f"CV Accuracy:   {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")
print(f"CV F1 Macro:   {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
print(f"Dangerous FP:  {dangerous_fps} ({dangerous_fp_rate:.2f}%)")

# 6. Save Model Artifact
os.makedirs('models', exist_ok=True)
joblib.dump(tuned_rf, 'models/random_forest_pipeline.joblib')
print("✓ Saved tuned Random Forest pipeline to models/random_forest_pipeline.joblib")

# 7. Generate and save Confusion Matrix figure
os.makedirs('results/figures', exist_ok=True)
fig, ax = plt.subplots(figsize=(6, 5))
cax = ax.imshow(cm, cmap='Purples', interpolation='nearest')
plt.title(f'Tuned Random Forest Confusion Matrix\n(Accuracy: {test_acc*100:.2f}%, ROC-AUC: {roc_auc:.4f})', fontsize=12, pad=12)
fig.colorbar(cax)
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Non-Potable (0)', 'Potable (1)'])
ax.set_yticklabels(['Non-Potable (0)', 'Potable (1)'])
ax.set_xlabel('Predicted Label', fontsize=11)
ax.set_ylabel('True Label', fontsize=11)

for i in range(2):
    for j in range(2):
        color = "white" if cm[i, j] > cm.max() / 2 else "black"
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=14, fontweight="bold")

plt.tight_layout()
plt.savefig('results/figures/confusion_matrix_random_forest.png', dpi=150)
plt.close()
print("✓ Saved confusion matrix figure to results/figures/confusion_matrix_random_forest.png")

# 8. Update final_model_comparison.csv
csv_path = 'results/metrics/final_model_comparison.csv'
if os.path.exists(csv_path):
    m_df = pd.read_csv(csv_path)
    # Filter out any previous Random Forest rows
    m_df = m_df[~m_df['Model'].str.contains('Random Forest', case=False)]
    
    rf_row = {
        'Model': 'Random Forest Classifier',
        'Accuracy': round(test_acc, 4),
        'Precision (Macro)': round(prec_macro, 4),
        'Precision (Weighted)': round(prec_weighted, 4),
        'Recall (Non-Potable / 0)': round(rec_0, 4),
        'Recall (Potable / 1)': round(rec_1, 4),
        'Recall (Macro)': round(rec_macro, 4),
        'F1-Score (Macro)': round(f1_macro, 4),
        'F1-Score (Weighted)': round(f1_weighted, 4),
        'ROC-AUC': round(roc_auc, 4),
        'Dangerous Errors (Actual 0 -> Pred 1)': int(dangerous_fps),
        'Dangerous Error Rate (%)': round(dangerous_fp_rate, 2),
        '5-Fold CV Accuracy Mean': round(cv_acc.mean(), 4),
        '5-Fold CV Accuracy Std': round(cv_acc.std(), 4),
        '5-Fold CV F1-Macro Mean': round(cv_f1.mean(), 4),
        '5-Fold CV F1-Macro Std': round(cv_f1.std(), 4)
    }
    m_df = pd.concat([m_df, pd.DataFrame([rf_row])], ignore_index=True)
    m_df.to_csv(csv_path, index=False)
    print(f"✓ Updated {csv_path}")

# 9. Test Presets
PRESETS = {
    '🌱 Clean Municipal Tap Water (Normal)': {'ph': 7.3, 'Hardness': 180.0, 'Solids': 8500.0, 'Chloramines': 3.2, 'Sulfate': 240.0, 'Conductivity': 380.0, 'Organic_carbon': 6.5, 'Trihalomethanes': 45.0, 'Turbidity': 2.1},
    '⚠️ High Sulfate & Mineral Contamination': {'ph': 7.9, 'Hardness': 245.0, 'Solids': 34000.0, 'Chloramines': 7.8, 'Sulfate': 420.0, 'Conductivity': 580.0, 'Organic_carbon': 17.5, 'Trihalomethanes': 88.0, 'Turbidity': 4.6},
    '☢️ Acidic Runoff with High Organic Matter': {'ph': 4.2, 'Hardness': 280.0, 'Solids': 26000.0, 'Chloramines': 9.4, 'Sulfate': 390.0, 'Conductivity': 620.0, 'Organic_carbon': 22.0, 'Trihalomethanes': 105.0, 'Turbidity': 5.8},
    '🏔️ Untreated Highland Spring (Missing Sulfate)': {'ph': 6.8, 'Hardness': 140.0, 'Solids': 12000.0, 'Chloramines': 4.5, 'Sulfate': np.nan, 'Conductivity': 320.0, 'Organic_carbon': 8.0, 'Trihalomethanes': 52.0, 'Turbidity': 3.2}
}

print("\n=== PRESET PREDICTION AUDIT ===")
for name, p in PRESETS.items():
    df_p = pd.DataFrame([p])
    pred = tuned_rf.predict(df_p)[0]
    prob = tuned_rf.predict_proba(df_p)[0]
    label = "POTABLE (Safe)" if pred == 1 else "NON-POTABLE (Unsafe)"
    print(f"{name:45s} -> {label:20s} [Potable Conf: {prob[1]*100:.1f}%, Unsafe Conf: {prob[0]*100:.1f}%]")

print("\nModel tuning complete and verified successfully!")
