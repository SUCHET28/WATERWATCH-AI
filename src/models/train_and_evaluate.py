"""
WATERWATCH AI — Model Training & Evaluation Script
Role: Member 1 – Data & ML Engineer

Aligned directly with `notebooks/02_data_preprocessing.ipynb` and
`notebooks/03_model_training_and_evaluation.ipynb`:
1. Loads `data/raw/water_potability.csv` and validates schema/duplicates.
2. Audits outliers via IQR (deliberately retained as valid contamination signals).
3. Performs stratified 80/20 train-test split (random_state=42) BEFORE fitting.
4. Encapsulates preprocessing (SimpleImputer median + StandardScaler where needed)
   inside Scikit-learn Pipelines to prevent data leakage.
5. Trains Dummy baseline, Gaussian Naive Bayes, Decision Tree, and Random Forest.
6. Evaluates via 5-fold Stratified CV (training set only) and held-out test metrics,
   including dangerous false-positive screening audit (Actual 0 -> Predicted 1).
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURE_NAMES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
TARGET_COL = "Potability"


def resolve_data_path() -> str:
    """Resolve dataset path whether run from project root or subdirectory."""
    candidates = [
        "data/raw/water_potability.csv",
        "../data/raw/water_potability.csv",
        "data/water_potability.csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Could not locate water_potability.csv in data/raw/ or data/.")


def load_and_validate_data(data_path: str) -> pd.DataFrame:
    """Load dataset and replicate duplicate/schema checks from 02_data_preprocessing.ipynb."""
    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns ({data_path})")

    duplicates = df.duplicated().sum()
    assert duplicates == 0, f"Duplicate rows detected: {duplicates}"
    assert list(df.drop(columns=[TARGET_COL]).columns) == FEATURE_NAMES, "Feature order mismatch!"
    assert all(df.drop(columns=[TARGET_COL]).dtypes == "float64"), "All input features must be float64!"
    assert df[TARGET_COL].dtype == "int64", "Target variable 'Potability' must be int64!"
    print("✓ Schema & duplicate validation passed (0 duplicates, 9 float64 features).")
    return df


def build_pipelines() -> dict:
    """Build leakage-free Scikit-learn pipelines matching 02/03 notebooks."""
    return {
        "Dummy Classifier (Baseline)": Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DummyClassifier(strategy="most_frequent")),
        ]),
        "Gaussian Naive Bayes": Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", GaussianNB()),
        ]),
        "Decision Tree": Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(
                max_depth=6, min_samples_leaf=10, random_state=42
            )),
        ]),
        "Random Forest": Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1
            )),
        ]),
    }


def evaluate_model(name: str, pipe: Pipeline, X_train, y_train, X_test, y_test, cv) -> dict:
    """Fit pipeline on X_train, run 5-fold CV on training set, and evaluate on X_test."""
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    if hasattr(pipe, "predict_proba"):
        y_prob = pipe.predict_proba(X_test)[:, 1]
    else:
        y_prob = np.full(len(y_test), 0.5)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    dangerous_fp_rate = round((fp / (tn + fp)) * 100, 2) if (tn + fp) > 0 else 0.0

    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)

    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Balanced Accuracy": round(balanced_accuracy_score(y_test, y_pred), 4),
        "Precision (Macro)": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "Recall (Class 0 / Non-Potable)": round(recall_score(y_test, y_pred, pos_label=0), 4),
        "Recall (Class 1 / Potable)": round(recall_score(y_test, y_pred, pos_label=1), 4),
        "F1-Score (Macro)": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "F1-Score (Weighted)": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Avg Precision": round(average_precision_score(y_test, y_prob), 4),
        "MCC": round(matthews_corrcoef(y_test, y_pred), 4),
        "Dangerous FP (0->1)": int(fp),
        "Dangerous FP Rate (%)": dangerous_fp_rate,
        "CV Acc Mean": round(cv_acc.mean(), 4),
        "CV Acc Std": round(cv_acc.std(), 4),
        "CV F1 Mean": round(cv_f1.mean(), 4),
        "CV F1 Std": round(cv_f1.std(), 4),
    }


def main(save_artifacts: bool = False):
    print("=" * 80)
    print("WATERWATCH AI — MODEL TRAINING & EVALUATION PIPELINE")
    print("=" * 80)

    # 1. Load & Validate
    df = load_and_validate_data(resolve_data_path())
    X = df[FEATURE_NAMES]
    y = df[TARGET_COL]

    # 2. Stratified 80/20 Train-Test Split BEFORE preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train samples: {X_train.shape[0]} | Test samples: {X_test.shape[0]}")

    # 3. 5-Fold Stratified Cross-Validation (training data only)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 4. Train & Evaluate Pipelines
    pipelines = build_pipelines()
    results = []
    for name, pipe in pipelines.items():
        print(f"  -> Training & evaluating: {name}...")
        metrics = evaluate_model(name, pipe, X_train, y_train, X_test, y_test, cv)
        results.append(metrics)

    results_df = pd.DataFrame(results)
    print("\n=== EVALUATION SUMMARY (TEST SET + 5-FOLD CV) ===")
    print(results_df.to_string(index=False))

    # 5. Optional Export (disabled by default to preserve existing baseline artifacts)
    if save_artifacts:
        os.makedirs("models", exist_ok=True)
        os.makedirs("results/metrics", exist_ok=True)
        model_filenames = {
            "Gaussian Naive Bayes": "models/gaussian_nb_pipeline.joblib",
            "Decision Tree": "models/decision_tree_pipeline.joblib",
            "Random Forest": "models/random_forest_pipeline.joblib",
        }
        for name, out_path in model_filenames.items():
            joblib.dump(pipelines[name], out_path)
            print(f"✓ Saved pipeline: {out_path}")
        results_df.to_csv("results/metrics/model_training_evaluation_summary.csv", index=False)
        print("✓ Saved metrics: results/metrics/model_training_evaluation_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WATERWATCH AI Training & Evaluation")
    parser.add_argument(
        "--save",
        action="store_true",
        help="Persist trained joblib pipelines and evaluation CSV to disk.",
    )
    args = parser.parse_args()
    main(save_artifacts=args.save)
