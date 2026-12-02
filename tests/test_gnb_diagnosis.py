"""
Regression & Diagnostic Tests for Gaussian Naive Bayes (GNB) Pipeline.

Verifies:
1. Exact 9-feature ordering matches training pipeline `feature_names_in_`.
2. `model.classes_` is [0, 1] and probability columns map cleanly.
3. Saved GNB artifact matches fresh pipeline fit on identical stratified 80/20 split.
4. `app.predict_sample(..., 'gaussian_nb')` matches local GNB pipeline predictions.
5. Input validation rejects non-numeric/infinite inputs without silent replacement.
6. Out-of-distribution (OOD) inputs trigger warnings, while normal in-distribution inputs do not.
7. Diagnostic script `scripts/diagnose_gnb.py` produces complete diagnostic output.
"""

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "scripts"))

import app
import diagnose_gnb


def test_gnb_feature_order_and_classes():
    pipe = joblib.load(ROOT / "models" / "gaussian_nb_pipeline.joblib")
    assert list(pipe.feature_names_in_) == app.FEATURE_NAMES
    assert [step[0] for step in pipe.steps] == ["imputer", "scaler", "classifier"]
    clf = pipe.named_steps["classifier"]
    assert list(clf.classes_) == [0, 1]


def test_gnb_artifact_matches_canonical_training_split():
    df = pd.read_csv(ROOT / "data" / "raw" / "water_potability.csv")
    X = df[app.FEATURE_NAMES]
    y = df["Potability"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    saved_pipe = joblib.load(ROOT / "models" / "gaussian_nb_pipeline.joblib")
    fresh_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", GaussianNB()),
    ])
    fresh_pipe.fit(X_train, y_train)

    assert np.array_equal(saved_pipe.predict(X_test), fresh_pipe.predict(X_test))
    assert np.allclose(saved_pipe.predict_proba(X_test), fresh_pipe.predict_proba(X_test), atol=1e-12)


def test_gnb_local_matches_app_predict_sample():
    sample = app.PRESET_SAMPLES["⚠️ High Sulfate & Mineral Contamination"]
    diag = diagnose_gnb.diagnose_sample(sample)
    assert diag["matches_app"] is True
    assert diag["classes"] == [0, 1]
    assert np.isclose(diag["local_prob_0"] + diag["local_prob_1"], 1.0)


def test_input_validation_rejects_invalid_values():
    bad_sample = dict(app.PRESET_SAMPLES["🌱 Clean Municipal Tap Water (Normal)"])
    bad_sample["ph"] = "not_a_number"
    with pytest.raises(ValueError, match="non-numeric"):
        app.predict_sample(bad_sample, "gaussian_nb")

    inf_sample = dict(app.PRESET_SAMPLES["🌱 Clean Municipal Tap Water (Normal)"])
    inf_sample["Solids"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        app.predict_sample(inf_sample, "gaussian_nb")


def test_ood_detection_flags_extreme_inputs_and_passes_normal():
    in_dist = {
        "ph": 7.1, "Hardness": 195.0, "Solids": 20000.0,
        "Chloramines": 7.0, "Sulfate": 330.0, "Conductivity": 420.0,
        "Organic_carbon": 14.0, "Trihalomethanes": 65.0, "Turbidity": 3.9,
    }
    res_in = app.predict_sample(in_dist, "gaussian_nb")
    assert res_in["ood_warnings"] == []

    ood_sample = dict(in_dist)
    ood_sample["Turbidity"] = 0.5  # below training min (1.4922) and > 2.5 std away
    res_ood = app.predict_sample(ood_sample, "gaussian_nb")
    assert len(res_ood["ood_warnings"]) == 1
    assert "Turbidity" in res_ood["ood_warnings"][0]
