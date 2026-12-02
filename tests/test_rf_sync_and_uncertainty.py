"""
Regression Tests for Random Forest Synchronization & Prediction Uncertainty Indicator.
"""

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import app


SAMPLE_9 = {
    "ph": 7.30,
    "Hardness": 125.0,
    "Solids": 500.0,
    "Chloramines": 3.20,
    "Sulfate": 200.0,
    "Conductivity": 400.0,
    "Organic_carbon": 4.50,
    "Trihalomethanes": 40.0,
    "Turbidity": 1.50,
}


def test_rf_registry_matches_loaded_artifact_and_metrics():
    rf_meta = app.MODEL_REGISTRY["random_forest"]
    assert rf_meta["filename"] == "random_forest_pipeline.joblib"
    assert "66.31%" in rf_meta["badge"]
    assert "0.6411" in rf_meta["badge"]
    assert "min_samples_leaf=1" in rf_meta["desc"]
    assert "class_weight=None" in rf_meta["desc"]
    assert "balanced" not in rf_meta["desc"].lower()

    pipe = joblib.load(ROOT / "models" / rf_meta["filename"])
    assert list(pipe.feature_names_in_) == app.FEATURE_NAMES
    imp = pipe.named_steps["imputer"]
    clf = pipe.named_steps["classifier"]
    assert imp.strategy == "median"
    assert clf.n_estimators == 100
    assert clf.min_samples_leaf == 1
    assert clf.class_weight is None
    assert clf.bootstrap is True
    assert clf.random_state == 42


def test_rf_sample_local_equals_app_and_is_flagged_borderline():
    pipe = joblib.load(ROOT / "models" / "random_forest_pipeline.joblib")
    df_s = pd.DataFrame([[SAMPLE_9[f] for f in app.FEATURE_NAMES]], columns=app.FEATURE_NAMES)

    local_pred = int(pipe.predict(df_s)[0])
    local_proba = pipe.predict_proba(df_s)[0]

    app_res = app.predict_sample(SAMPLE_9, "random_forest")
    assert app_res["pred"] == local_pred == 1
    assert np.isclose(app_res["prob_non_potable"], float(local_proba[0]))
    assert np.isclose(app_res["prob_potable"], float(local_proba[1]))
    assert np.isclose(app_res["prob_non_potable"], 0.49)
    assert np.isclose(app_res["prob_potable"], 0.51)

    # Default threshold=0.50, default margin=0.10 -> [0.49, 0.51] MUST be borderline
    unc = app.assess_prediction_uncertainty(app_res["prob_potable"], app_res["prob_non_potable"])
    assert unc["threshold"] == 0.50
    assert unc["borderline_margin"] == 0.10
    assert unc["is_borderline"] is True
    assert "Borderline" in unc["tier"]

    # Configurable margin check
    tight_unc = app.assess_prediction_uncertainty(
        app_res["prob_potable"], app_res["prob_non_potable"], threshold=0.50, borderline_margin=0.005
    )
    assert tight_unc["is_borderline"] is False


def test_all_three_model_selectors_work():
    for key in ["random_forest", "decision_tree", "gaussian_nb"]:
        res = app.predict_sample(SAMPLE_9, key)
        assert res is not None
        assert res["model_key"] == key
        assert res["pred"] in [0, 1]
        assert np.isclose(res["prob_potable"] + res["prob_non_potable"], 1.0)


def test_guideline_screening_verdict_matches_real_world_water_science():
    # Clean real-world sample -> Physicochemically Potable even if DT predicted 0
    dt_res = app.predict_sample(SAMPLE_9, "decision_tree")
    risk_clean = app.calculate_community_risk(SAMPLE_9, dt_res["prob_potable"])
    verdict_clean = app.compute_guideline_screening_verdict(risk_clean, dt_res)
    assert verdict_clean["is_potable"] is True
    assert "POTABLE" in verdict_clean["label"]

    # Contaminated sample -> Non-Potable even if GNB predicted 1
    bad = app.PRESET_SAMPLES["☢️ Acidic Runoff with High Organic Matter"]
    gnb_res = app.predict_sample(bad, "gaussian_nb")
    risk_bad = app.calculate_community_risk(bad, gnb_res["prob_potable"])
    verdict_bad = app.compute_guideline_screening_verdict(risk_bad, gnb_res)
    assert verdict_bad["is_potable"] is False
    assert "NON-POTABLE" in verdict_bad["label"]

    # Verify all guideline entries carry explicit source attribution
    for feat in app.FEATURE_NAMES:
        assert "source" in app.PARAMETER_GUIDELINES[feat]
        assert app.PARAMETER_GUIDELINES[feat]["source"]
