"""
Dashboard Audit and Verification Tests
Tests for:
1. All three ML models (Random Forest, Decision Tree, Gaussian Naive Bayes)
2. Community Risk Engine separation of chemical penalty from ML uncertainty
3. Zero chemical violation advisory correctness (no false guideline variance claims)
4. Missing Sulfate handling and pipeline imputation
5. Radar chart range respect (lower and upper bounds)
6. Elimination of boiling recommendations for chemical contamination
"""

import sys
from pathlib import Path
import numpy as np
import pytest

# Ensure app directory is in path
sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
import app


def test_models_integrate_and_load_explicitly():
    sample = {
        "ph": 7.20, "Hardness": 150.00, "Solids": 300.00,
        "Chloramines": 3.50, "Sulfate": 200.00, "Conductivity": 400.00,
        "Organic_carbon": 2.50, "Trihalomethanes": 40.00, "Turbidity": 0.50
    }
    
    # 1. Random Forest
    rf_res = app.predict_sample(sample, "random_forest")
    assert rf_res is not None
    assert rf_res["model_name"] == "Random Forest Classifier"
    assert rf_res["is_potable"] is True
    assert 0.0 <= rf_res["prob_potable"] <= 1.0

    # 2. Decision Tree
    dt_res = app.predict_sample(sample, "decision_tree")
    assert dt_res is not None
    assert dt_res["model_name"] == "Decision Tree Classifier"
    assert dt_res["is_potable"] is False  # Explains why DT predicted non-potable in screenshot
    assert dt_res["prob_non_potable"] == 0.8

    # 3. Gaussian Naive Bayes
    gnb_res = app.predict_sample(sample, "gaussian_nb")
    assert gnb_res is not None
    assert gnb_res["model_name"] == "Gaussian Naive Bayes"
    assert gnb_res["is_potable"] is True
    assert gnb_res["prob_potable"] > 0.90


def test_community_risk_engine_separates_chemical_from_ml():
    # Clean sample: all 9 parameters within normal limits
    clean_sample = {
        "ph": 7.20, "Hardness": 150.00, "Solids": 300.00,
        "Chloramines": 3.50, "Sulfate": 200.00, "Conductivity": 400.00,
        "Organic_carbon": 2.50, "Trihalomethanes": 40.00, "Turbidity": 0.50
    }
    
    # Even if ML model predicts 20% potable (80% unsafe)
    risk_info = app.calculate_community_risk(clean_sample, prob_potable=0.20)
    
    # Chemical penalty MUST be 0.0 out of 60
    assert risk_info["chem_penalty"] == 0.0
    # ML risk should be 0.40 * 80 = 32.0 out of 40
    assert risk_info["ml_risk"] == 32.0
    assert risk_info["score"] == 32.0
    
    # CRITICAL: Advisory MUST NOT claim guideline variance when penalty is 0!
    assert "guideline variance" not in risk_info["advisory"].lower()
    assert "STATISTICAL DISCREPANCY" in risk_info["advisory"]
    assert "Chemical Penalty: 0.0/60" in risk_info["advisory"]


def test_missing_sulfate_imputation_and_flagging():
    missing_sample = app.PRESET_SAMPLES["🏔️ Untreated Highland Spring (Missing Sulfate)"]
    res = app.predict_sample(missing_sample, "random_forest")
    assert res is not None
    assert "Sulfate" in res["imputed_features"]
    
    # Pipeline still successfully predicts without crashing
    assert res["pred"] in [0, 1]
    
    # Audit recognizes it as imputed
    risk_info = app.calculate_community_risk(missing_sample, res["prob_potable"])
    sulfate_audit = next(a for a in risk_info["audits"] if "Sulfate" in a["label"])
    assert sulfate_audit["badge"] == "⚠️ Imputed"
    assert sulfate_audit["is_violation"] is False


def test_radar_chart_has_three_traces_and_boundaries():
    sample = {
        "ph": 7.20, "Hardness": 150.00, "Solids": 300.00,
        "Chloramines": 3.50, "Sulfate": 200.00, "Conductivity": 400.00,
        "Organic_carbon": 2.50, "Trihalomethanes": 40.00, "Turbidity": 0.50
    }
    fig = app.create_radar_chart(sample)
    assert len(fig.data) == 3
    trace_names = [t.name for t in fig.data]
    assert "Upper WHO Safe Limit (100%)" in trace_names
    assert "Lower WHO Permissible Bound" in trace_names
    assert "Observed Sample (%)" in trace_names


def test_advisories_contain_no_boiling_for_chemical_hazards():
    # Acidic runoff with extreme chemical contamination
    contaminated_sample = app.PRESET_SAMPLES["☢️ Acidic Runoff with High Organic Matter"]
    risk_info = app.calculate_community_risk(contaminated_sample, prob_potable=0.05)
    
    # Must NOT recommend boiling as a solution to chemical contamination
    adv = risk_info["advisory"].lower()
    assert "boiling does not remove chemical" in adv
    assert "alternative verified" in adv


def test_risk_gauge_renders():
    fig = app.create_risk_gauge(32.0, "MODERATE RISK", "#fcbf49")
    assert fig is not None
    assert fig.data[0].value == 32.0
