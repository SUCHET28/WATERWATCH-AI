"""
Regression Tests for Batch CSV Validation & Model Explainability Helpers.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import app


def test_batch_evaluation_valid_20_samples_across_all_models():
    ds = pd.read_csv(ROOT / "data" / "raw" / "water_potability.csv").sample(n=20, random_state=42)
    for model_key in ["random_forest", "decision_tree", "gaussian_nb"]:
        res = app.evaluate_batch_dataframe(ds, model_key)
        assert len(res) == 20
        assert set(res["Potability_Prediction"]).issubset({"Potable", "Non-Potable"})
        assert "Guideline_Status" in res.columns
        assert "OOD_Input_Flag" in res.columns
        assert np.allclose(res["Potable_Probability"] + res["NonPotable_Probability"], 1.0, atol=1e-2)


def test_batch_evaluation_rejects_empty_missing_and_invalid():
    ds = pd.read_csv(ROOT / "data" / "raw" / "water_potability.csv").head(3)

    with pytest.raises(ValueError, match="0 rows"):
        app.evaluate_batch_dataframe(ds.iloc[:0], "random_forest")

    with pytest.raises(ValueError, match="missing required column"):
        app.evaluate_batch_dataframe(ds.drop(columns=["Sulfate"]), "random_forest")

    bad_str = ds.copy()
    bad_str["ph"] = bad_str["ph"].astype(object)
    bad_str.iloc[0, bad_str.columns.get_loc("ph")] = "bad_text"
    with pytest.raises(ValueError, match="non-numeric"):
        app.evaluate_batch_dataframe(bad_str, "random_forest")

    bad_inf = ds.copy()
    bad_inf.iloc[0, bad_inf.columns.get_loc("Solids")] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        app.evaluate_batch_dataframe(bad_inf, "random_forest")


def test_model_feature_explanation_all_models():
    sample = app.PRESET_SAMPLES["🌱 Clean Municipal Tap Water (Normal)"]
    for model_key in ["random_forest", "decision_tree", "gaussian_nb"]:
        expl = app.compute_model_feature_explanation(sample, model_key)
        assert expl is not None
        assert len(expl["rows"]) == 9
        assert all(np.isfinite(r["Score"]) for r in expl["rows"])
        if model_key in ("random_forest", "decision_tree"):
            assert np.isclose(sum(r["Score"] for r in expl["rows"]), 1.0)
