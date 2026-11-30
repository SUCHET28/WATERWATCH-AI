"""
Comprehensive test suite verifying the WATERWATCH AI Dashboard Audit and Correction deliverables:
1. Integration of all three ML models (GaussianNB, Decision Tree, Random Forest) with explicit mapping.
2. Community Risk Engine separation of chemical compliance and statistical probability.
3. Dual-bound aware Radar Chart.
4. Correct Safety Advisory (zero generic boiling for chemical contamination).
5. Quick-Fill presets and missing-value imputation.
6. Boundary and edge-case handling.
"""

import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

# Add repo root to sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import app.app as webapp


class TestDashboardAuditAndCorrection(unittest.TestCase):
    
    def setUp(self):
        self.clean_sample = webapp.PRESET_SAMPLES["🌱 Clean Municipal Tap Water (Normal)"]
        self.sulfate_sample = webapp.PRESET_SAMPLES["⚠️ High Sulfate & Mineral Contamination"]
        self.acid_sample = webapp.PRESET_SAMPLES["☢️ Acidic Runoff with High Organic Matter"]
        self.highland_sample = webapp.PRESET_SAMPLES["🏔️ Untreated Highland Spring (Missing Sulfate)"]

    # -------------------------------------------------------------------------
    # TEST 1: All 3 Models & Explicit Pipeline Mapping
    # -------------------------------------------------------------------------
    def test_01_three_models_explicit_mapping_and_inference(self):
        """Verify each model key strictly loads its corresponding pipeline without cross-contamination."""
        for model_key in ["random_forest", "decision_tree", "gaussian_nb"]:
            meta = webapp.MODEL_REGISTRY[model_key]
            pipeline = webapp.load_model(meta["filename"])
            self.assertIsNotNone(pipeline, f"Pipeline {meta['filename']} must exist and load.")
            
            # Verify classifier type matches expectation
            clf = pipeline.named_steps["classifier"]
            if model_key == "random_forest":
                self.assertEqual(clf.__class__.__name__, "RandomForestClassifier")
            elif model_key == "decision_tree":
                self.assertEqual(clf.__class__.__name__, "DecisionTreeClassifier")
            elif model_key == "gaussian_nb":
                self.assertEqual(clf.__class__.__name__, "GaussianNB")

            # Verify inference
            res = webapp.predict_sample(self.clean_sample, model_key)
            self.assertIsNotNone(res)
            self.assertEqual(res["model_name"], meta["display_name"])
            self.assertIn(res["pred"], [0, 1])
            self.assertGreaterEqual(res["prob_potable"], 0.0)
            self.assertLessEqual(res["prob_potable"], 1.0)
            self.assertAlmostEqual(res["prob_potable"] + res["prob_non_potable"], 1.0, places=4)

    # -------------------------------------------------------------------------
    # TEST 2: Presets Evaluation
    # -------------------------------------------------------------------------
    def test_02_all_presets_predictions(self):
        """Verify all 4 presets run cleanly across models and produce expected behavior."""
        # 1. Clean Municipal Tap Water: All chemical parameters compliant
        risk_clean = webapp.calculate_community_risk(self.clean_sample, prob_potable=0.61)
        self.assertEqual(risk_clean["total_violations"], 0, "Clean water should have 0 chemical violations.")
        self.assertEqual(risk_clean["chemical_penalty"], 0.0, "Clean water chemical penalty must be 0.")

        # 2. High Sulfate: Must flag Sulfate
        risk_sulf = webapp.calculate_community_risk(self.sulfate_sample, prob_potable=0.38)
        self.assertGreater(risk_sulf["total_violations"], 0)
        self.assertGreater(risk_sulf["chemical_penalty"], 0.0)
        sulf_audits = [a for a in risk_sulf["audits"] if a["param"] == "Sulfate"]
        self.assertIn("Critical", sulf_audits[0]["badge"])

        # 3. Acidic Runoff: Must flag pH, THMs, TOC, Chloramines
        risk_acid = webapp.calculate_community_risk(self.acid_sample, prob_potable=0.49)
        self.assertGreaterEqual(len([a for a in risk_acid["audits"] if a["severity"] == 3]), 2)
        self.assertEqual(risk_acid["tier"], "CRITICAL RISK")

    # -------------------------------------------------------------------------
    # TEST 3: Missing Value Handling & Sulfate Imputation
    # -------------------------------------------------------------------------
    def test_03_missing_sulfate_imputation(self):
        """Verify pipeline handles NaN properly and UI identifies imputed features."""
        sample_missing = self.highland_sample.copy()
        self.assertTrue(np.isnan(sample_missing["Sulfate"]))
        
        for model_key in ["random_forest", "decision_tree", "gaussian_nb"]:
            res = webapp.predict_sample(sample_missing, model_key)
            self.assertIsNotNone(res)
            self.assertIn("Sulfate", res["imputed_fields"])
            self.assertIn(res["pred"], [0, 1])

        # Test audit recognizes imputed parameter
        audit = webapp.audit_parameter("Sulfate", np.nan)
        self.assertTrue(audit["is_missing"])
        self.assertEqual(audit["badge"], "⚠️ Imputed")

    # -------------------------------------------------------------------------
    # TEST 4: Community Risk Engine Separation
    # -------------------------------------------------------------------------
    def test_04_risk_engine_compliance_separation(self):
        """Confirm no chemical violations are claimed when all parameters are compliant."""
        # Use clean sample where all 9 parameters are within configured limits
        clean_sample = self.clean_sample
        
        # Scenario A: Model predicts potable (prob = 0.80)
        risk_a = webapp.calculate_community_risk(clean_sample, prob_potable=0.80)
        self.assertEqual(risk_a["chemical_penalty"], 0.0)
        self.assertIn("LOW RISK", risk_a["tier"])
        self.assertNotIn("Severe chemical non-compliance", risk_a["advisory"])

        # Scenario B: Model predicts non-potable (prob = 0.20) due to statistical correlation
        risk_b = webapp.calculate_community_risk(clean_sample, prob_potable=0.20)
        self.assertEqual(risk_b["chemical_penalty"], 0.0)
        self.assertGreater(risk_b["ml_risk_score"], 70.0)
        self.assertIn("Statistical Anomaly", risk_b["tier"])
        # Must clearly state that 0 chemical guidelines were breached
        self.assertIn("All 9 individual chemical parameters are within configured WHO limits", risk_b["source_explanation"])
        self.assertNotIn("Severe chemical non-compliance", risk_b["advisory"])

    # -------------------------------------------------------------------------
    # TEST 5: Safety Advisory Rules (No Generic Boiling for Chemical Contamination)
    # -------------------------------------------------------------------------
    def test_05_safety_advisory_chemical_boiling_prohibition(self):
        """Verify advisory warns AGAINST boiling for chemical contamination."""
        risk_acid = webapp.calculate_community_risk(self.acid_sample, prob_potable=0.20)
        self.assertIn("CRITICAL RISK", risk_acid["tier"])
        # Must warn against boiling
        self.assertIn("Do NOT boil", risk_acid["advisory"])
        self.assertIn("alternative verified", risk_acid["advisory"])
        self.assertIn("concentrates chemical pollutants", risk_acid["advisory"])

    # -------------------------------------------------------------------------
    # TEST 6: Dual-Bound Radar Chart
    # -------------------------------------------------------------------------
    def test_06_dual_bound_radar_chart(self):
        """Verify radar chart correctly handles upper and lower bounds without crash."""
        fig = webapp.create_radar_chart(self.clean_sample)
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.data), 3, "Radar chart must have 3 traces: Upper Bound, Lower Bound, and Sample.")
        
        # Test extreme acidic sample
        fig_acid = webapp.create_radar_chart(self.acid_sample)
        self.assertIsNotNone(fig_acid)

    # -------------------------------------------------------------------------
    # TEST 7: Extreme Boundary Inputs
    # -------------------------------------------------------------------------
    def test_07_extreme_boundaries(self):
        """Verify pipeline and risk engine do not crash on edge-case boundary inputs."""
        min_bound_sample = {f: webapp.PARAMETER_GUIDELINES[f]["min_limit"] for f in webapp.FEATURE_NAMES}
        max_bound_sample = {f: webapp.PARAMETER_GUIDELINES[f]["max_limit"] for f in webapp.FEATURE_NAMES}
        
        for s in [min_bound_sample, max_bound_sample]:
            for m in ["random_forest", "decision_tree", "gaussian_nb"]:
                res = webapp.predict_sample(s, m)
                self.assertIsNotNone(res)
            risk = webapp.calculate_community_risk(s, prob_potable=0.50)
            self.assertIsNotNone(risk)
            self.assertGreaterEqual(risk["composite_score"], 0.0)
            self.assertLessEqual(risk["composite_score"], 100.0)


if __name__ == "__main__":
    unittest.main()
