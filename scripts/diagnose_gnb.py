"""
WATERWATCH AI — Gaussian Naive Bayes Diagnostic Tool

Reproduces and inspects GNB predictions for any user-supplied 9-feature water sample.
Compares local `models/gaussian_nb_pipeline.joblib` inference against `app.predict_sample()`,
displays class ordering, class probabilities, imputed & scaled values, per-feature log-likelihood
contributions, and out-of-distribution (OOD) checks.

Usage example:
    python scripts/diagnose_gnb.py --ph 7.2 --Hardness 150 --Solids 300 --Chloramines 3.5 \
        --Sulfate 200 --Conductivity 400 --Organic_carbon 2.5 --Trihalomethanes 40 --Turbidity 0.5
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "app"))

FEATURE_NAMES = [
    "ph", "Hardness", "Solids", "Chloramines",
    "Sulfate", "Conductivity", "Organic_carbon",
    "Trihalomethanes", "Turbidity",
]


def diagnose_sample(sample_dict: dict, model_path: Path = ROOT_DIR / "models" / "gaussian_nb_pipeline.joblib") -> dict:
    """Run local GNB pipeline diagnostics and compare against app.predict_sample."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    pipe = joblib.load(model_path)
    imp = pipe.named_steps["imputer"]
    scaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["classifier"]

    df_sample = pd.DataFrame([{f: sample_dict.get(f, np.nan) for f in FEATURE_NAMES}])

    # Step-by-step preprocessing
    x_imputed = imp.transform(df_sample)
    x_scaled = scaler.transform(x_imputed)

    # Local pipeline prediction
    pred_local = int(pipe.predict(df_sample)[0])
    proba_local = pipe.predict_proba(df_sample)[0]

    # Per-feature Gaussian log-likelihood ratio: log P(x_i | y=1) - log P(x_i | y=0)
    log_lik_0 = -0.5 * (np.log(2.0 * np.pi * clf.var_[0]) + ((x_scaled[0] - clf.theta_[0]) ** 2) / clf.var_[0])
    log_lik_1 = -0.5 * (np.log(2.0 * np.pi * clf.var_[1]) + ((x_scaled[0] - clf.theta_[1]) ** 2) / clf.var_[1])
    log_lik_diff = log_lik_1 - log_lik_0
    prior_log_diff = float(np.log(clf.class_prior_[1]) - np.log(clf.class_prior_[0]))

    # Compare with Streamlit app inference function
    import app as streamlit_app
    app_res = streamlit_app.predict_sample(sample_dict, model_key="gaussian_nb")
    validation = streamlit_app.validate_and_check_ood(sample_dict)

    return {
        "feature_names_in": list(getattr(pipe, "feature_names_in_", FEATURE_NAMES)),
        "classes": [int(c) for c in clf.classes_],
        "local_pred": pred_local,
        "local_prob_0": float(proba_local[0]),
        "local_prob_1": float(proba_local[1]),
        "app_pred": app_res["pred"],
        "app_prob_0": app_res["prob_non_potable"],
        "app_prob_1": app_res["prob_potable"],
        "matches_app": bool(
            pred_local == app_res["pred"]
            and np.isclose(proba_local[0], app_res["prob_non_potable"])
            and np.isclose(proba_local[1], app_res["prob_potable"])
        ),
        "raw_input": {f: sample_dict.get(f, np.nan) for f in FEATURE_NAMES},
        "imputed_input": {f: float(v) for f, v in zip(FEATURE_NAMES, x_imputed[0])},
        "scaled_input": {f: float(v) for f, v in zip(FEATURE_NAMES, x_scaled[0])},
        "log_lik_diff_1_vs_0": {f: float(v) for f, v in zip(FEATURE_NAMES, log_lik_diff)},
        "prior_log_diff_1_vs_0": prior_log_diff,
        "ood_warnings": validation["ood_warnings"],
    }


def print_diagnosis(diag: dict) -> None:
    print("=" * 78)
    print("WATERWATCH AI — GAUSSIAN NAIVE BAYES SAMPLE DIAGNOSIS")
    print("=" * 78)
    print(f"Pipeline feature order : {diag['feature_names_in']}")
    print(f"Model classes_         : {diag['classes']}  (0 = Non-Potable, 1 = Potable)")
    print(f"Local Prediction       : {diag['local_pred']} ({'Potable' if diag['local_pred'] == 1 else 'Non-Potable'})")
    print(f"Local Probabilities    : P(0 / Non-Potable) = {diag['local_prob_0']:.6f}, P(1 / Potable) = {diag['local_prob_1']:.6f}")
    print(f"Streamlit App Pred     : {diag['app_pred']} (P0={diag['app_prob_0']:.6f}, P1={diag['app_prob_1']:.6f})")
    print(f"Local == Streamlit?    : {diag['matches_app']}")
    print(f"Class Prior Log-Odds   : {diag['prior_log_diff_1_vs_0']:+.4f} (favors Class 0 when negative)")
    print("\n--- Per-Feature Preprocessing & Log-Likelihood Contribution (Class 1 vs Class 0) ---")
    print(f"{'Feature':16s} | {'Raw':>10s} | {'Imputed':>10s} | {'Scaled(z)':>10s} | {'LLR(1 vs 0)':>12s}")
    print("-" * 72)
    for f in FEATURE_NAMES:
        raw_v = diag["raw_input"][f]
        raw_str = "NaN" if (raw_v is None or np.isnan(raw_v)) else f"{raw_v:.3f}"
        print(
            f"{f:16s} | {raw_str:>10s} | {diag['imputed_input'][f]:10.3f} | "
            f"{diag['scaled_input'][f]:+10.3f} | {diag['log_lik_diff_1_vs_0'][f]:+12.4f}"
        )
    if diag["ood_warnings"]:
        print("\n--- Out-of-Distribution Warnings ---")
        for w in diag["ood_warnings"]:
            print(f"  * {w}")
    else:
        print("\nAll inputs are within training-data distribution bounds.")


def main():
    parser = argparse.ArgumentParser(description="Diagnose a 9-feature sample with Gaussian Naive Bayes")
    for feat in FEATURE_NAMES:
        parser.add_argument(f"--{feat}", type=float, default=None, help=f"Value for {feat} (omit or pass nan for missing)")
    args = parser.parse_args()

    supplied = {f: getattr(args, f) for f in FEATURE_NAMES}
    if all(v is None for v in supplied.values()):
        print(
            "No sample values were supplied.\n"
            "Please provide the 9 input values (or at least the measured ones) via CLI flags, e.g.:\n"
            "  python scripts/diagnose_gnb.py --ph 7.2 --Hardness 150 --Solids 300 "
            "--Chloramines 3.5 --Sulfate 200 --Conductivity 400 "
            "--Organic_carbon 2.5 --Trihalomethanes 40 --Turbidity 0.5"
        )
        sys.exit(0)

    sample = {f: (np.nan if v is None else float(v)) for f, v in supplied.items()}
    diag = diagnose_sample(sample)
    print_diagnosis(diag)


if __name__ == "__main__":
    main()
