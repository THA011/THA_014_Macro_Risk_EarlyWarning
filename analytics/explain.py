"""
SHAP explainability for the watchlist model
Project: THA_002 - Macro-Energy Risk Early-Warning Classifier (Repo 2/3)

Run: python analytics/explain.py
Produces data/watchlist_with_explanations.csv — one row per member currently
flagged elevated-risk, with the top-3 SHAP-driving features per row. This is
what api/app.py serves at /watchlist and what demo/index.html renders.
"""

import numpy as np
import pandas as pd
import shap
import joblib

from train_model import build_feature_table, FEATURES


def run_explanations(model_path: str = "watchlist_model.joblib", top_k: int = 3):
    clf = joblib.load(model_path)
    df = build_feature_table()
    X = df[FEATURES]

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X)

    # RandomForestClassifier binary output: shap_values is [class0, class1] or (n, features, classes)
    if isinstance(shap_values, list):
        sv = shap_values[1]
    elif shap_values.ndim == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    proba = clf.predict_proba(X)[:, 1]
    df["risk_score"] = np.round(proba * 100, 1)

    top_reasons = []
    for i in range(len(df)):
        row_shap = pd.Series(sv[i], index=FEATURES).sort_values(key=abs, ascending=False)
        reasons = [f"{feat} ({'+' if val > 0 else ''}{val:.3f})" for feat, val in row_shap.head(top_k).items()]
        top_reasons.append("; ".join(reasons))
    df["top_drivers"] = top_reasons

    watchlist = df[df["elevated_risk"] == 1].sort_values("risk_score", ascending=False)
    out_cols = ["Member_ID", "risk_score", "Risk_Classification", "Days_Past_Due",
                "Principal_Loan_KES", "top_drivers"]
    watchlist[out_cols].to_csv("data/watchlist_with_explanations.csv", index=False)

    print(f"Watchlist: {len(watchlist)} members flagged elevated-risk (of {len(df)} total)")
    print(f"Capital at risk (sum of principal on watchlist): KES {watchlist['Principal_Loan_KES'].sum():,.0f}")
    print(watchlist[out_cols].head(10).to_string(index=False))
    return watchlist


if __name__ == "__main__":
    run_explanations()
