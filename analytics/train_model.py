"""
Feature engineering + early-warning classifier training
Project: THA_002 - Macro-Energy Risk Early-Warning Classifier (Repo 2/3)

Target definition — "elevated risk" proxy:
    1 if Risk_Classification in {Substandard, Doubtful, Loss}
    1 if Risk_Classification == Watch AND Days_Past_Due >= 20
      (i.e. within 10 days of crossing into Substandard per the SOP's
      31-day threshold -- see database/schema_extension.sql)
    0 otherwise

This is a PROXY target, not a true migration label. cleaned_credit_matrix.csv
is a single snapshot (no repeat observations per loan), so "will this loan
migrate to a worse bucket" cannot be learned directly yet -- see the panel-
data gap called out in repo 1's README. This proxy captures "already bad or
about to be" from one photograph, which is the honest version of this
project buildable on today's data.

Days_Past_Due is used to BUILD the label, not as a model feature -- that
would leak the answer into the input. Repayment_Rate, Principal_Loan_KES,
and the phygital + macro layers are the actual predictors.

Run: python analytics/train_model.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib


def build_feature_table(data_dir: str = "data") -> pd.DataFrame:
    matrix = pd.read_csv(f"{data_dir}/cleaned_credit_matrix.csv")
    phygital = pd.read_csv(f"{data_dir}/phygital_telemetry_synthetic.csv")

    df = matrix.merge(phygital, on="Member_ID", how="left")

    # Target (see module docstring)
    df["elevated_risk"] = (
        df["Risk_Classification"].isin(["Substandard", "Doubtful", "Loss"])
        | ((df["Risk_Classification"] == "Watch") & (df["Days_Past_Due"] >= 20))
    ).astype(int)

    # Latest macro snapshot as a scalar context feature (see kenya_macro_indicators.csv)
    macro = pd.read_csv(f"{data_dir}/kenya_macro_indicators.csv")
    latest = macro.dropna(subset=["diesel_price_kes_per_litre"]).iloc[-1]
    df["macro_inflation_yoy_pct"] = latest["inflation_yoy_pct"]
    df["macro_diesel_price_kes"] = latest["diesel_price_kes_per_litre"]

    return df


FEATURES = [
    "Repayment_Rate",
    "Principal_Loan_KES",
    "branch_visits_90d",
    "avg_queue_wait_min",
    "digital_sessions_30d",
    "days_since_last_branch_visit",
    "macro_inflation_yoy_pct",
    "macro_diesel_price_kes",
]


def train(save_path: str = "watchlist_model.joblib"):
    df = build_feature_table()
    X = df[FEATURES]
    y = df["elevated_risk"]

    print(f"Rows: {len(df)} | Positive class (elevated risk): {y.sum()} ({y.mean()*100:.1f}%)")
    print("NOTE: small-N (250 rows, 16 positives). Metrics below are indicative, not production-grade.")
    print()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=4, min_samples_leaf=3,
        class_weight="balanced", random_state=42
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]

    print("--- Held-out test set (n={}) ---".format(len(y_test)))
    print(classification_report(y_test, preds, zero_division=0))
    print("Confusion matrix [ [TN FP] [FN TP] ]:")
    print(confusion_matrix(y_test, preds))
    try:
        print(f"ROC-AUC: {roc_auc_score(y_test, proba):.3f}")
    except ValueError:
        print("ROC-AUC: undefined (test set had only one class present)")

    print()
    print("--- 5-fold cross-validated ROC-AUC on full data (more stable read given small N) ---")
    cv_scores = cross_val_score(clf, X, y, cv=5, scoring="roc_auc")
    print(f"Fold scores: {np.round(cv_scores, 3)}")
    print(f"Mean: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

    print()
    print("--- Feature importances (Gini) ---")
    importances = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print(importances.round(3).to_string())

    joblib.dump(clf, save_path)
    print(f"\nModel saved to {save_path}")
    return clf, df


if __name__ == "__main__":
    train()
