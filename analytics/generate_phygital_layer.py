"""
Synthetic phygital telemetry generator
Project: THA_002 - Macro-Energy Risk Early-Warning Classifier (Repo 2/3)

This is the ONE deliberately synthetic input in this repo. It exists to prove
the convergence path: repo 1 (THA_001) already has branch_telemetry and
digital_logs tables in its schema, keyed by member_id. Once RUPSA is
capturing that data for real, this script is deleted and the feature
pipeline in feature_engineering.py reads straight from repo 1's database
instead. Every column here maps 1:1 onto a real repo-1 table/column so the
swap is a data-source change, not a redesign.

Run: python analytics/generate_phygital_layer.py
"""

import numpy as np
import pandas as pd

np.random.seed(7)


def generate_phygital_layer(member_ids: list[str], elevated_risk: np.ndarray) -> pd.DataFrame:
    """elevated_risk: 0/1 array aligned to member_ids. Used only to inject a
    modest, DOCUMENTED correlation (disengagement tends to precede default,
    a well-established pattern in churn/credit literature) so the demo
    pipeline demonstrates a plausible signal rather than pure noise. This is
    a synthetic assumption, not a measured one -- it must be re-validated
    against real telemetry before being trusted operationally."""
    n = len(member_ids)
    risk_shift = elevated_risk * 1  # 1 = at-risk members skew more disengaged

    df = pd.DataFrame({
        "Member_ID": member_ids,
        "branch_visits_90d": np.clip(np.random.poisson(2.2 - 1.0 * risk_shift, n), 0, None),
        "avg_queue_wait_min": np.round(np.random.gamma(2.0, 4.0, n), 1),
        "digital_sessions_30d": np.clip(np.random.poisson(6.5 - 3.0 * risk_shift, n), 0, None),
        "days_since_last_branch_visit": np.clip(
            np.random.randint(1, 120, n) + risk_shift * np.random.randint(20, 80, n), 1, 365
        ),
    })
    return df


if __name__ == "__main__":
    matrix = pd.read_csv("data/cleaned_credit_matrix.csv")
    elevated = (
        matrix["Risk_Classification"].isin(["Substandard", "Doubtful", "Loss"])
        | ((matrix["Risk_Classification"] == "Watch") & (matrix["Days_Past_Due"] >= 20))
    ).astype(int).values
    layer = generate_phygital_layer(matrix["Member_ID"].tolist(), elevated)
    layer.to_csv("data/phygital_telemetry_synthetic.csv", index=False)
    print(f"Generated synthetic phygital layer for {len(layer)} members -> data/phygital_telemetry_synthetic.csv")
    print(f"Elevated-risk members in this batch: {elevated.sum()} / {len(elevated)}")
