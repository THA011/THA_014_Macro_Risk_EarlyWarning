# THA_002 — Macro-Energy Risk Early-Warning Classifier

**Author:** Mwatha Maina (Zacheas Mwatha Maina) · RUPSA Regulated NWDT Sacco Ltd
**Repo 2 of 3.** Flags which loan accounts are likely already in trouble or about to cross into a worse SASRA bucket, ranks them by capital at risk, and explains each flag with SHAP. Built to converge with Repo 1, not sit next to it.

## The convergence point (read this first)

This isn't three separate projects that happen to share a SACCO. They're built to meet:

- **Repo 1 (Phygital SACCO Transformation Platform)** already has `branch_telemetry` and `digital_logs` tables in its schema, tracking exactly the physical-check-in and digital-engagement signals this repo's model runs on. Repo 1 collects the phygital data; Repo 2 consumes it.
- **Repo 2 (this repo)** turns that telemetry — plus real loan data and real Kenyan macro conditions — into a ranked, explained watchlist with a `member_id`/`loan_id` key.
- **Repo 3 (Credit Committee Decision Support, hinted below)** is the literal meeting point: one workspace that joins this repo's "who's about to get worse" read against LoanCompass's "who should we grow with" read, on those same keys.

`database/schema_extension.sql` is written as an *extension* of Repo 1's `schema.sql` — same database, additive tables, explicit foreign keys back to `members` and `loan_portfolio`. Repo 3 doesn't need a new schema, just JOINs across what Repo 1 and Repo 2 already built.

## What it does

1. Takes RUPSA's real 250-loan anonymized credit matrix
2. Merges in phygital telemetry (branch visits, digital sessions, queue time)
3. Merges in real Kenyan macro data (EPRA fuel prices, KNBS inflation)
4. Trains a classifier for an "elevated risk" proxy target
5. Explains every flagged member with SHAP
6. Serves it all through a FastAPI watchlist endpoint and a browser dashboard

## Try it in 10 seconds

Open `demo/index.html` in any browser — the real model output is already embedded (16-member watchlist, KES 1.8M capital at risk, feature importance, real macro chart). Read the yellow caveat box on that page before trusting any number — it's the same honesty this README leads with.

## Repo structure

```
THA_002_Macro_Risk_EarlyWarning/
├── data/
│   ├── cleaned_credit_matrix.csv            # Real, anonymized, 250 loans (RUPSA)
│   ├── kenya_macro_indicators.csv           # Real, cited: EPRA fuel prices + KNBS inflation
│   ├── phygital_telemetry_synthetic.csv     # SYNTHETIC — stand-in for Repo 1's telemetry tables
│   └── watchlist_with_explanations.csv      # Output of the pipeline below
├── database/schema_extension.sql            # Extends Repo 1's schema — the convergence file
├── analytics/
│   ├── generate_phygital_layer.py           # Builds the synthetic stand-in (documented, replaceable)
│   ├── train_model.py                       # Feature engineering + RandomForest training
│   └── explain.py                           # SHAP explanations -> watchlist CSV
├── api/app.py                               # FastAPI: /watchlist, /watchlist/{member_id}, /watchlist-summary
├── demo/index.html                          # Standalone interactive dashboard
├── requirements.txt
└── .github/workflows/ci.yml                 # Re-runs the full pipeline on every push
```

## Run it

```bash
pip install -r requirements.txt
python analytics/generate_phygital_layer.py   # -> data/phygital_telemetry_synthetic.csv
python analytics/train_model.py               # trains + reports real metrics
python analytics/explain.py                   # -> data/watchlist_with_explanations.csv
uvicorn api.app:app --reload --port 8001       # http://localhost:8001/docs
```

## Real data grounding

| In the repo | Source |
|---|---|
| 250-loan credit matrix (Repayment_Rate, Days_Past_Due, Risk_Classification, Principal) | RUPSA's real anonymized portfolio data (`cleaned_credit_matrix.csv`, already scrubbed of names/phones before this project touched it) |
| SASRA classification thresholds used to build the proxy target | RUPSA Credit & Loan Management SOP Manual (same source as Repo 1's `risk_classification_reference` table) |
| Diesel/petrol/kerosene prices, Mar–Jul 2026 | EPRA monthly pump-price reviews (Business Daily, Kenyans.co.ke, The Star, People Daily reporting on the official EPRA releases) |
| Inflation, Jun 2025–Jul 2026 (Jan–Feb 2026 gap not yet sourced) | KNBS Consumer Price Index & Inflation Reports |

**What's synthetic and why:** the phygital telemetry (`branch_visits_90d`, `digital_sessions_30d`, `days_since_last_branch_visit`, `avg_queue_wait_min`). Repo 1's `branch_telemetry` and `digital_logs` tables exist but aren't populated with real operational data yet. `generate_phygital_layer.py` fills that gap with a documented, mildly-correlated synthetic layer so the *pipeline* can be built and proven end-to-end now — every column maps 1:1 to a real Repo-1 table/column (see the comments in that file), so swapping synthetic for real later is a data-source change, not a redesign.

## Model results — read them the way they should be read

- **N=250, 16 positives (6.4%).** Every metric below is indicative, not production-grade.
- **5-fold CV ROC-AUC: 0.881 (± 0.060).** Held-out test AUC: 0.873.
- **Feature importance is dominated by the synthetic layer:** `digital_sessions_30d` (29%), `days_since_last_branch_visit` (26%), `branch_visits_90d` (23%) — 78% of the model's signal, combined, from data that doesn't exist yet operationally. `Repayment_Rate` (real) contributes 10%.
- **The macro features contribute 0%.** Not a bug — `macro_inflation_yoy_pct` and `macro_diesel_price_kes` are constant across all 250 rows because this is one snapshot in time. They can't have within-sample predictive power until there's a time-varying panel where the macro value actually differs by observation. This is the same panel-data gap flagged in Repo 1's README, showing up concretely in a real feature-importance table instead of just as a warning.
- **The honest read:** this repo proves the pipeline — feature engineering, training, SHAP, API, dashboard — works end-to-end on real portfolio data. The *predictive lift* claimed right now is mostly borrowed from synthetic data. Two things fix that, in order: (1) Repo 1's telemetry tables start filling with real check-ins/digital sessions, (2) `risk_snapshots` (in `schema_extension.sql`) accumulates monthly so the macro features get real variance to learn from.

## What was fixed / upgraded vs. the original ARIMA(2,1,1) framing

The version of this project referenced early on used a univariate ARIMA(2,1,1) loan-volume forecast — no macro variable ever entered that model, despite the project's own pitch being about macro-driven risk. This repo replaces that with a classifier that actually takes macro and phygital signals as inputs (even though, honestly, the macro signal is inert until panel data exists — see above). That's a real architecture upgrade, not just a relabeling.

---

## Hint — Repo 3: Credit Committee Decision Support

The actual convergence deliverable. One workspace, two joined reads:

- **From this repo:** `watchlist_output` — who's elevated-risk, how urgent, why (SHAP), how much capital
- **From LoanCompass:** borrowing propensity, recommended product, recommended amount
- **The join:** `member_id` — every table in both repos already carries it

A credit committee should be able to pull up one member and see, side by side: "this account is trending toward Substandard (Repo 2) AND is a strong candidate for a Super Loan top-up (LoanCompass)" — which is a genuinely different decision than seeing either signal alone. That contradiction-resolution (grow here vs. protect here) is the actual product. Build order: once Repo 3 starts, the fastest path is a single SQL view joining `watchlist_output` to LoanCompass's output table, surfaced in a Streamlit or HTML dashboard reusing the visual language already established across Repos 1 and 2.
