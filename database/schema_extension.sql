-- ============================================================
-- THA_002 — Macro-Energy Risk Early-Warning: Schema Extension
-- Repo 2 of 3. ASSUMES repo 1's database/schema.sql has already
-- been applied to this database — this file only ADDS to it.
-- Convergence point: this extension reads members/loan_portfolio
-- from repo 1, and its watchlist_output table is what repo 3
-- (Credit Committee Decision Support) will JOIN against.
-- ============================================================

USE rupsa_rpip;   -- same database repo 1 created

-- Panel-data capture: a periodic snapshot of each loan's classification.
-- THIS is the table that closes the gap called out in repo 1's README —
-- once this is populated monthly, true bucket-migration modeling becomes
-- possible (today's model uses a same-snapshot proxy target instead).
CREATE TABLE IF NOT EXISTS risk_snapshots (
    snapshot_id INT AUTO_INCREMENT PRIMARY KEY,
    loan_id INT NOT NULL,
    snapshot_date DATE NOT NULL,
    days_past_due INT NOT NULL,
    risk_category ENUM('Performing','Watch','Substandard','Doubtful','Loss') NOT NULL,
    repayment_rate DECIMAL(5,4),
    FOREIGN KEY (loan_id) REFERENCES loan_portfolio(loan_id) ON DELETE CASCADE,
    UNIQUE KEY uq_loan_snapshot (loan_id, snapshot_date)
);

-- Real Kenya macro indicators (see data/kenya_macro_indicators.csv for the
-- sourced values already loaded — EPRA fuel prices, KNBS inflation).
CREATE TABLE IF NOT EXISTS macro_indicators (
    month DATE PRIMARY KEY,          -- store as first-of-month
    inflation_yoy_pct DECIMAL(5,2),
    diesel_price_kes_per_litre DECIMAL(6,2),
    petrol_price_kes_per_litre DECIMAL(6,2),
    kerosene_price_kes_per_litre DECIMAL(6,2),
    source_note VARCHAR(200)
);

-- Model output: this repo's deliverable. member_id/loan_id are the FKs that
-- let repo 3 join a member's macro-risk read against their LoanCompass read
-- in one query -- the literal "meeting point" of the three-repo portfolio.
CREATE TABLE IF NOT EXISTS watchlist_output (
    watchlist_id INT AUTO_INCREMENT PRIMARY KEY,
    member_id INT NOT NULL,
    loan_id INT,
    risk_score DECIMAL(5,2) NOT NULL,        -- 0-100, higher = more urgent
    risk_category ENUM('Performing','Watch','Substandard','Doubtful','Loss'),
    top_drivers VARCHAR(300),                 -- SHAP top-3, human readable
    capital_at_risk_kes DECIMAL(12,2),
    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (member_id) REFERENCES members(member_id) ON DELETE CASCADE,
    FOREIGN KEY (loan_id) REFERENCES loan_portfolio(loan_id) ON DELETE CASCADE,
    INDEX idx_risk_score (risk_score)
);
