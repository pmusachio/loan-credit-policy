-- =============================================================================
-- Vendor-Neutral ANSI / PostgreSQL / DuckDB DDL:
-- Asynchronous Observer Log-and-Wait & Right-Censoring-Safe CME View (Etapa 6/7)
-- =============================================================================

CREATE TABLE IF NOT EXISTS predictions_log_and_wait (
    request_key          VARCHAR(128) NOT NULL,
    timestamp_utc        TIMESTAMP    NOT NULL,
    model_version        VARCHAR(64)  NOT NULL,
    model_sha256         CHAR(64)     NOT NULL,
    routing_variant      VARCHAR(32)  NOT NULL,
    exploration_holdout  BOOLEAN      NOT NULL,
    propensity_score_p   DOUBLE PRECISION NOT NULL,
    raw_inputs_json      TEXT         NOT NULL,
    pd_calibrated        DOUBLE PRECISION NOT NULL,
    expected_loss_usd    DOUBLE PRECISION NOT NULL,
    ir_min_causal        DOUBLE PRECISION NOT NULL,
    recommended_int_rate DOUBLE PRECISION NOT NULL,
    policy_decision      VARCHAR(64)  NOT NULL,
    latency_ms           DOUBLE PRECISION NOT NULL,
    fallback_triggered   BOOLEAN      NOT NULL,
    guardrail_intercepted BOOLEAN     NOT NULL,
    PRIMARY KEY (request_key, timestamp_utc)
);

CREATE TABLE IF NOT EXISTS ground_truth_outcomes (
    request_key          VARCHAR(128) PRIMARY KEY,
    origination_ts       TIMESTAMP    NOT NULL,
    maturity_months      INTEGER      NOT NULL,
    resolved_ts          TIMESTAMP,
    default_outcome      SMALLINT,
    total_pymnt          DOUBLE PRECISION,
    recoveries           DOUBLE PRECISION,
    hardship_proxy_flag  BOOLEAN
);

-- Strict Maturation-Safe View preventing Right-Censoring Leakage in CME & Continual Training
CREATE OR REPLACE VIEW vw_matured_cme_cohort AS
SELECT
    p.*,
    g.default_outcome,
    g.total_pymnt,
    g.recoveries,
    g.hardship_proxy_flag,
    LEAST(1.0 / GREATEST(p.propensity_score_p, 0.0001), 10.0) AS ipw_weight
FROM predictions_log_and_wait AS p
INNER JOIN ground_truth_outcomes AS g
    ON p.request_key = g.request_key
WHERE g.default_outcome IS NOT NULL
  AND CURRENT_TIMESTAMP >= (g.origination_ts + (g.maturity_months || ' months')::INTERVAL);
