"""Stage 6 (Model Deployment): Cloud-Agnostic Zero-Skew Stateless API, Prometheus & Observer."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from loans_credit_policies.config import ProjectConfig, load_project_config
from loans_credit_policies.framing import (
    BANNED_BAD_CONTROLS_AND_COLLIDERS,
    compute_min_interest_rate,
    compute_price_installment,
)
from loans_credit_policies.modeling.predict import StatelessCreditPolicyBundle

logger = logging.getLogger(__name__)

REQ_COUNTER = Counter(
    "credit_policy_requests_total",
    "Total underwriting requests processed",
    ["slot", "fallback", "guardrail"],
)
LATENCY_HIST = Histogram(
    "credit_policy_latency_ms",
    "End-to-end underwriting latency in milliseconds",
    buckets=(5.0, 15.0, 30.0, 50.0, 75.0, 100.0, 120.0, 200.0, 500.0),
)


class LoanUnderwritingRequest(BaseModel):
    """Strict input payload contract (`Schema_Serving`) with Keyed Prediction `request_id`."""

    model_config = ConfigDict(extra="allow")

    request_id: str = Field(..., min_length=1, max_length=128)
    loan_amnt: float = Field(..., ge=500.0, le=50_000.0)
    term: int = Field(..., description="Contractual term in months (36 or 60)")
    int_rate: float = Field(..., gt=0.01, le=0.40)
    installment: float = Field(..., gt=1.0, le=3_000.0)
    fico_range_low: float = Field(..., ge=300.0, le=850.0)
    fico_range_high: float = Field(..., ge=300.0, le=855.0)
    annual_inc: float | None = Field(default=65_000.0, ge=0.0)
    dti: float | None = Field(default=16.0)
    revol_bal: float | None = Field(default=10_000.0, ge=0.0)
    revol_util: float | None = Field(default=0.45)
    open_acc: float | None = Field(default=10.0, ge=0.0)
    total_acc: float | None = Field(default=22.0, ge=0.0)
    mort_acc: float | None = Field(default=1.0, ge=0.0)
    inq_last_6mths: float | None = Field(default=0.0, ge=0.0)
    delinq_2yrs: float | None = Field(default=0.0, ge=0.0)
    earliest_cr_line: str | None = Field(default="Jan-2005")
    emp_length: str | None = Field(default="5 years")
    home_ownership: str | None = Field(default="MORTGAGE")
    verification_status: str | None = Field(default="Verified")
    purpose: str | None = Field(default="debt_consolidation")
    initial_list_status: str | None = Field(default="w")
    application_type: str | None = Field(default="Individual")
    addr_state: str | None = Field(default="CA")
    emp_title: str | None = Field(default="Manager")
    zip_3: str | None = Field(default="900")
    issue_d: str | None = Field(default="2018-01-01")


class BatchUnderwritingRequest(BaseModel):
    instances: list[LoanUnderwritingRequest] = Field(..., min_length=1, max_length=256)


def _deterministic_exploration_flag(request_id: str, epsilon: float) -> tuple[bool, float]:
    raw8 = hashlib.blake2b(f"exp_salt::{request_id}".encode(), digest_size=8).digest()
    h64 = struct.unpack("<q", raw8)[0]
    rem = h64 % 10_000 if h64 >= 0 else -((-h64) % 10_000)
    u = abs(rem) / 10_000.0
    is_exp = u < epsilon
    return is_exp, (epsilon if is_exp else (1.0 - epsilon))


def _heuristic_b2_fallback(
    payload_df: pd.DataFrame, cfg: ProjectConfig, reason: str
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for _, row in payload_df.iterrows():
        fico = 0.5 * (float(row["fico_range_low"]) + float(row["fico_range_high"]))
        dti = float(row.get("dti", 20.0) if pd.notna(row.get("dti", 20.0)) else 20.0)
        term_m = 60 if int(row["term"]) >= 48 else 36
        term_y = term_m / 12.0
        loan_amnt = float(row["loan_amnt"])
        req_rate = float(row["int_rate"])

        base_pd = (
            0.08 if fico >= 740 else (0.14 if fico >= 700 else (0.22 if fico >= 675 else 0.31))
        )
        if dti > 28.0:
            base_pd += 0.05
        if term_m == 60:
            base_pd += 0.06
        pd_est = float(np.clip(base_pd, 0.02, 0.90))
        sev = 0.72 if term_m == 60 else 0.62
        el_ratio = min(pd_est * sev, 0.90)
        ir_min = float(
            compute_min_interest_rate(
                term_y,
                el_ratio,
                cfg.economics.origination_cost_rate,
                cfg.economics.hurdle_rate_annual,
            )
        )
        rec_rate = float(min(max(req_rate, ir_min), cfg.economics.commercial_rate_cap))
        inst = float(compute_price_installment(loan_amnt, rec_rate, term_m))
        decision = (
            "REJECT_ABOVE_RISK_OR_CAP"
            if (ir_min > cfg.economics.commercial_rate_cap or pd_est > 0.30)
            else (
                "APPROVE_AT_REQUESTED_RATE"
                if req_rate >= ir_min
                else "APPROVE_WITH_CAUSAL_REPRICING"
            )
        )
        results.append(
            {
                "request_id": str(row["request_id"]),
                "loan_amnt": loan_amnt,
                "term_months": term_m,
                "requested_int_rate": round(req_rate, 5),
                "pd_calibrated": round(pd_est, 6),
                "pd_causal_repriced": round(pd_est, 6),
                "ead_ratio_hat": round(0.80 if term_m == 60 else 0.70, 5),
                "lgd_ratio_hat": 0.90,
                "expected_loss_usd": round(loan_amnt * (1.0 + req_rate) * el_ratio, 2),
                "ir_min_causal": round(ir_min, 5),
                "recommended_int_rate": round(rec_rate, 5),
                "recommended_installment": round(inst, 2),
                "internal_rating": "FALLBACK_B2",
                "policy_decision": decision,
                "model_version": "B2_HEURISTIC_FALLBACK",
                "fallback_triggered": True,
                "fallback_reason": reason,
            }
        )
    return results


def _append_observer_telemetry(log_path: Path, entries: list[dict[str, Any]]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        for item in entries:
            fh.write(json.dumps(item, default=str) + "\n")


class ServingRuntimeState:
    def __init__(self, cfg: ProjectConfig) -> None:
        self.cfg = cfg
        self.bundle: StatelessCreditPolicyBundle | None = None
        self.bundle_sha256: str = ""
        self.active_slot: str = "champion"
        self.warmup_completed: bool = False
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.telemetry_path = Path(
            os.environ.get(
                "TELEMETRY_LOG_PATH",
                str(cfg.telemetry_dir / "predictions_log_and_wait.jsonl"),
            )
        )

    def startup_verify_and_warmup(self) -> None:
        blessing_path = Path(
            os.environ.get(
                "BLESSING_MANIFEST_PATH",
                str(self.cfg.manifests_dir / "model_blessing.json"),
            )
        )
        if not blessing_path.exists():
            raise RuntimeError(
                f"DEPLOY_BLOCKED | Missing ModelBlessing manifest at {blessing_path}"
            )

        with blessing_path.open("r", encoding="utf-8") as fh:
            blessing = json.load(fh)

        if blessing.get("BLESSED") is not True:
            raise RuntimeError("DEPLOY_BLOCKED | UNBLESSED_ARTIFACT: BLESSED != True")

        bundle_path = self.cfg.repo_root / blessing["artifact_path"]
        actual_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        if actual_sha != blessing["artifact_sha256"]:
            raise RuntimeError("DEPLOY_BLOCKED | TAMPERED_ARTIFACT: SHA-256 mismatch!")

        self.bundle = joblib.load(bundle_path)
        self.bundle_sha256 = actual_sha

        warmup_file = self.cfg.models_dir / "warmup_requests.jsonl"
        if warmup_file.exists():
            rows = [
                json.loads(line)
                for line in warmup_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if rows:
                _ = self.bundle.score_applications(pd.DataFrame(rows))
        self.warmup_completed = True
        logger.info(
            "Singleton bundle loaded, SHA-256 verified (%s), and Warmup complete.", actual_sha[:12]
        )


def create_app(cfg: ProjectConfig | None = None) -> FastAPI:
    cfg = cfg or load_project_config()
    state = ServingRuntimeState(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        state.startup_verify_and_warmup()
        yield
        state.executor.shutdown(wait=False)

    app = FastAPI(
        title="Autonomous Credit Policy & Causal Risk-Based Pricing API",
        version=cfg.version,
        lifespan=lifespan,
    )
    app.state.runtime = state

    @app.get("/health/live")
    async def liveness() -> dict[str, str]:
        return {"status": "ALIVE", "version": cfg.version}

    @app.get("/health/ready")
    async def readiness() -> dict[str, Any]:
        if not state.warmup_completed or state.bundle is None:
            raise HTTPException(status_code=503, detail="Model warmup not yet complete")
        return {
            "status": "READY",
            "active_slot": state.active_slot,
            "model_sha256": state.bundle_sha256,
            "warmup_completed": state.warmup_completed,
        }

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/admin/switch-slot")
    async def switch_active_slot(target_slot: str) -> dict[str, str]:
        if target_slot not in {"champion", "standby_b2"}:
            raise HTTPException(
                status_code=400, detail="Invalid slot; choose champion or standby_b2"
            )
        prev = state.active_slot
        state.active_slot = target_slot
        return {"previous_slot": prev, "active_slot": state.active_slot, "downtime_ms": "0.0"}

    @app.post("/v1/underwrite")
    async def underwrite_batch(
        req: BatchUnderwritingRequest,
        request: Request,
        background_tasks: BackgroundTasks,
        x_simulate_timeout: str | None = Header(default=None),
        x_simulate_corrupt_output: str | None = Header(default=None),
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_dicts = [inst.model_dump() for inst in req.instances]

        banned_set = set(BANNED_BAD_CONTROLS_AND_COLLIDERS) | {
            "default",
            "loan_status",
            "grade",
            "sub_grade",
            "meta_legacy_grade",
        }
        for d in raw_dicts:
            leaked_keys = banned_set.intersection(d.keys())
            if leaked_keys:
                raise HTTPException(
                    status_code=400,
                    detail=f"Causal DAG / Serving Contract violation: forbidden fields {sorted(leaked_keys)}",
                )
            if int(d["term"]) not in {36, 60}:
                raise HTTPException(
                    status_code=400, detail="Schema_Serving validation error: term must be 36 or 60"
                )
            if float(d["fico_range_high"]) < float(d["fico_range_low"]):
                raise HTTPException(
                    status_code=400,
                    detail="Schema_Serving validation error: fico_range_high < fico_range_low",
                )

        df_in = pd.DataFrame(raw_dicts)
        timeout_sec = (0.85 * cfg.gating.latency_p99_max_ms) / 1000.0
        guardrail_intercepted = False

        if state.active_slot == "standby_b2":
            predictions = _heuristic_b2_fallback(df_in, cfg, reason="ACTIVE_SLOT_STANDBY_B2")
        elif x_simulate_timeout == "true":
            predictions = _heuristic_b2_fallback(
                df_in, cfg, reason="SMOOTH_FAILING_TIMEOUT_CIRCUIT_BREAKER"
            )
        else:
            assert state.bundle is not None
            fut = state.executor.submit(state.bundle.score_applications, df_in)
            try:
                scored_df = fut.result(timeout=max(timeout_sec, 0.15))
                if x_simulate_corrupt_output == "true":
                    scored_df["pd_calibrated"] = np.nan

                p_vals = scored_df["pd_calibrated"].to_numpy(dtype=np.float64)
                ir_vals = scored_df["recommended_int_rate"].to_numpy(dtype=np.float64)
                if (
                    np.isnan(p_vals).any()
                    or np.isinf(p_vals).any()
                    or (p_vals < 0.0).any()
                    or (p_vals > 1.0).any()
                    or (ir_vals < 0.0).any()
                    or (ir_vals > cfg.economics.commercial_rate_cap + 1e-6).any()
                ):
                    guardrail_intercepted = True
                    predictions = _heuristic_b2_fallback(
                        df_in, cfg, reason="OUTPUT_POLICY_GUARDRAIL_INTERCEPT"
                    )
                else:
                    predictions = scored_df.to_dict(orient="records")
                    for p_item in predictions:
                        p_item["fallback_triggered"] = False
                        p_item["fallback_reason"] = None
            except (FuturesTimeoutError, Exception) as err:
                logger.warning(
                    "Smooth Failing triggered (%s); routing to B2 fallback.", type(err).__name__
                )
                predictions = _heuristic_b2_fallback(
                    df_in, cfg, reason=f"SMOOTH_FAILING_{type(err).__name__}"
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        LATENCY_HIST.observe(latency_ms)
        REQ_COUNTER.labels(
            slot=state.active_slot,
            fallback=str(any(p["fallback_triggered"] for p in predictions)),
            guardrail=str(guardrail_intercepted),
        ).inc()

        now_iso = datetime.now(tz=UTC).isoformat()
        telemetry_rows: list[dict[str, Any]] = []
        for raw_in, pred in zip(raw_dicts, predictions, strict=True):
            is_exp, prop_p = _deterministic_exploration_flag(
                str(pred["request_id"]), cfg.economics.exploration_epsilon
            )
            pred["exploration_holdout"] = is_exp
            pred["propensity_score_p"] = round(prop_p, 4)
            pred["guardrail_intercepted"] = guardrail_intercepted
            telemetry_rows.append(
                {
                    "request_key": pred["request_id"],
                    "timestamp_utc": now_iso,
                    "model_version": pred["model_version"],
                    "model_sha256": state.bundle_sha256,
                    "routing_variant": state.active_slot,
                    "exploration_holdout": is_exp,
                    "propensity_score_p": round(prop_p, 4),
                    "raw_inputs": raw_in,
                    "pd_calibrated": pred["pd_calibrated"],
                    "expected_loss_usd": pred["expected_loss_usd"],
                    "ir_min_causal": pred["ir_min_causal"],
                    "recommended_int_rate": pred["recommended_int_rate"],
                    "policy_decision": pred["policy_decision"],
                    "latency_ms": latency_ms,
                    "fallback_triggered": pred["fallback_triggered"],
                    "guardrail_intercepted": guardrail_intercepted,
                }
            )

        background_tasks.add_task(_append_observer_telemetry, state.telemetry_path, telemetry_rows)
        return {
            "predictions": predictions,
            "metadata": {
                "active_slot": state.active_slot,
                "latency_ms": latency_ms,
                "guardrail_intercepted": guardrail_intercepted,
            },
        }

    return app


def get_asgi_app() -> FastAPI:
    return create_app()
