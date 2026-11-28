"""Unit & integration tests for Stage 6 (Cloud-Agnostic Deployment): Hashing, B2 Fallback & API."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from loans_credit_policies.config import load_project_config
from loans_credit_policies.serving.app import (
    _deterministic_exploration_flag,
    _heuristic_b2_fallback,
    create_app,
)


def test_deterministic_exploration_flag_and_b2_fallback() -> None:
    cfg = load_project_config()
    flags = [_deterministic_exploration_flag(f"req_{i}", 0.05) for i in range(2000)]
    exp_rate = sum(1 for is_exp, _ in flags if is_exp) / len(flags)
    assert 0.03 <= exp_rate <= 0.07

    df = pd.DataFrame(
        [
            {
                "request_id": "test_fb_1",
                "loan_amnt": 15_000.0,
                "term": 36,
                "int_rate": 0.14,
                "installment": 512.66,
                "fico_range_low": 720.0,
                "fico_range_high": 724.0,
                "dti": 15.0,
            }
        ]
    )
    out = _heuristic_b2_fallback(df, cfg, reason="TEST_TIMEOUT")
    assert len(out) == 1
    assert out[0]["fallback_triggered"] is True
    assert out[0]["request_id"] == "test_fb_1"
    assert 0.0 < out[0]["pd_calibrated"] < 1.0


def test_unblessed_model_blocks_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unblessed_manifest = tmp_path / "unblessed.json"
    unblessed_manifest.write_text(json.dumps({"BLESSED": False}), encoding="utf-8")
    monkeypatch.setenv("BLESSING_MANIFEST_PATH", str(unblessed_manifest))
    app = create_app()
    with pytest.raises(RuntimeError, match="UNBLESSED_ARTIFACT"), TestClient(app):
        pass


def test_live_fastapi_endpoints_and_guardrails_when_blessed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_project_config()
    blessing_path = cfg.manifests_dir / "model_blessing.json"
    if not blessing_path.exists():
        pytest.skip("model_blessing.json not generated yet")

    monkeypatch.setenv("TELEMETRY_LOG_PATH", str(tmp_path / "test_telemetry.jsonl"))
    app = create_app(cfg)
    with TestClient(app) as client:
        r_live = client.get("/health/live")
        assert r_live.status_code == 200
        assert r_live.json()["status"] == "ALIVE"

        r_ready = client.get("/health/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["warmup_completed"] is True

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200

        valid_payload = {
            "instances": [
                {
                    "request_id": "it_req_001",
                    "loan_amnt": 12_000.0,
                    "term": 36,
                    "int_rate": 0.125,
                    "installment": 401.44,
                    "fico_range_low": 715.0,
                    "fico_range_high": 719.0,
                    "dti": 14.5,
                }
            ]
        }
        r_ok = client.post("/v1/underwrite", json=valid_payload)
        assert r_ok.status_code == 200
        pred = r_ok.json()["predictions"][0]
        assert pred["request_id"] == "it_req_001"
        assert pred["fallback_triggered"] is False
        assert 0.0 < pred["pd_calibrated"] < 1.0

        leaked_payload = {"instances": [{**valid_payload["instances"][0], "grade": "A"}]}
        r_bad = client.post("/v1/underwrite", json=leaked_payload)
        assert r_bad.status_code == 400

        r_to = client.post(
            "/v1/underwrite", json=valid_payload, headers={"x-simulate-timeout": "true"}
        )
        assert r_to.status_code == 200
        assert r_to.json()["predictions"][0]["fallback_triggered"] is True

        r_guard = client.post(
            "/v1/underwrite", json=valid_payload, headers={"x-simulate-corrupt-output": "true"}
        )
        assert r_guard.status_code == 200
        assert r_guard.json()["metadata"]["guardrail_intercepted"] is True

        r_sw = client.post("/admin/switch-slot", params={"target_slot": "standby_b2"})
        assert r_sw.status_code == 200
        assert r_sw.json()["downtime_ms"] == "0.0"
        client.post("/admin/switch-slot", params={"target_slot": "champion"})
