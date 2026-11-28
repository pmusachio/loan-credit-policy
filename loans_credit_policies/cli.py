"""Unified CLI orchestrator (`uv run credit-policies ...`) for CRISP-ML(Q) stages 1..7."""

from __future__ import annotations

import argparse
import json
import logging

from loans_credit_policies.config import load_project_config
from loans_credit_policies.dataset import materialize_deterministic_splits
from loans_credit_policies.diagnostics import run_stage2_full_diagnostics
from loans_credit_policies.features import fit_and_materialize_stage3_pipeline
from loans_credit_policies.framing import generate_stage1_business_manifest
from loans_credit_policies.modeling.evaluate import run_stage5_model_evaluation_and_blessing
from loans_credit_policies.modeling.train import run_stage4_model_engineering
from loans_credit_policies.monitoring.drift_and_ct import run_stage7_monitoring_and_ct
from loans_credit_policies.serving.infra_validator import run_infra_validation


def run_pipeline(stages: set[int], force_retrain: bool = False) -> None:
    cfg = load_project_config()
    if 1 in stages:
        logging.info("=== [Stage 1/7] Business Understanding ===")
        generate_stage1_business_manifest(cfg)
    if 2 in stages:
        logging.info("=== [Stage 2/7] Data Understanding & Kaggle Ingestion ===")
        materialize_deterministic_splits(cfg, force_rebuild=False)
        run_stage2_full_diagnostics(cfg)
    if 3 in stages:
        logging.info("=== [Stage 3/7] Data Preparation & Transform Pattern ===")
        fit_and_materialize_stage3_pipeline(cfg)
    if 4 in stages:
        logging.info("=== [Stage 4/7] Model Engineering & Calibration ===")
        run_stage4_model_engineering(cfg, force_retrain=force_retrain)
    if 5 in stages:
        logging.info("=== [Stage 5/7] Model Evaluation & Blessing ===")
        run_stage5_model_evaluation_and_blessing(cfg)
    if 6 in stages:
        logging.info("=== [Stage 6/7] Cloud-Agnostic Deployment & InfraValidator ===")
        run_infra_validation(cfg)
    if 7 in stages:
        logging.info("=== [Stage 7/7] Monitoring, Longitudinal Drift & Continual Training ===")
        run_stage7_monitoring_and_ct(cfg, force_retrain=force_retrain)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Loans Credit Policies CLI (Cookiecutter-DS + uv)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pipe = sub.add_parser("pipeline", help="Run CRISP-ML(Q) pipeline stages")
    p_pipe.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7])
    p_pipe.add_argument("--force-retrain", action="store_true")

    sub.add_parser("validate-infra", help="Run Stage 6 InfraValidator suite")

    args = parser.parse_args()
    if args.cmd == "pipeline":
        run_pipeline(set(args.stages), force_retrain=bool(args.force_retrain))
    elif args.cmd == "validate-infra":
        print(json.dumps(run_infra_validation(), indent=2))


if __name__ == "__main__":
    main()
