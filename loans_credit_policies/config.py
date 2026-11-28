"""Centralized strongly-typed configuration loader (Cookiecutter Data Science layout)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class UnitEconomicsConfig:
    hurdle_rate_annual: float
    origination_cost_rate: float
    commercial_rate_cap: float
    repricing_takeup_base: float
    exploration_epsilon: float
    ipw_max_weight: float
    portfolio_budget_top_k_ratio: float
    estimated_monthly_tco_usd: float


@dataclass(frozen=True)
class GatingMetricsConfig:
    latency_p50_max_ms: float
    latency_p95_max_ms: float
    latency_p99_max_ms: float
    throughput_min_qps: float
    max_artifact_disk_mb: float
    max_serving_ram_mb: float
    availability_slo: float
    max_brier_score: float
    max_ece: float
    max_fairness_delta_eo: float
    max_fairness_delta_dp: float
    max_fairness_delta_pp: float
    zero_skew_tolerance: float


@dataclass(frozen=True)
class WindowingConfig:
    modern_schema_start: str
    train_start: str
    train_end: str
    train_dev_modern_sample_size: int
    embargo_1_end: str
    val_start: str
    val_end: str
    cal_start: str
    cal_end: str
    embargo_2_end: str
    test_oot_start: str
    test_oot_end: str
    prod_monitoring_windows: dict[str, list[str]]


@dataclass(frozen=True)
class KaggleConfig:
    funded_dataset_slug: str
    funded_raw_filename: str
    rejected_dataset_slug: str
    rejected_raw_filename: str
    rejected_sample_limit: int


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    version: str
    seed: int
    ram_budget_gb: float
    kaggle: KaggleConfig
    windowing: WindowingConfig
    economics: UnitEconomicsConfig
    gating: GatingMetricsConfig
    strategic_slices: list[str]
    protected_slices: list[str]
    experiment_online: dict[str, float]

    @property
    def repo_root(self) -> Path:
        return REPO_ROOT

    @property
    def data_dir(self) -> Path:
        return REPO_ROOT / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def splits_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def sealed_test_dir(self) -> Path:
        return self.data_dir / "interim" / "sealed_test"

    @property
    def external_dir(self) -> Path:
        return self.data_dir / "external"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def models_dir(self) -> Path:
        return REPO_ROOT / "models"

    @property
    def reports_dir(self) -> Path:
        return REPO_ROOT / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def manifests_dir(self) -> Path:
        return self.reports_dir / "manifests"

    @property
    def telemetry_dir(self) -> Path:
        return self.reports_dir / "telemetry"


def load_project_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> ProjectConfig:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    proj = raw["project"]
    return ProjectConfig(
        name=str(proj["name"]),
        version=str(proj["version"]),
        seed=int(proj["seed"]),
        ram_budget_gb=float(proj["ram_budget_gb"]),
        kaggle=KaggleConfig(**raw["kaggle"]),
        windowing=WindowingConfig(**raw["windowing_and_splits"]),
        economics=UnitEconomicsConfig(**raw["unit_economics"]),
        gating=GatingMetricsConfig(**raw["gating_metrics"]),
        strategic_slices=list(raw["slicing_specs"]["strategic_slices"]),
        protected_slices=list(raw["slicing_specs"]["protected_or_fairness_slices"]),
        experiment_online=dict(raw["experiment_online"]),
    )
