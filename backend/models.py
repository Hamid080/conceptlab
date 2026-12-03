"""Core data models and JSON sanitization utilities for ConceptLab."""

from __future__ import annotations

import math
import uuid
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str = "") -> str:
    """Generate a compact unique identifier with an optional prefix."""
    token = uuid.uuid4().hex[:10]
    return f"{prefix}_{token}" if prefix else token


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types, dataclasses, and non-finite floats into strict JSON-safe primitives."""
    if obj is None:
        return None
    if is_dataclass(obj) and not isinstance(obj, type):
        return sanitize_json(asdict(obj))
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    inferred_role: str  # numeric | categorical | boolean | id_like | constant
    missing_pct: float = 0.0
    mean: Optional[float] = None
    std: Optional[float] = None
    median: Optional[float] = None
    skew: Optional[float] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    unique_count: int = 0
    sample_values: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColumnProfile:
        return cls(
            name=str(data.get("name", "")),
            dtype=str(data.get("dtype", "unknown")),
            inferred_role=str(data.get("inferred_role", "numeric")),
            missing_pct=float(data.get("missing_pct", 0.0) or 0.0),
            mean=data.get("mean"),
            std=data.get("std"),
            median=data.get("median"),
            skew=data.get("skew"),
            min_val=data.get("min_val"),
            max_val=data.get("max_val"),
            unique_count=int(data.get("unique_count", 0) or 0),
            sample_values=list(data.get("sample_values", [])),
        )


@dataclass
class DatasetMeta:
    id: str
    name: str
    filename: str
    n_rows: int
    n_cols: int
    columns: list[ColumnProfile] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json(
            {
                "id": self.id,
                "name": self.name,
                "filename": self.filename,
                "n_rows": self.n_rows,
                "n_cols": self.n_cols,
                "columns": [c.to_dict() for c in self.columns],
                "created_at": self.created_at,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetMeta:
        return cls(
            id=str(data["id"]),
            name=str(data.get("name", data.get("filename", "dataset"))),
            filename=str(data.get("filename", "dataset.csv")),
            n_rows=int(data.get("n_rows", 0)),
            n_cols=int(data.get("n_cols", 0)),
            columns=[ColumnProfile.from_dict(c) for c in data.get("columns", [])],
            created_at=str(data.get("created_at", utc_now_iso())),
        )


@dataclass
class Construct:
    id: str
    name: str
    kind: str = "observed"  # latent | observed
    role: str = "exogenous"  # exogenous | mediator | moderator | outcome | control
    indicators: list[str] = field(default_factory=list)
    description: str = ""
    x: float = 120.0
    y: float = 120.0
    source: str = "discovered"  # discovered | user | advisor
    machine_evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Construct:
        return cls(
            id=str(data["id"]),
            name=str(data.get("name", data["id"])),
            kind=str(data.get("kind", "observed")),
            role=str(data.get("role", "exogenous")),
            indicators=list(data.get("indicators", [])),
            description=str(data.get("description", "")),
            x=float(data.get("x", 120.0) or 120.0),
            y=float(data.get("y", 120.0) or 120.0),
            source=str(data.get("source", "user")),
            machine_evidence=dict(data.get("machine_evidence", {})),
        )


@dataclass
class Edge:
    id: str
    source_id: str
    target_id: str
    relation_type: str = "direct"  # direct | mediates | moderates | correlates
    expected_sign: str = "any"  # positive | negative | nonlinear | any
    moderated_edge_source_id: Optional[str] = None
    rationale: str = ""
    confidence: float = 0.7
    machine_votes: list[str] = field(default_factory=list)
    source: str = "discovered"  # discovered | user | advisor

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Edge:
        mod_src = data.get("moderated_edge_source_id")
        return cls(
            id=str(data.get("id") or new_id("edge")),
            source_id=str(data["source_id"]),
            target_id=str(data["target_id"]),
            relation_type=str(data.get("relation_type", "direct")),
            expected_sign=str(data.get("expected_sign", "any")),
            moderated_edge_source_id=str(mod_src) if mod_src else None,
            rationale=str(data.get("rationale", "")),
            confidence=float(data.get("confidence", 0.7) or 0.7),
            machine_votes=list(data.get("machine_votes", [])),
            source=str(data.get("source", "user")),
        )


@dataclass
class FrameworkVersion:
    version_id: str
    parent_version_id: Optional[str] = None
    label: str = "Initial Framework"
    created_at: str = field(default_factory=utc_now_iso)
    change_summary: str = ""
    constructs: list[Construct] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json(
            {
                "version_id": self.version_id,
                "parent_version_id": self.parent_version_id,
                "label": self.label,
                "created_at": self.created_at,
                "change_summary": self.change_summary,
                "constructs": [c.to_dict() for c in self.constructs],
                "edges": [e.to_dict() for e in self.edges],
                "notes": self.notes,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrameworkVersion:
        return cls(
            version_id=str(data["version_id"]),
            parent_version_id=data.get("parent_version_id"),
            label=str(data.get("label", data["version_id"])),
            created_at=str(data.get("created_at", utc_now_iso())),
            change_summary=str(data.get("change_summary", "")),
            constructs=[Construct.from_dict(c) for c in data.get("constructs", [])],
            edges=[Edge.from_dict(e) for e in data.get("edges", [])],
            notes=str(data.get("notes", "")),
        )


@dataclass
class FixProposal:
    id: str
    severity: str  # critical | moderate | minor
    category: str
    title: str
    explanation: str
    expected_impact: str
    patch_type: str
    patch_payload: dict[str, Any] = field(default_factory=dict)
    selected_by_default: bool = False

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FixProposal:
        return cls(
            id=str(data["id"]),
            severity=str(data.get("severity", "moderate")),
            category=str(data.get("category", "structural")),
            title=str(data.get("title", "")),
            explanation=str(data.get("explanation", "")),
            expected_impact=str(data.get("expected_impact", "")),
            patch_type=str(data["patch_type"]),
            patch_payload=dict(data.get("patch_payload", {})),
            selected_by_default=bool(data.get("selected_by_default", False)),
        )


@dataclass
class LLMConfig:
    provider: str = "disabled"  # disabled | openai | gemini | ollama
    model: str = ""
    base_url: str = ""
    api_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json(asdict(self))

    def to_public_dict(self) -> dict[str, Any]:
        masked = ""
        if self.api_key:
            masked = f"{self.api_key[:4]}...{self.api_key[-4:]}" if len(self.api_key) > 10 else "****"
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "has_api_key": bool(self.api_key),
            "api_key_masked": masked,
        }

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> LLMConfig:
        if not data:
            return cls()
        return cls(
            provider=str(data.get("provider", "disabled")),
            model=str(data.get("model", "")),
            base_url=str(data.get("base_url", "")),
            api_key=str(data.get("api_key", "")),
        )


@dataclass
class RConfig:
    rscript_path: str = ""
    cran_mirror: str = "https://cloud.r-project.org"
    custom_r_learners: dict[str, dict[str, str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json(asdict(self))

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> RConfig:
        if not data:
            return cls()
        return cls(
            rscript_path=str(data.get("rscript_path", "")),
            cran_mirror=str(data.get("cran_mirror", "https://cloud.r-project.org")),
            custom_r_learners=dict(data.get("custom_r_learners") or {}),
        )


@dataclass
class SavedModelRun:
    id: str
    name: str
    created_at: str = field(default_factory=utc_now_iso)
    dataset_source: str = "pooled"
    mode: str = "causal_super_learner"  # causal_super_learner | prediction | combined_ensemble
    response_var: str = ""
    response_type: str = "quantitative"  # quantitative | qualitative
    response_ref_level: Optional[str] = None
    treatment_var: Optional[str] = None
    treatment_type: Optional[str] = None
    treatment_ref_level: Optional[str] = None
    predictor_specs: list[dict[str, Any]] = field(default_factory=list)
    imputation: dict[str, Any] = field(default_factory=lambda: {"method": "knn", "k": 5, "weights": "distance"})
    cv_config: dict[str, Any] = field(
        default_factory=lambda: {"n_repeats": 3, "n_outer_folds": 5, "n_inner_folds": 4, "total_outer_splits": 15}
    )
    learners: list[str] = field(default_factory=list)
    summary_metrics: dict[str, Any] = field(default_factory=dict)
    outer_fold_metrics: list[dict[str, Any]] = field(default_factory=list)
    super_learner_weights: dict[str, float] = field(default_factory=dict)
    base_learner_results: dict[str, Any] = field(default_factory=dict)
    causal_results: Optional[dict[str, Any]] = None
    glm_coefficients: list[dict[str, Any]] = field(default_factory=list)
    oof_predictions: dict[str, Any] = field(default_factory=dict)
    parent_model_ids: list[str] = field(default_factory=list)
    combine_method: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SavedModelRun:
        return cls(
            id=str(data["id"]),
            name=str(data.get("name", "Model Run")),
            created_at=str(data.get("created_at", utc_now_iso())),
            dataset_source=str(data.get("dataset_source", "pooled")),
            mode=str(data.get("mode", "causal_super_learner")),
            response_var=str(data.get("response_var", "")),
            response_type=str(data.get("response_type", "quantitative")),
            response_ref_level=data.get("response_ref_level"),
            treatment_var=data.get("treatment_var"),
            treatment_type=data.get("treatment_type"),
            treatment_ref_level=data.get("treatment_ref_level"),
            predictor_specs=list(data.get("predictor_specs") or []),
            imputation=dict(data.get("imputation") or {"method": "knn", "k": 5, "weights": "distance"}),
            cv_config=dict(data.get("cv_config") or {}),
            learners=list(data.get("learners") or []),
            summary_metrics=dict(data.get("summary_metrics") or {}),
            outer_fold_metrics=list(data.get("outer_fold_metrics") or []),
            super_learner_weights=dict(data.get("super_learner_weights") or {}),
            base_learner_results=dict(data.get("base_learner_results") or {}),
            causal_results=data.get("causal_results"),
            glm_coefficients=list(data.get("glm_coefficients") or []),
            oof_predictions=dict(data.get("oof_predictions") or {}),
            parent_model_ids=list(data.get("parent_model_ids") or []),
            combine_method=data.get("combine_method"),
            notes=str(data.get("notes", "")),
        )


@dataclass
class Project:
    id: str
    name: str
    description: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    datasets: list[DatasetMeta] = field(default_factory=list)
    active_version_id: Optional[str] = None
    versions: dict[str, FrameworkVersion] = field(default_factory=dict)
    discovery_report: Optional[dict[str, Any]] = None
    evaluations: dict[str, dict[str, Any]] = field(default_factory=dict)
    llm_config: LLMConfig = field(default_factory=LLMConfig)
    r_config: RConfig = field(default_factory=RConfig)
    saved_models: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json(
            {
                "id": self.id,
                "name": self.name,
                "description": self.description,
                "created_at": self.created_at,
                "updated_at": self.updated_at,
                "datasets": [d.to_dict() for d in self.datasets],
                "active_version_id": self.active_version_id,
                "versions": {k: v.to_dict() for k, v in self.versions.items()},
                "discovery_report": self.discovery_report,
                "evaluations": self.evaluations,
                "llm_config": self.llm_config.to_dict(),
                "r_config": self.r_config.to_dict(),
                "saved_models": self.saved_models,
            }
        )

    def to_public_dict(self) -> dict[str, Any]:
        data = self.to_dict()
        data["llm_config"] = self.llm_config.to_public_dict()
        return sanitize_json(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Project:
        versions = {
            str(k): FrameworkVersion.from_dict(v)
            for k, v in (data.get("versions") or {}).items()
        }
        return cls(
            id=str(data["id"]),
            name=str(data.get("name", "Untitled Project")),
            description=str(data.get("description", "")),
            created_at=str(data.get("created_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", utc_now_iso())),
            datasets=[DatasetMeta.from_dict(d) for d in data.get("datasets", [])],
            active_version_id=data.get("active_version_id"),
            versions=versions,
            discovery_report=data.get("discovery_report"),
            evaluations=dict(data.get("evaluations") or {}),
            llm_config=LLMConfig.from_dict(data.get("llm_config")),
            r_config=RConfig.from_dict(data.get("r_config")),
            saved_models=dict(data.get("saved_models") or {}),
        )
