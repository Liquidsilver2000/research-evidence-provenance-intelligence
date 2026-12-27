"""Synthetic evidence-readiness classification and citation provenance graph."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "publication_year",
    "sample_size",
    "preregistered",
    "replicated",
    "data_available",
    "external_validation",
    "limitations_documented",
    "incoming_citations",
    "reference_count",
]
TARGET = "synthetic_evidence_ready"


def generate_research_graph(
    n_studies: int = 240, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create fictional study records and citation edges to older synthetic studies."""
    if n_studies < 80:
        raise ValueError("n_studies must be at least 80.")
    rng = np.random.default_rng(random_state)
    years = np.sort(rng.integers(2015, 2027, n_studies))
    studies = pd.DataFrame(
        {
            "study_id": [f"STUDY-{index + 1:04d}" for index in range(n_studies)],
            "publication_year": years,
            "sample_size": np.clip(rng.lognormal(5.3, 1.15, n_studies).astype(int), 20, 60_000),
            "preregistered": rng.binomial(1, 0.38, n_studies),
            "replicated": rng.binomial(1, 0.27, n_studies),
            "data_available": rng.binomial(1, 0.55, n_studies),
            "external_validation": rng.binomial(1, 0.42, n_studies),
            "limitations_documented": rng.binomial(1, 0.68, n_studies),
            "method_family": rng.choice(
                ["Linear", "Tree ensemble", "Neural network", "Foundation model"],
                n_studies,
                p=[0.25, 0.30, 0.30, 0.15],
            ),
            "graph_y": rng.uniform(0, 1, n_studies),
        }
    )
    edges: list[dict[str, str]] = []
    incoming = np.zeros(n_studies, dtype=int)
    reference_count = np.zeros(n_studies, dtype=int)
    for source_index in range(n_studies):
        older = np.flatnonzero(years[:source_index] < years[source_index])
        if older.size == 0:
            continue
        reference_total = min(int(rng.integers(1, 6)), older.size)
        cited_indices = rng.choice(older, size=reference_total, replace=False)
        reference_count[source_index] = reference_total
        for cited_index in cited_indices:
            incoming[cited_index] += 1
            edges.append(
                {
                    "source_id": studies.iloc[source_index]["study_id"],
                    "cited_id": studies.iloc[int(cited_index)]["study_id"],
                }
            )
    studies["incoming_citations"] = incoming
    studies["reference_count"] = reference_count
    log_odds = (
        -2.1
        + studies["preregistered"] * 1.0
        + studies["replicated"] * 0.95
        + studies["data_available"] * 0.72
        + studies["external_validation"] * 0.65
        + studies["limitations_documented"] * 0.40
        + np.log1p(studies["sample_size"]) * 0.08
        + np.log1p(studies["incoming_citations"]) * 0.08
    )
    probabilities = 1 / (1 + np.exp(-np.clip(log_odds, -10, 10)))
    studies[TARGET] = rng.binomial(1, probabilities)
    return studies, pd.DataFrame(edges, columns=["source_id", "cited_id"])


def _pipeline() -> Pipeline:
    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("method", OneHotEncoder(handle_unknown="ignore"), ["method_family"]),
        ]
    )
    return make_pipeline(
        preprocessing,
        LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
    )


def train_evidence_model(
    studies: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate evidence readiness on a stratified holdout, then score the cohort."""
    features = NUMERIC_FEATURES + ["method_family"]
    train_x, test_x, train_y, test_y = train_test_split(
        studies[features],
        studies[TARGET],
        test_size=0.25,
        random_state=random_state,
        stratify=studies[TARGET],
    )
    model = _pipeline()
    model.fit(train_x, train_y)
    holdout_probability = model.predict_proba(test_x)[:, 1]
    baseline = DummyClassifier(strategy="prior").fit(train_x, train_y)
    baseline_probability = baseline.predict_proba(test_x)[:, 1]
    metrics = {
        "holdout_roc_auc": float(roc_auc_score(test_y, holdout_probability)),
        "holdout_brier": float(brier_score_loss(test_y, holdout_probability)),
        "baseline_brier": float(brier_score_loss(test_y, baseline_probability)),
    }
    final_model = _pipeline()
    final_model.fit(studies[features], studies[TARGET])
    scored = studies.copy()
    scored["evidence_readiness_score"] = final_model.predict_proba(studies[features])[:, 1]
    return scored, metrics
