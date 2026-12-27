# Research Evidence & Model Provenance Intelligence

A local synthetic workbench for evidence-readiness signals and traceable citation relationships between fictional research records.

## Business problem and objectives

Model reviews need to inspect methodological evidence and provenance, not citation popularity alone. This demo links synthetic metadata indicators to a transparent classifier and graph view.

- Generate fictional study metadata with a seed-controlled directed citation graph.
- Ensure each citation points to a strictly older synthetic study.
- Fit logistic regression on a stratified holdout and compare ROC-AUC/Brier with a prior baseline.
- Inspect incoming citations, references, readiness scores, and per-study provenance.

## Technical methodology and evaluation

Numeric study metadata and graph counts are scaled; method family is one-hot encoded. A stratified 75/25 holdout reports ROC-AUC and Brier score. A final model is refit to score the generated cohort. Every record and edge is synthetic; citations are not evidence of study quality.

## Architecture and technology

See [architecture.mmd](assets/diagrams/architecture.mmd). The project uses Python, pandas, NumPy, scikit-learn, Streamlit, and Plotly.

## Application screenshot

![Application screenshot](assets/screenshots/application.png)

*Overview: synthetic research-evidence controls, provenance metrics, and evidence analysis.*

![Provenance graph](assets/screenshots/02_analytical_workflow.png)

*Provenance graph: traces synthetic evidence relationships across the research workflow.*

## Repository structure

`app.py` contains evidence and provenance views; `src/model.py` generates the graph, derives features, and evaluates the classifier; `tests/` verify graph direction and scoring; `docs/` contains supporting documentation.

## Installation and local execution

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
streamlit run app.py
```

Use Python 3.11–3.13. All analysis runs locally.

## Synthetic data, limitations, and responsible use

Study records, methodological fields, labels, and citation edges are fictional. Evidence-readiness is a simulated target, not scientific validity, reproducibility, or causal quality. Do not rank real researchers or publications from this demo.

## Testing and quality checks

Run `pytest -q`, `ruff check .`, and `uv audit --locked`.

## Future enhancements

Add provenance versioning, independently reviewed evidence schemas, sensitivity analysis for graph features, and citation graph uncertainty.

Author: Sital Nayee
