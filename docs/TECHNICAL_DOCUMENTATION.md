# Technical documentation

Generate synthetic study attributes, then create directed edges only from a later publication year to a strictly older study. Derive incoming citation and reference counts, sample the fictional evidence-readiness target, and stratify a 75/25 study holdout. Numeric metadata and graph counts are standardized; method family is one-hot encoded for logistic regression. Holdout ROC-AUC/Brier are compared with a prior baseline; a final model scores the generated cohort.

Graph degree is an exploratory provenance feature, not a quality measure. No real papers, citations, or scientific claims are used. Run `pytest -q`, `ruff check .`, and `streamlit run app.py`.
