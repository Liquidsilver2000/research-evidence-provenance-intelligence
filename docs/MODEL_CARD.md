# Model card — synthetic evidence-readiness classifier

**Intended use:** Educational inspection of synthetic evidence indicators and provenance relationships.

**Inappropriate use:** Scientific peer review, ranking real papers/authors, claims of reproducibility, or method selection for real decisions.

**Data:** Fictional study metadata and generated directed citations to older synthetic records.

**Method and evaluation:** Logistic regression over standardized metadata/graph counts and one-hot method family. Stratified holdout ROC-AUC/Brier are reported with a prior baseline.

**Limitations and ethics:** The label is generated from the same fictional indicators; it is not independent ground truth. Citation degree reflects synthetic graph construction, not quality. Validate any real methodology with expert review.
