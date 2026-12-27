from src.model import generate_research_graph, train_evidence_model


def test_synthetic_citation_edges_only_point_to_older_studies():
    studies, edges = generate_research_graph(120, random_state=7)
    assert studies.equals(generate_research_graph(120, random_state=7)[0])
    years = studies.set_index("study_id")["publication_year"]
    assert all(years[row.cited_id] < years[row.source_id] for row in edges.itertuples())
    assert (studies["incoming_citations"] >= 0).all()


def test_evidence_model_metrics_and_scores_are_finite():
    studies, _ = generate_research_graph(160, random_state=13)
    scored, metrics = train_evidence_model(studies, random_state=13)
    assert len(scored) == len(studies)
    assert scored["evidence_readiness_score"].between(0, 1).all()
    assert 0 <= metrics["holdout_roc_auc"] <= 1
    assert 0 <= metrics["holdout_brier"] <= 1
