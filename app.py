"""Interactive evidence-readiness scoring and synthetic citation provenance."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.model import generate_research_graph, train_evidence_model

st.set_page_config(
    page_title="Research Evidence & Model Provenance Intelligence",
    page_icon="E",
    layout="wide",
)
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #07111f; color: #eef5ff; }
    [data-testid="stSidebar"] { background: #0d1b2a; }
    .lab-banner { border: 1px solid #20cddd; border-radius: 16px; padding: 1.1rem 1.4rem;
        background: linear-gradient(115deg, #102235, #0b1524); margin-bottom: 1.2rem; }
    .lab-kicker { color: #20cddd; letter-spacing: .16em; font-size: .72rem; font-weight: 700; }
    div[data-testid="stMetric"] { background: #102235; border: 1px solid #1a5663;
        border-radius: 12px; padding: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="lab-banner">
      <div class="lab-kicker">THE PREDICTIVE INTELLIGENCE LAB / PROJECT 10</div>
      <h1>Research Evidence &amp; Model Provenance Intelligence</h1>
      <p>Inspect synthetic evidence-readiness signals and trace fictional study citations.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.warning(
    "Synthetic research metadata and links only. Scores are not scientific quality judgments, "
    "and this demo contains no real papers or citation records."
)

with st.sidebar:
    st.header("Scenario controls")
    study_count = st.slider("Synthetic studies", 100, 500, 240, step=20)
    seed = st.number_input("Random seed", min_value=0, max_value=99_999, value=42)
    threshold = st.slider("Evidence-readiness review threshold", 0.25, 0.85, 0.55, step=0.01)

studies, edges = generate_research_graph(n_studies=study_count, random_state=int(seed))
scored, metrics = train_evidence_model(studies, random_state=int(seed))
scored["review_band"] = scored["evidence_readiness_score"].ge(threshold).map(
    {True: "Higher synthetic evidence signal", False: "Further review"}
)
study_options = sorted(scored["study_id"].unique())
selected_id = st.sidebar.selectbox("Study provenance record", study_options)
selected = scored.loc[scored["study_id"] == selected_id].iloc[0]

kpis = st.columns(4)
kpis[0].metric("Holdout ROC-AUC", f"{metrics['holdout_roc_auc']:.3f}")
kpis[1].metric("Holdout Brier", f"{metrics['holdout_brier']:.3f}")
kpis[2].metric("Review-flagged studies", f"{(scored['review_band'] == 'Further review').sum():,}")
kpis[3].metric("Synthetic citation links", f"{len(edges):,}")

evidence_tab, provenance_tab, workflow_tab = st.tabs(
    ["Evidence review", "Provenance graph", "Technical workflow"]
)
with evidence_tab:
    left, right = st.columns(2)
    with left:
        fig = px.histogram(
            scored,
            x="evidence_readiness_score",
            color="review_band",
            nbins=24,
            title="Synthetic evidence-readiness score distribution",
            color_discrete_sequence=["#20cddd", "#f5a742"],
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.scatter(
            scored,
            x="publication_year",
            y="incoming_citations",
            color="evidence_readiness_score",
            size="sample_size",
            hover_data=["study_id", "method_family", "replicated", "data_available"],
            title="Study metadata and synthetic incoming citations",
            color_continuous_scale="Teal",
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    st.dataframe(
        scored.sort_values("evidence_readiness_score").head(80),
        width="stretch",
        hide_index=True,
    )

with provenance_tab:
    coordinates = scored.set_index("study_id")
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for edge in edges.itertuples(index=False):
        source = coordinates.loc[edge.source_id]
        target = coordinates.loc[edge.cited_id]
        edge_x.extend([float(source["publication_year"]), float(target["publication_year"]), None])
        edge_y.extend([float(source["graph_y"]), float(target["graph_y"]), None])
    graph = go.Figure()
    graph.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line={"color": "rgba(60,120,145,.35)", "width": 1},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    graph.add_trace(
        go.Scatter(
            x=scored["publication_year"],
            y=scored["graph_y"],
            mode="markers",
            marker={
                "size": 9,
                "color": scored["evidence_readiness_score"],
                "colorscale": "Teal",
                "showscale": True,
                "colorbar": {"title": "Evidence signal"},
            },
            text=scored["study_id"],
            customdata=scored[["method_family", "incoming_citations"]].to_numpy(),
            hovertemplate=(
                "%{text}<br>Method: %{customdata[0]}<br>"
                "Incoming citations: %{customdata[1]}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    graph.update_layout(
        title="Fictional directed citation links (newer study → older reference)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Synthetic publication year",
        yaxis={"visible": False},
    )
    st.plotly_chart(graph, width="stretch")
    st.subheader(f"Provenance trace: {selected_id}")
    outgoing = edges.loc[edges["source_id"] == selected_id, "cited_id"].tolist()
    incoming = edges.loc[edges["cited_id"] == selected_id, "source_id"].tolist()
    st.write(
        {
            "publication_year": int(selected["publication_year"]),
            "method_family": selected["method_family"],
            "references": outgoing,
            "cited_by": incoming,
        }
    )

with workflow_tab:
    st.subheader("Evidence and provenance workflow")
    st.markdown(
        """
        1. Generate fictional study metadata and directed references only to older records.
        2. Derive incoming-citation and reference-count graph features.
        3. Hold out a stratified study sample; fit scaled logistic regression with method encoding.
        4. Compare ROC-AUC and Brier score with a prior-probability baseline.
        5. Inspect evidence indicators and trace references without treating citations as quality.
        """
    )
    st.info(
        f"Prior-baseline Brier score: {metrics['baseline_brier']:.3f}. "
        "Evidence readiness is a simulated label, not scientific validity or reproducibility."
    )

left, right = st.columns(2)
left.download_button(
    "Download synthetic study evidence",
    data=scored.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_research_evidence.csv",
    mime="text/csv",
)
right.download_button(
    "Download synthetic citation edges",
    data=edges.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_citation_edges.csv",
    mime="text/csv",
)
st.caption("All study records, attributes, labels, and citation links are fictional.")
