"""
Autonomous Multi-Agent Data Analysis System
Phase 1/2: CSV upload -> Profiler Agent -> display results.

More agents (Cleaning, Anomaly, Analysis, Visualization, Report) get
wired into graph/supervisor.py in later phases -- this file shouldn't
need much rework as they're added since it just calls compiled_graph.invoke().
"""

import os
import streamlit as st
import pandas as pd

from graph.supervisor import compiled_graph
from graph.agents.cleaner import apply_cleaning_actions
from graph.agents.anomaly import run_anomaly_agent
from graph.agents.analysis import run_analysis_agent, answer_data_question
from graph.agents.visualization import generate_visualizations, render_chart, render_correlation_heatmap
from graph.agents.report import run_report_agent
from memory.faiss_store import MEMORY_AVAILABLE, search_similar_sessions

st.set_page_config(page_title="Autonomous Data Agent", page_icon="🗂️", layout="wide")

# -------------------------------------------------------------
# Custom theming (cosmetic only -- no effect on agent logic).
# Palette: light background, warm coffee/brown accents.
# Widget-level colors (buttons, sliders, checkboxes) come from
# .streamlit/config.toml; this CSS block handles everything else
# Streamlit doesn't expose a theme setting for.
# -------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Nunito:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Nunito', sans-serif;
}

/* Headings */
h1, h2, h3 {
    font-family: 'Poppins', sans-serif !important;
    color: #4E2E1E !important;
}
h1 {
    border-bottom: 3px solid #C08552;
    padding-bottom: 10px;
    letter-spacing: 0.3px;
}
h2, h3 {
    border-bottom: 1px solid #E4D3BB;
    padding-bottom: 6px;
    margin-top: 30px !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #8B5E3C, #6F4E37);
    color: #FBF7F2 !important;
    border: none;
    border-radius: 10px;
    padding: 0.5em 1.3em;
    font-weight: 600;
    box-shadow: 0 2px 6px rgba(111, 78, 55, 0.25);
    transition: transform 0.08s ease, box-shadow 0.15s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #6F4E37, #4E2E1E);
    box-shadow: 0 4px 10px rgba(111, 78, 55, 0.35);
    transform: translateY(-1px);
}

/* Alert boxes (success/info/warning) get a warm tan treatment */
div[data-testid="stAlert"] {
    background-color: #F5EADA !important;
    border-left: 5px solid #8B5E3C !important;
    border-radius: 8px;
}

/* Metric values */
div[data-testid="stMetricValue"] {
    color: #6F4E37 !important;
    font-weight: 700;
}

/* Expander headers */
div[data-testid="stExpander"] summary {
    font-family: 'Poppins', sans-serif;
    color: #4E2E1E;
}

/* Hide default Streamlit chrome (menu/footer) for a cleaner, less "templated" look */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

/* Custom header card */
.app-header {
    background: linear-gradient(135deg, #F5EADA, #EADFCB);
    border: 1px solid #E4D3BB;
    border-radius: 14px;
    padding: 24px 32px;
    margin-bottom: 24px;
}
.app-header h1 {
    border-bottom: none;
    margin: 0;
    padding: 0;
}
.app-header p {
    color: #7A5B44;
    margin: 6px 0 0 0;
    font-size: 1.02em;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="app-header">
        <h1>⚡ SYNAPSE — Autonomous Multi-AgentAnalysis Studio</h1>
        <p>Upload a CSV. Agents will profile, clean, analyze, and report on it — with your approval at key steps.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "state" not in st.session_state:
    st.session_state.state = None

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Preview")
    st.dataframe(df.head(20), use_container_width=True)

    # -------------------------------------------------------------
    # Phase 8: FAISS session memory -- surface similar past sessions
    # -------------------------------------------------------------
    if MEMORY_AVAILABLE:
        query_text = f"{uploaded_file.name}: columns {', '.join(df.columns.astype(str))}"
        similar_sessions = search_similar_sessions(query_text, top_k=3)
        if similar_sessions:
            with st.expander(f"📚 {len(similar_sessions)} similar past session(s) found"):
                for s in similar_sessions:
                    st.write(
                        f"**{s.get('filename', 'unknown')}** ({s.get('timestamp', '')}) — "
                        f"quality score {s.get('quality_score', 'N/A')}, "
                        f"{s.get('n_rows', '?')} rows × {s.get('n_cols', '?')} cols"
                    )
                    st.caption(s.get("summary_text", ""))
    else:
        st.caption("💡 Session memory (FAISS) isn't available in this environment — install `faiss-cpu` and `sentence-transformers` to enable it.")

    if st.button("Analyze Dataset", type="primary"):
        with st.spinner("Profiler Agent is analyzing your dataset, then Cleaning Agent is drafting a plan..."):
            initial_state = {
                "raw_df": df,
                "filename": uploaded_file.name,
                "session_id": "local-dev-session",
                "qa_history": [],
            }
            result_state = compiled_graph.invoke(initial_state)
            st.session_state.state = result_state

if st.session_state.state is not None:
    state = st.session_state.state

    st.divider()
    st.subheader("📊 Data Quality Report")

    col1, col2 = st.columns([1, 3])
    with col1:
        st.metric("Quality Score", f"{state['quality_score']} / 100")
    with col2:
        st.write(state["quality_rationale"])

    profile = state["profile_summary"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", profile["n_rows"])
    c2.metric("Columns", profile["n_cols"])
    c3.metric("Duplicate rows", profile["n_duplicates"])

    st.write("**Missing values by column (%)**")
    missing_df = pd.DataFrame.from_dict(
        profile["missing_pct"], orient="index", columns=["missing_%"]
    ).sort_values("missing_%", ascending=False)
    st.dataframe(missing_df, use_container_width=True)

    if profile["sparse_cols"]:
        st.warning(f"Very sparse columns (>50% missing): {', '.join(profile['sparse_cols'])}")

    with st.expander("Column data types"):
        st.json(profile["dtypes"])

    with st.expander("Numeric column distributions"):
        st.json(profile["distributions"])

    # -------------------------------------------------------------
    # Phase 3: Cleaning Agent -- human-in-the-loop review
    # -------------------------------------------------------------
    st.divider()
    st.subheader("🧹 Cleaning Agent — Review Before Applying")

    cleaning_plan = state.get("cleaning_plan") or []

    if not cleaning_plan:
        st.success("No cleaning actions were needed — your data already looks clean!")
    else:
        st.write(
            "The Cleaning Agent proposed the following actions. "
            "Uncheck anything you don't want, then click **Apply Approved Actions**. "
            "Nothing is applied to your data until you confirm."
        )

        plan_df = pd.DataFrame(cleaning_plan)
        plan_df = plan_df[["approved", "action", "column", "rationale"]]

        edited_plan_df = st.data_editor(
            plan_df,
            use_container_width=True,
            hide_index=True,
            disabled=["action", "column", "rationale"],
            column_config={
                "approved": st.column_config.CheckboxColumn("Apply?"),
                "action": "Action",
                "column": "Column",
                "rationale": "Why",
            },
            key="cleaning_plan_editor",
        )

        if st.button("Apply Approved Actions", type="primary"):
            approved_actions = edited_plan_df.to_dict("records")
            with st.spinner("Applying approved cleaning actions..."):
                cleaned_df, log = apply_cleaning_actions(state["raw_df"], approved_actions)
                state["cleaned_df"] = cleaned_df
                state["cleaning_approved"] = True
                state["cleaning_log"] = log
                st.session_state.cleaning_log = log
                st.session_state.state = state

    # Show results if cleaning has been applied
    if state.get("cleaned_df") is not None:
        st.success("Cleaning applied.")

        c1, c2 = st.columns(2)
        c1.metric("Rows before", len(state["raw_df"]))
        c2.metric("Rows/cols after", f"{state['cleaned_df'].shape[0]} / {state['cleaned_df'].shape[1]}")

        if st.session_state.get("cleaning_log"):
            st.write("**What changed:**")
            for line in st.session_state.cleaning_log:
                st.write(f"- {line}")

        st.write("**Preview of cleaned data**")
        st.dataframe(state["cleaned_df"].head(20), use_container_width=True)

        st.download_button(
            "Download cleaned CSV",
            data=state["cleaned_df"].to_csv(index=False),
            file_name="cleaned_data.csv",
            mime="text/csv",
        )

        # -------------------------------------------------------------
        # Phase 8: Autopilot -- one call, real Supervisor routing decides
        # everything remaining (anomaly -> analysis -> visualization ->
        # report), rather than you clicking each agent's button below.
        # -------------------------------------------------------------
        st.divider()
        st.write(
            "**🚀 Autopilot:** run all remaining steps automatically "
            "(anomaly detection → analysis → visualization → report), "
            "or use the individual agent sections below to go step by step."
        )
        if st.button("Run Remaining Steps Automatically"):
            with st.spinner("Supervisor is routing through the remaining agents..."):
                state = compiled_graph.invoke(state)
                st.session_state.state = state
            st.success("Autopilot finished — scroll down to see every agent's results.")

        # -------------------------------------------------------------
        # Phase 4: Anomaly Agent
        # -------------------------------------------------------------
        st.divider()
        st.subheader("🚨 Anomaly Agent — Unusual Rows")

        contamination = st.slider(
            "Sensitivity (expected % of rows that are anomalies)",
            min_value=1, max_value=20, value=5, step=1,
            help="Higher values flag more rows as anomalies.",
        ) / 100.0

        if st.button("Detect Anomalies"):
            with st.spinner("Anomaly Agent is scanning for unusual rows..."):
                anomalies = run_anomaly_agent(state["cleaned_df"], contamination=contamination)
                state["anomalies"] = anomalies
                st.session_state.state = state

        anomalies = state.get("anomalies")
        if anomalies is not None:
            if not anomalies:
                st.success("No significant anomalies detected in the cleaned data.")
            else:
                st.write(f"**{len(anomalies)} anomalous row(s) found** (most unusual first):")

                anomaly_rows = []
                for a in anomalies:
                    row_data = state["cleaned_df"].loc[a["row_index"]].to_dict()
                    anomaly_rows.append({
                        "row_index": a["row_index"],
                        "anomaly_score": a["score"],
                        "why": a["reason"],
                        **row_data,
                    })
                anomaly_df = pd.DataFrame(anomaly_rows)
                st.dataframe(anomaly_df, use_container_width=True, hide_index=True)

        # -------------------------------------------------------------
        # Phase 5: Analysis Agent
        # -------------------------------------------------------------
        st.divider()
        st.subheader("📈 Analysis Agent — Stats, Correlations & Q&A")

        if st.button("Run Analysis"):
            with st.spinner("Analysis Agent is computing stats and correlations..."):
                analysis = run_analysis_agent(state["cleaned_df"])
                state["analysis_summary"] = analysis
                st.session_state.state = state

        analysis = state.get("analysis_summary")
        if analysis is not None:
            st.write(analysis["narrative"])

            summary = analysis["summary"]

            with st.expander("Numeric summary stats"):
                st.json(summary["numeric_summary"])

            if summary["top_correlations"]:
                st.write("**Strongest correlations**")
                corr_df = pd.DataFrame(summary["top_correlations"])
                st.dataframe(corr_df, use_container_width=True, hide_index=True)
            else:
                st.caption("No strong correlations (|r| ≥ 0.3) found between numeric columns.")

            if summary["categorical_summary"]:
                with st.expander("Categorical breakdowns"):
                    st.json(summary["categorical_summary"])

            st.divider()
            st.write("**Ask a question about your data**")

            if "qa_history" not in state or state["qa_history"] is None:
                state["qa_history"] = []

            question = st.text_input(
                "e.g. \"Which factors seem most correlated with survival?\"",
                key="qa_question_input",
            )

            if st.button("Ask") and question.strip():
                with st.spinner("Thinking..."):
                    answer = answer_data_question(
                        analysis["summary"], analysis["narrative"], question, state["qa_history"]
                    )
                    state["qa_history"].append({"question": question, "answer": answer})
                    st.session_state.state = state

            if state["qa_history"]:
                st.write("**Conversation:**")
                for turn in reversed(state["qa_history"]):
                    st.markdown(f"**Q: {turn['question']}**")
                    st.write(turn["answer"])

        # -------------------------------------------------------------
        # Phase 6: Visualization Agent
        # -------------------------------------------------------------
        st.divider()
        st.subheader("📊 Visualization Agent — Auto-Generated Charts")

        # Correlation heatmap is always available deterministically (no LLM)
        heatmap_fig = render_correlation_heatmap(state["cleaned_df"])
        if heatmap_fig is not None:
            st.plotly_chart(heatmap_fig, use_container_width=True)

        if analysis is None:
            st.caption("Run the Analysis Agent above first to unlock chart suggestions.")
        else:
            if st.button("Generate Charts"):
                with st.spinner("Visualization Agent is picking and rendering charts..."):
                    chart_specs = generate_visualizations(
                        profile, analysis["summary"], state["cleaned_df"]
                    )
                    state["chart_specs"] = chart_specs
                    st.session_state.state = state

            chart_specs = state.get("chart_specs")
            if chart_specs is not None:
                if not chart_specs:
                    st.warning("No valid chart suggestions were generated — try running Analysis again.")
                else:
                    for spec in chart_specs:
                        fig = render_chart(spec, state["cleaned_df"])
                        st.plotly_chart(fig, use_container_width=True)

        # -------------------------------------------------------------
        # Phase 7: Report Agent
        # -------------------------------------------------------------
        st.divider()
        st.subheader("📄 Report Agent — Compile Full Report")
        st.caption("Compiles the quality score, cleaning log, anomalies, analysis, and charts into one downloadable HTML report.")

        if st.button("Generate Report", type="primary"):
            with st.spinner("Report Agent is compiling the final report..."):
                state = run_report_agent(state)
                st.session_state.state = state

        if state.get("report_path"):
            st.success(f"Report generated: {state['report_path']}")
            with open(state["report_path"], "r", encoding="utf-8") as f:
                report_bytes = f.read()
            st.download_button(
                "Download HTML Report",
                data=report_bytes,
                file_name=os.path.basename(state["report_path"]),
                mime="text/html",
            )
            with st.expander("Preview report"):
                st.components.v1.html(report_bytes, height=600, scrolling=True)
