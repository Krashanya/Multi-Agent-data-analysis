"""
Report Agent.

Same "deterministic assembly, LLM narrates" pattern as the rest of the
pipeline: the ONE LLM call here writes a short executive summary tying
together what every other agent found. Everything else -- formatting
tables, embedding charts, building the HTML -- is plain Jinja2 templating,
so the report's structure is always valid even if the LLM's summary
prose is skipped or fails.

Output format: a single self-contained HTML file (charts embedded via
Plotly's to_html, no external files needed). PDF export is deliberately
left out for now -- libraries like weasyprint/pdfkit pull in system-level
dependencies (a headless browser or wkhtmltopdf binary) that are brittle
to install cross-platform, especially on Windows. HTML opens everywhere
and is easy to print-to-PDF from a browser if a PDF is needed.
"""

import os
from datetime import datetime
from jinja2 import Template
from utils.llm import call_llm

REPORT_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{{ title }}</title>
<style>
  body { font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; max-width: 960px; margin: 40px auto; padding: 0 20px; color: #1a1a1a; line-height: 1.5; }
  h1 { border-bottom: 3px solid #4A90D9; padding-bottom: 10px; }
  h2 { color: #2c3e50; margin-top: 40px; border-bottom: 1px solid #ddd; padding-bottom: 6px; }
  .meta { color: #777; font-size: 0.9em; margin-bottom: 30px; }
  .score-box { display: inline-block; background: #f0f6fc; border: 1px solid #4A90D9; border-radius: 8px; padding: 16px 24px; margin: 10px 0; }
  .score-box .score { font-size: 2em; font-weight: bold; color: #2c3e50; }
  table { border-collapse: collapse; width: 100%; margin: 12px 0; }
  th, td { border: 1px solid #ddd; padding: 8px 12px; text-align: left; font-size: 0.9em; }
  th { background: #f5f5f5; }
  ul { padding-left: 20px; }
  .chart-container { margin: 20px 0; }
  .summary-box { background: #fafafa; border-left: 4px solid #4A90D9; padding: 16px 20px; margin: 20px 0; }
</style>
</head>
<body>

<h1>{{ title }}</h1>
<div class="meta">Generated {{ generated_at }} &middot; {{ filename }}</div>

<div class="summary-box">
  <strong>Executive Summary</strong>
  <p>{{ executive_summary }}</p>
</div>

<h2>Data Quality</h2>
<div class="score-box">
  <div class="score">{{ quality_score }}/100</div>
</div>
<p>{{ quality_rationale }}</p>
<p><strong>Shape:</strong> {{ n_rows }} rows &times; {{ n_cols }} columns</p>

{% if cleaning_log %}
<h2>Cleaning Actions Applied</h2>
<ul>
{% for line in cleaning_log %}
  <li>{{ line }}</li>
{% endfor %}
</ul>
{% endif %}

{% if anomalies %}
<h2>Anomalies Detected ({{ anomalies|length }})</h2>
<table>
<tr><th>Row</th><th>Score</th><th>Why</th></tr>
{% for a in anomalies %}
<tr><td>{{ a.row_index }}</td><td>{{ "%.4f"|format(a.score) }}</td><td>{{ a.reason }}</td></tr>
{% endfor %}
</table>
{% endif %}

{% if analysis_narrative %}
<h2>Analysis</h2>
<p>{{ analysis_narrative }}</p>

{% if top_correlations %}
<h3>Strongest Correlations</h3>
<table>
<tr><th>Column A</th><th>Column B</th><th>Correlation</th></tr>
{% for c in top_correlations %}
<tr><td>{{ c.column_a }}</td><td>{{ c.column_b }}</td><td>{{ c.correlation }}</td></tr>
{% endfor %}
</table>
{% endif %}
{% endif %}

{% if chart_htmls %}
<h2>Visualizations</h2>
{% for chart_html in chart_htmls %}
<div class="chart-container">{{ chart_html|safe }}</div>
{% endfor %}
{% endif %}

</body>
</html>
"""


def generate_executive_summary(context: dict) -> str:
    """One LLM call synthesizing findings across every agent into a short
    executive summary (this is the only LLM call in the report pipeline)."""
    prompt = f"""
You are writing the executive summary for an automated data analysis report.
Given the findings below from each stage of the pipeline, write a concise
(4-6 sentence) executive summary a busy stakeholder could read in 20 seconds.
Mention the data quality, anything notable cleaned, key anomalies, and the
most important analytical finding.

Findings:
- Quality score: {context.get('quality_score')}/100
- Quality notes: {context.get('quality_rationale')}
- Cleaning actions applied: {context.get('cleaning_log')}
- Number of anomalies detected: {context.get('n_anomalies')}
- Analysis narrative: {context.get('analysis_narrative')}
- Top correlations: {context.get('top_correlations')}

Write the executive summary now.
"""
    return call_llm(prompt, use_quality_model=True)


def build_report_html(state: dict) -> str:
    """Pure assembly -- no LLM calls except the one executive summary
    generated just before this is called."""
    profile = state.get("profile_summary", {})
    cleaned_df = state.get("cleaned_df")
    raw_df = state.get("raw_df")
    df_for_shape = cleaned_df if cleaned_df is not None else raw_df

    analysis = state.get("analysis_summary")
    analysis_narrative = analysis["narrative"] if analysis else None
    top_correlations = analysis["summary"]["top_correlations"] if analysis else []

    anomalies = state.get("anomalies") or []

    context = {
        "quality_score": state.get("quality_score"),
        "quality_rationale": state.get("quality_rationale"),
        "cleaning_log": state.get("cleaning_log"),
        "n_anomalies": len(anomalies),
        "analysis_narrative": analysis_narrative,
        "top_correlations": top_correlations,
    }
    executive_summary = generate_executive_summary(context)

    chart_htmls = []
    figs = state.get("_report_figs", [])  # populated by the Streamlit layer just before calling this
    for i, fig in enumerate(figs):
        include_js = "cdn" if i == 0 else False
        chart_htmls.append(fig.to_html(full_html=False, include_plotlyjs=include_js))

    template = Template(REPORT_TEMPLATE)
    return template.render(
        title="Autonomous Data Analysis Report",
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        filename=state.get("filename", "dataset.csv"),
        executive_summary=executive_summary,
        quality_score=context["quality_score"],
        quality_rationale=context["quality_rationale"],
        n_rows=df_for_shape.shape[0] if df_for_shape is not None else "N/A",
        n_cols=df_for_shape.shape[1] if df_for_shape is not None else "N/A",
        cleaning_log=state.get("cleaning_log"),
        anomalies=anomalies,
        analysis_narrative=analysis_narrative,
        top_correlations=top_correlations,
        chart_htmls=chart_htmls,
    )


def save_report(html: str, output_dir: str = "reports") -> str:
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"report_{timestamp}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


def run_report_agent(state: dict) -> dict:
    """
    Full report step: builds the chart figures needed for embedding,
    generates the HTML, saves it to disk, and persists a session summary
    to FAISS memory. This is the single source of truth for "generate
    the report" -- used both by the manual Streamlit button and by the
    LangGraph Supervisor's automatic routing (Phase 8), so there's no
    duplicated logic between the two paths.
    """
    from graph.agents.visualization import render_chart, render_correlation_heatmap
    from memory.faiss_store import save_session_summary

    cleaned_df = state.get("cleaned_df")
    figs = []
    if cleaned_df is not None:
        heatmap_fig = render_correlation_heatmap(cleaned_df)
        if heatmap_fig is not None:
            figs.append(heatmap_fig)
        for spec in (state.get("chart_specs") or []):
            figs.append(render_chart(spec, cleaned_df))
    state["_report_figs"] = figs

    html = build_report_html(state)
    state["report_path"] = save_report(html)

    # Persist a short summary of this session so future sessions can find it.
    analysis = state.get("analysis_summary")
    narrative = analysis["narrative"] if analysis else state.get("quality_rationale", "")
    summary_text = (
        f"{state.get('filename', 'dataset.csv')}: "
        f"{cleaned_df.shape[0] if cleaned_df is not None else '?'} rows, "
        f"{cleaned_df.shape[1] if cleaned_df is not None else '?'} columns, "
        f"quality score {state.get('quality_score')}. {narrative}"
    )
    save_session_summary(summary_text, {
        "filename": state.get("filename"),
        "quality_score": state.get("quality_score"),
        "n_rows": cleaned_df.shape[0] if cleaned_df is not None else None,
        "n_cols": cleaned_df.shape[1] if cleaned_df is not None else None,
    })

    return state
