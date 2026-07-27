"""
Visualization Agent.

Design decision (important): the LLM is used ONLY to pick chart types and
columns, returned as structured JSON (ChartSpec). It never writes Plotly
code directly -- that would be fragile (hallucinated column names, broken
syntax). Every suggested spec is validated against the actual dataframe
(columns exist, dtypes are compatible with the chart type) before
rendering, and rendering itself is done with plain, deterministic
Plotly Express calls.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.llm import call_llm_json

ALLOWED_CHART_TYPES = {"histogram", "scatter", "line", "bar", "box"}
MAX_CHARTS_DEFAULT = 6


def suggest_chart_specs(profile: dict, analysis_summary: dict, max_charts: int = MAX_CHARTS_DEFAULT) -> list[dict]:
    """One LLM call: propose a diverse set of chart specs based on the
    already-computed profile/analysis stats (no raw data sent)."""
    context = {
        "column_dtypes": profile.get("dtypes", {}),
        "numeric_summary": analysis_summary.get("numeric_summary", {}),
        "top_correlations": analysis_summary.get("top_correlations", []),
        "categorical_summary": analysis_summary.get("categorical_summary", {}),
    }

    prompt = f"""
You are a data visualization assistant. Based on the dataset summary below,
suggest up to {max_charts} diverse, insightful charts. Use a good MIX of
chart types (don't just suggest histograms). Do NOT suggest a correlation
heatmap -- that is handled separately.

Allowed chart_type values: histogram, scatter, line, bar, box

Guidance per type:
- histogram: x = one numeric column, y = null
- scatter: x and y = two numeric columns (prefer columns from top_correlations)
- box: y = one numeric column, x = one categorical column (or null for no grouping)
- bar: x = one categorical column, y = one numeric column (or null to show counts)
- line: x = a numeric or sequential column, y = one numeric column

Dataset summary:
{context}

Return a JSON array of objects, each with keys: chart_type, x, y, title.
Use null (not the string "null") for an omitted x or y.
"""
    try:
        specs = call_llm_json(prompt, use_quality_model=False)
        if isinstance(specs, list):
            return specs
        return []
    except Exception:
        # If the LLM output can't be parsed, fail gracefully -- the UI
        # will just show no LLM-suggested charts rather than crashing.
        return []


def _is_numeric(df: pd.DataFrame, col) -> bool:
    return col in df.columns and pd.api.types.is_numeric_dtype(df[col])


def _is_categorical(df: pd.DataFrame, col) -> bool:
    return col in df.columns and not pd.api.types.is_numeric_dtype(df[col])


def validate_and_filter_specs(specs: list[dict], df: pd.DataFrame) -> list[dict]:
    """Drop any spec that references missing columns or has incompatible
    dtypes for its chart type -- this is what makes it safe to render
    LLM-suggested specs without risking a crash."""
    valid = []

    for spec in specs:
        chart_type = spec.get("chart_type")
        x = spec.get("x")
        y = spec.get("y")
        title = spec.get("title") or f"{chart_type} chart"

        if chart_type not in ALLOWED_CHART_TYPES:
            continue

        if chart_type == "histogram":
            if _is_numeric(df, x):
                valid.append({"chart_type": chart_type, "x": x, "y": None, "title": title})

        elif chart_type == "scatter":
            if _is_numeric(df, x) and _is_numeric(df, y):
                valid.append({"chart_type": chart_type, "x": x, "y": y, "title": title})

        elif chart_type == "box":
            if _is_numeric(df, y) and (x is None or _is_categorical(df, x)):
                valid.append({"chart_type": chart_type, "x": x, "y": y, "title": title})

        elif chart_type == "bar":
            if x in df.columns and (y is None or _is_numeric(df, y)):
                valid.append({"chart_type": chart_type, "x": x, "y": y, "title": title})

        elif chart_type == "line":
            if x in df.columns and _is_numeric(df, y):
                valid.append({"chart_type": chart_type, "x": x, "y": y, "title": title})

    return valid


def render_chart(spec: dict, df: pd.DataFrame) -> go.Figure:
    """Deterministic Plotly rendering -- no LLM involved at this step."""
    chart_type = spec["chart_type"]
    x, y, title = spec["x"], spec["y"], spec["title"]

    if chart_type == "histogram":
        return px.histogram(df, x=x, title=title)

    elif chart_type == "scatter":
        return px.scatter(df, x=x, y=y, title=title)

    elif chart_type == "box":
        if x:
            return px.box(df, x=x, y=y, title=title)
        return px.box(df, y=y, title=title)

    elif chart_type == "bar":
        if y is None:
            counts = df[x].value_counts().reset_index()
            counts.columns = [x, "count"]
            return px.bar(counts, x=x, y="count", title=title)
        else:
            agg = df.groupby(x, observed=True)[y].mean().reset_index()
            return px.bar(agg, x=x, y=y, title=title)

    elif chart_type == "line":
        sorted_df = df.sort_values(by=x)
        return px.line(sorted_df, x=x, y=y, title=title)

    raise ValueError(f"Unsupported chart_type: {chart_type}")


def render_correlation_heatmap(df: pd.DataFrame):
    """Always-available deterministic chart (no LLM) -- shown alongside
    whatever the LLM suggests, since a correlation heatmap is almost
    always useful when there are 2+ numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return None
    corr = numeric_df.corr(numeric_only=True)
    return px.imshow(corr, text_auto=".2f", title="Correlation Heatmap", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)


def generate_visualizations(profile: dict, analysis_summary: dict, df: pd.DataFrame, max_charts: int = MAX_CHARTS_DEFAULT) -> list[dict]:
    """
    Full pipeline: LLM suggests specs -> validate against df -> return
    the specs that survived validation (rendering happens in the UI layer
    so Streamlit can show each chart as it's produced).
    """
    raw_specs = suggest_chart_specs(profile, analysis_summary, max_charts=max_charts)
    return validate_and_filter_specs(raw_specs, df)
