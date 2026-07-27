"""
Analysis Agent.

Same "deterministic compute -> LLM narrates" pattern as the other agents:
- Summary stats, correlations, and categorical breakdowns are all computed
  with plain pandas/numpy.
- The LLM is used for two things: (1) a short narrative highlighting the
  most notable findings, and (2) answering free-form natural-language
  questions about the data.

Design note on the Q&A feature: rather than sending the LLM the entire
raw dataframe (expensive, and a privacy/token-cost concern on large
datasets), it's given the precomputed summary (stats, correlations,
categorical breakdowns) plus basic shape/dtype info as context. This
covers the large majority of "what does the data show" questions
cheaply. Row-level lookup questions ("what's the name in row 42") are
outside this context on purpose -- the LLM is instructed to say so
rather than guess.
"""

import pandas as pd
import numpy as np
from utils.llm import call_llm, call_llm_json


def _numeric_summary(df: pd.DataFrame) -> dict:
    numeric_df = df.select_dtypes(include=[np.number])
    summary = {}
    for col in numeric_df.columns:
        series = numeric_df[col].dropna()
        if series.empty:
            continue
        summary[col] = {
            "mean": round(float(series.mean()), 3),
            "median": round(float(series.median()), 3),
            "std": round(float(series.std()), 3) if len(series) > 1 else 0.0,
            "min": round(float(series.min()), 3),
            "max": round(float(series.max()), 3),
            "q1": round(float(series.quantile(0.25)), 3),
            "q3": round(float(series.quantile(0.75)), 3),
        }
    return summary


def _top_correlations(df: pd.DataFrame, threshold: float = 0.3, max_pairs: int = 10) -> list[dict]:
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return []

    corr_matrix = numeric_df.corr(numeric_only=True)
    pairs = []
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            corr_val = corr_matrix.iloc[i, j]
            if pd.notna(corr_val) and abs(corr_val) >= threshold:
                pairs.append({
                    "column_a": cols[i],
                    "column_b": cols[j],
                    "correlation": round(float(corr_val), 3),
                })

    pairs.sort(key=lambda p: abs(p["correlation"]), reverse=True)
    return pairs[:max_pairs]


def _categorical_summary(df: pd.DataFrame, max_unique: int = 20, top_n: int = 5) -> dict:
    cat_df = df.select_dtypes(include=["object", "category"])
    summary = {}
    for col in cat_df.columns:
        n_unique = cat_df[col].nunique(dropna=True)
        if 0 < n_unique <= max_unique:
            value_counts = cat_df[col].value_counts().head(top_n)
            summary[col] = {str(k): int(v) for k, v in value_counts.items()}
    return summary


def compute_analysis_summary(df: pd.DataFrame) -> dict:
    """All-pandas computation -- no LLM calls here."""
    return {
        "shape": {"rows": df.shape[0], "columns": df.shape[1]},
        "column_dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "numeric_summary": _numeric_summary(df),
        "top_correlations": _top_correlations(df),
        "categorical_summary": _categorical_summary(df),
    }


def generate_analysis_narrative(summary: dict) -> str:
    """One LLM call to turn the computed summary into a short narrative."""
    prompt = f"""
You are a data analyst. Given this computed summary of a dataset, write a
short (4-6 sentence) narrative highlighting the most notable findings --
particularly any strong correlations, interesting distributions, or
skewed categorical breakdowns. Be specific about column names and numbers.

Dataset summary:
{summary}

Write the narrative now.
"""
    return call_llm(prompt, use_quality_model=True)


def run_analysis_agent(df: pd.DataFrame) -> dict:
    """Returns {"summary": <computed stats>, "narrative": <LLM text>}."""
    summary = compute_analysis_summary(df)
    narrative = generate_analysis_narrative(summary)
    return {"summary": summary, "narrative": narrative}


def answer_data_question(
    analysis_summary: dict,
    narrative: str,
    question: str,
    qa_history: list[dict],
) -> str:
    """
    Answer a natural-language question about the data using the
    precomputed summary as context (not the raw dataframe -- see module
    docstring). qa_history is a list of {"question": ..., "answer": ...}
    from earlier in the session, included so follow-up questions work.
    """
    history_text = ""
    if qa_history:
        recent = qa_history[-5:]  # keep context bounded
        history_text = "\n\nPrevious Q&A this session:\n" + "\n".join(
            f"Q: {h['question']}\nA: {h['answer']}" for h in recent
        )

    prompt = f"""
You are a data analyst assistant. Answer the user's question using ONLY
the dataset summary below. If the summary doesn't contain enough
information to answer confidently (e.g. it asks about a specific row or
a detail not captured in the aggregate stats), say so plainly rather
than guessing.

Dataset summary:
{analysis_summary}

Narrative overview:
{narrative}
{history_text}

Question: {question}

Answer in 2-4 sentences.
"""
    return call_llm(prompt, use_quality_model=True)
