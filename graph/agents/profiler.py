"""
Profiler Agent.

Design choice: all the actual statistics are computed deterministically
with pandas/numpy (no LLM involved) -- this keeps results reproducible
and free. The LLM is only used afterwards to turn those stats into a
short, readable rationale for the quality score. This pattern (deterministic
compute -> LLM narrates) repeats across every agent in this project.
"""

import pandas as pd
import numpy as np
from graph.state import AgentState
from utils.llm import call_llm


def _compute_profile(df: pd.DataFrame) -> dict:
    n_rows, n_cols = df.shape
    missing_pct = (df.isna().sum() / n_rows * 100).round(2).to_dict()
    dtypes = df.dtypes.astype(str).to_dict()
    n_duplicates = int(df.duplicated().sum())

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    distributions = {}
    for col in numeric_cols:
        distributions[col] = {
            "mean": float(df[col].mean()) if not df[col].isna().all() else None,
            "std": float(df[col].std()) if not df[col].isna().all() else None,
            "min": float(df[col].min()) if not df[col].isna().all() else None,
            "max": float(df[col].max()) if not df[col].isna().all() else None,
        }

    sparse_cols = [c for c, pct in missing_pct.items() if pct > 50]

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "dtypes": dtypes,
        "missing_pct": missing_pct,
        "n_duplicates": n_duplicates,
        "distributions": distributions,
        "sparse_cols": sparse_cols,
    }


def _compute_quality_score(profile: dict) -> float:
    """
    Simple, explainable scoring formula (0-100):
    - starts at 100
    - subtracts for missing data (avg missing % across columns, weighted)
    - subtracts for duplicate rows
    - subtracts for very sparse columns (>50% missing)
    """
    score = 100.0
    avg_missing = np.mean(list(profile["missing_pct"].values())) if profile["missing_pct"] else 0
    score -= avg_missing * 0.5

    dup_ratio = profile["n_duplicates"] / profile["n_rows"] if profile["n_rows"] else 0
    score -= dup_ratio * 100 * 0.3

    score -= len(profile["sparse_cols"]) * 5

    return round(max(0.0, min(100.0, score)), 1)


def run_profiler_agent(state: AgentState) -> AgentState:
    df = state["raw_df"]

    profile = _compute_profile(df)
    quality_score = _compute_quality_score(profile)

    prompt = f"""
You are a data quality analyst. Given this dataset profile, write a short
(3-4 sentence) plain-English summary of the data's health and the main
issues to be aware of. Be specific about column names.

Dataset profile:
- Rows: {profile['n_rows']}, Columns: {profile['n_cols']}
- Duplicate rows: {profile['n_duplicates']}
- Missing % by column: {profile['missing_pct']}
- Very sparse columns (>50% missing): {profile['sparse_cols']}
- Computed quality score: {quality_score}/100

Write the summary now.
"""
    rationale = call_llm(prompt, use_quality_model=False)

    state["profile_summary"] = profile
    state["quality_score"] = quality_score
    state["quality_rationale"] = rationale
    return state
