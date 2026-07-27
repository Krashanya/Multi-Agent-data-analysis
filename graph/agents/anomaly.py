"""
Anomaly Agent.

Same "deterministic compute -> LLM narrates" pattern as the other agents:
- PyOD's Isolation Forest flags which rows are unusual (numeric columns only).
- For each flagged row, we compute a z-score per numeric column to find which
  specific column(s) deviate most from the dataset's mean -- this is the
  "why" data, computed with plain pandas/numpy, no LLM guessing involved.
- The LLM is only used at the end to phrase those deviations into a
  readable one-sentence explanation per anomaly.
"""

import pandas as pd
import numpy as np
from graph.state import AnomalyResult
from utils.llm import call_llm_json

MIN_ROWS_FOR_DETECTION = 10
TOP_K_FEATURES = 2


def _get_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    # Safety net: Isolation Forest can't handle NaNs. Cleaned data shouldn't
    # have any, but fill defensively in case anomaly detection is run on
    # raw (unclean) data.
    for col in numeric_df.columns:
        if numeric_df[col].isna().any():
            numeric_df[col] = numeric_df[col].fillna(numeric_df[col].median())
    return numeric_df


def _detect_outliers(numeric_df: pd.DataFrame, contamination: float = 0.05):
    """Returns (labels, scores) arrays aligned with numeric_df's row order."""
    from pyod.models.iforest import IForest

    clf = IForest(contamination=contamination, random_state=42)
    clf.fit(numeric_df.values)
    return clf.labels_, clf.decision_scores_


def _top_contributing_features(row: pd.Series, means: pd.Series, stds: pd.Series, top_k: int = TOP_K_FEATURES):
    """
    For a single flagged row, find the columns with the largest |z-score|
    -- these are the features most responsible for the row being unusual.
    Returns a list of dicts: [{"column": ..., "value": ..., "z_score": ...}, ...]
    """
    z_scores = {}
    for col in row.index:
        std = stds[col]
        if std == 0 or pd.isna(std):
            continue
        z_scores[col] = (row[col] - means[col]) / std

    ranked = sorted(z_scores.items(), key=lambda kv: abs(kv[1]), reverse=True)
    return [
        {"column": col, "value": float(row[col]), "z_score": round(float(z), 2)}
        for col, z in ranked[:top_k]
    ]


def _explain_anomalies_with_llm(candidates: list[dict]) -> list[str]:
    """Batch-call the LLM once to phrase each anomaly's top features as a sentence."""
    if not candidates:
        return []

    context_lines = []
    for i, c in enumerate(candidates):
        feature_desc = "; ".join(
            f"{f['column']}={f['value']} (z-score {f['z_score']:+.2f})" for f in c["top_features"]
        )
        context_lines.append(f"{i}. Row {c['row_index']}: {feature_desc}")

    prompt = f"""
You are a data analyst explaining why certain rows were flagged as anomalies
by an outlier detection model. For each row below, write a ONE-SENTENCE
plain-English explanation of why it stands out, based on the given z-scores
(a z-score far from 0 means the value is unusually high or low compared to
the rest of the dataset).

Rows:
{chr(10).join(context_lines)}

Return a JSON array of strings, one explanation per row, in the SAME ORDER
as listed above.
"""
    return call_llm_json(prompt, use_quality_model=False)


def run_anomaly_agent(df: pd.DataFrame, contamination: float = 0.05, top_n: int = 20) -> list[AnomalyResult]:
    """
    Detect unusual rows in df using PyOD's Isolation Forest on numeric
    columns, then explain the top `top_n` most anomalous rows.
    Returns a list of AnomalyResult, sorted by score (most anomalous first).
    Returns [] if there aren't enough rows or numeric columns to analyze.
    """
    numeric_df = _get_numeric_frame(df)

    if len(df) < MIN_ROWS_FOR_DETECTION or numeric_df.shape[1] == 0:
        return []

    labels, scores = _detect_outliers(numeric_df, contamination=contamination)

    means = numeric_df.mean()
    stds = numeric_df.std()

    outlier_positions = [i for i, label in enumerate(labels) if label == 1]
    # Most anomalous first
    outlier_positions.sort(key=lambda i: scores[i], reverse=True)
    outlier_positions = outlier_positions[:top_n]

    candidates = []
    for pos in outlier_positions:
        row = numeric_df.iloc[pos]
        row_index = int(df.index[pos])
        top_features = _top_contributing_features(row, means, stds)
        candidates.append({
            "row_index": row_index,
            "score": float(scores[pos]),
            "top_features": top_features,
        })

    if not candidates:
        return []

    explanations = _explain_anomalies_with_llm(candidates)

    results: list[AnomalyResult] = []
    for c, reason in zip(candidates, explanations):
        results.append({
            "row_index": c["row_index"],
            "score": round(c["score"], 4),
            "reason": reason,
        })

    return results
