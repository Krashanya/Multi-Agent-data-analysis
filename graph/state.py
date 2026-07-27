"""
Shared state object passed between every node in the LangGraph.

Every agent reads what it needs from this state and writes its
results back into it. The Supervisor looks at which fields are
populated (or empty) to decide which node should run next.

Keeping this as a single TypedDict (rather than separate variables
scattered across the app) is what makes the LangGraph routing logic
simple: routing is just "if state['cleaning_plan'] is None -> go to
Cleaning Agent", etc.
"""

from typing import TypedDict, Optional, List, Dict, Any
import pandas as pd


class CleaningAction(TypedDict):
    action: str          # e.g. "drop_duplicates", "impute_mean", "drop_column"
    column: Optional[str]
    rationale: str
    approved: bool        # set by the human via the Streamlit UI


class AnomalyResult(TypedDict):
    row_index: int
    score: float
    reason: str


class ChartSpec(TypedDict):
    chart_type: str        # "histogram", "scatter", "line", "bar", "box", "heatmap"
    x: Optional[str]
    y: Optional[str]
    title: str


class AgentState(TypedDict, total=False):
    # --- raw input ---
    raw_df: pd.DataFrame
    filename: str

    # --- Profiler Agent output ---
    profile_summary: Dict[str, Any]     # dtypes, missing %, duplicate count, distributions
    quality_score: float
    quality_rationale: str

    # --- Cleaning Agent output / human-in-the-loop ---
    cleaning_plan: Optional[List[CleaningAction]]
    cleaning_approved: bool             # flips True once human submits the review form
    cleaned_df: Optional[pd.DataFrame]

    # --- Anomaly Agent output ---
    anomalies: Optional[List[AnomalyResult]]

    # --- Analysis Agent output ---
    analysis_summary: Optional[Dict[str, Any]]
    qa_history: List[Dict[str, str]]    # [{"question": ..., "answer": ...}]

    # --- Visualization Agent output ---
    chart_specs: Optional[List[ChartSpec]]

    # --- Report Agent output ---
    report_path: Optional[str]

    # --- control flow ---
    next_step: Optional[str]            # set by Supervisor, read by graph router
    session_id: str
