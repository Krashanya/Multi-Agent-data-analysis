"""
Cleaning Agent.

Same pattern as the Profiler: candidate actions are generated
deterministically from the profile stats (guarantees valid column names
and action types every time), then the LLM is used only to write a
short human-readable rationale for each one.

Human-in-the-loop: `generate_cleaning_plan` only PROPOSES actions.
Nothing is applied to the dataframe until the user reviews/edits the
plan in the Streamlit UI and `apply_cleaning_actions` is called with
the approved subset.
"""

import pandas as pd
import numpy as np
from graph.state import AgentState, CleaningAction
from utils.llm import call_llm_json


def _generate_candidate_actions(profile: dict, df: pd.DataFrame) -> list[dict]:
    actions = []

    if profile["n_duplicates"] > 0:
        actions.append({
            "action": "drop_duplicates",
            "column": None,
        })

    sparse_cols = set(profile["sparse_cols"])

    for col, pct in profile["missing_pct"].items():
        if col in sparse_cols:
            actions.append({
                "action": "drop_column",
                "column": col,
            })
        elif pct > 0:
            if pd.api.types.is_numeric_dtype(df[col]):
                actions.append({
                    "action": "impute_median",
                    "column": col,
                })
            else:
                actions.append({
                    "action": "impute_mode",
                    "column": col,
                })

    return actions


def _add_rationales(actions: list[dict], profile: dict) -> list[dict]:
    """Batch-call the LLM once to add a short rationale to every action."""
    if not actions:
        return []

    context_lines = []
    for a in actions:
        col = a["column"]
        if col:
            pct = profile["missing_pct"].get(col, "N/A")
            context_lines.append(f"- {a['action']} on column '{col}' (missing: {pct}%)")
        else:
            context_lines.append(f"- {a['action']} ({profile['n_duplicates']} duplicate rows found)")

    prompt = f"""
You are a data cleaning assistant. For each of the following proposed
cleaning actions, write a ONE-SENTENCE plain-English rationale explaining
why this action is recommended.

Actions:
{chr(10).join(context_lines)}

Return a JSON array of strings, one rationale per action, in the SAME ORDER
as listed above. Example format: ["rationale 1", "rationale 2"]
"""
    rationales = call_llm_json(prompt, use_quality_model=False)

    for a, rationale in zip(actions, rationales):
        a["rationale"] = rationale

    return actions


def generate_cleaning_plan(state: AgentState) -> AgentState:
    """Propose a cleaning plan. Does NOT modify raw_df -- proposal only."""
    df = state["raw_df"]
    profile = state["profile_summary"]

    candidates = _generate_candidate_actions(profile, df)
    candidates = _add_rationales(candidates, profile)

    plan: list[CleaningAction] = [
        {
            "action": a["action"],
            "column": a["column"],
            "rationale": a["rationale"],
            "approved": True,  # default checked; user can uncheck in the UI
        }
        for a in candidates
    ]

    state["cleaning_plan"] = plan
    state["cleaning_approved"] = False
    return state


def apply_cleaning_actions(df: pd.DataFrame, approved_actions: list[CleaningAction]) -> tuple[pd.DataFrame, list[str]]:
    """
    Apply only the approved actions to a COPY of df.
    Returns (cleaned_df, log) where log is a list of human-readable
    strings describing what was actually done -- shown in the UI as
    a receipt of what changed.
    """
    cleaned = df.copy()
    log = []

    for action in approved_actions:
        if not action.get("approved", False):
            continue

        act_type = action["action"]
        col = action.get("column")

        if act_type == "drop_duplicates":
            before = len(cleaned)
            cleaned = cleaned.drop_duplicates()
            removed = before - len(cleaned)
            log.append(f"Dropped {removed} duplicate row(s).")

        elif act_type == "drop_column" and col in cleaned.columns:
            missing_pct = round(cleaned[col].isna().mean() * 100, 1)
            cleaned = cleaned.drop(columns=[col])
            log.append(f"Dropped column '{col}' ({missing_pct}% missing).")

        elif act_type == "impute_median" and col in cleaned.columns:
            n_missing = int(cleaned[col].isna().sum())
            median_val = cleaned[col].median()
            cleaned[col] = cleaned[col].fillna(median_val)
            log.append(f"Imputed {n_missing} missing value(s) in '{col}' with median ({round(median_val, 2)}).")

        elif act_type == "impute_mode" and col in cleaned.columns:
            n_missing = int(cleaned[col].isna().sum())
            mode_series = cleaned[col].mode()
            if not mode_series.empty:
                mode_val = mode_series.iloc[0]
                cleaned[col] = cleaned[col].fillna(mode_val)
                log.append(f"Imputed {n_missing} missing value(s) in '{col}' with mode ('{mode_val}').")

    return cleaned, log
