"""
LangGraph wiring -- Phase 8: real Supervisor routing.

Unlike Phases 1-7 (a fixed profiler -> propose_cleaning -> END sequence),
the graph now has a genuine "supervisor" node that decides what runs
next by inspecting the current state, and every agent node loops back
through it. This is the actual "Supervisor decides which agent runs
next based on state, rather than a fixed pipeline" from the original
project spec.

The human-in-the-loop cleaning gate still works naturally here: the
router sends the graph to END whenever a cleaning plan exists but hasn't
been approved yet, handing control back to Streamlit. Once the user
approves and applies cleaning (setting cleaning_approved=True), invoking
the graph again resumes exactly where it left off -- the router simply
sees the earlier steps are already done and moves on to the next
missing piece.

This also means a single compiled_graph.invoke(state) call, made once
cleaning is approved, will automatically run anomaly detection,
analysis, visualization, AND report generation in one shot (looping
through the supervisor between each). The Streamlit app offers this as
an "Autopilot" button, while keeping the individual per-agent buttons
from earlier phases for anyone who wants to inspect results step by step.
"""

from langgraph.graph import StateGraph, END
from graph.state import AgentState
from graph.agents.profiler import run_profiler_agent
from graph.agents.cleaner import generate_cleaning_plan
from graph.agents.anomaly import run_anomaly_agent
from graph.agents.analysis import run_analysis_agent
from graph.agents.visualization import generate_visualizations
from graph.agents.report import run_report_agent


def _anomaly_node(state: AgentState) -> AgentState:
    state["anomalies"] = run_anomaly_agent(state["cleaned_df"])
    return state


def _analysis_node(state: AgentState) -> AgentState:
    state["analysis_summary"] = run_analysis_agent(state["cleaned_df"])
    return state


def _visualization_node(state: AgentState) -> AgentState:
    state["chart_specs"] = generate_visualizations(
        state["profile_summary"], state["analysis_summary"]["summary"], state["cleaned_df"]
    )
    return state


def _report_node(state: AgentState) -> AgentState:
    return run_report_agent(state)


def _supervisor_node(state: AgentState) -> AgentState:
    """Pass-through node -- all the actual decision-making happens in
    route_next() below, via the conditional edge attached to this node."""
    return state


def route_next(state: AgentState) -> str:
    """Inspect the current state and decide which agent should run next.
    This is the Supervisor's core logic."""
    if not state.get("profile_summary"):
        return "profiler"
    if state.get("cleaning_plan") is None:
        return "propose_cleaning"
    if not state.get("cleaning_approved"):
        # Cleaning plan exists but a human hasn't approved/applied it yet --
        # pause here. Streamlit resumes the graph after apply_cleaning_actions().
        return "end"
    if state.get("anomalies") is None:
        return "anomaly"
    if state.get("analysis_summary") is None:
        return "analysis"
    if state.get("chart_specs") is None:
        return "visualization"
    if state.get("report_path") is None:
        return "report"
    return "end"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("supervisor", _supervisor_node)
    graph.add_node("profiler", run_profiler_agent)
    graph.add_node("propose_cleaning", generate_cleaning_plan)
    graph.add_node("anomaly", _anomaly_node)
    graph.add_node("analysis", _analysis_node)
    graph.add_node("visualization", _visualization_node)
    graph.add_node("report", _report_node)

    graph.set_entry_point("supervisor")

    graph.add_conditional_edges(
        "supervisor",
        route_next,
        {
            "profiler": "profiler",
            "propose_cleaning": "propose_cleaning",
            "anomaly": "anomaly",
            "analysis": "analysis",
            "visualization": "visualization",
            "report": "report",
            "end": END,
        },
    )

    # Every agent loops back through the supervisor so it can decide
    # what happens next -- this is what makes the routing dynamic
    # instead of a fixed chain of add_edge calls.
    for node_name in ["profiler", "propose_cleaning", "anomaly", "analysis", "visualization", "report"]:
        graph.add_edge(node_name, "supervisor")

    return graph.compile()


# Build once, reuse across Streamlit reruns
compiled_graph = build_graph()
