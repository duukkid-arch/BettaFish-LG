"""Top-level StateGraph wiring all subgraphs."""
import os

from langgraph.graph import StateGraph, END, START

from .state import OverallState
from .supervisor import supervisor_node, route_to_next
from agents.query.graph import query_agent_node
from agents.insight.graph import insight_agent_node
from agents.media.graph import media_agent_node
from agents.report.graph import report_agent_node
from agents.devil_advocate.graph import devil_advocate_node


def _make_checkpointer(checkpoint_path: str):
    """v1 hard-coded InMemorySaver while accepting a checkpoint_path argument
    and shipping a CHECKPOINT_DB variable — neither was connected, so resuming
    a run across processes silently did nothing. Now the path is real, with
    an in-memory fallback if the sqlite extra isn't installed."""
    if not checkpoint_path:
        from langgraph.checkpoint.memory import InMemorySaver
        return InMemorySaver(), None
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        import sqlite3

        conn = sqlite3.connect(checkpoint_path, check_same_thread=False)
        return SqliteSaver(conn), conn
    except ImportError:
        from langgraph.checkpoint.memory import InMemorySaver

        print("[graph] langgraph-checkpoint-sqlite unavailable; "
              "falling back to in-memory checkpoints (no cross-process resume)")
        return InMemorySaver(), None


def build_graph(checkpoint_path: str = None):
    if checkpoint_path is None:
        checkpoint_path = os.getenv("CHECKPOINT_DB", "checkpoints.db")

    g = StateGraph(OverallState)

    g.add_node("supervisor", supervisor_node)
    g.add_node("query", query_agent_node)
    g.add_node("insight", insight_agent_node)
    g.add_node("media", media_agent_node)
    g.add_node("devil_advocate", devil_advocate_node)
    g.add_node("report", report_agent_node)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor",
        route_to_next,
        {
            "query": "query",
            "media": "media",
            "insight": "insight",
            "devil_advocate": "devil_advocate",
            "report": "report",
        },
    )
    for agent in ["query", "media", "insight", "devil_advocate"]:
        g.add_edge(agent, "supervisor")
    g.add_edge("report", END)

    checkpointer, _conn = _make_checkpointer(checkpoint_path)
    return g.compile(checkpointer=checkpointer)


def initial_state(topic: str, session_id: str = "default") -> dict:
    """Single source of truth for the starting state — the CLI and the eval
    harness were drifting apart on this."""
    return {
        "topic": topic,
        "session_id": session_id,
        "historical_context": None,
        "stability_hint": None,
        "agent_results": [],
        "evidence_items": [],
        "challenges": [],
        "host_directive": None,
        "debate_round": 0,
        "next_speaker": None,
        "convergence": None,
        "final_report": None,
        "total_tokens": 0,
    }
