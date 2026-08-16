"""Shared state for the top-level graph."""
from typing import TypedDict, Annotated, List, Optional, Dict, Any
from operator import add


class AgentResult(TypedDict):
    agent_name: str
    content: str
    sources: List[str]
    confidence: float


class EvidenceItem(TypedDict):
    """One retrieved document. Kept separately from AgentResult because the
    media metrics and the convergence judge need the raw items, not an
    agent's prose summary of them."""
    agent: str
    title: str
    url: str
    content: str
    published_date: Optional[str]


class OverallState(TypedDict):
    # Input
    topic: str
    session_id: str

    # Memory injected at start
    historical_context: Optional[str]
    stability_hint: Optional[str]

    # Per-agent outputs (append-only)
    agent_results: Annotated[List[AgentResult], add]

    # Raw retrieved documents (append-only) — consumed by media metrics
    evidence_items: Annotated[List[EvidenceItem], add]

    # Structured Devil's Advocate output (append-only) — consumed by retro.py
    challenges: Annotated[List[Dict[str, Any]], add]

    # Forum / debate state
    host_directive: Optional[str]
    debate_round: int
    next_speaker: Optional[str]

    # Convergence verdict from the most recent supervisor turn (overwrite)
    convergence: Optional[Dict[str, Any]]

    # Output
    final_report: Optional[str]

    # Metrics — real measured tokens, summed across nodes
    total_tokens: Annotated[int, add]
