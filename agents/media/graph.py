"""Media Agent: analyzes media-side characteristics (sources, propagation, narrative angles)."""
import json
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END, START
from langchain_core.messages import SystemMessage

from tools.llm import get_llm
from tools import usage
from analysis import media_metrics
from graph.state import OverallState


class MediaState(TypedDict):
    topic: str
    directive: str
    prior_sources: List[str]      # URLs collected by Query
    prior_evidence: str
    metrics: Dict[str, Any]       # computed by code, never by the model
    metrics_block: str
    media_profile: Dict[str, Any]  # source diversity, narrative angles, etc.
    media_summary: str


# ──────────────────────────────────────────────────────────────────────────
# Node 1: profile the media landscape from collected sources
# ──────────────────────────────────────────────────────────────────────────
PROFILE_PROMPT = """You are a media landscape analyst.

Topic: {topic}
Source URLs collected so far:
{urls}

Evidence content:
{evidence}

以下指标**已由程序计算完成**，不得修改，也不得输出任何其他统计量：
{metrics_block}

Profile the media landscape. Your job is to INTERPRET the computed numbers
above, not to produce numbers of your own:
1. narrative_angles: 2-3 distinct angles being pushed (e.g. "技术突破叙事", "商业竞争叙事")
2. tone_balance: overall tone leaning ("celebratory", "critical", "neutral", "mixed")
3. interpretation: 1-2 sentences explaining what the computed concentration and
   syndication numbers imply about the reliability of this evidence base

绝对禁止：输出任何上面没有给出的百分比、比例或计数。凡是需要统计的量，只能引用上面的数字。

Output STRICT JSON, nothing else:
{{
  "narrative_angles": ["...", "..."],
  "tone_balance": "...",
  "interpretation": "..."
}}
"""


def profile_media(state: MediaState) -> dict:
    urls_text = "\n".join(f"- {u}" for u in state["prior_sources"][:15]) or "(none)"

    llm = get_llm(tier="default", temperature=0.3)
    prompt = PROFILE_PROMPT.format(
        topic=state["topic"],
        urls=urls_text,
        evidence=state.get("prior_evidence") or "(no evidence)",
        metrics_block=state.get("metrics_block") or "（无可用指标）",
    )
    resp = llm.invoke([SystemMessage(content=prompt)]).content.strip()

    if resp.startswith("```"):
        parts = resp.split("```")
        if len(parts) >= 2:
            resp = parts[1].lstrip("json").strip()

    profile: Dict[str, Any] = {}
    try:
        parsed = json.loads(resp)
        if isinstance(parsed, dict):
            profile = parsed
    except json.JSONDecodeError:
        pass

    if not profile:
        profile = {"narrative_angles": [], "tone_balance": "unknown", "interpretation": ""}

    # The quantitative half comes from code, so a model failure degrades the
    # narrative reading without touching the numbers.
    m = state.get("metrics") or {}
    eci = m.get("echo_chamber_index") or {}
    profile["n_domains"] = m.get("n_domains")
    profile["n_independent_stories"] = m.get("n_independent_stories")
    profile["syndication_rate"] = m.get("syndication_rate")
    profile["hhi"] = m.get("hhi")
    profile["domain_entropy"] = m.get("domain_entropy")
    profile["echo_chamber_risk"] = eci.get("level", "unknown")
    profile["dominant_outlets"] = [d for d, _ in (m.get("top_domains") or [])][:4]

    return {"media_profile": profile}


# ──────────────────────────────────────────────────────────────────────────
# Node 2: synthesize media-side summary
# ──────────────────────────────────────────────────────────────────────────
MEDIA_SUMMARY_PROMPT = """You are a media analyst writing for a sentiment analysis report.

Topic: {topic}
Host directive: {directive}

已计算的指标（**只能引用，不能新造数字**）：
{metrics_block}

Media profile:
- 主导媒体: {outlets}
- 叙事角度: {angles}
- 整体基调: {tone}
- 回音壁风险: {echo}

Write a 200-280 word Chinese summary that:
1. Describes WHO is shaping the narrative (which outlets / angles dominate)
2. 用上面的**独立故事簇数**和**转载率**说明这批证据里有多少是真正独立的观察，
   而不是同一篇稿子的多家转载
3. Flags any narrative angle that the prior agents may have underweighted
4. Does NOT repeat the underlying facts about {topic} itself — focus on the media-LEVEL pattern

Be specific. Avoid generic phrases like "媒体广泛报道".
不要输出任何上面没有给出的百分比或计数。
"""


def synthesize_media(state: MediaState) -> dict:
    p = state["media_profile"]

    llm = get_llm(tier="default", temperature=0.5)
    prompt = MEDIA_SUMMARY_PROMPT.format(
        topic=state["topic"],
        directive=state.get("directive") or "Analyze the media landscape.",
        metrics_block=state.get("metrics_block") or "（无可用指标）",
        outlets=", ".join(p.get("dominant_outlets", [])) or "未识别",
        angles=", ".join(p.get("narrative_angles", [])) or "未识别",
        tone=p.get("tone_balance", "?"),
        echo=p.get("echo_chamber_risk", "?"),
    )
    summary = llm.invoke([SystemMessage(content=prompt)]).content.strip()

    return {"media_summary": summary}


# ──────────────────────────────────────────────────────────────────────────
# Build the subgraph
# ──────────────────────────────────────────────────────────────────────────
def build_media_subgraph():
    g = StateGraph(MediaState)
    g.add_node("profile_media", profile_media)
    g.add_node("synthesize_media", synthesize_media)

    g.add_edge(START, "profile_media")
    g.add_edge("profile_media", "synthesize_media")
    g.add_edge("synthesize_media", END)

    return g.compile()


# ──────────────────────────────────────────────────────────────────────────
# Wrapper
# ──────────────────────────────────────────────────────────────────────────
_subgraph = None


def media_agent_node(state: OverallState) -> dict:
    global _subgraph
    if _subgraph is None:
        _subgraph = build_media_subgraph()

    # Gather URLs and evidence from prior agents
    prior_sources: List[str] = []
    evidence_pieces: List[str] = []
    for r in state.get("agent_results", []):
        prior_sources.extend(r.get("sources", []))
        evidence_pieces.append(f"[{r['agent_name']}]\n{r['content']}")

    # Metrics come from the retrieved documents, not from agent summaries.
    # Devil's Advocate counter-searches are excluded: they are deliberately
    # adversarial retrievals and would distort the picture of the mainstream
    # media landscape.
    items = [it for it in state.get("evidence_items", []) if it.get("agent") == "query"]
    metrics = media_metrics.compute(items)
    metrics_block = media_metrics.render_for_prompt(metrics)

    sub_initial: MediaState = {
        "topic": state["topic"],
        "directive": state.get("host_directive") or "",
        "prior_sources": prior_sources,
        "prior_evidence": "\n\n".join(evidence_pieces) or "(none)",
        "metrics": metrics,
        "metrics_block": metrics_block,
        "media_profile": {},
        "media_summary": "",
    }

    with usage.scope() as tokens:
        result = _subgraph.invoke(sub_initial)

    # Confidence now reflects how much independent evidence there actually is,
    # rather than merely whether any URL showed up.
    n_stories = metrics.get("n_independent_stories") or 0
    conf = 0.3 if n_stories == 0 else min(0.9, 0.4 + 0.1 * n_stories)

    return {
        "agent_results": [{
            "agent_name": "media",
            "content": result["media_summary"],
            "sources": prior_sources[:10],  # carry forward the URLs for report citation
            "confidence": round(conf, 2),
        }],
        "total_tokens": tokens.total_tokens,
    }