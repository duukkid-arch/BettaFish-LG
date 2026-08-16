"""Report Agent: synthesizes the final Markdown report from all contributions.

Section 6 changed shape. v1 handed two truncated report bodies to an LLM and
asked for a diff, which is how a demo report ended up asserting conclusions
the previous report never contained. Now:

    extract_claims  -> LLM turns THIS report into atomic (aspect, claim, stance)
    build_evolution -> pure function diffs the aspect table against the prior
                       run and renders section 6, quoting prior claims verbatim
                       out of the database

Section 7 is the convergence appendix: why the run stopped when it did.
"""
from datetime import datetime
from pathlib import Path
from typing import TypedDict, List, Optional, Dict, Any

from langgraph.graph import StateGraph, END, START
from langchain_core.messages import SystemMessage

from tools.llm import get_llm
from tools import usage
from memory.sqlite_memory import save_report, get_latest_report, save_usage
from memory import claims as claims_mod
from graph import convergence
from graph.state import OverallState


class ReportState(TypedDict):
    topic: str
    session_id: str
    all_evidence: str
    all_sources: List[str]
    prior_report: Optional[Dict[str, Any]]
    prior_claims: List[Dict[str, str]]
    current_claims: List[Dict[str, str]]
    challenges: List[Dict[str, Any]]
    convergence_log: List[Dict[str, Any]]
    convergence_verdict: Optional[Dict[str, Any]]
    report_md: str
    summary: str
    saved_path: str
    run_id: Optional[int]


REPORT_PROMPT = """你是一名资深舆情分析师。请基于以下多 Agent 调研结果，撰写一份结构化舆情分析报告。

分析主题：{topic}

各 Agent 的调研产出：
{evidence}

请生成一份 Markdown 格式的报告，**严格使用以下 5 段结构**：

# {topic} 舆情分析报告

## 1. 执行摘要
（150-200 字，提炼核心结论与最关键的 3-4 个洞察。如果有 Devil's Advocate 的对抗性观点，必须吸收。）

## 2. 核心事实与数据
（300-400 字，整合 Query Agent 找到的事实性信息，引用具体数字、benchmark、时间节点）

## 3. 多维度深度分析
（300-400 字，整合 Insight Agent 的深度洞察，按维度展开）

## 4. 媒体生态与叙事
（200-300 字，整合 Media Agent 的媒体格局分析。其中的统计量已由程序计算，只能引用，不得新造数字。）

## 5. 风险提示与展望
（200-300 字，融入 Devil's Advocate 提出的关键质疑，给出可追踪的信号）

要求：
- 不重复同一信息——各段聚焦不同层次
- 引用具体数字与事实，不要空泛
- 末尾不要写"总的来说"这种废话
- 不要自行添加第 6、7 节或"参考资料"段落（系统会自动追加）
"""


def synthesize_report(state: ReportState) -> dict:
    llm = get_llm(tier="premium", temperature=0.5)
    prompt = REPORT_PROMPT.format(topic=state["topic"], evidence=state["all_evidence"])
    return {"report_md": llm.invoke([SystemMessage(content=prompt)]).content.strip()}


def extract_claims_node(state: ReportState) -> dict:
    """The only generative step in the evolution pipeline."""
    prior_aspects = [c["aspect"] for c in state.get("prior_claims", [])]
    try:
        current = claims_mod.extract_claims(state["topic"], state["report_md"], prior_aspects)
    except Exception as e:
        print(f"[claims] extraction failed: {type(e).__name__}: {e}")
        current = []
    return {"current_claims": current}


def build_evolution(state: ReportState) -> dict:
    """Pure. No model call, so it cannot invent a prior conclusion."""
    prior = state.get("prior_claims") or []
    current = state.get("current_claims") or []
    if not prior or not current:
        return {}

    diff = claims_mod.diff_claims(prior, current)
    prior_time = (state.get("prior_report") or {}).get("created_at")
    section = claims_mod.render_evolution_section(diff, prior_time)
    return {"report_md": state["report_md"] + "\n\n" + section}


def append_convergence_appendix(state: ReportState) -> dict:
    log = state.get("convergence_log") or []
    if not log:
        return {}
    appendix = convergence.render_appendix(log, state.get("convergence_verdict"))
    if not appendix:
        return {}
    return {"report_md": state["report_md"] + "\n\n" + appendix}


SUMMARY_PROMPT = """以下是一份舆情分析报告。请用 ONE 中文句子（≤50 字）提炼其最核心结论，要包含核心判断与关键依据。

报告：
{report}

直接输出那一句话，不要任何前缀（如"总结："）。
"""


def extract_summary(state: ReportState) -> dict:
    llm = get_llm(tier="default", temperature=0.2)
    prompt = SUMMARY_PROMPT.format(report=state["report_md"][:3000])
    summary = llm.invoke([SystemMessage(content=prompt)]).content.strip()
    return {"summary": summary.strip('"\'""''')}


def finalize_and_save(state: ReportState) -> dict:
    sources_section = ""
    if state["all_sources"]:
        unique_sources = list(dict.fromkeys(state["all_sources"]))
        sources_section = "\n\n## 参考资料\n" + "\n".join(f"- {url}" for url in unique_sources[:15])

    final_md = state["report_md"] + sources_section

    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_topic = "".join(c if c.isalnum() else "_" for c in state["topic"])[:40]
    filepath = out_dir / f"{timestamp}_{safe_topic}.md"
    filepath.write_text(final_md, encoding="utf-8")

    run_id = None
    try:
        run_id = save_report(
            topic=state["topic"],
            session_id=state.get("session_id", "default"),
            report_md=final_md,
            summary=state.get("summary", ""),
        )
        claims_mod.save_claims(run_id, state["topic"], state.get("current_claims") or [])

        # Challenges get their aspect attached here, where both this run's
        # claims and its challenges are in hand. Without an aspect they are
        # not gradeable later, so retro.py skips them rather than guessing.
        challenges = claims_mod.attach_aspects(
            state.get("challenges") or [], state.get("current_claims") or []
        )
        claims_mod.save_challenges(run_id, state["topic"], challenges)

        snap = usage.run_total()
        import json as _json
        save_usage(run_id, state["topic"], snap.total_tokens, snap.cost_cny,
                   _json.dumps(snap.as_dict(), ensure_ascii=False))
    except Exception as e:
        print(f"[memory] save failed: {type(e).__name__}: {e}")

    return {"report_md": final_md, "saved_path": str(filepath), "run_id": run_id}


def build_report_subgraph():
    g = StateGraph(ReportState)
    g.add_node("synthesize_report", synthesize_report)
    g.add_node("extract_claims", extract_claims_node)
    g.add_node("build_evolution", build_evolution)
    g.add_node("append_convergence_appendix", append_convergence_appendix)
    g.add_node("extract_summary", extract_summary)
    g.add_node("finalize_and_save", finalize_and_save)

    g.add_edge(START, "synthesize_report")
    g.add_edge("synthesize_report", "extract_claims")
    g.add_edge("extract_claims", "build_evolution")
    g.add_edge("build_evolution", "append_convergence_appendix")
    g.add_edge("append_convergence_appendix", "extract_summary")
    g.add_edge("extract_summary", "finalize_and_save")
    g.add_edge("finalize_and_save", END)

    return g.compile()


_subgraph = None


def report_agent_node(state: OverallState) -> dict:
    global _subgraph
    if _subgraph is None:
        _subgraph = build_report_subgraph()

    evidence_pieces: List[str] = []
    all_sources: List[str] = []
    for r in state.get("agent_results", []):
        evidence_pieces.append(
            f"=== {r['agent_name'].upper()} Agent ===\n"
            f"置信度: {r.get('confidence', '?')}\n"
            f"{r['content']}"
        )
        all_sources.extend(r.get("sources", []))

    prior = get_latest_report(state["topic"], state.get("session_id"))
    prior_claims = claims_mod.get_prior_claims(state["topic"]) if prior else []
    verdict = state.get("convergence") or {}

    sub_initial: ReportState = {
        "topic": state["topic"],
        "session_id": state.get("session_id", "default"),
        "all_evidence": "\n\n".join(evidence_pieces) or "(no evidence collected)",
        "all_sources": all_sources,
        "prior_report": prior,
        "prior_claims": prior_claims,
        "current_claims": [],
        "challenges": state.get("challenges") or [],
        "convergence_log": verdict.get("log") or [],
        "convergence_verdict": verdict or None,
        "report_md": "",
        "summary": "",
        "saved_path": "",
        "run_id": None,
    }

    with usage.scope() as tokens:
        result = _subgraph.invoke(sub_initial)

    return {
        "agent_results": [{
            "agent_name": "report",
            "content": f"报告已生成：{result['saved_path']}\n\n{result['report_md'][:500]}...（已落盘并保存到记忆）",
            "sources": list(dict.fromkeys(all_sources))[:15],
            "confidence": 0.9,
        }],
        "final_report": result["report_md"],
        "total_tokens": tokens.total_tokens,
    }
