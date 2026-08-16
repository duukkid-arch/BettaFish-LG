"""Convergence detection — replaces the MAX_ROUNDS magic number.

Five was a guess. Some topics are exhausted after three turns; some are still
producing new sources at eight. Marginal information gain measures it
directly, and costs nothing extra because both signals come from data already
in state:

    gain = 0.5 * (new registrable domains / domains this turn)
         + 0.5 * (trigram novelty of this turn's text vs everything prior)

Two rules the tests pin down:

1. The Devil's Advocate is never scored. Its output is criticism, so it is
   novel by construction; counting it would hold gain permanently high and the
   stop condition would never fire. It still joins the prior corpus that later
   turns are measured against.

2. Convergence does not outrank the invariant. stop=True means "the evidence
   side is done", not "the challenge happened". If the DA has not spoken,
   next_speaker_override sends the run there instead of to report.
"""
import re
from typing import Any, Dict, List, Optional, Sequence

from analysis.media_metrics import registrable_domain

GAIN_THRESHOLD = 0.15
PATIENCE = 2
DOMAIN_WEIGHT = 0.5
NOVELTY_WEIGHT = 0.5

SCORED_AGENTS = {"query", "media", "insight"}
EXCLUDED_FROM_SCORING = {"devil_advocate", "report"}


def _trigrams(text: str) -> set:
    t = re.sub(r"\s+", "", str(text or ""))
    return {t[i:i + 3] for i in range(max(0, len(t) - 2))}


def _novelty(text: str, prior_corpus: set) -> float:
    """Share of this turn's trigrams not seen before. No prior text -> 1.0."""
    grams = _trigrams(text)
    if not grams:
        return 0.0
    if not prior_corpus:
        return 1.0
    return len(grams - prior_corpus) / len(grams)


def _domain_ratio(sources: Sequence[str], prior_domains: set) -> Optional[float]:
    domains = {d for d in (registrable_domain(u) for u in sources or []) if d}
    if not domains:
        return None  # this agent doesn't retrieve; novelty carries the score
    return len(domains - prior_domains) / len(domains)


def turn_gain(result: Dict[str, Any], prior_domains: set, prior_corpus: set) -> Dict[str, Any]:
    ratio = _domain_ratio(result.get("sources", []), prior_domains)
    novelty = _novelty(result.get("content", ""), prior_corpus)
    if ratio is None:
        gain = novelty
        basis = "novelty_only"
    else:
        gain = DOMAIN_WEIGHT * ratio + NOVELTY_WEIGHT * novelty
        basis = "domains+novelty"
    return {
        "agent": result.get("agent_name", "?"),
        "new_domain_ratio": None if ratio is None else round(ratio, 3),
        "novelty": round(novelty, 3),
        "gain": round(gain, 3),
        "basis": basis,
    }


def evaluate(agent_results: Sequence[Dict[str, Any]],
             threshold: float = GAIN_THRESHOLD,
             patience: int = PATIENCE) -> Dict[str, Any]:
    """Walk the turn history and decide whether evidence gathering has run dry."""
    log: List[Dict[str, Any]] = []
    prior_domains: set = set()
    prior_corpus: set = set()

    for i, r in enumerate(agent_results):
        name = r.get("agent_name", "")
        if name in SCORED_AGENTS:
            entry = turn_gain(r, prior_domains, prior_corpus)
            entry["turn"] = i + 1
            log.append(entry)
        # Every turn joins the prior corpus, including the DA's critique.
        prior_corpus |= _trigrams(r.get("content", ""))
        prior_domains |= {d for d in (registrable_domain(u) for u in r.get("sources", []) or []) if d}

    recent = log[-patience:]
    stop = len(log) >= patience and all(e["gain"] < threshold for e in recent)

    return {
        "stop": stop,
        "log": log,
        "threshold": threshold,
        "patience": patience,
        "last_gain": log[-1]["gain"] if log else None,
        "reason": (
            f"连续 {patience} 轮增益低于 {threshold}" if stop
            else ("证据仍在增长" if log else "尚无可评分的证据类发言")
        ),
    }


def next_speaker_override(verdict: Dict[str, Any],
                          spoken_agents: Sequence[str],
                          proposed: str) -> Optional[str]:
    """Returns a replacement speaker, or None to leave the proposal alone.

    Converged runs head to report — unless the adversarial challenge has not
    happened yet, in which case the invariant wins.
    """
    if not verdict.get("stop"):
        return None
    if "devil_advocate" not in set(spoken_agents):
        return "devil_advocate"
    if proposed != "report":
        return "report"
    return None


def render_appendix(log: Sequence[Dict[str, Any]], verdict: Optional[Dict[str, Any]] = None) -> str:
    """Stopping evidence as a report appendix — auditable, unlike a log line."""
    if not log:
        return ""
    lines = [
        "## 7. 附录：停机依据",
        "",
        "| 轮次 | 发言 | 新增域名占比 | 内容新颖度 | 边际增益 |",
        "|---|---|---|---|---|",
    ]
    for e in log:
        ratio = "—" if e["new_domain_ratio"] is None else f"{e['new_domain_ratio']:.2f}"
        lines.append(f"| {e['turn']} | {e['agent']} | {ratio} | {e['novelty']:.2f} | {e['gain']:.2f} |")
    if verdict:
        lines += [
            "",
            f"判定：{verdict['reason']}（阈值 {verdict['threshold']}，"
            f"连续 {verdict['patience']} 轮）。",
            "",
            "> 增益 = 0.5×新增可注册域名占比 + 0.5×字符三元组新颖度；"
            "Devil's Advocate 的发言不计入增益（其内容天然新颖，计入会使判据永不触发）。",
        ]
    return "\n".join(lines)
