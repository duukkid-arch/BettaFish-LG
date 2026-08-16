"""Claim ledger — makes the section-6 hallucination structurally impossible.

The v1 evolution section fed two 4000-char report bodies to an LLM and asked
for a diff. It invented conclusions the previous report never contained,
because nothing tied the output to the actual prior text.

Split of responsibility here:
  LLM   -> extract 5-8 atomic claims from THIS report, each tagged with an
           aspect and a stance. That is the only generative step.
  code  -> align this run's aspects against the previous run's, classify each
           into added / reversed / dropped / persisted, and render the section.

Alignment degrades to string matching because extraction is primed with the
previous run's aspect list and told to reuse labels verbatim where they fit.
No embeddings, no similarity threshold to tune.

The 【反转】 lines quote the prior claim verbatim out of the database, so an
"as we concluded last time" sentence about something never concluded cannot
be produced.
"""
import json
import re
from typing import Dict, List, Optional, Any

from memory.sqlite_memory import _connect, _normalize_topic, init_db

STANCES = {"positive", "negative", "mixed", "neutral"}
_POLES = {"positive", "negative"}

EXTRACTION_PROMPT = """你要从一份舆情分析报告中抽取原子论断，供跨次对比使用。

主题：{topic}

报告正文：
{report}

已在用的 aspect 标签（上次分析用过的，能复用就**原样复用**，不要改写）：
{prior_aspects}

抽取 5-8 条论断，每条满足：
1. 原子——只表达一个判断，不要把两件事塞进一句
2. 具体——带数字、实体或明确因果，不要"整体向好"这种
3. aspect 是这条论断谈论的**面向**（如"训练成本""合规风险""开源程度"），2-6 个字
4. 同一份报告里不要出现两条 aspect 相同的论断，合并成一条
5. stance 只能是 positive / negative / mixed / neutral 之一，表示对该面向的**判断方向**

严格输出 JSON 数组，不要 markdown 包裹：
[{{"aspect": "面向", "claim": "论断原文（1 句中文）", "stance": "positive"}}]
"""


def _strip_fences(resp: str) -> str:
    resp = resp.strip()
    if resp.startswith("```"):
        parts = resp.split("```")
        if len(parts) >= 2:
            resp = parts[1]
            resp = re.sub(r"^json\s*", "", resp.strip())
    return resp.strip()


def _norm_aspect(aspect: str) -> str:
    return " ".join(str(aspect).strip().split()).lower()


def extract_claims(topic: str, report_md: str, prior_aspects: Optional[List[str]] = None) -> List[Dict[str, str]]:
    """The one generative step. Returns [{aspect, claim, stance}].

    The LLM stack is imported here rather than at module scope so the pure
    diff/render layer below stays usable (and testable) without it.
    """
    from langchain_core.messages import SystemMessage
    from tools.llm import get_llm

    llm = get_llm(tier="default", temperature=0.2)
    prompt = EXTRACTION_PROMPT.format(
        topic=topic,
        report=report_md[:6000],
        prior_aspects=("、".join(prior_aspects) if prior_aspects else "（首次分析，无历史标签）"),
    )
    resp = _strip_fences(llm.invoke([SystemMessage(content=prompt)]).content)

    claims: List[Dict[str, str]] = []
    seen_aspects = set()
    try:
        parsed = json.loads(resp)
    except json.JSONDecodeError:
        return claims
    if not isinstance(parsed, list):
        return claims

    for item in parsed[:8]:
        if not isinstance(item, dict):
            continue
        aspect = str(item.get("aspect", "")).strip()
        claim = str(item.get("claim", "")).strip()
        stance = str(item.get("stance", "neutral")).strip().lower()
        if not aspect or not claim:
            continue
        if stance not in STANCES:
            stance = "neutral"
        key = _norm_aspect(aspect)
        if key in seen_aspects:
            continue
        seen_aspects.add(key)
        claims.append({"aspect": aspect, "claim": claim, "stance": stance})
    return claims


# ── persistence ───────────────────────────────────────────────────────────

def save_claims(run_id: int, topic: str, claims: List[Dict[str, str]]) -> None:
    if not claims:
        return
    init_db()
    with _connect() as conn:
        conn.executemany(
            "INSERT INTO claims (run_id, topic, aspect, claim, stance) VALUES (?, ?, ?, ?, ?)",
            [(run_id, _normalize_topic(topic), c["aspect"], c["claim"], c["stance"]) for c in claims],
        )


def save_challenges(run_id: int, topic: str, challenges: List[Dict[str, Any]]) -> None:
    if not challenges:
        return
    init_db()
    with _connect() as conn:
        conn.executemany(
            "INSERT INTO challenges (run_id, topic, aspect, target_claim, challenge, strength, "
            "concession, evidence_count) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    run_id,
                    _normalize_topic(topic),
                    c.get("aspect"),
                    str(c.get("target_claim", ""))[:500],
                    str(c.get("challenge", ""))[:2000],
                    float(c.get("strength", 0.0)),
                    str(c.get("concession", ""))[:500],
                    int(c.get("evidence_count", 0)),
                )
                for c in challenges
            ],
        )


def get_claims(topic: str, run_id: int) -> List[Dict[str, str]]:
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT aspect, claim, stance FROM claims WHERE topic = ? AND run_id = ? ORDER BY id",
            (_normalize_topic(topic), run_id),
        ).fetchall()
    return [dict(r) for r in rows]


def get_prior_claims(topic: str, before_run_id: Optional[int] = None) -> List[Dict[str, str]]:
    """Claims from the most recent run that has any (optionally before a run)."""
    init_db()
    normalized = _normalize_topic(topic)
    with _connect() as conn:
        if before_run_id is not None:
            row = conn.execute(
                "SELECT MAX(run_id) AS rid FROM claims WHERE topic = ? AND run_id < ?",
                (normalized, before_run_id),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT MAX(run_id) AS rid FROM claims WHERE topic = ?", (normalized,)
            ).fetchone()
        rid = row["rid"] if row else None
        if rid is None:
            return []
        rows = conn.execute(
            "SELECT aspect, claim, stance FROM claims WHERE topic = ? AND run_id = ? ORDER BY id",
            (normalized, rid),
        ).fetchall()
    return [dict(r) for r in rows]


def get_prior_aspects(topic: str) -> List[str]:
    return [c["aspect"] for c in get_prior_claims(topic)]


def get_aspect_trend(topic: str, aspect: str, limit: int = 5) -> List[Dict[str, Any]]:
    """Stance sequence for one aspect across the last `limit` runs, oldest first."""
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT run_id, claim, stance, created_at FROM claims "
            "WHERE topic = ? AND lower(trim(aspect)) = ? ORDER BY run_id DESC LIMIT ?",
            (_normalize_topic(topic), _norm_aspect(aspect), limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


# ── pure diff ─────────────────────────────────────────────────────────────

def diff_claims(prior: List[Dict[str, str]], current: List[Dict[str, str]]) -> Dict[str, List[Dict[str, Any]]]:
    """Pure function. No LLM, no randomness, fully unit-testable.

    reversed = hard polarity flip (positive <-> negative)
    shifted  = a pole moved to/from mixed — a softening, not a reversal
    """
    prior_by = {_norm_aspect(c["aspect"]): c for c in prior}
    curr_by = {_norm_aspect(c["aspect"]): c for c in current}

    out: Dict[str, List[Dict[str, Any]]] = {
        "added": [], "reversed": [], "shifted": [], "dropped": [], "persisted": [],
    }

    for key, c in curr_by.items():
        p = prior_by.get(key)
        if p is None:
            out["added"].append({"aspect": c["aspect"], "claim": c["claim"], "stance": c["stance"]})
            continue
        entry = {
            "aspect": c["aspect"],
            "prior_claim": p["claim"],
            "prior_stance": p["stance"],
            "claim": c["claim"],
            "stance": c["stance"],
        }
        if p["stance"] == c["stance"]:
            out["persisted"].append(entry)
        elif p["stance"] in _POLES and c["stance"] in _POLES:
            out["reversed"].append(entry)
        else:
            out["shifted"].append(entry)

    for key, p in prior_by.items():
        if key not in curr_by:
            out["dropped"].append({"aspect": p["aspect"], "claim": p["claim"], "stance": p["stance"]})

    return out


_STANCE_CN = {"positive": "正面", "negative": "负面", "mixed": "分歧", "neutral": "中性"}


def render_evolution_section(diff: Dict[str, List[Dict[str, Any]]], prior_time: Optional[str] = None) -> str:
    """Section 6. Every 【反转】 line carries the previous claim verbatim."""
    head = "## 6. 自上次分析以来的变化"
    if prior_time:
        head += f"\n\n上次分析时间：{prior_time}"

    parts = [head, "", "**【新增】**"]
    if diff["added"]:
        for c in diff["added"]:
            parts.append(f"- （{c['aspect']}）{c['claim']}")
    else:
        parts.append("- 无新增面向")

    parts += ["", "**【反转】**"]
    if diff["reversed"]:
        for c in diff["reversed"]:
            parts.append(
                f"- （{c['aspect']}）{_STANCE_CN[c['prior_stance']]} → {_STANCE_CN[c['stance']]}；"
                f"上次原话：「{c['prior_claim']}」；本次：{c['claim']}"
            )
    else:
        parts.append("- 无方向性反转")

    if diff["shifted"]:
        parts += ["", "**【立场松动】**"]
        for c in diff["shifted"]:
            parts.append(
                f"- （{c['aspect']}）{_STANCE_CN[c['prior_stance']]} → {_STANCE_CN[c['stance']]}；"
                f"上次原话：「{c['prior_claim']}」"
            )

    parts += ["", "**【失效/淘汰】**"]
    if diff["dropped"]:
        for c in diff["dropped"]:
            parts.append(f"- （{c['aspect']}）本次未再涉及；上次原话：「{c['claim']}」")
    else:
        parts.append("- 无面向失效")

    parts += ["", "**【持续】**"]
    if diff["persisted"]:
        for c in diff["persisted"][:3]:
            parts.append(f"- （{c['aspect']}）判断方向维持{_STANCE_CN[c['stance']]}：{c['claim']}")
    else:
        parts.append("- 无跨次一致的判断")

    return "\n".join(parts)


# ── linking DA challenges to aspects (for retro.py) ───────────────────────

def _trigrams(text: str) -> set:
    t = re.sub(r"\s+", "", str(text))
    return {t[i:i + 3] for i in range(max(0, len(t) - 2))}


def _similarity(a: str, b: str) -> float:
    ta, tb = _trigrams(a), _trigrams(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def attach_aspects(challenges: List[Dict[str, Any]], claims: List[Dict[str, str]],
                   threshold: float = 0.12) -> List[Dict[str, Any]]:
    """Map each DA challenge onto the aspect of the claim it attacked.

    Deterministic trigram matching against this run's own claim list. Below
    threshold the aspect stays None rather than being forced onto the nearest
    label — a wrong aspect would poison the retro labels downstream.
    """
    out = []
    for ch in challenges:
        target = ch.get("target_claim", "")
        best_aspect, best_score = None, 0.0
        for c in claims:
            s = max(_similarity(target, c["claim"]), _similarity(target, c["aspect"]))
            if s > best_score:
                best_aspect, best_score = c["aspect"], s
        enriched = dict(ch)
        enriched["aspect"] = best_aspect if best_score >= threshold else None
        enriched["aspect_match_score"] = round(best_score, 3)
        out.append(enriched)
    return out
