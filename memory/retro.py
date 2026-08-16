"""Retrospective labelling — use later runs to grade earlier judgements.

The question this answers: does the Devil's Advocate actually carry
information, or is it firing at random? Human annotation doesn't scale and a
controlled experiment can't reach useful sample size on a side project.

Delayed feedback instead:

    run k    DA challenges "训练成本很低", strength 0.8
    run k+1  that aspect's stance flips to negative
    ->       the challenge was retrospectively right, label = 1

Labels accumulate for free as the system keeps running.

The number that matters is lift, not raw flip rate:

    lift = flip rate among challenged aspects / flip rate among all aspects

A stance flip does not prove the earlier claim was wrong — the world may have
changed. Only the comparison against the baseline says whether the strength
score carried information. lift ~ 1.0 means the DA is firing at random.
"""
from typing import Dict, List, Any, Optional

from memory.sqlite_memory import _connect, _normalize_topic, init_db

_POLES = {"positive", "negative"}
STRONG_THRESHOLD = 0.5
MIN_RUNS = 3


def _runs_with_claims(conn, topic: str) -> List[int]:
    rows = conn.execute(
        "SELECT DISTINCT run_id FROM claims WHERE topic = ? ORDER BY run_id", (topic,)
    ).fetchall()
    return [r["run_id"] for r in rows]


def _claims_map(conn, topic: str, run_id: int) -> Dict[str, str]:
    rows = conn.execute(
        "SELECT aspect, stance FROM claims WHERE topic = ? AND run_id = ?", (topic, run_id)
    ).fetchall()
    return {" ".join(r["aspect"].strip().split()).lower(): r["stance"] for r in rows}


def _challenges(conn, topic: str, run_id: int) -> List[Dict[str, Any]]:
    rows = conn.execute(
        "SELECT aspect, target_claim, strength FROM challenges "
        "WHERE topic = ? AND run_id = ? AND aspect IS NOT NULL",
        (topic, run_id),
    ).fetchall()
    return [dict(r) for r in rows]


def _flipped(before: str, after: str) -> bool:
    return before in _POLES and after in _POLES and before != after


def label_challenges(topic: str) -> List[Dict[str, Any]]:
    """One row per challenge that has a next run to be graded against."""
    init_db()
    normalized = _normalize_topic(topic)
    labelled: List[Dict[str, Any]] = []
    with _connect() as conn:
        runs = _runs_with_claims(conn, normalized)
        for i in range(len(runs) - 1):
            this_run, next_run = runs[i], runs[i + 1]
            before = _claims_map(conn, normalized, this_run)
            after = _claims_map(conn, normalized, next_run)
            for ch in _challenges(conn, normalized, this_run):
                key = " ".join(str(ch["aspect"]).strip().split()).lower()
                if key not in before or key not in after:
                    continue  # aspect not observable in both runs; not gradeable
                labelled.append({
                    "run_id": this_run,
                    "next_run_id": next_run,
                    "aspect": ch["aspect"],
                    "strength": float(ch["strength"]),
                    "target_claim": ch["target_claim"],
                    "flipped": _flipped(before[key], after[key]),
                    "stance_before": before[key],
                    "stance_after": after[key],
                })
    return labelled


def baseline_flip_rate(topic: str) -> Dict[str, Any]:
    """Flip rate across ALL aspects between consecutive runs — the control."""
    init_db()
    normalized = _normalize_topic(topic)
    flips = comparable = 0
    with _connect() as conn:
        runs = _runs_with_claims(conn, normalized)
        for i in range(len(runs) - 1):
            before = _claims_map(conn, normalized, runs[i])
            after = _claims_map(conn, normalized, runs[i + 1])
            for key, stance in before.items():
                if key in after:
                    comparable += 1
                    if _flipped(stance, after[key]):
                        flips += 1
    return {
        "flips": flips,
        "comparable": comparable,
        "rate": (flips / comparable) if comparable else None,
    }


def compute_lift(topic: str) -> Dict[str, Any]:
    """Strong / weak challenge buckets against the baseline flip rate."""
    labelled = label_challenges(topic)
    base = baseline_flip_rate(topic)

    def bucket(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        f = sum(1 for r in rows if r["flipped"])
        rate = (f / n) if n else None
        lift = (rate / base["rate"]) if (rate is not None and base["rate"]) else None
        return {"n": n, "flips": f, "rate": rate, "lift": lift}

    strong = [r for r in labelled if r["strength"] >= STRONG_THRESHOLD]
    weak = [r for r in labelled if r["strength"] < STRONG_THRESHOLD]

    return {
        "topic": topic,
        "baseline": base,
        "strong": bucket(strong),
        "weak": bucket(weak),
        "all_challenges": bucket(labelled),
        "gradeable_challenges": len(labelled),
        "note": "lift>1 表示 strength 分数携带信息；接近 1 表示 DA 在随机开火",
    }


def aspect_volatility(topic: str, limit: int = 8) -> List[Dict[str, Any]]:
    """How much each aspect's stance moves across runs."""
    init_db()
    normalized = _normalize_topic(topic)
    series: Dict[str, List[str]] = {}
    labels: Dict[str, str] = {}
    with _connect() as conn:
        runs = _runs_with_claims(conn, normalized)[-limit:]
        for run_id in runs:
            rows = conn.execute(
                "SELECT aspect, stance FROM claims WHERE topic = ? AND run_id = ?",
                (normalized, run_id),
            ).fetchall()
            for r in rows:
                key = " ".join(r["aspect"].strip().split()).lower()
                labels.setdefault(key, r["aspect"])
                series.setdefault(key, []).append(r["stance"])

    out = []
    for key, stances in series.items():
        flips = sum(1 for a, b in zip(stances, stances[1:]) if _flipped(a, b))
        if len(stances) < 2:
            level = "样本不足"
        elif flips == 0:
            level = "稳定"
        elif flips == 1:
            level = "基本稳定"
        elif flips <= len(stances) / 2:
            level = "漂移"
        else:
            level = "反复横跳"
        out.append({
            "aspect": labels[key],
            "observations": len(stances),
            "flips": flips,
            "level": level,
            "stances": stances,
        })
    return sorted(out, key=lambda x: (-x["flips"], -x["observations"]))


def stability_hint(topic: str, max_items: int = 3) -> Optional[str]:
    """Third consumer of memory, after planning-time and synthesis-time.

    Feeds the supervisor a line about which aspects the system has historically
    been unreliable on, so the directive can spend evidence there instead of
    re-confirming what has never moved.
    """
    vol = [v for v in aspect_volatility(topic) if v["observations"] >= 2]
    if not vol:
        return None

    unstable = [v for v in vol if v["flips"] >= 1][:max_items]
    stable = [v for v in vol if v["flips"] == 0 and v["observations"] >= MIN_RUNS][:max_items]
    if not unstable and not stable:
        return None

    parts = []
    if unstable:
        items = "、".join(f"{v['aspect']}（历史翻转 {v['flips']} 次）" for v in unstable)
        parts.append(f"以下面向历史上结论不稳定，本轮优先补证：{items}")
    if stable:
        items = "、".join(f"{v['aspect']}（连续 {v['observations']} 次一致）" for v in stable)
        parts.append(f"以下面向结论长期一致，无需重复取证：{items}")
    return "；".join(parts)


def render_report(topic: str) -> str:
    lift = compute_lift(topic)
    lines = [f"# DA 有效性回溯：{topic}", ""]
    base = lift["baseline"]
    if not base["comparable"]:
        return "\n".join(lines + ["数据不足：该主题至少需要 3 次运行才能产生标签。"])

    lines += [
        f"基线翻转率：{base['flips']}/{base['comparable']} = {base['rate']:.3f}",
        f"可评分质疑数：{lift['gradeable_challenges']}",
        "",
        "| 桶 | n | 翻转 | 翻转率 | lift |",
        "|---|---|---|---|---|",
    ]
    for name, key in [("强质疑 (≥0.5)", "strong"), ("弱质疑 (<0.5)", "weak"), ("全部", "all_challenges")]:
        b = lift[key]
        rate = f"{b['rate']:.3f}" if b["rate"] is not None else "—"
        lf = f"{b['lift']:.2f}" if b["lift"] is not None else "—"
        lines.append(f"| {name} | {b['n']} | {b['flips']} | {rate} | {lf} |")

    lines += ["", "## 面向波动率", "", "| 面向 | 观测次数 | 翻转 | 判定 |", "|---|---|---|---|"]
    for v in aspect_volatility(topic)[:10]:
        lines.append(f"| {v['aspect']} | {v['observations']} | {v['flips']} | {v['level']} |")

    lines += ["", f"> {lift['note']}"]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("usage: python -m memory.retro \"<topic>\"")
        raise SystemExit(1)
    print(render_report(sys.argv[1]))
