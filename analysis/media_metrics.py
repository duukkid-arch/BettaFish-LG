"""Media landscape metrics — computed, not judged.

v1 asked an LLM to "assess source diversity" and got back sentences like
"87% 的内容聚焦性能突破" — a precise-looking number nothing in the evidence
could produce. These quantities are all computable from the URL list and the
retrieved text, so the LLM's job here shrinks to explaining numbers it is
handed.

The one that matters most for sentiment work is the syndication rate: five
search results that are three independent observations plus two reprints of a
single wire story is a materially different evidence base from five
independent sources, and no amount of LLM judgement recovers that.
"""
import math
import re
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlparse

# Suffixes where the registrable name sits one level deeper.
_MULTI_SUFFIXES = {
    "com.cn", "net.cn", "org.cn", "gov.cn", "edu.cn", "ac.cn",
    "co.uk", "org.uk", "ac.uk", "gov.uk", "co.jp", "or.jp", "ne.jp", "ac.jp",
    "com.hk", "org.hk", "com.tw", "com.au", "net.au", "org.au",
    "co.kr", "or.kr", "com.sg", "com.br", "co.in", "com.my",
}

DUPLICATION_THRESHOLD = 0.7
BURST_WINDOW_HOURS = 24


def registrable_domain(url: str) -> str:
    """news.sina.com.cn and finance.sina.com.cn are ONE source, not two."""
    try:
        host = urlparse(url if "//" in url else "//" + url).netloc.lower()
    except ValueError:
        return ""
    host = host.split("@")[-1].split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    if ".".join(parts[-2:]) in _MULTI_SUFFIXES:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def domain_counts(urls: Sequence[str]) -> Counter:
    return Counter(d for d in (registrable_domain(u) for u in urls) if d)


def normalized_entropy(counts: Counter) -> Optional[float]:
    """0 = one source owns everything, 1 = perfectly even spread."""
    total = sum(counts.values())
    n = len(counts)
    if total == 0 or n <= 1:
        return 0.0 if total else None
    h = -sum((c / total) * math.log(c / total) for c in counts.values())
    return h / math.log(n)


def hhi(counts: Counter) -> Optional[float]:
    """Herfindahl index. >0.25 conventionally reads as concentrated."""
    total = sum(counts.values())
    if total == 0:
        return None
    return sum((c / total) ** 2 for c in counts.values())


def char_trigrams(text: str) -> set:
    t = re.sub(r"\s+", "", str(text or ""))
    return {t[i:i + 3] for i in range(max(0, len(t) - 2))}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def duplication_clusters(texts: Sequence[str], threshold: float = DUPLICATION_THRESHOLD) -> List[List[int]]:
    """Union-find over pairwise trigram Jaccard. Each cluster = one story."""
    n = len(texts)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    grams = [char_trigrams(t) for t in texts]
    for i in range(n):
        for j in range(i + 1, n):
            if jaccard(grams[i], grams[j]) >= threshold:
                union(i, j)

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def _parse_date(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value
    if not value:
        return None
    s = str(value).strip().replace("Z", "+00:00")
    for fmt in (None, "%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%a, %d %b %Y %H:%M:%S %z"):
        try:
            dt = datetime.fromisoformat(s) if fmt is None else datetime.strptime(s, fmt)
            return dt.replace(tzinfo=None)
        except (ValueError, TypeError):
            continue
    return None


def publication_burst(dates: Sequence[Any], window_hours: int = BURST_WINDOW_HOURS) -> Optional[Dict[str, Any]]:
    """Share of items falling in the densest `window_hours`. Everything landing
    in one day is one wave of copy spreading, not independent observation."""
    parsed = [d for d in (_parse_date(x) for x in dates) if d]
    if len(parsed) < 3:
        return None
    parsed.sort()
    best, best_start = 0, parsed[0]
    for i, start in enumerate(parsed):
        cnt = sum(1 for d in parsed[i:] if (d - start).total_seconds() <= window_hours * 3600)
        if cnt > best:
            best, best_start = cnt, start
    return {
        "window_hours": window_hours,
        "max_in_window": best,
        "dated_items": len(parsed),
        "burst_ratio": round(best / len(parsed), 3),
        "window_start": best_start.isoformat(timespec="seconds"),
        "span_days": round((parsed[-1] - parsed[0]).total_seconds() / 86400, 2),
    }


def compute(items: Sequence[Dict[str, Any]], threshold: float = DUPLICATION_THRESHOLD) -> Dict[str, Any]:
    """items: [{url, content, title, published_date?}] as returned by search."""
    urls = [str(it.get("url", "")) for it in items if it.get("url")]
    texts = [str(it.get("content") or it.get("title") or "") for it in items]
    counts = domain_counts(urls)
    clusters = duplication_clusters(texts, threshold) if texts else []

    n_items = len(items)
    n_domains = len(counts)
    n_stories = len(clusters)
    syndication = round(1 - (n_stories / n_items), 3) if n_items else None

    ent = normalized_entropy(counts)
    conc = hhi(counts)
    burst = publication_burst([it.get("published_date") for it in items])

    dup_groups = [
        {"size": len(g), "domains": sorted({registrable_domain(urls[i]) for i in g if i < len(urls)})}
        for g in clusters if len(g) > 1
    ]

    metrics: Dict[str, Any] = {
        "n_items": n_items,
        "n_domains": n_domains,
        "n_independent_stories": n_stories,
        "top_domains": counts.most_common(5),
        "domain_entropy": round(ent, 3) if ent is not None else None,
        "hhi": round(conc, 3) if conc is not None else None,
        "syndication_rate": syndication,
        "duplicate_groups": dup_groups,
        "publication_burst": burst,
        "threshold": threshold,
    }
    metrics["echo_chamber_index"] = echo_chamber_index(metrics)
    return metrics


def echo_chamber_index(m: Dict[str, Any]) -> Dict[str, Any]:
    """Heuristic composite. The weights are a judgement call, not derived from
    anything — which is why the components travel with it. Quote the
    components (HHI, syndication rate) externally; treat the composite as a
    convenience rollup only."""
    components: Dict[str, float] = {}
    if m.get("hhi") is not None:
        components["concentration"] = float(m["hhi"])
    if m.get("domain_entropy") is not None:
        components["low_diversity"] = 1.0 - float(m["domain_entropy"])
    if m.get("syndication_rate") is not None:
        components["syndication"] = float(m["syndication_rate"])
    burst = m.get("publication_burst")
    if burst:
        components["burst"] = float(burst["burst_ratio"])

    if not components:
        return {"value": None, "level": "unknown", "components": {},
                "weights_note": "无可用分项"}

    weights = {"concentration": 0.3, "low_diversity": 0.25, "syndication": 0.35, "burst": 0.1}
    used = {k: weights[k] for k in components}
    total_w = sum(used.values())
    value = sum(components[k] * used[k] for k in components) / total_w

    level = "low" if value < 0.34 else ("medium" if value < 0.6 else "high")
    return {
        "value": round(value, 3),
        "level": level,
        "components": {k: round(v, 3) for k, v in components.items()},
        "weights_note": "复合指数权重为人工设定，对外只引用分项（HHI、转载率）",
    }


def render_for_prompt(m: Dict[str, Any]) -> str:
    """Block injected verbatim into the Media agent's prompt."""
    if not m or not m.get("n_items"):
        return "（本轮没有可用于计算的检索条目，禁止给出任何统计量。）"

    lines = [
        f"- 检索条目数：{m['n_items']}",
        f"- 可注册域名数（信源数）：{m['n_domains']}",
        f"- 独立故事簇数：{m['n_independent_stories']}",
    ]
    if m.get("syndication_rate") is not None:
        lines.append(f"- 通稿转载率：{m['syndication_rate']:.1%}（1 - 独立故事数/条目数）")
    if m.get("domain_entropy") is not None:
        lines.append(f"- 归一化域名熵：{m['domain_entropy']:.3f}（0=单一信源垄断，1=完全分散）")
    if m.get("hhi") is not None:
        lines.append(f"- 赫芬达尔指数 HHI：{m['hhi']:.3f}（>0.25 通常视为集中）")
    if m.get("top_domains"):
        tops = "、".join(f"{d}×{c}" for d, c in m["top_domains"])
        lines.append(f"- 出现最多的信源：{tops}")
    for g in m.get("duplicate_groups", []):
        lines.append(f"- 疑似同源转载簇：{g['size']} 条，涉及 {'、'.join(g['domains']) or '未知域名'}")
    burst = m.get("publication_burst")
    if burst:
        lines.append(
            f"- 发布时间聚集度：{burst['max_in_window']}/{burst['dated_items']} 条落在同一 "
            f"{burst['window_hours']} 小时窗口（{burst['burst_ratio']:.1%}）"
        )
    eci = m.get("echo_chamber_index") or {}
    if eci.get("value") is not None:
        lines.append(f"- 回声室复合指数：{eci['value']:.3f}（{eci['level']}，启发式，仅供参考）")

    return "\n".join(lines)
