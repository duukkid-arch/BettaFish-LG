"""Offline tests for the computed-metric layer. No API keys, no network."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis import media_metrics as mm
from graph import convergence


# ── registrable domain ────────────────────────────────────────────────────

def test_subdomains_of_one_publisher_collapse():
    assert mm.registrable_domain("https://news.sina.com.cn/a/1") == "sina.com.cn"
    assert mm.registrable_domain("https://finance.sina.com.cn/b/2") == "sina.com.cn"


def test_multi_part_suffix_not_over_trimmed():
    assert mm.registrable_domain("https://www.bbc.co.uk/news") == "bbc.co.uk"
    assert mm.registrable_domain("https://reuters.com/x") == "reuters.com"


def test_domain_counts_treat_publisher_as_one_source():
    urls = ["https://news.sina.com.cn/a", "https://finance.sina.com.cn/b", "https://reuters.com/c"]
    counts = mm.domain_counts(urls)
    assert counts["sina.com.cn"] == 2
    assert len(counts) == 2


# ── concentration ─────────────────────────────────────────────────────────

def test_entropy_zero_when_one_source_owns_everything():
    counts = mm.domain_counts(["https://a.com/1", "https://a.com/2", "https://a.com/3"])
    assert mm.normalized_entropy(counts) == 0.0
    assert mm.hhi(counts) == 1.0


def test_entropy_one_when_perfectly_spread():
    counts = mm.domain_counts(["https://a.com/1", "https://b.com/1", "https://c.com/1"])
    assert abs(mm.normalized_entropy(counts) - 1.0) < 1e-9
    assert abs(mm.hhi(counts) - 1 / 3) < 1e-9


# ── syndication ───────────────────────────────────────────────────────────

def test_near_duplicates_collapse_into_one_story():
    base = "国产模型训练成本约为五百六十万美元，业内认为这一数字显著低于同类产品。" * 3
    texts = [
        base,
        base + "（转载自某通讯社）",
        base.replace("业内认为", "分析人士认为"),
        "监管部门就数据合规问题启动例行问询，相关企业尚未作出公开回应。" * 3,
        "开源社区在模型权重发布后两周内提交了大量衍生项目和推理优化补丁。" * 3,
    ]
    clusters = mm.duplication_clusters(texts)
    assert len(clusters) == 3
    assert len(clusters[0]) == 3


def test_syndication_rate_reported_from_item_and_story_counts():
    body = "同一篇通稿的正文内容，用于测试近重复聚类是否把转载合并。" * 4
    items = [
        {"url": "https://a.com/1", "content": body},
        {"url": "https://b.com/1", "content": body + "转载"},
        {"url": "https://c.com/1", "content": "完全不同的一条独立报道，讲的是另一件事情。" * 4},
    ]
    m = mm.compute(items)
    assert m["n_items"] == 3
    assert m["n_independent_stories"] == 2
    assert abs(m["syndication_rate"] - (1 - 2 / 3)) < 1e-3
    assert any(g["size"] == 2 for g in m["duplicate_groups"])


def test_render_block_refuses_to_offer_numbers_when_there_is_nothing():
    block = mm.render_for_prompt(mm.compute([]))
    assert "禁止" in block


def test_composite_index_ships_its_components():
    m = mm.compute([{"url": "https://a.com/1", "content": "x" * 200},
                    {"url": "https://a.com/2", "content": "y" * 200}])
    eci = m["echo_chamber_index"]
    assert eci["value"] is not None
    assert "concentration" in eci["components"]
    assert eci["weights_note"]


def test_burst_needs_at_least_three_dated_items():
    assert mm.publication_burst(["2026-01-01", "2026-01-02"]) is None
    burst = mm.publication_burst(["2026-01-01T08:00:00", "2026-01-01T12:00:00",
                                  "2026-01-01T20:00:00", "2026-03-01T09:00:00"])
    assert burst["max_in_window"] == 3
    assert abs(burst["burst_ratio"] - 0.75) < 1e-9


# ── convergence ───────────────────────────────────────────────────────────

def _r(agent, content, sources=()):
    return {"agent_name": agent, "content": content, "sources": list(sources), "confidence": 0.7}


def test_first_evidence_turn_scores_high_gain():
    v = convergence.evaluate([_r("query", "全新的内容甲乙丙丁" * 20, ["https://a.com/1"])])
    assert v["log"][0]["gain"] > 0.9
    assert v["stop"] is False


def test_repeated_turns_with_no_new_sources_converge():
    body = "完全相同的一段内容，用来模拟检索已经不再带来任何新东西的情形。" * 10
    results = [
        _r("query", body, ["https://a.com/1"]),
        _r("insight", body, []),
        _r("media", body, ["https://a.com/1"]),
    ]
    v = convergence.evaluate(results)
    assert v["log"][-1]["gain"] < convergence.GAIN_THRESHOLD
    assert v["stop"] is True


def test_devil_advocate_is_never_scored():
    body = "重复内容" * 50
    results = [
        _r("query", body, ["https://a.com/1"]),
        _r("devil_advocate", "一段前所未见的尖锐批评文字与全新的反证材料" * 20),
        _r("media", body, ["https://a.com/1"]),
    ]
    v = convergence.evaluate(results)
    assert [e["agent"] for e in v["log"]] == ["query", "media"]


def test_convergence_never_skips_the_challenge():
    """stop=True means the evidence is done, not that the DA has spoken."""
    verdict = {"stop": True}
    assert convergence.next_speaker_override(verdict, ["query", "media"], "report") == "devil_advocate"
    assert convergence.next_speaker_override(verdict, ["query", "devil_advocate"], "report") is None
    assert convergence.next_speaker_override(verdict, ["query", "devil_advocate"], "query") == "report"
    assert convergence.next_speaker_override({"stop": False}, ["query"], "media") is None


def test_appendix_renders_the_stopping_evidence():
    v = convergence.evaluate([_r("query", "内容" * 60, ["https://a.com/1"]),
                              _r("media", "内容" * 60, ["https://a.com/1"])])
    text = convergence.render_appendix(v["log"], v)
    assert "停机依据" in text and "边际增益" in text
    assert "Devil's Advocate 的发言不计入增益" in text
