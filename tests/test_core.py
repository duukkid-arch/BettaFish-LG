"""Offline tests for memory, the claim ledger, retro labelling, and the
supervisor's routing invariant. No API keys, no network."""
import importlib
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest


@pytest.fixture
def db(monkeypatch):
    """Fresh database per test, with every module re-pointed at it."""
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "memory.db")
    monkeypatch.setenv("MEMORY_DB", path)

    import memory.sqlite_memory as sm
    importlib.reload(sm)
    import memory.claims as cm
    importlib.reload(cm)
    import memory.retro as rm
    importlib.reload(rm)
    sm.init_db()
    return sm, cm, rm, path


# ── schema migration ──────────────────────────────────────────────────────

def test_legacy_schema_migrates_without_losing_rows(monkeypatch):
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "legacy.db")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE reports (
            topic TEXT NOT NULL, session_id TEXT NOT NULL, report_md TEXT NOT NULL,
            summary TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (topic, session_id, created_at));
        CREATE INDEX idx_topic_normalized ON reports(topic);
    """)
    conn.execute("INSERT INTO reports (topic, session_id, report_md, summary) VALUES (?,?,?,?)",
                 ("deepseek v3", "s1", "# 旧报告", "旧摘要"))
    conn.commit()
    conn.close()

    monkeypatch.setenv("MEMORY_DB", path)
    import memory.sqlite_memory as sm
    importlib.reload(sm)
    sm.init_db()

    assert sm.get_latest_report("DeepSeek V3")["summary"] == "旧摘要"
    conn = sqlite3.connect(path)
    kept = conn.execute("SELECT COUNT(*) FROM reports_v0").fetchone()[0]
    conn.close()
    assert kept == 1


def test_two_runs_in_the_same_second_no_longer_collide(db):
    sm, _, _, _ = db
    a = sm.save_report("同一主题", "s1", "# A", "摘要 A")
    b = sm.save_report("同一主题", "s1", "# B", "摘要 B")
    assert a != b
    assert sm.get_latest_report("同一主题")["summary"] == "摘要 B"


def test_history_goes_back_further_than_one_run(db):
    sm, _, _, _ = db
    for i in range(4):
        sm.save_report("趋势主题", "s1", f"# 第{i}次", f"摘要{i}")
    hist = sm.get_report_history("趋势主题", limit=3)
    assert [h["summary"] for h in hist] == ["摘要1", "摘要2", "摘要3"]


# ── claim diff (pure) ─────────────────────────────────────────────────────

def test_diff_classifies_each_aspect(db):
    _, cm, _, _ = db
    prior = [
        {"aspect": "训练成本", "claim": "成本极低", "stance": "positive"},
        {"aspect": "合规风险", "claim": "风险可控", "stance": "positive"},
        {"aspect": "开源程度", "claim": "权重完全开放", "stance": "positive"},
    ]
    current = [
        {"aspect": "训练成本", "claim": "成本口径受质疑", "stance": "negative"},
        {"aspect": "合规风险", "claim": "多国启动问询", "stance": "mixed"},
        {"aspect": "推理速度", "claim": "吞吐领先同类", "stance": "positive"},
    ]
    d = cm.diff_claims(prior, current)
    assert [c["aspect"] for c in d["reversed"]] == ["训练成本"]
    assert [c["aspect"] for c in d["shifted"]] == ["合规风险"]
    assert [c["aspect"] for c in d["added"]] == ["推理速度"]
    assert [c["aspect"] for c in d["dropped"]] == ["开源程度"]
    assert d["persisted"] == []


def test_reversal_line_quotes_the_prior_claim_verbatim(db):
    _, cm, _, _ = db
    prior = [{"aspect": "训练成本", "claim": "训练成本约五百六十万美元，显著低于同类", "stance": "positive"}]
    current = [{"aspect": "训练成本", "claim": "该口径未计入前期实验开销", "stance": "negative"}]
    section = cm.render_evolution_section(cm.diff_claims(prior, current))
    assert "训练成本约五百六十万美元，显著低于同类" in section
    assert section.startswith("## 6. 自上次分析以来的变化")


def test_empty_buckets_say_so_rather_than_inventing(db):
    _, cm, _, _ = db
    same = [{"aspect": "开源程度", "claim": "权重开放", "stance": "positive"}]
    section = cm.render_evolution_section(cm.diff_claims(same, same))
    assert "无方向性反转" in section and "无新增面向" in section


def test_aspect_matching_is_case_and_whitespace_insensitive(db):
    _, cm, _, _ = db
    d = cm.diff_claims(
        [{"aspect": " 训练成本 ", "claim": "低", "stance": "positive"}],
        [{"aspect": "训练成本", "claim": "高", "stance": "negative"}],
    )
    assert len(d["reversed"]) == 1 and not d["added"] and not d["dropped"]


# ── attaching challenges to aspects ───────────────────────────────────────

def test_challenge_maps_onto_the_claim_it_attacked(db):
    _, cm, _, _ = db
    claims = [
        {"aspect": "训练成本", "claim": "训练成本约五百六十万美元，远低于同类模型", "stance": "positive"},
        {"aspect": "开源程度", "claim": "模型权重完全开放下载", "stance": "positive"},
    ]
    challenges = [{"target_claim": "训练成本约五百六十万美元，远低于同类模型", "strength": 0.8}]
    out = cm.attach_aspects(challenges, claims)
    assert out[0]["aspect"] == "训练成本"


def test_unmatched_challenge_gets_no_aspect_rather_than_a_wrong_one(db):
    _, cm, _, _ = db
    claims = [{"aspect": "训练成本", "claim": "训练成本极低", "stance": "positive"}]
    out = cm.attach_aspects([{"target_claim": "zzz completely unrelated text", "strength": 0.9}], claims)
    assert out[0]["aspect"] is None


# ── retro / delayed supervision ───────────────────────────────────────────

def _seed(sm, cm, topic, runs):
    """runs: [(claims, challenges)] in chronological order."""
    for claims, challenges in runs:
        rid = sm.save_report(topic, "s1", "# r", "s")
        cm.save_claims(rid, topic, claims)
        if challenges:
            cm.save_challenges(rid, topic, challenges)


def test_lift_separates_an_informative_da_from_a_random_one(db):
    sm, cm, rm, _ = db
    topic = "lift 测试"

    def claims(cost, compliance, oss):
        return [
            {"aspect": "训练成本", "claim": "c", "stance": cost},
            {"aspect": "合规风险", "claim": "c", "stance": compliance},
            {"aspect": "开源程度", "claim": "c", "stance": oss},
        ]

    # 训练成本 flips every run; 开源程度 never does.
    # Strong challenges land on the volatile aspect, weak ones on the stable one.
    strong = [{"target_claim": "c", "aspect": "训练成本", "strength": 0.8}]
    weak = [{"target_claim": "c", "aspect": "开源程度", "strength": 0.2}]
    _seed(sm, cm, topic, [
        (claims("positive", "positive", "positive"), strong + weak),
        (claims("negative", "positive", "positive"), strong + weak),
        (claims("positive", "positive", "positive"), strong + weak),
        (claims("negative", "positive", "positive"), None),
    ])

    lift = rm.compute_lift(topic)
    assert lift["baseline"]["comparable"] == 9
    assert lift["strong"]["rate"] == 1.0
    assert lift["weak"]["rate"] == 0.0
    assert lift["strong"]["lift"] > 1.0
    assert lift["weak"]["lift"] == 0.0


def test_volatility_levels_and_stability_hint(db):
    sm, cm, rm, _ = db
    topic = "波动测试"

    def claims(cost):
        return [
            {"aspect": "训练成本", "claim": "c", "stance": cost},
            {"aspect": "开源程度", "claim": "c", "stance": "positive"},
        ]

    _seed(sm, cm, topic, [(claims("positive"), None), (claims("negative"), None),
                          (claims("positive"), None), (claims("negative"), None)])

    vol = {v["aspect"]: v for v in rm.aspect_volatility(topic)}
    assert vol["训练成本"]["flips"] == 3
    assert vol["训练成本"]["level"] == "反复横跳"
    assert vol["开源程度"]["level"] == "稳定"

    hint = rm.stability_hint(topic)
    assert "训练成本" in hint and "开源程度" in hint


def test_no_history_means_no_hint_not_a_crash(db):
    _, _, rm, _ = db
    assert rm.stability_hint("从未分析过的主题") is None
    assert rm.compute_lift("从未分析过的主题")["baseline"]["comparable"] == 0


# ── supervisor invariant ──────────────────────────────────────────────────

def test_report_is_unreachable_before_the_challenge():
    from graph.supervisor import _enforce_challenge_invariant

    speaker, directive = _enforce_challenge_invariant("report", {"query", "insight"}, True)
    assert speaker == "devil_advocate" and directive

    speaker, directive = _enforce_challenge_invariant(
        "report", {"query", "devil_advocate"}, True)
    assert speaker == "report" and directive is None


def test_invariant_does_not_fire_with_nothing_to_challenge():
    """A run with no evidence yet should not be sent to the DA to attack air."""
    from graph.supervisor import _enforce_challenge_invariant

    speaker, _ = _enforce_challenge_invariant("report", set(), False)
    assert speaker == "report"


# ── usage metering ────────────────────────────────────────────────────────

def test_scopes_nest_and_measure_independently():
    from tools import usage

    usage.reset()
    with usage.scope() as outer:
        usage.record("qwen-turbo", 100, 50)
        with usage.scope() as inner:
            usage.record("qwen-plus", 200, 100)
        assert inner.total_tokens == 300
    assert outer.total_tokens == 450
    assert usage.run_total().total_tokens == 450
    assert set(outer.by_model) == {"qwen-turbo", "qwen-plus"}


def test_estimated_calls_are_flagged_not_hidden():
    from tools import usage

    usage.reset()
    usage.record("qwen-turbo", 10, 10, estimated=True)
    snap = usage.run_total()
    assert snap.estimated_calls == 1
    assert "字符估算" in usage.render_summary(snap)
