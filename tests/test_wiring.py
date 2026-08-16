"""End-to-end wiring smoke test.

Unit tests cover each module in isolation; this one runs the actual compiled
graph with the LLM and the search tool stubbed out, so a break in the plumbing
between them (a state field nobody populates, a subgraph key that changed
name) fails here rather than on the first paid run.
"""
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest


class FakeMessage:
    def __init__(self, content):
        self.content = content
        self.usage_metadata = {"input_tokens": 120, "output_tokens": 60}


class FakeLLM:
    """Answers each prompt with something structurally valid for its caller."""

    def __init__(self, model="fake-model", script=None):
        self.model = model
        self.script = script or {}
        self.calls = []

    def invoke(self, messages, **kwargs):
        prompt = "\n".join(getattr(m, "content", str(m)) for m in messages)
        self.calls.append(prompt)
        return FakeMessage(self._respond(prompt))

    def _respond(self, prompt: str) -> str:
        for marker, payload in self.script.items():
            if marker in prompt:
                return payload
        if "moderator of a multi-agent" in prompt:
            # Walk the evidence agents in order, then propose report — the
            # code-side constraints are what must insert the DA, not this stub.
            spoken = ""
            for line in prompt.splitlines():
                if line.startswith("Agents who have already spoken:"):
                    spoken = line.split(":", 1)[1]
            nxt = next((a for a in ("query", "media", "insight") if a not in spoken), "report")
            return json.dumps({"directive": f"轮到 {nxt}", "next_speaker": nxt})
        if "search query planner" in prompt:
            return json.dumps(["检索式一", "检索式二"])
        if "analytical framework designer" in prompt:
            return json.dumps(["技术路线", "商业影响"])
        if "media landscape analyst" in prompt and "STRICT JSON" in prompt:
            return json.dumps({"narrative_angles": ["技术突破叙事"], "tone_balance": "mixed",
                               "interpretation": "证据集中度偏高"})
        if "critical reviewer identifying" in prompt:
            return json.dumps([{"claim": "训练成本极低", "source_agent": "query",
                                "why_vulnerable": "口径不明"}])
        if "mounting a specific counter-argument" in prompt:
            return json.dumps({"challenge": "成本口径可能未计入前期实验",
                               "strength": 0.7, "concession": ""})
        if "抽取 5-8 条论断" in prompt:
            return json.dumps([
                {"aspect": "训练成本", "claim": "成本口径存在争议", "stance": "negative"},
                {"aspect": "开源程度", "claim": "权重完全开放", "stance": "positive"},
            ], ensure_ascii=False)
        if "ONE 中文句子" in prompt:
            return "成本口径存疑，开源程度确实领先。"
        return "这是一段用于测试的中文分析内容，长度足够参与新颖度计算。" * 4


FAKE_RESULTS = [
    {"title": "报道一", "url": "https://news.sina.com.cn/a/1",
     "content": "训练成本约五百六十万美元的说法来自官方技术报告。" * 4,
     "score": 0.9, "published_date": "2026-01-05T08:00:00"},
    {"title": "报道二", "url": "https://finance.sina.com.cn/b/2",
     "content": "训练成本约五百六十万美元的说法来自官方技术报告。" * 4 + "（转载）",
     "score": 0.8, "published_date": "2026-01-05T11:00:00"},
    {"title": "报道三", "url": "https://reuters.com/c/3",
     "content": "监管机构就数据来源提出问询，企业尚未回应。" * 4,
     "score": 0.7, "published_date": "2026-01-06T09:00:00"},
]


@pytest.fixture
def wired(monkeypatch):
    tmp = tempfile.mkdtemp()
    monkeypatch.setenv("MEMORY_DB", os.path.join(tmp, "memory.db"))
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    import memory.sqlite_memory as sm
    importlib.reload(sm)
    import memory.claims as cm
    importlib.reload(cm)
    import memory.retro as rm
    importlib.reload(rm)

    # Import the whole graph first: modules that did
    # `from tools.llm import get_llm` capture the function by value, so they
    # have to exist before the rebinding loop below can reach them.
    import graph.main_graph  # noqa: F401

    fake = FakeLLM()

    # Wrapped in the real TrackedLLM so the metering path is exercised too —
    # a stub that bypasses it would let token accounting silently break.
    from tools.llm import TrackedLLM

    def _fake_get_llm(tier="default", temperature=0.3):
        return TrackedLLM(fake, "fake-model")

    monkeypatch.setattr("tools.llm.get_llm", _fake_get_llm)

    for name, mod in list(sys.modules.items()):
        if getattr(mod, "__dict__", None) and "get_llm" in getattr(mod, "__dict__", {}):
            monkeypatch.setitem(mod.__dict__, "get_llm", _fake_get_llm)
        if getattr(mod, "__dict__", None) and "search_web" in getattr(mod, "__dict__", {}):
            monkeypatch.setitem(mod.__dict__, "search_web",
                                lambda q, max_results=5: list(FAKE_RESULTS[:max_results]))

    monkeypatch.chdir(tmp)
    return fake, sm, cm, rm, tmp


def _run(topic="测试主题", session="s1"):
    from graph.main_graph import build_graph, initial_state

    graph = build_graph(checkpoint_path="")
    state = initial_state(topic, session)
    return graph.invoke(state, config={"configurable": {"thread_id": session},
                                       "recursion_limit": 40})


def test_full_run_produces_a_report_and_persists_everything(wired):
    fake, sm, cm, rm, tmp = wired
    final = _run()

    assert final["final_report"]
    spoken = [r["agent_name"] for r in final["agent_results"]]
    assert "report" in spoken

    # The invariant: the challenge happened before the report.
    assert "devil_advocate" in spoken
    assert spoken.index("devil_advocate") < spoken.index("report")

    # Raw documents made it onto state for the metric layer.
    assert any(it["agent"] == "query" for it in final["evidence_items"])

    # Structured challenges survived the subgraph boundary.
    assert final["challenges"] and final["challenges"][0]["strength"] == 0.7

    # Tokens are measured, not the old flat constants (600/800/1200/2000).
    assert final["total_tokens"] > 0
    assert final["total_tokens"] % 180 == 0  # 180 per stubbed call

    saved = sm.get_latest_report("测试主题")
    assert saved and saved["summary"]
    assert cm.get_claims("测试主题", saved["id"])


def test_media_section_gets_computed_numbers_not_invented_ones(wired):
    fake, *_ = wired
    _run(topic="媒体指标主题")
    media_prompts = [p for p in fake.calls if "media landscape analyst" in p]
    assert media_prompts
    joined = "\n".join(media_prompts)
    assert "已由程序计算完成" in joined
    assert "独立故事簇数：2" in joined          # sina reprint collapsed
    assert "可注册域名数（信源数）：2" in joined  # sina subdomains collapsed


def test_second_run_diffs_against_the_first_using_stored_claims(wired):
    fake, sm, cm, rm, tmp = wired
    _run(topic="演化主题")

    # Second run reverses one aspect.
    fake.script["抽取 5-8 条论断"] = json.dumps([
        {"aspect": "训练成本", "claim": "第三方复算支持官方口径", "stance": "positive"},
        {"aspect": "开源程度", "claim": "权重完全开放", "stance": "positive"},
    ], ensure_ascii=False)
    final = _run(topic="演化主题")

    report = final["final_report"]
    assert "## 6. 自上次分析以来的变化" in report
    # The reversal line must carry the previous run's wording verbatim.
    assert "成本口径存在争议" in report
    assert "## 7. 附录：停机依据" in report


def test_run_stops_on_convergence_rather_than_the_round_cap(wired):
    fake, *_ = wired
    final = _run(topic="收敛主题")
    conv = final["convergence"]
    assert conv["log"], "no scored evidence turns recorded"
    assert final["debate_round"] <= 8
    assert all(e["agent"] != "devil_advocate" for e in conv["log"])
