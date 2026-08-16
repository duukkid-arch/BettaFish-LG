"""Token/cost accounting.

Replaces the hard-coded per-node estimates. Every LLM call goes through
TrackedLLM (see tools.llm.get_llm), which reports real usage here.

Scopes nest: an agent wrapper opens a scope around its subgraph invoke and
reads back exactly the tokens that subgraph consumed.
"""
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# CNY per 1000 tokens. Aliyun has repriced several times — verify against the
# DashScope billing page before quoting these numbers anywhere.
PRICES: Dict[str, Dict[str, float]] = {
    "qwen-turbo": {"in": 0.0003, "out": 0.0006},
    "qwen-plus": {"in": 0.0008, "out": 0.002},
    "qwen-max": {"in": 0.0024, "out": 0.0096},
}
_DEFAULT_PRICE = {"in": 0.0008, "out": 0.002}

PRICES_VERIFIED = os.getenv("PRICES_VERIFIED", "0") == "1"


@dataclass
class ModelUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated: int = 0  # calls where the provider returned no usage metadata

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_cny(self) -> float:
        p = PRICES.get(self.model_name_hint, _DEFAULT_PRICE) if hasattr(self, "model_name_hint") else _DEFAULT_PRICE
        return (self.input_tokens / 1000) * p["in"] + (self.output_tokens / 1000) * p["out"]


@dataclass
class Snapshot:
    by_model: Dict[str, ModelUsage] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return sum(u.total for u in self.by_model.values())

    @property
    def calls(self) -> int:
        return sum(u.calls for u in self.by_model.values())

    @property
    def estimated_calls(self) -> int:
        return sum(u.estimated for u in self.by_model.values())

    @property
    def cost_cny(self) -> float:
        total = 0.0
        for model, u in self.by_model.items():
            p = PRICES.get(model, _DEFAULT_PRICE)
            total += (u.input_tokens / 1000) * p["in"] + (u.output_tokens / 1000) * p["out"]
        return total

    def add(self, model: str, input_tokens: int, output_tokens: int, estimated: bool) -> None:
        u = self.by_model.setdefault(model, ModelUsage())
        u.calls += 1
        u.input_tokens += input_tokens
        u.output_tokens += output_tokens
        if estimated:
            u.estimated += 1

    def as_dict(self) -> dict:
        return {
            "total_tokens": self.total_tokens,
            "cost_cny": round(self.cost_cny, 4),
            "calls": self.calls,
            "estimated_calls": self.estimated_calls,
            "prices_verified": PRICES_VERIFIED,
            "by_model": {
                m: {
                    "calls": u.calls,
                    "input_tokens": u.input_tokens,
                    "output_tokens": u.output_tokens,
                    "total": u.total,
                }
                for m, u in sorted(self.by_model.items())
            },
        }


_local = threading.local()
_RUN = Snapshot()


def _stack() -> List[Snapshot]:
    if not hasattr(_local, "stack"):
        _local.stack = []
    return _local.stack


def record(model: str, input_tokens: int, output_tokens: int, estimated: bool = False) -> None:
    """Called by TrackedLLM after every completion."""
    _RUN.add(model, input_tokens, output_tokens, estimated)
    for snap in _stack():
        snap.add(model, input_tokens, output_tokens, estimated)


@contextmanager
def scope():
    """Measure the tokens consumed inside this block.

        with usage.scope() as u:
            result = subgraph.invoke(...)
        tokens = u.total_tokens
    """
    snap = Snapshot()
    _stack().append(snap)
    try:
        yield snap
    finally:
        _stack().pop()


def run_total() -> Snapshot:
    """Process-wide totals since import (one CLI run = one process)."""
    return _RUN


def reset() -> None:
    global _RUN
    _RUN = Snapshot()
    _local.stack = []


def extract_usage(response, fallback_prompt: str = "", fallback_output: str = ""):
    """Pull (input, output, estimated) from a LangChain AIMessage.

    Providers differ; ChatTongyi populates response_metadata['token_usage'],
    the OpenAI-compatible path populates usage_metadata. Falls back to a
    character heuristic and marks the call as estimated so the report can say
    how much of the number is measured.
    """
    meta = getattr(response, "usage_metadata", None)
    if isinstance(meta, dict):
        i = int(meta.get("input_tokens") or 0)
        o = int(meta.get("output_tokens") or 0)
        if i or o:
            return i, o, False

    rmeta = getattr(response, "response_metadata", None) or {}
    tu = rmeta.get("token_usage") or rmeta.get("usage") or {}
    if isinstance(tu, dict):
        i = int(tu.get("input_tokens") or tu.get("prompt_tokens") or 0)
        o = int(tu.get("output_tokens") or tu.get("completion_tokens") or 0)
        if i or o:
            return i, o, False

    return _estimate(fallback_prompt), _estimate(fallback_output), True


def _estimate(text: str) -> int:
    """~1 token per CJK char, ~1 per 4 ASCII chars."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk + max(0, len(text) - cjk) // 4


def render_summary(snap: Optional[Snapshot] = None) -> str:
    s = snap or _RUN
    if not s.by_model:
        return "无 LLM 调用记录。"
    lines = [
        f"总 token {s.total_tokens}（{s.calls} 次调用），估算成本 ¥{s.cost_cny:.4f}",
    ]
    for model, u in sorted(s.by_model.items()):
        lines.append(f"  {model}: {u.total} tok（in {u.input_tokens} / out {u.output_tokens}，{u.calls} 次）")
    if s.estimated_calls:
        lines.append(f"  注意：{s.estimated_calls}/{s.calls} 次调用未返回 usage 元数据，该部分为字符估算")
    if not PRICES_VERIFIED:
        lines.append("  注意：单价为默认值，未经核对（核对后设 PRICES_VERIFIED=1）")
    return "\n".join(lines)
