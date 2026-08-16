"""LLM factory with tiered model selection, real usage metering, and a
configuration-independent judge.

Three things changed from v1:
  1. Tier resolution happens OUTSIDE the cache, so FORCE_TIER experiments
     can't hand you a stale instance from a previous configuration.
  2. get_judge_llm() deliberately ignores FORCE_TIER — an eval where the
     judge scales with the system under test produces incomparable scores.
  3. Every instance is wrapped in TrackedLLM, so token counts are measured
     rather than hard-coded at the call sites.
"""
import os
from functools import lru_cache
from typing import Optional

from dotenv import load_dotenv

from tools import usage

load_dotenv()

DEFAULT_MODEL = "qwen-turbo"
PREMIUM_MODEL = "qwen-plus"


class TrackedLLM:
    """Transparent proxy that meters .invoke() and forwards everything else."""

    def __init__(self, inner, model: str):
        self._inner = inner
        self.model = model

    def invoke(self, messages, **kwargs):
        resp = self._inner.invoke(messages, **kwargs)
        prompt_text = _messages_to_text(messages)
        output_text = getattr(resp, "content", "") or ""
        i, o, estimated = usage.extract_usage(resp, prompt_text, output_text)
        usage.record(self.model, i, o, estimated)
        return resp

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __repr__(self):
        return f"TrackedLLM({self.model})"


def _messages_to_text(messages) -> str:
    if isinstance(messages, str):
        return messages
    parts = []
    for m in messages or []:
        c = getattr(m, "content", None)
        parts.append(c if isinstance(c, str) else str(m))
    return "\n".join(parts)


def resolve_model(tier: str) -> str:
    """tier -> concrete model name. Honours FORCE_TIER (Pareto sweeps)."""
    forced = os.getenv("FORCE_TIER")
    effective = forced if forced in {"default", "premium"} else tier
    if effective == "premium":
        return os.getenv("REPORT_MODEL", PREMIUM_MODEL)
    return os.getenv("DEFAULT_MODEL", DEFAULT_MODEL)


@lru_cache(maxsize=16)
def _build(model: str, temperature: float, compatible: bool):
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY not set in .env")

    if compatible:
        # ChatTongyi goes through the dashscope SDK and ignores base_url
        # entirely. The OpenAI-compatible endpoint is the only way that
        # variable can mean anything — and it returns cleaner usage metadata.
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=api_key,
            base_url=os.getenv(
                "DASHSCOPE_BASE_URL",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            ),
        )

    from langchain_community.chat_models.tongyi import ChatTongyi

    return ChatTongyi(model=model, temperature=temperature, dashscope_api_key=api_key)


def _compatible_mode() -> bool:
    return os.getenv("DASHSCOPE_COMPATIBLE_MODE", "0") == "1"


def get_llm(tier: str = "default", temperature: float = 0.3) -> TrackedLLM:
    """tier='default' -> qwen-turbo, tier='premium' -> qwen-plus."""
    model = resolve_model(tier)
    return TrackedLLM(_build(model, temperature, _compatible_mode()), model)


def get_judge_llm(temperature: float = 0.0) -> TrackedLLM:
    """Evaluation judge. Pinned to the premium model regardless of FORCE_TIER.

    If the judge followed the configuration under test, the all-turbo arm
    would be a weak judge scoring a weak system and the three arms would not
    be comparable at all.
    """
    model = os.getenv("JUDGE_MODEL", os.getenv("REPORT_MODEL", PREMIUM_MODEL))
    return TrackedLLM(_build(model, temperature, _compatible_mode()), model)


def active_config() -> dict:
    """For eval artifacts: what was actually in force this run."""
    return {
        "force_tier": os.getenv("FORCE_TIER") or None,
        "default_model": resolve_model("default"),
        "premium_model": resolve_model("premium"),
        "judge_model": os.getenv("JUDGE_MODEL", os.getenv("REPORT_MODEL", PREMIUM_MODEL)),
        "compatible_mode": _compatible_mode(),
    }
