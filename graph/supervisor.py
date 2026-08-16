"""Supervisor: routes execution and broadcasts directives.

Three changes from v1:

1. The devil_advocate guard no longer carries a `round_num >= 3` condition.
   That condition meant a run that reached report inside three rounds skipped
   the adversarial challenge entirely — i.e. the system's headline feature was
   silently optional. The invariant is now unconditional: report cannot run
   until the DA has spoken, as long as there is something to challenge.

2. MAX_ROUNDS is a backstop, not the stopping rule. graph.convergence decides
   when the evidence side is exhausted; the constant only bounds pathological
   runs.

3. Token counts are measured (tools.usage) instead of hard-coded.
"""
import json
from typing import Literal

from langchain_core.messages import SystemMessage

from tools.llm import get_llm
from tools import usage
from memory.sqlite_memory import get_latest_report
from memory.retro import stability_hint as _stability_hint
from . import convergence
from .state import OverallState

MAX_ROUNDS = 8  # backstop only — convergence normally stops the run earlier

DIRECTIVE_PROMPT = """You are the moderator of a multi-agent sentiment analysis debate.

Topic: {topic}
Round: {round}/{max_rounds}
Historical context (from prior runs of this topic): {history}
Reliability history: {stability}

Agents who have already spoken: {spoken_agents}
Marginal information gain of the last turn: {last_gain}

Recent agent outputs (last 3):
{recent}

Routing rules:
1. Early rounds: prefer evidence gathering (query, media, insight)
2. devil_advocate MUST speak before report — no exceptions
3. Only route to "report" when devil_advocate has had its turn
4. Don't call the same agent twice in a row
5. If historical context exists, the directive should reference what to verify vs. last time
6. If reliability history flags unstable aspects, spend this turn on those rather than
   re-confirming aspects that have never moved

Choose the next agent from: query, media, insight, devil_advocate, report

Output STRICT JSON only, no markdown:
{{"directive": "1-2 sentence focus for the next agent", "next_speaker": "agent_name"}}
"""

VALID = {"query", "media", "insight", "devil_advocate", "report"}


def _enforce_challenge_invariant(next_speaker: str, spoken: set, has_evidence: bool) -> tuple:
    """report is unreachable until the DA has had its turn."""
    if next_speaker == "report" and "devil_advocate" not in spoken and has_evidence:
        return "devil_advocate", "Surface counter-evidence against the strongest claims made so far."
    return next_speaker, None


def supervisor_node(state: OverallState) -> dict:
    round_num = state["debate_round"]
    results = state.get("agent_results", [])
    spoken = {r["agent_name"] for r in results}
    has_evidence = bool(spoken & {"query", "insight", "media"})

    with usage.scope() as tokens:
        extra: dict = {}

        # ── round 0: pull memory (planning-time consumer + meta-level consumer)
        if round_num == 0:
            if not state.get("historical_context"):
                prior = get_latest_report(state["topic"], state.get("session_id"))
                if prior:
                    summary = prior.get("summary") or "(no summary available)"
                    extra["historical_context"] = (
                        f"Last analyzed on {prior['created_at']}. Previous conclusion: {summary}"
                    )
            if not state.get("stability_hint"):
                try:
                    hint = _stability_hint(state["topic"])
                except Exception as e:  # memory must never break a run
                    print(f"[retro] stability hint failed: {type(e).__name__}: {e}")
                    hint = None
                if hint:
                    extra["stability_hint"] = hint

        effective_history = (
            extra.get("historical_context") or state.get("historical_context") or "(no prior runs)"
        )
        effective_stability = (
            extra.get("stability_hint") or state.get("stability_hint") or "(no reliability history yet)"
        )

        # ── convergence verdict on the evidence gathered so far
        verdict = convergence.evaluate(results)
        extra["convergence"] = verdict

        # ── backstop: too many rounds
        if round_num >= MAX_ROUNDS:
            speaker, forced_directive = _enforce_challenge_invariant("report", spoken, has_evidence)
            return {
                **extra,
                "next_speaker": speaker,
                "host_directive": forced_directive or
                "Synthesize all findings, including counter-arguments, into the final report.",
                "debate_round": round_num + 1,
                "total_tokens": tokens.total_tokens,
            }

        llm = get_llm(tier="default", temperature=0.2)
        recent = "\n".join(
            f"[{r['agent_name']}] {r['content'][:300]}" for r in results[-3:]
        ) or "(no agent has spoken yet)"

        prompt = DIRECTIVE_PROMPT.format(
            topic=state["topic"],
            round=round_num,
            max_rounds=MAX_ROUNDS,
            history=effective_history,
            stability=effective_stability,
            spoken_agents=", ".join(sorted(spoken)) or "(none yet)",
            last_gain=("—" if verdict["last_gain"] is None else f"{verdict['last_gain']:.2f}"),
            recent=recent,
        )

        resp = llm.invoke([SystemMessage(content=prompt)]).content.strip()
        if resp.startswith("```"):
            parts = resp.split("```")
            if len(parts) >= 2:
                resp = parts[1].lstrip("json").strip()

        directive = "Continue analysis."
        next_speaker = "query"
        try:
            data = json.loads(resp)
            directive = data.get("directive", directive)
            next_speaker = data.get("next_speaker", next_speaker)
        except json.JSONDecodeError:
            pass

        if next_speaker not in VALID:
            next_speaker = "report"

        # ── code-side hard constraints, in order of authority
        override = convergence.next_speaker_override(verdict, spoken, next_speaker)
        if override:
            next_speaker = override
            directive = (
                "Surface counter-evidence against the strongest claims made so far."
                if override == "devil_advocate"
                else "Evidence has converged; synthesize the final report."
            )

        next_speaker, forced_directive = _enforce_challenge_invariant(next_speaker, spoken, has_evidence)
        if forced_directive:
            directive = forced_directive

        return {
            **extra,
            "host_directive": directive,
            "next_speaker": next_speaker,
            "debate_round": round_num + 1,
            "total_tokens": tokens.total_tokens,
        }


def route_to_next(state: OverallState) -> Literal[
    "query", "media", "insight", "devil_advocate", "report"
]:
    speaker = state.get("next_speaker")
    return speaker if speaker in VALID else "report"
