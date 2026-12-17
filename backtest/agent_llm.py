"""AgentLlm: one of FutureEval's forecasts by Opus with web search and fetch.

Why this exists
---------------
The 2026-12-10 leaders research (memory: leaders-code-research-2026-12-10)
found one change behind most of the gap to the top bots: the strong model
researches for itself instead of reading a cheaper model's rundown. Metaculus'
own agentic bot beat its single-prompt template with the same Opus in 12 of
12 MiniBench pairs (11.3 against 3.7 points a question) and 7 of 9 FutureEval
pairs (12.8 against 10.3), and the summer survey's strongest signal was a
frontier model in the support roles (r=0.54). Here Haiku researches and Opus
only reads the result.

The pilot, owner-approved on 2026-12-11: in FutureEval, the first of a
question's forecasts goes to Opus 5.5 with web search and web fetch in the
same request, given the forecasting prompt (Haiku's research included) and
told to check and extend it before answering in the prompt's own format. The
other forecasts are made as before. It is a GeneralLlm, so the SDK and the
parsers read its answer like any other.

Cost and the cap
----------------
Opus 5.5 at $4 / $20 per million tokens plus $10 per 1,000 searches; fetched
pages are billed as input tokens. A request with tools runs the search loop
server-side, so one call can bill a few hundred thousand input tokens; the
tools' max_uses and max_content_tokens bound it. Every request is recorded in
the spend ledger under the phase "agent", and :func:`spend.agent_room` stops
the agent at AGENT_FORECASTER_MAX_USD a budget cycle, and main's gate at
PER_RUN questions a run: a closed gate raises, and AgentRouter hands the
forecast to the usual forecaster.

Only counts are logged (``agent_llm ...``), never the prompt or the answer:
the repo is public and the question is open.
"""
from __future__ import annotations

import logging
import time
from typing import Callable

from forecasting_tools.ai_models.general_llm import GeneralLlm

import claude_research
import spend

logger = logging.getLogger(__name__)

MODEL = "anthropic/claude-opus-5-5"
EFFORT = "high"
#: The answer comes after the searches, in the same response; thinking counts.
MAX_TOKENS = 32000
#: The first Test Bot run (2026-12-11) mostly searched once and stopped:
#: SYSTEM now asks for four separate checks and follow-ups, and these leave
#: room for them.
SEARCHES = 10
FETCHES = 5
#: Per fetched page. A resolution-source page is usually under this; a long
#: report is cut rather than billed whole.
FETCH_TOKENS = 8000
#: Each resume after pause_turn is another request on the whole conversation.
MAX_RESUMES = 3
#: Per request, and no SDK retries: a slow agent hands the forecast to the
#: usual forecaster instead of holding the question. The "Run bot" step has
#: 55 minutes for FutureEval and MiniBench together.
TIMEOUT = 360
#: Questions per run the agent takes, for the same reason: a batch of new
#: FutureEval questions would otherwise add minutes to each of them.
PER_RUN = 6

SYSTEM = (
    "You are a professional forecaster with web search and web fetch. The research "
    "in the prompt was gathered by a cheaper assistant and can be stale, incomplete or "
    "wrong: do your own research before forecasting, with a separate search for each "
    "of these:\n"
    "1. The resolution source: its latest published value or status, fetched from the "
    "source itself when it is online.\n"
    "2. News from the last two weeks on the question's subject, and anything scheduled "
    "between now and the resolution date.\n"
    "3. The base rate: how often comparable events happened, or how the quantity moved "
    "over comparable windows in past years.\n"
    "4. The case for the outcome you currently find less likely: who or what could "
    "still produce it, and whether anything is already in motion.\n"
    "Then follow up on whatever would move your forecast, and keep searching until "
    "further searches stop changing it. Prefer primary, dated sources and note the "
    "date of each fact you rely on. Then answer the prompt exactly as it asks, ending "
    "with its final answer lines in its format."
)


class AgentLlm(GeneralLlm):
    """Opus 5.5 with web search and web fetch, as a GeneralLlm. ``gate`` is
    asked before every call; False raises, so the router's fallback answers."""

    def __init__(self, model: str = MODEL, effort: str = EFFORT, timeout: float = TIMEOUT,
                 gate: Callable[[], bool] | None = None) -> None:
        super().__init__(model=model, temperature=None, timeout=timeout, allowed_tries=1)
        self.api_model = model.partition("/")[2]
        self.effort = effort
        self.request_timeout = timeout
        self.engine = next(e for e in claude_research.ENGINES.values() if e.model == self.api_model)
        self.gate = gate

    def tools(self) -> list[dict]:
        return [
            {"type": self.engine.web_search, "name": "web_search", "max_uses": SEARCHES},
            {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": FETCHES,
             "max_content_tokens": FETCH_TOKENS},
        ]

    async def invoke(self, prompt, system_prompt: str | None = None) -> str:
        import anthropic

        if self.gate is not None and not self.gate():
            raise RuntimeError("agent gate closed")
        system = SYSTEM if not system_prompt else f"{SYSTEM}\n\n{system_prompt}"
        messages = [{"role": "user", "content": str(prompt)}]
        tally = claude_research.Tally(self.engine)
        content: list = []
        response = None
        started = time.monotonic()
        try:
            with spend.phase(spend.AGENT):
                async with anthropic.AsyncAnthropic(timeout=self.request_timeout,
                                                    max_retries=0) as client:
                    for attempt in range(MAX_RESUMES + 1):
                        if attempt:
                            tally.resumes += 1
                        response = await client.beta.messages.create(
                            model=self.api_model,
                            max_tokens=MAX_TOKENS,
                            system=system,
                            messages=[*messages, {"role": "assistant", "content": content}]
                            if content else messages,
                            tools=self.tools(),
                            thinking={"type": "adaptive"},
                            output_config={"effort": self.effort},
                            cache_control=claude_research.CACHE,
                        )
                        tally.add(response.usage)
                        content = [*content, *response.content]
                        if response.stop_reason != "pause_turn":
                            break
        finally:
            if tally.usd:
                with spend.phase(spend.AGENT):
                    spend.record(provider="anthropic", model=self.api_model, usd=tally.usd,
                                 tokens_in=tally.tokens_in, tokens_out=tally.out,
                                 searches=tally.searches)
        stop = _word(getattr(response, "stop_reason", None))
        fetches = sum(1 for b in content if getattr(b, "type", None) == "web_fetch_tool_result")
        logger.info("agent_llm model=%s effort=%s in=%d cache_read=%d out=%d searches=%d "
                    "fetches=%d resumes=%d usd=%.4f stop=%s secs=%.1f",
                    self.api_model, self.effort, tally.tokens_in, tally.cache_read, tally.out,
                    tally.searches, fetches, tally.resumes, tally.usd, stop,
                    time.monotonic() - started)
        if stop == "refusal":
            raise RuntimeError("agent refused")
        text = claude_research._text(content)
        if not text:
            raise RuntimeError(f"agent returned no text (stop_reason={stop})")
        return text


class AgentRouter(GeneralLlm):
    """The forecaster for one tournament: the first call with a given prompt
    goes to ``agent`` (``base`` if the agent fails), every other call to
    ``base``. A question's forecasts all send the same prompt, so exactly one
    of them is the agent's. ``seen`` belongs to the bot, which builds a router
    per get_llm call."""

    def __init__(self, agent: GeneralLlm, base: GeneralLlm, seen: set) -> None:
        self.agent, self.base, self.seen = agent, base, seen
        super().__init__(model=base.model, temperature=base.litellm_kwargs.get("temperature"),
                         timeout=base.litellm_kwargs.get("timeout"),
                         allowed_tries=base.allowed_tries)

    async def invoke(self, prompt, system_prompt: str | None = None) -> str:
        key = hash((str(prompt), system_prompt))
        if key in self.seen:
            return await self.base.invoke(prompt, system_prompt)
        self.seen.add(key)  # before any await: the forecasts start together
        try:
            text = await self.agent.invoke(prompt, system_prompt)
        except Exception as exc:  # noqa: BLE001 - the usual forecaster answers instead
            logger.warning("agent_forecast_failed reason=%s post=%s", type(exc).__name__,
                           spend.current_post())
            return await self.base.invoke(prompt, system_prompt)
        # The post id (public, no forecast in it) is what lets a later review
        # split resolved questions into those with and without the agent's
        # sample (scheduled for 2027-01-02).
        logger.info("agent_forecast ok=1 post=%s", spend.current_post())
        return text


def _word(value) -> str:
    text = str(value) if value is not None else "none"
    return text if text.replace("_", "").isalnum() and len(text) <= 32 else "other"
