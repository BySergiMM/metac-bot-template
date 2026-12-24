"""What the bot spends on APIs: one ledger line per paid call, summed for WhatsApp.

Why this exists
---------------
The Claude API key runs on the ~$100/month credit of the owner's Max plan,
a hard limit. Nothing recorded the spend: the SDK prices every litellm call
into a per-question ``final_cost`` and drops it, and claude_research calls
the Anthropic SDK directly, which litellm never sees -- so even that figure
left out the research, the one part that comes out of the budget. Here both
are recorded, a month of history survives in the Actions cache
(run_bot_on_tournament.yaml restores and saves it, weekly_report.yaml reads
it), the owner gets one WhatsApp alert the first time a month crosses each
threshold, and main.py drops to light research once the budget is spent.

Every line holds a time, the run id, the tournament, the question's post id,
the phase, the provider, the model, tokens, searches and dollars -- never a
forecast, a rationale or anything else that says what the bot predicted. The
repository is public and so are its cache and step summaries.

A litellm call also records how many hidden reasoning tokens it billed
("reasoning", a count, present only when the provider reports one). Added
2026-10-23 to answer whether Opus 5.5 actually reasons at effort "high": its
p50 forecast call takes 14.7 s and costs ~$0.058, which leaves room for only
~300-500 reasoning tokens. `python spend.py breakdown` prints the mean per
model, so one Test Bot run at "high" and one at "xhigh" (pin_models'
FORECASTER_REASONING_OPUS) can be compared.

Recording is off unless SPEND_LEDGER_PATH is set (the production workflow
sets it), so tests and local runs write nothing. Nothing here may fail a run:
every entry point swallows its own errors. Standard library only;
forecasting_tools and litellm are imported inside the functions that use them.

    python spend.py after-run   # end of each production job: alerts, summary
    python spend.py weekly      # Monday message, printed to stdout
    python spend.py breakdown   # Test Bot: calls, tokens, dollars, reasoning
"""

from __future__ import annotations

import contextvars
import json
import logging
import math
import os
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, NamedTuple

logger = logging.getLogger(__name__)

#: The provider whose spend counts against the budget. OpenRouter traffic
#: (forecasts, parser, summary) runs on Metaculus' sponsored key and is
#: reported, not budgeted.
BUDGET_PROVIDER = "anthropic"
DEFAULT_BUDGET_USD = 100.0
DEFAULT_THRESHOLDS = (0.8, 1.0)
DEFAULT_THROTTLE_AT = 1.0
#: Lines older than this are dropped at the end of each job; two months keep
#: the weekly window and the current month whole.
KEEP_DAYS = 70
#: The disagreement follow-up owns everything it triggers (research and the
#: five fresh forecasts), so phases set inside it do not relabel its calls.
CRUX = "crux"
NOTIFY_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "notify.py")

_question: contextvars.ContextVar[int | None] = contextvars.ContextVar("spend_question", default=None)
_phase: contextvars.ContextVar[str | None] = contextvars.ContextVar("spend_phase", default=None)
_tournament: str | None = None
_warned = False


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


def budget_usd(now: datetime | None = None) -> float:
    """CLAUDE_BUDGET_USD, in dollars. "56@2026-09-28" applies 56 to the
    budget cycle that began on that day only (or "60@2026-10" to a calendar
    month, with CLAUDE_BUDGET_CYCLE_DAY unset) and the default to every
    other: the ledger started on 2026-10-22, after ~$44 of the cycle had been
    spent, and a plain figure would have had to be removed by hand."""
    raw = os.environ.get("CLAUDE_BUDGET_USD", "").strip()
    amount, _, month = raw.partition("@")
    if month and month.strip() != _month(now or datetime.now(timezone.utc)):
        return DEFAULT_BUDGET_USD
    try:
        return float(amount) if amount.strip() else DEFAULT_BUDGET_USD
    except ValueError:
        return DEFAULT_BUDGET_USD


def thresholds() -> tuple[float, ...]:
    raw = os.environ.get("SPEND_ALERT_THRESHOLDS", "").strip()
    try:
        parsed = tuple(sorted(float(x) for x in raw.split(",") if x.strip()))
    except ValueError:
        parsed = ()
    return parsed or DEFAULT_THRESHOLDS


def throttle_at() -> float:
    return _float_env("SPEND_THROTTLE_AT", DEFAULT_THROTTLE_AT)


def ledger_path() -> str | None:
    return os.environ.get("SPEND_LEDGER_PATH", "").strip() or None


############################## RECORDING ##############################

def set_tournament(label: str | None) -> None:
    """main.py runs one tournament per asyncio.run, so a module global is
    enough; questions inside a run are told apart by the context variable."""
    global _tournament
    _tournament = label


def current_post() -> int | None:
    """The post id spend.question set for the call in progress, or None."""
    return _question.get()


@contextmanager
def question(q: Any):
    token = _question.set(getattr(q, "id_of_post", None))
    try:
        yield
    finally:
        _question.reset(token)


@contextmanager
def phase(name: str):
    if _phase.get() == CRUX:
        yield
        return
    token = _phase.set(name)
    try:
        yield
    finally:
        _phase.reset(token)


def _warn_once(what: str, exc: BaseException) -> None:
    global _warned
    if not _warned:
        _warned = True
        logger.warning("spend_%s_failed reason=%s", what, type(exc).__name__)


def record(*, provider: str, model: str, usd: float, tokens_in: int = 0,
           tokens_out: int = 0, searches: int = 0,
           reasoning_tokens: int | None = None) -> None:
    """Append one paid call to the ledger. Never raises. ``reasoning_tokens``
    is written only when the provider reported it, so a 0 means "reported
    none" and an absent key means "not reported"."""
    path = ledger_path()
    if path is None:
        return
    try:
        line = {
            "t": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run": os.environ.get("GITHUB_RUN_ID"),
            "tour": _tournament,
            "q": _question.get(),
            "phase": _phase.get() or "other",
            "provider": provider,
            "model": model,
            "in": int(tokens_in or 0),
            "out": int(tokens_out or 0),
            "searches": int(searches or 0),
            "usd": round(float(usd or 0.0), 6),
        }
        if reasoning_tokens is not None:
            line["reasoning"] = int(reasoning_tokens)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
    except Exception as exc:  # noqa: BLE001 - spend tracking never fails a run
        _warn_once("record", exc)


def _response_cost(response: Any) -> float:
    """The larger of litellm's two prices for a response, as forecasting_tools'
    LitellmCostTracker takes them: the cost litellm stored on the response,
    and the one it computes from the response's model and usage. Either can
    be missing for a model the cost map lacks; an unpriced call records $0."""
    hidden = getattr(response, "_hidden_params", None) or {}
    stored = hidden.get("response_cost") if isinstance(hidden, dict) else None
    try:
        import litellm

        computed = litellm.completion_cost(completion_response=response)
    except Exception:  # noqa: BLE001
        computed = None
    return float(max(stored or 0.0, computed or 0.0))


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def reasoning_tokens(usage: Any) -> int | None:
    """The hidden reasoning tokens a response billed, as a count: litellm's
    ``usage.completion_tokens_details.reasoning_tokens`` (chat completions),
    or ``usage.output_tokens_details.reasoning_tokens`` (responses API).
    None when the provider did not report it."""
    for details_name in ("completion_tokens_details", "output_tokens_details"):
        value = _field(_field(usage, details_name), "reasoning_tokens")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            return int(value)
    return None


def _record_response(model: Any, response: Any) -> None:
    try:
        name = str(model or "unknown")
        provider, _, rest = name.partition("/")
        usage = getattr(response, "usage", None)
        if not _logged_first_call:
            _note_first_call(name)
        record(
            provider=provider if rest else "litellm",
            model=rest or name,
            usd=_response_cost(response),
            tokens_in=getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", 0) or 0,
            tokens_out=getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", 0) or 0,
            reasoning_tokens=reasoning_tokens(usage),
        )
    except Exception as exc:  # noqa: BLE001
        _warn_once("litellm", exc)


_logged_first_call = False


def _note_first_call(model: str) -> None:
    global _logged_first_call
    _logged_first_call = True
    logger.info("spend_first_llm_call model=%s", model)


def _recorded(call):
    async def wrapper(*args, **kwargs):
        response = await call(*args, **kwargs)
        _record_response(kwargs.get("model"), response)
        return response

    wrapper._spend_recorded = True
    return wrapper


def install_litellm_recorder() -> None:
    """Record every call forecasting_tools' GeneralLlm makes through litellm
    (forecasts, parser, summary, fallback research), priced as the SDK prices
    its own final_cost (the response's ``response_cost``).

    Wraps the two litellm functions general_llm.py imports instead of adding
    a litellm success callback: litellm 1.80 runs async callbacks on a
    background logging worker, and on Test Bot run 39570809053 not one of the
    132 OpenRouter calls reached it. The wrapper records in the caller's own
    task, so the question and phase set around the call are the ones seen.
    """
    if ledger_path() is None:
        return
    try:
        from forecasting_tools.ai_models import general_llm

        wrapped = []
        for name in ("acompletion", "aresponses"):
            call = getattr(general_llm, name, None)
            if call is not None and not getattr(call, "_spend_recorded", False):
                setattr(general_llm, name, _recorded(call))
                wrapped.append(name)
        logger.info("spend_recorder_installed wrapped=%s", ",".join(wrapped) or "none")
    except Exception as exc:  # noqa: BLE001
        _warn_once("install", exc)


############################## READING ##############################

def _valid(item: Any) -> bool:
    """One bad line must not break every later summary, so lines without a
    timezone-aware time or with a non-numeric amount are skipped."""
    if not isinstance(item, dict) or not isinstance(item.get("t"), str):
        return False
    try:
        if datetime.fromisoformat(item["t"]).tzinfo is None:
            return False
    except ValueError:
        return False
    return isinstance(item.get("usd", 0.0), (int, float))


def load(path: str | None = None) -> list[dict]:
    path = path or ledger_path()
    if not path or not os.path.exists(path):
        return []
    lines = []
    with open(path, encoding="utf-8") as handle:
        for raw in handle:
            try:
                item = json.loads(raw)
            except ValueError:
                continue
            if _valid(item):
                lines.append(item)
    return lines


def _when(line: dict) -> datetime:
    return datetime.fromisoformat(line["t"])


def calls(lines: Iterable[dict]) -> list[dict]:
    return [l for l in lines if l.get("kind") is None]


def cycle_day() -> int:
    """The day of the month the Claude credit renews, CLAUDE_BUDGET_CYCLE_DAY
    (1-28; 1, the default, is the calendar month). The owner's Max-plan
    credit renews on the 27th (the Console, 2026-12-01: granted 27 Nov,
    lapses 27 Dec 10:05 UTC; it was set to the 28th until then), so "this
    month" in every figure and alert here means the cycle that began on the
    last 27th."""
    try:
        day = int(os.environ.get("CLAUDE_BUDGET_CYCLE_DAY", "").strip() or 1)
    except ValueError:
        return 1
    return day if 1 <= day <= 28 else 1


def month_start(now: datetime) -> datetime:
    """When the budget cycle containing ``now`` began (00:00 UTC)."""
    start = now.replace(day=cycle_day(), hour=0, minute=0, second=0, microsecond=0)
    if now < start:
        year, month = (start.year, start.month - 1) if start.month > 1 else (start.year - 1, 12)
        start = start.replace(year=year, month=month)
    return start


def cycle_end(now: datetime) -> datetime:
    start = month_start(now)
    year, month = (start.year, start.month + 1) if start.month < 12 else (start.year + 1, 1)
    return start.replace(year=year, month=month)


def _month(now: datetime) -> str:
    """The cycle's key: "2026-10" for a calendar month, else its first day."""
    start = month_start(now)
    return start.strftime("%Y-%m") if cycle_day() == 1 else start.strftime("%Y-%m-%d")


def boost_active(now: datetime | None = None) -> bool:
    """Whether to spend what is left of the credit before it renews:
    RESEARCH_BOOST_UNTIL, an ISO date (00:00 UTC). Until then main.py runs
    full research in every mode and refreshes the Cup every two days (owner,
    2026-10-24: unused credit lapses at the renewal). The budget throttle
    still wins. False on an unset or unreadable date."""
    raw = os.environ.get("RESEARCH_BOOST_UNTIL", "").strip()
    if not raw:
        return False
    try:
        until = datetime.fromisoformat(raw[:10]).replace(tzinfo=timezone.utc)
    except ValueError:
        return False
    return (now or datetime.now(timezone.utc)) < until


def total(lines: Iterable[dict], provider: str | None = None) -> float:
    return sum(l.get("usd", 0.0) for l in lines if provider is None or l.get("provider") == provider)


def between(lines: Iterable[dict], start: datetime, end: datetime) -> list[dict]:
    return [l for l in lines if start <= _when(l) < end]


def month_spend(lines: list[dict], now: datetime) -> float:
    """Budgeted (Anthropic) dollars recorded since the 1st of now's month."""
    return total(between(calls(lines), month_start(now), now + timedelta(seconds=1)), BUDGET_PROVIDER)


def projection(spent: float, now: datetime, since: datetime) -> float | None:
    """Cycle-end spend at the pace since ``since``; None before a day of data."""
    elapsed = (now - since).total_seconds() / 86400
    if elapsed < 1:
        return None
    remaining = (cycle_end(now) - now).total_seconds() / 86400
    return spent + spent / elapsed * remaining


def history_start(lines: list[dict]) -> datetime | None:
    starts = [_when(l) for l in lines if l.get("kind") == "start"]
    return min(starts) if starts else None


def counted_since(lines: list[dict], now: datetime) -> datetime:
    """When this month's figure starts: the 1st, or later if the history
    began (or was lost and restarted) after it."""
    start = history_start(lines)
    first = month_start(now)
    return max(first, start) if start else first


def over_budget(now: datetime | None = None) -> bool:
    """True once this month's Anthropic spend reaches SPEND_THROTTLE_AT of
    the budget; main.py then runs light research. False on any error."""
    try:
        now = now or datetime.now(timezone.utc)
        return month_spend(load(), now) >= budget_usd(now) * throttle_at()
    except Exception as exc:  # noqa: BLE001
        _warn_once("budget", exc)
        return False


#: The share of the budget the cycle's projected spend must stay under for
#: optional spending (main.py's second research pass) to run.
EXTRAS_MAX_SHARE = 0.8


def room_for_extras(now: datetime | None = None) -> bool:
    """True while both this cycle's Claude spend and its projection to the
    cycle's end stay under EXTRAS_MAX_SHARE of the budget. The extras then
    stop on their own once they push the pace up. False without a history,
    before a day of data and on any error: the extras go first."""
    try:
        now = now or datetime.now(timezone.utc)
        lines = load()
        spent = month_spend(lines, now)
        cap = budget_usd(now) * EXTRAS_MAX_SHARE
        # No history (a failed cache restore) reads as no spend: the
        # 2026-10-30 reset. Then there is no room.
        if history_start(lines) is None:
            return False
        pace = projection(spent, now, counted_since(lines, now))
        return spent < cap and pace is not None and pace < cap
    except Exception as exc:  # noqa: BLE001
        _warn_once("extras", exc)
        return False


#: Opus forecasts per question in the prize tournaments, and how many while
#: the cycle's pace would end over budget.
PRIZE_FORECASTS = 3
PRIZE_FORECASTS_TIGHT = 2

#: FutureEval and Market Pulse's final forecast get five (three when tight),
#: since 2026-11-22. FutureEval question 46627 lost two of its three and was
#: researched and paid for twice; Metaculus' own template takes the median of
#: five. The extra two read the first one's prompt cache
#: (backtest/claude_llm.py), about $0.09 a question. MiniBench, at four
#: questions a day, stays at three.
WIDE_TOURNAMENTS = ("futureeval", "market_pulse")
WIDE_FORECASTS = 5
WIDE_FORECASTS_TIGHT = 3


def prize_forecasts(now: datetime | None = None, tournament: str | None = None) -> int:
    """How many Opus forecasts a prize question gets: PRIZE_FORECASTS
    (WIDE_FORECASTS in WIDE_TOURNAMENTS), fewer while the cycle's projected
    spend reaches the budget, 0 once over_budget (PRIZE_FORECASTS_TIGHT then, see main.py).
    Claude is the only key, so this is what keeps the month inside it. The
    full count on any error or without a day of data: over_budget still stops
    it. During the final sprint (final_sprint) FutureEval keeps the full count
    whatever the pace: the sprint spends ahead of it on purpose."""
    now = now or datetime.now(timezone.utc)
    wide = tournament in WIDE_TOURNAMENTS
    if over_budget(now):
        return 0
    if tournament in SPRINT_TOURNAMENTS and final_sprint(now, tournament) is not None:
        return WIDE_FORECASTS
    try:
        lines = load()
        pace = projection(month_spend(lines, now), now, counted_since(lines, now))
        if pace is not None and pace >= budget_usd(now):
            return WIDE_FORECASTS_TIGHT if wide else PRIZE_FORECASTS_TIGHT
    except Exception as exc:  # noqa: BLE001
        _warn_once("plan", exc)
    return WIDE_FORECASTS if wide else PRIZE_FORECASTS


#: The prize tournaments' forecaster once over budget (main.budget_forecaster):
#: Opus 5.6 still, only with fewer forecasts (PRIZE_FORECASTS_TIGHT) and light
#: research. It was Sonnet from 2026-11-16, at half Opus's price per token, but
#: Sonnet 5.6 at high effort writes far more of them: the first question of
#: 2026-12-24 took 7100-8700 output tokens a forecast, $0.172 for two, against
#: about 1000 and $0.109 for three with Opus 5.6 three hours before.
BUDGET_FORECASTER = "anthropic/claude-opus-5-6"
#: Behind it when Opus refuses, times out or errors.
BUDGET_FORECASTER_FALLBACK = "anthropic/claude-haiku-5-5"


############################## FORECASTER BOOST ##############################
# A dated, dollar-capped switch that makes another model -- Fable 5.2 -- the
# forecaster of FutureEval and Market Pulse's final forecast (2026-11-22). The
# owner's credit lapses unused on 30 Nov, and no one has measured Fable on
# these questions; Metaculus' reference Fable template reports ~$1.96 a
# question, against our ~$0.30, so the cap is what keeps one batch from
# eating the month. Off unless both FORECASTER_BOOST_MODEL and
# FORECASTER_BOOST_UNTIL are set (repository variables), and off again on its
# own after UNTIL. Every doubt turns it off: off is today's chain, which is
# the safe side. From December (2026-12-01) the cap is per budget cycle, with
# the cycle on the credit's renewal day (27th): Fable 5.2 at three samples,
# its own cap, and the pace check below to keep the month inside the budget.

#: Where the boost may forecast: the two that pay and are scored on the
#: forecast it would make, and Test Bot's practice questions. Never
#: MiniBench, Market Pulse's early safety net or the Cup.
BOOST_TOURNAMENTS = ("futureeval", "market_pulse", "test")
BOOST_SAMPLES = 5
BOOST_MAX_USD = 20.0


class ForecasterBoost(NamedTuple):
    model: str      # "anthropic/<api id>", as ClaudeLlm takes it
    samples: int    # forecasts per question
    spent: float    # dollars the ledger already holds for this model
    cap: float      # FORECASTER_BOOST_MAX_USD, per budget cycle


_boost_noted: set[str] = set()


def _boost_off(reason: str, warn: bool = False) -> None:
    """One line per reason and process, a fixed word: never the variable's
    value, which nothing here has vetted."""
    if reason not in _boost_noted:
        _boost_noted.add(reason)
        (logger.warning if warn else logger.info)("forecaster_boost_off reason=%s", reason)


def _boost_until(raw: str) -> datetime | None:
    """The end of FORECASTER_BOOST_UNTIL's UTC day (inclusive), or None."""
    try:
        day = datetime.strptime(raw.strip(), "%Y-%m-%d")
    except ValueError:
        return None
    return day.replace(tzinfo=timezone.utc) + timedelta(days=1)


def _boost_samples() -> int:
    try:
        samples = int(os.environ.get("FORECASTER_BOOST_SAMPLES", "").strip() or BOOST_SAMPLES)
    except ValueError:
        return BOOST_SAMPLES
    return min(max(samples, 1), BOOST_SAMPLES)


def _boost_cap() -> float:
    cap = _float_env("FORECASTER_BOOST_MAX_USD", BOOST_MAX_USD)
    # nan never compares >= anything, so it would be no cap at all.
    return cap if math.isfinite(cap) else BOOST_MAX_USD


def boost_spent(lines: Iterable[dict], model: str, since: datetime | None = None) -> float:
    """Every dollar the ledger holds for ``model`` since ``since`` (the
    budget cycle's start, in production), in any phase or tournament. So
    FORECASTER_BOOST_MAX_USD is a cap per cycle, handed back when the credit
    renews: that needs CLAUDE_BUDGET_CYCLE_DAY on the renewal day (27 since
    2026-12-01; in November the cycle reset on the 28th and the credit lapsed
    on the 30th, so the cap counted the whole file). ``since`` None counts the
    whole file, which keeps KEEP_DAYS (70) of lines; a lost ledger (the
    2026-10-30 reset) is caught by forecaster_boost's history check."""
    names = {model, model.partition("/")[2]}
    return sum(l.get("usd", 0.0) for l in calls(lines)
               if l.get("model") in names and (since is None or _when(l) >= since))


def forecaster_boost(now: datetime | None = None,
                     tournament: str | None = None) -> ForecasterBoost | None:
    """The boost to apply to ``tournament`` (default: the one set_tournament
    named), or None for today's chain. None when unset, without UNTIL, after
    UNTIL's day, for a model without a price row (backtest.claude_llm's), in
    any other tournament, once over_budget, while the cycle's pace reaches the
    budget (prize_forecasts' tight tier), without a ledger history outside
    Test Bot (its cap would read zero), and once the cap is reached. None on
    any error."""
    try:
        model = os.environ.get("FORECASTER_BOOST_MODEL", "").strip()
        if not model:
            return None
        now = now or datetime.now(timezone.utc)
        raw_until = os.environ.get("FORECASTER_BOOST_UNTIL", "").strip()
        if not raw_until:
            _boost_off("no_until")
            return None
        until = _boost_until(raw_until)
        if until is None:
            _boost_off("bad_date", warn=True)
            return None
        if now >= until:
            _boost_off("expired")
            return None
        if not model.startswith("anthropic/"):
            _boost_off("unpriced", warn=True)
            return None
        try:
            from backtest.claude_llm import engine_for

            engine_for(model.partition("/")[2])
        except ValueError:
            _boost_off("unpriced", warn=True)
            return None
        tournament = tournament if tournament is not None else _tournament
        if tournament not in BOOST_TOURNAMENTS:
            return None
        if over_budget(now):
            _boost_off("over_budget")
            return None
        lines = load()
        if tournament != "test" and history_start(lines) is None:
            # Production restores its ledger from the Actions cache; a failed
            # restore starts an empty one, which would read as $0 spent.
            _boost_off("no_history")
            return None
        pace = projection(month_spend(lines, now), now, counted_since(lines, now))
        if pace is not None and pace >= budget_usd(now):
            _boost_off("pace")
            return None
        cap = _boost_cap()
        spent = boost_spent(lines, model, month_start(now))
        if spent >= cap:
            _boost_off("cap")
            return None
        return ForecasterBoost(model, _boost_samples(), spent, cap)
    except Exception as exc:  # noqa: BLE001 - off is today's behaviour
        _warn_once("boost", exc)
        return None


def boost_room(model: str, cap: float) -> bool:
    """Whether the boost model may take one more call: checked before each
    one (main.boost_forecaster), because a FutureEval batch is forecast in one
    run and five Fable samples a question would carry it well past a cap read
    only at the start. The overshoot is what is in flight at once. False on
    any error: the next model in the chain answers."""
    try:
        return boost_spent(load(), model, month_start(datetime.now(timezone.utc))) < cap
    except Exception as exc:  # noqa: BLE001
        _warn_once("boost", exc)
        return False

############################## AGENT PILOT ##############################
# One of each FutureEval question's forecasts by Opus with web search and
# fetch (backtest/agent_llm.py; owner-approved 2026-12-11). On unless
# AGENT_FORECASTER says off; capped at AGENT_FORECASTER_MAX_USD a budget
# cycle, and off whenever the boost would be for budget reasons: over budget,
# a pace that ends the cycle over it, or no ledger history to count against.

AGENT = "agent"
AGENT_TOURNAMENTS = ("futureeval", "test")
AGENT_MAX_USD = 15.0
_AGENT_OFF_WORDS = ("off", "0", "false", "no")


def _agent_cap() -> float:
    cap = _float_env("AGENT_FORECASTER_MAX_USD", AGENT_MAX_USD)
    return cap if math.isfinite(cap) else AGENT_MAX_USD


def agent_spent(lines: Iterable[dict], since: datetime | None = None) -> float:
    """Every dollar the ledger holds under the agent's phase since ``since``."""
    return sum(l.get("usd", 0.0) for l in calls(lines)
               if l.get("phase") == AGENT and (since is None or _when(l) >= since))


def agent_forecaster(now: datetime | None = None, tournament: str | None = None) -> float | None:
    """The agent's dollar cap for this cycle when it may forecast in
    ``tournament`` (default: the one set_tournament named), else None. During
    the final sprint the cap is SPRINT_AGENT_MAX_USD and the pace check is
    skipped (final_sprint has its own cap). None on any error: off is the
    forecast as it was."""
    try:
        if os.environ.get("AGENT_FORECASTER", "").strip().lower() in _AGENT_OFF_WORDS:
            _boost_off("agent_disabled")
            return None
        tournament = tournament if tournament is not None else _tournament
        if tournament not in AGENT_TOURNAMENTS:
            return None
        now = now or datetime.now(timezone.utc)
        if over_budget(now):
            _boost_off("agent_over_budget")
            return None
        if final_sprint(now, tournament) is not None:
            cap = _sprint_agent_cap()
            if agent_spent(load(), month_start(now)) >= cap:
                _boost_off("agent_cap")
                return None
            return cap
        lines = load()
        if tournament != "test" and history_start(lines) is None:
            _boost_off("agent_no_history")
            return None
        pace = projection(month_spend(lines, now), now, counted_since(lines, now))
        if pace is not None and pace >= budget_usd(now):
            _boost_off("agent_pace")
            return None
        cap = _agent_cap()
        if agent_spent(lines, month_start(now)) >= cap:
            _boost_off("agent_cap")
            return None
        return cap
    except Exception as exc:  # noqa: BLE001
        _warn_once("agent", exc)
        return None


def agent_room(cap: float) -> bool:
    """Whether the agent may take one more call (checked before each, as
    boost_room is). False on any error."""
    try:
        return agent_spent(load(), month_start(datetime.now(timezone.utc))) < cap
    except Exception as exc:  # noqa: BLE001
        _warn_once("agent", exc)
        return False


############################## FINAL SPRINT ##############################
# FutureEval's last ten days on a fresh credit (owner, 2026-12-18: "mejorar lo
# máximo posible los últimos días del torneo, cuando tengamos el crédito
# fresco"). The tournament closes on 2027-01-06 and the credit renews on
# 2026-12-27, so from that day until the close FutureEval spends ahead of the
# cycle's pace, inside SPRINT_MAX_USD of its own:
#   * five forecasts a question whatever the pace (prize_forecasts);
#   * up to SPRINT_AGENT_SAMPLES of them by the agent, each researching on its
#     own, with code execution, within SPRINT_AGENT_MAX_USD (agent_forecaster),
#     fewer while that money goes faster than the days do (agent_samples).
# The 2026-12-18 study of the top ten (memory: top10-research-2026-12-18)
# found them +11 a question ahead of us on shared questions, most of it where
# the deciding figure was already published and they computed from it, and in
# several independent research runs instead of samples of one rundown.
# Everything else (MiniBench, the Cup, over_budget, the pace checks of the
# other tournaments) is unchanged, so the rest of the cycle runs tight.
# FINAL_SPRINT=off turns it off.

SPRINT_FROM = datetime(2026, 12, 27, tzinfo=timezone.utc)
#: The end of 2027-01-06, the day FutureEval closes.
SPRINT_UNTIL = datetime(2027, 1, 7, tzinfo=timezone.utc)
SPRINT_TOURNAMENTS = ("futureeval", "test")
#: Every dollar the tournament spends in the sprint, all phases.
SPRINT_MAX_USD = 40.0
#: The agent's share of it (agent_forecaster's cap during the sprint).
SPRINT_AGENT_MAX_USD = 30.0
#: Of WIDE_FORECASTS: the agent's samples at most; the usual forecaster makes
#: the rest.
SPRINT_AGENT_SAMPLES = 3
#: How far ahead of an even spend the sprint may be, as a share of the days
#: left, before a question gets one agent sample fewer, and then only one. A
#: share, so that the margin closes with the tournament: a fixed one runs out
#: of money that many days early.
SPRINT_LEAD_SHARES = (0.05, 0.15)


def _sprint_cap() -> float:
    cap = _float_env("FINAL_SPRINT_MAX_USD", SPRINT_MAX_USD)
    return cap if math.isfinite(cap) else SPRINT_MAX_USD


def _sprint_agent_cap() -> float:
    cap = _float_env("FINAL_SPRINT_AGENT_MAX_USD", SPRINT_AGENT_MAX_USD)
    return cap if math.isfinite(cap) else SPRINT_AGENT_MAX_USD


def sprint_spent(lines: Iterable[dict], tournament: str, since: datetime = SPRINT_FROM) -> float:
    """Every dollar the ledger holds for ``tournament`` since ``since``."""
    return sum(l.get("usd", 0.0) for l in calls(lines)
               if l.get("tour") == tournament and _when(l) >= since)


def final_sprint(now: datetime | None = None, tournament: str | None = None) -> float | None:
    """The sprint's dollar cap while it runs for ``tournament`` (default: the
    one set_tournament named), else None: outside SPRINT_FROM..SPRINT_UNTIL,
    in any other tournament, with FINAL_SPRINT off, over budget, without a
    ledger history outside Test Bot, and once the tournament's spend since
    SPRINT_FROM reaches the cap. None on any error: off is the usual plan."""
    try:
        if os.environ.get("FINAL_SPRINT", "").strip().lower() in _AGENT_OFF_WORDS:
            _boost_off("sprint_disabled")
            return None
        tournament = tournament if tournament is not None else _tournament
        if tournament not in SPRINT_TOURNAMENTS:
            return None
        now = now or datetime.now(timezone.utc)
        if not SPRINT_FROM <= now < SPRINT_UNTIL:
            return None
        if over_budget(now):
            _boost_off("sprint_over_budget")
            return None
        lines = load()
        if tournament != "test" and history_start(lines) is None:
            _boost_off("sprint_no_history")
            return None
        cap = _sprint_cap()
        if sprint_spent(lines, tournament) >= cap:
            _boost_off("sprint_cap")
            return None
        return cap
    except Exception as exc:  # noqa: BLE001
        _warn_once("sprint", exc)
        return None


def sprint_lead(lines: list[dict], tournament: str, now: datetime) -> float:
    """How many days ahead of an even spend the sprint is, as a share of the
    days left: the larger of the agent's money against its cap and all of the
    tournament's against its own."""
    days = (SPRINT_UNTIL - SPRINT_FROM) / timedelta(days=1)
    used = max((spent / cap if cap > 0 else 1.0) for spent, cap in (
        (agent_spent(lines, SPRINT_FROM), _sprint_agent_cap()),
        (sprint_spent(lines, tournament), _sprint_cap())))
    gone = (now - SPRINT_FROM) / timedelta(days=1)
    return (used * days - gone) / (days - gone)


def agent_samples(now: datetime | None = None, tournament: str | None = None) -> int:
    """How many of a question's forecasts the agent makes: one outside the
    final sprint. In it SPRINT_AGENT_SAMPLES, one fewer for each step of
    SPRINT_LEAD_SHARES the sprint is ahead of an even spend. Three on every
    question would use the agent's money up days before the close (2026-12-23:
    $0.39 a call with Opus 5.6, four to seven questions a day), and the
    questions after that would have no agent at all. One on any error."""
    now = now or datetime.now(timezone.utc)
    tournament = tournament if tournament is not None else _tournament
    if final_sprint(now, tournament) is None:
        return 1
    try:
        lead = sprint_lead(load(), tournament, now)
    except Exception as exc:  # noqa: BLE001
        _warn_once("sprint", exc)
        return 1
    return max(1, SPRINT_AGENT_SAMPLES - sum(lead >= step for step in SPRINT_LEAD_SHARES))


#: Where the forecasters should be Opus while there is budget.
OPUS_TOURNAMENTS = ("futureeval", "market_pulse", "minibench")


def degraded_forecasts(lines: list[dict], run_id: str | None) -> list[str]:
    """The models that forecast a prize question in this run when none was
    Opus: what the failure of 2026-10-25 looked like, nine days unnoticed."""
    forecast = [l for l in calls(lines) if run_id and l.get("run") == run_id
                and l.get("phase") == "forecast" and l.get("tour") in OPUS_TOURNAMENTS]
    models = sorted({str(l.get("model")) for l in forecast})
    # Fable is the forecaster while the boost is on (forecaster_boost), and
    # stronger than Opus: a run it forecast alone is not the 2026-10-25 kind.
    return [] if not models or any("opus" in m or "fable" in m for m in models) else models


############################## MESSAGES ##############################

def money(x: float) -> str:
    return f"{x:,.2f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def short_model(name: str) -> str:
    name = name.split("/")[-1]
    return name[len("claude-"):] if name.startswith("claude-") else name


TOURNAMENT_NAMES = {
    "futureeval": "FutureEval", "minibench": "MiniBench", "cup": "Cup",
    "market_pulse": "Market Pulse", "market_pulse_early": "Market Pulse (seguro)", "test": "Pruebas",
}
SPANISH_MONTHS = ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic")


def _day(moment: datetime) -> str:
    return f"{moment.day} {SPANISH_MONTHS[moment.month - 1]}"


def _top(lines: list[dict], key, limit: int) -> str:
    sums: dict[str, float] = defaultdict(float)
    for line in lines:
        sums[key(line)] += line.get("usd", 0.0)
    ranked = sorted(sums.items(), key=lambda kv: -kv[1])[:limit]
    return " · ".join(f"{name} {money(usd)}" for name, usd in ranked if usd >= 0.005) or "—"


def forecasts(lines: Iterable[dict]) -> int:
    """Question forecasts paid for: one per question per run."""
    return len({(l.get("run"), l.get("q")) for l in lines if l.get("q") is not None})


def month_line(lines: list[dict], now: datetime) -> str:
    spent = month_spend(lines, now)
    budget = budget_usd(now)
    since = counted_since(lines, now)
    text = f"mes {money(spent)} $ de {money(budget)} $ ({spent / budget:.0%})".replace("%", " %")
    projected = projection(spent, now, since)
    if projected is not None:
        text += f" · proyección {money(projected)} $"
    if since > month_start(now):
        text += f" (cuenta desde el {_day(since)})"
    return text


def weekly_message(lines: list[dict], now: datetime) -> str:
    week = between(calls(lines), now - timedelta(days=7), now + timedelta(seconds=1))
    claude = total(week, BUDGET_PROVIDER)
    other = total(week) - claude
    n = forecasts(week)
    out = [
        f"💸 Gasto API · {_day(now - timedelta(days=7))}–{_day(now - timedelta(days=1))}",
        f"Claude (tu presupuesto): {money(claude)} $ · {month_line(lines, now)}",
        f"OpenRouter (Metaculus): {money(other)} $",
        "Torneos: " + _top(week, lambda l: TOURNAMENT_NAMES.get(l.get("tour"), l.get("tour") or "otros"), 4),
        "Fases: " + _top(week, lambda l: l.get("phase") or "other", 3),
        "Modelos: " + _top(week, lambda l: short_model(l.get("model") or "?"), 3),
    ]
    if n:
        out.append(f"{n} pronósticos · {money((claude + other) / n)} $ de media (Claude {money(claude / n)} $)")
    else:
        out.append("Sin pronósticos esta semana")
    return "\n".join(out)


def run_line(lines: list[dict], run_id: str | None, now: datetime) -> str:
    mine = [l for l in calls(lines) if run_id and l.get("run") == run_id]
    claude = total(mine, BUDGET_PROVIDER)
    other = total(mine) - claude
    n = forecasts(mine)
    each = f", {money((claude + other) / n)} $/pronóstico" if n else ""
    return (f"💸 Esta ejecución: Claude {money(claude)} $ + OpenRouter {money(other)} $ "
            f"({n} pronósticos{each}) · Claude {month_line(lines, now)}")


def alert_message(spent: float, level: float, now: datetime, lines: list[dict]) -> str:
    budget = budget_usd(now)
    head = "🛑" if level >= 1 else "⚠️"
    text = (f"{head} METACULUS BOT · gasto Claude este mes: {money(spent)} $ de "
            f"{money(budget)} $ ({spent / budget:.0%}), pasado el umbral del {level:.0%}.").replace("%", " %")
    projected = projection(spent, now, counted_since(lines, now))
    if projected is not None:
        text += f" Proyección a fin de mes: {money(projected)} $."
    if spent >= budget * throttle_at():
        text += " Desde la próxima ejecución la investigación pasa a modo ligero (6 búsquedas) hasta fin de mes."
    return text


def due_alert(lines: list[dict], now: datetime) -> tuple[float, list[float]] | None:
    """(highest threshold crossed, every crossed one not yet alerted) this
    month, or None. Several crossed at once send one message."""
    spent = month_spend(lines, now)
    month = _month(now)
    sent = {l.get("threshold") for l in lines if l.get("kind") == "alert" and l.get("month") == month}
    crossed = [t for t in thresholds() if spent >= budget_usd(now) * t and t not in sent]
    return (max(crossed), crossed) if crossed else None


############################## END OF JOB ##############################

def _send(text: str) -> bool:
    try:
        done = subprocess.run([sys.executable, NOTIFY_SCRIPT, "whatsapp", "--message", text],
                              timeout=60, check=False)
        return done.returncode == 0
    except Exception as exc:  # noqa: BLE001
        _warn_once("send", exc)
        return False


def _rewrite(path: str, lines: list[dict]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")
    os.replace(tmp, path)


def after_run(now: datetime | None = None, send=_send) -> bool:
    """Prune, mark where the history starts, send a due alert, write this
    run's line to the step summary. Returns whether the ledger changed."""
    path = ledger_path()
    if path is None:
        return False
    now = now or datetime.now(timezone.utc)
    lines = load(path)
    run_id = os.environ.get("GITHUB_RUN_ID")
    changed = any(l.get("run") == run_id for l in calls(lines))
    kept = [l for l in lines if _when(l) >= now - timedelta(days=KEEP_DAYS) or l.get("kind") == "start"]
    if history_start(kept) is None:
        first = min((_when(l) for l in lines), default=now)
        kept.insert(0, {"t": first.isoformat(timespec="seconds"), "kind": "start"})
    if kept != lines:
        _rewrite(path, kept)
        lines, changed = kept, True
    due = due_alert(lines, now)
    if due is not None:
        level, crossed = due
        if send(alert_message(month_spend(lines, now), level, now, lines)):
            stamp = now.isoformat(timespec="seconds")
            with open(path, "a", encoding="utf-8") as handle:
                for t in crossed:
                    handle.write(json.dumps({"t": stamp, "kind": "alert", "month": _month(now), "threshold": t}) + "\n")
            lines, changed = load(path), True
    degraded = degraded_forecasts(lines, run_id)
    day = now.date().isoformat()
    if degraded and not over_budget(now) and not any(
            l.get("kind") == "model_alert" and l.get("day") == day for l in lines):
        if send("🚨 METACULUS BOT: FutureEval o Market Pulse han pronosticado sin Opus, con "
                + ", ".join(short_model(m) for m in degraded) + ". Revisa la clave de Claude."):
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"t": now.isoformat(timespec="seconds"),
                                         "kind": "model_alert", "day": day}) + "\n")
            lines, changed = load(path), True
    line = run_line(lines, run_id, now)
    print(line)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    return changed


def merge(path: str, other: str) -> tuple[int, int]:
    """Add the lines of the ledger at ``other`` that the one at ``path``
    lacks, keeping one history start (the earliest), in time order: how a
    history lost to a failed cache restore is put back
    (repair_spend_ledger.yaml). Returns (lines before, lines after)."""
    mine, theirs = load(path), load(other)
    seen, merged = set(), []
    for line in mine + theirs:
        key = json.dumps(line, sort_keys=True)
        if key not in seen and line.get("kind") != "start":
            seen.add(key)
            merged.append(line)
    starts = [_when(l) for l in mine + theirs if l.get("kind") == "start"]
    if starts:
        merged.append({"t": min(starts).isoformat(timespec="seconds"), "kind": "start"})
    merged.sort(key=lambda l: (_when(l), l.get("kind") != "start"))
    _rewrite(path, merged)
    return len(mine), len(merged)


def breakdown(lines: list[dict]) -> str:
    """Calls, tokens and dollars per provider, phase and model -- for Test
    Bot's log, where the question is whether every path is recorded -- then
    the mean reasoning tokens per model, over the calls that reported them."""
    rows: dict[tuple, list] = defaultdict(lambda: [0, 0, 0, 0.0])
    thinking: dict[str, list[int]] = defaultdict(list)
    for line in calls(lines):
        row = rows[(line.get("provider"), line.get("phase"), line.get("model"))]
        row[0] += 1
        row[1] += line.get("in", 0)
        row[2] += line.get("out", 0)
        row[3] += line.get("usd", 0.0)
        if isinstance(line.get("reasoning"), int):
            thinking[f"{line.get('provider')}/{line.get('model')}"].append(line["reasoning"])
    out = [f"{p} {ph} {m}: {n} calls, {i} in, {o} out, ${usd:.4f}"
           for (p, ph, m), (n, i, o, usd) in sorted(rows.items(), key=lambda kv: -kv[1][3])]
    for model, counts in sorted(thinking.items()):
        out.append(f"reasoning {model}: mean {sum(counts) / len(counts):.0f} tokens "
                   f"over {len(counts)} calls, max {max(counts)}")
    return "\n".join(out) or "no calls recorded"


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    command = argv[1] if len(argv) > 1 else ""
    try:
        if command == "after-run":
            changed = after_run()
            output = os.environ.get("GITHUB_OUTPUT")
            if output:
                with open(output, "a", encoding="utf-8") as handle:
                    handle.write(f"changed={'true' if changed else 'false'}\n")
        elif command == "weekly":
            print(weekly_message(load(), datetime.now(timezone.utc)))
        elif command == "month-line":
            # One line for the Monday message; nothing without a history, which
            # would read as no spend at all (a failed cache restore).
            lines = load()
            if history_start(lines) is not None:
                print("Claude: " + month_line(lines, datetime.now(timezone.utc)))
        elif command == "breakdown":
            print(breakdown(load()))
        elif command == "merge" and len(argv) > 2:
            before, after = merge(ledger_path() or "spend_ledger.jsonl", argv[2])
            print(f"spend_merge lines_before={before} lines_after={after}")
        else:
            print("usage: python spend.py after-run|weekly|month-line|breakdown|merge OTHER", file=sys.stderr)
            return 2
    except Exception as exc:  # noqa: BLE001 - never fail the job
        logger.warning("spend_%s_failed reason=%s", command or "cli", type(exc).__name__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
