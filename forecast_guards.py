"""Guards on what a forecast may say, and the dates every prompt must carry.

Why these exist
---------------
On 141 resolved questions (2026-10-07) the bot's mean peer score was -0.81,
and most of the deficit came from a handful of confident misses near -50 each:
an option the bot all but excluded won a multiple-choice question, and two
event questions went the way the bot had called at the extremes. Peer score is
100 * ln(p / G) against the other forecasters' geometric mean G, so the loss
from a probability near zero on what happens is unbounded in practice, while
the gain from being extreme and right is small. Capping is the one technique
Metaculus' Fall 2025 survey found separating prize winners from the rest
(r=+0.48); extremizing went the other way in Spring 2026.

The prompts also never said when a question closes or resolves, only today's
date, so "time left" -- the first thing each prompt asks the model to state --
had to be guessed from the question text.

Standard library only, so research/ and the tests can import it without the
SDK.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

#: Binary forecasts stay inside [BINARY_MIN, 1 - BINARY_MIN]. At 3%, a miss
#: against a field at 50% costs 100*ln(0.03/0.5) = -281 instead of -391 at 1%;
#: a correct call gives up 100*ln(0.97/0.99) = -2. The SDK's own clamp is 1%.
BINARY_MIN = 0.03

#: Every multiple-choice option keeps at least this much, on questions with
#: up to four options. Giving 1% to an option the field puts at 15% costs
#: -271 when it wins; 2.5% costs -179, 2% costs -201.
OPTION_FLOOR = 0.025

#: The floor from five options up. Five or more floors at 2.5% reserve
#: 12.5% or more of the mass, which a confident favourite pays for: on
#: FutureEval 46191 (closed, six options) the bot field held the favourite
#: near 93% and each outsider at 1.4-2%, while the old mixture (see
#: floor_options) posted all five of our forecasts at 82-83%, as it maps
#: 95%/1%x5 to 0.83/0.033x5. Lifting to 2% gives 0.90/0.02x5 instead
#: (2026-10-23). That loses only if the outsiders together win more than
#: about 13% of the time the model says 95%, and costs about 50 more points
#: when one of them does.
OPTION_FLOOR_MANY = 0.02

#: The SDK's PredictedOptionList clamps every option into [0.01, 0.99], so a
#: floor below 1% is moved there anyway (and rejected if that shifts the
#: favourite by more than 0.05).
_SDK_OPTION_MIN = 0.01

#: The percentiles every numeric prompt asks for, one "Percentile N: value"
#: line each.
PERCENTILES = (10, 20, 40, 60, 80, 90)

_NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_PERCENTILE_LINE = re.compile(
    rf"^[ \t*_>-]*Percentile[ \t]+(\d+)[ \t*_]*:[ \t*_]*\$?[ \t]*({_NUMBER})[ \t]*%?[ \t*_\r]*$",
    re.IGNORECASE | re.MULTILINE,
)


#: A line that starts with the "Probability:" label every binary prompt ends
#: on, and the one plain percentage that must follow it.
_PROBABILITY_LABEL = re.compile(
    r"^[ \t*_>#\"-]*Probability[ \t*_]*:(.*)$", re.IGNORECASE | re.MULTILINE
)
_PROBABILITY_VALUE = re.compile(r"[ \t*_]*([0-9]+(?:\.[0-9]+)?)[ \t]*%(.*)")


def clip_binary(probability: float) -> float:
    return max(BINARY_MIN, min(1 - BINARY_MIN, probability))


def option_floor(n: int, floor: float | None = None) -> float:
    """The floor ``floor_options`` puts under each of ``n`` options.

    OPTION_FLOOR up to four options, OPTION_FLOOR_MANY from five, unless
    ``floor`` is given. Then at most 0.5/n, so that up to 50 options the
    floors reserve at most half the mass -- except that it never goes below
    the SDK's own 1% clamp, so from 51 options the floors reserve more than
    half the mass (70% at 70 options; the roadmap's "keep the 0.5/n cap" gives
    way to the clamp here), and from 100 options up there is no room left and
    the caller gets uniform.
    """
    if floor is None:
        floor = OPTION_FLOOR if n <= 4 else OPTION_FLOOR_MANY
    return max(min(floor, 0.5 / max(n, 1)), _SDK_OPTION_MIN)


def floor_options(probabilities: list[float], floor: float | None = None) -> list[float]:
    """Lift every option to the floor, paid for by the options above it.

    Options under the floor (``option_floor``) go up to it, and the total
    shortfall comes off the options above it in proportion to how far above
    they are, ``p - floor``. So the favourite pays most, nothing ends below
    the floor, the ranking is kept (options at or under the floor tie) and a
    forecast that already clears the floor comes back unchanged. Until
    2026-10-23 this was the mixture ``f + (1 - n*f) * p``, which taxed every
    option, the favourite most, even when nothing was under the floor:
    95%/1%x5 became 0.83/0.033x5 where the bot field had about 0.93 and
    1.4-2% per outsider (see OPTION_FLOOR_MANY); lifting gives 0.90/0.02x5.

    The input is renormalised first and the result sums to exactly 1 inside
    [0.01, 0.99], which matters because the SDK's PredictedOptionList
    validator clamps to that range, renormalises, and rejects the result if
    that moved any option by more than 0.05; a list like this passes it
    unchanged. Negative inputs count as 0, and all-zero input is uniform.
    """
    n = len(probabilities)
    if n == 0:
        return []
    clean = [max(0.0, p) for p in probabilities]
    total = sum(clean)
    floor = option_floor(n, floor)
    if total <= 0 or n * floor >= 1:
        out = [1.0 / n] * n
    else:
        p = [x / total for x in clean]
        short = sum(floor - x for x in p if x < floor)
        # excess - short = sum(p - floor) = 1 - n*floor > 0, so the mass
        # above the floor always covers the shortfall, and every option
        # above it keeps (1 - short/excess) > 0 of its distance to the floor.
        excess = sum(x - floor for x in p if x > floor)
        out = p if short <= 0 else [
            floor if x <= floor else x - short * (x - floor) / excess for x in p
        ]
    # Rounding goes on the favourite, the one option it cannot push under
    # the floor.
    top = max(range(n), key=out.__getitem__)
    out[top] += 1.0 - sum(out)
    return out


def _option_key(name: str) -> str:
    return " ".join(str(name).split()).casefold()


_LETTER = re.compile(r"^(?:option[\s_]*)?([a-z])$")


def align_option_names(names: list[str], options: list[str]) -> list[str]:
    """``names`` (a parsed multiple-choice forecast, in its order) as the
    question's own option names, or ValueError.

    The prompt ends with the template's "Option_A: Probability_A" lines, and
    some calls answer with the letters ("A", "Option_B") instead of the
    names. The parser then keeps the letters, and the SDK, which averages the
    forecasts by option name, rejects the whole question as soon as one
    forecast's names differ from another's: 46800 failed every run on
    2026-11-30 this way. Exact names, names that differ only in case or
    spacing, and letters A, B, ... (the prompt's order, which is
    question.options') all map back; anything else raises, so that one
    forecast is dropped (sample_failed) and the others still count."""
    if len(names) != len(options) or len(set(map(_option_key, names))) != len(names):
        raise ValueError("option count or duplicates do not match the question")
    by_key = {_option_key(o): o for o in options}
    out = [by_key.get(_option_key(n)) for n in names]
    if all(out):
        return out
    letters = [_LETTER.match(_option_key(n)) for n in names]
    if all(letters):
        index = [ord(m.group(1)) - ord("a") for m in letters]
        if sorted(index) == list(range(len(options))):
            return [options[i] for i in index]
    raise ValueError("option names do not match the question's")


_OPTION_VALUE = re.compile(r"^[ \t*_]*([0-9]+(?:\.[0-9]+)?)[ \t]*(%?)[ \t*_\r]*$")
_OPTION_PREFIX = re.compile(r"^[ \t*_>#-]*(?:\d+[.)][ \t]+)?")


def read_options(text: str, options: list[str]) -> list[float] | None:
    """The forecaster's own "Option: NN%" lines, in ``options``' order, as
    probabilities summing to 1, or None so the caller falls back to the
    parser.

    The multiple-choice twin of read_probability. Every multiple-choice
    forecast went through the LLM parser, the step that broke 46800 on
    2026-11-30 (option letters for names); binaries and numerics read their
    own lines verbatim since October (0 binary fallbacks in 615 runs to
    2026-12-10). A line is a name, a colon and one plain number, "%"
    optional; the name is matched as align_option_names does (exact, case
    and spacing, or the prompt's letters A, B, ...), on the text before the
    LAST colon, so names with colons ("12:01 a.m.") still match. The last
    line for each option wins. None unless every option has a line and the
    values read either as percentages summing to 90-110 or as fractions
    summing to 0.9-1.1; the sum is then normalised to exactly 1."""
    found: dict[int, float] = {}
    by_key = {_option_key(o): i for i, o in enumerate(options)}
    if len(by_key) != len(options):
        return None
    letters: dict[int, float] = {}
    for line in text.splitlines():
        name, colon, value = line.rpartition(":")
        if not colon:
            continue
        match = _OPTION_VALUE.match(value)
        if match is None:
            continue
        key = _option_key(_OPTION_PREFIX.sub("", name).strip(" \t*_\"'"))
        number = float(match.group(1))
        if key in by_key:
            found[by_key[key]] = number
            continue
        letter = _LETTER.match(key)
        if letter:
            index = ord(letter.group(1)) - ord("a")
            if 0 <= index < len(options):
                letters[index] = number
    if len(found) != len(options):
        # Letters only when no name matched at all: a mix is ambiguous.
        if found or len(letters) != len(options):
            return None
        found = letters
    values = [found[i] for i in range(len(options))]
    if any(v < 0 for v in values):
        return None
    total = sum(values)
    if 90 <= total <= 110:
        pass
    elif 0.9 <= total <= 1.1 and all(v <= 1 for v in values):
        pass
    else:
        return None
    return [v / total for v in values]


def invented_neutral(probabilities: list[float], text: str) -> bool:
    """Whether a parsed forecast is the neutral one (50% on a binary, the
    same value on every option) although the end of the text never states
    that number. The LLM parser fills a gap with the neutral answer when the
    forecaster wrote none (a cut-off, a refusal, a missing final line), and
    a 50% posted for a forecaster who wrote 85% costs far more than the
    sample: callers raise, so that sample is dropped (sample_failed) and the
    others still count. Only for the parser's output; the verbatim readers
    already read the stated number."""
    if not probabilities:
        return False
    values = probabilities if len(probabilities) > 1 else [probabilities[0], 1 - probabilities[0]]
    if max(values) - min(values) > 1e-6:
        return False
    tail = text[-2000:]
    percents = {f"{100 * values[0]:.1f}".rstrip("0").rstrip("."), str(round(100 * values[0]))}
    for stated in percents:
        if re.search(rf"(?<![0-9.]){re.escape(stated)}(?:\.[0-9]+)?[ \t]*%", tail):
            return False
    fraction = f"{values[0]:.2f}".rstrip("0").rstrip(".")
    return re.search(rf"(?<![0-9.]){re.escape(fraction)}(?![0-9])", tail) is None


def read_percentiles(text: str) -> list[tuple[float, float]] | None:
    """The six "Percentile N: value" lines, read verbatim, as (0.1, value)...

    The forecasters already write their percentiles in the question's units,
    as the prompt asks. Handing them to the gpt-4o-mini parser added a step
    that can only get them wrong: on question 46224 (2026-10-21, units of
    millions) it turned 7840000 into 7840 for three of five forecasters, every
    value fell outside the range and the question was lost. None, so the
    caller falls back to that parser, unless all six lines hold a plain
    number (thousands commas, "$" or "%" allowed; no "million" or "7.8B") and
    the values increase. The last line for each percentile wins.
    """
    found: dict[int, float] = {}
    for match in _PERCENTILE_LINE.finditer(text):
        found[int(match.group(1))] = float(match.group(2).replace(",", ""))
    if not set(PERCENTILES) <= set(found):
        return None
    values = [found[p] for p in PERCENTILES]
    if any(later <= earlier for earlier, later in zip(values, values[1:])):
        return None
    return [(p / 100, v) for p, v in zip(PERCENTILES, values)]


def read_probability(text: str) -> float | None:
    """The forecaster's last "Probability: NN%" line, read verbatim, as 0-1.

    The binary twin of read_percentiles. Every binary prompt ends on that
    line, yet each of the five rationales still went to the Haiku parser with
    two validation samples: ten parser calls a question for a number that is
    already written plainly, and a question lost whenever two samples
    disagreed. The numeric verbatim path went 10/10 in production (to
    2026-10-23).

    Only the last line that starts with the label counts, so a draft answer
    followed by a revised one reads as the revision. None, so the caller
    falls back to that parser, unless that line holds exactly one plain
    percentage from 0 to 100: a range ("35-40%", "35% to 40%"), a second
    number, a value without "%" or a "Probability:" with the number on the
    next line all go to the parser.
    """
    labelled = list(_PROBABILITY_LABEL.finditer(text))
    if not labelled:
        return None
    match = _PROBABILITY_VALUE.match(labelled[-1].group(1))
    if match is None or re.search(r"[0-9]", match.group(2)):
        return None
    value = float(match.group(1))
    if not 0 <= value <= 100:
        return None
    return value / 100


def _date(moment: datetime | None) -> str | None:
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def timing_context(
    now: datetime,
    close_time: datetime | None,
    resolution_time: datetime | None,
) -> str:
    """The dates a forecaster needs, stated rather than left to be inferred.

    Ends with the stale-knowledge warning: the forecasting models were trained
    well before today, and the research step may be answering from the same
    memory, so an event "has not happened yet" in the model's head says
    nothing about whether it happened last week.
    """
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    lines = [f"Today is {_date(now)}."]
    for label, moment in (
        ("Forecasting on this question closes", close_time),
        ("The question is scheduled to resolve", resolution_time),
    ):
        stated = _date(moment)
        if stated is None:
            continue
        aware = moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
        days = (aware - now).total_seconds() / 86400
        lines.append(f"{label} on {stated} ({days:.1f} days from now).")
    lines.append(
        "Your training data ends well before today. Treat any event in the "
        "question window as unknown unless the research gives a dated source "
        "for it, and never assume an outcome without a dated, primary source "
        "showing it."
    )
    return "\n".join(lines)
