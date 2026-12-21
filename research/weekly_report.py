#!/usr/bin/env python3
"""Monday WhatsApp report: standings per tournament, compared with last week.

Replaces the per-question WhatsApp alerts (one message every time a question
opened, which told the owner nothing about how the bot was doing). Sent once
a week, Monday 09:00 Madrid, dispatched by Dagu on gl65.

The message (short on purpose, owner 2026-11-02): one line per tournament the
bot played this week, with its leaderboard place and total score and the change
since last week in positions and points -- never as a percentage: scores go
negative, and -10 -> +5 as "-150%" would read as a collapse. Prize money when
the bot's row has any. The workflow adds one line of Claude spend.

Only in the log: questions forecast and resolved this week; coverage for
FutureEval, MiniBench and Market Pulse (questions whose scheduled close fell in
the week and carry no forecast of the bot's, roadmap A12; the same audit
research/health_check.py runs daily, over the week here). The current system's
calibration, aggregates only (research/calibration.py), is a separate run
(--calibration): it fetches every resolved post one by one, so it takes longer
each week, and in December 2026 it was using up the time the message needed.

Read-only by construction: everything goes through MetaculusReadClient
(GET only, raises on any other verb) with the bot's own token. The previous
week's numbers come from a small JSON file the workflow keeps in the Actions
cache; a missing file just means "no comparison this time".

Standard library only, like the rest of research/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from research import calibration  # noqa: E402
from research.metaculus_read_api import MetaculusReadClient, MetaculusReadError  # noqa: E402

BOT_USER_ID = 306913
BOT_USERNAME = "seergiii-bot"

#: MiniBench rounds run back to back every 14 days. A finished round is
#: renamed to "minibench-YYYY-MM-DD"; the live one is just "minibench".
MINIBENCH_EPOCH = date(2026, 8, 10)
MINIBENCH_DAYS = 14
#: Targets whose week of coverage is audited: the tournaments the bot plays
#: for prizes (the Cup is practice; its selection skips on purpose).
COVERAGE_KEYS = ("futureeval", "minibench", "minibench_prev", "market_pulse")


@dataclass(frozen=True)
class Target:
    key: str        # stable key in the state file
    label: str      # shown in the message
    project: str    # numeric id or slug


def targets(today: date) -> list[Target]:
    import tournaments

    rounds = (today - MINIBENCH_EPOCH).days // MINIBENCH_DAYS
    last_done = MINIBENCH_EPOCH + timedelta(days=MINIBENCH_DAYS * (rounds - 1))
    return [
        Target("futureeval", "FutureEval", str(tournaments.FUTUREEVAL.id)),
        Target("minibench", "MiniBench", "minibench"),
        Target("minibench_prev", f"MiniBench {last_done:%d/%m}",
               f"minibench-{last_done.isoformat()}"),
        Target("market_pulse", "Market Pulse", str(tournaments.MARKET_PULSE.id)),
        Target("cup", "Metaculus Cup", str(tournaments.METACULUS_CUP.id)),
    ]


# ------------------------------------------------------------- leaderboard


def project_id(client: MetaculusReadClient, project: str) -> int | None:
    if project.isdigit():
        return int(project)
    try:
        data = client.get_json(f"/projects/tournaments/{project}/")
    except MetaculusReadError:
        return None
    pid = data.get("id") if isinstance(data, dict) else None
    return int(pid) if isinstance(pid, int) else None


def _entry_user(entry: dict[str, Any]) -> tuple[Any, Any]:
    user = entry.get("user") or {}
    if isinstance(user, dict):
        return user.get("id"), user.get("username")
    return entry.get("user_id"), entry.get("username")


def standing_from(payload: Any) -> dict[str, Any] | None:
    """{rank, total, score} for the bot, or None when it is not listed, plus
    "prize" (the dollars the bot's row would take if the tournament ended now)
    when it has one, and "paid_ranks" and "paid_score" (the last position
    with a prize and its score) when anyone does -- read from the rows' own
    "prize" field.

    Defensive about shape: the entries list may sit under "entries" or
    "results", the bot may also be echoed as "userEntry", and rows Metaculus
    excludes from prizes (its own reference bots) do not count towards the
    total, matching what the page shows as numbered ranks.
    """
    if isinstance(payload, list):
        # The endpoint answers with every leaderboard of the project (seen
        # 2026-10-17: a one-element list); the primary one is what the page
        # shows.
        boards = [b for b in payload if isinstance(b, dict)]
        payload = next((b for b in boards if b.get("is_primary_leaderboard")),
                       boards[0] if boards else None)
    if not isinstance(payload, dict):
        return None
    entries = payload.get("entries") or payload.get("results") or []
    # The total is the last numbered position, as the page shows it: the
    # entries list also carries unranked and excluded rows (236 entries
    # against 136 positions on minibench-2026-09-21).
    ranks = [e.get("rank") for e in entries
             if isinstance(e, dict) and not e.get("excluded") and isinstance(e.get("rank"), int)]
    mine = None
    for e in entries:
        uid, name = _entry_user(e) if isinstance(e, dict) else (None, None)
        if uid == BOT_USER_ID or name == BOT_USERNAME:
            mine = e
            break
    if mine is None and isinstance(payload.get("userEntry"), dict):
        mine = payload["userEntry"]
    if mine is None or mine.get("rank") is None:
        return None
    score = mine.get("score")
    out = {
        "rank": int(mine["rank"]),
        "total": max(ranks) if ranks else None,
        "score": round(float(score), 1) if score is not None else None,
    }
    prize = mine.get("prize")
    if isinstance(prize, (int, float)) and prize > 0:
        out["prize"] = round(prize)
    paid = [e for e in entries
            if isinstance(e, dict) and not e.get("excluded") and isinstance(e.get("rank"), int)
            and isinstance(e.get("prize"), (int, float)) and e["prize"] > 0]
    if paid:
        last = max(paid, key=lambda e: e["rank"])
        out["paid_ranks"] = last["rank"]
        if isinstance(last.get("score"), (int, float)):
            out["paid_score"] = round(float(last["score"]), 1)
    return out


def fetch_standing(client: MetaculusReadClient, project: str) -> tuple[dict | None, str]:
    """(standing, note). The note says why there is none, for the log."""
    pid = project_id(client, project)
    if pid is None:
        return None, "project not found"
    try:
        payload = client.get_json(f"/leaderboards/project/{pid}/")
    except MetaculusReadError as exc:
        return None, f"leaderboard unavailable ({getattr(exc, 'status', None)})"
    standing = standing_from(payload)
    return standing, "ok" if standing else "bot not on leaderboard"


# ---------------------------------------------------------------- activity


def _parse(ts: Any) -> datetime | None:
    if ts in (None, ""):
        return None
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None


def _post_projects(post: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    projects = post.get("projects") or {}
    groups: Iterable[Any] = []
    if isinstance(projects, dict):
        groups = [projects.get("tournament") or [], projects.get("question_series") or [],
                  [projects.get("default_project")] if projects.get("default_project") else []]
    for group in groups:
        for p in group or []:
            if isinstance(p, dict):
                for k in ("id", "slug"):
                    if p.get(k) is not None:
                        out.add(str(p[k]))
    return out


def _questions(post: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(post.get("question"), dict):
        return [post["question"]]
    group = post.get("group_of_questions") or {}
    return [q for q in (group.get("questions") or []) if isinstance(q, dict)]


def activity(posts: list[dict[str, Any]], project_keys: set[str],
             since: datetime) -> dict[str, int]:
    """Questions forecast and resolved since ``since`` in one tournament."""
    forecast = resolved = 0
    for post in posts:
        if not (_post_projects(post) & project_keys):
            continue
        for q in _questions(post):
            latest = ((q.get("my_forecasts") or {}).get("latest") or {})
            started = _parse(latest.get("start_time"))
            if started and started >= since:
                forecast += 1
            done = _parse(q.get("actual_resolve_time"))
            if done and done >= since and q.get("resolution") not in (None, ""):
                resolved += 1
    return {"forecast": forecast, "resolved": resolved}


# ----------------------------------------------------------------- message


def _delta_rank(now: int, before: int | None) -> str:
    if before is None:
        return ""
    moved = before - now
    return " (=)" if moved == 0 else f" ({'▲' if moved > 0 else '▼'}{abs(moved)})"


def _delta_score(now: float | None, before: float | None) -> str:
    if now is None or before is None:
        return ""
    diff = round(now - before)
    return " (=)" if diff == 0 else f" ({'▲' if diff > 0 else '▼'}{abs(diff)})"


def _fmt_score(score: float | None) -> str:
    return "?" if score is None else f"{score:+.0f} pts"


def _active(row: dict[str, Any]) -> bool:
    act = row.get("activity") or {}
    return bool(act.get("forecast") or act.get("resolved"))


def _shown(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The tournaments the bot is playing, one row each. A live MiniBench
    round has no table until it ends, so MiniBench shows the last finished
    round instead while either of the two has activity."""
    by_key = {r["key"]: r for r in rows}
    live, done = by_key.get("minibench"), by_key.get("minibench_prev")
    out = []
    for row in rows:
        if row["key"] == "minibench_prev":
            continue
        if row["key"] == "minibench":
            if live.get("standing") and _active(live):
                out.append(live)
            elif done and (_active(live) or _active(done)):
                out.append(done)
            elif _active(live):
                out.append(live)
        elif _active(row):
            out.append(row)
    return out


def render(day: date, rows: list[dict[str, Any]], previous: dict[str, Any] | None) -> str:
    """Owner, 2026-11-02: active tournaments only, name, place and points.
    Coverage and calibration go to the log (build). Compares in positions
    and points, never in percent: scores go negative. A MiniBench round is
    its own table, so it is not compared with the round before."""
    prev = (previous or {}).get("standings", {})
    lines = [f"📊 Metaculus · {day:%d/%m}"]
    for row in _shown(rows):
        s = row.get("standing")
        if not s:
            lines.append(f"{row['label']}: sin clasificación aún")
            continue
        p = {} if row["key"].startswith("minibench") else prev.get(row["key"]) or {}
        total = f"/{s['total']}" if s.get("total") else ""
        prize = f" · 💰 {s['prize']} $" if s.get("prize") else ""
        lines.append(f"{row['label']}: puesto {s['rank']}{total}{_delta_rank(s['rank'], p.get('rank'))}"
                     f" · {_fmt_score(s.get('score'))}{_delta_score(s.get('score'), p.get('score'))}{prize}")
    return "\n".join(lines)


# -------------------------------------------------------------------- main


def coverage(client: MetaculusReadClient, project: str, since: datetime,
             until: datetime) -> dict[str, int]:
    """Questions of one tournament whose scheduled close fell in (since,
    until], and how many carry no forecast of the bot's: counts only."""
    from research import health_check  # it imports this module

    result = health_check.audit(client, project, until, since)
    return {"closed": result.closed, "missing": result.missing, "unchecked": result.unchecked}


def _closed_at(post: dict[str, Any], question: dict[str, Any] | None = None) -> datetime | None:
    """When the question (or the post) closed, falling back on the scheduled
    close: a group's post carries no actual_close_time of its own (45995 and
    46006, 2026-10-30), only its questions do."""
    for source in ((question or {}), post):
        for field in ("actual_close_time", "scheduled_close_time"):
            when = _parse(source.get(field))
            if when:
                return when
    return None


def _resolved_since_new_system(post: dict[str, Any]) -> bool:
    """A question of the post resolved, or the post says it resolved, and
    it closed after the current system started."""
    cutoff = calibration.NEW_SYSTEM_START
    for q in _questions(post):
        closed = _closed_at(post, q)
        if q.get("resolution") not in (None, "") and closed and closed >= cutoff:
            return True
    closed = _closed_at(post)
    return bool(post.get("resolved") and closed and closed >= cutoff)


def _fetch_details(client: MetaculusReadClient, posts: list[dict[str, Any]],
                   wanted: Callable[[dict[str, Any]], bool]) -> int:
    """Swap the wanted posts for their /posts/<id>/ version, in place; how
    many were read. The listing carries resolutions but not the bot's own
    forecasts (my_forecasts is null there). One request each, about 3 s."""
    detailed = 0
    for i, post in enumerate(posts):
        if not wanted(post):
            continue
        try:
            posts[i] = client.get_json(f"/posts/{post['id']}/")
            detailed += 1
        except MetaculusReadError:
            pass
    return detailed


def build(client: MetaculusReadClient, today: date, log: Callable[[str], None] = print
          ) -> tuple[list[dict[str, Any]], date, date]:
    week_end = today - timedelta(days=1)
    week_start = today - timedelta(days=7)
    since = datetime.combine(week_start, datetime.min.time(), tzinfo=timezone.utc)
    until = datetime.combine(today, datetime.min.time(), tzinfo=timezone.utc)
    posts = client.get_posts_forecasted_by(BOT_USER_ID)
    log(f"posts_forecasted_by_bot={len(posts)}")
    # Only the posts that can hold a forecast made this week: still open, or
    # closed since the week began.
    def this_week(post: dict[str, Any]) -> bool:
        closed = _closed_at(post)
        return post.get("status") == "open" or bool(closed and closed >= since)

    log(f"posts_detailed={_fetch_details(client, posts, this_week)}")
    rows = []
    for t in targets(today):
        standing, note = fetch_standing(client, t.project)
        keys = {t.project}
        pid = project_id(client, t.project) if not t.project.isdigit() else int(t.project)
        if pid is not None:
            keys.add(str(pid))
        act = activity(posts, keys, since)
        cov = None
        if t.key in COVERAGE_KEYS:
            try:
                cov = coverage(client, t.project, since, until)
            except Exception as exc:  # noqa: BLE001 - the rest of the report still goes
                log(f"coverage_failed target={t.key} reason={type(exc).__name__}")
        log(f"target={t.key} project={t.project} standing={standing} note={note} "
            f"activity={act} coverage={cov}")
        rows.append({"key": t.key, "label": t.label, "standing": standing, "activity": act,
                     "coverage": cov})
    return rows, week_start, week_end


def log_calibration(client: MetaculusReadClient, log: Callable[[str], None] = print
                    ) -> dict[str, Any]:
    """The current system's calibration, for the log only."""
    posts = client.get_posts_forecasted_by(BOT_USER_ID)
    log(f"posts_forecasted_by_bot={len(posts)}")
    log(f"posts_detailed={_fetch_details(client, posts, _resolved_since_new_system)}")
    # Which posts the calibration reads: post ids only (public).
    calibrated = sorted(p["id"] for p in posts if _resolved_since_new_system(p))
    log(f"calibration_posts n={len(calibrated)} ids={calibrated}")
    calib = calibration.summarise(q for post in posts for q in _questions(post))
    # Counts only: these logs are public.
    log(f"calibration binary={calib['binary']} multiple_choice={calib['multiple_choice']}"
        f" continuous={calib['continuous']} skipped={calib['skipped']}")
    for t in calib.get("not_current") or []:
        log("calibration_not_current " + " ".join(f"{k}={v}" for k, v in t.items()))
    for line in calibration.render(calib):
        log(line)
    return calib


def _shape(value: Any, depth: int = 0) -> Any:
    """Keys and types only, two levels deep, plus list lengths: enough to
    see how a payload is laid out without dumping it."""
    if depth > 2:
        return type(value).__name__
    if isinstance(value, dict):
        return {k: _shape(v, depth + 1) for k, v in list(value.items())[:40]}
    if isinstance(value, list):
        return [f"len={len(value)}", _shape(value[0], depth + 1)] if value else ["len=0"]
    return type(value).__name__


def probe(client: MetaculusReadClient, today: date) -> None:
    """Print the layout of the payloads this report reads (dry runs only)."""
    for t in targets(today):
        pid = project_id(client, t.project)
        print(f"PROBE project {t.project} -> id {pid}")
        if pid is None:
            continue
        try:
            payload = client.get_json(f"/leaderboards/project/{pid}/")
        except MetaculusReadError as exc:
            print(f"PROBE leaderboard {pid}: error status={getattr(exc, 'status', None)}")
            continue
        print(f"PROBE leaderboard {pid} shape: {json.dumps(_shape(payload))[:1500]}")
        entries = (payload.get("entries") or payload.get("results") or []) if isinstance(payload, dict) else []
        mine = [e for e in entries if BOT_USERNAME in json.dumps(e)]
        print(f"PROBE leaderboard {pid} bot rows: {json.dumps(mine)[:600]}")
    posts = client.get_posts_forecasted_by(BOT_USER_ID)
    if posts:
        print(f"PROBE post shape: {json.dumps(_shape(posts[0]))[:2500]}")
        q = (_questions(posts[0]) or [{}])[0]
        print(f"PROBE question keys: {sorted(q.keys())}")
        print(f"PROBE my_forecasts: {json.dumps(q.get('my_forecasts'))[:400]}")
        print(f"PROBE projects: {json.dumps(posts[0].get('projects'))[:600]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--state", help="last week's JSON; rewritten unless --dry-run")
    ap.add_argument("--out", help="where to write the message text")
    ap.add_argument("--calibration", action="store_true",
                    help="log the calibration instead of building the message")
    ap.add_argument("--dry-run", action="store_true", help="do not update --state")
    args = ap.parse_args(argv)
    if not args.calibration and not (args.state and args.out):
        ap.error("--state and --out are required to build the message")

    token = os.environ.get("METACULUS_TOKEN", "")
    client = MetaculusReadClient(token)
    if args.calibration:
        log_calibration(client)
        return 0
    today = datetime.now(timezone.utc).date()
    if args.dry_run:
        probe(client, today)
    rows, _week_start, week_end = build(client, today)

    previous = None
    if os.path.exists(args.state):
        with open(args.state, encoding="utf-8") as handle:
            previous = json.load(handle)
    message = render(today, rows, previous)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(message + "\n")
    print(message)

    if not args.dry_run:
        state = {"week_end": week_end.isoformat(),
                 "standings": {r["key"]: r["standing"] for r in rows if r["standing"]}}
        with open(args.state, "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
