"""The Monday WhatsApp report: standings, weekly activity, and the message.

Pure functions only; the Metaculus calls go through MetaculusReadClient,
whose GET-only guarantee is tested elsewhere.
"""

from __future__ import annotations

import io
import os
import unittest
from datetime import date, datetime, timezone
from unittest import mock

from research import weekly_report as wr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def entry(rank, score, uid=1, name="someone", excluded=False):
    return {"rank": rank, "score": score, "excluded": excluded,
            "user": {"id": uid, "username": name}}


class StandingTests(unittest.TestCase):
    def test_finds_the_bot_and_counts_only_ranked_rows(self):
        payload = {"entries": [
            entry(None, 900, name="metac-autocast", excluded=True),
            entry(1, 783.2), entry(2, 700),
            entry(3, 66.94, uid=wr.BOT_USER_ID, name=wr.BOT_USERNAME),
            entry(None, -5),  # listed but unranked: not a position
        ]}
        self.assertEqual(wr.standing_from(payload), {"rank": 3, "total": 3, "score": 66.9})

    def test_matches_by_username_too(self):
        payload = {"entries": [entry(5, -13, uid=None, name=wr.BOT_USERNAME)]}
        self.assertEqual(wr.standing_from(payload)["rank"], 5)

    def test_falls_back_to_user_entry(self):
        payload = {"entries": [entry(1, 10)], "userEntry": {"rank": 59, "score": 67}}
        self.assertEqual(wr.standing_from(payload)["rank"], 59)

    def test_a_list_of_leaderboards_uses_the_primary_one(self):
        """The real endpoint answers with a list (seen 2026-10-17)."""
        payload = [
            {"is_primary_leaderboard": False, "entries": [entry(9, 1, uid=wr.BOT_USER_ID)]},
            {"is_primary_leaderboard": True, "entries": [entry(1, 783), entry(2, 700)],
             "userEntry": {"rank": 59, "score": 67.2, "user": {"id": wr.BOT_USER_ID}}},
        ]
        self.assertEqual(wr.standing_from(payload), {"rank": 59, "total": 2, "score": 67.2})

    def test_prize_money_is_read_from_the_rows(self):
        rows = [dict(entry(1, 10), prize=500), dict(entry(2, 11), prize=120),
                dict(entry(3, 5, uid=wr.BOT_USER_ID), prize=0), entry(4, 1)]
        s = wr.standing_from({"entries": rows})
        self.assertEqual((s["rank"], s.get("prize"), s["paid_ranks"]), (3, None, 2))
        self.assertEqual(s["paid_score"], 11.0)
        rows[2]["prize"] = 37.6
        s = wr.standing_from({"entries": rows})
        self.assertEqual(s["prize"], 38)
        row = {"key": "futureeval", "label": "FutureEval", "standing": s,
               "activity": {"forecast": 1}}
        self.assertIn("💰 38 $", wr.render(date(2026, 11, 2), [row], None))

    def test_an_empty_leaderboard_is_none(self):
        self.assertIsNone(wr.standing_from([{"is_primary_leaderboard": True, "entries": []}]))

    def test_absent_or_unranked_is_none(self):
        self.assertIsNone(wr.standing_from({"entries": [entry(1, 10)]}))
        self.assertIsNone(wr.standing_from(None))
        self.assertIsNone(wr.standing_from({"entries": [entry(None, 3, uid=wr.BOT_USER_ID)]}))


class ActivityTests(unittest.TestCase):
    SINCE = datetime(2026, 10, 12, tzinfo=timezone.utc)

    def post(self, forecast_at=None, resolved_at=None, resolution="yes", project="33121"):
        q = {"my_forecasts": {"latest": {"start_time": forecast_at}},
             "actual_resolve_time": resolved_at, "resolution": resolution}
        return {"projects": {"tournament": [{"id": int(project) if project.isdigit() else 0,
                                              "slug": project}]}, "question": q}

    def test_counts_this_weeks_forecasts_and_resolutions(self):
        posts = [
            self.post("2026-10-13T10:00:00Z", "2026-10-15T00:00:00Z"),
            self.post(1760400000.0),            # epoch seconds, 2025: too old
            self.post("2026-10-01T10:00:00Z", "2026-10-01T00:00:00Z"),
            self.post("2026-10-14T10:00:00Z", project="33108"),  # other tournament
        ]
        self.assertEqual(wr.activity(posts, {"33121"}, self.SINCE),
                         {"forecast": 1, "resolved": 1})

    def test_unresolved_close_is_not_a_resolution(self):
        posts = [self.post(None, "2026-10-15T00:00:00Z", resolution=None)]
        self.assertEqual(wr.activity(posts, {"33121"}, self.SINCE)["resolved"], 0)

    def test_group_posts_count_each_subquestion(self):
        q = {"my_forecasts": {"latest": {"start_time": "2026-10-13T00:00:00Z"}}}
        post = {"projects": {"tournament": [{"slug": "market-pulse-26q4"}]},
                "group_of_questions": {"questions": [q, q, q]}}
        self.assertEqual(wr.activity([post], {"market-pulse-26q4"}, self.SINCE)["forecast"], 3)


class CalibrationPostTests(unittest.TestCase):
    def test_a_group_post_is_read_by_its_questions_close(self):
        group = {"id": 900010, "actual_close_time": None, "group_of_questions": {"questions": [
            {"resolution": "37", "actual_close_time": "2026-10-20T00:00:00Z"},
            {"resolution": None, "scheduled_close_time": "2026-12-01T00:00:00Z"}]}}
        self.assertTrue(wr._resolved_since_new_system(group))
        group["group_of_questions"]["questions"][0]["actual_close_time"] = "2026-10-01T00:00:00Z"
        self.assertFalse(wr._resolved_since_new_system(group))

    def test_the_posts_resolved_flag_counts_when_questions_lack_a_resolution(self):
        post = {"id": 900011, "resolved": True, "actual_close_time": "2026-10-20T12:00:00Z",
                "question": {"type": "binary"}}
        self.assertTrue(wr._resolved_since_new_system(post))
        post["resolved"] = False
        self.assertFalse(wr._resolved_since_new_system(post))


class MessageTests(unittest.TestCase):
    DAY = date(2026, 11, 2)
    FE = {"key": "futureeval", "label": "FutureEval",
          "standing": {"rank": 41, "total": 180, "score": 85.0, "paid_ranks": 100, "paid_score": 50.0},
          "activity": {"forecast": 7, "resolved": 2}, "coverage": {"closed": 7, "missing": 0}}
    MP = {"key": "market_pulse", "label": "Market Pulse", "standing": {"rank": 9, "total": 90, "score": 5.0},
          "activity": {"forecast": 0, "resolved": 0}}
    LIVE = {"key": "minibench", "label": "MiniBench", "standing": None,
            "activity": {"forecast": 3, "resolved": 0}}
    DONE = {"key": "minibench_prev", "label": "MiniBench 19/10",
            "standing": {"rank": 54, "total": 284, "score": 317.5, "prize": 12},
            "activity": {"forecast": 0, "resolved": 0}}

    def test_one_short_line_per_tournament(self):
        prev = {"standings": {"futureeval": {"rank": 53, "total": 175, "score": 25.0}}}
        self.assertEqual(wr.render(self.DAY, [self.FE], prev),
                         "📊 Metaculus · 02/11\nFutureEval: puesto 41/180 (▲12) · +85 pts (▲60)")

    def test_a_drop_shows_down_arrows(self):
        prev = {"standings": {"futureeval": {"rank": 30, "score": 120.0}}}
        msg = wr.render(self.DAY, [self.FE], prev)
        self.assertIn("(▼11)", msg)
        self.assertIn("(▼35)", msg)

    def test_a_tournament_without_activity_this_week_is_left_out(self):
        self.assertNotIn("Market Pulse", wr.render(self.DAY, [self.FE, self.MP], None))

    def test_minibench_shows_the_last_finished_round_with_its_prize_and_no_comparison(self):
        prev = {"standings": {"minibench_prev": {"rank": 147, "total": 211, "score": -63.1}}}
        msg = wr.render(self.DAY, [self.LIVE, self.DONE], prev)
        self.assertEqual(msg.splitlines()[1:], ["MiniBench 19/10: puesto 54/284 · +318 pts · 💰 12 $"])

    def test_a_tournament_being_played_without_a_table_says_so(self):
        msg = wr.render(self.DAY, [{**self.LIVE}], None)
        self.assertIn("MiniBench: sin clasificación aún", msg)

    def test_nothing_about_coverage_or_activity_goes_in_the_message(self):
        msg = wr.render(self.DAY, [self.FE], None)
        for word in ("cobertura", "pronosticadas", "Calibración", "cobran"):
            self.assertNotIn(word, msg)


class CoverageTests(unittest.TestCase):
    """Roadmap A12: the week's coverage per prize tournament, from the same
    audit the daily health check runs. Synthetic posts (ids in the 900000s)."""

    TODAY = date(2026, 10, 26)

    class Client:
        """iter_posts and get_json, as MetaculusReadClient has them."""

        def __init__(self):
            self.params = []

        def iter_posts(self, params, max_pages=200):
            self.params.append(params["tournaments"])
            closes = datetime(2026, 10, 22, 12, tzinfo=timezone.utc)
            old = datetime(2026, 10, 18, 12, tzinfo=timezone.utc)
            q = lambda qid, when: {"id": qid, "status": "closed", "my_forecasts": None,
                                   "scheduled_close_time": when.isoformat(),
                                   "actual_close_time": when.isoformat()}
            return iter([{"id": 900501, "status": "closed", "question": q(501, closes)},
                         {"id": 900502, "status": "closed", "question": q(502, closes)},
                         {"id": 900503, "status": "closed", "question": q(503, old)}])

        def get_json(self, path, params=None):
            post_id = int(path.strip("/").split("/")[-1])
            mine = {"latest": None, "history": []} if post_id == 900501 else \
                {"latest": {"start_time": 1}, "history": [{}]}
            return {"id": post_id, "question": {"id": post_id - 900000, "my_forecasts": mine}}

    def test_the_week_is_audited_for_each_prize_tournament(self):
        client = self.Client()
        since = datetime(2026, 10, 19, tzinfo=timezone.utc)
        until = datetime(2026, 10, 26, tzinfo=timezone.utc)
        self.assertEqual(wr.coverage(client, "33121", since, until),
                         {"closed": 2, "missing": 1, "unchecked": 0})

    def test_build_audits_the_prize_tournaments_only(self):
        client = self.Client()
        client.get_posts_forecasted_by = lambda user_id: []
        with mock.patch.object(wr, "fetch_standing", return_value=(None, "stub")), \
                mock.patch.object(wr, "project_id", return_value=None):
            rows, _start, _end = wr.build(client, self.TODAY, log=lambda _line: None)
        audited = {r["key"] for r in rows if r["coverage"] is not None}
        self.assertEqual(audited, set(wr.COVERAGE_KEYS))
        self.assertEqual(len(client.params), len(wr.COVERAGE_KEYS))


class DetailFetchTests(unittest.TestCase):
    """Each detailed post costs about 3 s. The message must not wait for the
    calibration's, which grow every week (349 on 2026-12-14; the 20 minutes of
    the job ran out on 7 and 21 December and nothing was sent)."""

    TODAY = date(2026, 12, 21)

    def client(self):
        def post(pid, status, closed, resolution=None):
            return {"id": pid, "status": status, "actual_close_time": closed,
                    "question": {"id": pid, "type": "binary", "resolution": resolution,
                                 "actual_close_time": closed}}

        client = mock.Mock()
        client.get_posts_forecasted_by.return_value = [
            post(900601, "open", None),
            post(900602, "closed", "2026-12-16T00:00:00Z"),
            post(900603, "resolved", "2026-11-10T00:00:00Z", "yes"),
        ]
        client.get_json.side_effect = lambda path: {
            "id": int(path.strip("/").split("/")[-1]), "resolved": True,
            "actual_close_time": "2026-11-10T00:00:00Z"}
        return client

    def fetched(self, client):
        return [call.args[0] for call in client.get_json.call_args_list]

    def test_the_message_reads_only_this_weeks_posts(self):
        client = self.client()
        with mock.patch.object(wr, "targets", return_value=[]):
            wr.build(client, self.TODAY, log=lambda _line: None)
        self.assertEqual(self.fetched(client), ["/posts/900601/", "/posts/900602/"])

    def test_the_calibration_reads_the_resolved_posts(self):
        client = self.client()
        wr.log_calibration(client, log=lambda _line: None)
        self.assertEqual(self.fetched(client), ["/posts/900603/"])


class TargetTests(unittest.TestCase):
    def test_previous_minibench_round_slug(self):
        keys = {t.key: t.project for t in wr.targets(date(2026, 10, 19))}
        self.assertEqual(keys["minibench_prev"], "minibench-2026-10-05")
        self.assertEqual(keys["minibench"], "minibench")

    def test_every_tournament_the_bot_plays_is_reported(self):
        import tournaments

        projects = {t.project for t in wr.targets(date(2026, 10, 19))}
        for p in tournaments.ALL:
            self.assertIn(str(p.id), projects)


class WiringTests(unittest.TestCase):
    def read(self, *parts):
        with io.open(os.path.join(ROOT, *parts), encoding="utf-8") as h:
            return h.read()

    def test_per_question_alerts_are_gone_from_main(self):
        self.assertNotIn("handle_run(", self.read("main.py"))

    def test_the_failure_alert_stays(self):
        self.assertIn("Notify WhatsApp on workflow failure",
                      self.read(".github", "workflows", "run_bot_on_tournament.yaml"))

    def test_the_report_workflow_is_manual_read_only_and_never_forecasts(self):
        import yaml

        wf = yaml.safe_load(self.read(".github", "workflows", "weekly_report.yaml"))
        triggers = wf.get(True) or wf.get("on")
        self.assertEqual(set(triggers), {"workflow_dispatch"})
        self.assertEqual(wf["permissions"], {"contents": "read"})
        src = self.read(".github", "workflows", "weekly_report.yaml")
        self.assertNotIn("main.py", src)
        self.assertNotIn("poetry install", src)

    def test_the_numbers_and_the_message_are_kept_before_whatsapp_can_fail(self):
        """CallMeBot answered 403 to every report from 2026-11-02 on; the step
        failed first, so the numbers were never saved either."""
        import yaml

        jobs = yaml.safe_load(self.read(".github", "workflows", "weekly_report.yaml"))["jobs"]
        names = [s.get("name") for s in jobs["report"]["steps"]]
        send = names.index("Send on WhatsApp")
        self.assertLess(names.index("Save this week's numbers"), send)
        self.assertLess(names.index("Keep the message for gl65"), send)

    def test_the_calibration_is_its_own_job_after_the_report(self):
        import yaml

        jobs = yaml.safe_load(self.read(".github", "workflows", "weekly_report.yaml"))["jobs"]
        self.assertEqual(jobs["calibration"]["needs"], "report")
        self.assertIn("--calibration", str(jobs["calibration"]["steps"]))
        self.assertNotIn("--calibration", str(jobs["report"]["steps"]))
