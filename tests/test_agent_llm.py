"""The agent pilot: Opus with web search and fetch takes one of each FutureEval
question's forecasts (backtest/agent_llm.py), within a cap (spend.py).

No network: the Anthropic client is a fake. Every question is synthetic.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as Q
from unittest import mock

import spend
from tests._real_forecasting_tools import real_forecasting_tools

with real_forecasting_tools():
    from backtest import agent_llm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOW = datetime(2026, 12, 11, 12, tzinfo=timezone.utc)


def usage(uncached=20000, read=0, out=3000, searches=2):
    return Q(input_tokens=uncached, cache_creation_input_tokens=0, cache_read_input_tokens=read,
             output_tokens=out, server_tool_use=Q(web_search_requests=searches))


def reply(blocks, stop="end_turn", **tokens):
    return Q(content=blocks, stop_reason=stop, usage=usage(**tokens))


def text(t):
    return Q(type="text", text=t)


class FakeAnthropic:
    def __init__(self, replies):
        self.replies, self.requests, self.kwargs = list(replies), [], None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    @property
    def beta(self):
        return Q(messages=Q(create=self.create))

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        result = self.replies.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class LedgerCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "ledger.jsonl")
        self.env = mock.patch.dict(os.environ, {
            "SPEND_LEDGER_PATH": self.path, "GITHUB_RUN_ID": "r1", "CLAUDE_BUDGET_USD": "100",
            "CLAUDE_BUDGET_CYCLE_DAY": "27", "SPEND_THROTTLE_AT": "1.0"})
        self.env.start()
        os.environ.pop("AGENT_FORECASTER", None)
        os.environ.pop("AGENT_FORECASTER_MAX_USD", None)

    def tearDown(self):
        self.env.stop()
        self.dir.cleanup()

    def write(self, *lines):
        with open(self.path, "a", encoding="utf-8") as handle:
            for line in lines:
                handle.write(json.dumps(line) + "\n")

    def start(self, when=NOW - timedelta(days=30)):
        """The ledger's history marker (spend.history_start)."""
        self.write({"t": when.isoformat(), "kind": "start", "usd": 0.0})

    def line(self, usd, phase="forecast", when=NOW - timedelta(days=10)):
        return {"t": when.isoformat(), "run": "r0", "tour": "futureeval", "q": 1,
                "phase": phase, "provider": "anthropic", "model": "claude-opus-5-6",
                "in": 1, "out": 1, "searches": 0, "usd": usd}


class AgentLlmTests(LedgerCase):
    def invoke(self, fake, llm=None, prompt="the prompt"):
        llm = llm or agent_llm.AgentLlm()
        with mock.patch("anthropic.AsyncAnthropic", fake):
            return asyncio.run(llm.invoke(prompt))

    def test_one_request_with_search_and_fetch_tools_at_high_effort(self):
        fake = FakeAnthropic([reply([text("Checked. Probability: 61%")])])
        out = self.invoke(fake)
        self.assertEqual(out, "Checked. Probability: 61%")
        request = fake.requests[0]
        self.assertEqual(request["model"], "claude-opus-5-6")
        self.assertEqual(request["output_config"], {"effort": "high"})
        self.assertEqual(request["thinking"], {"type": "adaptive"})
        kinds = {t["name"]: t for t in request["tools"]}
        self.assertEqual(kinds["web_search"]["type"], "web_search_20260209")
        self.assertEqual(kinds["web_search"]["max_uses"], agent_llm.SEARCHES)
        self.assertEqual(kinds["web_fetch"]["type"], "web_fetch_20260209")
        self.assertEqual(kinds["web_fetch"]["max_content_tokens"], agent_llm.FETCH_TOKENS)
        self.assertEqual(kinds["code_execution"]["type"], agent_llm.CODE_EXECUTION)
        self.assertNotIn("container", request)
        for check in ("The resolution source", "News from the last two weeks",
                      "The base rate", "The case for the outcome you currently find less likely",
                      "keep searching until", "Wayback Machine", "code execution",
                      "write your model out", "plausible amount", "favoured option"):
            self.assertIn(check, request["system"])
        self.assertNotIn("Stop searching once", request["system"])
        self.assertGreaterEqual(agent_llm.SEARCHES, 8)
        self.assertEqual(request["messages"], [{"role": "user", "content": "the prompt"}])

    def test_its_spend_is_recorded_under_the_agent_phase(self):
        fake = FakeAnthropic([reply([text("Probability: 61%")], uncached=50000, out=4000,
                                    searches=3)])
        self.invoke(fake)
        (line,) = spend.load(self.path)
        self.assertEqual(line["phase"], spend.AGENT)
        self.assertEqual(line["searches"], 3)
        # 50k in at $4/M, 4k out at $20/M, 3 searches at $0.01.
        self.assertAlmostEqual(line["usd"], 0.2 + 0.08 + 0.03, places=6)

    def test_a_paused_turn_is_resumed_with_everything_so_far(self):
        first = [text("Looking."), Q(type="server_tool_use", name="web_search")]
        fake = FakeAnthropic([reply(first, stop="pause_turn"),
                              reply([text("Probability: 30%")])])
        out = self.invoke(fake)
        self.assertEqual(len(fake.requests), 2)
        self.assertEqual(fake.requests[1]["messages"][-1], {"role": "assistant", "content": first})
        self.assertTrue(out.endswith("Probability: 30%"))

    def test_a_resumed_turn_keeps_its_code_container(self):
        first = Q(content=[text("Computing.")], stop_reason="pause_turn", usage=usage(),
                  container=Q(id="cntr_1"))
        fake = FakeAnthropic([first, reply([text("Probability: 30%")])])
        self.invoke(fake)
        self.assertNotIn("container", fake.requests[0])
        self.assertEqual(fake.requests[1]["container"], "cntr_1")

    def test_the_prompt_gets_wayback_links_for_its_first_pages(self):
        prompt = ("Resolves per https://example.gov/data/series.csv and "
                  "https://www.metaculus.com/questions/1/ and https://news.example.com/a, "
                  "https://example.gov/data/series.csv again, https://b.example.org/x "
                  "and https://c.example.org/y.")
        links = agent_llm.wayback_links(prompt)
        self.assertEqual(len(links), agent_llm.WAYBACK_URLS)
        self.assertIn("url=https%3A%2F%2Fexample.gov%2Fdata%2Fseries.csv&", links[0])
        self.assertIn("news.example.com", links[1])
        self.assertTrue(all("metaculus" not in l and "c.example.org" not in l for l in links))
        fake = FakeAnthropic([reply([text("Probability: 30%")])])
        self.invoke(fake, prompt=prompt)
        sent = fake.requests[0]["messages"][0]["content"]
        self.assertTrue(sent.startswith(prompt))
        self.assertIn(links[0], sent)
        self.assertEqual(agent_llm.with_wayback("no links here"), "no links here")

    def test_an_angle_is_added_to_the_system_prompt(self):
        fake = FakeAnthropic([reply([text("Probability: 30%")])])
        llm = agent_llm.AgentLlm()
        with mock.patch("anthropic.AsyncAnthropic", fake):
            asyncio.run(llm.invoke("p", angle=1))
        self.assertTrue(fake.requests[0]["system"].endswith(agent_llm.ANGLES[1]))

    def test_a_refusal_or_no_text_raises(self):
        for blocks, stop in (([text("no")], "refusal"), ([], "end_turn")):
            with self.subTest(stop=stop):
                with self.assertRaises(RuntimeError):
                    self.invoke(FakeAnthropic([reply(blocks, stop=stop)]))

    def test_a_closed_gate_raises_before_any_request(self):
        fake = FakeAnthropic([])
        with self.assertRaises(RuntimeError):
            self.invoke(fake, agent_llm.AgentLlm(gate=lambda: False))
        self.assertEqual(fake.requests, [])

    def test_the_log_carries_counts_never_the_answer(self):
        fake = FakeAnthropic([reply([text("secret reasoning. Probability: 61%")])])
        with self.assertLogs(agent_llm.logger, level="INFO") as logs:
            self.invoke(fake)
        joined = "\n".join(logs.output)
        self.assertIn("agent_llm model=claude-opus-5-6", joined)
        self.assertNotIn("secret", joined)
        self.assertNotIn("61%", joined)


class FakeLlm:
    def __init__(self, answer, fail=False):
        self.answer, self.fail, self.prompts, self.angles = answer, fail, [], []

    async def invoke(self, prompt, system_prompt=None, **kwargs):
        self.prompts.append(prompt)
        self.angles.append(kwargs.get("angle"))
        await asyncio.sleep(0)
        if self.fail:
            raise RuntimeError("down")
        return self.answer


class RouterTests(unittest.TestCase):
    def router(self, agent, base, seen, samples=1):
        with mock.patch.object(agent_llm.GeneralLlm, "__init__", lambda *a, **k: None):
            return agent_llm.AgentRouter(agent, Q(model="m", litellm_kwargs={}, allowed_tries=1,
                                                  invoke=base.invoke), seen, samples=samples)

    def test_one_of_a_questions_forecasts_is_the_agents(self):
        agent, base, seen = FakeLlm("agent"), FakeLlm("base"), {}

        async def five():
            return await asyncio.gather(*[self.router(agent, base, seen).invoke("q1")
                                          for _ in range(5)])

        self.assertEqual(sorted(asyncio.run(five())), ["agent"] + ["base"] * 4)
        self.assertEqual(asyncio.run(self.router(agent, base, seen).invoke("q2")), "agent")
        self.assertEqual(agent.angles, [None, None])

    def test_in_the_sprint_three_forecasts_are_the_agents_each_from_its_angle(self):
        agent, base, seen = FakeLlm("agent"), FakeLlm("base"), {}

        async def five():
            return await asyncio.gather(*[self.router(agent, base, seen, samples=3).invoke("q1")
                                          for _ in range(5)])

        self.assertEqual(sorted(asyncio.run(five())), ["agent"] * 3 + ["base"] * 2)
        self.assertEqual(sorted(agent.angles), [0, 1, 2])

    def test_a_failed_agent_hands_the_forecast_to_the_usual_forecaster(self):
        agent, base = FakeLlm("agent", fail=True), FakeLlm("base")
        with self.assertLogs(agent_llm.logger, level="WARNING"):
            self.assertEqual(asyncio.run(self.router(agent, base, {}).invoke("q")), "base")
        self.assertEqual(base.prompts, ["q"])

    def test_the_log_names_the_post(self):
        agent, base = FakeLlm("agent"), FakeLlm("base")

        async def one():
            with spend.question(Q(id_of_post=46950)):
                return await self.router(agent, base, {}).invoke("q")

        with self.assertLogs(agent_llm.logger, level="INFO") as logs:
            self.assertEqual(asyncio.run(one()), "agent")
        self.assertIn("agent_forecast ok=1 post=46950", "\n".join(logs.output))


class CapTests(LedgerCase):
    def setUp(self):
        super().setUp()
        self.start()

    def test_on_in_futureeval_and_test_only(self):
        self.write(self.line(5.0))
        self.assertEqual(spend.agent_forecaster(NOW, "futureeval"), spend.AGENT_MAX_USD)
        self.assertEqual(spend.agent_forecaster(NOW, "test"), spend.AGENT_MAX_USD)
        for tour in ("minibench", "market_pulse", "market_pulse_early", "cup"):
            self.assertIsNone(spend.agent_forecaster(NOW, tour), tour)

    def test_the_variable_turns_it_off(self):
        self.write(self.line(5.0))
        with mock.patch.dict(os.environ, {"AGENT_FORECASTER": "off"}):
            self.assertIsNone(spend.agent_forecaster(NOW, "futureeval"))

    def test_off_once_the_cycles_agent_spend_reaches_the_cap(self):
        self.write(self.line(5.0), self.line(14.0, phase=spend.AGENT))
        self.assertIsNotNone(spend.agent_forecaster(NOW, "futureeval"))
        self.write(self.line(1.5, phase=spend.AGENT))
        self.assertIsNone(spend.agent_forecaster(NOW, "futureeval"))

    def test_last_cycles_spend_does_not_count(self):
        self.write(self.line(5.0), self.line(30.0, phase=spend.AGENT, when=NOW - timedelta(days=20)))
        self.assertIsNotNone(spend.agent_forecaster(NOW, "futureeval"))

    def test_off_without_a_ledger_history_or_over_budget(self):
        os.remove(self.path)
        self.write(self.line(5.0))
        self.assertIsNone(spend.agent_forecaster(NOW, "futureeval"))
        self.assertIsNotNone(spend.agent_forecaster(NOW, "test"))
        self.start()
        self.write(self.line(101.0))
        self.assertIsNone(spend.agent_forecaster(NOW, "futureeval"))

    def test_the_room_check_is_read_before_each_call(self):
        self.write(self.line(14.9, phase=spend.AGENT, when=datetime.now(timezone.utc)))
        self.assertTrue(spend.agent_room(15.0))
        self.write(self.line(0.2, phase=spend.AGENT, when=datetime.now(timezone.utc)))
        self.assertFalse(spend.agent_room(15.0))


SPRINT = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)


class SprintTests(LedgerCase):
    """FutureEval's final sprint (spend.final_sprint): 27 Dec to 6 Jan."""

    def setUp(self):
        super().setUp()
        os.environ.pop("FINAL_SPRINT", None)
        self.start(SPRINT - timedelta(days=60))

    def fe(self, usd, when=SPRINT - timedelta(days=1), phase="forecast", tour="futureeval"):
        line = self.line(usd, phase=phase, when=when)
        line["tour"] = tour
        return line

    def test_only_between_the_renewal_and_the_close(self):
        for when, on in ((datetime(2026, 12, 26, 23, tzinfo=timezone.utc), False),
                         (datetime(2026, 12, 27, 0, 1, tzinfo=timezone.utc), True),
                         (datetime(2027, 1, 6, 23, tzinfo=timezone.utc), True),
                         (datetime(2027, 1, 7, 0, 1, tzinfo=timezone.utc), False)):
            with self.subTest(when=when):
                self.assertEqual(spend.final_sprint(when, "futureeval") is not None, on)
                self.assertEqual(spend.agent_samples(when, "futureeval"),
                                 spend.SPRINT_AGENT_SAMPLES if on else 1)

    def test_fewer_agent_samples_while_the_money_goes_faster_than_the_days(self):
        # SPRINT is 3.5 days in, 7.5 from the close: one sample fewer from
        # 0.375 days ahead of an even spend, two fewer from 1.125.
        for phase, cap in ((spend.AGENT, spend.SPRINT_AGENT_MAX_USD),
                           ("research", spend.SPRINT_MAX_USD)):
            for lead, samples in ((-2.0, 3), (0.3, 3), (0.5, 2), (1.0, 2), (1.3, 1), (4.0, 1)):
                with self.subTest(phase=phase, lead=lead):
                    os.remove(self.path)
                    self.start(SPRINT - timedelta(days=60))
                    self.write(self.fe((3.5 + lead) * cap / 11, phase=phase))
                    self.assertEqual(spend.agent_samples(SPRINT, "futureeval"), samples)

    def test_agent_spend_before_the_sprint_does_not_count_against_its_pace(self):
        self.write(self.fe(14.0, phase=spend.AGENT, when=spend.SPRINT_FROM - timedelta(hours=1)))
        self.assertEqual(spend.agent_samples(SPRINT, "futureeval"), spend.SPRINT_AGENT_SAMPLES)

    def test_an_unreadable_ledger_leaves_one_agent_sample(self):
        with mock.patch.object(spend, "final_sprint", return_value=40.0), \
                mock.patch.object(spend, "load", side_effect=OSError("gone")):
            self.assertEqual(spend.agent_samples(SPRINT, "futureeval"), 1)

    def test_the_agent_lasts_until_the_close(self):
        # Figures of 2026-12-23: $0.39 an agent call and, for the rest of the
        # question, $0.30 with Opus or $0.42 with Fable. At four questions a
        # day the last day's still get the agent, and nearly all the rest do.
        for rest in (0.30, 0.42):
            with self.subTest(rest=rest):
                os.remove(self.path)
                self.start(SPRINT - timedelta(days=60))
                when, used = spend.SPRINT_FROM + timedelta(hours=1), []
                while when < spend.SPRINT_UNTIL:
                    on = spend.agent_forecaster(when, "futureeval") is not None
                    n = spend.agent_samples(when, "futureeval") if on else 0
                    used.append((when, n))
                    self.write(self.fe(0.39 * n, phase=spend.AGENT, when=when),
                               self.fe(rest, when=when))
                    when += timedelta(hours=6)
                last = [n for at, n in used if at >= spend.SPRINT_UNTIL - timedelta(days=1)]
                self.assertTrue(any(last), used)
                self.assertGreater(sum(n > 0 for _, n in used), 0.9 * len(used))
                self.assertGreater(sum(n for _, n in used), 1.2 * len(used))

    def test_only_futureeval_and_test(self):
        self.assertIsNotNone(spend.final_sprint(SPRINT, "test"))
        for tour in ("minibench", "market_pulse", "cup"):
            self.assertIsNone(spend.final_sprint(SPRINT, tour), tour)
            self.assertEqual(spend.agent_samples(SPRINT, tour), 1)

    def test_off_by_variable_over_budget_or_at_its_cap(self):
        with mock.patch.dict(os.environ, {"FINAL_SPRINT": "off"}):
            self.assertIsNone(spend.final_sprint(SPRINT, "futureeval"))
        # FutureEval spend before the sprint and in other tournaments does not count.
        self.write(self.fe(30.0, when=spend.SPRINT_FROM - timedelta(days=1)),
                   self.fe(30.0, tour="minibench"),
                   self.fe(spend.SPRINT_MAX_USD - 1))
        self.assertIsNotNone(spend.final_sprint(SPRINT, "futureeval"))
        self.write(self.fe(1.0))
        self.assertIsNone(spend.final_sprint(SPRINT, "futureeval"))
        self.assertIsNotNone(spend.final_sprint(SPRINT, "test"))

    def test_off_over_budget(self):
        self.write(self.fe(100.0, tour="minibench"))
        self.assertIsNone(spend.final_sprint(SPRINT, "futureeval"))

    def test_off_without_a_ledger_history(self):
        os.remove(self.path)
        self.assertIsNone(spend.final_sprint(SPRINT, "futureeval"))
        self.assertIsNotNone(spend.final_sprint(SPRINT, "test"))

    def test_futureeval_keeps_five_forecasts_and_the_agent_its_cap_at_any_pace(self):
        # Three days into the cycle with $60 spent: a pace far over the budget.
        self.write(self.fe(60.0, tour="minibench"))
        self.assertEqual(spend.prize_forecasts(SPRINT, "futureeval"), spend.WIDE_FORECASTS)
        self.assertEqual(spend.prize_forecasts(SPRINT, "market_pulse"),
                         spend.WIDE_FORECASTS_TIGHT)
        self.assertEqual(spend.agent_forecaster(SPRINT, "futureeval"), spend.SPRINT_AGENT_MAX_USD)
        self.assertIsNone(spend.agent_forecaster(SPRINT, "minibench"))
        self.write(self.fe(spend.SPRINT_AGENT_MAX_USD, phase=spend.AGENT, tour="futureeval"))
        self.assertIsNone(spend.agent_forecaster(SPRINT, "futureeval"))


class MainWiringTests(unittest.TestCase):
    def test_futureeval_turns_it_on_and_the_next_tournament_off(self):
        with open(os.path.join(ROOT, "main.py"), encoding="utf-8") as handle:
            src = handle.read()
        fe = src.index('spend.set_tournament("futureeval")')
        mb = src.index('spend.set_tournament("minibench")')
        self.assertIn('apply_agent_forecaster(template_bot, "futureeval")', src[fe:mb])
        start = src.index("def forecast_with_opus")
        body = src[start:src.index("forecast_with_opus()", start)]
        self.assertIn("template_bot.agent_forecaster = None", body)
        start = src.index("def forecast_with_haiku")
        self.assertIn("template_bot.agent_forecaster = None",
                      src[start:src.index("\n\n", start)])

    def test_the_gate_stops_after_per_run_questions(self):
        with real_forecasting_tools():
            spec = importlib.util.spec_from_file_location("main_agent_gate",
                                                          os.path.join(ROOT, "main.py"))
            main = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(main)
            bot = Q(agent_forecaster=None, agent_seen=None)
            for samples in (1, 3):
                bot = Q(agent_forecaster=None, agent_seen=None)
                with mock.patch.object(main.spend, "agent_forecaster", return_value=15.0), \
                        mock.patch.object(main.spend, "agent_samples", return_value=samples), \
                        mock.patch.object(main.spend, "agent_room", return_value=True):
                    self.assertTrue(main.apply_agent_forecaster(bot, "futureeval"))
                    calls = agent_llm.PER_RUN * samples
                    opened = [bot.agent_forecaster.gate() for _ in range(calls + 2)]
                self.assertEqual(opened, [True] * calls + [False, False])
                self.assertEqual(bot.agent_samples, samples)
            with mock.patch.object(main.spend, "agent_forecaster", return_value=None):
                bot = Q(agent_forecaster=None, agent_seen=None)
                self.assertFalse(main.apply_agent_forecaster(bot, "futureeval"))
                self.assertIsNone(bot.agent_forecaster)

    def test_get_llm_routes_only_the_forecaster(self):
        with real_forecasting_tools():
            spec = importlib.util.spec_from_file_location("main_agent_wiring",
                                                          os.path.join(ROOT, "main.py"))
            main = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(main)
            bot = main.SummerTemplateBot2026(
                research_reports_per_question=1, predictions_per_research_report=1,
                publish_reports_to_metaculus=False, skip_previously_forecasted_questions=False,
                llms={"default": "anthropic/claude-opus-5-6", "summarizer": "anthropic/claude-haiku-5-5",
                      "researcher": "no_research", "parser": "anthropic/claude-haiku-5-5"},
            )
            self.assertNotIsInstance(bot.get_llm("default", "llm"), agent_llm.AgentRouter)
            bot.agent_forecaster = agent_llm.AgentLlm()
            self.assertIsInstance(bot.get_llm("default", "llm"), agent_llm.AgentRouter)
            self.assertNotIsInstance(bot.get_llm("parser", "llm"), agent_llm.AgentRouter)
            self.assertIsInstance(bot.get_llm("default", "string_name"), str)


if __name__ == "__main__":
    unittest.main()
