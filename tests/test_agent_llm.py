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
                "phase": phase, "provider": "anthropic", "model": "claude-opus-5-5",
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
        self.assertEqual(request["model"], "claude-opus-5-5")
        self.assertEqual(request["output_config"], {"effort": "high"})
        self.assertEqual(request["thinking"], {"type": "adaptive"})
        kinds = {t["name"]: t for t in request["tools"]}
        self.assertEqual(kinds["web_search"]["type"], "web_search_20260209")
        self.assertEqual(kinds["web_search"]["max_uses"], agent_llm.SEARCHES)
        self.assertEqual(kinds["web_fetch"]["type"], "web_fetch_20260209")
        self.assertEqual(kinds["web_fetch"]["max_content_tokens"], agent_llm.FETCH_TOKENS)
        for check in ("The resolution source", "News from the last two weeks",
                      "The base rate", "The case for the outcome you currently find less likely",
                      "keep searching until"):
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
        self.assertIn("agent_llm model=claude-opus-5-5", joined)
        self.assertNotIn("secret", joined)
        self.assertNotIn("61%", joined)


class FakeLlm:
    def __init__(self, answer, fail=False):
        self.answer, self.fail, self.prompts = answer, fail, []

    async def invoke(self, prompt, system_prompt=None):
        self.prompts.append(prompt)
        await asyncio.sleep(0)
        if self.fail:
            raise RuntimeError("down")
        return self.answer


class RouterTests(unittest.TestCase):
    def router(self, agent, base, seen):
        with mock.patch.object(agent_llm.GeneralLlm, "__init__", lambda *a, **k: None):
            return agent_llm.AgentRouter(agent, Q(model="m", litellm_kwargs={}, allowed_tries=1,
                                                  invoke=base.invoke), seen)

    def test_one_of_a_questions_forecasts_is_the_agents(self):
        agent, base, seen = FakeLlm("agent"), FakeLlm("base"), set()

        async def five():
            return await asyncio.gather(*[self.router(agent, base, seen).invoke("q1")
                                          for _ in range(5)])

        self.assertEqual(sorted(asyncio.run(five())), ["agent"] + ["base"] * 4)
        self.assertEqual(asyncio.run(self.router(agent, base, seen).invoke("q2")), "agent")

    def test_a_failed_agent_hands_the_forecast_to_the_usual_forecaster(self):
        agent, base = FakeLlm("agent", fail=True), FakeLlm("base")
        with self.assertLogs(agent_llm.logger, level="WARNING"):
            self.assertEqual(asyncio.run(self.router(agent, base, set()).invoke("q")), "base")
        self.assertEqual(base.prompts, ["q"])

    def test_the_log_names_the_post(self):
        agent, base = FakeLlm("agent"), FakeLlm("base")

        async def one():
            with spend.question(Q(id_of_post=46950)):
                return await self.router(agent, base, set()).invoke("q")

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
            with mock.patch.object(main.spend, "agent_forecaster", return_value=15.0), \
                    mock.patch.object(main.spend, "agent_room", return_value=True):
                self.assertTrue(main.apply_agent_forecaster(bot, "futureeval"))
                opened = [bot.agent_forecaster.gate() for _ in range(agent_llm.PER_RUN + 2)]
            self.assertEqual(opened, [True] * agent_llm.PER_RUN + [False, False])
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
                llms={"default": "anthropic/claude-opus-5-5", "summarizer": "anthropic/claude-haiku-5-5",
                      "researcher": "no_research", "parser": "anthropic/claude-haiku-5-5"},
            )
            self.assertNotIsInstance(bot.get_llm("default", "llm"), agent_llm.AgentRouter)
            bot.agent_forecaster = agent_llm.AgentLlm()
            self.assertIsInstance(bot.get_llm("default", "llm"), agent_llm.AgentRouter)
            self.assertNotIsInstance(bot.get_llm("parser", "llm"), agent_llm.AgentRouter)
            self.assertIsInstance(bot.get_llm("default", "string_name"), str)


if __name__ == "__main__":
    unittest.main()
