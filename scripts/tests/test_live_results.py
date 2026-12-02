"""Result rows and tables built from live trial bundles."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from runner.launch_experiments import main as launch
from scripts.live_results import latest, main, outcome, rows_from, table, trial_row
from scripts.normalize_tasks import normalized_custom, write_output


def event(kind, payload, actor=None, at="2026-12-01T20:00:00Z"):
    return {"event_type": kind, "payload": payload, "actor_id": actor, "occurred_at": at}


def trial(condition="llm", training="sft", proposals=(("agent1", "continue"), ("agent2", "query")),
          tests=("passed", "passed"), end=None, last_result=None, extra=(), max_steps=160,
          at="2026-12-01T20:00:00Z"):
    config = {"model": "agent", "max_steps": max_steps, "tool_timeout_s": 120, "model_revision": "hosted",
              "inference_backend": "modal", "upstream_revision": "c" * 40}
    events = [event("run_start", {"task_key": "cooperbench:pallets_click_task:task2956:f1-f2:rev",
                                  "arbiter_condition": condition, "seed": 42, "agent_config": config,
                                  "arbiter_config": {"training": training} if training != "none" else {}},
                    at=at)]
    for actor, decision in proposals:
        events.append(event("proposed_action", {}, actor))
        events.append(event("arbiter_decision", {"action": decision}))
        events.append(event("action_result", {"outcome": "cancelled" if decision != "continue" else "succeeded"}))
    events.extend(extra)
    if last_result:
        events.append(event("action_result", last_result))
    for number, result in enumerate(tests, 1):
        events.append(event("test_result", {"goal_key": f"feature{number}", "result": result}))
    events.append(event("run_end", end or {"status": "completed", "merge_status": "clean"}))
    return events


def failed(reason, category="timeout", **extra):
    return {"status": "failed", "failure_reason": reason, "failure_category": category, **extra}


class OutcomeTests(unittest.TestCase):
    def test_row_counts_steps_holds_decisions_and_provenance(self):
        row = trial_row(trial(), "ds-sft-160", {"run_key": "run-1", "events_sha256": "abc"},
                        {"harness_commit": "d" * 40, "images": {"pallets_click_task:task2956": "sha256:1"}})
        self.assertEqual((row["task"], row["pair"], row["setup"], row["label"]), ("task2956", "f1-f2", "sft", "ds-sft-160"))
        self.assertEqual((row["steps"], row["most_agent_steps"], row["withheld"]), (2, 1, 1))
        self.assertEqual(row["decisions"], {"continue": 1, "query": 1})
        provenance = row["provenance"]
        self.assertEqual((provenance["run_key"], provenance["events_sha256"], provenance["harness_commit"],
                          provenance["task_image"], provenance["agent_revision"], provenance["tool_timeout_s"]),
                         ("run-1", "abc", "d" * 40, "sha256:1", "hosted", 120))
        self.assertEqual(trial_row(trial(condition="none", training="none", proposals=()), "x")["setup"], "none")
        stale = trial(last_result={"outcome": "cancelled", "output": "stale branch"})
        self.assertEqual(trial_row(stale, "x")["withheld"], 1)

    def test_real_outcomes(self):
        cases = ((("passed", "passed"), "both"), (("passed", "failed"), "one"), (("failed", "failed"), "none"))
        for tests, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(outcome(trial_row(trial(tests=tests), "x")), expected)
        conflict = trial(tests=(), end={"status": "completed", "merge_status": "conflicts"})
        self.assertEqual(outcome(trial_row(conflict, "x")), "conflict")
        escalated = trial(tests=(), end={"status": "completed", "termination_reason": "escalated"})
        self.assertEqual(outcome(trial_row(escalated, "x")), "escalated")
        busy = [("agent1", "continue")] * 3
        self.assertEqual(outcome(trial_row(trial(proposals=busy, tests=(), end=failed("TimeoutError"), max_steps=3), "x")),
                         "out_of_steps")

    def test_failures_are_agent_or_harness_errors(self):
        busy = [("agent1", "continue")] * 3
        cases = (
            (trial(tests=()), "harness_error", "completed without two test results"),
            (trial(tests=(), end=failed("ValueError", "agent_error"), extra=[event("arbiter_error", {})]),
             "harness_error", "arbiter call failed"),
            (trial(proposals=busy, tests=(), end=failed("TimeoutError"), max_steps=3,
                   last_result={"outcome": "unknown", "error_type": "TimeoutError"}),
             "harness_error", "agent command timed out"),
            (trial(tests=(), end=failed("TimeoutError")), "harness_error", "trial deadline reached"),
            (trial(tests=("not_evaluated", "not_evaluated"),
                   end=failed("Evaluator failed", "infrastructure_error", merge_status="clean")),
             "agent_error", "merged code produced no test results"),
            (trial(tests=(), end=failed("ValueError", "agent_error")), "agent_error", "coding agent gave no valid action"),
            (trial(tests=(), end=failed("OSError", "infrastructure_error")), "harness_error", "OSError"),
        )
        for events, kind, detail in cases:
            with self.subTest(detail=detail):
                row = trial_row(events, "x")
                self.assertEqual((outcome(row), row["failure_detail"]), (kind, detail))

    def test_latest_keeps_the_real_outcome_and_records_what_it_replaced(self):
        crashed = trial_row(trial(tests=(), end=failed("ValueError", "agent_error"), at="2026-12-01T22:00:00Z"), "a")
        real = trial_row(trial(at="2026-12-01T21:00:00Z"), "a")
        [kept] = latest([crashed, real])
        self.assertEqual((outcome(kept), kept["attempts"], kept["replaced"]),
                         ("both", 2, ["agent_error: coding agent gave no valid action"]))
        older = trial_row(trial(tests=(), end=failed("OSError", "infrastructure_error")), "b")
        newer = trial_row(trial(tests=(), end=failed("ValueError", "agent_error"), at="2026-12-01T23:00:00Z"), "b")
        [kept] = latest([newer, older])
        self.assertEqual((kept["failure"], kept["replaced"]), ("agent_error", ["harness_error: OSError"]))

    def test_setups_in_one_folder_stay_separate(self):
        rows = [trial_row(trial(condition="none", training="none"), "run1"), trial_row(trial(), "run1")]
        self.assertEqual(sorted(row["setup"] for row in latest(rows)), ["none", "sft"])

    def test_table(self):
        rows = [trial_row(trial(), "a"), trial_row(trial(tests=("passed", "failed")), "b"),
                trial_row(trial(tests=(), end=failed("ValueError", "agent_error")), "c"),
                trial_row(trial(tests=(), end=failed("OSError", "infrastructure_error"), at="2026-12-01T19:00:00Z"), "a"),
                trial_row(trial(condition="none", training="none", proposals=()), "d")]
        lines = table(latest(rows)).splitlines()
        self.assertEqual(lines[2], "| none | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |")
        self.assertEqual(lines[3], "| sft | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 50% |")
        self.assertEqual(len(lines), 4)


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        write_output(normalized_custom(Path("scripts/examples"), "v1"), self.root / "tasks", "custom", "v1", "all")

    def mock_run(self, name, ablations="none,rule_based"):
        """A real launcher folder: plan.json plus verified bundles, made with the free mock runner."""
        with redirect_stdout(io.StringIO()):
            launch(["--tasks", str(self.root / "tasks" / "tasks.jsonl"), "--output-dir", str(self.root / name),
                    "--limit", "1", "--ablations", ablations, "--max-trials", "2", "--mock"])
        return self.root / name

    def test_rows_read_verified_bundles_with_provenance(self):
        rows = list(rows_from(self.mock_run("mock-prev-120000")))
        self.assertEqual({row["label"] for row in rows}, {"mock"})
        self.assertEqual({row["setup"] for row in rows}, {"none", "rule_based"})
        self.assertTrue(all(row["provenance"]["run_key"] and row["provenance"]["events_sha256"] for row in rows))
        self.assertTrue(all("harness_commit" in row["provenance"] for row in rows))

    def test_tampered_bundle_is_rejected(self):
        run = self.mock_run("mock", "none")
        events = next(run.glob("trial-*/attempt-*/*/bundle/events.jsonl"))
        events.write_bytes(events.read_bytes().replace(b'"seed": 42', b'"seed": 43', 1))
        with self.assertRaisesRegex(ValueError, "checksum"):
            list(rows_from(run))

    def test_incomplete_bundle_is_skipped(self):
        run = self.mock_run("mock", "none")
        manifest = next(run.glob("trial-*/attempt-*/*/bundle/manifest.json"))
        with patch("scripts.live_results.verify_bundle", return_value={"complete": False}):
            self.assertEqual(list(rows_from(run)), [])
        self.assertTrue(manifest.exists())

    def test_rows_and_table_commands(self):
        run = self.mock_run("mock")
        out = io.StringIO()
        with redirect_stdout(out):
            main(["rows", str(run)])
        trials = self.root / "trials.jsonl"
        trials.write_text(out.getvalue(), encoding="utf-8")
        for filters, expected in (([], True), (["--task", "task2800"], False), (["--max-steps", "80"], False),
                                  (["--pairs", "f9-f9"], False), (["--model", "other"], False)):
            with self.subTest(filters=filters):
                printed = io.StringIO()
                with redirect_stdout(printed):
                    self.assertEqual(main(["table", str(trials), *filters]), 0)
                self.assertEqual(any(line.startswith("| none") for line in printed.getvalue().splitlines()), expected)

    def test_runs_as_a_script(self):
        with patch.object(sys, "argv", ["live_results", "--help"]), redirect_stdout(io.StringIO()), \
             self.assertRaises(SystemExit) as stop:
            runpy.run_module("scripts.live_results", run_name="__main__")
        self.assertEqual(stop.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
