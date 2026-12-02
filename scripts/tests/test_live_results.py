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

from scripts.live_results import latest, main, outcome, rows_from, table, trial_row


def event(kind, payload, actor=None, at="2026-12-01T20:00:00Z"):
    return {"event_type": kind, "payload": payload, "actor_id": actor, "occurred_at": at}


def trial(condition="llm", training="sft", proposals=(("agent1", "continue"), ("agent2", "query")),
          tests=("passed", "passed"), end=None, last_result=None, max_steps=160, at="2026-12-01T20:00:00Z"):
    events = [event("run_start", {"task_key": "cooperbench:pallets_click_task:task2956:f1-f2:rev",
                                  "arbiter_condition": condition,
                                  "arbiter_config": {"training": training} if training != "none" else {},
                                  "agent_config": {"model": "agent", "max_steps": max_steps, "tool_timeout_s": 120}},
                    at=at)]
    for actor, decision in proposals:
        events.append(event("proposed_action", {}, actor))
        events.append(event("arbiter_decision", {"action": decision}))
        events.append(event("action_result", {"outcome": "cancelled" if decision != "continue" else "succeeded"}))
    if last_result:
        events.append(event("action_result", last_result))
    for number, result in enumerate(tests, 1):
        events.append(event("test_result", {"goal_key": f"feature{number}", "result": result}))
    events.append(event("run_end", end or {"status": "completed", "merge_status": "clean"}))
    return events


class OutcomeTests(unittest.TestCase):
    def test_row_counts_steps_holds_and_decisions(self):
        row = trial_row(trial(), "ds-sft-160")
        self.assertEqual((row["task"], row["pair"], row["setup"], row["label"]), ("task2956", "f1-f2", "sft", "ds-sft-160"))
        self.assertEqual((row["steps"], row["most_agent_steps"], row["withheld"]), (2, 1, 1))
        stale = trial(last_result={"outcome": "cancelled", "output": "stale branch"})
        self.assertEqual(trial_row(stale, "x")["withheld"], 1)
        self.assertEqual(row["decisions"], {"continue": 1, "query": 1})
        self.assertEqual(trial_row(trial(condition="none", training="none", proposals=()), "x")["setup"], "none")

    def test_completed_outcomes(self):
        cases = ((("passed", "passed"), "both"), (("passed", "failed"), "one"), (("failed", "failed"), "none"))
        for tests, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(outcome(trial_row(trial(tests=tests), "x")), expected)
        conflict = trial(tests=(), end={"status": "completed", "merge_status": "conflicts"})
        self.assertEqual(outcome(trial_row(conflict, "x")), "conflict")
        self.assertEqual(outcome(trial_row(trial(tests=()), "x")), "harness_error")
        escalated = trial(tests=(), end={"status": "completed", "termination_reason": "escalated"})
        self.assertEqual(outcome(trial_row(escalated, "x")), "escalated")

    def test_failures(self):
        timeout = {"status": "failed", "failure_reason": "TimeoutError"}
        busy = [("agent1", "continue")] * 3
        self.assertEqual(outcome(trial_row(trial(proposals=busy, tests=(), end=timeout, max_steps=3), "x")),
                         "out_of_steps")
        stalled = trial(proposals=busy, tests=(), end=timeout, max_steps=3,
                        last_result={"outcome": "unknown", "error_type": "TimeoutError"})
        self.assertEqual(outcome(trial_row(stalled, "x")), "harness_error")
        crashed = trial(tests=(), end={"status": "failed", "failure_reason": "ValueError"})
        self.assertEqual(outcome(trial_row(crashed, "x")), "harness_error")

    def test_latest_prefers_a_real_outcome(self):
        crashed = trial_row(trial(tests=(), end={"status": "failed", "failure_reason": "ValueError"},
                                  at="2026-12-01T22:00:00Z"), "a")
        real = trial_row(trial(at="2026-12-01T21:00:00Z"), "a")
        self.assertEqual(latest([crashed, real]), [real])
        older_crash = trial_row(trial(tests=(), end={"status": "failed", "failure_reason": "OSError"}), "b")
        newer_crash = trial_row(trial(tests=(), end={"status": "failed", "failure_reason": "ValueError"},
                                      at="2026-12-01T23:00:00Z"), "b")
        self.assertEqual(latest([newer_crash, older_crash]), [newer_crash])

    def test_setups_in_one_folder_stay_separate(self):
        rows = [trial_row(trial(condition="none", training="none"), "run1"), trial_row(trial(), "run1")]
        self.assertEqual(sorted(row["setup"] for row in latest(rows)), ["none", "sft"])

    def test_table(self):
        rows = [trial_row(trial(), "a"), trial_row(trial(tests=("passed", "failed")), "b"),
                trial_row(trial(tests=(), end={"status": "failed", "failure_reason": "ValueError"}), "c"),
                trial_row(trial(condition="none", training="none", proposals=()), "d")]
        lines = table(rows).splitlines()
        self.assertEqual(lines[2], "| none | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | - |")
        self.assertEqual(lines[3], "| sft | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 50% |")
        self.assertEqual(len(lines), 4)


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def bundle(self, run_dir, events, name="run"):
        path = self.root / run_dir / "trial-000001" / "attempt-000001" / name / "bundle" / "events.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("\n".join(json.dumps(item) for item in events) + "\n", encoding="utf-8")

    def test_rows_and_table_commands(self):
        self.bundle("ds-sft-160-prev-210003", trial(tests=(), end={"status": "failed", "failure_reason": "ValueError"}))
        self.bundle("ds-sft-160", trial(at="2026-12-01T21:00:00Z"))
        self.bundle("unfinished", trial()[:-1])
        self.assertEqual({row["label"] for row in rows_from(self.root / "ds-sft-160-prev-210003")}, {"ds-sft-160"})
        self.assertEqual(list(rows_from(self.root / "unfinished")), [])
        out = io.StringIO()
        with redirect_stdout(out):
            main(["rows", str(self.root / "ds-sft-160-prev-210003"), str(self.root / "ds-sft-160")])
        trials = self.root / "trials.jsonl"
        trials.write_text(out.getvalue(), encoding="utf-8")
        for filters, expected in (([], "| sft | 1 | 1 |"), (["--task", "task2800"], None),
                                  (["--max-steps", "80"], None), (["--pairs", "f2-f4"], None),
                                  (["--model", "agent", "--task", "task2956", "--max-steps", "160",
                                    "--pairs", "f1-f2"], "| sft | 1 | 1 |")):
            with self.subTest(filters=filters):
                printed = io.StringIO()
                with redirect_stdout(printed):
                    self.assertEqual(main(["table", str(trials), *filters]), 0)
                found = [line for line in printed.getvalue().splitlines() if line.startswith("| sft")]
                self.assertEqual(found[0].startswith(expected) if expected else found, True if expected else [])

    def test_runs_as_a_script(self):
        with patch.object(sys, "argv", ["live_results", "--help"]), redirect_stdout(io.StringIO()), \
             self.assertRaises(SystemExit) as stop:
            runpy.run_module("scripts.live_results", run_name="__main__")
        self.assertEqual(stop.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
