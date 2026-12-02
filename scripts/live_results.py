"""Turn live trial bundles into one row per trial, and rows into result tables.

    python -m scripts.live_results rows RUN_DIR [RUN_DIR ...] > trials.jsonl
    python -m scripts.live_results table trials.jsonl --task task2956 --max-steps 160

A RUN_DIR is one launcher --output-dir; its folder name is the trial label (a "-prev-NNNNNN"
suffix marks an earlier attempt of the same label). Every bundle is checked with verify_bundle
before it is read.

A trial that did not reach a real outcome is an agent error (the coding agent produced nothing the
harness could use) or a harness error (the arbiter, Docker or the deadline failed). Either is
replaced by a later attempt of the same trial with a real outcome when there is one; the table
counts those reruns and each row keeps the failures it replaced.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

from scripts.run_artifacts import load_events, verify_bundle

SETUPS = {("none", "none"): "none", ("rule_based", "none"): "rule_based", ("monitor", "none"): "monitor",
          ("llm", "none"): "pretrained", ("llm", "sft"): "sft"}
ORDER = ("none", "rule_based", "monitor", "pretrained", "sft")
OUTCOMES = ("both", "one", "none", "conflict", "out_of_steps", "escalated")
FAILURES = ("agent_error", "harness_error")


def failure(start, end, events, proposals):
    """Why a trial stopped without a real outcome, as (kind, description); None if it has one."""
    results = [event["payload"] for event in events if event["event_type"] == "action_result"]
    if end.get("status") == "completed":
        if end.get("termination_reason") == "escalated" or end.get("merge_status") == "conflicts":
            return None
        tests = [event for event in events if event["event_type"] == "test_result"]
        return None if len(tests) == 2 else ("harness_error", "completed without two test results")
    if any(event["event_type"] == "arbiter_error" for event in events):
        return "harness_error", "arbiter call failed"
    if results and results[-1].get("error_type") == "TimeoutError":
        return "harness_error", "agent command timed out"
    if end.get("failure_reason") == "TimeoutError":
        steps = Counter(event["actor_id"] for event in proposals)
        if max(steps.values(), default=0) >= start["agent_config"]["max_steps"]:
            return None
        return "harness_error", "trial deadline reached"
    if end.get("failure_reason") == "Evaluator failed" and end.get("merge_status") == "clean":
        # The bundle does not say why; in our runs the evaluator raised no exception, so the
        # merged code produced no test results (for example, it failed to import).
        return "agent_error", "merged code produced no test results"
    if end.get("failure_category") == "agent_error":
        return "agent_error", "coding agent gave no valid action"
    return "harness_error", str(end.get("failure_reason"))


def trial_row(events, label, manifest=None, plan=None):
    manifest, plan = manifest or {}, plan or {}
    start, end = events[0]["payload"], events[-1]["payload"]
    agent, arbiter = start["agent_config"], start["arbiter_config"]
    _, repo, task, pair = (start["task_key"].split(":") + ["", "", ""])[:4]
    proposals = [event for event in events if event["event_type"] == "proposed_action"]
    stopped = failure(start, end, events, proposals)
    return {
        "label": label, "task": task, "pair": pair,
        "setup": SETUPS[(start["arbiter_condition"], arbiter.get("training", "none"))],
        "agent_model": agent["model"], "max_steps": agent["max_steps"],
        "seed": start.get("seed"), "started": events[0]["occurred_at"], "steps": len(proposals),
        "most_agent_steps": max(Counter(event["actor_id"] for event in proposals).values(), default=0),
        # Held back by the arbiter itself; stale-branch and end-of-trial cancellations are not counted.
        "withheld": sum(1 for event in events if event["event_type"] == "arbiter_decision"
                        and event["payload"]["action"] != "continue"),
        "decisions": dict(Counter(event["payload"]["action"] for event in events
                                  if event["event_type"] in ("arbiter_decision", "arbiter_advice"))),
        "tests": {event["payload"]["goal_key"]: event["payload"]["result"]
                  for event in events if event["event_type"] == "test_result"},
        "status": end.get("status"), "termination_reason": end.get("termination_reason"),
        "failure_category": end.get("failure_category"), "failure_reason": end.get("failure_reason"),
        "merge_status": end.get("merge_status"),
        "failure": stopped[0] if stopped else None, "failure_detail": stopped[1] if stopped else None,
        "provenance": {
            "run_key": manifest.get("run_key"), "events_sha256": manifest.get("events_sha256"),
            "harness_commit": plan.get("harness_commit"),
            "task_image": (plan.get("images") or {}).get(f"{repo}:{task}"),
            "cooperbench_revision": agent.get("upstream_revision"),
            "agent_revision": agent.get("model_revision"), "inference_backend": agent.get("inference_backend"),
            "arbiter_model": arbiter.get("model"), "arbiter_checkpoint": arbiter.get("checkpoint"),
            "arbiter_prompt_sha256": arbiter.get("prompt_sha256"),
            "model_timeout_s": agent.get("model_timeout_s"), "trial_timeout_s": agent.get("trial_timeout_s"),
            "tool_timeout_s": agent.get("tool_timeout_s"),
        },
    }


def outcome(row):
    """A real outcome (both, one, none, conflict, out_of_steps, escalated), agent_error or harness_error."""
    if row["failure"]:
        return row["failure"]
    if row["status"] == "completed":
        if row.get("termination_reason") == "escalated":
            return "escalated"
        if row["merge_status"] == "conflicts":
            return "conflict"
        return OUTCOMES[2 - sum(result == "passed" for result in row["tests"].values())]
    return "out_of_steps"


def rows_from(run_dir):
    run_dir = Path(run_dir)
    label = re.sub(r"-prev-\d+$", "", run_dir.name)
    plan_path = run_dir / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else {}
    for bundle in sorted(run_dir.glob("trial-*/attempt-*/*/bundle")):
        manifest = verify_bundle(bundle)
        events, _ = load_events((bundle / "events.jsonl").read_bytes())
        if manifest.get("complete") and events[-1]["event_type"] == "run_end":
            yield trial_row(events, label, manifest, plan)


def latest(rows):
    """One row per trial: the newest real outcome, else the newest failure.

    Each returned row gains `attempts` and `replaced`, the failures of the attempts it replaced.
    """
    groups = {}
    for row in sorted(rows, key=lambda row: row["started"]):
        # One launcher folder can hold several setups and seeds; each is its own trial.
        groups.setdefault((row["task"], row["pair"], row["label"], row["setup"], row.get("seed")), []).append(row)
    chosen = []
    for attempts in groups.values():
        real = [row for row in attempts if outcome(row) not in FAILURES]
        final = (real or attempts)[-1]
        replaced = [f"{row['failure']}: {row['failure_detail']}" for row in attempts
                    if row is not final and row["failure"]]
        chosen.append({**final, "attempts": len(attempts), "replaced": replaced})
    return chosen


def table(rows):
    lines = ["| Setup | Scored | Both pass | One | None | Conflict | Out of steps | Escalated "
             "| Agent errors | Harness errors | Reruns | Held back |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for setup in ORDER:
        group = [row for row in rows if row["setup"] == setup]
        if not group:
            continue
        counts = Counter(outcome(row) for row in group)
        scored = [row for row in group if outcome(row) not in FAILURES]
        steps = sum(row["steps"] for row in scored)
        held = f"{100 * sum(row['withheld'] for row in scored) / steps:.0f}%" if steps else "-"
        reruns = sum(len(row.get("replaced", ())) for row in group)
        lines.append(f"| {setup} | {len(scored)} | " + " | ".join(str(counts[name]) for name in OUTCOMES + FAILURES)
                     + f" | {reruns} | {held} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    rows_command = commands.add_parser("rows", help="Write one JSON row per trial bundle")
    rows_command.add_argument("run_dirs", nargs="+")
    table_command = commands.add_parser("table", help="Print a markdown result table")
    table_command.add_argument("trials")
    table_command.add_argument("--task")
    table_command.add_argument("--max-steps", type=int)
    table_command.add_argument("--pairs", help="Comma-separated pairs to include, such as f1-f2,f2-f4")
    table_command.add_argument("--model", help="Only trials with this coding agent model")
    args = parser.parse_args(argv)
    if args.command == "rows":
        for run_dir in args.run_dirs:
            for row in rows_from(run_dir):
                sys.stdout.write(json.dumps(row, sort_keys=True) + "\n")
        return 0
    rows = [json.loads(line) for line in Path(args.trials).read_text(encoding="utf-8").split("\n") if line.strip()]
    pairs = set(args.pairs.split(",")) if args.pairs else None
    rows = [row for row in rows
            if (args.task is None or row["task"] == args.task)
            and (args.max_steps is None or row["max_steps"] == args.max_steps)
            and (pairs is None or row["pair"] in pairs)
            and (args.model is None or row["agent_model"] == args.model)]
    print(table(latest(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
