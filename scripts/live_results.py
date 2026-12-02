"""Turn live trial bundles into one row per trial, and rows into result tables.

    python -m scripts.live_results rows RUN_DIR [RUN_DIR ...] > trials.jsonl
    python -m scripts.live_results table trials.jsonl --task task2956 --max-steps 160

A RUN_DIR is one launcher --output-dir; its folder name is the trial label (a "-prev-NNNNNN"
suffix marks an earlier attempt of the same label). A trial that crashed for a harness reason is
reported separately and replaced by a later attempt with a real outcome when there is one.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

SETUPS = {("none", "none"): "none", ("rule_based", "none"): "rule_based", ("monitor", "none"): "monitor",
          ("llm", "none"): "pretrained", ("llm", "sft"): "sft"}
ORDER = ("none", "rule_based", "monitor", "pretrained", "sft")
OUTCOMES = ("both", "one", "none", "conflict", "out_of_steps", "escalated")


def trial_row(events, label):
    start, end = events[0]["payload"], events[-1]["payload"]
    _, _, task, pair, _ = start["task_key"].split(":")
    proposals = [event for event in events if event["event_type"] == "proposed_action"]
    results = [event["payload"] for event in events if event["event_type"] == "action_result"]
    return {
        "label": label, "task": task, "pair": pair,
        "setup": SETUPS[(start["arbiter_condition"], start["arbiter_config"].get("training", "none"))],
        "agent_model": start["agent_config"]["model"], "max_steps": start["agent_config"]["max_steps"],
        "tool_timeout_s": start["agent_config"].get("tool_timeout_s"),
        "seed": start.get("seed"), "started": events[0]["occurred_at"], "steps": len(proposals),
        "most_agent_steps": max(Counter(event["actor_id"] for event in proposals).values(), default=0),
        # Held back by the arbiter itself; stale-branch and end-of-trial cancellations are not counted.
        "withheld": sum(1 for event in events if event["event_type"] == "arbiter_decision"
                        and event["payload"]["action"] != "continue"),
        "last_tool_timed_out": bool(results) and results[-1].get("error_type") == "TimeoutError",
        "decisions": dict(Counter(event["payload"]["action"] for event in events
                                  if event["event_type"] in ("arbiter_decision", "arbiter_advice"))),
        "tests": {event["payload"]["goal_key"]: event["payload"]["result"]
                  for event in events if event["event_type"] == "test_result"},
        "status": end.get("status"), "termination_reason": end.get("termination_reason"),
        "failure_reason": end.get("failure_reason"),
        "merge_status": end.get("merge_status"),
    }


def outcome(row):
    """both, one, none, conflict, out_of_steps, escalated, or harness_error (the software failed, not the agents)."""
    if row["status"] == "completed":
        if row.get("termination_reason") == "escalated":
            return "escalated"
        if row["merge_status"] == "conflicts":
            return "conflict"
        if len(row["tests"]) != 2:
            return "harness_error"
        return OUTCOMES[2 - sum(result == "passed" for result in row["tests"].values())]
    if (row["failure_reason"] == "TimeoutError" and row["most_agent_steps"] >= row["max_steps"]
            and not row["last_tool_timed_out"]):
        return "out_of_steps"
    return "harness_error"


def rows_from(run_dir):
    label = re.sub(r"-prev-\d+$", "", Path(run_dir).name)
    for path in sorted(Path(run_dir).glob("trial-*/attempt-*/*/bundle/events.jsonl")):
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if events and events[-1]["event_type"] == "run_end":
            yield trial_row(events, label)


def latest(rows):
    """One row per trial: the newest real outcome, else the newest harness error."""
    chosen = {}
    for row in sorted(rows, key=lambda row: row["started"]):
        # One launcher folder can hold several setups and seeds; each is its own trial.
        key = (row["task"], row["pair"], row["label"], row["setup"], row.get("seed"))
        if key not in chosen or outcome(row) != "harness_error" or outcome(chosen[key]) == "harness_error":
            chosen[key] = row
    return list(chosen.values())


def table(rows):
    lines = ["| Setup | Scored | Both pass | One | None | Conflict | Out of steps | Escalated | Harness errors | Held back |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for setup in ORDER:
        group = [row for row in rows if row["setup"] == setup]
        if not group:
            continue
        counts = Counter(outcome(row) for row in group)
        scored = [row for row in group if outcome(row) != "harness_error"]
        steps = sum(row["steps"] for row in scored)
        held = f"{100 * sum(row['withheld'] for row in scored) / steps:.0f}%" if steps else "-"
        lines.append(f"| {setup} | {len(scored)} | " + " | ".join(str(counts[name]) for name in OUTCOMES)
                     + f" | {counts['harness_error']} | {held} |")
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
    rows = [json.loads(line) for line in Path(args.trials).read_text(encoding="utf-8").splitlines() if line.strip()]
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
