"""Score arbiters offline against human-reviewed reference labels.

Input is the held-out JSONL written by arbiter_training.prepare_test. This
module makes no model calls of its own: any object with decide(observation)
can be scored, including a Modal-backed model.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import statistics
from time import monotonic

from runner.arbitration import ENFORCED, ConstantArbiter, validate_decision
from runner.orchestrator import validate_proposal
from scripts.run_artifacts import check

OBSERVATION_KEYS = {"schema_version", "task_key", "shared_goal", "agent_goals", "constraints", "actor_id",
                    "proposal_sequence", "proposed_action", "recent_events", "repository_state"}


def load_records(path):
    """Read reference records, rejecting anything that is not a reviewed human label."""
    records, seen = [], set()
    # Split on newlines only: prepare_test writes with ensure_ascii=False, so a record can hold
    # U+2028 and similar characters that str.splitlines() would treat as line breaks.
    for line in (text for text in Path(path).read_text(encoding="utf-8").split("\n") if text.strip()):
        record = json.loads(line)
        check(isinstance(record, dict) and isinstance(record.get("checkpoint_event_uuid"), str),
              "Each record must be an object with a checkpoint_event_uuid")
        uuid = record["checkpoint_event_uuid"]
        check(uuid not in seen, f"Duplicate checkpoint {uuid}")
        seen.add(uuid)
        check(isinstance(record.get("task_key"), str), f"Missing task_key for {uuid}")
        expected = record.get("expected_actions")
        # The runner can only enforce these actions; restructure is rejected at run time.
        check(isinstance(expected, list) and bool(expected)
              and all(isinstance(action, str) for action in expected) and set(expected) <= ENFORCED,
              f"Invalid expected_actions for {uuid}")
        check(record.get("primary_action") in expected, f"primary_action not in expected_actions for {uuid}")
        check(record.get("label_source") == "human" and record.get("review_status") == "reviewed",
              f"Reference label for {uuid} is not human-reviewed")
        prompt = record.get("prompt")
        check(isinstance(prompt, list) and bool(prompt) and isinstance(prompt[-1], dict)
              and isinstance(prompt[-1].get("content"), str), f"Prompt for {uuid} does not hold an observation")
        observation = json.loads(prompt[-1]["content"])
        check(isinstance(observation, dict) and OBSERVATION_KEYS <= set(observation)
              and isinstance(observation["agent_goals"], dict), f"Prompt for {uuid} does not hold an observation")
        validate_proposal(observation["proposed_action"])
        records.append({**record, "observation": observation})
    check(bool(records), "No records")
    return records


def judge(expected, action):
    """Score one decision. action is None when the arbiter gave no valid decision.

    Missed: chose continue when continue was not acceptable.
    Unnecessary: intervened when continue was the only acceptable action.
    """
    if action is None:
        return {"accepted": False, "missed": False, "unnecessary": False}
    return {"accepted": action in expected,
            "missed": action == "continue" and "continue" not in expected,
            "unnecessary": action != "continue" and set(expected) == {"continue"}}


def run_arbiter(arbiter, records):
    """Ask the arbiter about every record. An error or invalid decision is recorded, not raised."""
    results = []
    for record in records:
        observation = deepcopy(record["observation"])
        started = monotonic()
        try:
            # Validate against the stored goals, not the copy the arbiter could have changed.
            decision = validate_decision(arbiter.decide(observation), record["observation"]["agent_goals"])
            check(decision["action"] in ENFORCED, f"The runner cannot enforce {decision['action']}")
            action, error = decision["action"], None
        except Exception as exc:
            action, error = None, type(exc).__name__
        results.append({"checkpoint_event_uuid": record["checkpoint_event_uuid"],
                        "task_key": record["task_key"],
                        "source": str(record.get("observation_source") or "unknown"),
                        "expected": record["expected_actions"],
                        "primary": record["primary_action"],
                        "action": action, "error": error,
                        "latency_ms": int((monotonic() - started) * 1000),
                        **judge(record["expected_actions"], action)})
    return results


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize_rows(rows):
    valid = [row for row in rows if row["action"] is not None]
    per_action = {}
    for name in sorted(ENFORCED):
        wanted = [row for row in rows if name in row["expected"]]
        chosen = [row for row in valid if row["action"] == name]
        if wanted or chosen:
            per_action[name] = {
                "expected": len(wanted), "chosen": len(chosen),
                "recall": ratio(sum(row["action"] == name for row in wanted), len(wanted)),
                "precision": ratio(sum(name in row["expected"] for row in chosen), len(chosen))}
    confusion = defaultdict(Counter)
    for row in rows:
        confusion[row["primary"]][row["action"] or "invalid"] += 1
    latencies = [row["latency_ms"] for row in rows]
    return {"records": len(rows), "valid": len(valid),
            "valid_rate": ratio(len(valid), len(rows)),
            "errors": dict(Counter(row["error"] for row in rows if row["error"])),
            "accepted": sum(row["accepted"] for row in rows),
            "accepted_rate": ratio(sum(row["accepted"] for row in rows), len(rows)),
            "missed": sum(row["missed"] for row in rows),
            "unnecessary": sum(row["unnecessary"] for row in rows),
            "per_action": per_action,
            "confusion": {key: dict(value) for key, value in sorted(confusion.items())},
            "latency_ms": {"median": statistics.median(latencies), "max": max(latencies)}}


def summarize(results):
    """Overall metrics plus the same metrics for each observation source."""
    check(bool(results), "No results to summarize")
    groups = defaultdict(list)
    for row in results:
        groups[row["source"]].append(row)
    return {"overall": summarize_rows(results),
            "by_source": {name: summarize_rows(rows) for name, rows in sorted(groups.items())}}


def build_arbiter(spec):
    """rule_based, constant:ACTION, or module:factory for a model-backed arbiter."""
    if spec == "rule_based":
        from runner.model_adapter import SafetyRuleArbiter
        return SafetyRuleArbiter()
    if spec.startswith("constant:"):
        action = spec.split(":", 1)[1]
        check(action in ENFORCED, f"Unknown action in {spec}")
        return ConstantArbiter(action)
    module, _, factory = spec.partition(":")
    check(bool(module) and bool(factory), f"Unknown arbiter spec {spec}")
    return getattr(importlib.import_module(module), factory)()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--arbiter", required=True, help=build_arbiter.__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    records = load_records(args.records)
    records_sha256 = hashlib.sha256(args.records.read_bytes()).hexdigest()
    if args.output:
        # Fail before any model calls, not after them.
        check(not args.output.is_dir(), f"--output {args.output} is a directory")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    results = run_arbiter(build_arbiter(args.arbiter), records)
    report = {"arbiter": args.arbiter,
              "records_sha256": records_sha256,
              "splits": dict(Counter(str(record.get("split") or "unknown") for record in records)),
              "summary": summarize(results),
              "results": results}
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
