"""Run a reproducible, local-Docker / Modal-inference ablation matrix.

Default is a free plan-only invocation. --mock is also free; --live explicitly
enables GPU calls. No training, endpoint deployment or database writes.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time

from runner.cli import run
from runner.cooperbench_adapter import installed_revision
from runner.model_adapter import ChatAgent, ModelUnavailable, strict_json
from runner.task_loader import cooperbench_identity, load_tasks
from scripts.run_artifacts import load_events, verify_bundle

CONDITIONS = {
    "none": ("none", "none"),
    "pretrained": ("llm", "none"),
    "sft": ("llm", "sft"),
    "monitor": ("monitor", "none"),
    "rule_based": ("rule_based", "none"),
}
DEFAULT_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
DEFAULT_ADAPTER = "/checkpoints/runner-contract-reviewed-60steps-20261125/adapter"
AGENT_MAX_TOKENS = 4000
# "000" means curl got no HTTP response at all.
RETRY_STATUS = {"000", "429", "500", "502", "503", "504"}
FENCE = re.compile(r"```[A-Za-z0-9_-]*\s*")


def pause(seconds):
    """Wait between retries. Tests replace this, not time.sleep, which other threads also use."""
    time.sleep(seconds)


def harness_commit():
    """The commit this code runs from, with -dirty when files differ from it; None outside a Git checkout."""
    root = Path(__file__).resolve().parent.parent
    try:
        commit, status = (subprocess.run(["git", *command], cwd=root, capture_output=True, text=True,
                                         timeout=10, check=True).stdout.strip()
                          for command in (["rev-parse", "HEAD"], ["status", "--porcelain"]))
    except (OSError, subprocess.SubprocessError):
        return None
    return commit + ("-dirty" if status else "")


def retryable(status, data):
    """No response, a rate limit or a server error is retried; any other HTTP error, such as a full context (400), is not."""
    return status in RETRY_STATUS or (status == "200" and data is None)


def post(command, body, timeout):
    """Run one request in its own process group, so a timeout also stops the curl that `modal curl` starts."""
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, text=True, start_new_session=True)
    try:
        return process.communicate(body, timeout=timeout)[0]
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise


def unfence(text):
    """Remove one outer markdown fence; fences inside JSON strings stay, since JSON strings hold no raw newlines."""
    if not text.startswith("```"):
        return text
    text = text[FENCE.match(text).end():]
    close = text.find("\n```")
    if close >= 0:
        return text[:close].strip()
    return (text.rstrip()[:-3] if text.rstrip().endswith("```") else text).strip()


class ModalAgentClient:
    """ChatAgent-compatible client with independent token accounting."""

    def __init__(self, remote_model, deadline, timeout, max_tokens=AGENT_MAX_TOKENS):
        self.remote_model = remote_model
        self.deadline = deadline
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.input_tokens = self.output_tokens = 0
        self.usage_known = True

    def generate(self, messages):
        call = None
        try:
            self.deadline.remaining()
            call = self.remote_model.generate.spawn(messages, self.max_tokens)
            result = call.get(timeout=self.deadline.remaining(self.timeout))
            self.deadline.remaining()
        except Exception as error:
            self.usage_known = False
            if call is not None:
                try:
                    call.cancel()
                except Exception:
                    pass
            if isinstance(error, ValueError) and "context exceeds" in str(error):
                raise ModelUnavailable(str(error)) from error
            raise
        prompt, completion = result.get("prompt_tokens"), result.get("completion_tokens")
        if type(prompt) is int and type(completion) is int and min(prompt, completion) >= 0:
            self.input_tokens += prompt
            self.output_tokens += completion
        else:
            self.usage_known = False
        if result.get("finish_reason") != "stop":
            raise ValueError("Incomplete coding model response: the reply was cut off before the JSON closed; use a shorter thought and a shorter command")
        decision = strict_json(result["text"])
        if not isinstance(decision, dict):
            raise ValueError("Expected JSON object")
        return decision


class HostedAgentClient:
    """ChatAgent-compatible client for a Modal Model API endpoint.

    Requests go through `modal curl`, which signs them with the local Modal login,
    so no proxy token is read or stored by the runner.
    """

    def __init__(self, endpoint, model, deadline, timeout, max_tokens=AGENT_MAX_TOKENS):
        self.endpoint, self.model = endpoint.rstrip("/") + "/v1/chat/completions", model
        self.deadline, self.timeout, self.max_tokens = deadline, timeout, max_tokens
        self.input_tokens = self.output_tokens = 0
        self.usage_known = True

    def generate(self, messages):
        body = json.dumps({"model": self.model, "messages": messages, "temperature": 0,
                           "max_tokens": self.max_tokens})
        # -w appends the HTTP status on its own line; -s alone would hide it.
        command = [sys.executable, "-m", "modal", "curl", "-s", "-w", "\n%{http_code}", self.endpoint,
                   "-H", "Content-Type: application/json", "-d", "@-"]
        for attempt in range(6):
            try:
                output = post(command, body, self.deadline.remaining(self.timeout))
            except subprocess.TimeoutExpired:
                output = "\n000"
            reply, _, status = output.rstrip("\n").rpartition("\n")
            status = status.strip() or "000"
            try:
                data = json.loads(reply)
            except json.JSONDecodeError:
                data = None
            if not retryable(status, data) or attempt == 5:
                break
            # Rate limits and server errors: back off and try again within the trial deadline.
            pause(self.deadline.remaining(min(60, 3 * 2 ** attempt)))
        if status != "200" or not isinstance(data, dict) or not data.get("choices"):
            self.usage_known = False
            raise ModelUnavailable(f"Hosted model request failed (HTTP {status}): {reply[:200]}")
        usage = data.get("usage") or {}
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if type(prompt) is int and type(completion) is int:
            self.input_tokens += prompt
            self.output_tokens += completion
        else:
            self.usage_known = False
        choice = data["choices"][0]
        text = (choice.get("message") or {}).get("content") or ""
        if choice.get("finish_reason") != "stop":
            raise ValueError("Incomplete coding model response: the reply was cut off; use a shorter thought and command")
        text = unfence(text.strip())
        if not text:
            raise ValueError("Empty reply: answer with the JSON object in the message content, not only in reasoning")
        decision = strict_json(text)
        if not isinstance(decision, dict):
            raise ValueError("Expected JSON object")
        return decision


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes((json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    temporary.replace(path)


def unique_csv(value, convert=str):
    items = [convert(item.strip()) for item in value.split(",") if item.strip()]
    if not items or len(set(items)) != len(items):
        raise ValueError("Expected nonempty, unique comma-separated values")
    return items


def trial_matrix(task_keys, seeds, ablations):
    return [
        {"id": f"trial-{index:06d}", "task_key": key, "seed": seed,
         "ablation": ablation}
        for index, (key, seed, ablation) in enumerate(
            ((key, seed, ablation) for key in task_keys for seed in seeds
             for ablation in ablations), 1)
    ]


def runner_args(args, trial, attempt, images):
    condition, training = CONDITIONS[trial["ablation"]]
    return argparse.Namespace(
        tasks=args.tasks, task_key=[trial["task_key"]], limit=1,
        output_dir=str(attempt), condition=condition, training=training,
        live=args.live, protocol="concurrent", seed=trial["seed"],
        max_steps=args.max_steps, tool_timeout=args.tool_timeout,
        model_timeout=args.model_timeout, trial_timeout=args.trial_timeout,
        agent_endpoint=None, agent_model=args.agent_model,
        agent_revision=args.agent_revision, agent_context=args.agent_context,
        arbiter_model="qwen", arbiter_endpoint=None,
        checkpoint=args.checkpoint if training == "sft" else None,
        images=str(images) if images else None, dataset_dir=args.dataset_dir,
        mock_action="continue",
    )


def pin_images(tasks, path):
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    pinned = {}
    for task in tasks:
        repo, number, _ = cooperbench_identity(task)
        key = f"{repo}:task{number}"
        if key not in pinned:
            image = source.get(key)
            if not isinstance(image, str) or not image or image.startswith("-"):
                raise ValueError(f"Missing trusted image for {key}")
            result = subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", image],
                check=True, capture_output=True, text=True, timeout=30)
            image_id = result.stdout.strip()
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
                raise ValueError(f"Invalid image ID for {key}")
            pinned[key] = image_id
    return pinned


def inspect_attempt(attempt, trial, live):
    bundles = list(attempt.glob("*/bundle"))
    if len(bundles) != 1:
        raise ValueError("Expected exactly one staged run bundle")
    bundle = bundles[0]
    manifest = verify_bundle(bundle)
    events, _ = load_events((bundle / "events.jsonl").read_bytes())
    start = events[0]["payload"]
    condition, training = CONDITIONS[trial["ablation"]]
    if (not manifest["complete"] or events[-1]["event_type"] != "run_end"
            or start["task_key"] != trial["task_key"] or start["seed"] != trial["seed"]
            or start["arbiter_condition"] != condition):
        raise ValueError("Bundle does not match the planned trial")
    if live and condition in {"llm", "monitor"}:
        if start["arbiter_config"].get("training") != training:
            raise ValueError("Bundle arbiter training variant mismatch")
    return {"status": events[-1]["payload"]["status"],
            "run_key": manifest["run_key"], "bundle": str(bundle.resolve())}


def execute_matrix(args, plan, root, images, agent_factory=None, arbiter_factory=None):
    results = []
    for trial in plan["trials"]:
        folder = root / trial["id"]
        folder.mkdir(exist_ok=True)
        attempts = sorted(folder.glob("attempt-*"))
        result = None
        if attempts:
            try:
                result = inspect_attempt(attempts[-1], trial, args.live)
            except (OSError, ValueError, KeyError):
                result = {"status": "incomplete", "bundle": None}
            if result["status"] == "completed" or not args.retry_failed:
                results.append({**trial, **result, "attempt": attempts[-1].name})
                atomic_json(root / "results.json", results)
                continue
        attempt = folder / f"attempt-{len(attempts) + 1:06d}"
        attempt.mkdir()
        try:
            code = run(runner_args(args, trial, attempt, images),
                       agent_factory=agent_factory, arbiter_factory=arbiter_factory)
            result = inspect_attempt(attempt, trial, args.live)
            if (code == 0) != (result["status"] == "completed"):
                raise ValueError("Runner exit code disagrees with terminal status")
        except Exception as error:
            # Do not persist arbitrary exception messages that may contain secrets.
            result = {"status": "launcher_error", "error_type": type(error).__name__,
                      "bundle": None}
        results.append({**trial, **result, "attempt": attempt.name})
        atomic_json(root / "results.json", results)
    return int(any(row["status"] != "completed" for row in results))


def modal_factories(args, ablations):
    def hosted_agent(config, deadline):
        return ChatAgent(HostedAgentClient(args.agent_endpoint, args.agent_model, deadline, config.model_timeout))

    needs_arbiter = any(CONDITIONS[a][0] in {"llm", "monitor"} for a in ablations)
    if args.agent_endpoint and not needs_arbiter:
        # Hosted agent and no model arbiter: nothing runs on our GPUs, so no Modal app is needed.
        return nullcontext(), hosted_agent, None
    # Lazy imports keep planning and mocks independent of Modal and GPU packages.
    from arbiter_training.inference import ModalArbiter
    from arbiter_training.modal_app import ArbiterModel, app
    coding = None
    if not args.agent_endpoint:
        from runner.modal_models import CodingModel
        coding = CodingModel(model_id=args.agent_model, revision=args.agent_revision,
                             context_length=args.agent_context)
    arbiters = {}
    for ablation in ablations:
        condition, training = CONDITIONS[ablation]
        if condition in {"llm", "monitor"} and training not in arbiters:
            adapter = args.checkpoint if training == "sft" else ""
            remote = ArbiterModel.with_options(max_containers=1)(
                model_name="qwen", adapter_path=adapter)
            # An unparseable arbiter reply becomes a query (marked invalid_model_output) instead of ending the trial.
            arbiters[training] = ModalArbiter(
                model="qwen", adapter_path=adapter, remote_model=remote, invalid_policy="query")

    def modal_agent(config, deadline):
        return ChatAgent(ModalAgentClient(coding, deadline, config.model_timeout))

    def arbiter_factory(config):
        return arbiters[config.training]

    return app.run(), hosted_agent if args.agent_endpoint else modal_agent, arbiter_factory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--task-key", action="append")
    parser.add_argument("--limit", type=int, help="Limit selected tasks, before expansion")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--ablations", default="none,pretrained,sft",
                        help="Comma-separated none,pretrained,sft,monitor,rule_based")
    parser.add_argument("--max-trials", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true",
                        help="With --resume, explicitly retry failed/incomplete trials")
    parser.add_argument("--images")
    parser.add_argument("--dataset-dir")
    parser.add_argument("--agent-endpoint", help="Modal Model API service URL; the coding agent is then hosted, not loaded on our GPUs")
    parser.add_argument("--agent-model", default=DEFAULT_MODEL)
    parser.add_argument("--agent-revision", default=DEFAULT_REVISION)
    parser.add_argument("--agent-context", type=int, default=32768)
    parser.add_argument("--checkpoint", default=DEFAULT_ADAPTER)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--model-timeout", type=int, default=10800,
                        help="Remote call wait including cold start (default: 3 hours; bounded by trial deadline)")
    parser.add_argument("--tool-timeout", type=int, default=30)
    parser.add_argument("--trial-timeout", type=int, default=10800,
                        help="Total deadline per trial, including cold starts (default: 3 hours)")
    args = parser.parse_args(argv)
    try:
        seeds = unique_csv(args.seeds, int)
        ablations = unique_csv(args.ablations)
        if set(ablations) - CONDITIONS.keys() or min(seeds) < 0:
            raise ValueError("Unknown ablation or negative seed")
        if min(args.max_steps, args.max_trials, args.model_timeout,
               args.tool_timeout, args.trial_timeout) < 1 or args.agent_context <= AGENT_MAX_TOKENS:
            raise ValueError(f"Limits must be positive and agent context must exceed the {AGENT_MAX_TOKENS}-token reply budget")
        if args.limit is not None and args.limit < 1:
            raise ValueError("Task limit must be positive")
        if args.retry_failed and not args.resume:
            raise ValueError("--retry-failed requires --resume")
        tasks = load_tasks(args.tasks)
        if args.task_key:
            selected = set(args.task_key)
            tasks = [task for task in tasks if task["task_key"] in selected]
            if {task["task_key"] for task in tasks} != selected:
                raise ValueError("Unknown task key")
        tasks = tasks[:args.limit]
        trials = trial_matrix([task["task_key"] for task in tasks], seeds, ablations)
        if args.live:
            if not args.images or not args.dataset_dir or not Path(args.dataset_dir).is_dir():
                raise ValueError("Live runs need --images and a local --dataset-dir")
            if args.agent_endpoint:
                if not args.agent_endpoint.startswith("https://"):
                    raise ValueError("Agent endpoint must be an https URL")
                args.agent_revision = "hosted"
            elif not re.fullmatch(r"[0-9a-f]{40}", args.agent_revision):
                raise ValueError("Use a pinned 40-character HF model revision")
            elif args.agent_model != DEFAULT_MODEL and args.agent_revision == DEFAULT_REVISION:
                raise ValueError("Supply the coding model's own revision")
            if "sft" in ablations and not args.checkpoint.startswith("/checkpoints/"):
                raise ValueError("SFT checkpoint must be a path on the Modal checkpoint volume")
        if (args.live or args.mock) and len(trials) > args.max_trials:
            raise ValueError(f"Plan has {len(trials)} trials; explicitly raise --max-trials")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    plan = {
        "schema_version": 1, "mode": "live" if args.live else "mock", "harness_commit": harness_commit(),
        "tasks_sha256": digest(args.tasks), "trials": trials,
        "agent_model": args.agent_model, "agent_revision": args.agent_revision,
        **({"agent_endpoint": args.agent_endpoint} if args.agent_endpoint else {}),
        "agent_context": args.agent_context, "arbiter_model": "qwen",
        "checkpoint": args.checkpoint, "max_steps": args.max_steps,
        "model_timeout": args.model_timeout, "tool_timeout": args.tool_timeout,
        "trial_timeout": args.trial_timeout,
        "dataset_dir": str(Path(args.dataset_dir).resolve()) if args.dataset_dir else None,
    }
    if not (args.live or args.mock):
        print(json.dumps({"dry_run": True, **plan}, indent=2))
        return 0

    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "launcher.lock"
    with lock.open("x"):
        pass
    try:
        images = None
        if args.live:
            plan["cooperbench_revision"] = installed_revision()
            plan["images"] = pin_images(tasks, args.images)
            images = root / "pinned-images.json"
        plan_path = root / "plan.json"
        if plan_path.exists():
            if not args.resume or json.loads(plan_path.read_text(encoding="utf-8")) != plan:
                raise ValueError("Existing plan: use --resume with identical configuration or a new output directory")
        else:
            if args.resume:
                raise ValueError("Cannot resume without an existing plan")
            atomic_json(plan_path, plan)
        if images:
            atomic_json(images, plan["images"])
        results_path = root / "results.json"
        before = results_path.read_bytes() if results_path.exists() else None
        for attempt in range(20):
            context, agent_factory, arbiter_factory = (
                modal_factories(args, ablations) if args.live else (nullcontext(), None, None))
            try:
                with context:
                    return execute_matrix(args, plan, root, images, agent_factory, arbiter_factory)
            except Exception as error:
                # Modal limits how fast apps can be created; wait and try again if no trial has started.
                started = (results_path.read_bytes() if results_path.exists() else None) != before
                if "rate limit" not in str(error).lower() or started or attempt == 19:
                    raise
                pause(30 + random.random() * 30)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
