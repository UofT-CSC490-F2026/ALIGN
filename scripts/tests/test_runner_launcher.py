"""Offline launcher tests: no Docker, Modal import or paid calls."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from runner import launch_experiments as launcher
from runner.deadline import TrialDeadline
from runner.event_writer import EventWriter
from runner.launch_experiments import (HostedAgentClient, ModalAgentClient, atomic_json, digest,
                                       inspect_attempt, main, modal_factories, pin_images, trial_matrix)
from runner.model_adapter import ChatAgent, ModelUnavailable
from scripts.normalize_tasks import normalized_custom, write_output


def write_tasks(root):
    write_output(normalized_custom(Path("scripts/examples"), "v1"), root / "tasks", "custom", "v1", "all")
    return root / "tasks" / "tasks.jsonl"


def reply(content, finish="stop", usage=True):
    data = {"choices": [{"finish_reason": finish, "message": {"content": content}}]}
    if usage:
        data["usage"] = {"prompt_tokens": 20, "completion_tokens": 5}
    return raw(json.dumps(data))


def raw(text, status="200"):
    """What `modal curl -s -w '\\n%{http_code}'` prints: the body, then the HTTP status on its own line."""
    return f"{text}\n{status}"


class LauncherTests(unittest.TestCase):
    def test_atomic_json_is_byte_stable(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.json"
            value = {"z": "é", "a": 1}
            expected = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
            atomic_json(path, value)
            self.assertEqual(path.read_bytes(), expected)
            checksum = digest(path)
            atomic_json(path, {"a": 1, "z": "é"})
            self.assertEqual(digest(path), checksum)
            self.assertFalse(path.with_suffix(".tmp").exists())
            atomic_json(path, {"a": 2})
            self.assertEqual(json.loads(path.read_bytes()), {"a": 2})
            self.assertFalse(path.with_suffix(".tmp").exists())

    def test_matrix(self):
        trials = trial_matrix(["a", "b"], [42, 43], ["none", "pretrained", "sft"])
        self.assertEqual(len(trials), 12)
        self.assertEqual(len({row["id"] for row in trials}), 12)
        self.assertEqual({row["ablation"] for row in trials}, {"none", "pretrained", "sft"})

    def test_mock_matrix_and_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_output(normalized_custom(Path("scripts/examples"), "v1"),
                         root / "tasks", "custom", "v1", "all")
            output = root / "runs"
            args = ["--tasks", str(root / "tasks" / "tasks.jsonl"),
                    "--output-dir", str(output), "--limit", "1"]
            self.assertEqual(main(args), 0)
            self.assertFalse(output.exists())
            self.assertEqual(main(args + ["--mock"]), 0)
            results = json.loads((output / "results.json").read_text())
            plan = json.loads((output / "plan.json").read_bytes())
            self.assertEqual(plan["model_timeout"], 10800)
            self.assertEqual(plan["trial_timeout"], 10800)
            self.assertEqual(plan["tool_timeout"], 30)
            self.assertEqual(len(results), 3)
            self.assertTrue(all(row["status"] == "completed" for row in results))
            self.assertEqual(main(args + ["--mock", "--resume"]), 0)
            self.assertEqual(json.loads((output / "results.json").read_text()), results)
            self.assertEqual(len(list(output.glob("trial-*/attempt-*"))), 3)
            with self.assertRaises(ValueError):
                main(args + ["--mock", "--resume", "--max-steps", "3"])

    def test_modal_client_counts_usage_and_rejects_truncation(self):
        call = Mock()
        call.get.return_value = {"text": '{"done":true}', "finish_reason": "stop",
                                 "prompt_tokens": 12, "completion_tokens": 3}
        remote = SimpleNamespace(generate=SimpleNamespace(spawn=Mock(return_value=call)))
        client = ModalAgentClient(remote, TrialDeadline(60), 10)
        self.assertEqual(client.generate([]), {"done": True})
        self.assertEqual((client.input_tokens, client.output_tokens), (12, 3))
        call.get.return_value["finish_reason"] = "length"
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            client.generate([])
        call.get.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            client.generate([])
        call.cancel.assert_called_once()
        self.assertFalse(client.usage_known)
        call.get.side_effect = ValueError("Coding model context exceeds configured limit")
        with self.assertRaisesRegex(ModelUnavailable, "context exceeds"):
            client.generate([])

    def test_modal_spawn_failure_preserves_error_and_marks_usage_unknown(self):
        remote = Mock()
        failure = RuntimeError("model unavailable at startup")
        remote.generate.spawn.side_effect = failure
        client = ModalAgentClient(remote, TrialDeadline(60), 10)
        with self.assertRaises(RuntimeError) as raised:
            client.generate([])
        self.assertIs(raised.exception, failure)
        self.assertFalse(client.usage_known)
        remote.generate.spawn.return_value.cancel.assert_not_called()

    def test_modal_client_keeps_the_original_error_when_cancel_fails(self):
        call = Mock()
        call.get.side_effect = TimeoutError()
        call.cancel.side_effect = RuntimeError("already finished")
        remote = SimpleNamespace(generate=SimpleNamespace(spawn=Mock(return_value=call)))
        with self.assertRaises(TimeoutError):
            ModalAgentClient(remote, TrialDeadline(60), 10).generate([])

    def test_modal_client_marks_missing_usage_and_rejects_non_objects(self):
        call = Mock()
        call.get.return_value = {"text": "[1]", "finish_reason": "stop"}
        remote = SimpleNamespace(generate=SimpleNamespace(spawn=Mock(return_value=call)))
        client = ModalAgentClient(remote, TrialDeadline(60), 10)
        with self.assertRaisesRegex(ValueError, "Expected JSON object"):
            client.generate([])
        self.assertFalse(client.usage_known)


class HostedAgentClientTests(unittest.TestCase):
    def client(self):
        return HostedAgentClient("https://example.modal.direct/", "deepseek", TrialDeadline(600), 30)

    def run_with(self, *outputs):
        client = self.client()
        with patch.object(launcher, "post", side_effect=list(outputs)) as post, \
             patch.object(launcher, "pause") as sleep:
            result = client.generate([{"role": "user", "content": "hi"}])
        return client, result, post, sleep

    def test_reply_is_parsed_and_usage_counted(self):
        client, result, post, _ = self.run_with(reply('{"done": true}'))
        self.assertEqual(result, {"done": True})
        self.assertEqual((client.input_tokens, client.output_tokens, client.usage_known), (20, 5, True))
        command, body, _ = post.call_args.args
        self.assertEqual(command[1:4], ["-m", "modal", "curl"])
        self.assertEqual(command[command.index("-w") + 1], "\n%{http_code}")
        self.assertIn("https://example.modal.direct/v1/chat/completions", command)
        body = json.loads(body)
        self.assertEqual((body["model"], body["temperature"], body["max_tokens"]), ("deepseek", 0, 4000))

    def test_code_fences_are_removed(self):
        for text in ('```json\n{"done": true}\n```', '```{"done": true}```', '```\n{"done": true}',
                     '```json {"done": true}\n```', '```json\n{"done": true}\n```\nI am done.'):
            with self.subTest(text=text):
                self.assertEqual(self.run_with(reply(text))[1], {"done": True})

    def test_fences_inside_the_reply_are_kept(self):
        lines = ["cat > README.md <<'EOF'", "```python", "x = 1", "```", "EOF"]
        inner = json.dumps({"thought": "docs", "action": {"tool": "bash", "lines": lines}, "files_touched": []})
        self.assertEqual(self.run_with(reply("```json\n" + inner + "\n```"))[1]["action"]["lines"], lines)

    def test_rate_limits_server_errors_and_bad_output_are_retried_with_backoff(self):
        client, result, post, sleep = self.run_with(
            raw("not json"), subprocess.TimeoutExpired("modal", 1), raw("", "000"), raw("{}", "429"),
            raw('{"error": {"code": null, "message": "The server had an error"}}', "500"), reply('{"done": true}'))
        self.assertEqual(result, {"done": True})
        self.assertEqual(post.call_count, 6)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [3, 6, 12, 24, 48])

    def test_persistent_failure_raises_without_a_last_sleep(self):
        client = self.client()
        with patch.object(launcher, "post", return_value=raw("busy", "503")) as post, \
             patch.object(launcher, "pause") as sleep:
            with self.assertRaisesRegex(ModelUnavailable, "HTTP 503"):
                client.generate([])
        self.assertEqual((post.call_count, sleep.call_count), (6, 5))
        self.assertFalse(client.usage_known)

    def test_other_http_errors_and_empty_answers_fail_at_once(self):
        cases = ((raw('{"error": {"message": "context too long, shorten it and try again"}}', "400"), "HTTP 400"),
                 (raw('{"choices": []}'), "HTTP 200"), (raw("[1, 2]"), "HTTP 200"), ("", "HTTP 000"))
        for output, message in cases:
            with self.subTest(message=message, output=output):
                # Empty output means modal printed nothing (no HTTP status): retried, then reported as 000.
                attempts = [output] * 6 if output == "" else [output]
                with patch.object(launcher, "post", side_effect=attempts) as post, \
                     patch.object(launcher, "pause"):
                    with self.assertRaisesRegex(ModelUnavailable, message):
                        self.client().generate([])
                self.assertEqual(post.call_count, len(attempts))

    def test_cut_off_empty_and_non_object_replies_are_rejected(self):
        cases = ((reply('{"do', finish="length"), "cut off"), (reply(""), "Empty reply"),
                 (reply("[1]"), "Expected JSON object"))
        for output, message in cases:
            with self.subTest(message=message):
                with patch.object(launcher, "post", return_value=output):
                    with self.assertRaisesRegex(ValueError, message):
                        self.client().generate([])

    def test_missing_usage_is_recorded(self):
        client, _, _, _ = self.run_with(reply('{"done": true}', usage=False))
        self.assertFalse(client.usage_known)


class PostTests(unittest.TestCase):
    def test_pause_waits(self):
        self.assertIsNone(launcher.pause(0))

    def test_returns_the_output(self):
        echo = [sys.executable, "-c", "import sys; print(sys.stdin.read().upper(), end='')"]
        self.assertEqual(launcher.post(echo, "hello", 30), "HELLO")

    def test_timeout_stops_the_child_process_too(self):
        with TemporaryDirectory() as tmp:
            marker = Path(tmp) / "still-running"
            child = f"import time; time.sleep(2); open({str(marker)!r}, 'w').close()"
            parent = [sys.executable, "-c",
                      f"import subprocess, sys; subprocess.call([sys.executable, '-c', {child!r}])"]
            with self.assertRaises(subprocess.TimeoutExpired):
                launcher.post(parent, "", 0.5)
            import time
            time.sleep(3)
            self.assertFalse(marker.exists())

    def test_windows_stops_the_process_tree_with_taskkill(self):
        process = Mock(pid=42)
        process.communicate.side_effect = [subprocess.TimeoutExpired("modal", 1), ("", "")]
        with patch.object(launcher.subprocess, "Popen", return_value=process), \
             patch.object(launcher.os, "name", "nt"), patch.object(launcher.subprocess, "run") as run:
            with self.assertRaises(subprocess.TimeoutExpired):
                launcher.post(["modal"], "", 1)
        self.assertEqual(run.call_args.args[0], ["taskkill", "/T", "/F", "/PID", "42"])


class ImageAndBundleTests(unittest.TestCase):
    TASK = {"task_key": "cooperbench:pallets_click_task:task2956:f1-f2:rev"}

    def pin(self, images, stdout="sha256:" + "a" * 64):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.json"
            path.write_text(json.dumps(images), encoding="utf-8")
            with patch.object(launcher, "cooperbench_identity", return_value=("pallets_click_task", 2956, [1, 2])), \
                 patch.object(launcher.subprocess, "run",
                              return_value=subprocess.CompletedProcess([], 0, stdout=stdout + "\n")) as run:
                return pin_images([self.TASK, self.TASK], path), run

    def test_images_are_pinned_once_per_task(self):
        pinned, run = self.pin({"pallets_click_task:task2956": "align-click2956:offline-v2"})
        self.assertEqual(pinned, {"pallets_click_task:task2956": "sha256:" + "a" * 64})
        run.assert_called_once()

    def test_missing_or_unsafe_images_are_rejected(self):
        for images, stdout in (({}, "sha256:" + "a" * 64),
                               ({"pallets_click_task:task2956": "-flag"}, "sha256:" + "a" * 64),
                               ({"pallets_click_task:task2956": "image"}, "not-an-id")):
            with self.subTest(images=images, stdout=stdout):
                with self.assertRaises(ValueError):
                    self.pin(images, stdout)

    def test_attempt_checks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "runs"
            args = ["--tasks", str(write_tasks(root)), "--output-dir", str(output), "--limit", "1",
                    "--ablations", "pretrained", "--max-trials", "1", "--mock"]
            self.assertEqual(main(args), 0)
            attempt = next(output.glob("trial-*/attempt-*"))
            trial = json.loads((output / "plan.json").read_text())["trials"][0]
            with self.assertRaisesRegex(ValueError, "exactly one"):
                inspect_attempt(root, trial, False)
            with self.assertRaisesRegex(ValueError, "does not match"):
                inspect_attempt(attempt, {**trial, "seed": 7}, False)
            with self.assertRaisesRegex(ValueError, "training variant"):
                inspect_attempt(attempt, trial, True)

    def test_live_attempt_accepts_matching_fine_tuned_bundle(self):
        trial = {"task_key": "fixture", "seed": 42, "ablation": "sft"}
        writer = EventWriter(task_key="fixture", seed=42, arbiter_condition="llm",
                             agent_config={}, arbiter_config={"training": "sft"})
        writer.finish("completed")
        with TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            run_dir = attempt / writer.run_key
            bundle = run_dir / "bundle"
            writer.write_bundle(run_dir / "events.jsonl", bundle)
            self.assertEqual(inspect_attempt(attempt, trial, live=True), {
                "status": "completed", "run_key": writer.run_key, "bundle": str(bundle.resolve())})

    def test_resume_keeps_or_retries_broken_attempts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "runs"
            args = ["--tasks", str(write_tasks(root)), "--output-dir", str(output), "--limit", "1",
                    "--ablations", "none", "--max-trials", "1", "--mock"]
            self.assertEqual(main(args), 0)
            for bundle in output.glob("trial-*/attempt-*/*/bundle/events.jsonl"):
                bundle.write_text("broken", encoding="utf-8")
            self.assertEqual(main(args + ["--resume"]), 1)
            self.assertEqual(json.loads((output / "results.json").read_text())[0]["status"], "incomplete")
            self.assertEqual(main(args + ["--resume", "--retry-failed"]), 0)
            self.assertEqual(len(list(output.glob("trial-*/attempt-*"))), 2)

    def test_exit_code_that_disagrees_with_the_bundle_is_a_launcher_error(self):
        real = launcher.run
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "runs"
            with patch.object(launcher, "run", side_effect=lambda *a, **k: (real(*a, **k), 1)[1]):
                code = main(["--tasks", str(write_tasks(root)), "--output-dir", str(output), "--limit", "1",
                             "--ablations", "none", "--max-trials", "1", "--mock"])
            self.assertEqual(code, 1)
            row = json.loads((output / "results.json").read_text())[0]
            self.assertEqual((row["status"], row["error_type"]), ("launcher_error", "ValueError"))


class FactoryTests(unittest.TestCase):
    def args(self, endpoint=None):
        return SimpleNamespace(agent_endpoint=endpoint, agent_model="model", agent_revision="r" * 40,
                               agent_context=32768, checkpoint="/checkpoints/adapter")

    def test_hosted_agent_without_model_arbiter_needs_no_modal_app(self):
        context, agent_factory, arbiter_factory = modal_factories(
            self.args("https://example.modal.direct"), ["none", "rule_based"])
        self.assertIsInstance(context, nullcontext)
        self.assertIsNone(arbiter_factory)
        agent = agent_factory(SimpleNamespace(model_timeout=5), TrialDeadline(60))
        self.assertIsInstance(agent, ChatAgent)
        self.assertIsInstance(agent.client, HostedAgentClient)

    def fake_modules(self, created):
        inference = ModuleType("arbiter_training.inference")
        modal_app = ModuleType("arbiter_training.modal_app")
        models = ModuleType("runner.modal_models")

        class ModalArbiter:
            def __init__(self, **options):
                created.append(("arbiter", options))

        class ArbiterModel:
            @staticmethod
            def with_options(**options):
                return lambda **kwargs: ("remote", kwargs["adapter_path"])

        inference.ModalArbiter = ModalArbiter
        modal_app.ArbiterModel, modal_app.app = ArbiterModel, SimpleNamespace(run=lambda: "app-context")
        models.CodingModel = lambda **options: created.append(("coding", options)) or "coding-model"
        return {"arbiter_training.inference": inference, "arbiter_training.modal_app": modal_app,
                "runner.modal_models": models}

    def test_model_arbiters_and_agents(self):
        for endpoint, client in ((None, ModalAgentClient), ("https://example.modal.direct", HostedAgentClient)):
            with self.subTest(endpoint=endpoint):
                created = []
                with patch.dict(sys.modules, self.fake_modules(created)):
                    context, agent_factory, arbiter_factory = modal_factories(
                        self.args(endpoint), ["none", "pretrained", "sft", "monitor"])
                self.assertEqual(context, "app-context")
                arbiters = [options for kind, options in created if kind == "arbiter"]
                self.assertEqual([options["adapter_path"] for options in arbiters], ["", "/checkpoints/adapter"])
                self.assertTrue(all(options["invalid_policy"] == "query" for options in arbiters))
                self.assertEqual(any(kind == "coding" for kind, _ in created), endpoint is None)
                agent = agent_factory(SimpleNamespace(model_timeout=5), TrialDeadline(60))
                self.assertIsInstance(agent.client, client)
                arbiter_factory(SimpleNamespace(training="sft"))


class MainTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tasks = write_tasks(self.root)
        (self.root / "dataset").mkdir()
        (self.root / "images.json").write_text("{}", encoding="utf-8")

    def base(self, *extra):
        return ["--tasks", str(self.tasks), "--output-dir", str(self.root / "runs"), "--limit", "1", *extra]

    def live(self, *extra):
        return self.base("--live", "--images", str(self.root / "images.json"),
                         "--dataset-dir", str(self.root / "dataset"), *extra)

    def test_invalid_options_are_rejected(self):
        cases = (self.base("--ablations", "unknown"), self.base("--max-steps", "0"),
                 self.base("--limit", "0"), self.base("--retry-failed"),
                 self.base("--task-key", "missing"), self.base("--mock", "--max-trials", "1"),
                 self.base("--live"),
                 self.live("--agent-endpoint", "http://insecure"),
                 self.live("--agent-revision", "main"),
                 self.live("--agent-model", "other/model"),
                 self.live("--ablations", "sft", "--checkpoint", "adapter", "--max-trials", "1"))
        for argv in cases:
            with self.subTest(argv=argv[4:]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(argv)

    def test_plan_records_the_harness_commit(self):
        printed = io.StringIO()
        with redirect_stdout(printed):
            main(self.base())
        self.assertRegex(json.loads(printed.getvalue())["harness_commit"] or "", r"^[0-9a-f]{40}(-dirty)?$")
        with patch.object(launcher.subprocess, "run", side_effect=OSError("no git")):
            self.assertIsNone(launcher.harness_commit())

    def test_agent_context_must_leave_room_for_the_reply(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(self.base("--agent-context", "4000"))

    def test_repeated_values_are_rejected(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(self.base("--ablations", "none,none"))

    def test_known_task_key_is_selected(self):
        key = json.loads(self.tasks.read_text().splitlines()[0])["task_key"]
        self.assertEqual(main(self.base("--task-key", key)), 0)

    def test_resume_needs_an_existing_plan(self):
        with self.assertRaisesRegex(ValueError, "without an existing plan"):
            main(self.base("--mock", "--resume"))

    def live_run(self, contexts, *extra):
        recorded = {}

        def execute(args, plan, root, images, agent_factory, arbiter_factory):
            recorded.update(plan=plan, images=images)
            return 0

        with patch.object(launcher, "installed_revision", return_value="c" * 40), \
             patch.object(launcher, "pin_images", return_value={"repo:task1": "sha256:" + "b" * 64}), \
             patch.object(launcher, "modal_factories", side_effect=[(c, None, None) for c in contexts]), \
             patch.object(launcher, "execute_matrix", side_effect=execute), \
             patch.object(launcher, "pause") as sleep:
            code = main(self.live("--agent-endpoint", "https://example.modal.direct",
                                  "--ablations", "none", "--max-trials", "1", *extra))
        return code, recorded, sleep

    def test_live_run_pins_images_and_records_the_hosted_agent(self):
        code, recorded, sleep = self.live_run([nullcontext()])
        self.assertEqual(code, 0)
        plan = recorded["plan"]
        self.assertEqual((plan["agent_endpoint"], plan["agent_revision"]), ("https://example.modal.direct", "hosted"))
        printed = io.StringIO()
        with redirect_stdout(printed):
            main(self.base())
        self.assertNotIn("agent_endpoint", json.loads(printed.getvalue()))
        self.assertEqual(plan["cooperbench_revision"], "c" * 40)
        self.assertEqual(json.loads(recorded["images"].read_text()), {"repo:task1": "sha256:" + "b" * 64})
        sleep.assert_not_called()

    def test_app_rate_limit_is_retried(self):
        class Limited:
            def __enter__(self):
                raise RuntimeError("App creation rate limit exceeded")

            def __exit__(self, *exc):
                return False

        (self.root / "runs").mkdir()
        (self.root / "runs" / "results.json").write_text("[]", encoding="utf-8")
        code, _, sleep = self.live_run([Limited(), nullcontext()])
        self.assertEqual(code, 0)
        sleep.assert_called_once()

    def test_rate_limit_after_a_trial_started_is_not_retried(self):
        def execute(args, plan, root, images, agent_factory, arbiter_factory):
            (root / "results.json").write_text("[{}]", encoding="utf-8")
            raise RuntimeError("App creation rate limit exceeded")

        with patch.object(launcher, "installed_revision", return_value="c" * 40), \
             patch.object(launcher, "pin_images", return_value={}), \
             patch.object(launcher, "modal_factories", return_value=(nullcontext(), None, None)), \
             patch.object(launcher, "execute_matrix", side_effect=execute), \
             patch.object(launcher, "pause") as sleep:
            with self.assertRaisesRegex(RuntimeError, "rate limit"):
                main(self.live("--agent-endpoint", "https://example.modal.direct", "--ablations", "none",
                               "--max-trials", "1"))
        sleep.assert_not_called()

    def test_other_errors_are_not_retried(self):
        class Broken:
            def __enter__(self):
                raise RuntimeError("image build failed")

            def __exit__(self, *exc):
                return False

        with self.assertRaisesRegex(RuntimeError, "image build failed"):
            self.live_run([Broken()])

    def test_module_runs_as_a_script(self):
        with patch.object(sys, "argv", ["launch_experiments", "--help"]), redirect_stdout(io.StringIO()), \
             self.assertRaises(SystemExit) as stop:
            runpy.run_module("runner.launch_experiments", run_name="__main__")
        self.assertEqual(stop.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
