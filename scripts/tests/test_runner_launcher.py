"""Offline launcher tests: no Docker, Modal import or paid calls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from runner.deadline import TrialDeadline
from runner.launch_experiments import ModalAgentClient, atomic_json, digest, main, trial_matrix
from scripts.normalize_tasks import normalized_custom, write_output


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


if __name__ == "__main__":
    unittest.main()
