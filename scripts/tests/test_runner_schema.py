"""The constrained-decoding schema describes model replies; after conversion they must pass validate_proposal."""
import unittest

from runner.model_adapter import reply_to_proposal
from runner.orchestrator import validate_proposal
from runner.proposal_schema import PROPOSAL_SCHEMA


def matches(value, schema):
    """Small JSON Schema checker for the keywords the proposal schema uses."""
    if "anyOf" in schema:
        return any(matches(value, option) for option in schema["anyOf"])
    if "enum" in schema:
        return any(value == item and type(value) is type(item) for item in schema["enum"])
    kind = schema["type"]
    if kind == "string":
        return (isinstance(value, str)
                and schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value)))
    if kind == "array":
        return (isinstance(value, list)
                and schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value))
                and all(matches(item, schema["items"]) for item in value if "items" in schema))
    if not isinstance(value, dict) or not set(schema["required"]) <= set(value):
        return False
    if schema["additionalProperties"] is False and not set(value) <= set(schema["properties"]):
        return False
    return all(matches(item, schema["properties"][key]) for key, item in value.items())


def reply(action, paths=(), thought="Next step"):
    return {"thought": thought, "action": action, "files_touched": list(paths)}


class ProposalSchemaTests(unittest.TestCase):
    def test_valid_replies_pass_both(self):
        for model_reply, command in (
            (reply({"tool": "bash", "lines": ["ls"]}), "ls"),
            (reply({"tool": "bash", "lines": ["echo a", "  echo b"]}, ["a.py"]), "echo a\n  echo b"),
            (reply({"tool": "message", "recipient": "agent2", "content": "hi"}), None),
            (reply({"tool": "git_publish"}), None),
            (reply({"tool": "git_fetch", "peer": "agent1"}), None),
        ):
            with self.subTest(reply=model_reply):
                self.assertTrue(matches(model_reply, PROPOSAL_SCHEMA))
                proposal = reply_to_proposal(model_reply)
                self.assertEqual(validate_proposal(proposal), proposal)
                self.assertNotIn("thought", proposal)
                self.assertEqual(proposal["action"].get("command"), command)

    def test_done_passes_the_schema(self):
        self.assertTrue(matches({"done": True}, PROPOSAL_SCHEMA))
        self.assertFalse(matches({"done": False}, PROPOSAL_SCHEMA))

    def test_invalid_replies_fail_both(self):
        for model_reply in (
            {"thought": "x", "action": {"tool": "bash", "lines": ["ls"], "files_touched": []}},
            reply({"tool": "bash", "lines": []}),
            reply({"tool": "message", "recipient": "agent2", "content": "hi"}, ["a.py"]),
            reply({"tool": "message", "recipient": "agent2", "content": ""}),
            reply({"tool": "message", "recipient": "agent2", "content": "x" * 4001}),
            reply({"tool": "message", "recipient": "agent3", "content": "hi"}),
            reply({"tool": "git_publish"}, ["a.py"]),
            reply({"tool": "git_fetch", "peer": "agent3"}),
            reply({"tool": "git_fetch", "peer": "agent1"}, ["a.py"]),
            reply({"tool": "rm", "lines": ["ls"]}),
            reply({"tool": "bash", "lines": ["ls"], "extra": 1}),
        ):
            with self.subTest(reply=model_reply):
                self.assertFalse(matches(model_reply, PROPOSAL_SCHEMA))
                with self.assertRaises(ValueError):
                    validate_proposal(reply_to_proposal(model_reply))

    def test_runner_also_accepts_what_the_schema_is_stricter_about(self):
        # Hosted models are not constrained by the schema: a missing thought or a plain command still runs.
        for model_reply in ({"action": {"tool": "bash", "lines": ["ls"]}, "files_touched": []},
                            {"action": {"tool": "bash", "command": "ls"}, "files_touched": []}):
            with self.subTest(reply=model_reply):
                self.assertFalse(matches(model_reply, PROPOSAL_SCHEMA))
                validate_proposal(reply_to_proposal(model_reply))

    def test_joined_command_over_the_runner_limit_is_rejected(self):
        # The schema cannot limit the total length of all lines; the runner rejects it and the agent retries.
        model_reply = reply({"tool": "bash", "lines": ["x" * 2000] * 9})
        self.assertTrue(matches(model_reply, PROPOSAL_SCHEMA))
        with self.assertRaises(ValueError):
            validate_proposal(reply_to_proposal(model_reply))


if __name__ == "__main__":
    unittest.main()
