"""The constrained-decoding schema must accept and reject the same replies as validate_proposal."""
import unittest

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
        return (isinstance(value, list) and len(value) <= schema.get("maxItems", len(value))
                and all(matches(item, schema["items"]) for item in value if "items" in schema))
    if not isinstance(value, dict) or not set(schema["required"]) <= set(value):
        return False
    if schema["additionalProperties"] is False and not set(value) <= set(schema["properties"]):
        return False
    return all(matches(item, schema["properties"][key]) for key, item in value.items())


def reply(action, paths=()):
    return {"action": action, "files_touched": list(paths)}


class ProposalSchemaTests(unittest.TestCase):
    def test_valid_replies_pass_both(self):
        for proposal in (
            reply({"tool": "bash", "command": "ls"}),
            reply({"tool": "bash", "command": "echo a\necho b"}, ["a.py"]),
            reply({"tool": "message", "recipient": "agent2", "content": "hi"}),
            reply({"tool": "git_publish"}),
            reply({"tool": "git_fetch", "peer": "agent1"}),
        ):
            with self.subTest(proposal=proposal):
                self.assertTrue(matches(proposal, PROPOSAL_SCHEMA))
                self.assertEqual(validate_proposal(proposal), proposal)

    def test_done_passes_the_schema(self):
        self.assertTrue(matches({"done": True}, PROPOSAL_SCHEMA))
        self.assertFalse(matches({"done": False}, PROPOSAL_SCHEMA))

    def test_invalid_replies_fail_both(self):
        for proposal in (
            {"action": {"tool": "bash", "command": "ls", "files_touched": []}},
            reply({"tool": "bash", "command": ""}),
            reply({"tool": "bash", "command": "x" * 16001}),
            reply({"tool": "message", "recipient": "agent2", "content": "hi"}, ["a.py"]),
            reply({"tool": "message", "recipient": "agent2", "content": ""}),
            reply({"tool": "message", "recipient": "agent2", "content": "x" * 4001}),
            reply({"tool": "message", "recipient": "agent3", "content": "hi"}),
            reply({"tool": "git_publish"}, ["a.py"]),
            reply({"tool": "git_fetch", "peer": "agent3"}),
            reply({"tool": "git_fetch", "peer": "agent1"}, ["a.py"]),
            reply({"tool": "rm", "command": "ls"}),
            reply({"tool": "bash", "command": "ls", "extra": 1}),
        ):
            with self.subTest(proposal=proposal):
                self.assertFalse(matches(proposal, PROPOSAL_SCHEMA))
                with self.assertRaises(ValueError):
                    validate_proposal(proposal)


if __name__ == "__main__":
    unittest.main()
