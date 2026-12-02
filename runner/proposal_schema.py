"""JSON schema for one coding-agent reply, kept in step with runner.orchestrator.validate_proposal.

Constrained decoding uses it so a small model cannot return malformed JSON or a
misplaced files_touched. It has no imports so the Modal container and the tests can load it.
"""
AGENT = {"type": "string", "enum": ["agent1", "agent2"]}
PATHS = {"type": "array", "items": {"type": "string"}}
NO_PATHS = {"type": "array", "maxItems": 0}


def _reply(action, paths):
    return {"type": "object", "additionalProperties": False, "required": ["thought", "action", "files_touched"],
            "properties": {"thought": {"type": "string", "maxLength": 1500}, "action": {"type": "object", "additionalProperties": False, **action},
                           "files_touched": paths}}


PROPOSAL_SCHEMA = {"anyOf": [
    {"type": "object", "additionalProperties": False, "required": ["done"],
     "properties": {"done": {"enum": [True]}}},
    _reply({"required": ["tool", "lines"],
            "properties": {"tool": {"enum": ["bash"]},
                           "lines": {"type": "array", "minItems": 1, "maxItems": 300,
                                     "items": {"type": "string", "maxLength": 2000}}}}, PATHS),
    _reply({"required": ["tool", "recipient", "content"],
            "properties": {"tool": {"enum": ["message"]}, "recipient": AGENT,
                           "content": {"type": "string", "minLength": 1, "maxLength": 4000}}}, NO_PATHS),
    _reply({"required": ["tool"], "properties": {"tool": {"enum": ["git_publish"]}}}, NO_PATHS),
    _reply({"required": ["tool", "peer"],
            "properties": {"tool": {"enum": ["git_fetch"]}, "peer": AGENT}}, NO_PATHS),
]}
