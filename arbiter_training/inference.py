"""Person 1 compatible synchronous interface for a warm Modal arbiter.

Use inside ``with arbiter_training.modal_app.app.run():`` for an ephemeral app.
No endpoint or deployment is created by importing this module.
"""

import copy
import json
import time

import modal.exception

from .contract import messages_for_observation, parse_decision, require_output_count
from .modal_app import ArbiterModel, _decision_text


OBSERVATION_CHARS = 16000
# Dropped connections and container restarts; a timeout or a bug in the remote code is not retried.
TRANSIENT_ERRORS = (ConnectionError, modal.exception.ConnectionError, modal.exception.InternalFailure)


def _fit(observation: dict, budget: int) -> dict:
    """Return a copy whose JSON is at most about `budget` characters, cutting the longest strings first."""
    item = copy.deepcopy(observation)

    def leaves(node, found, skip=()):
        for key, value in (node.items() if isinstance(node, dict) else enumerate(node)):
            if key in skip:
                continue
            if isinstance(value, str) and len(value) > 400:
                found.append((len(value), node, key))
            elif isinstance(value, (dict, list)):
                leaves(value, found)
        return found

    # Each cut halves a string longer than 400 characters, so the loop ends.
    while len(json.dumps(item, ensure_ascii=False)) > budget:
        # Goals are cut last: they are what the arbiter judges against.
        found = leaves(item, [], skip=("agent_goals",)) or leaves(item, [])
        if not found:
            break
        size, node, key = max(found, key=lambda entry: entry[0])
        keep = max(200, size // 2)
        node[key] = node[key][:keep * 2 // 3] + "\n...[shortened for the arbiter]...\n" + node[key][-keep // 3:]
    return item


class ModalArbiter:
    def __init__(self, model: str = "qwen", adapter_path: str = "",
                 invalid_policy: str = "raise", remote_model=None):
        if model not in {"qwen", "gpt-oss"}:
            raise ValueError("model must be qwen or gpt-oss")
        if adapter_path and model != "qwen":
            raise ValueError("The current adapter is available only for Qwen")
        if invalid_policy not in {"query", "raise"}:
            raise ValueError("invalid_policy must be query or raise")
        self.model = model
        self.invalid_policy = invalid_policy
        self.remote_model = remote_model or ArbiterModel(
            model_name=model, adapter_path=adapter_path)

    def decide(self, observation: dict) -> dict:
        return self.decide_many([observation])[0]

    def decide_many(self, observations: list[dict]) -> list[dict]:
        if not observations:
            return []
        # The model context is 8,192 tokens. A long patch or tool output in the observation used to
        # raise in the container and end the trial, so oversized text is shortened first.
        budget, transient = OBSERVATION_CHARS, 0
        while True:
            prompts = [messages_for_observation(_fit(item, budget)) for item in observations]
            try:
                outputs = self.remote_model.decide_batch.remote(prompts)
                break
            except ValueError as error:
                if "context exceeds" not in str(error) or budget < 4000:
                    raise
                budget //= 2
            except TRANSIENT_ERRORS:
                transient += 1
                if transient > 3:
                    raise
                time.sleep(5 * transient)
        require_output_count(outputs, observations)
        decisions = []
        for observation, result in zip(observations, outputs):
            try:
                decisions.append(parse_decision(_decision_text(
                    self.model, result["text"]), observation=observation,
                    enforceable=True))
            except ValueError:
                if self.invalid_policy == "raise":
                    raise
                decisions.append({
                    "action": "query",
                    "reason": "The arbiter response was invalid; inspect the proposal before acting.",
                    "affected_agents": [observation["actor_id"]],
                    "evidence": {"proposal_sequence": observation["proposal_sequence"],
                                 "error": "invalid_model_output"},
                })
        return decisions
