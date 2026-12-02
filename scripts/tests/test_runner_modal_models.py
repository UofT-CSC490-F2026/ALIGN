"""Exercise runner.modal_models with stand-ins for modal and vllm; no GPU or network."""
import importlib
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from runner.proposal_schema import PROPOSAL_SCHEMA


def fake_modules(calls):
    modal = types.ModuleType("modal")
    modal.parameter = lambda default=None: default
    modal.enter = lambda: (lambda function: function)
    modal.method = lambda: (lambda function: function)

    class App:
        def cls(self, **options):
            calls["cls_options"] = options
            return lambda cls: cls

    image = SimpleNamespace(add_local_python_source=lambda *names: ("image", names))
    modal_app = types.ModuleType("arbiter_training.modal_app")
    modal_app.app, modal_app.cache_volume, modal_app.inference_image = App(), "cache", image

    class LLM:
        def __init__(self, **options):
            calls["llm_options"] = options

    class Params:
        def __init__(self, **options):
            self.options = options

    vllm = types.ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams = LLM, Params
    sampling = types.ModuleType("vllm.sampling_params")
    sampling.StructuredOutputsParams = Params
    return {"modal": modal, "arbiter_training.modal_app": modal_app,
            "vllm": vllm, "vllm.sampling_params": sampling}


class FakeLLM:
    def __init__(self, token_count=5):
        self.token_count, self.seen = token_count, []

    def get_tokenizer(self):
        outer = self
        class Tokenizer:
            def apply_chat_template(self, messages, **options):
                outer.seen.append(options)
                return "PROMPT"
            def encode(self, prompt, add_special_tokens):
                return list(range(outer.token_count))
        return Tokenizer()

    def generate(self, prompts, params, use_tqdm):
        self.seen.append(params.options)
        output = SimpleNamespace(text='{"done":true}', finish_reason="stop", token_ids=[1, 2, 3])
        return [SimpleNamespace(outputs=[output], prompt_token_ids=[0] * self.token_count)]


class CodingModelTests(unittest.TestCase):
    def setUp(self):
        self.calls = {}
        patcher = patch.dict(sys.modules, fake_modules(self.calls))
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.modules.pop("runner.modal_models", None)
        self.addCleanup(sys.modules.pop, "runner.modal_models", None)
        self.module = importlib.import_module("runner.modal_models")

    def model(self, model_id="Qwen/Qwen3.5-9B", context=100, tokens=5):
        model = self.module.CodingModel()
        model.model_id, model.revision, model.context_length = model_id, "rev", context
        model.llm = FakeLLM(tokens)
        return model

    def test_container_gets_both_packages_and_a_gpu(self):
        self.assertEqual(self.module.coding_image, ("image", ("arbiter_training", "runner")))
        self.assertEqual(self.calls["cls_options"]["gpu"], "H100")

    def test_setup_loads_the_pinned_revision(self):
        model = self.model()
        model.setup()
        self.assertEqual(self.calls["llm_options"],
                         {"model": "Qwen/Qwen3.5-9B", "revision": "rev", "max_model_len": 100, "enforce_eager": True})

    def test_generate_constrains_replies_to_the_proposal_schema(self):
        model = self.model()
        result = model.generate(["message"], 10)
        self.assertEqual(result, {"text": '{"done":true}', "finish_reason": "stop",
                                  "prompt_tokens": 5, "completion_tokens": 3})
        sampling = model.llm.seen[1]
        self.assertEqual((sampling["temperature"], sampling["max_tokens"]), (0, 10))
        self.assertEqual(sampling["structured_outputs"].options, {"json": PROPOSAL_SCHEMA})

    def test_thinking_is_disabled_only_for_qwen(self):
        qwen = self.model("Qwen/Qwen3.5-9B")
        qwen.generate([], 10)
        other = self.model("other/model")
        other.generate([], 10)
        self.assertTrue(qwen.llm.seen[0]["enable_thinking"] is False)
        self.assertNotIn("enable_thinking", other.llm.seen[0])

    def test_gpt_oss_prompt_goes_straight_to_the_final_channel(self):
        model = self.model("openai/gpt-oss-120b")
        prompts = []
        generate = model.llm.generate
        model.llm.generate = lambda batch, params, use_tqdm: prompts.extend(batch) or generate(batch, params, use_tqdm)
        model.generate([], 10)
        self.assertEqual(prompts, ["PROMPT<|channel|>final<|message|>"])

    def test_prompt_over_the_context_limit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "context exceeds"):
            self.model(context=100, tokens=95).generate([], 10)


if __name__ == "__main__":
    unittest.main()
