"""Warm, private Modal coding-model service for the experiment launcher.

The two agents share this model, but keep their own conversation and usage
state in the local runner. Reuse Person 2's existing Modal app and cache.
"""
import modal

from arbiter_training.modal_app import app, cache_volume, inference_image
from runner.proposal_schema import PROPOSAL_SCHEMA

# This module imports arbiter_training and runner, so the container needs both packages.
coding_image = inference_image.add_local_python_source("arbiter_training", "runner")


@app.cls(
    image=coding_image,
    gpu="H100",
    max_containers=1,
    startup_timeout=3600,
    timeout=10800,
    volumes={"/root/.cache/huggingface": cache_volume},
)
class CodingModel:
    model_id: str = modal.parameter()
    revision: str = modal.parameter()
    context_length: int = modal.parameter(default=32768)

    @modal.enter()
    def setup(self):
        from vllm import LLM

        self.llm = LLM(model=self.model_id, revision=self.revision,
                       max_model_len=self.context_length, enforce_eager=True)

    @modal.method()
    def generate(self, messages, max_tokens):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        tokenizer = self.llm.get_tokenizer()
        options = {"tokenize": False, "add_generation_prompt": True}
        if self.model_id.lower().startswith("qwen/"):
            options["enable_thinking"] = False
        prompt = tokenizer.apply_chat_template(messages, **options)
        if "gpt-oss" in self.model_id.lower():
            # Harmony template: go straight to the final channel so the reply is only the JSON (as arbiter_training does).
            prompt += "<|channel|>final<|message|>"
        length = len(tokenizer.encode(prompt, add_special_tokens=False))
        if length + max_tokens > self.context_length:
            raise ValueError("Coding model context exceeds configured limit")
        params = SamplingParams(
            temperature=0, max_tokens=max_tokens,
            structured_outputs=StructuredOutputsParams(json=PROPOSAL_SCHEMA))
        result = self.llm.generate([prompt], params, use_tqdm=False)[0]
        output = result.outputs[0]
        return {"text": output.text, "finish_reason": output.finish_reason,
                "prompt_tokens": len(result.prompt_token_ids),
                "completion_tokens": len(output.token_ids)}
