# Experiment launcher

Run the existing concurrent ALIGN runner on a local disposable Docker host,
using a single ephemeral Modal app for model inference. No public endpoint,
GPU on your laptop, or model training is required.

The three model roles are a shared coding agent model (both coding agents
have independent histories), pretrained Qwen arbiter, and Qwen + the existing
LoRA adapter. The default coding model is the pinned Qwen3.8-27B model; choose
another compatible chat model with --agent-model and its own --agent-revision
before freezing the experiment. Both arbiter variants reuse Person 2's Qwen3.5-9B base and code to preserve compatibility with the existing LoRA adapter. The larger coding model requires a live GPU memory smoke test.
Only selected models are invoked, with at most one H100 container per variant.
The existing adapter must be accessible in the active Modal workspace's
align-arbiter-checkpoints volume. Changing a checkpoint label does not train it.

## Setup

Follow runner/QUICKSTART.md for the pinned dataset, trusted task images, Docker
and pinned CooperBench installation. Install Modal locally and authenticate to
the workspace containing the checkpoint (modal setup). Keep hidden tests and
gold patches outside the agent containers. Use the normalized held-out task
file or explicit --task-key selections from the frozen split; the launcher
does not generate or redefine the train/test split.

Run from repository root. Commands below are single-line PowerShell-compatible
commands; replace paths with your actual normalized tasks, image map and dataset.

Plan (no GPU, no Docker, no output directory writes):

    py -m runner.launch_experiments --tasks normalized/heldout/tasks.jsonl --output-dir local-runs/heldout --limit 1

Free mock smoke, using a normalized custom fixture:

    py -m runner.launch_experiments --tasks normalized/fixture/tasks.jsonl --output-dir local-runs/launcher-smoke --limit 1 --mock

Live one-task, three-condition smoke (billable; explicitly authorized only):

    py -m runner.launch_experiments --tasks normalized/heldout/tasks.jsonl --images images.json --dataset-dir PATH_TO_PINNED_DATASET --output-dir local-runs/heldout --limit 1 --live

Choose only the baseline or one arbiter variant with --ablations none,
--ablations pretrained, or --ablations sft. The default runs all three.
The optional monitor and rule_based controls can also be included. For example,
with 5 selected tasks, 2 seed identifiers and 3 ablations:

    py -m runner.launch_experiments --tasks normalized/heldout/tasks.jsonl --images images.json --dataset-dir PATH_TO_PINNED_DATASET --output-dir local-runs/matrix --limit 5 --seeds 42,43 --max-trials 30 --live

Omit --limit to select every task in the file. Repeat --task-key to explicitly
select individual tasks. The default maximum is three trials; raise it
explicitly before scaling. This is a trial count cap, not a dollar cap.
Model calls have token/context limits. Each Modal coding or arbiter container has a
one-hour startup timeout and a three-hour input execution timeout. The launcher
also defaults to a three-hour remote-call wait and three-hour total deadline per
trial (including cold starts), whichever expires first. Docker tool timeout
remains 30 seconds. The three-hour trial deadline is not a matrix-wide or dollar cap.
Use Modal SDK 1.1.4 or newer for explicit startup_timeout support.
The seed is a trial identifier, not a guarantee of deterministic GPU inference.

The launcher runs trials serially to bound local Docker and GPU load. Agents
within each trial run concurrently, with one shared coding-model service.
Modal is lazy-started and scoped to the command; cold starts may occur after
idle scale-down. The coding client attempts cancellation on timeout; the
existing callable arbiter inherits runner deadline behavior. No persistent
public service is created. GPU charging is not estimated or guaranteed capped.
The arbiter callable currently does not expose complete token counts.

## Hosted coding agents

`--agent-endpoint` runs the coding agents on a Modal Model API service instead of loading a coding
model on our GPUs, for example `--agent-model deepseek-ai/DeepSeek-V4.1-Flash-1017
--agent-endpoint https://YOUR-MODEL-API-ENDPOINT`. Requests go through `modal curl`, so the local
Modal login signs them and the runner stores no token. Rate limits and dropped requests are retried
with backoff within the trial deadline. With a hosted agent, `none` and `rule_based` start no Modal
app; the arbiter setups start one for the arbiter only. Model API usage is billed per token and is
not covered by plan credits.

Agents reply with a `thought` and, for shell commands, a list of `lines` that the runner joins into
one script; edits use the `apply_patch` tool in the task image (`runner/images/click-offline.Dockerfile`).
Under heavy local Docker load, raise `--tool-timeout` (we used 120). The December 1 results and the
exact commands are in `results/live-20261201/README.md`.

## Artifacts and resumption

Each output directory has plan.json, pinned-images.json for live runs, and
results.json with trial IDs, condition, seed, status, run UUID and bundle path.
Each trial/attempt retains the runner's raw and staged bundles. The launcher
checks bundle integrity and the trial identity before accepting an outcome.
Launcher JSON artifacts use UTF-8 bytes with LF newlines on every platform.
Completed means execution completed, not that both benchmark goals passed.
Use the existing A2 import/evaluation pipeline for benchmark metrics.

Repeat the identical command with --resume to skip completed and previously
attempted trials; add --retry-failed to explicitly retry incomplete/failed
trials while preserving their prior artifacts. Do not silently discard failed
attempts from scientific reporting. Never use the same output directory for a
changed model, task matrix, image ID or budget. After a hard process crash,
inspect the host for live containers before removing a stale launcher.lock.
Do not run multiple launchers against one output directory.

The draft launcher includes offline tests but requires a real one-task
Modal/Docker smoke before scaling. It does not move Docker into Modal or
automatically prepare benchmark images or copy checkpoint volumes.
