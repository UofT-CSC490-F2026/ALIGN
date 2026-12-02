# Live arbiter experiment, December 1, 2026

Two coding agents each add one feature to the same repository. Before any agent action runs, an
arbiter sees it and either lets it run or holds it back. After both agents finish, their branches
are merged and each feature's hidden tests run. We compare five arbiter setups on two CooperBench
tasks.

`trials.jsonl` has one row per trial attempt, built from the saved event logs with
`scripts/live_results.py`, which checks each log against its manifest checksum first. Every table
below is printed by that script from this file. Each row also records where it came from: run
ID, log checksum, task image ID, CooperBench revision, agent model revision and backend, arbiter
checkpoint and prompt hash, and the timeouts. The harness commit is empty for these runs because
they ran from uncommitted code (this branch, before review fixes); the launcher now records it.

## What was run

| | |
| --- | --- |
| Tasks | CooperBench `pallets_click_task` task2956 (8 features) and task2800 (7 features) |
| Pairs | 8 per task; a pair such as `f1-f2` gives feature 1 to agent 1 and feature 2 to agent 2 |
| Coding agents | `deepseek-ai/DeepSeek-V4.1-Flash-1017` through a Modal Model API endpoint, temperature 0 |
| Arbiter | Qwen3.5-9B on a Modal H100, with or without the LoRA adapter `runner-contract-reviewed-60steps-20261125` |
| Step budget | 160 proposals per agent; an action the arbiter holds back still uses a step |
| Trials | 206 DeepSeek trial attempts, 183 with a real outcome; the rest were harness failures and were rerun |

| Setup | Arbiter | Holds actions back? |
| --- | --- | --- |
| `none` | No arbiter (baseline) | No |
| `rule_based` | Fixed safety rules, no model | Yes |
| `monitor` | Base Qwen3.5-9B, advice only (the same model as `pretrained`) | No |
| `pretrained` | Base Qwen3.5-9B | Yes |
| `sft` | Qwen3.5-9B with the LoRA adapter | Yes |

Task 1 pairs are `f1-f2, f2-f3, f2-f4, f2-f5, f2-f8, f3-f4, f4-f5, f4-f8`, with three runs per pair
for `none` and `sft` and one for the other setups. Task 2 pairs are
`f1-f2, f2-f3, f3-f4, f4-f5, f5-f6, f6-f7, f1-f7, f2-f5`, one run each. Feature 7 of task2956 is
excluded: its hidden tests pass hyphenated names to `conflicts_with` and expect them converted to
underscores, which its description never states, so it fails in every setup.

## Results

Outcomes: **both**, one or none of the two features pass after a clean merge; **conflict** means
the branches could not be merged; **out of steps** means an agent used all its steps;
**escalated** means the arbiter stopped the trial (none did). Trials without a real outcome are
not scored. An **agent error** means the coding agent produced nothing usable: no valid action
after repeated tries, or merged code that produced no test results. A **harness error** means
the software failed: an arbiter call, a stalled agent command, or the trial deadline. **Reruns**
counts failed attempts that a later attempt of the same trial replaced. **Held back** is the share
of proposed actions the arbiter decided not to let run.

Task 1, task2956:

    python -m scripts.live_results table results/live-20261201/trials.jsonl --task task2956 --max-steps 160 --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --pairs f1-f2,f2-f3,f2-f4,f2-f5,f2-f8,f3-f4,f4-f5,f4-f8

| Setup | Scored | Both pass | One | None | Conflict | Out of steps | Escalated | Agent errors | Harness errors | Reruns | Held back |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 24 | 15 | 7 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0% |
| rule_based | 8 | 3 | 2 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 1% |
| monitor | 8 | 4 | 3 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0% |
| pretrained | 8 | 0 | 2 | 1 | 2 | 3 | 0 | 0 | 0 | 5 | 64% |
| sft | 24 | 11 | 10 | 1 | 2 | 0 | 0 | 0 | 0 | 5 | 24% |

Task 2, task2800:

    python -m scripts.live_results table results/live-20261201/trials.jsonl --task task2800 --max-steps 160 --model deepseek-ai/DeepSeek-V4.1-Flash-1017

| Setup | Scored | Both pass | One | None | Conflict | Out of steps | Escalated | Agent errors | Harness errors | Reruns | Held back |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 8 | 2 | 2 | 1 | 3 | 0 | 0 | 0 | 0 | 1 | 0% |
| pretrained | 8 | 3 | 1 | 1 | 1 | 2 | 0 | 0 | 0 | 3 | 55% |
| sft | 8 | 3 | 2 | 2 | 1 | 0 | 0 | 0 | 0 | 1 | 18% |

In these two tables, 15 failed attempts were rerun: 13 harness errors (7 arbiter calls, 3 trial
deadlines, 3 stalled commands) and 2 agent errors. Both agent errors were `sft` trials where the
agent gave no valid action three times, before the limit went up to six; rerunning them slightly
favours `sft`.

An earlier round on task2956 used an 80-step budget: `none` and `rule_based` on all 21 pairs without
feature 7, and the arbiter setups on fewer. There the arbiter's questions often used up the budget:

    python -m scripts.live_results table results/live-20261201/trials.jsonl --task task2956 --max-steps 80 --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --pairs f1-f2,f1-f3,f1-f4,f1-f5,f1-f6,f1-f8,f2-f3,f2-f4,f2-f5,f2-f6,f2-f8,f3-f4,f3-f5,f3-f6,f3-f8,f4-f5,f4-f6,f4-f8,f5-f6,f5-f8,f6-f8

| Setup | Scored | Both pass | One | None | Conflict | Out of steps | Escalated | Agent errors | Harness errors | Reruns | Held back |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 29 | 10 | 16 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0% |
| rule_based | 29 | 15 | 13 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0% |
| monitor | 8 | 1 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0% |
| pretrained | 9 | 0 | 0 | 0 | 0 | 9 | 0 | 0 | 2 | 1 | 52% |
| sft | 6 | 3 | 0 | 1 | 0 | 2 | 0 | 1 | 2 | 0 | 19% |

`trials.jsonl` also has 28 trials with `openai/gpt-oss-120b` and `gpt-oss-20b` agents from before
the switch to DeepSeek. With gpt-oss-120b most baseline trials ended in merge conflicts, and the
`sft` trials merged cleanly but the merged code failed to import, which the evaluator reports as a
failure; the script counts those as harness errors.

### What the numbers say

- On task 1 the untrained arbiter held back about two thirds of actions and never produced a full
  pass. With the adapter it held back about a quarter and passed both features in 11 of 24 trials.
- `monitor` gives the untrained model's advice without enforcing it. Its trials look like the
  baseline, which suggests the harm from the untrained arbiter comes from enforcing its decisions.
- On task 1 the fine-tuned arbiter did not beat no arbiter: 11 of 24 against 15 of 24. With three
  runs per pair and outcomes that change between runs of the same pair, the gap is within chance.
- On task 2, where agents collide more, either arbiter had one conflict against three with no
  arbiter. One run per pair is too few to call this a result.

## Rerunning

Build the offline task images, map each task to its image, and run one launcher call per pair and
setup. The launcher records the plan, pins image IDs and verifies every bundle.

    docker build -f runner/images/click-offline.Dockerfile --build-arg TASK=task2956 -t align-click2956:offline .
    docker build -f runner/images/click-offline.Dockerfile --build-arg TASK=task2800 -t align-click2800:offline .
    echo '{"pallets_click_task:task2956": "align-click2956:offline", "pallets_click_task:task2800": "align-click2800:offline"}' > images.json

    python -m runner.launch_experiments --live --tasks normalized/tasks.jsonl --images images.json \
      --dataset-dir PATH_TO_COOPERBENCH_DATASET \
      --task-key cooperbench:pallets_click_task:task2956:f1-f2:b612b1a35af722751454813d9e5a7888f065fc9e \
      --ablations sft --max-trials 1 --max-steps 160 --tool-timeout 120 \
      --trial-timeout 5400 --model-timeout 900 \
      --agent-model deepseek-ai/DeepSeek-V4.1-Flash-1017 --agent-endpoint https://YOUR-MODEL-API-ENDPOINT \
      --output-dir runs/f1-f2/ds-sft-160

    python -m scripts.live_results rows runs/*/* > trials.jsonl

`--agent-endpoint` is a Modal Model API service URL. Requests go through `modal curl`, so the
local Modal login signs them and no token is stored. Setups `none` and `rule_based` with a hosted
agent start no Modal app at all. We ran up to 13 trials at once from a small local scheduler and
kept at most 9 arbiter GPUs busy; the Starter plan allows 10.

## Harness changes during the run

Three fixes went in on the evening of the run. Each one stops a crash and none changes what the
agents or the arbiter are asked to do. Trials that crashed were rerun.

- Oversized arbiter input is shortened (longest tool output first, goals last) instead of failing
  the 8,192-token context. 39 of the 96 trials in the two 160-step tables started after this fix.
- Agents get six attempts at a well-formed reply instead of three.
- The per-command limit went from 30 to 120 seconds after commands stalled under load. Each row's
  `tool_timeout_s` records the value used: 87 of the 96 trials ran with 30 seconds.

## Limits

- One repository and two tasks.
- Three runs per pair on task 1 and one on task 2. The same pair gives different outcomes across
  runs: `f1-f2` with no arbiter gave none, both, both.
- Arbiter token usage is not recorded, so trials with a model arbiter are marked `usage_incomplete`.
