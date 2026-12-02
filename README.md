# ALIGN — Agent-Level Intervention for Goal Negotiation

Two coding agents can each implement a requested feature and still break each
other's work when their branches merge. ALIGN investigates whether an arbiter
can recognize these conflicts early enough to help both agents succeed. The
agents work in isolated Docker environments. Before a proposed action runs,
the arbiter can let it proceed, ask for clarification, or intervene.

## Evaluation

We compared five policies on two CooperBench tasks from the Click repository:
no arbiter, monitoring only, rule-based arbitration, pretrained Qwen3.5-9B,
and Qwen3.5-9B fine-tuned with LoRA. A trial counted as a joint success when
the merged code passed the hidden tests for both assigned features.

On task2956, fine-tuning reduced the share of proposed actions held back from
64% to 24%. Both features passed in 11 of 24 fine-tuned trials, 0 of 8
pretrained trials, and 15 of 24 trials without an arbiter. On task2800, each
learned arbiter saw one merge conflict in eight trials, compared with three
in eight without an arbiter. The small sample and variation across runs
limit conclusions about when intervention improves outcomes.
[Full results and limitations](results/live-20261201/README.md)

## Getting started

- [Run a local example](runner/QUICKSTART.md) with scripted agents and inspect the event log. The mock run requires no cloud credentials.
- [Run a live experiment](runner/EXPERIMENTS.md) with Docker for task execution and Modal for model inference.
- [Train or evaluate the arbiter](arbiter_training/README.md) using reviewed decisions and the Qwen adapter.

The team's [AWS infrastructure](infra/) is defined in Terraform.

## Testing

Pull requests report line and branch coverage. CI enforces 100% executable
line coverage and refreshes the table after successful test runs on pushes
to `a5`, `final-project`, and `main`. The [coverage workflow](.github/workflows/coverage.yml)
specifies the test suite, dependencies, and integration fixtures.

<!-- project-coverage:start -->

| Scope | Covered | Total | Coverage |
| --- | ---: | ---: | ---: |
| Executable lines | 4593 | 4593 | 100.00% |
| Branches | 1611 | 1618 | 99.57% |

<!-- project-coverage:end -->
