# ALIGN

**Agent-Level Intervention for Goal Negotiation**

University of Toronto | CSC490 | Fall 2026

[Final Report](final_report.pdf) · [Architecture](runner/ARCHITECTURE.md) · [Quickstart](runner/QUICKSTART.md) · [Experimental Results](results/live-20261201/README.md)

## Overview

ALIGN investigates whether real-time arbitration can improve collaboration between autonomous coding agents.

Even when agents pursue individually compatible goals, concurrent software development can introduce conflicting implementations, regressions, and coordination failures. ALIGN addresses this problem through a replaceable arbitration policy that observes proposed actions before execution and determines whether they should proceed.

The system provides an end-to-end research platform for evaluating multi-agent coordination, intervention effectiveness, and the trade-offs between oversight and agent autonomy.

### Key contributions

- **Concurrent agent execution:** Independent coding agents operate in isolated Docker workspaces with separate interaction histories.
- **Pre-execution arbitration:** A centralized decision gate evaluates proposed actions and enforces interventions before execution.
- **Controlled Git coordination:** A host-mediated Git broker enables explicit publication, retrieval, and integration of agent contributions.
- **Learned arbitration:** A Qwen3.5-9B arbiter adapted through supervised fine-tuning with LoRA.
- **Reproducible evaluation:** Trusted CooperBench feature tests, structured event logging, versioned artifacts, and configurable experimental ablations.
- **Infrastructure and reliability:** Terraform-managed AWS resources, PostgreSQL persistence, automated testing, and disaster-recovery procedures.

## System architecture

```mermaid
flowchart TD
    T[Normalized CooperBench task]

    T --> A1[Agent 1]
    T --> A2[Agent 2]

    A1 -->|Proposed action| G[Pre-execution arbitration gate]
    A2 -->|Proposed action| G

    G <-->|Observation and decision| P[Replaceable arbiter policy]

    G -->|Authorized action| W1[Isolated Docker workspace 1]
    G -->|Authorized action| W2[Isolated Docker workspace 2]

    G -.->|Intervention feedback| A1
    G -.->|Intervention feedback| A2

    W1 <-->|Publish and fetch| B[Host-mediated Git broker]
    W2 <-->|Publish and fetch| B

    B --> M[Ancestry-aware final merge]
    M --> E[Trusted feature evaluator]

    G --> L[Structured event bundles]
    E --> L

    L --> D[Data and evaluation pipeline]
    D --> R[Experimental metrics and results]
```

Agents reason and execute independently, while arbitration decisions and
shared Git operations are serialized. Each agent can modify its own
workspace and explicitly exchange changes through the Git broker.

The final agent contributions are collected and merged by commit ancestry.
An independent evaluator then executes hidden feature tests against the
combined implementation.

The execution environment and evaluator remain consistent across arbitration
conditions, allowing the effect of different policies to be studied
separately from the underlying infrastructure.

See the [architecture documentation](runner/ARCHITECTURE.md) for execution
contracts, concurrency guarantees, isolation boundaries, and design trade-offs.

### Arbitration decisions

| Decision | Effect |
| --- | --- |
| `continue` | Authorize the proposed action. |
| `query` | Withhold the action and request clarification or revision. |
| `block` | Prevent the proposed action from executing. |
| `mediate` | Withhold the action and facilitate coordination between agents. |
| `escalate` | Terminate the trial and record the escalation. |

## Experimental results

The final experiments evaluate five arbitration configurations using
CooperBench tasks from the Click repository. Both coding agents use
DeepSeek-V4.1-Flash, while learned arbitration uses Qwen3.5-9B with or
without the fine-tuned LoRA adapter.

### Experimental conditions

| Condition | Policy | Enforces interventions |
| --- | --- | --- |
| `none` | No arbiter | No |
| `rule_based` | Fixed safety rules | Yes |
| `monitor` | Pretrained Qwen, advisory only | No |
| `pretrained` | Pretrained Qwen | Yes |
| `sft` | Fine-tuned Qwen with LoRA | Yes |

### Joint feature success

Joint success requires both assigned feature test suites to pass after
a clean merge. The primary experiments use a budget of 160 proposals
per agent.

| Condition | Task 2956 | Task 2800 |
| --- | ---: | ---: |
| No arbiter | **15/24 (62.5%)** | 2/8 (25.0%) |
| Rule-based | 3/8 (37.5%) | — |
| Monitor only | 4/8 (50.0%) | — |
| Pretrained arbiter | 0/8 (0.0%) | 3/8 (37.5%) |
| Fine-tuned arbiter | 11/24 (45.8%) | 3/8 (37.5%) |

The primary experiments contain 96 scored trials and 15 replaced
failed attempts.

### Intervention overhead

| Task | Pretrained: actions withheld | Fine-tuned: actions withheld |
| --- | ---: | ---: |
| Task 2956 | 63.6% | 24.5% |
| Task 2800 | 54.8% | 17.9% |

### Key findings

- Fine-tuning substantially improves joint task success relative to
  pretrained arbitration on task 2956.
- The pretrained arbiter intervenes excessively, frequently consuming
  the agents' available proposal budget.
- Fine-tuned arbitration reduces unnecessary execution overhead but
  does not outperform the strong no-arbiter baseline on task 2956.
- On task 2800, both learned arbitration policies reduce observed
  merge conflicts from three to one across eight scored trials each.
- Additional replication and independently reviewed harmful-action
  labels are required to establish broader effectiveness and safety benefits.

The results are limited by the number of distinct tasks, unequal repetition
counts, harness changes during collection, and incomplete arbiter usage
accounting. Reduced intervention frequency alone does not establish
improved safety.

See the [complete experimental results](results/live-20261201/README.md),
[trial-level records](results/live-20261201/trials.jsonl), and
[results aggregation script](scripts/live_results.py) for detailed
outcomes, failed attempts, earlier experiments, and reproduction instructions.

## Repository structure

```text
ALIGN/
├── runner/                 # Agent execution, arbitration, Git and evaluation
│   ├── ARCHITECTURE.md      # System design and execution contracts
│   ├── QUICKSTART.md       # Local and live runner setup
│   ├── EXPERIMENTS.md      # Experiment launcher documentation
│   └── images/             # Trusted benchmark image configurations
├── arbiter_training/       # Trace preparation, labeling, training and inference
├── evaluation/             # Offline arbiter evaluation
├── scripts/                # Data ingestion, normalization and result processing
│   └── tests/              # Unit and integration tests
├── infra/                  # Terraform, AWS infrastructure and database
├── results/                # Experimental artifacts and trial-level results
├── A2/                     # Data and infrastructure assignment
├── a5/                     # Testing, profiling and regression analysis
├── .github/workflows/       # Automated CI and coverage workflows
├── final_report.pdf        # Final project report
├── final_report.tex        # LaTeX report source
└── README.md
```

## Getting started

Run the following commands from the repository root.

### 1. Install testing dependencies

Python 3.12 is used by the CI coverage workflow. A virtual environment
is recommended.

```sh
python -m pip install -r requirements-coverage.txt -r arbiter_training/requirements-test.txt
```

### 2. Prepare a local mock task

```sh
python scripts/normalize_tasks.py custom --scenarios-dir scripts/examples --revision v1 --output-dir normalized/fixture
```

### 3. Run a concurrent mock trial

```sh
python -m runner.cli --tasks normalized/fixture/tasks.jsonl --output-dir local-runs --protocol concurrent --condition none
```

### 4. Run a mock ablation matrix

```sh
python -m runner.launch_experiments --tasks normalized/fixture/tasks.jsonl --output-dir local-runs/launcher-smoke --limit 1 --mock
```

Mock execution does not require GPU inference, Modal authentication,
or a live benchmark environment. It exercises the runner and artifact
interfaces using synthetic evidence, rather than measuring actual
coding-agent performance.

### Live experiments

Live execution requires:

- A disposable Docker host.
- A pinned CooperBench dataset and evaluator installation.
- Trusted benchmark task images.
- Access to the appropriate model inference services.
- Access to the trained arbiter checkpoint for fine-tuned experiments.

The experiment launcher supports explicit trial selection, configurable
budgets, arbitration conditions, pinned image identities, resumable
execution, and verified output artifacts.

Live inference incurs compute or API charges and must be explicitly enabled.

See:

- [Runner quickstart](runner/QUICKSTART.md)
- [Experiment launcher](runner/EXPERIMENTS.md)
- [Final experiment reproduction instructions](results/live-20261201/README.md)

## Data and infrastructure

The data pipeline connects benchmark tasks, agent trajectories, arbitration
decisions, and evaluation results through stable identifiers and
checksummed artifacts.

```mermaid
flowchart LR
    A[CooperBench dataset] --> B[Task normalization]
    B --> C[Concurrent runner]
    C --> D[Verified event bundles]

    D --> E[PostgreSQL]
    D --> F[Result aggregation]
    E --> G[Analysis and reporting]
    F --> G

    D --> H[Decision observations]
    H --> I[Labeling and review]
    I --> J[Arbiter training]
    J -->|Trained checkpoint| C
```

The infrastructure includes:

- Terraform-managed development and production environments.
- Versioned S3 storage for datasets and artifacts.
- EC2 compute and ECR container repositories.
- Private PostgreSQL 16 databases on Amazon RDS.
- Flyway-managed database migrations.
- Idempotent task and run ingestion.
- Backup, restoration, and disaster-recovery procedures.

Cloud infrastructure provides a separate persistence and deployment path.
The final live coding experiments use local Docker execution and hosted
model inference rather than requiring a complete AWS deployment.

See the [data pipeline documentation](scripts/README.md),
[database documentation](infra/modules/database/README.md), and
[compute documentation](infra/modules/compute/README.md).

## Test coverage

[Coverage workflow and PR reports](https://github.com/UofT-CSC490-F2026/ALIGN/actions/workflows/coverage.yml)

<!-- project-coverage:start -->

| Scope | Covered | Total | Coverage |
| --- | ---: | ---: | ---: |
| Executable lines | 4593 | 4593 | 100.00% |
| Branches | 1611 | 1618 | 99.57% |

<!-- project-coverage:end -->

The table reports line and branch coverage across the configured project
scope. PR checks publish a coverage summary and JSON report. Pushes to
`a5` and `final-project` refresh the table when coverage collection
succeeds. A separate check enforces 100% executable-line coverage.

To run the full test suite used by the coverage workflow:

```sh
python -m pip install -r requirements-coverage.txt -r arbiter_training/requirements-test.txt
python -m pytest scripts/tests infra/modules/compute/tests infra/tests/e2e a5/test_concurrent.py arbiter_training/tests --cov -ra --cov-report=term-missing
```

For the same integration tests as CI, point `ALIGN_TEST_DATABASE_URL` at a
disposable PostgreSQL database with the repository migrations applied.
Pull the pinned Click image from the workflow and set
`ALIGN_TEST_DOCKER_IMAGE` to its digest reference.

The integration tests use local Docker and do not require model inference.
Without these fixtures, pytest reports the corresponding skips.

Testing includes:

- Arbitration contracts and intervention behavior.
- Concurrent execution and synchronization.
- Git publication, retrieval, and merge correctness.
- Docker isolation and trusted evaluation.
- Model response validation and failure handling.
- Artifact integrity and database replay.
- Experiment launcher configuration and resumption.
- Offline arbiter evaluation and training utilities.

See the [A5 testing documentation](a5/README.md) and
[profiling analysis](a5/profiling.md) for additional details.

## Documentation and deliverables

| Document | Description |
| --- | --- |
| [Final project report](final_report.pdf) | Research question, architecture, experiments, results, and reflection |
| [System architecture](runner/ARCHITECTURE.md) | Concurrent execution, arbitration, Git coordination, and isolation |
| [Runner quickstart](runner/QUICKSTART.md) | Local execution and benchmark setup |
| [Experiment launcher](runner/EXPERIMENTS.md) | Experimental configuration and reproduction |
| [Arbiter training](arbiter_training/README.md) | Dataset preparation, supervised fine-tuning, and inference |
| [Experimental results](results/live-20261201/README.md) | Final ablations, metrics, failure analysis, and limitations |
| [Data pipeline](scripts/README.md) | Ingestion, normalization, persistence, and evaluation |
| [Database infrastructure](infra/modules/database/README.md) | Database schema, configuration, and migrations |
| [A2 report](A2/CSC490_A2.pdf) | Data engineering, infrastructure, and disaster recovery |
| [A5 report](a5/a5.pdf) | Software testing, coverage, profiling, and debugging |

## Development history

Selected pull requests documenting major implementation milestones:

| Pull request | Contribution |
| --- | --- |
| [#24](https://github.com/UofT-CSC490-F2026/ALIGN/pull/24) | Data pipelines and infrastructure |
| [#51](https://github.com/UofT-CSC490-F2026/ALIGN/pull/51) | Arbiter training and inference |
| [#58](https://github.com/UofT-CSC490-F2026/ALIGN/pull/58) | Concurrent runner and shared Git coordination |
| [#61](https://github.com/UofT-CSC490-F2026/ALIGN/pull/61) | Automated testing, coverage, and profiling |
| [#62](https://github.com/UofT-CSC490-F2026/ALIGN/pull/62) | Offline arbiter evaluator |
| [#66](https://github.com/UofT-CSC490-F2026/ALIGN/pull/66) | Reproducible experiment launcher |
| [#68](https://github.com/UofT-CSC490-F2026/ALIGN/pull/68) | Live experiments, harness improvements, and final results |
| [#69](https://github.com/UofT-CSC490-F2026/ALIGN/pull/69) | Final project integration |

## Future work

- Increase replication across tasks and arbitration conditions.
- Evaluate weaker and mixed-capability agent teams.
- Expand to repositories with greater implementation conflicts.
- Train arbitration policies on independently reviewed live trajectories.
- Improve blocking recall while reducing unnecessary interventions.
- Measure intervention latency, token usage, and computational overhead.
- Investigate selective arbitration based on coordination risk.

## Team

- Allaith Alzoubi
- Royce Luo
- Yujie Zeng
- Jinhao Zhang

Developed as part of CSC490 at the University of Toronto, Fall 2026.
