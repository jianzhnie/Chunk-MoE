# Contributing

Chunk-MoE welcomes focused changes to the MoE-layer algorithm, numerical correctness, communication lifetime, documentation, and reproducible measurements. Read [docs/coding-style.md](docs/coding-style.md) before editing.

## Scope

The repository intentionally excludes training frameworks, datasets, complete models, and model-specific adapters. Integrations with HyperParallel or other frameworks should remain in those projects unless a change is required by the core public API.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
pre-commit install
```

Use an environment with a compatible PyTorch build. Ascend validation additionally requires torch-npu and a working HCCL runtime.

## Making a change

1. Create a focused branch and keep one concern per pull request.
2. Preserve the public API or update all callers, tests, and documentation for an intentional contract change.
3. Add or update tests for the behavior changed. Distributed scheduling changes require output and gradient parity with whole-batch execution.
4. Update method or integration documentation when behavior, constraints, or measured results change.
5. Run the checks below and report any hardware-dependent check that could not run.

```bash
ruff check .
ruff format --check .
pytest -q
pre-commit run --all-files
python -m pip wheel . --no-deps --no-build-isolation -w /tmp/chunk-moe-wheel
```

For Ascend distributed changes:

```bash
CHUNK_MOE_DEVICE=npu torchrun --standalone --nproc_per_node=2 tests/distributed_check.py
```

Do not kill other users' jobs to obtain devices. Do not present a failed or unrun check as passing.

## Pull requests

Use an English title and describe:

- the problem and the core change;
- public API or compatibility effects;
- numerical and distributed validation;
- performance configuration and steady-state results, if measured;
- known limitations or unverified backends.

Do not include generated artifacts, local logs, profiler databases, credentials, or AI attribution trailers. Link the related issue when one exists.
