# Chunk-MoE development guidelines

Read [docs/coding-style.md](docs/coding-style.md) before changing code. This repository contains only the PyTorch MoE-layer algorithm; do not add trainers, datasets, model-specific implementations, or distributed training launchers.

For every change:

- Preserve the public router, expert, shape, autograd, and process-group contracts, or update all affected tests and documentation.
- Keep imports side-effect-free and hardware-specific dependencies optional.
- Compare forward outputs and input/router/expert gradients with a whole-batch reference.
- Wait for asynchronous work before reading its output, and retain both send and receive buffers until completion.
- Do not claim communication overlap or performance gains from asynchronous launch alone; verify steady-state end-to-end measurements.
- Keep generated packages, profiler output, logs, and local benchmark artifacts out of version control.

Run relevant checks before completion:

```bash
ruff check .
ruff format --check .
pytest -q
python -m pip wheel . --no-deps --no-build-isolation
pre-commit run --all-files
```

When Ascend devices are available, also run:

```bash
CHUNK_MOE_DEVICE=npu torchrun --standalone --nproc_per_node=2 tests/distributed_check.py
```

Report exactly which checks ran. Do not claim NPU validation when no Ascend device or backend was available. See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow.
