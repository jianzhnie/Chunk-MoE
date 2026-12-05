# Coding style

This guide applies to human contributors and AI agents. It adapts the relevant Ascend-Kernel conventions to a small PyTorch MoE library. Correctness, explicit tensor ownership, and reproducible measurements take priority over abstraction.

## Simplicity and scope

- Keep the repository limited to Chunk-MoE scheduling, dispatch, collectives, metadata, tests, and method documentation. Do not add trainers, datasets, complete models, or training configuration systems.
- Match existing conventions and prefer small, direct implementations. Do not add registries, plugin systems, base classes, or wrappers for a single call site.
- Extract a helper only when it clarifies a non-trivial operation or has at least two current callers. Do not split a readable function into several single-use steps.
- Use native PyTorch APIs directly. Do not introduce a framework-dispatch layer or duplicate standard library functionality.
- Remove dead code, commented-out implementations, stale TODOs, and unused compatibility branches.

## Formatting and language

- Follow PEP 8 with four-space indentation, LF line endings, UTF-8, and a final newline. Keep Python lines within 120 characters.
- Use English for source comments, docstrings, exception messages, and public API documentation. Existing Chinese design and benchmark documents may remain Chinese.
- Keep comments sparse and explain only non-obvious constraints or ownership decisions. Do not narrate the next line of code.
- Use concise Google-style docstrings for public functions. Document Args and Returns when the contract is not obvious; do not restate type annotations mechanically.
- Preserve Apache license headers and upstream attribution. Do not add AI attribution, process markers, or decorative section banners.
- Format Python with Ruff. Keep Markdown prose readable and avoid unnecessary trailing whitespace.

## Naming and type contracts

- Use PascalCase for classes, snake_case for functions and variables, and UPPER_SNAKE_CASE for constants.
- Do not prefix function or class names with `_` unless necessary. A leading underscore is reserved for an internal implementation that must not be called outside its defining module; it is not a default marker for helpers, callbacks, dataclasses, or autograd functions.
- Names should expose their meaning and unit: token_count, expert_indices, receive_counts, and hidden_states are preferred to abbreviated aliases. Keep established mathematical names where they are clearer.
- Annotate public parameters, return values, dataclass fields, and callbacks. Parameterize containers and use concrete callback signatures.
- Use Optional and built-in generic annotations consistently with the supported Python version. Do not mix annotation styles without a reason.
- Any is acceptable for PyTorch autograd contexts and backend-specific work handles where Torch exposes no useful common type. Do not use it to erase public tensor or callback contracts.
- Do not use mutable function defaults. Use dataclasses for structured internal state and make ownership explicit.

## Imports and files

- Group imports as standard library, third-party, and local, separated by blank lines. Use full package paths for internal imports and explicit __all__ exports; no wildcard imports.
- Import at module scope. Do not hide circular dependencies with function-local imports or modify sys.path.
- Function-local imports are allowed only for optional hardware backends such as torch_npu, and the backend must fail clearly when unavailable.
- Library imports must not initialize process groups, select devices, mutate environment variables, or configure global runtime state.
- Keep one concern per module, but do not create one-function files or modules containing only type aliases.

## Errors and control flow

- Validate public shapes, options, and callback output contracts at the API boundary with ValueError. Use assert only for internal invariants.
- Prefer early returns and mutually exclusive branches over deeply nested conditions.
- Do not silently substitute another backend, drop tokens, change routing, or return fabricated successful output after a failure.
- Catch specific exceptions only when recovery is part of the public contract. Unexpected programming and backend failures should remain visible.
- Do not add defensive probes for attributes required by an established interface.

## Distributed and autograd rules

- Use differentiable collectives in forward/backward paths. Eager collectives are restricted to metadata and other non-autograd contexts.
- Every async_op=True work item must be waited before its output is consumed.
- Retain the actual send tensor returned by contiguous(), the receive tensor, and the work handle until the matching wait completes. Python reference lifetime must cover all asynchronous device work.
- Cross-stream dependencies require explicit events; host launch order is not a synchronization mechanism.
- Start/End autograd nodes must not allow original input gradients to propagate before the inverse exchange completes.
- Keep collective count and ordering consistent across EP ranks, including empty and uneven chunks.
- Do not change FSDP parameter or gradient lifetime from this repository. Integration-specific lifecycle logic belongs to the integrating framework.
- Do not describe asynchronous backward as guaranteed overlap. Measure the independent computation actually scheduled between launch and wait.

## Numerical correctness

- Compare against whole-batch execution and include hidden-state, router, and expert-parameter gradients, not only forward outputs.
- Cover empty chunks, token counts not divisible by chunk count, fixed-count and fixed-size chunking, recomputation, and every advertised backend.
- Use seeded inputs and tolerances appropriate to dtype and accumulation order. Do not widen tolerances merely to hide an unexplained regression.
- Test public behavior rather than private representation details. Mocks must still verify output, state, ordering, lifetime, or error contracts.
- Run real two-rank checks for distributed changes. Static checks and mocked collectives are not NPU validation.

## Performance and benchmarks

- Benchmark the public API at identical shapes, dtypes, routing, backend, and parallel configuration.
- Warm up before measurement and synchronize the target device before stopping timers.
- Report hardware, backend, framework version, model or layer shape, EP/DP configuration, batch, sequence length, grouped-GEMM, recomputation, warmup, and steady-state statistics.
- Compare steady-state latency or throughput and peak allocated/reserved memory. Do not convert communication overlap ratio directly into end-to-end speedup.
- Retain negative results, OOM cases, and topology-dependent differences. Do not claim universal gains from one configuration.
- Performance thresholds do not belong in ordinary correctness tests.

## Tooling and tests

- Run ruff check ., ruff format --check ., pytest -q, and pre-commit run --all-files before submitting changes.
- Build the wheel after packaging changes. Run the two-rank distributed check for collective or scheduling changes when hardware is available.
- Every test should guard a public contract, derived invariant, lifecycle requirement, or previously observed failure. Avoid tests that only restate implementation formulas.
- Put shared fixtures in a dedicated fixture module; test files must not import one another.
- Do not commit build directories, wheels, caches, profiler databases, benchmark logs, machine-specific paths, credentials, or generated model code.
