# Coding style

Follow these conventions for the library and its tests. See the [contribution guide](../CONTRIBUTING.md#making-a-change) for the required checks, wheel build and distributed validation.

## Simplicity and scope

- Keep the repository limited to Chunk-MoE scheduling, dispatch, collectives, metadata, tests, and method documentation. Do not add trainers, datasets, complete models, or training configuration systems.
- Match existing conventions and prefer small, direct implementations. Do not add registries, plugin systems, base classes, or wrappers for a single call site.
- Extract a helper only when it clarifies a non-trivial operation or has at least two current callers. Do not split a readable function into several single-use steps.
- Use native PyTorch APIs directly. Do not introduce a framework-dispatch layer or duplicate standard library functionality.
- Remove dead code, commented-out implementations, stale TODOs, and unused compatibility branches.
- Keep build directories, wheels, caches, profiler databases, benchmark logs, machine-specific paths, credentials and generated model code out of version control.

## Formatting and language

- Follow PEP 8 with four-space indentation, LF line endings, UTF-8, and a final newline. Keep Python lines within 120 characters.
- Use English for source comments, docstrings, exception messages, and public API documentation. Existing Chinese design and benchmark documents may remain Chinese.
- Keep comments sparse and explain only non-obvious constraints or ownership decisions. Do not narrate the next line of code.
- Use concise Google-style docstrings for public functions. Document Args and Returns when the contract is unclear from the signature.
- Preserve Apache license headers and upstream attribution. Do not add AI attribution, process markers, or decorative section banners.
- Format Python with Ruff. Keep Markdown prose readable and avoid unnecessary trailing whitespace.

## Naming and type contracts

- Use PascalCase for classes, snake_case for functions and variables, and UPPER_SNAKE_CASE for constants.
- Do not prefix function or class names with `_` unless necessary. A leading underscore is reserved for an internal implementation that must not be called outside its defining module; it is not a default marker for helpers, callbacks, dataclasses, or autograd functions.
- Use descriptive names such as `token_count`, `expert_indices`, `receive_counts` and `hidden_states`. Keep established mathematical names where they are clearer.
- Annotate public parameters, return values, dataclass fields, and callbacks. Parameterize containers and use concrete callback signatures.
- Use `Optional` and built-in generic annotations consistently with the supported Python version. Do not mix annotation styles without a reason.
- `Any` is acceptable for PyTorch autograd contexts and backend-specific work handles where Torch exposes no useful common type. Do not use it to erase public tensor or callback contracts.
- Do not use mutable function defaults. Use dataclasses for structured internal state and make ownership explicit.

## Imports and files

- Group imports as standard library, third-party, and local, separated by blank lines. Use full package paths for internal imports and explicit `__all__` exports. Do not use wildcard imports.
- Import at module scope. Do not hide circular dependencies with function-local imports or modify `sys.path`.
- Reserve function-local imports for optional hardware backends such as `torch_npu`. Report missing backends clearly.
- Library imports must not initialize process groups, select devices, mutate environment variables, or configure global runtime state.
- Keep one concern per module, but do not create one-function files or modules containing only type aliases.

## Errors and control flow

- Validate public shapes, options, and callback output contracts at the API boundary with `ValueError`. Use `assert` only for internal invariants.
- Prefer early returns and mutually exclusive branches over deeply nested conditions.
- Do not silently substitute another backend, drop tokens, change routing, or return fabricated successful output after a failure.
- Catch specific exceptions only when recovery is part of the public contract. Unexpected programming and backend failures should remain visible.
- Do not add defensive probes for attributes required by an established interface.

## Distributed and autograd rules

- Use differentiable collectives in forward/backward paths. Eager collectives are restricted to metadata and other non-autograd contexts.
- Wait for each `async_op=True` operation before consuming its output.
- Retain the actual send tensor returned by `contiguous()`, the receive tensor and the work handle until the matching wait completes.
- Use explicit events for cross-stream dependencies. Host launch order does not synchronize device streams.
- Start/End autograd nodes must not allow original input gradients to propagate before the inverse exchange completes.
- Keep collective count and ordering consistent across EP ranks, including empty and uneven chunks.
- Do not change FSDP parameter or gradient lifetime from this repository. Integration-specific lifecycle logic belongs to the integrating framework.
- Do not describe asynchronous backward as guaranteed overlap. Measure the independent computation actually scheduled between launch and wait.

## Tests and numerical correctness

- Compare outputs and gradients for hidden states, router weights and expert parameters against whole-batch execution.
- Cover empty chunks, token counts not divisible by chunk count, fixed-count and fixed-size chunking, recomputation, and every advertised backend.
- Use seeded inputs and tolerances appropriate to dtype and accumulation order. Do not widen tolerances merely to hide an unexplained regression.
- Test public contracts, derived invariants and known failure cases. Mocks must verify outputs, state, ordering, lifetime or error handling.
- Put shared fixtures in a dedicated module. Test files must not import one another.
- Run real two-rank checks for distributed changes. Static checks and mocked collectives are not NPU validation.

## Performance and benchmarks

- Benchmark the public API at identical shapes, dtypes, routing, backend, and parallel configuration.
- Warm up before measurement and synchronize the target device before stopping timers.
- Report hardware, backend, framework version, model or layer shape, EP/DP configuration, batch, sequence length, grouped-GEMM, recomputation, warmup, and steady-state statistics.
- Compare steady-state latency or throughput and peak allocated/reserved memory. Do not convert communication overlap ratio directly into end-to-end speedup.
- Retain negative results, OOM cases, and topology-dependent differences. Do not claim universal gains from one configuration.
- Performance thresholds do not belong in ordinary correctness tests.
