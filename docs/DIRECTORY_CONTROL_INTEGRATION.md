# Rust target-resolver integration boundary

## Audit result

The execution pipeline is:

1. QUIPS creates a structured `TargetReference`.
2. ANVIL validates the request structure and supported operation before execution.
3. Jarwis resolves the source and destination references.
4. Directory Control receives only the resolved path and is the sole filesystem executor.
5. Directory Control performs canonical workspace-boundary validation in `_resolve()` and operation-specific checks.
6. Mutations verify their post-condition.

The Rust target resolver is not a filesystem executor and does not own authorization or confirmation. It only produces a `ResolvedTarget`.

## Typed integration contract

`rust_target_resolver_bridge.py` defines `create_target_resolver(workspace_source, scope_registry=None)`. It returns the existing Python `TargetResolver` by default and the Rust-backed `RustTargetResolver` only when `JARWIS_RUST_TARGET_RESOLVER=1|true|yes|on`.

The Rust bridge sends `target_resolution_models.TargetReference.to_dict()` to `examples/parity_adapter.rs` as one JSON line. The Rust process returns a JSON `ResolvedTarget`; the bridge reconstructs the existing Python `ResolvedTarget` dataclass. A missing adapter, process failure, timeout, invalid JSON, or Rust adapter error is surfaced explicitly and does not fall back silently.

## Execution and safety boundaries

- ANVIL remains before target resolution and before Directory Control execution.
- Jarwis rejects missing, invalid, ambiguous, outside-scope and unresolved targets before calling Directory Control.
- Directory Control remains the mutation authority and reapplies canonical workspace containment with `resolve_workspace_path()`.
- Symlinks outside the workspace remain rejected by Directory Control.
- Destructive operations remain outside the Rust bridge's responsibilities.
- `JARWIS_RUST_TARGET_RESOLVER` is disabled by default.

## Current integration scope

This phase integrates the Rust resolver behind existing Jarwis read/open and outcome-aware filesystem request paths. Target inspection, listing, metadata, reading and mutations still execute through Directory Control. No production method bypasses Directory Control or adds a second executor.

## Validation

- Full Python suite: 1,143 passed.
- Directory Control, Rust integration and ANVIL targeted suite: 162 passed.
- Resolver parity: 45 passed, 0 mismatched.
- Target model parity: 11 passed, 0 mismatched.
- Rust formatting, Clippy with `-D warnings`, and all Rust unit tests passed.
- Opt-in integration tests covered Rust resolution feeding read/list and mutation paths, outside-workspace rejection, missing-adapter failure, and a compound ANVIL-validated filesystem request.

## Remaining risks

- The Rust bridge is process-based and starts a standalone adapter process per resolution; a persistent integration protocol may be preferable for frequent requests.
- The bridge is opt-in and has not been used for real interactive CLI sessions outside pytest.
- Delete behavior and production confirmation UX require a separate destructive-action validation pass.
- The Rust adapter binary is not part of an installed runtime; deployment must build or package `parity_adapter` or use a dedicated installed bridge binary.
