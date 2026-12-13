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
- Destructive operations remain opt-in and require the separate Rust delete switch plus explicit confirmation.
- `JARWIS_RUST_TARGET_RESOLVER` is disabled by default.

## Current integration scope

This phase integrates the Rust resolver behind existing Jarwis read/open and outcome-aware filesystem request paths. Target inspection, listing, metadata, reading and mutations still execute through Directory Control. No production method bypasses Directory Control or adds a second executor.

## Directory Control mutation switches

- `JARWIS_RUST_DIRECTORY_CONTROL=1|true|yes|on` enables opt-in Rust read-only operations.
- `JARWIS_RUST_DIRECTORY_MUTATIONS=1|true|yes|on` enables Rust create, write, update, rename, move and copy operations.
- `JARWIS_RUST_DIRECTORY_DELETE=1|true|yes|on` enables the separate Rust delete capability.
- `JARWIS_RUST_TARGET_RESOLVER=1|true|yes|on` enables Rust target resolution only.
- All switches are disabled by default. Unset or false switches retain the Python implementation.

Jarwis sends only an already-resolved operation request to the Rust mutation adapter. ANVIL dispatch validation occurs first, and the Rust executor independently rechecks canonical workspace containment. The Rust adapter never replaces Directory Control authority or confirmation policy. If the adapter is missing, malformed or fails, `RustDirectoryControlUnavailable` is raised and Python is not invoked as a fallback.

Phase 5D migrated operations are create-directory, create-file, write-file, update-file, rename, move and copy. Append remains Python-backed. Move uses direct `rename` semantics where available and the reference's copy-plus-remove behavior for fallback cases; it does not silently degrade a failed move into a copy-and-delete operation. Copy verifies file content, directory entries and symlinks.

Phase 5E delete is Rust-only because Python has no delete executor. The CLI requires a separate explicit yes/no confirmation before dispatch; absent or rejected confirmation leaves the target unchanged. Rust supports regular-file deletion and empty-directory deletion only. Symlinks, non-empty directories, workspace roots, filesystem roots and outside-workspace targets are rejected or unsupported.

## Phase 6B preprocessing contract boundary

`src/preprocessor.rs` defines typed PPB/QUIPS contracts only. It does not classify natural language, parse commands, resolve target paths, execute Directory Control requests, validate through ANVIL, read Working Memory, evaluate cognitive context, or route providers. A `TargetResolutionContractRequest` contains the existing `TargetReference`; a Directory Control contract accepts the existing request shape with paths already resolved by its upstream owner. ANVIL remains authoritative and execution remains with Directory Control.

## Validation

- Full Python suite: run the current suite from this checkout before reporting final counts.
- Directory Control, Rust integration and ANVIL targeted suite: run targeted suites from this checkout.
- Resolver parity: 45 passed, 0 mismatched.
- Target model parity: 11 passed, 0 mismatched.
- Rust formatting, Clippy with `-D warnings`, and all Rust unit tests passed.
- Opt-in integration tests covered Rust resolution feeding read/list and mutation paths, outside-workspace rejection, missing-adapter failure, and a compound ANVIL-validated filesystem request.

## Remaining risks

- The Rust bridge is process-based and starts a standalone adapter process per resolution; a persistent integration protocol may be preferable for frequent requests.
- The bridge is opt-in and has not been used for real interactive CLI sessions outside pytest.
- Delete confirmation UX is implemented as a two-turn CLI confirmation gate and must remain enabled only for the explicitly opted-in Rust delete path.
- The Rust adapter binary is not part of an installed runtime; deployment must build or package `parity_adapter` or use a dedicated installed bridge binary.
