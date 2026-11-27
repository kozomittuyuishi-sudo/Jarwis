# Target resolver behavior and dependency audit

## Contract and ownership

`target_resolver.py` is a deterministic leaf between QUIPS and filesystem execution:

1. QUIPS creates a `TargetReference` describing the interpreted target, strategy, action, scope, and any pre-resolved context.
2. `TargetResolver` maps that reference to a `ResolvedTarget`.
3. Directory Control or another executor consumes the structured result; the resolver itself never performs the requested operation.

The resolver imports only Python standard-library path, regex, dataclass, and typing support plus the target model types. It has no import dependency on QUIPS, Preprocessor Brain, or Directory Control. Workspace objects are accepted through a duck-typed adapter.

## Complete implementation map

### String/path helpers

- `_looks_windows(raw)`: Windows-looking if a drive prefix has a slash, the input begins with a UNC backslash pair, or any backslash occurs.
- `looks_absolute(raw)` (with backward-compatible `_looks_absolute` alias): true for a drive-rooted path, UNC backslash path, `//...`, or `/...`; false for drive-relative forms such as `C:foo` and ordinary relative paths.
- `normalize_target_string(raw)`: trims surrounding whitespace, then applies `ntpath.normpath` to Windows-looking strings and `posixpath.normpath` otherwise. It is lexical only.
- `_join_and_normalize(base, rel)`: joins and normalizes using Windows path rules when either input looks Windows-like; otherwise POSIX rules.
- `_basename(raw)`: selects `ntpath` or `posixpath` from the same dialect heuristic and strips trailing separators.
- `_is_within(root, candidate)`: lexical normalized boundary check; Windows comparisons are lowercased, POSIX comparisons remain case-sensitive. It does not resolve symlinks or access disk.

### Workspace and policy

- `WorkspaceSource` accepts `None`, a string, a zero-argument callable, or an object whose callable `get_active_directory()` takes precedence over its callability.
- `WorkspaceProvider.get_active_directory()` queries its source each time; it does not cache the returned workspace.
- `_EXISTENCE_REQUIRED_ACTIONS` contains `ACCESS`, `READ`, `LIST`, `DELETE`, `MOVE_SOURCE`, `COPY_SOURCE`, and `RENAME_SOURCE`. A resolved-but-absent target for these actions becomes `NOT_FOUND`; destinations and create/write/append actions may remain `RESOLVED` with `NOT_EXISTS`.

### `TargetResolver` methods and flow

- `__init__` adapts the workspace, copies scope registrations, and clamps search depth to at least zero.
- `register_scope` adds or replaces an exact named scope. Lookup is case-insensitive and honors registration insertion order.
- `active_workspace` delegates to the provider.
- `resolve` is the safety boundary: catches unexpected exceptions and returns `INVALID_TARGET`, `method=NONE`, with diagnostic text.
- `_resolve_inner` rejects missing/blank targets and NULs before dispatch. It uses the declared mode directly; only `UNSPECIFIED` invokes `_classify_mode`. It applies `_apply_action_policy` after a strategy returns.
- `_classify_mode` chooses exactly one mode in order: absolute-path shape, provided scope, active workspace, otherwise relative. It does not retry another strategy after a failure.
- `_resolve_absolute` normalizes, then finalizes with active-workspace boundary enforcement when a workspace exists.
- `_resolve_relative` uses truthy `context.base_dir` first, else the active workspace. Without either it returns `MISSING_CONTEXT`. Its boundary is the active workspace, not the explicit base; without an active workspace it applies no boundary.
- `_resolve_workspace_relative` requires an active workspace, joins under it, checks the special exact/stem collision rule, then finalizes against that workspace.
- `_extension_collision_candidates` applies only when the hint is `UNKNOWN`, the original target has no host-native `Path.suffix`, and the normalized target is within the workspace. It combines an existing exact file/directory with same-stem sibling files (not sibling directories), using case-folded names; only multiple candidates yield `AMBIGUOUS`.
- `_resolve_named_scope` requires a scope. `_lookup_scope` checks, in order: explicit registrations; a case-insensitive match to the active workspace basename; then one direct workspace child that is a directory. It does not search nested directories. The resolved candidate is bounded to the scope root.
- `_resolve_smart_search` uses `context.search_roots`, or the active workspace if the list is empty. No roots means `MISSING_CONTEXT`. It searches exact basenames case-insensitively with `_scoped_walk`; no matches is `NOT_FOUND`, multiple sorted unique paths is `AMBIGUOUS`, and one match is finalized without workspace-boundary enforcement.
- `_scoped_walk` walks to configured maximum depth (root is depth zero), descends only directories, and ignores directory enumeration errors.
- `_resolve_context_reference` accepts truthy `context.reference_path`, else `context.referenced_target`; absence is `MISSING_CONTEXT`. It delegates once to absolute, workspace-relative, or relative resolution, then restores the caller's original target, sets method `CONTEXT_REFERENCE`, and records `dereferenced_to`.
- `_finalize` checks lexical scope containment before probing. An outside candidate retains its normalized `resolved_path`, caller target-type hint, and workspace metadata. Otherwise it returns `RESOLVED` with host-native existence and type information.
- `_probe` uses `pathlib.Path.is_file()` then `.is_dir()`. Existing filesystem type overrides the hint; missing paths keep a truthy hint or use `UNKNOWN`; caught `OSError` yields `ExistenceState.UNKNOWN` and the same hint fallback.
- `_apply_action_policy` changes only `RESOLVED` + `NOT_EXISTS` results for the closed required-action set. It never changes ambiguity, scope, or other failures.

## Workspace/current-directory behavior

There is **no implicit current-working-directory fallback**. Relative references use explicit `context.base_dir` or the current active workspace. Workspace-relative references require an active workspace. If neither source is available, the resolver reports `MISSING_CONTEXT` rather than guessing. A callable/object workspace source is queried on each use.

## Output/error behavior

| Condition | Status/method | Path/candidates |
| --- | --- | --- |
| Empty target, NUL, unsupported mode, or unexpected exception | `INVALID_TARGET`/`NONE`, except unknown mode -> `UNSUPPORTED_REFERENCE`/`NONE` | Generally no path; unexpected exception is retained in `error`. |
| Missing required base/workspace/reference | `MISSING_CONTEXT`/`NONE` | No path. |
| Unknown named scope | `SCOPE_NOT_FOUND`/`NONE` | No path; scope metadata is retained. |
| Lexical escape from enforced root | `OUTSIDE_SCOPE`, with the strategy's method | Normalized candidate retained; workspace metadata included. |
| Smart search has no match | `NOT_FOUND`/`SMART_SEARCH`, `NOT_EXISTS` | No resolved path; search roots retained. |
| Multiple smart-search or exact/stem candidates | `AMBIGUOUS` | No single resolved path; candidates are sorted and returned. |
| Structurally valid path exists or does not yet exist | `RESOLVED` unless the action policy downgrades absence | Normalized path retained; existence state and observed/hinted type returned. |

Expected conditions are result statuses, not exceptions. Messages are internal diagnostics, not guaranteed user-facing text.

## Consumers and boundaries

- `quips.py`: imports `looks_absolute`; `resolve_target_reference` only dispatches `FILE_OPERATION` requests with a `target_reference`, then uses an injected resolver or creates `TargetResolver`.
- `Jarwis.py`: uses the resolver for direct read/open, action and destination resolution, and other filesystem execution flows. It interprets statuses before handing a path to Directory Control.
- `preprocessor_brain.py`: validates directory commands through the resolver before forwarding them to its directory executor; maps statuses to PPB errors.
- `tests/test_cost_control_local_routing.py`: wraps `TargetResolver.resolve` to assert local routing/navigation behavior.
- `target_resolution_models.py`: owns all enum-like string vocabularies and `TargetReference`/`ResolvedTarget` data. It has no resolver logic.

## Existing tests and historical edge cases

- `target_resolver_tests.py` is the standalone behavioral suite and is wrapped by `tests/test_target_resolver.py`. It exercises Windows/POSIX lexical normalization, drive/UNC/absolute classification, path traversal containment, absolute/relative/workspace/named-scope/smart/context routes, smart-search depth and ambiguity, missing scope/context, action-aware missing-target behavior, invalid/NUL targets, outside-workspace results, whitespace-containing paths, unspecified-mode precedence, and all three Python workspace-source forms.
- `tests/test_target_identification.py` and `tests/test_quips_target_resolution_integration.py` cover resolver outputs through current consumers, including type overrides from the filesystem and ambiguity preservation.
- Temporary filesystem tests use native temporary paths. Pure Windows string normalization is tested separately; on non-Windows hosts, host-native `Path` existence checks intentionally do not resolve literal Windows paths.
- Git history for these paths contains a resolver-development commit (`ea010e0`); the standalone suite retains the associated regression cases, including explicit-base boundary enforcement and ambiguous exact/stem matching.

## Rust implementation constraints

The resolver can be ported behind the Rust model contract without changing the existing Python or Directory Control boundary. Rust must preserve strategy precedence, all result fields/statuses, raw target hints, and error categories. Lexical Windows/POSIX path functions must remain host-independent; filesystem probes must remain host-native. Tests should use isolated temporary roots and compare the entire structured result except the documented runtime-specific error message/type fields. Actual Windows execution is required to validate native filesystem behavior before considering Directory Control integration.

## Rust migration status

The resolver behavior above has been implemented in `src/target_resolver.rs` against the existing typed model contract. The Rust adapter is exercised by the reusable cross-runtime harness; fixtures use isolated temporary workspaces and compare structured results without normalizing path strings or meaningful status/type differences.

On Windows, all 45 resolver fixtures and 11 model fixtures passed. The Python standalone resolver suite passed, its target-identification and QUIPS integration tests passed (15 tests), and the full Python suite passed (1,138 tests). The parity harness tests passed (5 tests); Rust formatting and Clippy with warnings denied passed, as did all 14 Rust unit tests. No Python/Rust mismatches remain in the current fixtures.

The Python resolver remains unchanged and authoritative. This migration stops at the resolver boundary: no Directory Control execution or other downstream subsystem has been migrated or integrated.
