# Directory Control execution audit

## Scope

This is an audit of the existing Python filesystem execution subsystem. No production implementation was changed and no filesystem operation was migrated or added.

## 1. Filesystem execution dependency map

```text
QUIPS / PreprocessorBrain
  -> TargetReference
  -> TargetResolver (Python reference or opt-in Rust bridge)
  -> ResolvedTarget
  -> Jarwis ANVIL/execution dispatch
  -> DirectoryControl
       -> DirectoryControl._resolve()
       -> path_security.resolve_workspace_path()
       -> pathlib / shutil / os
       -> DirectoryReader for workspace indexing/list support
```

Primary files:

- `directory_control/directory_control.py`: workspace state, resolution, execution, verification, typed errors.
- `directory_control/path_security.py`: canonical workspace validation and typed path errors.
- `directory_control/__init__.py`: public exports.
- `directory_reader/reader.py`: read-only indexing and relevant-file reads.
- `directory_reader/session.py`: transient active-reader state.
- `rust_target_resolver_bridge.py`: opt-in process bridge that returns a resolved target only.
- `Jarwis.py`: ANVIL dispatch and operation-specific read/write/move/copy/rename handling.
- `quips.py`: structured request interpretation and `TargetReference` construction.
- `preprocessor_brain.py`: legacy/deterministic directory command path.
- `cognition/executive_layer.py`: ANVIL plan construction and supported-operation validation.
- `configuration/permissions.json`: declares file read/write/delete permissions and confirmation flags, but is not called by the active Directory Control methods.

## 2. Operation-to-function mapping

| User intent | Python function | Execution behavior | Post-operation verification |
|---|---|---|---|
| Set/switch workspace | `set_directory`, `switch_directory` | Resolve and validate workspace, index it, replace active state only on success | Reader must load successfully |
| Clear workspace | `clear_directory` | Clears session state and reader; does not delete files | Returns previous path or `None` |
| Navigate | `navigate_directory` | Absolute or active-base relative resolution, existence/type checks, activate directory | Final path must exist and be a directory |
| Inspect | `inspect_target` | Absolute bypass in inspect only; relative path uses workspace `_resolve` | Existence and regular file/directory type |
| List | `list_directory` | `_resolve`, reject missing/file targets, enumerate direct entries | Entries only; no separate post-operation verify |
| Search | `search_files` | Workspace recursive name substring search, case-insensitive | No mutation/postcondition |
| Get indexed files | `get_indexed_files` | Re-index if reader root differs | Reader result |
| Read | `read_file` | `_resolve`, existence/type checks, read 128 KB UTF-8 replacement decoding | Existence/type only |
| Create file | `create_file` | `_resolve`, reject existing files, create parent directories, write | File exists |
| Write | `write_file` | `_resolve`, create parents, replace whole file | File exists |
| Append | `append_file` | `_resolve`, create parents, append UTF-8 | File exists |
| Update | `update_file` | `_resolve`, require existing regular file, replace whole content | File exists |
| Create directory | `create_directory` | `_resolve`, reject existing directory, create parent directories | Directory exists |
| Move | `move` | Resolve source/destination, require source, move, verify destination exists and source gone | Destination exists; source absent |
| Copy | `copy` | Resolve source/destination, preserve source, copy file or tree, verify content/tree/symlinks | Copy exists and matches source |
| Rename | `rename` | Resolve source/destination, reject existing destination, rename | Destination exists; source absent |
| Delete | No implementation | QUIPS/preprocessor recognize it; `DirectoryControl` has no `delete()`; preprocessor reports capability unavailable | None |
| Directory reader | `DirectoryReader.read_directory` | Read-only validation/indexing of supported text files | Structured success/error result |

## 3. Python execution contract

All mutating methods are instance methods on `DirectoryControl`; the active workspace is process/session state. A method call follows this order:

1. Require an active workspace for all except absolute navigation and absolute inspect.
2. Resolve relative paths against the active workspace.
3. Resolve symlinks and `..` components through `Path.resolve()`.
4. Verify canonical target containment for normal Directory Control operations.
5. Perform operation-specific existence/type/precondition checks.
6. Execute with `pathlib` or `shutil`.
7. Verify the operation postcondition.
8. Return a concrete `Path` or structured result, or raise a typed `DirectoryControlError`.

The Rust resolver bridge supplies only resolution output. Jarwis validates resolved status, ambiguity, missing context and outside-scope before calling Directory Control. Directory Control independently revalidates every supplied path.

## 4. Proposed Rust execution contract

The Rust subsystem should expose one executor service with typed requests and outcomes, while preserving Directory Control as the single executor in the current Python-first architecture.

Recommended contract layers:

- `ExecutionContext { workspace_root, active_directory }`
- `ResolvedSource` and `ResolvedDestination` carrying canonical paths, target type, existence state and resolution status.
- `FileOperation` enum: `SetWorkspace`, `SwitchWorkspace`, `ClearWorkspace`, `Navigate`, `Inspect`, `List`, `Search`, `Read`, `CreateFile`, `WriteFile`, `AppendFile`, `UpdateFile`, `CreateDirectory`, `Move`, `Copy`, `Rename`.
- `ExecutionRequest { operation, source, destination, content, options }`
- `ExecutionOutcome { status, actual_path, metadata, verification }`
- Typed errors: no workspace, workspace not found, outside workspace, source missing, type mismatch, already exists, permission denied, I/O failure, verification failure.

Rust must not consume raw natural-language targets or infer targets. Resolution status must be checked before executor dispatch. Every operation must re-run canonical containment and precondition checks before mutation. Operation planning and verification must remain outside filesystem primitives.

## 5. Safety and authorization dependency map

### ANVIL

- `ExecutiveLayer.analyze_action_plan()` validates QUIPS structure and converts filesystem desired outcomes into supported operations.
- Missing required target, ambiguity, malformed dependencies and unsupported operations invalidate or block execution.
- Compound execution isolates units and propagates dependency failures.
- ANVIL must validate before `_execute_understood_filesystem_request()` dispatches.

### Permissions

- `configuration/permissions.json` defines `files.read`, `files.write`, and `files.delete`.
- `AuthorizationManager` exists but active Directory Control code does not instantiate or call it.
- No active Directory Control method currently checks `files.read`, `files.write`, or `files.delete`.
- Therefore, the actual executable authorization gate is ANVIL/QUIPS validation plus operation preconditions, not the permissions file.
- This finding should be preserved: do not silently claim Rust or Python Directory Control enforces the declared file permissions until that behavior is explicitly implemented and tested.

### Confirmation

- The control-layer permission model marks write/delete permissions as requiring confirmation, but it does not perform confirmation itself.
- No filesystem confirmation protocol exists in `DirectoryControl`.
- Jarwis has separate shutdown/memory confirmations; those are not destructive filesystem confirmations.
- Delete is recognized but not implemented, so there is currently no delete confirmation or delete execution path.

### Workspace safety

- `resolve_workspace_path()` resolves the workspace and target canonically.
- Relative paths resolve against the workspace root.
- Absolute paths are also containment-checked.
- Symlinks escaping the workspace are rejected through canonical `Path.resolve()`.
- `inspect_target()` intentionally bypasses containment for absolute inspection paths; this is the one documented exception.
- `navigate_directory()` intentionally permits navigation outside the current workspace; only existence and directory type are required.

## 6. Backup, overwrite, rollback and verification

- No backup or transaction system exists.
- `create_file()` refuses an existing file.
- `write_file()` and `update_file()` overwrite existing content directly.
- `append_file()` preserves existing content by appending.
- `create_directory()` refuses an existing directory.
- `move()` and `rename()` use direct filesystem primitives; rename refuses an existing destination, but move/copy behavior follows `shutil` semantics and existing destination handling.
- `copy()` refuses copying a directory into itself or a descendant.
- No rollback is implemented for partial move/copy/write failure.
- Mutations verify existence or removal only; write/apply content correctness is additionally read back by Jarwis in outcome-aware execution.
- Copy verifies file content, directory entry sets, symlinks and directory/file types.
- Jarwis records action evidence and verification status in Working Memory.

## 7. Windows-specific behavior inventory

- Workspace paths are resolved with `pathlib.Path`; forward and backslashes are normalized by Windows `Path`.
- Drive-letter absolute paths, UNC paths, forward-slash drive paths and relative Windows paths are covered by target-resolution tests.
- Navigation tests cover absolute, backslash, forward-slash, spaces and parent traversal.
- `os.access()` is used for inspect readable/writable hints.
- `Path.resolve()` and `relative_to()` enforce canonical containment.
- Embedded NULs are expected to become OS/path exceptions rather than reach mutation.
- Relative paths such as `C:foo` remain target-resolver semantics rather than `Path.is_absolute()` assumptions.
- Native temporary directories are used for operation tests.
- UNC/symlink behavior should be re-tested explicitly on Windows because host-native `Path.resolve()` and junction/symlink handling differ from POSIX.

## 8. Existing test and historical failure coverage

Major suites:

- `tests/test_directory_control.py`: workspace lifecycle, listing, reading, creation, writing, append/update, move/copy/rename, typed errors, traversal, no-workspace behavior, mocked I/O failures and verification.
- `tests/test_navigation.py`: navigation unit and integration behavior, Windows/POSIX separators, parent navigation, invalid targets and active-workspace preservation.
- `tests/test_workspace_lifecycle.py`: set/switch/clear state transitions and invalid workspace preservation.
- `tests/test_directory_reader.py`: supported extensions, skip directories, binary exclusion, limits, indexing, session behavior and read-only guarantees.
- `tests/test_request_understanding.py`: resolution before execution, missing/ambiguous targets, context references, write verification disagreement, failures, compound actions and copy/move evidence.
- `tests/test_anvil_integration.py`: validated compound plans, failed prerequisite blocking, verification mismatch rejection and CLI rejection before cognitive/provider dispatch.
- `tests/test_rust_directory_control_integration.py`: opt-in Rust resolver feeding read/mutation paths, outside-target rejection and compound ANVIL execution.

Historical failure cases represented by tests include:

- Traversal and outside-workspace absolute paths.
- No active workspace.
- Existing file/directory preconditions.
- Missing source or destination ambiguity.
- Copy into a directory's descendant.
- Move/copy/rename I/O failures.
- Permission and read/write OSError mocks.
- Verification mismatch that must not be reported as success.
- Contextual writes after the referenced file disappears.
- Failed compound prerequisite blocking dependent units.
- Rust adapter missing or unavailable.
- Failed indexing preserving a previous workspace.
- Symlink or directory entry mismatch during copy verification.

## 9. Ordered migration plan

1. Introduce a Rust executable contract that matches `DirectoryControl` outcomes and typed exceptions.
2. Migrate read-only inspection/list/search/index operations first.
3. Migrate file reading with the exact 128 KB truncation and UTF-8 replacement behavior.
4. Migrate directory and file creation with existing precondition behavior.
5. Migrate write and append, preserving direct-overwrite and append semantics.
6. Migrate update only after explicit existing-file behavior is parity-tested.
7. Migrate move and rename, including actual destination, source-removal and overwrite safeguards.
8. Migrate copy, including directory recursion, symlinks and independent content verification.
9. Integrate delete only as a separately authorized, confirmed, destructive operation; do not implement it merely to complete an enum or migration table.
10. Add canonical symlink, Windows junction, UNC, case-insensitive and drive-letter parity fixtures.
11. Integrate in shadow/opt-in mode and compare structured outcomes against Python for every operation.
12. Activate Rust only after ANVIL, permission policy, confirmation policy and rollback/verification acceptance are complete.
