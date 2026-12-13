# Rust Directory Control execution contracts

## Contract boundary

`src/directory_control_contract.rs` defines Rust data-only contracts for the currently implemented Python Directory Control operations. It does not perform filesystem I/O, activate a Rust executor, change ANVIL, or expose a delete implementation.

The contract module is registered through `src/lib.rs`. Its request and result types are serializable for future bridge or parity use, but no production caller uses them yet.

## Operation contracts

| Contract | Python behavior | Rust contract representation |
|---|---|---|
| Navigate | Resolve against active current directory, preserve outside-workspace navigation, require a directory | `NavigateDirectory { target }` |
| Inspect | Relative targets use workspace containment; absolute targets permit outside-workspace inspection | `InspectTarget { target }` |
| List | Direct child listing; missing target and file-as-directory failures remain distinct | `ListDirectory { target, files_only, dirs_only }` |
| Read | 128 KiB UTF-8 read, replacement decoding and truncation notice | `ReadFile { target }` |
| Create directory | Reject an existing directory; create missing parents | Executed `CreateDirectory { target }` |
| Create file | Reject an existing file; preserve existing content by not overwriting | Executed `CreateFile { target, content }` |
| Write | Create-or-overwrite without backup or rollback | Executed `WriteFile { target, content }` |
| Update | Require an existing regular file and replace it | Executed `UpdateFile { target, content }` |
| Append | Create or append UTF-8 text | `AppendFile { target, content }` |
| Rename | Reject existing destination; move and verify source removal | `Rename { source, destination }` |
| Move | Both paths stay contained; destination directory semantics remain `shutil.move`-like; verify source removal | `Move { source, destination }` |
| Copy | Both paths stay contained; copy file or tree, preserve source, verify copied content and tree | `Copy { source, destination }` |
| Delete | No Python implementation | Rust-only `Delete { target, confirmed }`; file and empty directory only |

The contract distinguishes mutation intent. Phase 5D mutation executors implement create, write/update and rename/move/copy. Phase 5E adds confirmed Rust deletion of regular files and empty directories; append and recursive directory deletion remain outside the activated scope.

## Path policies

`PathPolicy` has three explicit variants:

- `FilesystemExecution`: canonical workspace containment is required before mutation or restricted operations.
- `TargetInspection`: relative targets are workspace-contained; absolute targets preserve `inspect_target()`'s exception.
- `DirectoryNavigation`: navigation intentionally permits an existing directory outside the active workspace.

These policies must not be replaced by a universal workspace check.

## Authorization

ANVIL remains upstream and authoritative. Directory Control must retain execution-time containment and operation preconditions. The Rust contracts do not add `AuthorizationManager`, do not claim `permissions.json` is enforced, and do not perform confirmation.

Python `DirectoryControl` has no delete method. Rust deletion is a separate capability, not Python parity, and requires both an explicit runtime switch and an explicit confirmation flag.

## Mutation semantics and limitations

- `create_file` collision rejects existing files.
- `create_directory` collision rejects existing directories.
- `rename` rejects an existing destination.
- `write_file` and `update_file` overwrite directly; no backup or rollback is represented.
- `append_file` may create a file and does not replace prior content.
- Cross-volume move behavior follows the delegated OS implementation rather than a Rust guarantee. No pre-move copy transaction is represented.
- Copy verification covers copied file content, directory entry sets, symlinks and file/directory type as in Python.
- Partial write/copy/move failure has no rollback contract; `PartialFailure` records an operation, completed steps and detail.
- Verification disagreement is a `VerificationFailure`, never success.
- Delete requires `confirmed=true`, rejects workspace/filesystem roots, rejects symlinks, deletes only regular files or empty directories, and rejects non-empty directory deletion.
- Delete has no backup, rollback or recovery guarantee.

## Error contracts

`DirectoryExecutionError` explicitly represents:

- `NoWorkspace`
- `WorkspaceNotFound`
- `OutsideWorkspace`
- `MissingTarget`
- `InvalidTarget`
- `TypeMismatch`
- `PermissionDenied`
- `DestinationCollision`
- `UnsupportedOperation`
- `PartialFailure`
- `ExecutionFailure`
- `VerificationFailure`

Request validation rejects empty targets and embedded NULs and rejects conflicting `ListDirectory(files_only=true, dirs_only=true)` inputs.

## Activation status

Rust execution is contractually available only behind explicit opt-in switches. No switch is enabled by default. Python implementations remain active and persistent user data is not modified by contract or parity tests.

## Read-only execution activation

`JARWIS_RUST_DIRECTORY_CONTROL=1|true|yes|on` enables Rust execution only for directory listing, target inspection, file reading and directory navigation. It is separate from `JARWIS_RUST_TARGET_RESOLVER`, which enables Rust target resolution.

Python Directory Control remains the default. Mutating operations always remain on the Python path. Missing or malformed Rust adapter execution is reported by `RustDirectoryControlUnavailable`; the switch does not silently fall back.

For cross-runtime parity, ISO-8601 inspection timestamps are compared at whole-second precision because Python and Rust can differ at sub-second rounding granularity on Windows. Raw timestamps remain present in both adapter outputs; only semantic comparison removes sub-second precision. Paths and all other fields remain exact.

## Create-operation activation

`JARWIS_RUST_DIRECTORY_MUTATIONS=1|true|yes|on` enables Rust create-directory and create-file execution only in ANVIL outcome-aware dispatch. It is independent from the read-only switch.

Write/update and rename/move/copy use `JARWIS_RUST_DIRECTORY_MUTATIONS`. Delete uses the separate `JARWIS_RUST_DIRECTORY_DELETE` switch. All remain Python-backed or unsupported unless their corresponding opt-in switch is enabled. Rust failures are not silently replaced by Python execution.

## Write/update activation

The existing `JARWIS_RUST_DIRECTORY_MUTATIONS=1|true|yes|on` switch also enables Rust write and update operations. It remains separate from the read-only switch.

- `WRITE_FILE` replaces the file content and creates missing parent directories/files, matching Python `write_file()`.
- `UPDATE_FILE` requires an existing regular file and replaces its content, matching Python `update_file()`.
- No backup, rollback or atomic-write guarantee is introduced.

## Rename/move/copy activation

The existing `JARWIS_RUST_DIRECTORY_MUTATIONS=1|true|yes|on` switch also enables Rust rename, move and copy operations.

- `RENAME` rejects an existing destination and verifies source removal and destination existence.
- `MOVE` supports existing-directory destinations, source-removal verification and cross-volume copy-plus-remove fallback.
- `COPY` supports file and directory copies, symlink preservation, directory-entry verification and content verification.
- No backup, rollback or atomicity guarantee is introduced.
- Delete is Rust-only under `JARWIS_RUST_DIRECTORY_DELETE`: regular files and empty directories only, with confirmation. Recursive directories, symlinks and roots remain unsupported.

## PPB/QUIPS contract handoff

The PPB/QUIPS models in `src/preprocessor.rs` describe messages sent between subsystems; they do not activate any execution. Directory Control requests must contain already-resolved paths and are independently validated by the executor. `TargetResolutionContractRequest` passes the existing `TargetReference` to the resolver, which remains resolution-only. ANVIL validation requests/responses are data contracts and do not implement validation logic.
