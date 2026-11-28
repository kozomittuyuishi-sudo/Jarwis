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
| Create directory | Reject an existing directory; create missing parents | `CreateDirectory { target }` |
| Create file | Reject an existing file; preserve existing content by not overwriting | `CreateFile { target, content }` |
| Write | Create-or-overwrite without backup or rollback | `WriteFile { target, content }` |
| Update | Require an existing regular file and replace it | `UpdateFile { target, content }` |
| Append | Create or append UTF-8 text | `AppendFile { target, content }` |
| Rename | Reject existing destination; move and verify source removal | `Rename { source, destination }` |
| Move | Both paths stay contained; destination directory semantics remain `shutil.move`-like; verify source removal | `Move { source, destination }` |
| Copy | Both paths stay contained; copy file or tree, preserve source, verify copied content and tree | `Copy { source, destination }` |
| Delete | No contract execution | `Delete { target }` is represented only as `UnsupportedOperation` |

The contract distinguishes mutation without implementing mutation. `is_mutating()` is descriptive only.

## Path policies

`PathPolicy` has three explicit variants:

- `FilesystemExecution`: canonical workspace containment is required before mutation or restricted operations.
- `TargetInspection`: relative targets are workspace-contained; absolute targets preserve `inspect_target()`'s exception.
- `DirectoryNavigation`: navigation intentionally permits an existing directory outside the active workspace.

These policies must not be replaced by a universal workspace check.

## Authorization

ANVIL remains upstream and authoritative. Directory Control must retain execution-time containment and operation preconditions. The Rust contracts do not add `AuthorizationManager`, do not claim `permissions.json` is enforced, and do not perform confirmation.

Delete is represented as `UnsupportedOperation("DELETE")` because Python `DirectoryControl` has no delete method.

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

No filesystem operation is activated. No Python code was modified. No persistent user data was accessed or changed. The Rust contracts are compiled and unit-tested only.

## Read-only execution activation

`JARWIS_RUST_DIRECTORY_CONTROL=1|true|yes|on` enables Rust execution only for directory listing, target inspection, file reading and directory navigation. It is separate from `JARWIS_RUST_TARGET_RESOLVER`, which enables Rust target resolution.

Python Directory Control remains the default. Mutating operations always remain on the Python path. Missing or malformed Rust adapter execution is reported by `RustDirectoryControlUnavailable`; the switch does not silently fall back.

For cross-runtime parity, ISO-8601 inspection timestamps are compared at whole-second precision because Python and Rust can differ at sub-second rounding granularity on Windows. Raw timestamps remain present in both adapter outputs; only semantic comparison removes sub-second precision. Paths and all other fields remain exact.

## Create-operation activation

`JARWIS_RUST_DIRECTORY_MUTATIONS=1|true|yes|on` enables Rust create-directory and create-file execution only in ANVIL outcome-aware dispatch. It is independent from the read-only switch.

Write/update, rename/move/copy, delete and all other mutations remain on Python. Rust create failures are not silently replaced by Python execution.
