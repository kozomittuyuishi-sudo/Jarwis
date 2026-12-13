# Cross-runtime parity harness

## Run

From the repository root on Windows or another Cargo-supported platform:

```powershell
python tools\parity_harness.py
python tools\parity_harness.py --fixture tests\parity\fixtures\target_resolution_invalid_type.json
python tools\parity_harness.py --self-test
```

Both fixtures exit `0` only when all cases match. The target-type regression fixture preserves integer, floating-point, numeric-string, negative, zero, large integer, null, boolean, object, array, and valid string cases. `--self-test` verifies the comparator notices an intentionally different successful value. Adapter/build failures exit `2`.

## Architecture

- Versioned JSON fixtures in `tests/parity/fixtures/` contain component, case kind, identical JSON input and optional expected-output assertions.
- `ComponentAdapter` provides the Python implementation and Rust request mapping. Register a component in `tools/parity_harness.py`; add its Rust implementation dispatch in `examples/parity_adapter.rs` and a shared fixture. Existing execution, reporting, temporary-directory isolation and exit-code handling remain unchanged.
- Each case receives a fresh temporary workspace, passed to both adapters separately from the compared model input. The target-resolution models do not access the filesystem; later filesystem adapters can use the provided workspace without touching developer data.
- The Rust adapter streams one JSON request and response per line. The runner captures process errors, validates output count, and prints both implementation outputs for a mismatch.
- Fixture `expected` values are recursive assertions against both raw outputs; Python/Rust parity still compares the complete semantic output.

## Comparison and normalization policy

- Successful outputs are compared exactly as JSON values. Object member ordering is ignored as JSON representation; key presence, `null` versus missing, array order, enum/status strings, and every path character remain significant.
- Error outcomes compare the shared `outcome` and `error.category`. Runtime-specific `error.type` and `error.message` are retained in diagnostics but excluded from semantic equality because Python and Rust report language-specific exception details. Error category is not normalized: differing categories fail parity.
- No path separators, drive letters, case, absolute/relative forms, Unicode, or path semantics are normalized. The target-resolution model is data-only, so current cases validate exact path-string transport, not filesystem resolution or Windows access behavior.
- Temporary workspace paths are harness context, not model output, and are not compared. No production configuration or user data is read or written by these fixtures.

The valid-contract fixture covers defaults and optional fields, drive-letter and separator variants, relative/nested/workspace-relative values, Unicode, spaces, unknown string enums, missing-required-field errors and an unresolved-target status. The regression fixture verifies Python's data-only model behavior for non-string target-type values; those values are transported unchanged, not validated or coerced.

## Directory Control fixtures

The current mutation fixtures use isolated temporary workspaces and cover success and failure outcomes:

- `directory_control_read_only.json`: read-only inspect/list/read/navigation behavior.
- `directory_control_create.json`: create-directory and create-file success, collisions, type errors, absolute-contained paths and outside-workspace paths.
- `directory_control_write_update.json`: create/overwrite/empty/unicode content, missing updates, directory targets and outside-workspace protection.
- `directory_control_move_mutations.json`: rename/move/copy files and directories, collisions, missing sources, outside destinations, descendants and Unicode paths.

Mutation fixtures compare status, key presence, raw error categories, path values and resulting filesystem state. Copy cases verify content and tree outcomes. `--self-test` separately verifies mismatch detection.

Delete is a Rust-only capability because the audited Python implementation does not exist. It is validated with dedicated Rust and Python integration tests rather than fabricated cross-runtime parity fixtures.

`ppb_quips_contracts.json` validates serialization compatibility for the current Python `quips.RequestUnit` / `RequestUnderstanding` representation. It does not claim PPB/QUIPS algorithm parity; Phase 6C owns pipeline behavior. Absent/null distinctions and unknown classification values also have Rust unit coverage where the Python request-unit schema does not represent that extension.
