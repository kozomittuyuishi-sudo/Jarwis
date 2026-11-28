# Rust runtime migration map

## Repository baseline

- The active application is `Jarwis.py`; its `main()` owns the interactive turn loop and shutdown flow.
- `Jarwis.py` currently wires conversation management, working memory, cognitive processing, QUIPS, ANVIL/executive validation, directory operations, provider dispatch, persona and introspection into one process.
- Python integrations include Ollama/OpenAI clients and other packages declared in `configuration/requirements (1).txt`. The Python runtime remains authoritative; this Rust foundation does not duplicate its conversation or action pipeline.
- Configuration and user data live under `configuration/`, including `brain_config.json`, `brain_registry.json`, `memory.json`, `project_context.json`, and `tasks.json`. Rust currently reads only the two brain configuration files and does not modify any existing data.
- The Windows repository uses normal filesystem paths and existing directory-control protections; path handling and action authorization must be parity-tested before those responsibilities migrate.
- Baseline: `.venv\Scripts\python.exe -m pytest -q` — 1,133 passed.

## Subsystem dependency map

| Responsibility | Current Python boundary | Dependencies / migration constraints |
| --- | --- | --- |
| Application lifecycle | `Jarwis.py` | Central turn loop; keep Python as host until Rust replacements integrate and pass end-to-end tests. |
| Target resolution | `target_resolver.py`, `target_resolution_models.py` | Deterministic path classification and resolution; preserve Python behavior and keep execution/authorization in existing consumers. |
| Directory Control integration | `rust_target_resolver_bridge.py`, `Jarwis.py`, `directory_control/` | Opt-in Rust resolution only; Directory Control remains the executor and workspace-boundary authority. |
| Brain and provider dispatch | `brains/brain.py`, `brains/brain_dispatcher.py`, `brains/cloud_brain.py`, `configuration/brain_config.json`, `configuration/brain_registry.json` | Local Ollama and cloud integrations; preserve local-first policy, provider selection, fallback and quota behavior. |
| Working Memory | `memory/working_memory.py` | Session facts, context handoff, action evidence and persistent-memory separation; requires serialization and restart/session-isolation parity. |
| Conversation and Project Context | `conversation/`, `configuration/project_context.json` | Entity/reference tracking and conversational context depend on Working Memory and request processing. |
| Cognitive Engine / Evaluator | `cognition/`, `conversation/cognitive/evaluator.py` | Receives validated routing/context; cognitive cloud-tier hints must not override provider policy. |
| Executive / ANVIL | `cognition/executive_layer.py`, `cognition/executive.py` | Depends on request understanding and Working Memory; remains the executable-action validator and must reject unsafe/invalid actions. |
| Preprocessor / QUIPS | `preprocessor_brain.py`, `quips.py`, `pipeline/` | Request decomposition and routing feed executive validation, directory operations and provider selection. |
| Directory Control | `directory_control/`, `directory_reader/` | Windows path/workspace isolation and verification behavior must be retained; do not bypass ANVIL. |
| Tasks | `configuration/tasks.json`, task handling in `Jarwis.py` | Persistent JSON compatibility and lifecycle tests required before migration. |
| Diagnostics / introspection | `diagnostics/`, `runtime/introspection/` | Should observe actual runtime state; do not report unmigrated subsystems as active Rust implementations. |

## Migration order and acceptance gates

1. Rust foundation: Cargo entry point, configuration read, structured errors/diagnostics, registry and startup/shutdown. Current status: implemented; Python remains active.
2. Target-resolution data contracts: Rust enums and `TargetReference` / `ResolvedTarget` mirror the Python string values, fields, defaults, and JSON shape. Current status: implemented in `src/target_resolution.rs`; not yet used by the Python resolver.
3. Cross-runtime parity harness: `tools/parity_harness.py` runs shared fixtures through Python and Rust adapters using isolated temporary filesystems. It preserves missing-versus-null, status, error category, path semantics, and candidate ordering; no path normalization is applied by the comparator. The intentional-mismatch self-test remains covered.
4. Target resolution: behavior and dependencies are documented in `docs/TARGET_RESOLVER_AUDIT.md`; `src/target_resolution.rs` and `src/target_resolver.rs` implement the Rust contracts and resolver. Current validation: 11 model and 45 resolver fixtures pass on Windows, the resolver regression suite and integration tests pass, all 1,138 Python tests pass, and Rust formatting, Clippy (`-D warnings`), and 14 Rust unit tests pass. Python remains authoritative and active; resolver integration with Directory Control has not begun.
5. Keep the resolver boundary stable before moving Working Memory, QUIPS, the Cognitive Engine, or executive behavior. Directory Control execution, ANVIL, and provider-routing policies remain unchanged.
6. Integrate the Rust components behind the existing Python host only after lifecycle, conversation, persistence, provider fallback, restart, and relevant Windows integration tests pass. Retire Python components only after explicit acceptance.

## Rust foundation scope

`jarwis-runtime` validates and loads the existing brain settings and registry as opaque JSON, preserving unknown fields and avoiding writes. `JARWIS_CONFIG_DIR` selects a configuration directory; otherwise `JARWIS_HOME\configuration` or an ancestor containing `configuration\brain_config.json` is used. It registers only the implemented configuration and diagnostics foundations. `--check-config`, `--help`, and `--version` are supported; conversation, provider calls, memory writes, and executable actions intentionally remain with Python.
