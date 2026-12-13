#!/usr/bin/env python
"""Run shared fixtures through Python reference and Rust component adapters."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE = ROOT / "tests" / "parity" / "fixtures" / "target_resolution_models.json"
sys.path.insert(0, str(ROOT))


class ComponentAdapter:
    """Python-side adapter contract for a fixture component."""

    def prepare(self, case: Mapping[str, Any], workspace: Path) -> None:
        del case, workspace

    def run_python(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        raise NotImplementedError

    def rust_request(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        raise NotImplementedError


class TargetResolutionModelsAdapter(ComponentAdapter):
    def run_python(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        kind = case["kind"]
        data = _expand_fixture_paths(case["input"], workspace)
        try:
            if kind == "target_reference":
                from target_resolution_models import TargetReference

                value = TargetReference(**data).to_dict()
            elif kind == "resolved_target":
                from target_resolution_models import ResolvedTarget

                value = ResolvedTarget(**data).to_dict()
            else:
                return _error("adapter_error", "UnsupportedCase", f"unsupported model kind: {kind}")
            return {"outcome": "ok", "value": value}
        except (TypeError, ValueError) as error:
            return _error("invalid_input", type(error).__name__, str(error))
        except Exception as error:
            return _error("adapter_error", type(error).__name__, str(error))

    def rust_request(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        return {
            "component": case["component"],
            "kind": case["kind"],
            "input": _expand_fixture_paths(case["input"], workspace),
            "workspace": str(workspace),
        }


class PpbQuipsContractsAdapter(ComponentAdapter):
    def run_python(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        del workspace
        from preprocessor_brain import (
            ClassificationResult,
            IntentResult,
            ParsedCommand,
            PreprocessorResult,
        )
        from quips import QUIPSResult, RequestUnderstanding, RequestUnit
        from target_resolution_models import TargetReference

        data = dict(case["input"])
        kind = case["kind"]
        if kind == "parsed_command":
            try:
                return {"outcome": "ok", "value": ParsedCommand(**data).to_dict()}
            except (TypeError, ValueError) as error:
                return _error("invalid_input", type(error).__name__, str(error))
        if kind == "ppb_result":
            try:
                return {"outcome": "ok", "value": PreprocessorResult(**data).to_dict()}
            except (TypeError, ValueError) as error:
                return _error("invalid_input", type(error).__name__, str(error))
        if kind == "classification_result":
            try:
                return {"outcome": "ok", "value": asdict(ClassificationResult(**data))}
            except (TypeError, ValueError) as error:
                return _error("invalid_input", type(error).__name__, str(error))
        if kind == "intent_result":
            try:
                return {"outcome": "ok", "value": asdict(IntentResult(**data))}
            except (TypeError, ValueError) as error:
                return _error("invalid_input", type(error).__name__, str(error))
        if kind == "quips_result":
            try:
                data["requests"] = [
                    self._request_unit(item, RequestUnit, RequestUnderstanding, TargetReference)
                    for item in data["requests"]
                ]
                return {"outcome": "ok", "value": QUIPSResult(**data).to_dict()}
            except (TypeError, ValueError, KeyError) as error:
                return _error("invalid_input", type(error).__name__, str(error))
        return {
            "outcome": "ok",
            "value": self._request_unit(
                data, RequestUnit, RequestUnderstanding, TargetReference
            ).to_dict(),
        }

    @staticmethod
    def _request_unit(data, request_unit_type, understanding_type, target_reference_type):
        data = dict(data)
        if data.get("target_reference") is not None:
            data["target_reference"] = target_reference_type(**data["target_reference"])
        if data.get("destination_reference") is not None:
            data["destination_reference"] = target_reference_type(**data["destination_reference"])
        if data.get("understanding") is not None:
            data["understanding"] = understanding_type(**data["understanding"])
        return request_unit_type(**data)

    def rust_request(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        del workspace
        return {
            "component": case["component"],
            "kind": case["kind"],
            "input": case["input"],
        }


class DirectoryControlReadOnlyAdapter(ComponentAdapter):
    def prepare(self, case: Mapping[str, Any], workspace: Path) -> None:
        setup = case.get("setup", {})
        for directory in setup.get("directories", []):
            _safe_fixture_path(workspace, directory).mkdir(parents=True, exist_ok=True)
        for relative_path, contents in setup.get("files", {}).items():
            path = _safe_fixture_path(workspace, relative_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")

    def run_python(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        from directory_control import DirectoryControl

        control = DirectoryControl()
        control.set_directory(str(workspace))
        data = _expand_fixture_paths(case["input"], workspace)
        kind = case["kind"]
        try:
            if kind == "LIST_DIRECTORY":
                entries = control.list_directory(
                    data.get("target", "."),
                    files_only=data.get("files_only", False),
                    dirs_only=data.get("dirs_only", False),
                )
                return {"outcome": "ok", "value": {"entries": entries}}
            if kind == "INSPECT_TARGET":
                value = control.inspect_target(data["target"])
                return {"outcome": "ok", "value": value}
            if kind == "READ_FILE":
                content = control.read_file(data["target"])
                resolved = (workspace / data["target"]).resolve()
                return {
                    "outcome": "ok",
                    "value": {
                        "path": str(resolved),
                        "content": content,
                        "truncated": len(resolved.read_bytes()) > control.MAX_READ_BYTES
                        if resolved.exists() else False,
                    },
                }
            if kind == "NAVIGATE_DIRECTORY":
                navigated = control.navigate_directory(data["target"])
                return {
                    "outcome": "ok",
                    "value": {
                        "actual_path": navigated,
                        "message": "Navigation succeeded",
                    },
                }
            return _error("adapter_error", "UnsupportedCase", f"unsupported kind: {kind}")
        except Exception as error:
            category = type(error).__name__
            if category == "WorkspaceViolationError":
                category = "OutsideWorkspace"
            elif category in {"FileNotFoundInWorkspace", "WorkspaceNotFoundError"}:
                category = "MissingTarget"
            elif category == "NotAFileError":
                category = "TypeMismatch"
            elif category == "NoActiveWorkspaceError":
                category = "NoWorkspace"
            elif category in {"PermissionError", "OperationError"}:
                category = "PermissionDenied"
            else:
                category = "ExecutionFailure"
            return _error(category.lower(), type(error).__name__, str(error))

    def rust_request(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        data = _expand_fixture_paths(case["input"], workspace)
        request = {"operation": case["kind"], **data}
        return {
            "component": case["component"],
            "kind": case["kind"].lower(),
            "input": request,
            "workspace": str(workspace),
        }


class DirectoryControlWriteUpdateAdapter(ComponentAdapter):
    def prepare(self, case: Mapping[str, Any], workspace: Path) -> None:
        for child in workspace.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        setup = case.get("setup", {})
        for directory in setup.get("directories", []):
            _safe_fixture_path(workspace, directory).mkdir(parents=True, exist_ok=True)
        for relative_path, contents in setup.get("files", {}).items():
            path = _safe_fixture_path(workspace, relative_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")

    def run_python(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        from directory_control import DirectoryControl

        control = DirectoryControl()
        control.set_directory(str(workspace))
        data = _expand_fixture_paths(case["input"], workspace)
        kind = case["kind"]
        try:
            if kind == "WRITE_FILE":
                written = control.write_file(data["target"], data.get("content", ""))
                return {
                    "outcome": "ok",
                    "value": {
                        "actual_path": str(written),
                        "message": "File written",
                        "content": written.read_text(encoding="utf-8"),
                    },
                }
            if kind == "UPDATE_FILE":
                updated = control.update_file(data["target"], data.get("content", ""))
                return {
                    "outcome": "ok",
                    "value": {
                        "actual_path": str(updated),
                        "message": "File updated",
                        "content": updated.read_text(encoding="utf-8"),
                    },
                }
            return _error("adapter_error", "UnsupportedCase", f"unsupported kind: {kind}")
        except Exception as error:
            category = type(error).__name__
            if category == "WorkspaceViolationError":
                category = "outsideworkspace"
            elif category == "FileNotFoundInWorkspace":
                category = "missingtarget"
            elif category == "NotAFileError":
                category = "typemismatch"
            elif category in {"PermissionError", "OperationError"}:
                category = "executionfailure"
            else:
                category = "executionfailure"
            return _error(category, type(error).__name__, str(error))

    def rust_request(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        data = _expand_fixture_paths(case["input"], workspace)
        request = {"operation": case["kind"], **data}
        return {
            "component": "directory_control_write_update",
            "kind": case["kind"].lower(),
            "input": request,
            "workspace": str(workspace),
        }


class DirectoryControlMoveMutationAdapter(ComponentAdapter):
    def prepare(self, case: Mapping[str, Any], workspace: Path) -> None:
        for child in workspace.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        setup = case.get("setup", {})
        for directory in setup.get("directories", []):
            _safe_fixture_path(workspace, directory).mkdir(parents=True, exist_ok=True)
        for relative_path, contents in setup.get("files", {}).items():
            path = _safe_fixture_path(workspace, relative_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")

    def run_python(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        from directory_control import DirectoryControl

        control = DirectoryControl()
        control.set_directory(str(workspace))
        data = _expand_fixture_paths(case["input"], workspace)
        kind = case["kind"]
        try:
            if kind == "RENAME":
                result = control.rename(data["source"], data["destination"])
                return {"outcome": "ok", "value": {"actual_path": str(result), "message": "Renamed"}}
            if kind == "MOVE":
                result = control.move(data["source"], data["destination"])
                return {"outcome": "ok", "value": {"actual_path": str(result), "message": "Moved"}}
            if kind == "COPY":
                result = control.copy(data["source"], data["destination"])
                return {"outcome": "ok", "value": {"actual_path": str(result), "message": "Copied"}}
            return _error("adapter_error", "UnsupportedCase", f"unsupported kind: {kind}")
        except Exception as error:
            category = type(error).__name__
            if category == "WorkspaceViolationError":
                category = "outsideworkspace"
            elif category == "FileNotFoundInWorkspace":
                category = "missingtarget"
            elif category == "OperationError" and "already exists" in str(error).lower():
                category = "destinationcollision"
            elif category == "OperationError" and "target already exists" in str(error).lower():
                category = "destinationcollision"
            elif category in {"OperationError", "VerificationError"}:
                category = "executionfailure"
            else:
                category = "executionfailure"
            return _error(category, type(error).__name__, str(error))

    def rust_request(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        data = _expand_fixture_paths(case["input"], workspace)
        request = {"operation": case["kind"], **data}
        return {
            "component": "directory_control_move_mutations",
            "kind": case["kind"].lower(),
            "input": request,
            "workspace": str(workspace),
        }


class DirectoryControlCreateAdapter(ComponentAdapter):
    def prepare(self, case: Mapping[str, Any], workspace: Path) -> None:
        for child in workspace.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        setup = case.get("setup", {})
        for directory in setup.get("directories", []):
            _safe_fixture_path(workspace, directory).mkdir(parents=True, exist_ok=True)
        for relative_path, contents in setup.get("files", {}).items():
            path = _safe_fixture_path(workspace, relative_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")

    def run_python(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        from directory_control import DirectoryControl

        control = DirectoryControl()
        control.set_directory(str(workspace))
        data = _expand_fixture_paths(case["input"], workspace)
        kind = case["kind"]
        try:
            if kind == "CREATE_DIRECTORY":
                created = control.create_directory(data["target"])
                return {
                    "outcome": "ok",
                    "value": {
                        "actual_path": str(created),
                        "message": "Directory created",
                    },
                }
            if kind == "CREATE_FILE":
                created = control.create_file(data["target"], data.get("content", ""))
                return {
                    "outcome": "ok",
                    "value": {
                        "actual_path": str(created),
                        "message": "File created",
                    },
                }
            return _error("adapter_error", "UnsupportedCase", f"unsupported kind: {kind}")
        except Exception as error:
            category = type(error).__name__
            if category == "WorkspaceViolationError":
                category = "outsideworkspace"
            elif category == "OperationError" and "already exists" in str(error).lower():
                category = "destinationcollision"
            elif category in {"OperationError", "VerificationError"}:
                category = "executionfailure"
            elif category in {"PermissionError", "WorkspaceNotFoundError"}:
                category = "permissiondenied"
            elif category == "NoActiveWorkspaceError":
                category = "noworkspace"
            else:
                category = "executionfailure"
            return _error(category, type(error).__name__, str(error))

    def rust_request(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        data = _expand_fixture_paths(case["input"], workspace)
        request = {"operation": case["kind"], **data}
        return {
            "component": "directory_control_create",
            "kind": case["kind"].lower(),
            "input": request,
            "workspace": str(workspace),
        }


class TargetResolverAdapter(ComponentAdapter):
    def prepare(self, case: Mapping[str, Any], workspace: Path) -> None:
        setup = case.get("setup", {})
        for directory in setup.get("directories", []):
            _safe_fixture_path(workspace, directory).mkdir(parents=True, exist_ok=True)
        for relative_path, contents in setup.get("files", {}).items():
            path = _safe_fixture_path(workspace, relative_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")

        sandbox = workspace.parent
        for directory in setup.get("sandbox_directories", []):
            _safe_fixture_path(sandbox, directory).mkdir(parents=True, exist_ok=True)
        for relative_path, contents in setup.get("sandbox_files", {}).items():
            path = _safe_fixture_path(sandbox, relative_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")

        outside = sandbox / "outside"
        for directory in setup.get("outside_directories", []):
            _safe_fixture_path(outside, directory).mkdir(parents=True, exist_ok=True)
        for relative_path, contents in setup.get("outside_files", {}).items():
            path = _safe_fixture_path(outside, relative_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")

    def run_python(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        from target_resolver import TargetResolver, looks_absolute, normalize_target_string

        source = case.get("workspace_source", "static")
        if source == "none":
            workspace_source = None
        elif source == "callable":
            workspace_source = lambda: str(workspace)
        elif source == "static":
            workspace_source = str(workspace)
        else:
            return _error("invalid_fixture", "WorkspaceSource", f"unknown source: {source}")

        data = _expand_fixture_paths(case["input"], workspace)
        try:
            if case["kind"] == "path_helpers":
                path = data["path"]
                return {
                    "outcome": "ok",
                    "value": {
                        "looks_absolute": looks_absolute(path),
                        "normalized": normalize_target_string(path),
                    },
                }

            from target_resolution_models import TargetReference

            reference = TargetReference(**data)
            scopes = {
                item["name"]: _expand_fixture_paths(item["path"], workspace)
                for item in case.get("scopes", [])
            }
            resolver = TargetResolver(
                workspace_source=workspace_source,
                scope_registry=scopes,
                max_search_depth=case.get("max_search_depth", 3),
            )
            result = resolver.resolve(reference)
            return {"outcome": "ok", "value": result.to_dict()}
        except (TypeError, ValueError) as error:
            return _error("invalid_input", type(error).__name__, str(error))
        except Exception as error:
            return _error("adapter_error", type(error).__name__, str(error))

    def rust_request(self, case: Mapping[str, Any], workspace: Path) -> Dict[str, Any]:
        return {
            "component": case["component"],
            "kind": case["kind"],
            "input": _expand_fixture_paths(case["input"], workspace),
            "workspace": str(workspace),
            "workspace_source": case.get("workspace_source", "static"),
            "scopes": [
                {
                    "name": item["name"],
                    "path": _expand_fixture_paths(item["path"], workspace),
                }
                for item in case.get("scopes", [])
            ],
            "max_search_depth": case.get("max_search_depth", 3),
        }


ADAPTERS: Dict[str, ComponentAdapter] = {
    "target_resolution_models": TargetResolutionModelsAdapter(),
    "ppb_quips_contracts": PpbQuipsContractsAdapter(),
    "target_resolver": TargetResolverAdapter(),
    "directory_control_read_only": DirectoryControlReadOnlyAdapter(),
    "directory_control_create": DirectoryControlCreateAdapter(),
    "directory_control_write_update": DirectoryControlWriteUpdateAdapter(),
    "directory_control_move_mutations": DirectoryControlMoveMutationAdapter(),
}


def register_adapter(component: str, adapter: ComponentAdapter) -> None:
    """Register a component adapter without changing fixture execution."""
    if not component or component in ADAPTERS:
        raise ValueError(f"component adapter already registered or invalid: {component!r}")
    ADAPTERS[component] = adapter


def _error(category: str, error_type: str, message: str) -> Dict[str, Any]:
    return {
        "outcome": "error",
        "error": {
            "category": category,
            "type": error_type,
            "message": message,
        },
    }


def _expand_fixture_paths(value: Any, workspace: Path) -> Any:
    sandbox = workspace.parent
    replacements = {
        "${WORKSPACE}": str(workspace),
        "${WORKSPACE_FORWARD}": str(workspace).replace("\\", "/"),
        "${WORKSPACE_WINDOWS}": str(workspace).replace("/", "\\"),
        "${SANDBOX}": str(sandbox),
        "${OUTSIDE}": str(sandbox / "outside"),
    }
    if isinstance(value, str):
        for token, path in replacements.items():
            value = value.replace(token, path)
        return value
    if isinstance(value, list):
        return [_expand_fixture_paths(item, workspace) for item in value]
    if isinstance(value, dict):
        return {
            key: _expand_fixture_paths(item, workspace)
            for key, item in value.items()
        }
    return value


def _safe_fixture_path(root: Path, relative_path: str) -> Path:
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise RuntimeError(f"fixture path escapes its isolated root: {relative_path}") from error
    return candidate


def semantic_output(output: Any) -> Dict[str, Any]:
    """Project adapter output onto behavior; keep successful values exact."""
    if not isinstance(output, Mapping):
        return {"outcome": "invalid_adapter_output", "value": output}
    outcome = output.get("outcome")
    if outcome == "ok" and "value" in output:
        value = output["value"]
        if (
            isinstance(value, Mapping)
            and isinstance(value.get("modified"), str)
        ):
            value = dict(value)
            value["modified"] = value["modified"][:19]
        return {"outcome": "ok", "value": value}
    if outcome == "error":
        error = output.get("error")
        if isinstance(error, Mapping) and isinstance(error.get("category"), str):
            return {"outcome": "error", "error": {"category": error["category"]}}
    return {"outcome": "invalid_adapter_output", "value": dict(output)}


def outputs_match(python_output: Any, rust_output: Any) -> bool:
    """Compare exact success structures or shared error categories."""
    python_semantic = semantic_output(python_output)
    rust_semantic = semantic_output(rust_output)
    if (
        python_semantic["outcome"] == "invalid_adapter_output"
        or rust_semantic["outcome"] == "invalid_adapter_output"
    ):
        return False
    return python_semantic == rust_semantic


def _matches_expected(actual: Any, expected: Any) -> bool:
    """Expected fixture values may assert a recursive subset of an output."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _matches_expected(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            _matches_expected(actual_item, expected_item)
            for actual_item, expected_item in zip(actual, expected)
        )
    return actual == expected


def _cargo_executable() -> str:
    configured = os.environ.get("CARGO")
    if configured:
        return configured
    on_path = shutil.which("cargo")
    if on_path:
        return on_path
    fallback = Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
    if fallback.is_file():
        return str(fallback)
    raise RuntimeError("Cargo was not found on PATH or in ~/.cargo/bin")


def _load_fixture(path: Path) -> Sequence[Mapping[str, Any]]:
    try:
        fixture = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"could not load fixture {path}: {error}") from error
    if not isinstance(fixture, dict) or fixture.get("version") != 1:
        raise RuntimeError(f"unsupported parity fixture format: {path}")
    cases = fixture.get("cases")
    if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
        raise RuntimeError(f"parity fixture cases must be an array of objects: {path}")
    component = fixture.get("component")
    if isinstance(component, str):
        cases = [dict(case, component=case.get("component", component)) for case in cases]
    return cases


def _run_rust(cases: Sequence[Mapping[str, Any]], requests: Sequence[Mapping[str, Any]]) -> list:
    command = [
        _cargo_executable(),
        "run",
        "--quiet",
        "--manifest-path",
        str(ROOT / "Cargo.toml"),
        "--example",
        "parity_adapter",
    ]
    payload = "".join(json.dumps(request, ensure_ascii=False) + "\n" for request in requests)
    try:
        process = subprocess.run(
            command,
            cwd=ROOT,
            input=payload,
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
            timeout=180,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"could not execute Rust parity adapter: {error}") from error
    if process.returncode:
        raise RuntimeError(
            f"Rust parity adapter exited {process.returncode}:\n{process.stderr.strip()}"
        )
    try:
        outputs = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Rust adapter emitted invalid JSON: {error}\n{process.stdout}") from error
    if len(outputs) != len(cases):
        raise RuntimeError(
            f"Rust adapter returned {len(outputs)} outputs for {len(cases)} cases"
        )
    if not all(isinstance(output, dict) for output in outputs):
        raise RuntimeError("Rust adapter output must be a JSON object for every case")
    return outputs


def run_fixture(path: Path, selected_component: Optional[str] = None) -> int:
    cases = [dict(case) for case in _load_fixture(path)]
    if selected_component:
        cases = [case for case in cases if case.get("component") == selected_component]
    if not cases:
        raise RuntimeError(f"fixture has no cases for component {selected_component!r}")
    for case in cases:
        if case.get("component") == "target_resolver":
            case.setdefault("kind", "resolve")

    python_outputs = []
    rust_requests = []
    expected_outputs = []
    with ExitStack() as stack:
        for case in cases:
            case_id = case.get("id", "<missing-id>")
            component = case.get("component")
            if not isinstance(component, str):
                raise RuntimeError(f"{case_id}: fixture requires a string component")
            adapter = ADAPTERS.get(component)
            if adapter is None:
                raise RuntimeError(f"{case_id}: no adapter registered for {component!r}")
            sandbox = Path(
                stack.enter_context(tempfile.TemporaryDirectory(prefix="jarwis-parity-"))
            )
            workspace = sandbox / "workspace"
            workspace.mkdir()
            kind = case.get("kind")
            data = case.get("input")
            if not isinstance(kind, str) or not isinstance(data, dict):
                raise RuntimeError(f"{case_id}: fixture requires string kind and object input")
            try:
                adapter.prepare(case, workspace)
                python_output = adapter.run_python(case, workspace)
                if component in {
                    "directory_control_create",
                    "directory_control_write_update",
                    "directory_control_move_mutations",
                }:
                    adapter.prepare(case, workspace)
                rust_request = adapter.rust_request(case, workspace)
            except Exception as error:
                raise RuntimeError(f"{case_id}: adapter failed: {error}") from error
            if not isinstance(python_output, dict):
                raise RuntimeError(f"{case_id}: Python adapter output must be an object")
            python_outputs.append(python_output)
            rust_requests.append(rust_request)
            expected_outputs.append(
                _expand_fixture_paths(case.get("expected"), workspace)
            )
        rust_outputs = _run_rust(cases, rust_requests)

    failures = 0
    for case, python_output, rust_output, expected in zip(
        cases, python_outputs, rust_outputs, expected_outputs
    ):
        case_id = case.get("id", "<missing-id>")
        expected_failures = []
        if expected is not None:
            if not _matches_expected(python_output, expected):
                expected_failures.append("Python output did not match fixture expectation")
            if not _matches_expected(rust_output, expected):
                expected_failures.append("Rust output did not match fixture expectation")

        if outputs_match(python_output, rust_output) and not expected_failures:
            print(f"PASS {case_id}")
            continue

        failures += 1
        print(f"FAIL {case_id}")
        if not outputs_match(python_output, rust_output):
            print("  semantic mismatch:")
            print("    Python: " + json.dumps(semantic_output(python_output), ensure_ascii=False))
            print("    Rust:   " + json.dumps(semantic_output(rust_output), ensure_ascii=False))
        for failure in expected_failures:
            print(f"  {failure}")
        print("  Python detail: " + json.dumps(python_output, ensure_ascii=False))
        print("  Rust detail:   " + json.dumps(rust_output, ensure_ascii=False))

    print(f"Parity summary: {len(cases) - failures} passed, {failures} mismatched")
    return 1 if failures else 0


def run_self_test() -> int:
    left = {"outcome": "ok", "value": {"target_type": "FILE"}}
    right = {"outcome": "ok", "value": {"target_type": "DIRECTORY"}}
    if outputs_match(left, right):
        print("FAIL self-test: intentionally different outputs compared equal")
        return 1
    print("PASS self-test: intentionally different outputs are reported as a mismatch")
    return 0


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--component", help="run only this fixture component")
    parser.add_argument("--self-test", action="store_true", help="verify mismatch detection")
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    try:
        return run_fixture(args.fixture, args.component)
    except RuntimeError as error:
        print(f"parity harness error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
