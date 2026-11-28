"""Opt-in Python bridge to the Rust target resolver.

This bridge is resolution-only. DirectoryControl remains the sole filesystem
executor and reapplies its workspace containment checks on every operation.
The bridge is disabled unless JARWIS_RUST_TARGET_RESOLVER is enabled.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, Optional

from target_resolution_models import ResolvedTarget, TargetReference
from target_resolver import TargetResolver


RUST_RESOLVER_ENV = "JARWIS_RUST_TARGET_RESOLVER"
RUST_DIRECTORY_CONTROL_ENV = "JARWIS_RUST_DIRECTORY_CONTROL"
RUST_DIRECTORY_MUTATIONS_ENV = "JARWIS_RUST_DIRECTORY_MUTATIONS"


class RustTargetResolverUnavailable(RuntimeError):
    pass


def rust_resolver_enabled() -> bool:
    return os.environ.get(RUST_RESOLVER_ENV, "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def rust_directory_control_enabled() -> bool:
    return os.environ.get(RUST_DIRECTORY_CONTROL_ENV, "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def rust_directory_mutations_enabled() -> bool:
    return os.environ.get(RUST_DIRECTORY_MUTATIONS_ENV, "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def find_rust_adapter() -> Optional[Path]:
    override = os.environ.get("JARWIS_RUST_PARITY_ADAPTER")
    if override:
        candidate = Path(override).expanduser()
        return candidate if candidate.is_file() else None

    root = Path(__file__).resolve().parent
    candidates = (
        root / "target" / "debug" / "examples" / "parity_adapter.exe",
        root / "target" / "debug" / "examples" / "parity_adapter",
        root / "target" / "release" / "examples" / "parity_adapter.exe",
        root / "target" / "release" / "examples" / "parity_adapter",
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


class RustTargetResolver:
    def __init__(
        self,
        workspace_source: object,
        scope_registry: Optional[Dict[str, str]] = None,
        max_search_depth: int = 3,
        adapter_path: Optional[Path] = None,
    ) -> None:
        self.workspace_source = workspace_source
        self.scope_registry = dict(scope_registry or {})
        self.max_search_depth = max_search_depth
        self.adapter_path = adapter_path or find_rust_adapter()
        if self.adapter_path is None:
            raise RustTargetResolverUnavailable(
                "Rust target resolver adapter is not built. "
                "Run `cargo build --example parity_adapter --locked`."
            )

    def resolve(self, reference: TargetReference) -> ResolvedTarget:
        workspace = self._get_active_directory()
        if workspace is None:
            workspace_source = "none"
        else:
            workspace_source = "static"

        request = {
            "component": "target_resolver",
            "kind": "resolve",
            "input": reference.to_dict(),
            "workspace": workspace or "",
            "workspace_source": workspace_source,
            "scopes": [
                {"name": name, "path": path}
                for name, path in self.scope_registry.items()
            ],
            "max_search_depth": self.max_search_depth,
        }

        try:
            completed = subprocess.run(
                [str(self.adapter_path)],
                input=json.dumps(request, ensure_ascii=False) + "\n",
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RustTargetResolverUnavailable(
                f"Rust target resolver adapter failed to execute: {error}"
            ) from error

        if completed.returncode != 0:
            raise RustTargetResolverUnavailable(
                f"Rust target resolver adapter exited {completed.returncode}: "
                f"{completed.stderr.strip()}"
            )

        try:
            envelope = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise RustTargetResolverUnavailable(
                f"Rust target resolver adapter returned invalid JSON: {error}"
            ) from error

        if envelope.get("outcome") != "ok":
            error = envelope.get("error") or {}
            raise RustTargetResolverUnavailable(
                f"Rust target resolver adapter error "
                f"({error.get('category', 'adapter_error')}): "
                f"{error.get('message', 'unknown adapter failure')}"
            )

        value = envelope["value"]
        return ResolvedTarget(
            original_target=value["original_target"],
            resolved_path=value.get("resolved_path"),
            target_type=value.get("target_type"),
            status=value["status"],
            method=value["method"],
            existence_state=value["existence_state"],
            candidates=value.get("candidates", []),
            error=value.get("error"),
            metadata=value.get("metadata", {}),
        )

    def _get_active_directory(self) -> Optional[str]:
        return getattr(self.workspace_source, "get_active_directory", lambda: None)()


def create_target_resolver(
    workspace_source: object,
    scope_registry: Optional[Dict[str, str]] = None,
) -> object:
    """Return the Rust resolver when explicitly enabled, otherwise Python."""
    if rust_resolver_enabled():
        return RustTargetResolver(
            workspace_source=workspace_source,
            scope_registry=scope_registry,
        )
    return TargetResolver(
        workspace_source=workspace_source,
        scope_registry=scope_registry,
    )


class RustDirectoryControlUnavailable(RuntimeError):
    pass


class RustDirectoryControl:
    def __init__(self, workspace_source: object, adapter_path: Optional[Path] = None) -> None:
        self.workspace_source = workspace_source
        self.adapter_path = adapter_path or find_rust_adapter()
        if self.adapter_path is None:
            raise RustDirectoryControlUnavailable(
                "Rust read-only Directory Control adapter is not built."
            )

    def execute(self, request: Dict[str, object]) -> Dict[str, object]:
        workspace = getattr(self.workspace_source, "get_active_directory", lambda: None)()
        payload = {
            "component": "directory_control_read_only",
            "kind": request["operation"].lower(),
            "input": request,
            "workspace": workspace,
        }
        try:
            completed = subprocess.run(
                [str(self.adapter_path)],
                input=json.dumps(payload, ensure_ascii=False) + "\n",
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RustDirectoryControlUnavailable(
                f"Rust read-only Directory Control failed: {error}"
            ) from error
        if completed.returncode != 0:
            raise RustDirectoryControlUnavailable(
                f"Rust read-only Directory Control exited {completed.returncode}: "
                f"{completed.stderr.strip()}"
            )
        try:
            envelope = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise RustDirectoryControlUnavailable(
                f"Rust read-only Directory Control returned invalid JSON: {error}"
            ) from error
        if envelope.get("outcome") != "ok":
            error = envelope.get("error") or {}
            category = error.get("category") or "EXECUTION_FAILURE"
            raise RustDirectoryControlUnavailable(
                f"Rust read-only Directory Control {category}: "
                f"{error}"
            )
        return envelope["value"]

    def execute_create(self, request: Dict[str, object]) -> Dict[str, object]:
        if not rust_directory_mutations_enabled():
            raise RustDirectoryControlUnavailable(
                "Rust create execution is not enabled."
            )
        workspace = getattr(self.workspace_source, "get_active_directory", lambda: None)()
        payload = {
            "component": "directory_control_create",
            "kind": request["operation"].lower(),
            "input": request,
            "workspace": workspace,
        }
        try:
            completed = subprocess.run(
                [str(self.adapter_path)],
                input=json.dumps(payload, ensure_ascii=False) + "\n",
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RustDirectoryControlUnavailable(
                f"Rust create execution failed: {error}"
            ) from error
        if completed.returncode != 0:
            raise RustDirectoryControlUnavailable(
                f"Rust create execution exited {completed.returncode}: "
                f"{completed.stderr.strip()}"
            )
        try:
            envelope = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise RustDirectoryControlUnavailable(
                f"Rust create execution returned invalid JSON: {error}"
            ) from error
        if envelope.get("outcome") != "ok":
            error = envelope.get("error") or {}
            category = error.get("category") or "EXECUTION_FAILURE"
            raise RustDirectoryControlUnavailable(
                f"Rust create execution {category}: {error}"
            )
        return envelope["value"]
