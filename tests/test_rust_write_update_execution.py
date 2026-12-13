from pathlib import Path

import pytest
import Jarwis as Ag

from directory_control import DirectoryControl
from rust_target_resolver_bridge import (
    RustDirectoryControl,
    RustDirectoryControlUnavailable,
)
import subprocess
import rust_target_resolver_bridge as bridge
from types import SimpleNamespace


def test_python_write_and_update_remain_default(monkeypatch, tmp_path):
    monkeypatch.delenv("JARWIS_RUST_DIRECTORY_MUTATIONS", raising=False)
    control = DirectoryControl()
    control.set_directory(str(tmp_path))

    written = control.write_file("deep/new.txt", "hello")
    assert written.read_text(encoding="utf-8") == "hello"
    updated = control.update_file("deep/new.txt", "updated")
    assert updated.read_text(encoding="utf-8") == "updated"


def test_rust_write_create_overwrite_empty_unicode(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    adapter = root / "target" / "debug" / "examples" / "parity_adapter.exe"
    if not adapter.is_file():
        pytest.skip("Rust parity adapter executable is not built")
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(adapter))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")

    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    executor = RustDirectoryControl(control)

    new_file = executor.execute_write_update({
        "operation": "WRITE_FILE",
        "target": "deep/new.txt",
        "content": "héllo 🚀",
    })
    assert (tmp_path / "deep" / "new.txt").read_text(encoding="utf-8") == "héllo 🚀"

    empty = executor.execute_write_update({
        "operation": "WRITE_FILE",
        "target": "deep/new.txt",
        "content": "",
    })
    assert (tmp_path / "deep" / "new.txt").read_text(encoding="utf-8") == ""
    assert Path(new_file["actual_path"]).is_file()
    assert Path(empty["actual_path"]).is_file()


def test_rust_update_requires_existing_regular_file(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    adapter = root / "target" / "debug" / "examples" / "parity_adapter.exe"
    if not adapter.is_file():
        pytest.skip("Rust parity adapter executable is not built")
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(adapter))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")

    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    executor = RustDirectoryControl(control)

    (tmp_path / "existing.txt").write_text("old", encoding="utf-8")
    result = executor.execute_write_update({
        "operation": "UPDATE_FILE",
        "target": "existing.txt",
        "content": "new",
    })
    assert (tmp_path / "existing.txt").read_text(encoding="utf-8") == "new"
    assert result["message"] == "File updated"

    with pytest.raises(RustDirectoryControlUnavailable, match="missingtarget"):
        executor.execute_write_update({
            "operation": "UPDATE_FILE",
            "target": "missing.txt",
            "content": "bad",
        })

    (tmp_path / "folder").mkdir()
    with pytest.raises(RustDirectoryControlUnavailable, match="typemismatch"):
        executor.execute_write_update({
            "operation": "UPDATE_FILE",
            "target": "folder",
            "content": "bad",
        })


def test_rust_write_outside_is_rejected(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    adapter = root / "target" / "debug" / "examples" / "parity_adapter.exe"
    if not adapter.is_file():
        pytest.skip("Rust parity adapter executable is not built")
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(adapter))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")

    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    control = DirectoryControl()
    control.set_directory(str(workspace))

    with pytest.raises(RustDirectoryControlUnavailable, match="outsideworkspace"):
        RustDirectoryControl(control).execute_write_update({
            "operation": "WRITE_FILE",
            "target": str(outside / "bad.txt"),
            "content": "bad",
        })
    assert not (outside / "bad.txt").exists()


def test_anvil_rejection_prevents_rust_write_dispatch(monkeypatch, tmp_path):
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")
    def must_not_execute(*_args, **_kwargs):
        raise AssertionError("Rust write dispatch occurred before ANVIL rejection")
    monkeypatch.setattr(Ag, "_execute_rust_write_update_mutation", must_not_execute)
    from cognition.executive_layer import ExecutiveLayer
    plan = ExecutiveLayer().analyze_action_plan(
        SimpleNamespace(original_text="Write", requests=[])
    )
    assert not plan.valid
    assert not (tmp_path / "new").exists()


def test_malformed_write_adapter_output_is_controlled(monkeypatch, tmp_path):
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    adapter = tmp_path / "adapter.exe"
    adapter.write_text("placeholder", encoding="utf-8")
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")

    def malformed_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="not-json",
            stderr="",
        )

    monkeypatch.setattr(bridge.subprocess, "run", malformed_run)
    with pytest.raises(RustDirectoryControlUnavailable, match="invalid JSON"):
        RustDirectoryControl(control, adapter_path=adapter).execute_write_update({
            "operation": "WRITE_FILE",
            "target": "new.txt",
            "content": "test",
        })
