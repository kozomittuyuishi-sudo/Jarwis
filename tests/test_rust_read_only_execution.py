import os
from pathlib import Path

import pytest

import Jarwis as Ag
from directory_control import DirectoryControl
from rust_target_resolver_bridge import (
    RustDirectoryControl,
    RustDirectoryControlUnavailable,
)


def test_python_directory_control_remains_default(monkeypatch, tmp_path):
    monkeypatch.delenv("JARWIS_RUST_DIRECTORY_CONTROL", raising=False)
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    (tmp_path / "read.txt").write_text("python", encoding="utf-8")

    assert Ag._execute_rust_read_only(
        control,
        {"operation": "READ_FILE", "target": "read.txt"},
    ) is None
    assert control.read_file("read.txt") == "python"


def test_missing_rust_read_only_adapter_is_controlled(monkeypatch, tmp_path):
    missing = tmp_path / "missing-adapter.exe"
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(missing))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_CONTROL", "1")

    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    with pytest.raises(RustDirectoryControlUnavailable):
        Ag._execute_rust_read_only(
            control,
            {"operation": "READ_FILE", "target": "read.txt"},
        )


def test_opt_in_rust_read_and_list_match_python(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    adapter = root / "target" / "debug" / "examples" / "parity_adapter.exe"
    if not adapter.is_file():
        pytest.skip("Rust parity adapter executable is not built")
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(adapter))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_CONTROL", "1")

    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    (tmp_path / "nested").mkdir()
    (tmp_path / "read.txt").write_text("rust and python", encoding="utf-8")

    rust_read = RustDirectoryControl(control).execute({
        "operation": "READ_FILE",
        "target": "read.txt",
    })
    rust_list = RustDirectoryControl(control).execute({
        "operation": "LIST_DIRECTORY",
        "target": ".",
        "files_only": False,
        "dirs_only": False,
    })

    assert rust_read["content"] == control.read_file("read.txt")
    assert {entry["name"] for entry in rust_list["entries"]} == {
        "nested",
        "read.txt",
    }


def test_rust_navigation_and_inspection_preserve_separate_policies(
    monkeypatch, tmp_path
):
    root = Path(__file__).resolve().parents[1]
    adapter = root / "target" / "debug" / "examples" / "parity_adapter.exe"
    if not adapter.is_file():
        pytest.skip("Rust parity adapter executable is not built")
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(adapter))

    control = DirectoryControl()
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    control.set_directory(str(workspace))
    executor = RustDirectoryControl(control)

    outside_inspection = executor.execute({
        "operation": "INSPECT_TARGET",
        "target": str(outside),
    })
    assert outside_inspection["target_type"] == "directory"

    navigation = executor.execute({
        "operation": "NAVIGATE_DIRECTORY",
        "target": str(outside),
    })
    assert Path(navigation["actual_path"]).resolve() == outside.resolve()


def test_cli_directory_handler_uses_python_when_rust_switch_is_off(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("JARWIS_RUST_DIRECTORY_CONTROL", raising=False)
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    (tmp_path / "read.txt").write_text("cli python", encoding="utf-8")

    response = Ag._handle_directory_control(
        "read file read.txt",
        "dc_read_file",
        control,
    )
    assert "cli python" in response
