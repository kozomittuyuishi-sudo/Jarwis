from pathlib import Path

import pytest
import subprocess

import Jarwis as Ag
import rust_target_resolver_bridge as bridge
from quips import analyze_request
from directory_control import DirectoryControl
from rust_target_resolver_bridge import (
    RustDirectoryControl,
    RustDirectoryControlUnavailable,
)


def test_create_operations_remain_python_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("JARWIS_RUST_DIRECTORY_MUTATIONS", raising=False)
    control = DirectoryControl()
    control.set_directory(str(tmp_path))

    created_dir = control.create_directory("python-dir")
    created_file = control.create_file("python-dir/python.txt", "python")

    assert created_dir.is_dir()
    assert created_file.read_text(encoding="utf-8") == "python"


def test_rust_create_directory_and_file(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    adapter = root / "target" / "debug" / "examples" / "parity_adapter.exe"
    if not adapter.is_file():
        pytest.skip("Rust parity adapter executable is not built")
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(adapter))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")

    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    executor = RustDirectoryControl(control)

    created_dir = executor.execute_create({
        "operation": "CREATE_DIRECTORY",
        "target": "nested/created",
    })
    created_file = executor.execute_create({
        "operation": "CREATE_FILE",
        "target": "nested/report.txt",
        "content": "created",
    })

    assert (tmp_path / "nested" / "created").is_dir()
    assert (tmp_path / "nested" / "report.txt").read_text(encoding="utf-8") == "created"
    assert Path(created_dir["actual_path"]).resolve() == (
        tmp_path / "nested" / "created"
    ).resolve()
    assert Path(created_file["actual_path"]).resolve() == (
        tmp_path / "nested" / "report.txt"
    ).resolve()


def test_rust_create_existing_collisions_are_not_overwrites(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    adapter = root / "target" / "debug" / "examples" / "parity_adapter.exe"
    if not adapter.is_file():
        pytest.skip("Rust parity adapter executable is not built")
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(adapter))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")

    (tmp_path / "existing.txt").write_text("old", encoding="utf-8")
    (tmp_path / "existing-dir").mkdir()
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    executor = RustDirectoryControl(control)

    with pytest.raises(RustDirectoryControlUnavailable, match="destinationcollision"):
        executor.execute_create({
            "operation": "CREATE_FILE",
            "target": "existing.txt",
            "content": "new",
        })
    with pytest.raises(RustDirectoryControlUnavailable, match="destinationcollision"):
        executor.execute_create({
            "operation": "CREATE_DIRECTORY",
            "target": "existing-dir",
        })

    assert (tmp_path / "existing.txt").read_text(encoding="utf-8") == "old"
    assert (tmp_path / "existing-dir").is_dir()


def test_rust_create_outside_is_rejected(monkeypatch, tmp_path):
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
        RustDirectoryControl(control).execute_create({
            "operation": "CREATE_FILE",
            "target": str(outside / "bad.txt"),
            "content": "bad",
        })
    assert not (outside / "bad.txt").exists()


def test_rust_create_adapter_unavailable_is_controlled(monkeypatch, tmp_path):
    missing = tmp_path / "missing-adapter.exe"
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(missing))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")
    control = DirectoryControl()
    control.set_directory(str(tmp_path))

    with pytest.raises(RustDirectoryControlUnavailable):
        RustDirectoryControl(control).execute_create({
            "operation": "CREATE_DIRECTORY",
            "target": "created",
        })
    assert not (tmp_path / "created").exists()


def test_anvil_rejection_prevents_rust_create_dispatch(monkeypatch, tmp_path):
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")
    control = DirectoryControl()
    control.set_directory(str(tmp_path))

    def must_not_execute(*_args, **_kwargs):
        raise AssertionError("Rust create dispatch occurred before ANVIL rejection")

    monkeypatch.setattr(Ag, "_execute_rust_create_mutation", must_not_execute)
    analysis = analyze_request("Create a file.", Ag.detect_intent)
    from cognition.executive_layer import ExecutiveLayer

    plan = ExecutiveLayer().analyze_action_plan(analysis)
    response = Ag.process_input(
        "Create a file.",
        {},
        {"active": [], "completed": []},
        "unknown",
        directory_control=control,
        quips_result=analysis,
        request_unit=analysis.requests[0] if analysis.requests else None,
        working_memory=Ag.WorkingMemory() if hasattr(Ag, "WorkingMemory") else None,
        action_plan=plan,
    )
    assert "Jarwis:" in response


def test_malformed_rust_create_output_is_controlled(monkeypatch, tmp_path):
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
        RustDirectoryControl(control, adapter_path=adapter).execute_create({
            "operation": "CREATE_FILE",
            "target": "created.txt",
            "content": "test",
        })
