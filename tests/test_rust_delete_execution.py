import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import Jarwis as Ag
import rust_target_resolver_bridge as bridge
from cognition.executive_layer import ExecutiveLayer
from directory_control import DirectoryControl
from rust_target_resolver_bridge import (
    RustDirectoryControl,
    RustDirectoryControlUnavailable,
)


@pytest.fixture
def rust_delete_adapter(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    adapter = root / "target" / "debug" / "examples" / "parity_adapter.exe"
    if os.name != "nt":
        adapter = root / "target" / "debug" / "examples" / "parity_adapter"
    if not adapter.is_file():
        built = subprocess.run(
            ["cargo", "build", "--locked", "--example", "parity_adapter"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if built.returncode != 0:
            pytest.skip(f"Rust parity adapter could not be built: {built.stderr}")
    if not adapter.is_file():
        pytest.skip("Rust parity adapter executable is not built")
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(adapter))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_DELETE", "1")
    return adapter


def test_delete_file_and_empty_directory_confirmed(rust_delete_adapter, tmp_path):
    (tmp_path / "file.txt").write_text("delete", encoding="utf-8")
    (tmp_path / "empty").mkdir()
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    executor = RustDirectoryControl(control)

    file_result = executor.execute_delete({
        "operation": "DELETE",
        "target": "file.txt",
        "confirmed": True,
    })
    directory_result = executor.execute_delete({
        "operation": "DELETE",
        "target": "empty",
        "confirmed": True,
    })

    assert not (tmp_path / "file.txt").exists()
    assert not (tmp_path / "empty").exists()
    assert file_result["message"] == "Deleted"
    assert directory_result["message"] == "Deleted"


def test_delete_confirmation_absent_and_rejected(rust_delete_adapter, tmp_path):
    (tmp_path / "file.txt").write_text("keep", encoding="utf-8")
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    executor = RustDirectoryControl(control)

    with pytest.raises(RustDirectoryControlUnavailable, match="confirmationrequired"):
        executor.execute_delete({
            "operation": "DELETE",
            "target": "file.txt",
            "confirmed": False,
        })
    assert (tmp_path / "file.txt").read_text(encoding="utf-8") == "keep"





def test_delete_missing_repeated_and_nonempty_directory(rust_delete_adapter, tmp_path):
    (tmp_path / "nonempty").mkdir()
    (tmp_path / "nonempty" / "item.txt").write_text("keep", encoding="utf-8")
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    executor = RustDirectoryControl(control)

    with pytest.raises(RustDirectoryControlUnavailable, match="missingtarget"):
        executor.execute_delete({
            "operation": "DELETE",
            "target": "missing.txt",
            "confirmed": True,
        })
    with pytest.raises(RustDirectoryControlUnavailable, match="unsupportedoperation"):
        executor.execute_delete({
            "operation": "DELETE",
            "target": "nonempty",
            "confirmed": True,
        })
    assert (tmp_path / "nonempty" / "item.txt").exists()


def test_delete_rejects_workspace_and_filesystem_roots(rust_delete_adapter, tmp_path):
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    executor = RustDirectoryControl(control)

    with pytest.raises(RustDirectoryControlUnavailable, match="executionfailure"):
        executor.execute_delete({
            "operation": "DELETE",
            "target": str(tmp_path),
            "confirmed": True,
        })
    with pytest.raises(RustDirectoryControlUnavailable, match="executionfailure"):
        executor.execute_delete({
            "operation": "DELETE",
            "target": tmp_path.anchor,
            "confirmed": True,
        })
    assert tmp_path.exists()


def test_delete_outside_and_symlinks_are_rejected(rust_delete_adapter, tmp_path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "outside.txt").write_text("outside", encoding="utf-8")
    control = DirectoryControl()
    control.set_directory(str(workspace))
    executor = RustDirectoryControl(control)

    with pytest.raises(RustDirectoryControlUnavailable, match="outsideworkspace"):
        executor.execute_delete({
            "operation": "DELETE",
            "target": str(outside / "outside.txt"),
            "confirmed": True,
        })

    try:
        (workspace / "outside-link.txt").symlink_to(outside / "outside.txt")
    except OSError:
        pytest.skip("Windows symlink privileges unavailable")

    with pytest.raises(RustDirectoryControlUnavailable, match="executionfailure"):
        executor.execute_delete({
            "operation": "DELETE",
            "target": "outside-link.txt",
            "confirmed": True,
        })
    assert (outside / "outside.txt").exists()


def test_anvil_rejection_prevents_rust_delete_dispatch(monkeypatch, tmp_path):
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_DELETE", "1")
    control = DirectoryControl()
    control.set_directory(str(tmp_path))

    def must_not_execute(*_args, **_kwargs):
        raise AssertionError("Rust delete dispatch occurred before ANVIL rejection")

    monkeypatch.setattr(Ag, "_execute_rust_delete_mutation", must_not_execute)
    plan = ExecutiveLayer().analyze_action_plan(
        SimpleNamespace(original_text="Delete", requests=[]),
    )
    assert not plan.valid


def test_delete_confirmation_answers_are_explicit():
    assert Ag._delete_confirmation_decision("yes") is True
    assert Ag._delete_confirmation_decision("go ahead") is True
    assert Ag._delete_confirmation_decision("no") is False
    assert Ag._delete_confirmation_decision("cancel") is False
    assert Ag._delete_confirmation_decision("maybe") is None


def test_delete_is_disabled_without_separate_switch(monkeypatch, tmp_path):
    monkeypatch.delenv("JARWIS_RUST_DIRECTORY_DELETE", raising=False)
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    (tmp_path / "file.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(RustDirectoryControlUnavailable, match="not enabled"):
        RustDirectoryControl(control).execute_delete({
            "operation": "DELETE",
            "target": "file.txt",
            "confirmed": True,
        })
    assert (tmp_path / "file.txt").exists()


def test_delete_adapter_unavailable_is_controlled(monkeypatch, tmp_path):
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_DELETE", "1")
    missing = tmp_path / "missing-adapter.exe"
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(missing))
    control = DirectoryControl()
    control.set_directory(str(tmp_path))

    with pytest.raises(RustDirectoryControlUnavailable):
        RustDirectoryControl(control).execute_delete({
            "operation": "DELETE",
            "target": "file.txt",
            "confirmed": True,
        })


def test_malformed_delete_adapter_output_is_controlled(monkeypatch, tmp_path):
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_DELETE", "1")
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    adapter = tmp_path / "adapter.exe"
    adapter.write_text("placeholder", encoding="utf-8")

    def malformed_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="not-json",
            stderr="",
        )

    monkeypatch.setattr(bridge.subprocess, "run", malformed_run)
    with pytest.raises(RustDirectoryControlUnavailable, match="invalid JSON"):
        RustDirectoryControl(control, adapter_path=adapter).execute_delete({
            "operation": "DELETE",
            "target": "file.txt",
            "confirmed": True,
        })
