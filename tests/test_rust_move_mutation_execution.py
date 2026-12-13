from pathlib import Path

import pytest

from directory_control import DirectoryControl
from rust_target_resolver_bridge import (
    RustDirectoryControl,
    RustDirectoryControlUnavailable,
)
import subprocess
import rust_target_resolver_bridge as bridge
import Jarwis as Ag
from cognition.executive_layer import ExecutiveLayer
from quips import analyze_request


def rust_adapter():
    root = Path(__file__).resolve().parents[1]
    adapter = root / "target" / "debug" / "examples" / "parity_adapter.exe"
    return adapter if adapter.is_file() else None


def test_rust_rename_move_copy(monkeypatch, tmp_path):
    adapter = rust_adapter()
    if adapter is None:
        pytest.skip("Rust parity adapter executable is not built")
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(adapter))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")

    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    executor = RustDirectoryControl(control)

    (tmp_path / "old.txt").write_text("rename", encoding="utf-8")
    renamed = executor.execute_move_mutations({
        "operation": "RENAME",
        "source": "old.txt",
        "destination": "new.txt",
    })
    assert not (tmp_path / "old.txt").exists()
    assert (tmp_path / "new.txt").read_text(encoding="utf-8") == "rename"
    assert Path(renamed["actual_path"]) == tmp_path / "new.txt"

    (tmp_path / "archive").mkdir()
    moved = executor.execute_move_mutations({
        "operation": "MOVE",
        "source": "new.txt",
        "destination": "archive",
    })
    assert not (tmp_path / "new.txt").exists()
    assert (tmp_path / "archive" / "new.txt").read_text(encoding="utf-8") == "rename"
    assert Path(moved["actual_path"]) == tmp_path / "archive" / "new.txt"

    (tmp_path / "source").mkdir()
    (tmp_path / "source" / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "source" / "nested").mkdir()
    (tmp_path / "source" / "nested" / "b.txt").write_text("b", encoding="utf-8")
    copied = executor.execute_move_mutations({
        "operation": "COPY",
        "source": "source",
        "destination": "copy-result",
    })
    assert (tmp_path / "copy-result" / "a.txt").read_text(encoding="utf-8") == "a"
    assert (tmp_path / "copy-result" / "nested" / "b.txt").read_text(encoding="utf-8") == "b"
    assert Path(copied["actual_path"]) == tmp_path / "copy-result"


def test_rust_move_mutation_collisions_and_missing_source(monkeypatch, tmp_path):
    adapter = rust_adapter()
    if adapter is None:
        pytest.skip("Rust parity adapter executable is not built")
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(adapter))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    executor = RustDirectoryControl(control)

    (tmp_path / "old.txt").write_text("old", encoding="utf-8")
    (tmp_path / "existing.txt").write_text("existing", encoding="utf-8")
    with pytest.raises(RustDirectoryControlUnavailable, match="destinationcollision"):
        executor.execute_move_mutations({
            "operation": "RENAME",
            "source": "old.txt",
            "destination": "existing.txt",
        })
    assert (tmp_path / "old.txt").exists()
    assert (tmp_path / "existing.txt").read_text(encoding="utf-8") == "existing"

    with pytest.raises(RustDirectoryControlUnavailable, match="missingtarget"):
        executor.execute_move_mutations({
            "operation": "MOVE",
            "source": "missing.txt",
            "destination": "archive.txt",
        })

    with pytest.raises(RustDirectoryControlUnavailable, match="missingtarget"):
        executor.execute_move_mutations({
            "operation": "COPY",
            "source": "missing.txt",
            "destination": "copy.txt",
        })


def test_rust_copy_outside_and_descendant_rejected(monkeypatch, tmp_path):
    adapter = rust_adapter()
    if adapter is None:
        pytest.skip("Rust parity adapter executable is not built")
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(adapter))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (workspace / "source").mkdir()
    (workspace / "source" / "a.txt").write_text("a", encoding="utf-8")
    control = DirectoryControl()
    control.set_directory(str(workspace))
    executor = RustDirectoryControl(control)

    with pytest.raises(RustDirectoryControlUnavailable, match="outsideworkspace"):
        executor.execute_move_mutations({
            "operation": "COPY",
            "source": "source",
            "destination": str(outside / "copy"),
        })

    with pytest.raises(RustDirectoryControlUnavailable, match="executionfailure"):
        executor.execute_move_mutations({
            "operation": "COPY",
            "source": "source",
            "destination": "source/descendant",
        })


def test_anvil_rejection_prevents_rust_move_dispatch(monkeypatch, tmp_path):
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")
    control = DirectoryControl()
    control.set_directory(str(tmp_path))

    def must_not_execute(*_args, **_kwargs):
        raise AssertionError("Rust move dispatch occurred before ANVIL rejection")

    monkeypatch.setattr(Ag, "_execute_rust_move_mutation", must_not_execute)
    analysis = analyze_request("Move report.txt.", Ag.detect_intent)
    plan = ExecutiveLayer().analyze_action_plan(analysis)
    assert not plan.valid or not plan.steps


def test_malformed_move_adapter_output_is_controlled(monkeypatch, tmp_path):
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
        RustDirectoryControl(control, adapter_path=adapter).execute_move_mutations({
            "operation": "RENAME",
            "source": "old.txt",
            "destination": "new.txt",
        })


@pytest.mark.skipif(not hasattr(__import__("os"), "symlink"), reason="symlinks unavailable")
def test_rust_copy_preserves_symlink(monkeypatch, tmp_path):
    adapter = rust_adapter()
    if adapter is None:
        pytest.skip("Rust parity adapter executable is not built")
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(adapter))
    monkeypatch.setenv("JARWIS_RUST_DIRECTORY_MUTATIONS", "1")
    source = tmp_path / "source"
    source.mkdir()
    (source / "target.txt").write_text("target", encoding="utf-8")
    try:
        (source / "link.txt").symlink_to("target.txt")
    except OSError:
        pytest.skip("Windows symlink privileges unavailable")
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    result = RustDirectoryControl(control).execute_move_mutations({
        "operation": "COPY",
        "source": "source",
        "destination": "copied",
    })
    copied = tmp_path / "copied"
    assert (copied / "link.txt").is_symlink()
