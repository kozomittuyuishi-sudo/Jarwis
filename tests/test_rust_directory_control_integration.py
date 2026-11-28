import os
import subprocess
from pathlib import Path

import pytest

import Jarwis as Ag
from cognition.executive_layer import ExecutiveLayer
from directory_control import (
    DirectoryControl,
    WorkspaceViolationError,
)
from memory.working_memory import WorkingMemory
from rust_target_resolver_bridge import (
    RustTargetResolver,
    RustTargetResolverUnavailable,
)
from target_resolution_models import (
    ActionHint,
    ResolutionMode,
    ResolutionStatus,
    TargetReference,
)
from preprocessor_brain import PreprocessorBrain
from quips import analyze_request


@pytest.fixture(scope="module")
def rust_adapter():
    root = Path(__file__).resolve().parents[1]
    adapter = root / "target" / "debug" / "examples" / "parity_adapter.exe"
    if os.name != "nt":
        adapter = root / "target" / "debug" / "examples" / "parity_adapter"
    build = subprocess.run(
        ["cargo", "build", "--locked", "--example", "parity_adapter"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if build.returncode != 0:
        pytest.skip(f"Rust adapter could not be built: {build.stderr}")
    if not adapter.is_file():
        pytest.skip("Rust adapter executable was not produced")
    os.environ["JARWIS_RUST_TARGET_RESOLVER"] = "1"
    os.environ["JARWIS_RUST_PARITY_ADAPTER"] = str(adapter)
    yield adapter
    os.environ.pop("JARWIS_RUST_TARGET_RESOLVER", None)
    os.environ.pop("JARWIS_RUST_PARITY_ADAPTER", None)


def test_rust_resolver_feeds_directory_control_without_executor_role(
    tmp_path, rust_adapter
):
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    (tmp_path / "read.txt").write_text("read me", encoding="utf-8")

    resolver = RustTargetResolver(control)
    resolved = resolver.resolve(
        TargetReference(
            original_target="read.txt",
            resolution_mode=ResolutionMode.WORKSPACE_RELATIVE,
            action=ActionHint.READ,
        )
    )

    assert resolved.status == ResolutionStatus.RESOLVED
    assert Path(resolved.resolved_path).resolve() == (tmp_path / "read.txt").resolve()
    assert control.read_file(resolved.resolved_path) == "read me"


def test_rust_resolver_rejects_outside_target_before_directory_control(
    tmp_path, rust_adapter
):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside.txt"
    workspace.mkdir()
    outside.write_text("outside", encoding="utf-8")
    control = DirectoryControl()
    control.set_directory(str(workspace))

    resolver = RustTargetResolver(control)
    resolved = resolver.resolve(
        TargetReference(
            original_target=str(outside),
            resolution_mode=ResolutionMode.ABSOLUTE_PATH,
            action=ActionHint.READ,
        )
    )

    assert resolved.status == ResolutionStatus.OUTSIDE_SCOPE
    with pytest.raises(WorkspaceViolationError):
        control.read_file(resolved.resolved_path)


def test_rust_path_mutations_revalidate_and_verify(tmp_path, rust_adapter):
    control = DirectoryControl()
    control.set_directory(str(tmp_path))
    resolver = RustTargetResolver(control)

    folder = resolver.resolve(
        TargetReference(
            original_target="new folder",
            resolution_mode=ResolutionMode.WORKSPACE_RELATIVE,
            action=ActionHint.CREATE,
        )
    )
    created = control.create_directory(folder.resolved_path)
    assert created.is_dir()

    source = resolver.resolve(
        TargetReference(
            original_target="new folder/source.txt",
            resolution_mode=ResolutionMode.WORKSPACE_RELATIVE,
            action=ActionHint.CREATE,
        )
    )
    created_file = control.create_file(source.resolved_path, "initial")
    assert created_file.read_text(encoding="utf-8") == "initial"

    control.write_file(source.resolved_path, "updated")
    assert created_file.read_text(encoding="utf-8") == "updated"

    destination = resolver.resolve(
        TargetReference(
            original_target="new folder/copied.txt",
            resolution_mode=ResolutionMode.WORKSPACE_RELATIVE,
            action=ActionHint.CREATE,
        )
    )
    copied = control.copy(source.resolved_path, destination.resolved_path)
    assert copied.read_text(encoding="utf-8") == "updated"

    renamed = control.rename(copied, "new folder/renamed.txt")
    assert renamed.read_text(encoding="utf-8") == "updated"
    assert not copied.exists()


def test_rust_bridge_missing_adapter_fails_explicitly(monkeypatch, tmp_path):
    missing = tmp_path / "missing-adapter.exe"
    monkeypatch.setenv("JARWIS_RUST_PARITY_ADAPTER", str(missing))
    monkeypatch.setenv("JARWIS_RUST_TARGET_RESOLVER", "1")
    with pytest.raises(RustTargetResolverUnavailable):
        RustTargetResolver(DirectoryControl())


def test_opt_in_compound_filesystem_plan(tmp_path, rust_adapter):
    query = (
        "J, create a folder named Rust_Integration_Test inside the active workspace. "
        "Inside it, create a file named report.txt, write "
        "'Rust resolver integration' into the file, read it back."
    )
    control = Ag.DirectoryControl()
    control.set_directory(str(tmp_path))
    memory = WorkingMemory()
    preprocessor = PreprocessorBrain(directory_control=control)
    analysis = analyze_request(query, Ag.detect_intent)
    plan = ExecutiveLayer().analyze_action_plan(analysis)

    assert plan.valid
    response = Ag.process_input(
        query,
        {},
        {"active": [], "completed": []},
        analysis.requests[0].legacy_intent or Ag.detect_intent(query),
        directory_control=control,
        preprocessor_brain=preprocessor,
        quips_result=analysis,
        request_unit=analysis.requests[0],
        working_memory=memory,
        action_plan=plan,
    )

    folder = tmp_path / "Rust_Integration_Test"
    file_path = folder / "report.txt"
    assert folder.is_dir()
    assert file_path.is_file()
    assert file_path.read_text(encoding="utf-8") == "Rust resolver integration"
    assert "Rust resolver integration" in response
