import subprocess
import sys
from pathlib import Path

from tools.parity_harness import outputs_match, semantic_output


ROOT = Path(__file__).resolve().parents[1]


def test_comparison_preserves_nulls_paths_and_statuses():
    base = {"outcome": "ok", "value": {"path": "C:\\work\\file.txt", "status": "RESOLVED"}}
    assert outputs_match(base, dict(base))
    assert not outputs_match(
        base,
        {"outcome": "ok", "value": {"path": "C:/work/file.txt", "status": "RESOLVED"}},
    )
    assert not outputs_match(
        {"outcome": "ok", "value": {"path": None}},
        {"outcome": "ok", "value": {}},
    )
    assert not outputs_match(
        base,
        {"outcome": "ok", "value": {"path": "C:\\work\\file.txt", "status": "NOT_FOUND"}},
    )


def test_error_category_is_semantic_and_runtime_details_are_reported():
    python_error = {
        "outcome": "error",
        "error": {"category": "invalid_input", "type": "TypeError", "message": "python detail"},
    }
    rust_error = {
        "outcome": "error",
        "error": {
            "category": "invalid_input",
            "type": "serde_json::Error",
            "message": "rust detail",
        },
    }
    assert outputs_match(python_error, rust_error)
    assert semantic_output(python_error) == {
        "outcome": "error",
        "error": {"category": "invalid_input"},
    }
    rust_validation_failure = {
        "outcome": "error",
        "error": {"category": "validation", "type": "ValidationError", "message": "different"},
    }
    assert not outputs_match(python_error, rust_validation_failure)
    assert not outputs_match({"unexpected": "shape"}, {"unexpected": "shape"})


def _run_harness(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "tools" / "parity_harness.py"), *args],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=240,
    )


def test_shared_target_resolution_fixtures_match():
    result = _run_harness()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Parity summary: 11 passed, 0 mismatched" in result.stdout


def test_python_target_type_values_match_rust_regression_fixture():
    fixture = str(ROOT / "tests" / "parity" / "fixtures" / "target_resolution_invalid_type.json")
    result = _run_harness("--fixture", fixture)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Parity summary: 11 passed, 0 mismatched" in result.stdout


def test_self_test_detects_an_intentionally_different_output():
    result = _run_harness("--self-test")
    assert result.returncode == 0
    assert "intentionally different outputs are reported as a mismatch" in result.stdout
