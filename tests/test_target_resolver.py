"""Pytest entry point for the standalone target-resolver regression suite."""

import tempfile


def test_target_resolver_regression_suite(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    from target_resolver_tests import run_all

    run_all()
