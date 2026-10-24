"""Provider-call guard shared by the test suite.

Tests may use the configured local Ollama backend, but cloud access is forbidden.
The environment is cleaned before application modules are imported.
"""

import os

for _name in tuple(os.environ):
    if _name == "JARWIS_ALLOW_OPENROUTER_FALLBACK" or _name.startswith("OPENROUTER"):
        os.environ.pop(_name, None)

import pytest

_PROVIDER_TOTALS = {"ask_local": 0, "ask_cloud_direct": 0, "ask_brain": 0}


@pytest.fixture(autouse=True)
def provider_call_guard(monkeypatch):
    from brains import brain

    calls = {"ask_local": 0, "ask_cloud_direct": 0, "ask_brain": 0}
    original_local = brain.ask_local
    original_brain = brain.ask_brain

    def counted_local(*args, **kwargs):
        calls["ask_local"] += 1
        return original_local(*args, **kwargs)

    def blocked_cloud(*args, **kwargs):
        calls["ask_cloud_direct"] += 1
        raise AssertionError("Cloud provider calls are disabled in tests")

    def counted_brain(*args, **kwargs):
        calls["ask_brain"] += 1
        return original_brain(*args, **kwargs)

    monkeypatch.setattr(brain, "ask_local", counted_local)
    monkeypatch.setattr(brain, "ask_cloud_direct", blocked_cloud)
    monkeypatch.setattr(brain, "ask_brain", counted_brain)

    # Jarwis imports these functions directly, so guard those bound entry points too.
    import Jarwis

    for name, replacement in (
        ("ask_local", counted_local),
        ("ask_cloud_direct", blocked_cloud),
        ("ask_brain", counted_brain),
    ):
        if hasattr(Jarwis, name):
            monkeypatch.setattr(Jarwis, name, replacement)

    yield calls
    assert calls["ask_cloud_direct"] == 0, "Tests must not attempt cloud calls"
    for name, count in calls.items():
        _PROVIDER_TOTALS[name] += count


def pytest_sessionfinish(session, exitstatus):
    summary = ", ".join(f"{name}={count}" for name, count in _PROVIDER_TOTALS.items())
    print(f"\nPROVIDER_CALL_COUNTS: {summary}")
