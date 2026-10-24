from types import SimpleNamespace

import brains.local_brain as local_brain


def main():
    print(local_brain.ask_local_brain("Say hello in 5 words."))


if __name__ == "__main__":
    main()


def test_local_brain_smoke_uses_mocked_ollama(monkeypatch):
    calls = []
    monkeypatch.setenv("JARWIS_OLLAMA_MODEL", "test-model")
    monkeypatch.setattr(
        local_brain.subprocess,
        "run",
        lambda *args, **kwargs: calls.append((args, kwargs)) or SimpleNamespace(
            returncode=0,
            stdout="mocked local response",
            stderr="",
        ),
    )

    assert local_brain.ask_local_brain("Say hello in 5 words.") == (
        "mocked local response"
    )
    assert calls[0][0][0] == ["ollama", "run", "test-model", "Say hello in 5 words."]