import sys

from brains.brain import (
    ask_brain,
    get_brain_status,
    load_brain_mode
)

def main():
    print("=" * 50)
    print("AG Brain Test")
    print("=" * 50)

    print(f"Current Mode : {load_brain_mode()}")
    print(get_brain_status())
    print()

    try:
        reply = ask_brain("Say hello in one sentence.")
        print("Brain Response:")
        print(reply)
    except Exception as e:
        print("Brain Test Failed!")
        print(e)

    print("=" * 50)


if __name__ == "__main__":
    main()


def test_brain_smoke_script_uses_mocked_provider(monkeypatch, capsys):
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "load_brain_mode", lambda: "local")
    monkeypatch.setattr(module, "get_brain_status", lambda: "ready")
    monkeypatch.setattr(
        module,
        "ask_brain",
        lambda _prompt: "mocked response",
    )

    main()

    output = capsys.readouterr().out
    assert "Current Mode : local" in output
    assert "ready" in output
    assert "mocked response" in output