"""End-to-end CLI transcript with the real main loop and stubbed Ollama."""

import builtins
import shutil
import subprocess
from pathlib import Path

import Jarwis as Ag
import brains.brain as brain
import brains.local_brain as local_brain


def test_main_cli_transcript_orders_quips_anvil_and_local_generation(
    tmp_path, monkeypatch, capsys, provider_call_guard,
):
    repository_root = Path(Ag.__file__).resolve().parent
    shutil.copytree(repository_root / "configuration", tmp_path / "configuration")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    directory_control = Ag.DirectoryControl()
    directory_control.set_directory(str(workspace))

    transcript = iter([
        "create a file called delete.txt and write: delete the old logs",
        "What is 2 plus 2?",
        "Explain gravity.",
        "What are your capabilities?",
        "exit",
        "no",
    ])
    current_turn = [None]
    events = []
    process_turn_counts = {}
    ollama_calls = []

    def read_input(_prompt=""):
        current_turn[0] = next(transcript)
        return current_turn[0]

    def stub_ollama(args, **kwargs):
        ollama_calls.append(args)
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout="Stubbed local answer.", stderr="",
        )

    original_analyze = Ag.analyze_request

    def track_quips(user_input, *args, **kwargs):
        events.append(("QUIPS", user_input))
        return original_analyze(user_input, *args, **kwargs)

    original_plan = Ag.ExecutiveLayer.analyze_action_plan

    def track_anvil(engine, quips_result):
        events.append(("ANVIL", quips_result.original_text))
        return original_plan(engine, quips_result)

    original_process_turn = Ag.CognitiveEngine.process_turn

    def track_process_turn(engine, user_input, memory_snapshot, intent_analysis=None):
        process_turn_counts[user_input] = process_turn_counts.get(user_input, 0) + 1
        events.append(("COGNITIVE", user_input))
        return original_process_turn(
            engine, user_input, memory_snapshot, intent_analysis=intent_analysis,
        )

    original_jarwis_local = Ag.ask_local
    original_brain_local = brain.ask_local

    def track_generation(query, prompt, *args, **kwargs):
        events.append(("GENERATION", query))
        return prompt(*args, **kwargs)

    def track_jarwis_local(*args, **kwargs):
        return track_generation(current_turn[0], original_jarwis_local, *args, **kwargs)

    def track_brain_local(*args, **kwargs):
        return track_generation(current_turn[0], original_brain_local, *args, **kwargs)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtins, "input", read_input)
    monkeypatch.setattr(Ag, "DirectoryControl", lambda: directory_control)
    monkeypatch.setattr(Ag, "load_brain_mode", lambda: "local")
    monkeypatch.setattr(Ag, "log_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(Ag, "analyze_request", track_quips)
    monkeypatch.setattr(Ag.ExecutiveLayer, "analyze_action_plan", track_anvil)
    monkeypatch.setattr(Ag.CognitiveEngine, "process_turn", track_process_turn)
    monkeypatch.setattr(Ag, "ask_local", track_jarwis_local)
    monkeypatch.setattr(brain, "ask_local", track_brain_local)
    monkeypatch.setattr(local_brain.subprocess, "run", stub_ollama)

    Ag.main()
    output = capsys.readouterr().out

    assert (workspace / "delete.txt").read_text(encoding="utf-8") == "delete the old logs"
    assert "File created: delete.txt" in output
    assert process_turn_counts == {
        "What is 2 plus 2?": 1,
        "Explain gravity.": 1,
    }
    assert len(ollama_calls) == 2
    assert provider_call_guard["ask_cloud_direct"] == 0
    for query in ("What is 2 plus 2?", "Explain gravity."):
        query_events = [event for event in events if event[1] == query]
        names = [event[0] for event in query_events]
        assert names.index("QUIPS") < names.index("ANVIL")
        assert names.index("ANVIL") < names.index("COGNITIVE")
        assert names.index("COGNITIVE") < names.index("GENERATION")
