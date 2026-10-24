import builtins
from unittest.mock import patch

import pytest

import Jarwis as Ag
import brains.brain as brain
import brains.local_brain as local_brain
from memory.working_memory import WorkingMemory


def _facts():
    return [
        {"subject": "Project Nebula", "attribute": "codename", "value": "Silver Fox",
         "aliases": ["experimental project"]},
        {"subject": "Project Atlas", "attribute": "programming language", "value": "Python"},
        {"subject": "Project Borealis", "attribute": "programming language", "value": "JavaScript"},
        {"subject": "Project Orion", "attribute": "programming language", "value": "Rust"},
    ]


def test_session_facts_preserve_subject_attribute_value_and_alias():
    memory = WorkingMemory()
    records = memory.remember_session_facts(_facts())

    assert len(records) == 4
    assert all(record["scope"] == "session" for record in records)
    assert all(record["session_id"] == memory.get_snapshot()["session_id"] for record in records)
    assert memory.find_session_facts(
        subject="Project Borealis",
        attribute="programming language",
    )[0]["attribute"] == "programming language"
    assert memory.find_session_facts(
        subject="Project Borealis",
        attribute="programming language",
    )[0]["value"] == "JavaScript"
    assert memory.find_session_facts(
        subject="experimental project",
        attribute="codename",
    )[0]["value"] == "Silver Fox"
    assert memory.find_session_facts(subject="Project Atlas")[0]["value"] == "Python"
    assert memory.find_session_facts(subject="Project Orion")[0]["value"] == "Rust"


def test_session_fact_updates_and_forget_are_scoped_and_atomic():
    memory = WorkingMemory()
    memory.remember_session_facts(_facts())
    updated = memory.remember_session_facts([{
        "subject": "Project Borealis",
        "attribute": "programming language",
        "value": "TypeScript",
    }])

    assert updated[0]["value"] == "TypeScript"
    assert len(memory.find_session_facts(subject="Project Borealis")) == 1
    with pytest.raises(ValueError):
        memory.remember_session_facts([
            {"subject": "Project Alpha", "attribute": "language", "value": "Python"},
            {"subject": "", "attribute": "language", "value": "Rust"},
        ])
    assert memory.forget_session_facts(
        subject="Project Borealis",
        attribute="programming language",
    ) == 1
    assert memory.find_session_facts(subject="Project Borealis") == []
    assert memory.find_session_facts(subject="Project Atlas")[0]["value"] == "Python"


def test_session_facts_are_isolated_and_cleared_by_expiration():
    first = WorkingMemory()
    first.remember_session_facts(_facts())
    first_session_id = first.get_snapshot()["session_id"]
    second = WorkingMemory()

    assert second.find_session_facts() == []
    assert second.get_snapshot()["session_id"] != first_session_id
    first._state["expires_at"] = "2000-01-01T00:00:00+00:00"
    assert first.find_session_facts() == []
    assert first.get_snapshot()["session_id"] == first_session_id


@pytest.mark.parametrize(
    "instruction, expected",
    [
        (
            "For this session only, remember that my experimental project is called "
            "Project Nebula and its codename is Silver Fox. This is temporary session "
            "information, not a permanent personal fact.",
            [("Project Nebula", "codename", "Silver Fox")],
        ),
        (
            "For this session, remember these three details: Project Atlas uses Python, "
            "Project Borealis uses JavaScript, and Project Orion uses Rust. Keep each "
            "project's language associated with the correct project.",
            [
                ("Project Atlas", "programming language", "Python"),
                ("Project Borealis", "programming language", "JavaScript"),
                ("Project Orion", "programming language", "Rust"),
            ],
        ),
    ],
)
def test_session_memory_instruction_parser_keeps_each_project_association(
    instruction, expected,
):
    parsed = Ag._session_fact_candidates(instruction)
    assert [
        (fact["subject"], fact["attribute"], fact["value"])
        for fact in parsed
    ] == expected


def test_exact_memory_scope_phrase_is_preserved_as_a_session_fact():
    instruction = (
        'For this session only, remember that "this session" is the exact '
        "phrase I used to describe the memory scope."
    )
    parsed = Ag._session_fact_candidates(instruction)

    assert parsed == [{
        "subject": "memory scope",
        "attribute": "exact phrase",
        "value": "this session",
        "aliases": [],
    }]
    memory = WorkingMemory()
    Ag._store_session_facts_request(instruction, memory)
    stored = memory.find_session_facts(
        subject="memory scope",
        attribute="exact phrase",
    )
    assert stored[0]["value"] == "this session"


def test_session_memory_commands_store_retrieve_and_never_call_provider():
    memory = WorkingMemory()
    commands = [
        "For this session only, remember that my experimental project is called "
        "Project Nebula and its codename is Silver Fox. This is temporary session "
        "information, not a permanent personal fact.",
        "For this session, remember these three details: Project Atlas uses Python, "
        "Project Borealis uses JavaScript, and Project Orion uses Rust. Keep each "
        "project's language associated with the correct project.",
    ]
    with (
        patch.object(Ag, "ask_brain", side_effect=AssertionError("cloud call")),
        patch.object(Ag, "ask_local", side_effect=AssertionError("Ollama call")),
    ):
        for command in commands:
            response = Ag._store_session_facts_request(command, memory)
            assert response and "Stored for this session only" in response

        assert "JavaScript" in Ag._session_fact_query_response(
            "Which programming language does Project Borealis use?", memory,
        )
        atlas = Ag._session_fact_query_response(
            "What programming language does Atlas use?", memory,
        )
        assert "Project Atlas programming language: Python" in atlas
        assert "Project Borealis" not in atlas
        assert "don't have a matching fact" in (
            Ag._session_fact_query_response(
                "Which framework does Project Borealis use?", memory,
            )
        )
        assert Ag._session_fact_query_response("What is gravity?", memory) is None
        assert Ag._session_fact_query_response(
            "What did I ask you this session?", memory,
        ) is None
        unspecified_forget = Ag._forget_session_fact_request(
            "Forget the session-only programming language fact.", memory,
        )
        assert "Please name a project" in unspecified_forget
        assert memory.find_session_facts(subject="Project Atlas")
        forgotten = Ag._forget_session_fact_request(
            "Forget the session-only programming language fact for Atlas.",
            memory,
        )
        assert "Forgot 1 session-only fact" in forgotten
        assert memory.find_session_facts(subject="Project Atlas") == []
        assert memory.find_session_facts(subject="Project Borealis")
        assert "Silver Fox" in Ag._session_fact_query_response(
            "What was the codename of the experimental project I told you about earlier?",
            memory,
        )
        nebula = Ag._session_fact_query_response(
            "What session-only facts have I given you about Project Nebula?", memory,
        )
        assert "Silver Fox" in nebula
        assert "JavaScript" not in nebula
        assert "Project Borealis" in Ag._session_fact_query_response(
            "What did I ask you to remember?", memory,
        )


def test_session_fact_miss_and_unavailable_memory_are_not_model_fallbacks():
    response = Ag._session_fact_query_response(
        "Which programming language does Project Borealis use?",
        WorkingMemory(),
    )
    assert "don't have a matching fact" in response
    assert "Working Memory is unavailable" in Ag._session_fact_query_response(
        "Which programming language does Project Borealis use?",
        None,
    )


def test_generic_lowercase_project_phrase_is_not_a_named_session_project():
    query = "How does project management work?"

    assert Ag._PROJECT_NAME_RE.findall(query) == []
    assert Ag._PROJECT_NAME_RE.findall("Project Borealis uses JavaScript") == [
        "Project Borealis",
    ]
    assert Ag._session_fact_candidates("project management uses Agile") == []


def test_ordinal_project_reference_uses_second_subject_from_working_memory():
    memory = WorkingMemory()
    memory.remember_session_facts(_facts())

    facts, clarification = Ag._session_project_reference_context(
        "Explain the second project.",
        memory,
    )
    assert clarification is None
    assert "2 project Project Borealis" in facts
    assert "JavaScript" in next(iter(facts.values()))

    facts, clarification = Ag._session_project_reference_context(
        "Explain the second project in simpler words.",
        memory,
    )
    assert clarification is None
    assert "2 project Project Borealis" in facts
    assert "JavaScript" in next(iter(facts.values()))

    named, clarification = Ag._session_project_reference_context(
        "Explain Project Borealis's programming language in simpler words.",
        memory,
    )
    assert clarification is None
    assert "Project Borealis programming language" in named
    assert "JavaScript" in next(iter(named.values()))

    absent, clarification = Ag._session_project_reference_context(
        "Explain the third project in simpler words.",
        WorkingMemory(),
    )
    assert absent == {}
    assert "don't have a 3rd project" in clarification


def test_session_fact_comparison_is_deterministic_and_ambiguous_pronouns_clarify():
    memory = WorkingMemory()
    memory.remember_session_facts([
        {"subject": "Project Atlas", "attribute": "programming language", "value": "Python"},
        {"subject": "Project Borealis", "attribute": "programming language", "value": "JavaScript"},
        {"subject": "Project Orion", "attribute": "programming language", "value": "Rust"},
    ])

    comparison = Ag._session_fact_query_response(
        "Compare the programming languages of Project Atlas and Project Orion "
        "using only the information I gave you.",
        memory,
    )
    assert comparison == (
        "Jarwis: From this session's Working Memory: "
        "Project Atlas uses Python; Project Orion uses Rust."
    )
    assert Ag._session_fact_query_response(
        "What language does it use?",
        memory,
    ) == "Jarwis: Which project are you asking about?"


def test_active_cli_routes_session_facts_locally_and_resolves_second_project(
    tmp_path, monkeypatch, capsys,
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configuration").mkdir()
    persistent_memory = {"general": {}}
    monkeypatch.setattr(Ag, "startup", lambda: None)
    monkeypatch.setattr(Ag, "load_memory", lambda: persistent_memory)
    monkeypatch.setattr(Ag, "load_tasks", lambda: [])
    monkeypatch.setattr(Ag, "load_brain_mode", lambda: "local")
    monkeypatch.setattr(Ag, "load_project_context", lambda: {})
    monkeypatch.setattr(Ag, "log_event", lambda *_args, **_kwargs: None)

    session_id = []
    session_fact_snapshots = []
    base_working_memory = Ag.WorkingMemory

    class TrackingWorkingMemory(base_working_memory):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            session_id.append(self)

        def remember_session_facts(self, facts):
            records = super().remember_session_facts(facts)
            session_fact_snapshots.append(self.find_session_facts())
            return records

    monkeypatch.setattr(Ag, "WorkingMemory", TrackingWorkingMemory)
    evaluator_requests = []
    base_evaluator = Ag.CognitiveEvaluator

    class TrackingEvaluator(base_evaluator):
        def evaluate_request(self, thought, request_unit, *args, **kwargs):
            evaluator_requests.append(request_unit.text)
            return super().evaluate_request(
                thought, request_unit, *args, **kwargs,
            )

    monkeypatch.setattr(Ag, "CognitiveEvaluator", TrackingEvaluator)
    cognitive_turns = []
    process_cognitive_turn = Ag.CognitiveEngine.process_turn

    def track_cognitive_turn(engine, user_input, memory_snapshot, intent_analysis=None):
        payload = process_cognitive_turn(
            engine,
            user_input,
            memory_snapshot,
            intent_analysis=intent_analysis,
        )
        cognitive_turns.append((user_input, payload))
        return payload

    monkeypatch.setattr(Ag.CognitiveEngine, "process_turn", track_cognitive_turn)
    monkeypatch.setattr(
        Ag.CognitiveEngine,
        "classify_intent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("The CLI must reuse the validated QUIPS/ANVIL mode."),
        ),
    )
    local_prompts, cloud_calls = [], []
    boundary_calls = {"ollama": 0, "openrouter": 0}

    def unexpected_ollama(*_args, **_kwargs):
        boundary_calls["ollama"] += 1
        raise AssertionError("Unexpected Ollama process call")

    def unexpected_openrouter(*_args, **_kwargs):
        boundary_calls["openrouter"] += 1
        raise AssertionError("Unexpected OpenRouter client creation")

    monkeypatch.setattr(
        Ag, "ask_local",
        lambda prompt, *args, **kwargs: local_prompts.append(prompt) or "Local answer.",
    )
    monkeypatch.setattr(
        Ag, "ask_brain",
        lambda *args, **kwargs: cloud_calls.append(args) or "Unexpected cloud answer.",
    )
    monkeypatch.setattr(
        Ag, "ask_cloud_direct",
        lambda *args, **kwargs: cloud_calls.append(args) or "Unexpected cloud answer.",
    )
    monkeypatch.setattr(
        brain, "ask_cloud_brain",
        lambda *args, **kwargs: cloud_calls.append(args) or "Unexpected cloud answer.",
    )
    monkeypatch.setattr(brain, "get_client", unexpected_openrouter)
    monkeypatch.setattr(local_brain.subprocess, "run", unexpected_ollama)

    user_inputs = iter([
        "For this session, remember these three details: Project Atlas uses Python, "
        "Project Borealis uses JavaScript, and Project Orion uses Rust. Keep each "
        "project's language associated with the correct project.",
        "Which programming language does Project Borealis use?",
        "What programming language does Atlas use?",
        "List the programming language I gave you for each of Atlas, Borealis, and Orion.",
        "For this session only, remember that my experimental project is called "
        "Project Nebula and its codename is Silver Fox. This is temporary session "
        "information, not a permanent personal fact.",
        "What was the codename of the experimental project I told you about earlier?",
        "What session-only facts have I given you about Project Nebula?",
        "Explain the second project.",
        "Explain the second project in simpler words.",
        "Compare the programming languages of Project Atlas and Project Orion "
        "using only the information I gave you.",
        "What language does it use?",
        "Which programming language does Project Nebula use?",
        "Which framework does Project Borealis use?",
        "Explain Project Borealis's programming language in simpler words.",
        "Explain gravity.",
        "For this session, remember that Project Atlas uses Python 3.",
        "What programming language does Atlas use?",
        'For this session only, remember that "this session" is the exact '
        "phrase I used to describe the memory scope.",
        "Forget the session-only programming language fact for Atlas.",
        "Explain gravity and explain magnetism.",
        "exit",
        "no",
    ])

    def read_input(_prompt=""):
        try:
            return next(user_inputs)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr(builtins, "input", read_input)
    Ag.main()
    output = capsys.readouterr().out

    assert "Project Borealis programming language: JavaScript" in output
    assert "Project Atlas programming language: Python" in output
    assert "Project Orion programming language: Rust" in output
    assert "Project Nebula codename: Silver Fox" in output
    assert "The 2nd project is Project Borealis. It uses JavaScript." in output
    assert (
        "Project Atlas uses Python; Project Orion uses Rust."
        in output
    )
    assert "Which project are you asking about?" in output
    assert "Stored for this session only" in output
    assert "memory scope exact phrase: this session" in output
    assert "Discussion discarded." in output
    assert "Shutting down." in output
    assert "Project Atlas programming language: Python 3" in output
    assert "Forgot 1 session-only fact" in output
    first_session = session_id[-1]
    stored_facts = session_fact_snapshots[-1]
    assert len(stored_facts) == 5
    assert next(
        fact for fact in stored_facts if fact["subject"] == "Project Atlas"
    )["value"] == "Python 3"
    assert next(
        fact for fact in stored_facts if fact["subject"] == "Project Borealis"
    )["value"] == "JavaScript"
    assert all(
        fact["scope"] == "session"
        and fact["session_id"] == first_session.get_snapshot()["session_id"]
        for fact in stored_facts
    )
    assert len(first_session.find_session_facts()) == 4
    assert first_session.find_session_facts(subject="Project Atlas") == []
    assert first_session.find_session_facts(subject="Project Borealis")
    assert first_session.find_session_facts(subject="Project Orion")
    assert first_session.find_session_facts(subject="Project Nebula")
    assert first_session.find_session_facts(
        subject="memory scope",
        attribute="exact phrase",
    )[0]["value"] == "this session"
    assert persistent_memory == {"general": {}}
    assert "don't have a matching fact for Project Nebula" in output
    assert "don't have a matching fact for Project Borealis" in output
    assert "Explain gravity." in evaluator_requests
    assert len(local_prompts) == 4
    assert "<working_memory_context>" in local_prompts[0]
    assert "Project Borealis programming language: JavaScript" in local_prompts[0]
    assert "Explain Project Borealis's programming language in simpler words." in local_prompts[0]
    assert "Explain gravity." in local_prompts[1]
    assert "Explain gravity" in local_prompts[2]
    assert "explain magnetism" in local_prompts[3].lower()
    assert len(cognitive_turns) == 3
    borealis_payload = next(
        payload for request, payload in cognitive_turns
        if "Project Borealis" in request
    )
    assert borealis_payload["system_context"]["relevant_facts"] == {
        "Project Borealis programming language": "JavaScript",
    }
    assert cognitive_turns[-1][0] == "Explain gravity and explain magnetism."
    assert cloud_calls == []
    assert boundary_calls == {"ollama": 0, "openrouter": 0}

    fresh_inputs = iter([
        "What was the codename of the experimental project I told you about earlier?",
    ])

    def read_fresh_input(_prompt=""):
        try:
            return next(fresh_inputs)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr(builtins, "input", read_fresh_input)
    Ag.main()
    fresh_output = capsys.readouterr().out

    fresh_session = session_id[-1]
    assert fresh_session.get_snapshot()["session_id"] != first_session.get_snapshot()["session_id"]
    assert fresh_session.find_session_facts() == []
    assert "don't have a matching fact for experimental project" in fresh_output
    assert len(local_prompts) == 4
    assert len(cognitive_turns) == 3
    assert cloud_calls == []
    assert boundary_calls == {"ollama": 0, "openrouter": 0}


def test_local_first_generation_requires_explicit_cloud_fallback(monkeypatch):
    cloud_calls = []
    monkeypatch.setattr(Ag, "ask_local", lambda _prompt: "Local answer.")
    monkeypatch.setattr(
        Ag, "ask_cloud_direct",
        lambda prompt: cloud_calls.append(prompt) or "Cloud answer.",
    )
    monkeypatch.delenv("JARWIS_ALLOW_OPENROUTER_FALLBACK", raising=False)
    assert Ag._ask_local_first("ordinary request") == "Local answer."
    assert cloud_calls == []
    assert cloud_calls == []

    def unavailable(_prompt):
        raise RuntimeError("local model missing")

    monkeypatch.setattr(Ag, "ask_local", unavailable)
    result = Ag._ask_local_first(
        "request with private session context",
        cloud_fallback_prompt=None,
    )
    assert "no OpenRouter fallback was used" in result
    assert cloud_calls == []

    monkeypatch.setenv("JARWIS_ALLOW_OPENROUTER_FALLBACK", "true")
    result = Ag._ask_local_first(
        "request with private session context",
        cloud_fallback_prompt="request only, without memory context",
    )
    assert result == "Cloud answer."
    assert cloud_calls == ["request only, without memory context"]

    monkeypatch.setattr(Ag, "ask_cloud_direct", lambda _prompt: "")
    result = Ag._ask_local_first(
        "request with private session context",
        cloud_fallback_prompt="request only, without memory context",
    )
    assert "fallback returned no usable response" in result


def test_persistent_memory_summary_uses_local_provider_only(monkeypatch):
    local_calls, cloud_calls = [], []

    def local(prompt, *, include_persona=True):
        local_calls.append((prompt, include_persona))
        return "KEY: gravity\n\nSUMMARY: Attraction between masses."

    monkeypatch.setattr(Ag, "ask_local", local)
    monkeypatch.setattr(
        Ag, "ask_brain",
        lambda *_args, **_kwargs: cloud_calls.append(True) or "cloud summary",
    )

    summary = Ag.generate_memory_summary("What is gravity?", "Gravity attracts mass.")

    assert summary.startswith("KEY: gravity")
    assert local_calls and local_calls[0][1] is False
    assert cloud_calls == []


def test_failed_local_memory_summary_does_not_write_a_false_success(
    monkeypatch, capsys,
):
    memory = {"general": {}}
    save_calls = []
    monkeypatch.setattr(Ag, "ask_local", lambda *_args, **_kwargs: (_ for _ in ()).throw(
        RuntimeError("Ollama unavailable"),
    ))
    monkeypatch.setattr(Ag, "ask_brain", lambda *_args, **_kwargs: "cloud summary")
    monkeypatch.setattr(Ag, "save_memory", lambda value: save_calls.append(value))
    monkeypatch.setattr(Ag, "log_event", lambda *_args, **_kwargs: None)

    Ag.store_last_answer(
        "general",
        memory,
        {"question": "What is gravity?", "answer": "Gravity attracts masses."},
    )

    assert memory == {"general": {}}
    assert save_calls == []
    assert "summary was not created" in capsys.readouterr().out


def test_local_model_comes_from_registry_and_timeout_is_bounded(monkeypatch):
    import brains.local_brain as local_brain

    calls = []

    class Result:
        returncode = 0
        stdout = "Local response."
        stderr = ""

    monkeypatch.delenv("JARWIS_OLLAMA_MODEL", raising=False)
    monkeypatch.setenv("JARWIS_OLLAMA_TIMEOUT", "9999")
    monkeypatch.setattr(
        local_brain.subprocess,
        "run",
        lambda *args, **kwargs: calls.append((args, kwargs)) or Result(),
    )

    assert local_brain.ask_local_brain("test") == "Local response."
    args, kwargs = calls[0]
    assert args[0][2] == "qwen2.5:3b"
    assert kwargs["timeout"] == 300
