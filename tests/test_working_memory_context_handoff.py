import re

import Jarwis as Ag
from brains.brain_dispatcher import BrainDispatcher
from cognition.cognitive_engine import CognitiveEngine
from memory.working_memory import WorkingMemory


def _capture_process_prompt(monkeypatch, facts, conversation_manager=None):
    prompts = []
    monkeypatch.setattr(Ag, "ask_local", lambda prompt: prompts.append(prompt) or "answer")
    memory = WorkingMemory()
    for key, value in facts.items():
        memory.add_fact(key, value)

    result = Ag.process_input(
        "Explain gravity.",
        {},
        {},
        "unknown",
        conversation_manager=conversation_manager,
        working_memory=memory,
    )
    assert result == "Jarwis: answer"
    assert len(prompts) == 1
    return prompts[0]


def test_process_input_hands_relevant_working_memory_to_generation_prompt(monkeypatch):
    prompt = _capture_process_prompt(
        monkeypatch,
        {"response_style": "Answer in concise bullet points"},
    )

    assert "<working_memory_context>" in prompt
    assert "response_style: Answer in concise bullet points" in prompt
    assert "not persistent Long-Term Memory" in prompt


def test_no_relevant_working_memory_means_no_invented_context(monkeypatch):
    prompt = _capture_process_prompt(monkeypatch, {})

    assert "<working_memory_context>" not in prompt
    assert "Working Memory context" not in prompt


def test_irrelevant_working_memory_facts_are_not_injected(monkeypatch):
    prompt = _capture_process_prompt(
        monkeypatch,
        {
            "favorite_color": "blue",
            "project_status": "The project uses Python.",
        },
    )

    assert "<working_memory_context>" not in prompt
    assert "favorite_color" not in prompt
    assert "project_status" not in prompt


def test_multiple_relevant_facts_respect_context_limit(monkeypatch):
    facts = {
        f"gravity_fact_{index}": f"Gravity fact {index}: " + ("gravity " * 60)
        for index in range(8)
    }
    prompt = _capture_process_prompt(monkeypatch, facts)
    context = re.search(
        r"<working_memory_context>\n(.*?)\n</working_memory_context>",
        prompt,
        re.DOTALL,
    )

    assert context is not None
    assert len(context.group(1)) <= 1200
    assert context.group(1).count("gravity_fact_") > 1


def test_conversation_history_remains_in_generation_prompt(monkeypatch):
    manager = Ag.ConversationManager()
    manager.add_turn("user", "Please remember how the prior explanation was phrased.")
    manager.add_turn("assistant", "The earlier answer used a helpful analogy.")
    prompt = _capture_process_prompt(
        monkeypatch,
        {"response_style": "Answer in concise bullet points"},
        conversation_manager=manager,
    )

    assert "The earlier answer used a helpful analogy." in prompt
    assert "response_style: Answer in concise bullet points" in prompt
    assert prompt.endswith("Current user request:\nExplain gravity.")


def test_facts_already_in_conversation_are_not_duplicated(monkeypatch):
    manager = Ag.ConversationManager()
    manager.add_turn("assistant", "Answer in concise bullet points.")
    prompt = _capture_process_prompt(
        monkeypatch,
        {"response_style": "Answer in concise bullet points"},
        conversation_manager=manager,
    )

    assert prompt.count("Answer in concise bullet points") == 1
    assert "<working_memory_context>" not in prompt


def test_existing_pipeline_callers_need_not_supply_working_memory(monkeypatch):
    prompts = []
    monkeypatch.setattr(Ag, "ask_local", lambda prompt: prompts.append(prompt) or "answer")

    response = Ag._pipeline_response(
        "Explain gravity.",
        "unknown",
        None,
        None,
        None,
        None,
        None,
    )

    assert response == "Jarwis: answer"
    assert len(prompts) == 1
    assert "<working_memory_context>" not in prompts[0]


def test_working_memory_handoff_does_not_change_provider_routing(monkeypatch):
    calls = {"local": 0, "cloud": 0}
    monkeypatch.setattr(
        Ag, "ask_local",
        lambda prompt: calls.__setitem__("local", calls["local"] + 1) or "answer",
    )
    monkeypatch.setattr(
        Ag, "ask_cloud_direct",
        lambda prompt: calls.__setitem__("cloud", calls["cloud"] + 1) or "cloud answer",
    )

    Ag.process_input(
        "Explain gravity.",
        {},
        {},
        "unknown",
        working_memory=WorkingMemory(),
    )
    assert calls == {"local": 1, "cloud": 0}

    calls.update(local=0, cloud=0)
    Ag.process_input(
        "Who are you?",
        {},
        {},
        "self_info",
        working_memory=WorkingMemory(),
    )
    assert calls == {"local": 0, "cloud": 0}


def test_session_reference_wording_is_preserved_without_entity_rewrite(monkeypatch):
    prompts = []

    class Conversation:
        def build_context(self, _request):
            return {
                "resolved_input": "Explain an unrelated earlier project.",
                "recent_turns": [
                    {"role": "user", "content": "What did I ask you this session?"},
                ],
            }

    class Resolver:
        def resolve(self, *_args, **_kwargs):
            raise AssertionError("Session wording must not enter entity resolution.")

    monkeypatch.setattr(
        Ag, "ask_local",
        lambda prompt: prompts.append(prompt) or "You asked about the projects.",
    )
    response = Ag._pipeline_response(
        "What did I ask you this session?",
        "unknown",
        Conversation(),
        Resolver(),
        None,
        None,
        None,
        entity_tracker=object(),
        preserve_user_input=True,
    )

    assert response == "Jarwis: You asked about the projects."
    assert prompts[0].endswith("Current user request:\nWhat did I ask you this session?")
    assert "Explain an unrelated earlier project" not in prompts[0]


def test_cognitive_payload_uses_the_relevant_facts_interface():
    engine = CognitiveEngine()
    facts = {
        "response_style": "Answer in concise bullet points",
        "favorite_color": "blue",
    }

    payload = engine.process_turn(
        "Explain gravity.",
        {"temporary_facts": facts},
    )

    assert payload["system_context"]["relevant_facts"] == {
        "response_style": "Answer in concise bullet points",
    }


def test_cognitive_turn_payload_is_consumed_by_the_generation_pipeline(monkeypatch):
    memory = WorkingMemory()
    memory.remember_session_facts([{
        "subject": "Project Borealis",
        "attribute": "programming language",
        "value": "JavaScript",
    }])
    request = "Explain Project Borealis's programming language in simpler words."
    cognitive_payload = CognitiveEngine().process_turn(
        request,
        memory.build_context(),
        intent_analysis={
            "mode": "ACTION",
            "requires_simulation": True,
            "confidence": 1.0,
            "reason": "validated action-mode input",
        },
    )
    prompts = []
    dispatch_payloads = []
    dispatcher = BrainDispatcher()
    monkeypatch.setattr(
        dispatcher,
        "dispatch",
        lambda payload: dispatch_payloads.append(payload),
    )
    monkeypatch.setattr(
        Ag, "ask_local",
        lambda prompt: prompts.append(prompt) or "It uses JavaScript.",
    )

    response = Ag._pipeline_response(
        request,
        "unknown",
        None,
        None,
        None,
        dispatcher,
        None,
        cognitive_payload=cognitive_payload,
    )

    assert response == "Jarwis: It uses JavaScript."
    assert cognitive_payload["system_context"]["relevant_facts"] == {
        "Project Borealis programming language": "JavaScript",
    }
    assert "Project Borealis programming language: JavaScript" in prompts[0]
    assert dispatch_payloads[0]["mode"] == "QUERY"
    assert dispatch_payloads[0]["system_context"]["cognitive_mode"] == "ACTION"
    assert "brain_demand" not in dispatch_payloads[0]
    assert dispatcher.resolve_brain_target(dispatch_payloads[0]) == "local_default"


def test_explicit_session_style_instruction_uses_temporary_working_memory():
    memory = WorkingMemory()

    stored = Ag._store_session_response_style_instruction(
        "Use the response style TEST_STYLE_7C91: answer in concise bullet "
        "points. This is a session instruction for our next questions, "
        "not a permanent personal fact.",
        memory,
    )

    assert stored is True
    assert memory.get_all_facts() == {
        "response_style": "TEST_STYLE_7C91: answer in concise bullet points.",
    }


def test_non_session_memory_request_is_not_stored_as_session_style():
    memory = WorkingMemory()

    stored = Ag._store_session_response_style_instruction(
        "Remember that I like concise bullet points.",
        memory,
    )

    assert stored is False
    assert memory.get_all_facts() == {}
