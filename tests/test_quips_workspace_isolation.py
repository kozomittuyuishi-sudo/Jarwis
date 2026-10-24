from types import SimpleNamespace
from unittest.mock import patch

import pytest

import Jarwis as Ag
from preprocessor_brain import PreprocessorBrain
from quips import RequestCategory, RoutingDecision, analyze_request


def _unit(query):
    return analyze_request(query, Ag.detect_intent).requests[0]


def _process(query, *, preprocessor=None, directory_control=None, directory_session=None):
    analysis = analyze_request(query, Ag.detect_intent)
    unit = analysis.requests[0]
    return Ag.process_input(
        query,
        {},
        {"active": [], "completed": []},
        unit.legacy_intent or Ag.detect_intent(query),
        directory_control=directory_control,
        directory_session=directory_session,
        preprocessor_brain=preprocessor,
        quips_result=analysis,
        request_unit=unit,
    )


def test_workspace_list_phrases_are_classified_as_filesystem_requests():
    for query in ("what files are here?", "list this directory"):
        unit = _unit(query)
        assert unit.category == RequestCategory.FILE_OPERATION
        assert unit.intent == "LIST_DIRECTORY"
        assert unit.target_reference.original_target == "."
        assert unit.routing_decision == RoutingDecision.LEGACY_INTENT_ROUTER


def test_current_directory_natural_phrase_uses_live_workspace_state(tmp_path, monkeypatch):
    control = Ag.DirectoryControl()
    control.set_directory(str(tmp_path))
    monkeypatch.setattr(
        Ag, "_pipeline_response",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected provider route")),
    )

    query = "what directory are we in currently?"
    unit = _unit(query)

    assert unit.category == RequestCategory.WORKSPACE_QUERY
    assert unit.intent == "WORKSPACE_QUERY"
    assert _process(query, directory_control=control) == (
        f"Jarwis: Active workspace: {tmp_path}"
    )


def test_absolute_directory_listing_works_without_changing_active_workspace(
    tmp_path, monkeypatch,
):
    (tmp_path / "visible.txt").write_text("local listing", encoding="utf-8")
    control = Ag.DirectoryControl()
    monkeypatch.setattr(
        Ag, "_pipeline_response",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected provider route")),
    )

    query = f'list "{tmp_path}" contents'
    unit = _unit(query)
    response = _process(query, directory_control=control)

    assert unit.category == RequestCategory.FILE_OPERATION
    assert unit.intent == "LIST_DIRECTORY"
    assert unit.target_reference.original_target == str(tmp_path)
    assert "visible.txt" in response
    assert control.get_active_directory() is None


def test_set_path_as_current_workspace_is_local_and_updates_state(tmp_path):
    control = Ag.DirectoryControl()
    preprocessor = PreprocessorBrain(directory_control=control)
    query = f"set {tmp_path} as current workspace"

    unit = _unit(query)
    response = _process(
        query, preprocessor=preprocessor, directory_control=control,
    )

    assert unit.category == RequestCategory.WORKSPACE_QUERY
    assert unit.intent == "WORKSPACE_SET"
    assert str(tmp_path) in response
    assert control.get_active_directory() == str(tmp_path)


@pytest.mark.parametrize("failure", ["declined", "exception"])
def test_workspace_set_handler_failures_do_not_fall_through_to_provider(
    tmp_path, monkeypatch, failure,
):
    class FailingPreprocessor:
        def process(self, _query):
            if failure == "exception":
                raise RuntimeError("directory handler unavailable")
            return SimpleNamespace(
                domain="UNKNOWN",
                requires_llm=True,
                metadata={"reason": "workspace path could not be parsed"},
                error="PREPROCESSOR_INTERNAL_ERROR",
            )

    monkeypatch.setattr(
        Ag, "_pipeline_response",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected provider route")),
    )
    query = f"set {tmp_path} as current workspace"
    response = _process(query, preprocessor=FailingPreprocessor())

    assert "couldn't set the active workspace" in response.lower()
    assert "workspace path could not be parsed" in response or "directory handler failed" in response


def test_preprocessor_directory_exception_without_quips_unit_stays_local(monkeypatch):
    class FailingPreprocessor:
        classifier = PreprocessorBrain().classifier

        def process(self, _query):
            raise RuntimeError("directory operation failed")

    monkeypatch.setattr(
        Ag, "_pipeline_response",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected provider route")),
    )
    response = Ag.process_input(
        "list D:/Jarwis",
        {},
        {"active": [], "completed": []},
        "unknown",
        preprocessor_brain=FailingPreprocessor(),
    )

    assert "couldn't safely process that directory request locally" in response.lower()
    assert "directory operation failed" in response


def test_malformed_and_missing_directory_targets_stay_local(tmp_path, monkeypatch):
    monkeypatch.setattr(
        Ag, "_pipeline_response",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected provider route")),
    )
    malformed = _unit("list")
    assert malformed.category == RequestCategory.FILE_OPERATION
    assert malformed.intent == "LIST_DIRECTORY"
    assert malformed.target_reference is None
    assert "target" in _process("list").lower()

    missing_path = tmp_path / "does-not-exist"
    query = f'list "{missing_path}" contents'
    response = _process(query, directory_control=Ag.DirectoryControl())
    assert "not found" in response.lower()


def test_filesystem_request_uses_active_workspace(tmp_path):
    (tmp_path / "test.txt").write_text("workspace file contents", encoding="utf-8")
    directory_control = Ag.DirectoryControl()
    preprocessor = PreprocessorBrain(directory_control=directory_control)

    set_result = _process(
        f"set workspace to {tmp_path}",
        preprocessor=preprocessor,
        directory_control=directory_control,
    )
    assert str(tmp_path) in set_result
    assert directory_control.get_active_directory() == str(tmp_path)

    listing = _process(
        "what files are here?",
        preprocessor=preprocessor,
        directory_control=directory_control,
    )
    assert "test.txt" in listing

    contents = _process(
        "read test.txt",
        preprocessor=preprocessor,
        directory_control=directory_control,
    )
    assert "workspace file contents" in contents


def test_general_and_conversation_requests_bypass_active_workspace():
    class NoWorkspaceRouting:
        def process(self, _query):
            raise AssertionError("non-filesystem request reached PreprocessorBrain")

    directory_session = SimpleNamespace(is_active=True)
    for query, category in (
        ("how does QUIPS work?", RequestCategory.GENERAL),
        ("what did I just ask you?", RequestCategory.CONVERSATION),
        ("what did I just ask you to read?", RequestCategory.CONVERSATION),
        ("what did I just ask you to read from the folder?", RequestCategory.CONVERSATION),
    ):
        unit = _unit(query)
        assert unit.category == category
        if category == RequestCategory.CONVERSATION:
            assert unit.target_reference is None
        with patch.object(Ag, "_pipeline_response", return_value="AG: normal response"):
            result = _process(
                query,
                preprocessor=NoWorkspaceRouting(),
                directory_session=directory_session,
            )
        assert result == "AG: normal response"


def test_self_info_keeps_its_existing_route_with_workspace_set():
    class SelfInfoOnly:
        def process(self, _query):
            raise AssertionError("self-info should use its deterministic route")

        def process_self_info_intent(self, _intent, _query):
            return SimpleNamespace(success=True, result="self-info response")

    unit = _unit("what are your capabilities?")
    assert unit.category == RequestCategory.SELF_INFO
    assert unit.routing_decision == RoutingDecision.DETERMINISTIC_SELF_INFO
    assert _process(
        "what are your capabilities?",
        preprocessor=SelfInfoOnly(),
        directory_session=SimpleNamespace(is_active=True),
    ) == "Jarwis: self-info response"


def test_preprocessor_fidelity_status_question_is_local_and_cautious(monkeypatch):
    query = "so all of preprocessor brain fidelities are working?"
    unit = _unit(query)
    monkeypatch.setattr(
        Ag, "_pipeline_response",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected provider route")),
    )

    response = _process(query, preprocessor=PreprocessorBrain())

    assert unit.category == RequestCategory.SELF_INFO
    assert unit.intent == "CAPABILITIES"
    assert "does not verify every Preprocessor Brain fidelity end-to-end" in response
    assert "Not yet implemented: delete files/folders" in response


def test_preprocessor_classifier_and_intent_follow_quips():
    from preprocessor_brain import Domain, Intent, IntentDetector, RequestClassifier
    from quips import analyze_request

    for query in (
        "create a file called delete.txt",
        "can you create a file called x.txt",
    ):
        unit = analyze_request(query, Ag.detect_intent).requests[0]
        assert RequestClassifier().classify(query).domain == Domain.DIRECTORY
        assert IntentDetector().detect(query).intent == Intent.CREATE_FILE
        assert unit.intent == "CREATE_FILE"
        assert unit.category == RequestCategory.FILE_OPERATION


def test_parsed_command_serializes_completion_diagnostics():
    from preprocessor_brain import Domain, Intent, ParsedCommand

    command = ParsedCommand(
        domain=Domain.DIRECTORY,
        intent=Intent.CREATE_FILE,
        complete=False,
        missing_fields=["target", "content"],
    )

    assert command.to_dict()["complete"] is False
    assert command.to_dict()["missing_fields"] == ["target", "content"]


def test_preprocessor_process_reuses_one_quips_analysis(monkeypatch):
    import quips

    original = quips.analyze_request
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[0] if args else kwargs.get("user_input"))
        return original(*args, **kwargs)

    monkeypatch.setattr(quips, "analyze_request", counted)
    result = PreprocessorBrain().process("create file")

    assert calls == ["create file"]
    assert result.success is False
    assert result.intent == "CREATE_FILE"
    assert result.requires_llm is False


def test_preprocessor_unresolved_target_is_rejected_before_executor(tmp_path, monkeypatch):
    control = Ag.DirectoryControl()
    control.set_directory(str(tmp_path))
    brain = PreprocessorBrain(directory_control=control)
    executor_calls = []
    monkeypatch.setattr(
        brain.executor,
        "execute",
        lambda command: executor_calls.append(command.intent),
    )

    result = brain.process("read missing.txt")

    assert result.success is False
    assert result.error == "NOT_FOUND"
    assert executor_calls == []


def test_preprocessor_unsupported_operation_is_rejected_before_executor(monkeypatch):
    brain = PreprocessorBrain(directory_control=object())
    executor_calls = []
    monkeypatch.setattr(
        brain.executor,
        "execute",
        lambda command: executor_calls.append(command.intent),
    )

    result = brain.process("create a file called output.txt")

    assert result.success is False
    assert result.error == "CAPABILITY_UNAVAILABLE"
    assert executor_calls == []


def test_general_request_does_not_require_a_workspace():
    class NoWorkspaceRouting:
        def process(self, _query):
            raise AssertionError("general request reached workspace routing")

    with patch.object(Ag, "_pipeline_response", return_value="AG: normal response"):
        result = _process("how does QUIPS work?", preprocessor=NoWorkspaceRouting())

    assert result == "AG: normal response"
