"""SIESTA result routing and optional assistant integration."""

from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import pytest
from aiida import orm
from plumpy import ProcessState

from empasiesta_tools.assistant import ResultAdapter, handoff, history_link


def test_history_routes_only_matching_results(aiida_profile_clean):
    source = orm.WorkChainNode(process_type="aiida.workflows:siesta.recovery").store()
    neb = orm.WorkChainNode(process_type="aiida.workflows:siesta.neb_recovery").store()
    sid = str(uuid4())

    def route(node, workflow):
        return history_link(
            {"process_uuid": node.uuid, "workflow": workflow, "assistant_session": sid}
        )

    assert route(source, "pdos") is None
    source.set_process_state(ProcessState.FINISHED)
    source.set_exit_status(0)
    for workflow in ("pdos", "bands", "stm"):
        link = urlsplit(route(source, workflow))
        assert link.path == "./view_calc.ipynb"
        assert parse_qs(link.query) == {
            "uuid": [source.uuid],
            "assistant_session": [sid],
            "analysis": [workflow],
        }
    assert route(neb, "neb_results").startswith("./view_neb.ipynb?")
    assert route(neb, "pdos") is None
    assert route(source, "neb_results") is None
    assert route(orm.Dict({}).store(), "results") is None


def test_conversation_handoff_is_scoped(aiida_profile, tmp_path, monkeypatch):
    sessions = pytest.importorskip("aiidalab_ai_assistant.sessions")
    monkeypatch.setenv("AIIDALAB_ASSISTANT_STATE", str(tmp_path))
    store = sessions.SessionStore()
    sid = store.create()
    url = f"/apps/apps/siesta/search.ipynb?assistant_session={sid}"
    selection = {
        "app": "siesta",
        "notebook": "search.ipynb",
        "workflow": "stm",
        "process_uuid": str(uuid4()),
    }
    store.configure(sid, profile=aiida_profile.name, selection=selection)
    assert handoff(url) == {**selection, "assistant_session": sid}
    assert handoff(url.replace("siesta/", "other/")) == {}
    assert handoff(url.replace("search.ipynb", "view_calc.ipynb")) == {}
    store.configure(sid, profile="another-profile")
    assert handoff(url) == {}


def test_result_tools_keep_viewer_uuid_when_chat_selection_changes():
    tools = pytest.importorskip("aiidalab_ai_assistant.tools")
    shown, selected = str(uuid4()), str(uuid4())
    page = ResultAdapter(
        "/apps/apps/siesta/view_neb.ipynb",
        "neb_results",
        lambda: {"process_uuid": shown},
    )
    registry = tools.ToolRegistry()
    page.register(registry)
    page.select_process(selected)
    assert set(registry.tools) == {"app_get_state"}
    state = registry.call("app_get_state", {})
    assert state["process_uuid"] == shown and state["selected_process_uuid"] == selected
