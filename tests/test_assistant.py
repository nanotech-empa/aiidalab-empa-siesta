"""SIESTA result routing and optional assistant integration."""

import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import pytest
from aiida import orm
from plumpy import ProcessState

from empasiesta_tools.assistant import ResultAdapter, _neb_context, handoff, history_link


@pytest.mark.parametrize("anchors, per_interval", [(2, 5), (3, 2), (7, 0)])
def test_siesta_count_ignores_shared_cp2k_replica_control(anchors, per_interval):
    editor = SimpleNamespace(
        initial_row=SimpleNamespace(pk=SimpleNamespace(value=0)),
        replica_rows=[None] * (anchors - 2),
        n_replica=SimpleNamespace(value=23),
    )
    form = SimpleNamespace(
        replica_editor=editor,
        draft_fields={
            "neb_interpolated_images": SimpleNamespace(value=per_interval),
            "neb_climbing_after": SimpleNamespace(value=2),
            "neb_optimizer": SimpleNamespace(value="lbfgs"),
            "neb_relax_endpoints": SimpleNamespace(value=False),
        },
    )
    context = _neb_context(form, SimpleNamespace(input_structure=None))
    assert context["planned_images"] == 7
    assert context["first_climbing_iteration"] == 3
    assert context["optimizer"] == "lbfgs"
    assert not context["initial_in_viewer"]


def test_neb_guide_available_from_home_and_embedded_chat(monkeypatch, tmp_path):
    guides = pytest.importorskip("aiidalab_ai_assistant.workflow_guides")
    app = Path(__file__).parents[1]
    (tmp_path / "siesta").symlink_to(app, target_is_directory=True)
    monkeypatch.setenv("AIIDALAB_ASSISTANT_APPS", str(tmp_path))
    # A second app advertises the same workflow name and search term.
    surfaces = tmp_path / "surfaces"
    surfaces.mkdir()
    (surfaces / "guide.md").write_text("CP2K")
    (surfaces / "assistant.json").write_text(json.dumps({
        "workflow_guides": [{
            "id": "surfaces.workflows", "title": "Surfaces",
            "path": "guide.md", "topics": ["neb"],
        }],
    }))

    def selected(question, app=None):
        _, _, sources = guides.workflow_context(question, {"app": app}, {})
        return {source.split("@")[0] for source in sources}

    assert {"surfaces.workflows", "siesta.neb"} <= selected("Una NEB con sette immagini")
    assert "siesta.neb" in selected("FLOS")
    assert "siesta.neb" in selected("Posso fissare gli atomi?", "siesta")
    assert "siesta.neb" not in selected("Geometria CP2K", "surfaces")


def test_unavailable_neb_editor_never_offers_hidden_fields():
    tools = pytest.importorskip("aiidalab_ai_assistant.tools")
    import ipywidgets as ipw
    from empasiesta_tools.assistant import workbench_adapter

    adapter = workbench_adapter(
        "/apps/apps/siesta/submit_geometry_optimization.ipynb?workflow=neb",
        manager=None, protocol=None, relaxation=None, spin=None, moments=None,
        constraints=None, description=None, code=None, resources=None,
        neb_form=ipw.HTML("Missing replica editor"),
    )
    registry = tools.ToolRegistry()
    adapter.register(registry)
    assert set(registry.tools) == {"app_get_state"}
    assert registry.call("app_get_state", {})["unavailable"] == "Missing replica editor"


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
    prepared = orm.WorkChainNode(process_type="aiida.workflows:siesta_app.neb").store()
    assert route(prepared, "neb_results").startswith("./view_neb.ipynb?")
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
