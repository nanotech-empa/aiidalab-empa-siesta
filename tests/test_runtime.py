"""Exercise the supported widget boundary and packaged protocol defaults."""

import json
from pathlib import Path

import pytest

from empasiesta_tools.runtime import read_protocols, uploaded_files


def test_history_includes_paused_failed_and_legacy_success(aiida_profile_clean, aiida_localhost):
    from datetime import timedelta
    from io import BytesIO
    from aiida import orm
    from aiida.common import LinkType, timezone
    from plumpy import ProcessState
    from empasiesta_tools.widgets.search_structures_widget import SearchStructuresWidget

    structure = orm.StructureData(cell=[[2, 0, 0], [0, 2, 0], [0, 0, 2]])
    structure.append_atom(position=[0, 0, 0], symbols="Si")
    structure.store()
    structure.base.extras.set("thumbnail", "")
    parents = []
    for label, status in [("siesta.base", 0), ("siesta.base", 301), ("siesta.recovery", None)]:
        wc = orm.WorkChainNode(process_type=f"aiida.workflows:{label}", label="SIESTA_calc")
        wc.base.links.add_incoming(structure, LinkType.INPUT_WORK, "structure")
        wc.store()
        if status is None:
            wc.set_process_state(ProcessState.RUNNING)
            wc.pause()
        else:
            wc.set_process_state(ProcessState.FINISHED)
            wc.set_exit_status(status)
        parents.append(wc)
    child = orm.CalcJobNode(computer=aiida_localhost, process_type="aiida.calculations:siesta.siesta")
    child.base.links.add_incoming(wc, LinkType.CALL_CALC, "iteration_01")
    child.store()
    child.set_process_state(ProcessState.FINISHED)
    child.set_exit_status(350)
    data = orm.FolderData()
    data.base.repository.put_object_from_filelike(BytesIO(b"FATAL: test <reason>"), "MESSAGES")
    data.base.links.add_incoming(child, LinkType.CREATE, "retrieved")
    data.store()
    widget = SearchStructuresWidget()
    now = timezone.now()
    found = widget._find_siesta_workchains(now - timedelta(days=1), now + timedelta(days=1))
    assert {wc.uuid for wc in found} == {wc.uuid for wc in parents}
    html = widget._build_workchain_table(found).value
    assert "paused" in html and "failed (exit 301)" in html and "finished OK" in html
    assert "FATAL: test &lt;reason&gt;" in html
    assert f"verdi process report {parents[-1].pk}" in html
    assert html.count("./view_calc.ipynb?pk=") == 1
    assert html.count("Continue with PDOS") == 1
    assert f"uuid={parents[0].uuid}&amp;analysis=pdos" in html


def test_entry_point_cells_compile_after_ipython_magic_expansion():
    from IPython.core.inputtransformer2 import TransformerManager

    transform = TransformerManager().transform_cell
    for notebook in Path(__file__).parents[1].glob("*.ipynb"):
        for cell in json.loads(notebook.read_text())["cells"]:
            if cell["cell_type"] == "code":
                compile(transform("".join(cell["source"])), str(notebook), "exec")


def test_upload_records_preserve_file_bytes():
    records = ({"name": "Si.psf", "content": memoryview(b"pseudopotential")},)
    assert list(uploaded_files(records)) == [("Si.psf", b"pseudopotential")]


def test_packaged_defaults_are_independent_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = read_protocols()
    second = read_protocols()
    first.clear()
    assert second
    assert not list(tmp_path.iterdir())


def test_comment_and_obsolete_callbacks_reload_by_uuid(aiida_profile):
    from aiida import orm

    from empasiesta_tools.widgets.comments import CommentsWidget
    from empasiesta_tools.widgets.obsolete import ObsoleteWidget

    node = orm.Dict({"fixture": True}).store()
    comments = CommentsWidget(workchain=node.uuid)
    assert comments.node_uuid == node.uuid
    assert not hasattr(comments, "node")
    comments.new_comment.value = "modern callback"
    comments.on_add_click()
    assert orm.load_node(node.uuid).base.comments.all()[0].content == "modern callback"
    obsolete = ObsoleteWidget(workchain=node.uuid)
    obsolete.on_obsolete_click()
    assert orm.load_node(node.uuid).base.extras.get("obsolete") is True


@pytest.fixture
def configured_submission(aiida_profile_clean, monkeypatch, request):
    import requests
    from empasiesta_tools import assistant

    monkeypatch.setattr(
        requests,
        "get",
        lambda *a, **k: pytest.fail(
            "Notebook initialization must not download pseudos"
        ),
    )
    notebook = Path(__file__).parents[1] / "submit_geometry_optimization.ipynb"
    query = getattr(request, "param", "")
    if query == "?assistant_session=test":
        monkeypatch.setattr(assistant, "handoff", lambda url: {"workflow": "neb"})
    scope = {
        "jupyter_notebook_url": "http://localhost/submit_geometry_optimization.ipynb" + query,
        "display": lambda *a, **k: None,
    }
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            source = "\n".join(
                line
                for line in source.splitlines()
                if not line.lstrip().startswith("%")
            )
            exec(compile(source, str(notebook), "exec"), scope)
    assert scope["code_input_widget"] is not None
    assert scope["structure_selector"] is not None
    from aiida import orm
    from aiida_pseudo.data.pseudo.psf import PsfData
    from aiida_pseudo.groups.family.pseudo import PseudoPotentialFamily
    from ase.build import bulk

    computer = orm.Computer(
        label="localhost",
        hostname="localhost",
        transport_type="core.local",
        scheduler_type="core.direct",
    ).store()
    computer.configure()
    computer.set_default_mpiprocs_per_machine(1)
    code = orm.InstalledCode(
        computer=computer,
        filepath_executable="/bin/true",
        default_calc_job_plugin="siesta.siesta",
        label="siesta-fixture",
    ).store()
    pseudo = PsfData(Path(__file__).parents[1] / "empasiesta_tools/nnin_gga_psf/Si.psf").store()
    family, _ = PseudoPotentialFamily.collection.get_or_create(label="Si_PBE_fixture")
    family.add_nodes([pseudo])
    scope["code_input_widget"].refresh()
    scope["code_input_widget"].value = code.uuid
    scope["structure_selector"].input_structure = orm.StructureData(
        ase=bulk("Si", "diamond", a=5.43)
    )
    editor = scope["pseudopotential_editor"]
    editor.mode.value = "existing"
    editor.refresh_families_button.click()
    editor.existing_family.value = family.label
    editor.apply_button.click()
    assert scope["protocol_registry"][scope["protocol"].value]["pseudo_family"] == family.label
    return scope, code.uuid, pseudo.uuid


def test_home_has_separate_submission_links():
    from start import get_start_widget

    html = get_start_widget("/apps/apps/siesta/", "/").value
    assert 'href="/apps/apps/siesta/submit_geometry_optimization.ipynb"' in html
    assert 'href="/apps/apps/siesta/submit_geometry_optimization.ipynb?workflow=neb"' in html
    assert 'href="/apps/apps/siesta/search.ipynb"' in html


def test_submission_notebook_initializes_on_supported_runtime(configured_submission):
    scope, code_uuid, pseudo_uuid = configured_submission
    assert scope["neb_form"] is None
    for name in ("relax_box", "props_drawer", "btn_preview", "btn_submit"):
        assert scope[name] in scope["ui"].children
    builder = scope["prepare_geometry_optimization"]()
    assert builder.code.uuid == code_uuid
    assert builder.pseudos["Si"].uuid == pseudo_uuid
    assert builder.metadata.label == "SIESTA_calc"


@pytest.mark.parametrize("configured_submission", ["?workflow=neb", "?assistant_session=test"], indirect=True)
def test_neb_page_is_dedicated_to_the_path(configured_submission):
    scope, _, _ = configured_submission
    form = scope["neb_form"]
    assert form in scope["ui"].children
    assert all(name not in scope for name in ("props_drawer", "btn_submit", "btn_preview"))
    advanced = scope["accordion"].children[0]
    parameters = advanced.children[advanced.titles.index("parameters")].children
    editable = {field.description for field in parameters if field.layout.display != "none"}
    assert "mesh-cutoff" in editable
    assert editable.isdisjoint({"SaveDOS", "Save-HS"})
    assert "relax_additions" not in advanced.titles
    if not hasattr(form, "replica_editor"):
        assert "Empa Surfaces" in form.value
        return

    def descendants(widget):
        yield widget
        for child in getattr(widget, "children", ()):
            yield from descendants(child)

    visible = list(descendants(form))
    assert visible.index(form.replica_editor.initial_row) < visible.index(scope["protocol"])
    for name in ("constraints", "spin_checkbox", "initial_moments", "vdw_widget", "kpoints_drawer",
                 "code_input_widget", "resources", "workflow_description"):
        assert scope[name] in visible
    for name in ("relax_box", "relax_mode", "dos_box", "bands_box", "charge_box", "output_accordion"):
        assert scope[name] not in visible
    assert sum(getattr(widget, "description", "") == "Submit SIESTA NEB" for widget in visible) == 1


@pytest.mark.parametrize("configured_submission", ["?workflow=neb"], indirect=True)
def test_show_opens_replica_viewer_even_for_same_pk(configured_submission):
    from aiida import orm
    from ase.build import bulk

    scope, _, _ = configured_submission
    form = scope["neb_form"]
    if not hasattr(form, "replica_editor"):
        pytest.skip("Requires the Surfaces replica editor")
    editor = form.replica_editor
    manager = scope["structure_selector"]
    outer = next(w for w in form.children if "Import structures, view replicas and fix atoms" in getattr(w, "titles", ()))
    inner = next(w for w in manager.children if "View structure" in getattr(w, "titles", ()))
    for row, a in ((editor.initial_row, 5.43), (editor.last_row, 5.5)):
        row.pk.value = orm.StructureData(ase=bulk("Si", "diamond", a=a, cubic=True)).store().pk
        for _ in range(2):
            outer.selected_index = inner.selected_index = None
            row.show.click()
            assert outer.selected_index == inner.selected_index == 0
            assert manager in outer.children[0].children
            assert manager.input_structure.pk == row.pk.value
            assert manager.viewer.displayed_structure.positions == pytest.approx(
                manager.input_structure.get_ase().positions
            )


def test_fixed_atoms_follow_structure_and_relaxation_mode(configured_submission):
    from aiida import orm
    from ase.build import bulk

    scope, _, _ = configured_submission
    manager = scope["structure_selector"]
    panel = scope["constraints"]
    block = "%block Geometry-Constraints"
    scope["relax_mode"].value = "atoms_only"
    manager.viewer.supercell = [2, 1, 1]
    manager.viewer.displayed_selection = [1, 3]
    panel.fix_button.click()
    assert panel.status.value == "Fixed atoms (1-based): 2"
    assert scope["prepare_geometry_optimization"]().parameters[block] == (
        "\natom 2\n%endblock Geometry-Constraints"
    )
    manager.viewer.displayed_selection = [2]
    panel.fix_button.click()
    assert panel.fdf_parameters()[block] == "\natom [1 -- 2]\n%endblock Geometry-Constraints"
    panel.release_button.click()
    assert panel.status.value == "Fixed atoms (1-based): 2"

    scope["relax_mode"].value = "no_relax"
    assert block not in scope["prepare_geometry_optimization"]().parameters.get_dict()
    scope["relax_mode"].value = "variable_cell"
    assert scope["prepare_geometry_optimization"]().parameters[block] == panel.fdf_parameters()[block]

    # Reordering sites of the same element invalidates the old indices.
    manager.structure = manager.structure[[1, 0]]
    assert panel.needs_selection
    assert scope["prepare_geometry_optimization"]() is None
    manager.viewer.displayed_selection = [0]
    panel.fix_button.click()
    assert panel.fdf_parameters()[block] == "\natom 1\n%endblock Geometry-Constraints"

    manager.input_structure = orm.StructureData(ase=bulk("Si", "diamond", a=5.50))
    assert panel.needs_selection
    panel.clear_button.click()
    assert block not in scope["prepare_geometry_optimization"]().parameters.get_dict()


def test_initial_moments_follow_spin_mode_and_unit_cell_sites(configured_submission, tmp_path, monkeypatch):
    import base64
    import re

    scope, _, _ = configured_submission
    manager = scope["structure_selector"]
    spin = scope["spin_checkbox"]
    panel = scope["initial_moments"]
    prepare = scope["prepare_geometry_optimization"]
    block = "%block DMInitSpin"
    assert panel.layout.display == "none"
    spin.value = True
    assert panel.layout.display != "none"
    assert block not in prepare().parameters.get_dict()

    manager.viewer.supercell = [2, 1, 1]
    manager.viewer.displayed_selection = [1, 3]
    panel.moment.value = -1.5
    panel.assign_button.click()
    scope["relax_mode"].value = "no_relax"
    assert prepare().parameters[block] == "\n2 -1.5\n%endblock DMInitSpin"
    manager.viewer.displayed_selection = [2]
    panel.moment.value = 0.0
    panel.assign_button.click()
    assert prepare().parameters[block].startswith("\n1 0.0\n")
    panel.moment.value = 1.5
    panel.assign_button.click()
    scope["relax_mode"].value = "atoms_only"
    assert prepare().parameters[block] == "\n1 1.5\n2 -1.5\n%endblock DMInitSpin"

    monkeypatch.chdir(tmp_path)
    rendered = []
    scope["display"] = rendered.append
    scope["preview_input"](None)
    encoded = re.search("base64,([^']+)'", rendered[-1].value)[1]
    fdf = base64.b64decode(encoded).decode().lower()
    assert re.search(r"%block dm\.?initspin\s*\n1 1\.5\n2 -1\.5\n%endblock dminitspin", fdf)

    panel.remove_button.click()
    assert prepare().parameters[block] == "\n2 -1.5\n%endblock DMInitSpin"
    spin.value = False
    assert block not in prepare().parameters.get_dict()
    manager.structure = manager.structure[[1, 0]]
    assert panel.needs_selection
    assert prepare() is not None
    spin.value = True
    assert prepare() is None
    panel.default_button.click()
    assert block not in prepare().parameters.get_dict()


def test_result_files_reload_the_current_calculation(aiida_profile, aiida_localhost):
    import io

    from aiida import orm
    from aiida.common import LinkType

    from empasiesta_tools.results import RetrievedFiles

    parent = orm.WorkChainNode(process_type="aiida.workflows:siesta.base").store()
    files = RetrievedFiles(parent.uuid)
    assert files.__dict__ == {"uuid": parent.uuid}
    for index in (1, 2):
        child = orm.CalcJobNode(
            computer=aiida_localhost, process_type="aiida.calculations:siesta.siesta"
        )
        child.base.links.add_incoming(
            parent, link_type=LinkType.CALL_CALC, link_label=f"iteration_{index}"
        )
        child.store()
        retrieved = orm.FolderData()
        retrieved.base.repository.put_object_from_filelike(
            io.StringIO(str(index)), "current.txt"
        )
        retrieved.base.links.add_incoming(
            child, link_type=LinkType.CREATE, link_label="retrieved"
        )
        retrieved.store()
        with files.open("current.txt") as stream:
            assert stream.read() == str(index)


def test_results_notebook_opens_without_optional_outputs(
    aiida_profile, aiida_localhost
):
    from aiida import orm
    from aiida.common import LinkType
    from ase.build import bulk

    structure = orm.StructureData(ase=bulk("Si", "diamond", a=5.43)).store()
    parent = orm.WorkChainNode(process_type="aiida.workflows:siesta.base")
    parent.base.links.add_incoming(
        structure, link_type=LinkType.INPUT_WORK, link_label="structure"
    )
    parent.store()
    parameters = orm.Dict({"E_Fermi": 0.0}).store()
    parameters.base.links.add_incoming(
        parent, link_type=LinkType.RETURN, link_label="output_parameters"
    )
    child = orm.CalcJobNode(
        computer=aiida_localhost, process_type="aiida.calculations:siesta.siesta"
    )
    child.base.links.add_incoming(
        parent, link_type=LinkType.CALL_CALC, link_label="iteration_1"
    )
    child.store()
    retrieved = orm.FolderData()
    retrieved.base.links.add_incoming(
        child, link_type=LinkType.CREATE, link_label="retrieved"
    )
    retrieved.store()
    notebook = Path(__file__).parents[1] / "view_calc.ipynb"
    scope = {
        "jupyter_notebook_url": f"http://localhost/view_calc.ipynb?uuid={parent.uuid}",
        "display": lambda *a, **k: None,
    }
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] == "code":
            source = "\n".join(
                line
                for line in "".join(cell["source"]).splitlines()
                if not line.lstrip().startswith("%")
            )
            exec(compile(source, str(notebook), "exec"), scope)
    assert scope["workchain_uuid"] == parent.uuid
    assert "workcalc" not in scope


def test_assistant_edits_native_draft_and_rejects_stale_revision(configured_submission):
    tools = pytest.importorskip("aiidalab_ai_assistant.tools")
    scope, code_uuid, _ = configured_submission
    adapter = scope["chat"]._factory()
    registry = tools.ToolRegistry()
    adapter.register(registry)
    before = registry.call("app_get_state", {})
    assert before["context"]["page"] == "workbench"
    assert "siesta_neb" not in before["context"]
    assert "relaxation" in before["fields"]
    assert "native_neb" not in before["fields"] and "neb_initial_pk" not in before["fields"]
    assert before["fields"]["code_uuid"] == code_uuid
    assert before["context"]["formula"].startswith("Si")
    assert not before["execution_actions"]
    reply = registry.call("app_update_draft", {
        "expected_revision": before["revision"], "fields": {"spin_polarized": True, "description": "Spin test"},
    })
    assert reply["state"]["fields"]["spin_polarized"]
    assert scope["workflow_description"].value == "Spin test"
    stale = registry.call("app_update_draft", {"expected_revision": before["revision"], "fields": {"spin_polarized": False}})
    assert "error" in stale and scope["spin_checkbox"].value
    state = registry.call("app_select_atoms", {"expected_revision": reply["state"]["revision"], "indices": [1]})["state"]
    result = registry.call("app_prepare_action", {"expected_revision": state["revision"], "action": "assign_starting_moment"})
    assert "1 1.0" in result["state"]["context"]["initial_spin_block"]["%block DMInitSpin"]


@pytest.mark.parametrize("configured_submission", ["?workflow=neb"], indirect=True)
def test_assistant_prepares_native_replica_rows(configured_submission):
    tools = pytest.importorskip("aiidalab_ai_assistant.tools")
    pytest.importorskip("surfaces_tools.widgets.inputs")
    from aiida import orm
    from ase.build import bulk

    scope, _, _ = configured_submission
    adapter = scope["chat"]._factory()
    registry = tools.ToolRegistry()
    adapter.register(registry)

    def draft(tool, **kwargs):
        state = registry.call("app_get_state", {})
        result = registry.call(tool, {"expected_revision": state["revision"], **kwargs})
        assert "error" not in result, result
        return result["state"]

    initial = registry.call("app_get_state", {})
    assert initial["context"]["page"] == "neb"
    capabilities = initial["context"]["siesta_neb"]
    assert capabilities["engine"] == "SIESTA/FLOS"
    assert capabilities["endpoints"] == "fixed"
    assert not capabilities["automatic_frame_alignment"]
    assert not capabilities["automatic_rotation_removal"]
    assert capabilities["image_evaluation"] == "sequential"
    assert capabilities["mpi_scope"] == "single image"
    assert not capabilities["initial_in_viewer"]
    for field in ("neb.optimize_endpoints", "neb.align_frames", "neb.rotate_frames",
                  "neb.replicas_per_group", "neb.replica_count", "neb.restart_from"):
        assert field not in initial["fields"]
        reply = registry.call("app_update_draft", {
            "expected_revision": initial["revision"],
            "fields": {"description": "invalid mixed edit", field: True},
        })
        assert "error" in reply
        assert registry.call("app_get_state", {})["revision"] == initial["revision"]
    assert "relaxation" not in initial["fields"] and "native_neb" not in initial["fields"]
    assert "neb_initial_pk" in initial["fields"]
    assert initial["fields"]["neb_climbing_after"] == 5
    assert initial["fields"]["neb_optimizer"] == "cg"
    assert initial["fields"]["neb_relax_endpoints"] is False
    state = draft("app_update_draft", fields={"neb_relax_endpoints": True})
    assert state["context"]["siesta_neb"]["relax_endpoints_before_neb"] is True
    assert state["context"]["siesta_neb"]["endpoints"] == "fixed"
    for method in ("fire", "lbfgs", "cg"):
        state = draft("app_update_draft", fields={"neb_optimizer": method})
        context = state["context"]["siesta_neb"]
        assert context["optimizer"] == method
        assert context["fire_may_hold_atom_1"] == (method == "fire")
    assert capabilities["first_climbing_iteration"] == 6
    for steps in (0, 2):
        state = draft("app_update_draft", fields={"neb_climbing_after": steps})
        assert state["context"]["siesta_neb"]["first_climbing_iteration"] == steps + 1
        assert state["fields"]["neb_climbing_after"] == steps
    a = orm.StructureData(ase=bulk("Si", "diamond", a=5.43)).store()
    b = a.clone()
    shifted = b.get_ase().positions
    shifted[0, 0] += 0.1
    b.reset_sites_positions(shifted.tolist())
    b.store()
    state = draft("app_update_draft", fields={
        "neb_initial_pk": a.pk, "neb_final_pk": b.pk, "neb_interpolated_images": 5,
    })
    assert state["context"]["siesta_neb"]["planned_images"] == 7
    state = draft("app_prepare_action", action="show_initial_replica")
    assert scope["structure_selector"].input_structure.uuid == a.uuid
    assert state["context"]["siesta_neb"]["initial_in_viewer"]
    draft("app_select_atoms", indices=[2])
    state = draft("app_prepare_action", action="fix_selected")
    assert state["context"]["fixed_sites_one_based"] == [2]
    state = draft("app_prepare_action", action="insert_after_initial")
    assert state["fields"]["neb_intermediate_1_pk"] == 0
    assert state["context"]["siesta_neb"]["planned_images"] == 13
    state = draft("app_update_draft", fields={"neb_interpolated_images": 2})
    assert state["context"]["siesta_neb"]["planned_images"] == 7
    state = draft("app_prepare_action", action="remove_intermediate_1")
    assert "neb_intermediate_1_pk" not in state["fields"]
    assert state["context"]["siesta_neb"]["planned_images"] == 4
    edited = scope["structure_selector"].structure.copy()
    edited.positions[0, 1] += 0.2
    scope["structure_selector"].structure = edited
    assert not registry.call("app_get_state", {})["context"]["siesta_neb"]["initial_in_viewer"]
    state = draft("app_update_draft", fields={"neb_initial_pk": b.pk, "neb_final_pk": a.pk})
    assert not state["context"]["siesta_neb"]["initial_in_viewer"]
    assert state["fields"]["neb_final_pk"] == a.pk
    assert not state["execution_actions"]


@pytest.mark.parametrize("configured_submission", ["?workflow=neb"], indirect=True)
def test_neb_submission_passes_optimizer_and_climbing_delay(configured_submission, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from aiida import orm
    from aiida_siesta.utils.neb_driver import script_optimizer
    from ase.build import bulk
    from empasiesta_tools.widgets import neb

    scope, _, _ = configured_submission
    form = scope["neb_form"]
    if not hasattr(form, "replica_editor"):
        pytest.skip("Requires the Surfaces replica editor")
    editor = form.replica_editor
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    editor.initial_row.pk.value = orm.StructureData(ase=atoms).store().pk
    atoms.positions[1, 0] += 0.1
    editor.last_row.pk.value = orm.StructureData(ase=atoms).store().pk
    editor.initial_row.show.click()
    submitted = []
    def capture(builder):
        submitted.append(builder)
        return SimpleNamespace(pk=1, uuid="test-only")

    monkeypatch.setattr(neb, "submit", capture)
    button = next(w for w in form.children if getattr(w, "description", "") == "Submit SIESTA NEB")
    optimizer = form.draft_fields["neb_optimizer"]
    assert optimizer.value == "cg"

    async def click_from_notebook():
        button.click()
        assert button.disabled
        await button.task
        assert not button.disabled

    for delay, method in ((0, "cg"), (2, "fire"), (5, "lbfgs")):
        optimizer.value = method
        warning = form.children[form.children.index(optimizer) + 1].value
        assert ("atom 1" in warning and "flos/optima/fire.lua" in warning) == (method == "fire")
        form.draft_fields["neb_climbing_after"].value = delay
        if method == "fire":
            asyncio.run(click_from_notebook())
        else:
            button.click()
        assert "SIESTA NEB 1" in form.children[-1].value, form.children[-1].value
        builder = submitted.pop()
        assert builder.climbing_after.value == delay
        assert script_optimizer(builder.neb_script) == method
        assert builder.starting_path.numsteps == 5
        assert "neb_climbing_after" in builder.neb_script.get_content()

    form.draft_fields["neb_relax_endpoints"].value = True
    button.click()
    assert "SIESTA NEB 1" in form.children[-1].value, form.children[-1].value
    parent = submitted.pop()
    assert parent.anchors["image_0"].pk == editor.initial_row.pk.value
    assert parent.anchors["image_1"].pk == editor.last_row.pk.value
    assert parent.intermediates.value == 3
    assert "starting_path" not in parent
    assert script_optimizer(parent.neb_script) == "lbfgs"
    from empasiesta_tools.neb_endpoints import endpoint_builder

    for role, structure in (("initial", parent.anchors["image_0"]), ("final", parent.anchors["image_1"])):
        relax = endpoint_builder(parent, structure, role)
        assert relax.structure.uuid == structure.uuid
        assert relax.code.uuid == parent.code.uuid
        assert relax.options.uuid == parent.options.uuid
        assert relax.kpoints.uuid == parent.kpoints.uuid
        assert relax.basis.uuid == parent.basis.uuid
        assert relax.max_walltime_restarts.uuid == parent.max_walltime_restarts.uuid
        assert relax.parameters["md-type-of-run"] == "CG"
        assert all(relax.parameters[k] == v for k, v in parent.parameters.get_dict().items())
