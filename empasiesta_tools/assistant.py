"""Shared AiiDAlab chat bound to the visible SIESTA page."""

from pathlib import PurePosixPath
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import UUID

import ipywidgets as ipw


def app_id(url):
    return PurePosixPath(urlsplit(url).path).parent.name or "siesta"


def handoff(url):
    """Read only a conversation selection addressed to this notebook and profile."""
    page = urlsplit(url)
    sid = parse_qs(page.query).get("assistant_session", [None])[0]
    if not sid:
        return {}
    try:
        from aiidalab_ai_assistant.operations import profile_name
        from aiidalab_ai_assistant.sessions import SessionStore
    except ModuleNotFoundError as exc:
        if exc.name == "aiidalab_ai_assistant":
            return {}
        raise
    try:
        settings = SessionStore().settings(str(UUID(sid)))
    except ValueError:
        return {}
    selection = settings.get("selection", {})
    if (
        settings.get("profile") not in (None, profile_name())
        or selection.get("app") != app_id(url)
        or selection.get("notebook") != PurePosixPath(page.path).name
    ):
        return {}
    return {**selection, "assistant_session": sid}


def history_link(selection):
    """Open the selected native viewer from History, including the requested analysis."""
    from aiida import orm
    from aiida.common.exceptions import NotExistent
    from .neb import NEB_TYPES

    identifier = selection.get("process_uuid")
    if not identifier:
        return None
    try:
        node = orm.load_node(uuid=str(UUID(identifier)))
    except (ValueError, NotExistent):
        return None
    workflow = selection.get("workflow")
    query = {"uuid": node.uuid, "assistant_session": selection["assistant_session"]}
    if not isinstance(node, orm.ProcessNode):
        return None
    if node.process_type in NEB_TYPES:
        if workflow not in ("history", "neb_results"):
            return None
        notebook = "view_neb.ipynb"
    elif (
        isinstance(node, orm.WorkChainNode)
        and node.is_finished_ok
        and node.process_type
        in ("aiida.workflows:siesta.base", "aiida.workflows:siesta.recovery")
        and workflow in ("history", "results", "pdos", "bands", "stm")
    ):
        notebook = "view_calc.ipynb"
        if workflow in ("pdos", "bands", "stm"):
            query["analysis"] = workflow
    else:
        return None
    return f"./{notebook}?{urlencode(query)}"


def _neb_context(form, manager):
    """Describe the SIESTA path without reading CP2K defaults from the shared editor."""
    editor = form.replica_editor
    intervals = len(editor.replica_rows) + 1
    images = form.draft_fields["neb_interpolated_images"].value
    # Show can load an identical geometry without changing structure_node.
    # Editing the geometry can in turn leave input_structure unchanged.
    source = manager.input_structure
    initial_pk = editor.initial_row.pk.value
    return {
        "engine": "SIESTA/FLOS",
        "optimizer": form.draft_fields["neb_optimizer"].value,
        "fire_may_hold_atom_1": form.draft_fields["neb_optimizer"].value == "fire",
        "endpoints": "fixed",
        "relax_endpoints_before_neb": form.draft_fields["neb_relax_endpoints"].value,
        "automatic_frame_alignment": False,
        "automatic_rotation_removal": False,
        "image_evaluation": "sequential",
        "mpi_scope": "single image",
        "planned_images": 1 + intervals * (1 + images),
        "first_climbing_iteration": form.draft_fields["neb_climbing_after"].value + 1,
        "initial_in_viewer": (
            initial_pk > 0
            and getattr(source, "pk", None) == initial_pk
            and bool(manager.structure == source.get_ase())
        ),
    }


def workbench_adapter(
    url,
    *,
    manager,
    protocol,
    relaxation,
    spin,
    moments,
    constraints,
    description,
    code,
    resources,
    neb_form=None,
):
    from aiidalab_ai_assistant.guided import GuidedFormAdapter
    from aiidalab_ai_assistant.structures import StructureTools

    if neb_form is not None and not hasattr(neb_form, "replica_editor"):
        # A missing or incompatible Surfaces installation shows only a notice.
        return ResultAdapter(url, "neb", lambda: {"unavailable": neb_form.value})

    structure = StructureTools(manager)

    def fields():
        result = {
            "description": description,
            "protocol": protocol,
            "spin_polarized": spin,
            "code_uuid": code.code_select_dropdown,
            "nodes": resources.nodes_widget,
            "tasks_per_node": resources.tasks_per_node_widget,
            "threads_per_task": resources.threads_per_task_widget,
            "walltime": resources.walltime_widget,
        }
        if spin.value:
            result["starting_moment_muB"] = moments.moment
        if neb_form is None:
            result["relaxation"] = relaxation
        else:
            result.update(neb_form.draft_fields)
            for i, row in enumerate(neb_form.replica_editor.replica_rows, 1):
                result[f"neb_intermediate_{i}_pk"] = row.pk
        return result

    def context():
        source = manager.structure_node
        result = {
            "page": "neb" if neb_form is not None else "workbench",
            **structure.context(),
            "structure_uuid": source.uuid
            if source is not None and source.is_stored
            else None,
            "fixed_sites_one_based": [i + 1 for i in constraints.fixed_indices],
            "constraints_need_selection": constraints.needs_selection,
            "initial_spin_needs_selection": moments.needs_selection,
            "initial_spin_block": moments.fdf_parameters()
            if not moments.needs_selection
            else {},
        }
        if neb_form is not None:
            result["siesta_neb"] = _neb_context(neb_form, manager)
        return result

    def buttons():
        result = {}
        if neb_form is not None or relaxation.value != "no_relax":
            result.update(
                fix_selected=constraints.fix_button,
                release_selected=constraints.release_button,
                clear_constraints=constraints.clear_button,
            )
        if neb_form is not None:
            editor = neb_form.replica_editor
            result.update(
                show_initial_replica=editor.initial_row.show,
                insert_after_initial=editor.initial_row.insert,
            )
            for i, row in enumerate(editor.replica_rows, 1):
                result[f"insert_after_intermediate_{i}"] = row.insert
                result[f"remove_intermediate_{i}"] = row.remove
        if spin.value:
            result.update(
                assign_starting_moment=moments.assign_button,
                remove_starting_moment=moments.remove_button,
                use_default_moments=moments.default_button,
            )
        return result

    return GuidedFormAdapter(
        app_id(url),
        fields,
        context=context,
        draft_buttons=buttons,
        structure_tools=structure,
    )


class ResultAdapter:
    """Supply the UUID and evidence shown on this page even if the chat selection changes."""

    def __init__(self, url, page, context):
        self.app_id = app_id(url)
        self.page = page
        self._context = context
        self.selected_process_uuid = None
        self.dispatch = lambda callback: callback()

    def select_process(self, process_uuid):
        self.selected_process_uuid = str(UUID(process_uuid))

    def context(self):
        return self.dispatch(
            lambda: {
                "app": self.app_id,
                "page": self.page,
                "selected_process_uuid": self.selected_process_uuid,
                **self._context(),
            }
        )

    def register(self, registry):
        from aiidalab_ai_assistant.tools import object_schema

        registry.add(
            "app_get_state",
            "Read the visible SIESTA page and its result identifiers.",
            object_schema(),
            self.context,
        )


class ChatPanel(ipw.Accordion):
    """Start the shared panel on first opening, including on installations without chat."""

    def __init__(self, adapter_factory):
        super().__init__(
            children=[ipw.Label()], selected_index=None, titles=("AI assistant",)
        )
        self._factory = adapter_factory
        self.observe(self._open, names="selected_index")

    def _open(self, change):
        if change["new"] is None or self._factory is None:
            return
        try:
            from aiidalab_ai_assistant import AssistantPanel
        except ModuleNotFoundError as exc:
            if exc.name != "aiidalab_ai_assistant":
                raise
            child = ipw.Label(
                "Install the shared AiiDAlab AI Assistant to enable chat."
            )
        else:
            child = AssistantPanel(adapter=self._factory())
        (old,) = self.children
        self.children = (child,)
        self._factory = None
        old.close()

    def close(self):
        for child in getattr(self, "children", ()):
            child.close()
        super().close()
