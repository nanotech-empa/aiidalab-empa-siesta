"""Replica editor and result viewer for the SIESTA native NEB workflow."""

import asyncio
from base64 import b64encode
from html import escape
from pathlib import Path

from aiida import orm
from aiida.engine import submit
from aiida_siesta.utils.neb_driver import OPTIMIZERS, script_optimizer
import ipywidgets as ipw
import numpy as np
import plotly.graph_objects as go
from plumpy import run_with_portal

from ..neb import NEB_TYPES, PREPARED_NEB, extract_neb_image, neb_builder, replica_structure, replica_xyz, saved_replicas

OPTIMIZER_LABELS = {"cg": "CG", "fire": "FIRE", "lbfgs": "L-BFGS"}
FIRE_WARNING = (
    '<div role="alert" style="border-left:4px solid #c47b17;padding:6px 12px">'
    '<b>FIRE can hold atom 1 in place.</b> In each moving image, FLOS 0.2.2 '
    'checks convergence first. If all atomic NEB forces are nonzero, it then '
    'sets the force on atom 1 to zero for that step, even without explicit constraints. '
    'Check the atom order before using FIRE. '
    '<a target="_blank" rel="noopener" href="https://github.com/siesta-project/flos/blob/'
    '756672a6d3437d65cfc094e24e28f390fe50e315/flos/optima/fire.lua#L229-L254">'
    'FLOS 0.2.2 source</a> · '
    '<a target="_blank" rel="noopener" href="https://github.com/siesta-project/flos/blob/'
    '756672a6d3437d65cfc094e24e28f390fe50e315/examples/neb_simple.lua#L59-L67">'
    'NEB example</a></div>'
)


def _run_from_widget(button, action, *args):
    """Run AiiDA calcfunctions from a Jupyter callback outside the cell's portal."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        action(*args)
    else:
        button.task = loop.create_task(run_with_portal(action, *args))


def submission_panel(manager, prepare, constraints, *, electronic_settings, job_settings):
    """Compose the native path page around the shared SIESTA inputs."""
    try:
        from surfaces_tools.widgets.inputs import NebWidget
    except ImportError:
        return ipw.HTML(
            "Install the Empa Surfaces app with its NEB replica editor to prepare this path."
        )
    if not hasattr(NebWidget, "validate_replicas"):
        return ipw.HTML(
            "Update the Empa Surfaces app to a version with the NEB replica editor."
        )
    # NGL measures its parent when mounted. Inside a collapsed accordion it
    # otherwise creates a zero-width canvas that stays blank after Show.
    contents = ipw.VBox()
    viewer = ipw.Accordion(
        [contents],
        titles=["Import structures, view replicas and fix atoms"],
        selected_index=None,
    )

    def mount_viewer(change):
        if change["new"] == 0 and not contents.children:
            contents.children = (manager, constraints)

    viewer.observe(mount_viewer, names="selected_index")

    def show_viewer(change):
        if change["new"] is not None:
            viewer.selected_index = 0

    manager.observe(show_viewer, names="input_structure")
    if manager.structure_node is not None:
        viewer.selected_index = 0

    class ReplicaEditor(NebWidget):
        def show_row(self, row):
            super().show_row(row)
            # Reopening the same PK need not emit an input_structure event.
            viewer.selected_index = 0
            for panel in manager.children:
                if isinstance(panel, ipw.Accordion) and "View structure" in panel.titles:
                    panel.selected_index = panel.titles.index("View structure")

    editor = ReplicaEditor()
    editor.structure_manager = manager
    relax_endpoints = ipw.Checkbox(
        description="Relax both endpoints with SIESTA before NEB",
        value=False,
        indent=False,
        layout={"width": "auto"},
    )
    endpoint_hint = ipw.HTML()

    def explain_endpoints(_=None):
        endpoint_hint.value = (
            "Run two fixed-cell CG relaxations in sequence using the electronic settings, fixed atoms "
            "and force tolerance below. After both pass, interpolate and start NEB automatically. "
            "Manually supplied intermediate structures are kept as initial guesses."
            if relax_endpoints.value else
            "Use the supplied endpoints as they are. Both stay fixed during NEB."
        )

    relax_endpoints.observe(explain_endpoints, names="value")
    explain_endpoints()
    style = {"description_width": "190px"}
    images = ipw.BoundedIntText(
        value=3,
        min=0,
        max=1000,
        description="Interpolated images per interval",
        style=style,
    )
    spring = ipw.FloatText(value=1.0, description="Spring (eV/Å²)", style=style)
    optimizer = ipw.Dropdown(
        description="NEB optimizer",
        options=[(OPTIMIZER_LABELS[key], key) for key in OPTIMIZERS],
        value="cg",
        style=style,
    )
    optimizer_hint = ipw.HTML()

    def explain_optimizer(_=None):
        optimizer_hint.value = {
            "cg": "Conjugate gradients with a Polak–Ribière update, Powell restart and L-BFGS line search.",
            "lbfgs": "Standalone L-BFGS with a separate history for each moving image.",
            "fire": FIRE_WARNING,
        }[optimizer.value]

    optimizer.observe(explain_optimizer, names="value")
    explain_optimizer()
    tolerance = ipw.FloatText(
        value=0.04, description="Force tolerance (eV/Å)", style=style
    )
    climbing_after = ipw.BoundedIntText(
        description="NEB steps before climbing", value=5, min=0, max=2**31 - 1, style=style
    )
    climbing_hint = ipw.HTML()

    def explain_climbing(_=None):
        delay = climbing_after.value
        climbing_hint.value = (
            f"Climbing starts at iteration <b>{delay + 1}</b> for eligible energy maxima. "
            "Use 0 to enable climbing immediately. Restarts keep the iteration count."
        )

    climbing_after.observe(explain_climbing, names="value")
    explain_climbing()
    retries = ipw.IntText(
        description="Automatic walltime restarts", value=5, style=style
    )
    threshold = ipw.Text(
        description="Barrier tolerance (eV)",
        placeholder="Optional · both directions",
        style=style,
        layout={"width": "390px", "max_width": "100%"},
    )
    flos = ipw.Text(
        description="FLOS directory on computer",
        style=style,
        placeholder="Leave empty to use the computer’s Lua module path",
        layout={"width": "95%"},
    )
    submit_button = ipw.Button(
        description="Submit SIESTA NEB",
        button_style="success",
        layout={"width": "auto", "align_self": "flex-start"},
    )
    status = ipw.HTML()

    def run():
        status.value = ""
        try:
            anchors = editor.validate_replicas()
            base = prepare()
            if base is None:
                raise ValueError(
                    "Check the structure, code and electronic settings above."
                )
            root = flos.value.strip()
            if not root and base.code.computer.transport_type == "core.local":
                local = Path.home() / "opt/flos-0.2.2"
                if local.is_dir():
                    root = str(local)
            builder = neb_builder(
                base,
                anchors,
                images.value,
                spring.value,
                tolerance.value,
                root,
                constraints.fdf_parameters(),
                constraints.fixed_indices,
                retries.value,
                float(threshold.value) if threshold.value.strip() else None,
                climbing_after=climbing_after.value,
                optimizer=optimizer.value,
                relax_endpoints=relax_endpoints.value,
            )
            node = submit(builder)
            status.value = f'<a target="_blank" href="./view_neb.ipynb?uuid={node.uuid}">SIESTA NEB {node.pk}</a>'
        except Exception as exc:
            status.value = escape(str(exc))
        finally:
            submit_button.disabled = False

    def submit_selected(_):
        if not submit_button.disabled:
            submit_button.disabled = True
            _run_from_widget(submit_button, run)

    submit_button.on_click(submit_selected)
    form = ipw.VBox(
        [
            ipw.HTML("<h2>Replicas</h2>"),
            ipw.HTML(
                "Enter structure PKs or use <b>From viewer</b>. Keep the same atom order, cell and "
                "periodic images. Use <b>+</b> to add intermediate structures."
            ),
            editor.initial_row,
            editor.rows_box,
            editor.last_row,
            relax_endpoints,
            endpoint_hint,
            images,
            ipw.HTML(
                "Use zero for a fully specified path. Click <b>Show</b> on the initial replica "
                "before setting constraints, spin or pseudopotentials."
            ),
            viewer,
            ipw.HTML("<h2>Path optimization</h2>"),
            optimizer,
            optimizer_hint,
            spring,
            tolerance,
            climbing_after,
            climbing_hint,
            retries,
            threshold,
            ipw.HTML(
                "Leave barrier tolerance empty to require force convergence. At walltime, a tolerance "
                "allows acceptance after three stable profiles in both directions with an active climbing image."
            ),
            ipw.HTML("<h2>Electronic settings for all replicas</h2>"),
            electronic_settings,
            ipw.HTML("<h2>Code and resources</h2>"),
            job_settings,
            ipw.Accordion([flos], titles=["FLOS path override"], selected_index=None),
            submit_button,
            status,
        ]
    )
    form.replica_editor = editor
    form.draft_fields = {
        "neb_initial_pk": editor.initial_row.pk, "neb_final_pk": editor.last_row.pk,
        "neb_interpolated_images": images, "neb_spring_ev_ang2": spring, "neb_force_tol_ev_ang": tolerance,
        "neb_climbing_after": climbing_after,
        "neb_optimizer": optimizer,
        "neb_relax_endpoints": relax_endpoints,
        "neb_walltime_restarts": retries, "neb_barrier_tol_ev": threshold,
    }
    return form


def _xyz_download(path, index=None):
    label = "path" if index is None else f"image {index}"
    filename = f"siesta-neb-{path.pk}-{label.replace(' ', '-')}.xyz"
    data = b64encode(replica_xyz(path, index).encode()).decode("ascii")
    return (
        f'<a download="{filename}" href="data:application/octet-stream;base64,{data}">'
        f'Download {label} (.xyz)</a>'
    )


def _prepared_result(parent):
    """Show preparation links while waiting and reuse the native viewer when ready."""
    from aiida.common.links import LinkType

    children = {
        link.link_label: link.node
        for link in parent.base.links.get_outgoing(link_type=LinkType.CALL_WORK).all()
    }
    refs = {}
    lines = []
    for role, index in (("initial", 0), ("final", len(parent.inputs.anchors) - 1)):
        original = parent.inputs.anchors[f"image_{index}"]
        relax = children.get(f"relax_{role}")
        info = {"original_pk": original.pk, "original_uuid": original.uuid}
        line = f"{role.capitalize()} endpoint · PK {original.pk}"
        if relax is None:
            line += " · not started"
        else:
            state = "paused" if relax.paused else relax.process_state.value
            info.update(workflow_pk=relax.pk, workflow_uuid=relax.uuid, state=state)
            line += f" · CG {relax.pk} ({state})"
            if relax.paused:
                line += f" · {escape(relax.process_status or 'Inspect this relaxation before resuming.')}"
            if f"relaxed_{role}" in parent.outputs:
                result = parent.outputs[f"relaxed_{role}"]
                info.update(relaxed_pk=result.pk, relaxed_uuid=result.uuid)
                line += (f' → <a target="_blank" rel="noopener" href="./export_structure.ipynb?uuid={result.uuid}">'
                         f'PK {result.pk} · View &amp; export</a>')
        lines.append(line)
        refs[role] = info
    native = children.get("neb")
    if native is None:
        state = "paused" if parent.paused else parent.process_state.value
        message = parent.exit_message or parent.process_status or "Reload to check progress."
        widget = ipw.HTML(f"<b>Endpoint preparation · {state}</b><br>{escape(message)}")
        widget.checkpoint_summary = {
            "state": state, "message": message, "neb_optimizer": script_optimizer(parent.inputs.neb_script)
        }
    else:
        widget = result_widget(native.uuid)
        lines.append(f"Native NEB {native.pk} · Starting path {native.inputs.starting_path.pk}")
        widget.checkpoint_summary["native_uuid"] = native.uuid
    target = widget if isinstance(widget, ipw.HTML) else widget.children[0]
    target.value += "<br>" + "<br>".join(lines)
    widget.checkpoint_summary.update(process_uuid=parent.uuid, endpoint_relaxations=refs)
    return widget


def result_widget(identifier):
    from aiidalab_widgets_base.viewers import StructureDataViewer

    work = orm.load_node(identifier)
    if work.process_type == PREPARED_NEB:
        return _prepared_result(work)
    if work.process_type not in NEB_TYPES:
        raise ValueError("Select a native SIESTA NEB WorkChain.")
    optimizer = script_optimizer(work.inputs.neb_script) if "neb_script" in work.inputs else None
    method = f" · Optimizer {OPTIMIZER_LABELS[optimizer]}" if optimizer else ""
    warning = FIRE_WARNING if optimizer == "fire" else ""
    segments = sorted(
        (
            n
            for n in work.called
            if isinstance(n, orm.CalcFunctionNode)
            and n.process_label == "assess_segment"
            and "status" in n.outputs
        ),
        key=lambda n: n.pk,
    )
    detail = ""
    if segments:
        info = segments[-1].outputs.status.get_dict()
        if "reason" in info:
            detail = escape(info["reason"])
    valid = [segment for segment in segments if "path" in segment.outputs]
    if "neb_output_package" in work.outputs:
        path = work.outputs.neb_output_package
    elif valid:
        path = valid[-1].outputs.path
    else:
        state = "paused" if work.paused else work.process_state.value
        widget = ipw.HTML(
            f"NEB {work.pk} · {escape(state)}{method} · "
            f"{detail or escape(work.process_status or work.exit_message or 'Reload to check progress.')}"
            f"{warning}"
        )
        widget.checkpoint_summary = {"process_uuid": work.uuid, "state": state, "neb_optimizer": optimizer,
                                     "message": info["reason"] if detail else work.process_status or work.exit_message}
        return widget
    path_uuid = path.uuid
    jobs = [node for node in work.called if isinstance(node, orm.CalcJobNode)]
    converged = False
    if valid:
        decision = valid[-1].outputs.status.get_dict()
        converged = decision["native_converged"]
    elif jobs:
        job = max(jobs, key=lambda n: n.pk)
        repo = job.outputs.retrieved.base.repository
        name = job.get_option("output_filename")
        if name in repo.list_object_names():
            with repo.open(name, mode="rb") as stream:
                converged = any(b"LUA/NEB complete" in line for line in stream)
    energies = path.get_array("energies")
    distance = path.get_array("reaction_coordinates")
    forces = path.get_array("max_force")
    forward, reverse = energies.max() - energies[[0, -1]]
    state = (
        "Converged"
        if converged
        else "Last recorded iteration · convergence unconfirmed"
    )
    monitor = []
    diagnosis = ""
    if valid:
        if work.is_finished_ok and decision["barrier_stable"] and not converged:
            state = "Accepted at walltime by barrier stability · native force convergence unconfirmed"
        elif not work.is_terminated:
            state = (
                "Paused" if work.paused else "Running"
            ) + " · last verified checkpoint"
        elif not work.is_finished_ok:
            state = "Incomplete · last verified checkpoint"
        diagnosis = f"<br>{len(jobs)} calculation attempts"
        if "climbing_images" in decision:
            if decision["step"] <= decision["ci_after"]:
                phase = f"Ordinary NEB · climbing enabled at iteration {decision['ci_after'] + 1}"
            elif decision["climbing_images"]:
                phase = "Climbing image indices: " + ", ".join(map(str, decision["climbing_images"]))
            else:
                phase = "Climbing enabled · no qualifying energy maximum"
            diagnosis += f"<br>{phase}"
        if decision["ranges_ev"]:
            d1, d2 = decision["ranges_ev"]
            diagnosis += f"<br>Last three eligible profiles · forward / reverse range: {d1:.5g} / {d2:.5g} eV"
        else:
            diagnosis += f"<br>{len(decision['window_ev'])} of 3 eligible profiles"
        if decision["threshold_ev"] is not None:
            diagnosis += f" · tolerance {decision['threshold_ev']:.5g} eV"
        if int(np.argmax(energies)) in (0, len(energies) - 1):
            diagnosis += "<br>The highest sampled energy is at an endpoint."
        if work.paused:
            diagnosis += f"<br>{escape(work.process_status or '')}"
        if detail:
            diagnosis += f"<br>{detail}"
        history = go.FigureWidget()
        for i, label in enumerate(("Forward", "Reverse")):
            for j, segment in enumerate(valid):
                data = segment.outputs.status.get_dict()
                history.add_scatter(
                    x=list(range(data["first_step"], data["step"] + 1)),
                    y=[row[i] for row in data["barriers_ev"]],
                    mode="lines+markers",
                    legendgroup=label,
                    name=label,
                    showlegend=j == 0,
                    line={"color": ("#24598e", "#c65f25")[i]},
                    hovertemplate=f"Attempt {j + 1} · iteration %{{x}} · %{{y:.5f}} eV<extra>{label}</extra>",
                )
        history.update_layout(
            xaxis_title="FLOS iteration", yaxis_title="Sampled barrier (eV)", height=300
        )
        monitor.append(history)
    status = ipw.HTML(
        f"<b>{state}</b> · {path.numsteps} images · {path.base.attributes.get('neb_iterations')} iterations"
        f"{method}"
        f"<br>Sampled barrier from initial / final image: {forward:.4f} / {reverse:.4f} eV"
        f"<br>Maximum internal-image force: {max(forces[1:-1]):.4f} eV/Å{diagnosis}{warning}"
    )
    graph = go.FigureWidget(
        go.Scatter(x=distance, y=energies - energies[0], mode="lines+markers")
    )
    graph.update_layout(
        xaxis_title="Reaction coordinate (Å)",
        yaxis_title="E − E(initial) (eV)",
        height=340,
    )
    image = ipw.IntSlider(
        description="Image", min=0, max=path.numsteps - 1, continuous_update=False
    )
    viewer = StructureDataViewer()
    selected_replica = ipw.HTML(layout=ipw.Layout(margin="0 0 0 10px"))
    replicas = saved_replicas(path)
    download_path = ipw.HTML(_xyz_download(path))
    download_image = ipw.HTML(layout=ipw.Layout(margin="0 14px"))
    save = ipw.Button(icon="database", button_style="warning", layout={"width": "auto"})
    notice = ipw.HTML()
    previews = []

    def replica_link(index):
        ref = replicas.get(index)
        if not ref:
            return ""
        return (
            f'<a href="./export_structure.ipynb?uuid={ref["uuid"]}" target="_blank" '
            f'rel="noopener">PK {ref["pk"]} · View &amp; export</a>'
        )

    def update_actions():
        index = image.value
        selected_replica.value = replica_link(index)
        save.description = f"Save image {index} in AiiDA"
        save.layout.display = "none" if index in replicas else ""
        notice.value = (
            "" if index in replicas else
            f"<b>Saving image {index}</b> creates a permanent StructureData node in AiiDA. "
            "Preview and Extended XYZ downloads leave the database unchanged."
        )

    def show(_=None):
        traj = orm.load_node(path_uuid)
        viewer.structure = replica_structure(traj, image.value).get_ase()
        download_image.value = _xyz_download(traj, image.value)
        update_actions()
        graph.data[0].marker.size = [
            13 if idx == image.value else 7 for idx in range(traj.numsteps)
        ]

    image.observe(show, names="value")
    show()
    overview = ipw.HTML()
    thumbnails = ipw.Button(
        description="Show replica overview", layout={"width": "auto"}
    )

    def show_overview(_):
        try:
            from surfaces_tools.utils import ase_to_thumbnail
        except ImportError:
            overview.value = "Install Empa Surfaces for the replica thumbnail overview."
            return
        if not previews:
            traj = orm.load_node(path_uuid)
            previews.extend([
                ase_to_thumbnail(replica_structure(traj, i).get_ase())
                for i in range(traj.numsteps)
            ])
        cards = []
        for i, thumbnail in enumerate(previews):
            cards.append(
                f'<figure><img width="140" alt="Image {i}" src="data:image/png;base64,{thumbnail}">'
                f"<figcaption>Image {i} · {energies[i] - energies[0]:.4f} eV<br>"
                f"{replica_link(i)}</figcaption></figure>"
            )
        overview.value = '<div style="display:flex;flex-wrap:wrap">' + "".join(cards) + "</div>"

    def store_image(index):
        try:
            traj = orm.load_node(path_uuid)
            # A different viewer may have already saved this image.
            replicas.update(saved_replicas(traj))
            if index not in replicas:
                structure = extract_neb_image(traj, orm.Int(index))
                replicas[index] = {"pk": structure.pk, "uuid": structure.uuid}
            update_actions()
            if previews:
                show_overview(None)
        except Exception as exc:
            notice.value = f"Could not save image {index}. {escape(str(exc))}"
        finally:
            save.disabled = False
            image.disabled = False

    def save_selected(_):
        if save.disabled:
            return
        image.disabled = save.disabled = True
        _run_from_widget(save, store_image, image.value)

    save.on_click(save_selected)
    thumbnails.on_click(show_overview)
    selection = ipw.HBox(
        [image, download_image, download_path, save, selected_replica],
        layout=ipw.Layout(flex_flow="row wrap", align_items="center"),
    )
    widget = ipw.VBox(
        [status, graph, selection, notice, viewer, *monitor, thumbnails, overview]
    )
    widget.image_slider = image
    widget.replica_link = selected_replica
    widget.save_replica = save
    widget.download_replica = download_image
    widget.download_path = download_path
    widget.structure_viewer = viewer
    widget.checkpoint_summary = {
        "process_uuid": work.uuid, "path_uuid": path_uuid, "state": state,
        "saved_replicas": replicas,
        "neb_optimizer": optimizer,
        "attempts": len(jobs), "iteration": path.base.attributes.get("neb_iterations"),
        "barrier_forward_ev": float(forward), "barrier_reverse_ev": float(reverse),
        "max_internal_force_ev_ang": float(max(forces[1:-1])),
        "highest_energy_at_endpoint": int(np.argmax(energies)) in (0, len(energies) - 1),
    }
    if valid:
        widget.checkpoint_summary.update(
            ranges_ev=decision["ranges_ev"], threshold_ev=decision["threshold_ev"],
            climbing_after=decision.get("ci_after"), climbing_images=decision.get("climbing_images"),
            native_force_converged=converged, latest_assessment=segments[-1].outputs.status.uuid,
            checkpoint_assessment=valid[-1].outputs.status.uuid,
        )
    return widget
