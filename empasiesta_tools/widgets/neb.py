"""Replica editor and result viewer for the SIESTA native NEB workflow."""

from html import escape
from pathlib import Path

from aiida import orm
from aiida.engine import submit
import ipywidgets as ipw
import numpy as np
import plotly.graph_objects as go

from ..neb import neb_builder


def submission_panel(manager, prepare, constraints):
    try:
        from surfaces_tools.widgets.inputs import NebWidget
    except ImportError:
        return ipw.HTML(
            "Install the Empa Surfaces app with its NEB replica editor to prepare this path."
        )
    editor = NebWidget()
    editor.structure_manager = manager
    style = {"description_width": "initial"}
    images = ipw.BoundedIntText(
        value=3,
        min=0,
        max=1000,
        description="Interpolated images per interval",
        style=style,
    )
    spring = ipw.FloatText(value=1.0, description="Spring (eV/Å²)", style=style)
    tolerance = ipw.FloatText(
        value=0.04, description="Force tolerance (eV/Å)", style=style
    )
    steps = ipw.IntText(
        value=500, description="Maximum SIESTA geometry evaluations", style=style
    )
    flos = ipw.Text(
        description="FLOS directory on computer",
        style=style,
        placeholder="Leave empty to use the computer’s Lua module path",
    )
    submit_button = ipw.Button(description="Submit SIESTA NEB", button_style="success")
    status = ipw.HTML()

    def run(_):
        submit_button.disabled = True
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
                steps.value,
                root,
                constraints.fdf_parameters(),
                constraints.fixed_indices,
            )
            node = submit(builder)
            status.value = f'<a target="_blank" href="./view_neb.ipynb?uuid={node.uuid}">SIESTA NEB {node.pk}</a>'
        except Exception as exc:
            status.value = escape(str(exc))
        finally:
            submit_button.disabled = False

    submit_button.on_click(run)
    return ipw.VBox(
        [
            ipw.HTML(
                "Choose endpoints with matching site order and cell. Use consistent periodic images "
                "for Cartesian interpolation. Load the initial replica in the main viewer for submission."
            ),
            editor.initial_row,
            editor.rows_box,
            editor.last_row,
            images,
            spring,
            tolerance,
            steps,
            flos,
            submit_button,
            status,
        ]
    )


def result_widget(identifier):
    from aiidalab_widgets_base.viewers import StructureDataViewer
    from aiida.orm.nodes.data.structure import Kind

    work = orm.load_node(identifier)
    if work.process_type != "aiida.workflows:siesta.baseneb":
        raise ValueError("Select a native SIESTA NEB WorkChain.")
    if "neb_output_package" not in work.outputs:
        return ipw.HTML(
            f"NEB {work.pk} · {escape(work.process_state.value)} · {escape(work.exit_message or 'Reload to check progress.')}"
        )
    path = work.outputs.neb_output_package
    path_uuid = path.uuid
    jobs = [node for node in work.called if isinstance(node, orm.CalcJobNode)]
    converged = False
    if jobs:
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
    status = ipw.HTML(
        f"<b>{state}</b> · {path.numsteps} images · {path.base.attributes.get('neb_iterations')} iterations"
        f"<br>Sampled barrier from initial / final image: {forward:.4f} / {reverse:.4f} eV"
        f"<br>Maximum internal-image force: {max(forces[1:-1]):.4f} eV/Å"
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

    def show(_=None):
        traj = orm.load_node(path_uuid)
        kinds = [Kind(raw=k) for k in traj.base.attributes.get("kinds")]
        atoms = traj.get_step_structure(image.value, custom_kinds=kinds).get_ase()
        viewer.structure = atoms
        graph.data[0].marker.size = [
            13 if idx == image.value else 7 for idx in range(traj.numsteps)
        ]

    image.observe(show, names="value")
    show()
    overview = ipw.Output()
    thumbnails = ipw.Button(
        description="Show replica overview", layout={"width": "auto"}
    )

    def show_overview(_):
        from IPython.display import display

        with overview:
            overview.clear_output(wait=True)
            try:
                from surfaces_tools.utils import ase_to_thumbnail
            except ImportError:
                print("Install Empa Surfaces for the replica thumbnail overview.")
                return
            traj = orm.load_node(path_uuid)
            kinds = [Kind(raw=k) for k in traj.base.attributes.get("kinds")]
            cards = []
            for i in range(traj.numsteps):
                atoms = traj.get_step_structure(i, custom_kinds=kinds).get_ase()
                thumbnail = ase_to_thumbnail(atoms)
                cards.append(
                    f'<figure><img width="140" src="data:image/png;base64,{thumbnail}">'
                    f"<figcaption>Image {i} · {energies[i] - energies[0]:.4f} eV</figcaption></figure>"
                )
            display(
                ipw.HTML(
                    '<div style="display:flex;flex-wrap:wrap">'
                    + "".join(cards)
                    + "</div>"
                )
            )

    thumbnails.on_click(show_overview)
    return ipw.VBox([status, graph, image, viewer, thumbnails, overview])
