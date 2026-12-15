"""Build the native SIESTA/FLOS NEB from ordered AiiDA structures."""

from io import StringIO
from pathlib import Path

from aiida import orm
from aiida.engine import calcfunction
from aiida.orm.nodes.data.structure import Kind
from aiida.plugins import WorkflowFactory
from aiida_siesta.utils.neb_driver import neb_script
from ase.io import write
import numpy as np

from .pdos import fdf_key

PREPARED_NEB = "aiida.workflows:siesta_app.neb"
NEB_TYPES = ("aiida.workflows:siesta.baseneb", "aiida.workflows:siesta.neb_recovery", PREPARED_NEB)


def replica_structure(path, index):
    """Read one NEB image with the species definitions used by SIESTA."""
    if not 0 <= index < path.numsteps:
        raise ValueError("Select an image in this NEB path.")
    kinds = [Kind(raw=raw) for raw in path.base.attributes.get("kinds")]
    return path.get_step_structure(index, custom_kinds=kinds)


def replica_xyz(path, index=None):
    """Write one image or the full ordered path as extended XYZ, without storing nodes."""
    atoms = replica_structure(path, 0 if index is None else index).get_ase()
    atoms.new_array("kind_name", np.array(path.symbols))
    data = StringIO()
    if index is None:
        # All images share the same ordered species. Read the arrays only once.
        positions = path.get_array("positions")
        cells = path.get_array("cells")
    for i in range(path.numsteps) if index is None else (index,):
        if index is None:
            atoms.set_cell(cells[i])
            atoms.set_positions(positions[i])
        atoms.info["neb_image"] = i
        write(data, atoms, format="extxyz", write_results=False)
    return data.getvalue()


@calcfunction
def extract_neb_image(trajectory: orm.TrajectoryData, index: orm.Int) -> orm.StructureData:
    """Record the source path and image index for one user-requested geometry."""
    structure = replica_structure(trajectory, index.value)
    structure.label = f"SIESTA NEB image {index.value}"
    return structure


def saved_replicas(path):
    """Find previously saved images of this exact checkpoint, including after reopening."""
    refs = {}
    process_type = extract_neb_image.process_class.build_process_type()
    outgoing = path.base.links.get_outgoing(node_class=orm.CalcFunctionNode, link_label_filter="trajectory")
    for calc in sorted(outgoing.all_nodes(), key=lambda node: node.pk):
        if calc.process_type == process_type and calc.is_finished_ok and "result" in calc.outputs:
            structure = calc.outputs.result
            refs.setdefault(calc.inputs.index.value, {"pk": structure.pk, "uuid": structure.uuid})
    return refs


def validate_pair(first, other):
    from surfaces_tools.widgets.inputs import (
        compare_replica_cells,
        validate_replica_pair,
    )

    if not all(isinstance(node, orm.StructureData) for node in (first, other)):
        raise ValueError("Select StructureData replicas to preserve their atom kinds.")
    a, b = first.get_ase(), other.get_ase()
    ok, reason = validate_replica_pair(a, b)
    if not ok:
        raise ValueError(reason)
    difference = compare_replica_cells(a, b)
    if difference:
        raise ValueError(
            f"SIESTA requires a fixed cell and boundary conditions ({difference})."
        )
    if [s.kind_name for s in first.sites] != [s.kind_name for s in other.sites] or {
        k.name: k.get_raw() for k in first.kinds
    } != {k.name: k.get_raw() for k in other.kinds}:
        raise ValueError("Replica kinds and site order must match.")


@calcfunction
def starting_path(intermediates, **anchors):
    """Use the Cartesian interpolation shared with the CP2K replica editor."""
    from surfaces_tools.widgets.inputs import interpolate_replicas

    nodes = [anchors[f"image_{index}"] for index in range(len(anchors))]
    count = intermediates.value
    if len(nodes) < 2 or count < 0 or (len(nodes) == 2 and count == 0):
        raise ValueError("A NEB needs two endpoints and at least one internal image.")
    frames = [nodes[0]]
    for left, right in zip(nodes, nodes[1:]):
        validate_pair(left, right)
        a, b = left.get_ase(), right.get_ase()
        if np.allclose(a.positions, b.positions, atol=1e-10, rtol=0):
            raise ValueError("Consecutive replica geometries are identical.")
        for i in range(1, count + 1):
            frame = left.clone()
            frame.reset_sites_positions(
                interpolate_replicas(a, b, i / (count + 1)).positions.tolist()
            )
            frames.append(frame)
        frames.append(right)
    # A Cartesian interpolation can collapse distinct sites, e.g. halfway
    # through a molecular rotation. SIESTA then sees a singular overlap matrix.
    from ase.neighborlist import neighbor_list

    for index, frame in enumerate(frames):
        i, j = neighbor_list("ij", frame.get_ase(), cutoff=1e-7, max_nbins=3000)
        if len(i):
            raise ValueError(
                f"Image {index} has coincident sites {i[0] + 1} and {j[0] + 1}. "
                "Add an intermediate geometry or correct the atom mapping."
            )
    path = orm.TrajectoryData(structurelist=frames)
    path.base.attributes.set("kinds", [kind.get_raw() for kind in frames[0].kinds])
    return path


def neb_builder(
    base,
    anchors,
    intermediates,
    spring,
    tolerance,
    flos_dir,
    fixed_params,
    fixed_indices,
    max_walltime_restarts=5,
    barrier_threshold_ev=None,
    climbing_after=5,
    optimizer="cg",
    relax_endpoints=False,
):
    if len(anchors) < 2 or intermediates < 0 or (len(anchors) == 2 and intermediates == 0):
        raise ValueError("A NEB needs two endpoints and at least one internal image.")
    if relax_endpoints and len(fixed_indices) == len(anchors[0].sites):
        raise ValueError("A NEB requires at least one mobile atom.")
    validate_pair(anchors[0], base.structure)
    if not np.allclose(
        anchors[0].get_ase().positions,
        base.structure.get_ase().positions,
        atol=1e-7,
        rtol=0,
    ):
        raise ValueError(
            "Load the initial replica in the structure viewer before applying the electronic settings."
        )
    for image in anchors[1:]:
        validate_pair(anchors[0], image)
        if fixed_indices and not np.allclose(
            image.get_ase().positions[list(fixed_indices)],
            anchors[0].get_ase().positions[list(fixed_indices)],
            atol=1e-7,
            rtol=0,
        ):
            raise ValueError(
                "Fixed atoms must occupy the same positions in every replica."
            )
    if not np.isfinite([spring, tolerance]).all() or min(spring, tolerance) <= 0:
        raise ValueError("The spring and force tolerance must be positive.")
    if type(climbing_after) is not int or climbing_after < 0:
        raise ValueError("Enter a nonnegative whole number of NEB steps before climbing.")
    opts = base.options.get_dict()
    if base.code.with_mpi is not None:
        opts["withmpi"] = base.code.with_mpi
    env = dict(opts.get("environment_variables", {}))
    if flos_dir:
        root = Path(flos_dir)
        if not root.is_absolute() or ";" in str(root):
            raise ValueError(
                "Enter an absolute FLOS directory on the calculation computer."
            )
        if (
            base.code.computer.transport_type == "core.local"
            and not (root / "flos/init.lua").is_file()
        ):
            raise ValueError(f"FLOS was not found in {root}.")
        env["LUA_PATH"] = f"{root}/?.lua;{root}/?/init.lua;;"
    opts["environment_variables"] = env
    workflow = WorkflowFactory("siesta.neb_recovery")
    if "climbing_after" not in workflow.spec().inputs:
        raise ValueError("Update the EMPA SIESTA plugin to support climbing-image control.")
    if relax_endpoints:
        from .neb_endpoints import SiestaNEBWorkChain

        workflow = SiestaNEBWorkChain
    native = workflow.get_builder()
    native.climbing_after = orm.Int(climbing_after)
    native.max_walltime_restarts = orm.Int(max_walltime_restarts)
    if barrier_threshold_ev is not None:
        native.barrier_threshold_ev = orm.Float(barrier_threshold_ev)
    for key in ("code", "pseudos", "ions", "basis", "kpoints"):
        if key in base and base[key]:
            setattr(native, key, base[key])
    params = {
        k: v
        for k, v in base.parameters.get_dict().items()
        if not fdf_key(k).startswith(
            (
                "md",
                "%blockgeometryconstraints",
                "%blockprojecteddensityofstates",
                "%blocklocaldensityofstates",
                "%blockpdoskgrid",
                "pdoskgrid",
                "wfswriteforbands",
                "dmhistorydepth",
            )
        )
    }
    params.update(fixed_params)
    params.update(
        {
            "MD-MaxForceTol": f"{tolerance} eV/Ang",
            "DM-History-Depth": 0,
        }
    )
    native.parameters = orm.Dict(params)
    native.options = orm.Dict(opts)
    native.spring_constant = orm.Float(spring)
    native.neb_script = neb_script(optimizer)
    images = {f"image_{i}": n for i, n in enumerate(anchors)}
    if relax_endpoints:
        native.anchors = images
        native.intermediates = orm.Int(intermediates)
        native.fixed_indices = orm.List(list(fixed_indices))
    else:
        native.starting_path = starting_path(orm.Int(intermediates), **images)
    native.metadata.label = "SIESTA NEB"
    native.metadata.description = base.metadata.description
    return native
