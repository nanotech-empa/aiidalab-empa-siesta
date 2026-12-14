"""Discover and continue the electronic calculation that produced a SIESTA result."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import fcntl
import math
import sys

from aiida import orm
from aiida.common import LinkType
from aiida.engine import submit
from aiida.manage import get_manager
from platformdirs import user_cache_path

from .pdos_jobs import HsxPdosCalculation, PdosScfWorkChain, validate_request


def final_calculation(identifier):
    node = orm.load_node(identifier)
    if not node.is_finished_ok:
        raise ValueError("Select a successfully completed SIESTA calculation.")
    if isinstance(node, orm.WorkChainNode):
        if "output_parameters" not in node.outputs:
            raise ValueError("No final electronic calculation is recorded.")
        child = node.outputs.output_parameters.creator
        if child is None or child.caller != node:
            raise ValueError("The final CalcJob could not be identified from its output link.")
        node = child
    if node.process_type != "aiida.calculations:siesta.siesta" or not node.is_finished_ok:
        raise ValueError("The selected process has no successful final SIESTA CalcJob.")
    return node


def final_geometry(job):
    if "output_structure" in job.outputs:
        if any("returning inp structure" in log.message for log in orm.Log.collection.get_logs_for(job)):
            raise ValueError("SIESTA's parser could not establish the final geometry.")
        return job.outputs.output_structure
    if job.outputs.output_parameters.get_dict().get("variable_geometry"):
        raise ValueError("The relaxed structure was not recorded.")
    return job.inputs.structure


def fdf_key(name):
    return name.lower().translate(str.maketrans("", "", "-._: "))


def block_lines(value):
    return [line.strip() for line in str(value).splitlines()
            if line.strip() and not line.lstrip().startswith(("%", "#"))]


def native_request(job):
    """Recognize the app's diagonal PDOS meshes and eV blocks. Unknown inputs can still be opened."""
    params = {fdf_key(k): v for k, v in job.inputs.parameters.get_dict().items()}
    try:
        fields = block_lines(params["%blockprojecteddensityofstates"])[0].split()
        relative = fields[0].lower() == "ef"
        if relative:
            fields = fields[1:]
        lo, hi, width, n, unit = fields
        if unit.lower() != "ev":
            return None
        ef = 0 if relative else job.outputs.output_parameters.get_dict()["E_Fermi"]
        mesh, offset = default_mesh(job)
        for group in ("pdoskgrid", "doskgrid", "kgrid"):
            keys = [k for k in params if k.removeprefix("%block").startswith(group)]
            if not keys:
                continue
            if keys != ["%block" + group + "monkhorstpack"]:
                return None
            rows = [line.split() for line in block_lines(params[keys[0]])]
            if len(rows) != 3 or any(len(row) != 4 for row in rows):
                return None
            if any(int(row[j]) != 0 for i, row in enumerate(rows) for j in range(3) if j != i):
                return None
            mesh, offset = [int(row[i]) for i, row in enumerate(rows)], [float(row[3]) for row in rows]
            break
        request = dict(emin=float(lo)-ef, emax=float(hi)-ef, width=float(width), points=int(n),
                       mesh=list(mesh), offset=list(offset))
        return request if validate_request(request) is None else None
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None


def default_mesh(job):
    if "kpoints" in job.inputs:
        return job.inputs.kpoints.get_kpoints_mesh()
    return [1, 1, 1], [0., 0., 0.]


def covers(stored, wanted):
    if not stored or stored["mesh"] != wanted["mesh"] or stored["offset"] != wanted["offset"]:
        return False
    if not math.isclose(stored["width"], wanted["width"]) or stored["points"] < 2:
        return False
    step = (stored["emax"] - stored["emin"]) / (stored["points"] - 1)
    if step <= 0 or wanted["emin"] < stored["emin"]-1e-6 or wanted["emax"] > stored["emax"]+1e-6:
        return False
    stride = (wanted["emax"] - wanted["emin"]) / ((wanted["points"] - 1) * step)
    start = (wanted["emin"] - stored["emin"]) / step
    return round(stride) >= 1 and abs(stride-round(stride)) < 1e-5 and abs(start-round(start))*step < 1e-6


@dataclass(frozen=True)
class SavedPdos:
    folder_uuid: str
    filename: str
    process_pk: int
    location: str
    request: dict | None

    @contextmanager
    def open(self):
        folder = orm.load_node(self.folder_uuid)
        if isinstance(folder, orm.FolderData):
            with folder.base.repository.open(self.filename, mode="rb") as stream:
                yield stream
        else:
            with TemporaryDirectory() as tmp:
                target = Path(tmp) / "pdos.xml"
                folder.getfile(self.filename, str(target))
                with target.open("rb") as stream:
                    yield stream


def saved_file(folder, names, prefix, process, request, location):
    for suffix in (".PDOS", ".PDOS.xml"):
        name = prefix + suffix
        if name in names:
            return SavedPdos(folder.uuid, name, process.pk, location, request)
    return None


def folded_hamiltonian(job):
    params = {fdf_key(k): v for k, v in job.inputs.parameters.get_dict().items()}
    if str(params.get("forceauxcell", "")).lower() in ("true", "t", ".true.", "1"):
        return False
    if "MESSAGES" in job.outputs.retrieved.base.repository.list_object_names():
        messages = job.outputs.retrieved.base.repository.get_object_content("MESSAGES").lower()
        if "folding of h and s" in messages or "gamma-point calculation with interaction between periodic images" in messages:
            return True
    # Older Gamma-only jobs can lack sufficient evidence of an unfolded matrix.
    mesh, offset = default_mesh(job)
    return list(mesh) == [1, 1, 1] and not any(offset)


def inventory(identifier, *, remote=True):
    job = final_calculation(identifier)
    prefix = job.get_option("prefix")
    folder = job.outputs.retrieved
    names = set(folder.base.repository.list_object_names())
    native = native_request(job)
    saved = saved_file(folder, names, prefix, job, native, "AiiDA")
    mesh, offset = default_mesh(job)
    params = {fdf_key(k): v for k, v in job.inputs.parameters.get_dict().items()}
    spin = fdf_key(str(params.get("spin", "")))
    spinor = spin in ("noncollinear", "spinorbit", "soc") or any(
        str(params.get(k, "")).lower() in (".true.", "true", "t", "1") for k in ("noncollinearspin", "spinorbit"))
    info = dict(job=job.pk, computer=job.computer.label, mesh=list(mesh), offset=list(offset), spinor=spinor, folded=folded_hamiltonian(job),
                saved=[saved] if saved else [], active=[], paused=[], failed=[], dm=False, checked=remote,
                hsx="archive" if prefix + ".HSX" in names else None, remote_error=None)
    # Durable input links survive workdir cleanup, browser sessions and daemon restarts.
    for link in folder.base.links.get_outgoing(link_label_filter="pdos_source").all():
        run = link.node
        if run.process_type not in ("aiida.calculations:siesta_app.hsx_pdos", "aiida.workflows:siesta_app.pdos_scf"):
            continue
        request = run.inputs.pdos_request.get_dict()
        if not run.is_terminated:
            info["active"].append((request, run.pk))
            if run.paused:
                info["paused"].append(run.pk)
        elif run.is_finished_ok and "retrieved" in run.outputs:
            result = run.outputs.retrieved
            item = saved_file(result, result.base.repository.list_object_names(),
                              "aiida" if isinstance(run, orm.CalcJobNode) else prefix, run, request, "AiiDA")
            if item:
                info["saved"].append(item)
        else:
            info["failed"].append((run.pk, run.exit_message or run.process_state.value))
    if remote and "remote_folder" in job.outputs:
        workdir = job.outputs.remote_folder
        try:
            with workdir.get_authinfo().get_transport() as transport:
                try:
                    files = set(transport.listdir(workdir.get_remote_path()))
                except OSError as exc:
                    if exc.errno not in (2, 20):
                        raise
                    files = set()
        except Exception as exc:  # Transports have backend-specific connection/authentication exceptions.
            info["remote_error"] = str(exc)
        else:
            if not saved:
                item = saved_file(workdir, files, prefix, job, native, "workdir")
                if item:
                    info["saved"].insert(0, item)
            if info["hsx"] is None and prefix + ".HSX" in files:
                info["hsx"] = "workdir"
            info["dm"] = prefix + ".DM" in files
    return info


def plan(info, request, *, native=False):
    for saved in info["saved"]:
        if covers(saved.request, request):
            return "open", saved
    for earlier, pk in info["active"]:
        if covers(earlier, request):
            return "pending", pk
    if info["remote_error"] or not info["checked"]:
        return "unavailable", info["remote_error"] or "Check the work directory first."
    off_gamma = request["mesh"] != [1, 1, 1] or any(request["offset"])
    if info["hsx"] and not native and not info["spinor"] and not (off_gamma and info["folded"]):
        return "hsx", info["hsx"]
    return ("scf-dm" if info["dm"] else "scf"), None


def verified_plan(info, request, *, native=False):
    route, detail = plan(info, request, native=native)
    if route == "scf-dm":
        from aiida_siesta.workflows.recovery import density_matrix_available
        try:
            if not density_matrix_available(orm.load_node(info["job"])):
                return "scf", "The source DM is no longer available."
        except ValueError as exc:
            return "scf", f"The source DM could not be validated: {exc}"
        except Exception as exc:
            return "unavailable", str(exc)
    return route, detail


def portable_code(local, plugin="siesta_app.hsx_pdos"):
    interpreter = sys.executable if local else "/usr/bin/env python3"
    script = f"#!{interpreter}\n".encode() + Path(__file__).with_name("hsx_pdos.py").read_bytes()
    name = "project_hsx.py"
    label = plugin.split(".")[-1] + "-" + sha256(script).hexdigest()[:16]
    for code, in orm.QueryBuilder().append(orm.PortableCode, filters={"label": label}).all():
        if code.base.repository.get_object_content(name, mode="rb") == script:
            return code
    code = orm.PortableCode(label=label, filepath_executable=name, default_calc_job_plugin=plugin)
    code.base.repository.put_object_from_filelike(BytesIO(script), name)
    return code.store()


def single_point_builder(job, workflow, with_dm, additions, retrieve):
    """Keep the original electronic model and run a single point at its final geometry."""
    if "lua" in job.inputs and "script" in job.inputs.lua:
        raise ValueError("A Lua-controlled calculation needs an explicitly prepared single-point input.")
    params = job.inputs.parameters.get_dict()
    if any("zmatrix" in fdf_key(k) for k in params):
        raise ValueError("A Z-matrix calculation requires an explicitly prepared single-point geometry.")
    remove = ("md", "%blockgeometryconstraints", "%blockprojecteddensityofstates", "%blocklocaldensityofstates",
              "pdoskgrid", "%blockpdoskgrid", "wfswriteforbands")
    params = {k: v for k, v in params.items() if not fdf_key(k).startswith(remove)}
    params["md-num-cg-steps"] = 0
    replaced = {fdf_key(key) for key in additions}
    params = {k: v for k, v in params.items() if fdf_key(k) not in replaced}
    params.update(additions)
    b = workflow.get_builder()
    for key in ("code", "pseudos", "ions", "basis", "kpoints"):
        if key in job.inputs:
            setattr(b, key, job.inputs[key])
    b.structure = final_geometry(job)
    b.parameters = orm.Dict(params)
    b.options = orm.Dict(job.get_options())
    settings = job.inputs.settings.get_dict() if "settings" in job.inputs else {}
    settings = {k: v for k, v in settings.items() if k.upper() != "ADDITIONAL_RETRIEVE_LIST"}
    b.settings = orm.Dict({**settings, "ADDITIONAL_RETRIEVE_LIST": retrieve})
    if with_dm:
        from aiida_siesta.workflows.recovery import density_matrix_available
        if not density_matrix_available(job):
            raise ValueError("The DM has disappeared. Check the files again before starting a fresh SCF.")
        b.parent_calc_folder = job.outputs.remote_folder
    return b


def scf_builder(job, request, with_dm):
    params = {}
    params["%block ProjectedDensityOfStates"] = (
        "\nEF {emin:.16e} {emax:.16e} {width:.16e} {points} eV\n%endblock ProjectedDensityOfStates".format(**request))
    rows = []
    for i, n in enumerate(request["mesh"]):
        row = [0, 0, 0]
        row[i] = n
        rows.append(" ".join(map(str, row)) + f' {request["offset"][i]:.1f}')
    params["%block PDOS_kgrid_Monkhorst_Pack"] = "\n" + "\n".join(rows) + "\n%endblock PDOS_kgrid_Monkhorst_Pack"
    return single_point_builder(job, PdosScfWorkChain, with_dm, params, ["*.PDOS", "*.DOS"])


def configure_projection(b, job, plugin):
    b.metadata.computer = job.computer
    opts = job.get_options()
    for key in ("max_wallclock_seconds", "queue_name", "account", "qos"):
        if opts.get(key):
            setattr(b.metadata.options, key, opts[key])
    keys = job.computer.get_scheduler().job_resource_class.get_valid_keys()
    if {"num_machines", "num_mpiprocs_per_machine"}.issubset(keys):
        b.metadata.options.resources = {"num_machines": 1, "num_mpiprocs_per_machine": 1}
    else:
        b.metadata.options.resources = opts["resources"]
    b.metadata.options.withmpi = False
    b.code = portable_code(job.computer.transport_type == "core.local", plugin)
    b.structure = final_geometry(job)


def continuation_builder(identifier, request, route, location=None):
    job = final_calculation(identifier)
    data = orm.Dict(request)
    error = validate_request(data)
    if error:
        raise ValueError(error)
    if route == "hsx":
        b = HsxPdosCalculation.get_builder()
        configure_projection(b, job, "siesta_app.hsx_pdos")
        if location == "workdir":
            b.remote_hsx = job.outputs.remote_folder
    elif route in ("scf", "scf-dm"):
        b = scf_builder(job, request, route == "scf-dm")
    else:
        raise ValueError(f"Unknown continuation: {route}")
    b.pdos_request = data
    b.pdos_source = job.outputs.retrieved
    b.metadata.label = "SIESTA PDOS"
    b.metadata.description = f"PDOS from CalcJob {job.pk} ({route})"
    return b


def launch(identifier, request, approved, native=False):
    # Serialize the short check-and-submit operation across this user's notebook kernels.
    # OS locks are released if a kernel terminates. Process state lives in AiiDA.
    source_uuid = final_calculation(identifier).uuid
    directory = user_cache_path("aiidalab-siesta") / get_manager().get_profile().uuid
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / (source_uuid + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        route, value = plan(inventory(identifier, remote=False), request, native=native)
        if route not in ("open", "pending"):
            route, value = verified_plan(inventory(identifier), request, native=native)
        if route in ("open", "pending"):
            return route, value
        if route != approved or route == "unavailable":
            raise ValueError("Available files changed. Check the proposed action again.")
        node = submit(continuation_builder(identifier, request, route, value))
        return "submitted", node.pk
