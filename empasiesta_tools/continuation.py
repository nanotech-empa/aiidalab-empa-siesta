"""Deferred STM and fat bands, linked to the electronic CalcJob's retrieved folder."""

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from aiida import orm
from aiida.engine import submit
from aiida.manage import get_manager
from aiida_siesta.workflows.recovery import (
    SiestaRecoveryWorkChain,
    density_matrix_available,
)
import numpy as np
from platformdirs import user_cache_path

from . import pdos
from .pdos_jobs import HsxPdosCalculation


def validate_bands(data, _=None):
    r = data.get_dict() if isinstance(data, orm.Dict) else data
    try:
        v = np.asarray(r["vertices"], dtype=float)
        if v.ndim != 2 or v.shape[1] != 3 or len(v) < 2 or not np.isfinite(v).all():
            return "Enter at least two finite reciprocal-lattice coordinates."
        if np.any(np.all(np.diff(v, axis=0) == 0, axis=1)):
            return "Consecutive vertices must differ."
        if type(r["intervals"]) is not int or r["intervals"] < 1:
            return "Use at least one interval per segment."
        if (
            any(type(r[k]) is not int for k in ("first", "last"))
            or r["first"] < 1
            or (r["last"] and r["last"] < r["first"])
        ):
            return "Specify a valid one-based band range (last = 0 for all)."
    except (TypeError, ValueError, KeyError):
        return "Invalid band path or band range."


class FatBandsCalculation(HsxPdosCalculation):
    source_port = "hsx_source"
    request_port = "analysis_request"
    validator = staticmethod(validate_bands)
    parser_name = "siesta_app.hsx_pdos"
    result_filename = "fatbands.npz"

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("analysis_origin", valid_type=orm.FolderData)


class AnalysisScfWorkChain(SiestaRecoveryWorkChain):
    """Regenerate an unfolded Hamiltonian or integrate LDOS at fixed geometry."""

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("analysis_origin", valid_type=orm.FolderData)
        spec.input("analysis_request", valid_type=orm.Dict)
        spec.exit_code(
            407, "ERROR_MISSING_ANALYSIS_FILE", message="Missing requested HSX or LDOS."
        )

    def postprocess(self):
        super().postprocess()
        job = self.ctx.children[-1]
        suffix = (
            ".HSX" if self.inputs.analysis_request["kind"] == "hamiltonian" else ".LDOS"
        )
        if (
            job.get_option("prefix") + suffix
            not in job.outputs.retrieved.base.repository.list_object_names()
        ):
            return self.exit_codes.ERROR_MISSING_ANALYSIS_FILE


@dataclass(frozen=True)
class Choice:
    route: str
    message: str
    pk: int = 0
    location: str = ""


def ldos_window(job):
    params = {pdos.fdf_key(k): v for k, v in job.inputs.parameters.get_dict().items()}
    try:
        words = pdos.block_lines(params["%blocklocaldensityofstates"])[0].split()
        relative = words[0].lower() == "ef"
        low, high, unit = words[int(relative) :]
        scale = {"ev": 1.0, "ry": 13.605693122994}[unit.lower()]
        shift = 0.0 if relative else job.outputs.output_parameters["E_Fermi"]
        return float(low) * scale - shift, float(high) * scale - shift
    except (IndexError, ValueError, KeyError, TypeError):
        return None


def _file(job, name, remote):
    if name in job.outputs.retrieved.base.repository.list_object_names():
        return "archive"
    if remote and "remote_folder" in job.outputs:
        folder = job.outputs.remote_folder
        with folder.get_authinfo().get_transport() as transport:
            if transport.isfile(str(Path(folder.get_remote_path()) / name)):
                return "workdir"
    return ""


def _dm_choice(job, why):
    try:
        has_dm = "remote_folder" in job.outputs and density_matrix_available(job)
    except ValueError as exc:
        return Choice(
            "scf",
            why
            + f" The saved DM could not be validated ({exc}). A fresh SCF is required.",
            job.pk,
        )
    if has_dm:
        return Choice(
            "scf-dm", why + " A single-point SCF can reuse the saved DM.", job.pk
        )
    return Choice("scf", why + " A fresh single-point SCF is required.", job.pk)


def plan(identifier, r):
    job = pdos.final_calculation(identifier)
    bands = r.get("kind") == "bands"
    if bands:
        err = validate_bands(r)
        if err:
            raise ValueError(err)
        pbc = np.asarray(pdos.final_geometry(job).pbc)
        if np.any(np.abs(np.asarray(r["vertices"])[:, ~pbc]) > 1e-12):
            raise ValueError("Use zero k components along nonperiodic directions.")
    elif (
        r.get("kind") != "stm"
        or not all(math.isfinite(r[k]) for k in ("low", "high"))
        or r["low"] >= r["high"]
    ):
        raise ValueError(
            "Specify an increasing finite LDOS window relative to the Fermi level."
        )

    regenerated = None
    unfinished = None
    links = job.outputs.retrieved.base.links.get_outgoing(
        link_label_filter="analysis_origin"
    )
    for run in sorted(links.all_nodes(), key=lambda node: node.pk, reverse=True):
        if run.process_type not in (
            "aiida.calculations:siesta_app.fatbands",
            "aiida.workflows:siesta_app.analysis_scf",
        ):
            continue
        req = run.inputs.analysis_request.get_dict()
        for_hsx = bands and req == {"kind": "hamiltonian"}
        if req != r and not for_hsx:
            continue
        if not run.is_terminated:
            unfinished = Choice(
                "pending",
                f"Process {run.pk} is {'paused' if run.paused else 'active'}.",
                run.pk,
            )
        elif run.is_finished_ok:
            if for_hsx:
                if regenerated is None:
                    regenerated = pdos.final_calculation(run.uuid)
            elif bands:
                return Choice(
                    "open",
                    f"Saved orbital projections from process {run.pk}.",
                    run.pk,
                    "archive",
                )
            else:
                donor = pdos.final_calculation(run.uuid)
                return Choice(
                    "open", f"Saved LDOS from process {run.pk}.", donor.pk, "archive"
                )

    if not bands:
        window = ldos_window(job)
        if window is not None and np.allclose(
            window, [r["low"], r["high"]], atol=1e-7, rtol=0
        ):
            loc = _file(job, job.get_option("prefix") + ".LDOS", True)
            if loc:
                return Choice("open", f"Saved LDOS from the {loc}.", job.pk, loc)
    if unfinished:
        return unfinished
    if bands:
        donor = regenerated or job
        params = {
            pdos.fdf_key(k): pdos.fdf_key(str(v))
            for k, v in job.inputs.parameters.get_dict().items()
        }
        if params.get("spin") in (
            "spinorbit",
            "soc",
            "noncollinear",
            "noncolinear",
        ) or any(
            params.get(k) in ("true", "t", "1")
            for k in ("spinorbit", "noncollinearspin")
        ):
            return Choice(
                "unsupported",
                "The fat-band viewer currently supports unpolarized and collinear spin.",
            )
        location = _file(donor, donor.get_option("prefix") + ".HSX", True)
        if location and not pdos.folded_hamiltonian(donor):
            return Choice(
                "project",
                f"Diagonalize the saved Hamiltonian ({location}) on the requested path.",
                donor.pk,
                location,
            )
        reason = (
            "The Gamma-only HSX cannot establish the dispersion."
            if location
            else "No saved HSX is available."
        )
        return _dm_choice(
            job, reason + " An unfolded HSX will be archived for later paths."
        )
    return _dm_choice(job, "No integrated LDOS is available for this energy window.")


def launch(identifier, r, approved):
    origin = pdos.final_calculation(identifier)
    locks = user_cache_path("aiidalab-siesta") / get_manager().get_profile().uuid
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / (origin.uuid + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        choice = plan(identifier, r)
        if choice.route in ("open", "pending"):
            return choice
        if choice != approved or choice.route not in ("project", "scf-dm", "scf"):
            raise ValueError("Available files changed. Check the action again.")
        if choice.route == "project":
            donor = orm.load_node(choice.pk)
            b = FatBandsCalculation.get_builder()
            pdos.configure_projection(b, donor, "siesta_app.fatbands")
            b.hsx_source = donor.outputs.retrieved
            if choice.location == "workdir":
                b.remote_hsx = donor.outputs.remote_folder
            b.metadata.label = "SIESTA fat bands"
        else:
            if r["kind"] == "bands":
                r = {"kind": "hamiltonian"}
                additions = {"ForceAuxCell": True, "SaveHS": True}
                retrieve = ["*.HSX"]
            else:
                additions = {
                    "%block LocalDensityOfStates": "\nEF {low:.16e} {high:.16e} eV\n%endblock LocalDensityOfStates".format(
                        **r
                    )
                }
                retrieve = ["*.LDOS"]
            b = pdos.single_point_builder(
                origin,
                AnalysisScfWorkChain,
                choice.route == "scf-dm",
                additions,
                retrieve,
            )
            b.metadata.label = "SIESTA " + (
                "LDOS" if r["kind"] == "stm" else "unfolded Hamiltonian"
            )
        b.analysis_origin = origin.outputs.retrieved
        b.analysis_request = orm.Dict(r)
        run = submit(b)
        return Choice(
            "pending",
            f"Submitted process {run.pk}. Check again after it finishes.",
            run.pk,
        )


@contextmanager
def open_result(choice, bands):
    node = orm.load_node(choice.pk)
    name = "fatbands.npz" if bands else node.get_option("prefix") + ".LDOS"
    if choice.location == "archive":
        with node.outputs.retrieved.base.repository.open(name, mode="rb") as stream:
            yield stream
    else:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            node.outputs.remote_folder.getfile(name, str(path))
            with path.open("rb") as stream:
                yield stream
