"""Prepare and check fixed-cell SIESTA relaxations for a native NEB path."""

import numpy as np
from aiida import orm
from aiida.engine import ToContext, WorkChain
from aiida_siesta.workflows.neb_recovery import SiestaNEBRecoveryWorkChain
from aiida_siesta.workflows.recovery import SiestaRecoveryWorkChain

from .neb import starting_path, validate_pair
from .pdos import final_calculation, final_geometry


def endpoint_builder(neb, structure, role):
    """Reuse the NEB electronic model, fixed atoms, resources and force tolerance."""
    builder = SiestaRecoveryWorkChain.get_builder()
    for key in ("code", "basis", "pseudos", "ions", "kpoints", "options", "max_walltime_restarts"):
        if key in neb and (key not in ("pseudos", "ions") or neb[key]):
            builder[key] = neb[key]
    builder.structure = structure
    builder.parameters = orm.Dict(
        {
            **neb.parameters.get_dict(),
            "md-type-of-run": "CG",
            "md-num-cg-steps": 100,
            "md-max-cg-displ": "0.120 Ang",
            "md-use-save-xv": ".true.",
            "write-md-xmol": ".true.",
        }
    )
    builder.metadata.label = "SIESTA_calc"
    builder.metadata.description = f"NEB · relax {role} endpoint (PK {structure.pk})"
    builder.metadata.call_link_label = f"relax_{role}"
    return builder


def checked_endpoint(work, original, fixed, tolerance):
    """Reject failed, missing or unconverged geometries, including parser fallbacks."""
    job = final_calculation(work.uuid)
    if "output_structure" not in job.outputs or "forces_and_stress" not in job.outputs:
        raise ValueError(f"Missing endpoint geometry or forces in calculation {job.pk}.")
    structure = final_geometry(job)
    validate_pair(original, structure)
    xyz = structure.get_ase().positions
    forces = job.outputs.forces_and_stress.get_array("forces")
    if forces.shape != xyz.shape or not np.isfinite(forces).all() or not np.isfinite(xyz).all():
        raise ValueError(f"Invalid endpoint positions or forces in calculation {job.pk}.")
    if fixed and not np.allclose(
        xyz[list(fixed)], original.get_ase().positions[list(fixed)], atol=1e-7, rtol=0
    ):
        raise ValueError(f"Fixed atoms moved in calculation {job.pk}.")
    mobile = np.delete(forces, list(fixed), axis=0)
    if not len(mobile):
        raise ValueError("A NEB requires at least one mobile atom.")
    maximum = np.linalg.norm(mobile, axis=1).max()
    if maximum > tolerance:
        raise ValueError(
            f"Endpoint force {maximum:.5g} eV/Å exceeds {tolerance:g} eV/Å in calculation {job.pk}."
        )
    return structure


class SiestaNEBWorkChain(WorkChain):
    """Relax the two endpoint structures before delegating the fixed-end NEB to FLOS."""

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.expose_inputs(SiestaNEBRecoveryWorkChain, exclude=("starting_path",))
        spec.input_namespace("anchors", dynamic=True, valid_type=orm.StructureData)
        spec.input("intermediates", valid_type=orm.Int)
        spec.input("fixed_indices", valid_type=orm.List)
        spec.output("relaxed_initial", valid_type=orm.StructureData)
        spec.output("relaxed_final", valid_type=orm.StructureData)
        spec.output("starting_path", valid_type=orm.TrajectoryData)
        spec.expose_outputs(SiestaNEBRecoveryWorkChain)
        spec.exit_code(
            410, "ERROR_ENDPOINT", message="Endpoint relaxation failed validation. {reason}"
        )
        spec.exit_code(411, "ERROR_PATH", message="Could not interpolate relaxed path. {reason}")
        spec.exit_code(
            412, "ERROR_NEB", message="The native NEB workflow did not finish successfully."
        )
        spec.outline(
            cls.relax_initial,
            cls.check_initial,
            cls.relax_final,
            cls.check_final,
            cls.prepare_path,
            cls.run_neb,
            cls.results,
        )

    def relax_initial(self):
        return ToContext(
            initial=self.submit(
                endpoint_builder(self.inputs, self.inputs.anchors.image_0, "initial")
            )
        )

    def relax_final(self):
        last = self.inputs.anchors[f"image_{len(self.inputs.anchors) - 1}"]
        return ToContext(final=self.submit(endpoint_builder(self.inputs, last, "final")))

    def check_initial(self):
        return self.check_endpoint("initial")

    def check_final(self):
        return self.check_endpoint("final")

    def check_endpoint(self, role):
        work = self.ctx[role]
        try:
            value, unit = self.inputs.parameters["MD-MaxForceTol"].split()
            if unit != "eV/Ang" or not np.isfinite(float(value)) or float(value) <= 0:
                raise ValueError("Expected a positive force tolerance in eV/Ang.")
            structure = checked_endpoint(
                work, work.inputs.structure, self.inputs.fixed_indices.get_list(), float(value)
            )
        except (KeyError, ValueError) as exc:
            reason = f"{role.capitalize()} endpoint, WorkChain {work.pk}. {exc}"
            self.report(reason)
            return self.exit_codes.ERROR_ENDPOINT.format(reason=reason)
        self.out(f"relaxed_{role}", structure)
        self.report(
            f"Verified the {role} endpoint from WorkChain {work.pk}, structure {structure.pk}."
        )

    def prepare_path(self):
        anchors = dict(self.inputs.anchors)
        anchors["image_0"] = self.outputs["relaxed_initial"]
        anchors[f"image_{len(anchors) - 1}"] = self.outputs["relaxed_final"]
        try:
            path = starting_path(self.inputs.intermediates, **anchors)
        except ValueError as exc:
            self.report(str(exc))
            return self.exit_codes.ERROR_PATH.format(reason=str(exc))
        self.out("starting_path", path)

    def run_neb(self):
        inputs = self.exposed_inputs(SiestaNEBRecoveryWorkChain)
        inputs["starting_path"] = self.outputs["starting_path"]
        inputs["metadata"] = {"label": "SIESTA NEB", "call_link_label": "neb"}
        return ToContext(neb=self.submit(SiestaNEBRecoveryWorkChain, **inputs))

    def results(self):
        self.out_many(self.exposed_outputs(self.ctx.neb, SiestaNEBRecoveryWorkChain))
        if not self.ctx.neb.is_finished_ok:
            return self.exit_codes.ERROR_NEB
