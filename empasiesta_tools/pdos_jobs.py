"""AiiDA processes used for PDOS continuations."""
import json
from pathlib import PurePosixPath

from aiida import orm
from aiida.common import CalcInfo, CodeInfo
from aiida.engine import CalcJob
from aiida.parsers import Parser
from aiida_siesta.workflows.recovery import SiestaRecoveryWorkChain
from ase.data import atomic_numbers


def validate_request(value, _=None):
    import math
    r = value.get_dict() if isinstance(value, orm.Dict) else value
    try:
        if not all(math.isfinite(r[k]) for k in ("emin", "emax", "width")):
            return "Energies and peak width must be finite."
        if r["emin"] >= r["emax"] or r["width"] <= 0 or type(r["points"]) is not int or r["points"] < 2:
            return "Set an increasing energy window, positive peak width and at least two points."
        if len(r["mesh"]) != 3 or any(type(n) is not int or n < 1 for n in r["mesh"]):
            return "The k mesh requires three positive integers."
        if len(r["offset"]) != 3 or any(x not in (0, 0.5) for x in r["offset"]):
            return "The SIESTA mesh shifts must be 0 or 0.5."
    except (KeyError, TypeError):
        return "Invalid PDOS request."


class PdosScfWorkChain(SiestaRecoveryWorkChain):
    """Fixed-geometry SIESTA continuation linked to the preceding electronic calculation."""
    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("pdos_source", valid_type=orm.FolderData)
        spec.input("pdos_request", valid_type=orm.Dict, validator=validate_request)
        spec.exit_code(406, "ERROR_MISSING_PDOS", message="SIESTA completed without a retrieved PDOS.")

    def postprocess(self):
        super().postprocess()
        last = self.ctx.children[-1]
        prefix = last.get_option("prefix")
        names = last.outputs.retrieved.base.repository.list_object_names()
        if not any(prefix + ext in names for ext in (".PDOS", ".PDOS.xml")):
            return self.exit_codes.ERROR_MISSING_PDOS


class HsxPdosCalculation(CalcJob):
    source_port = "pdos_source"
    request_port = "pdos_request"
    validator = staticmethod(validate_request)
    parser_name = "siesta_app.hsx_pdos"
    result_filename = "aiida.PDOS"

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input(cls.source_port, valid_type=orm.FolderData)
        spec.input("remote_hsx", valid_type=orm.RemoteData, required=False)
        spec.input("structure", valid_type=orm.StructureData)
        spec.input(cls.request_port, valid_type=orm.Dict, validator=cls.validator)
        spec.inputs["metadata"]["options"]["parser_name"].default = cls.parser_name
        spec.exit_code(300, "ERROR_PROJECTION", message="HSX projection failed: {reason}", invalidates_cache=True)

    def prepare_for_submission(self, folder):
        original = self.inputs[self.source_port].creator
        filename = original.get_option("prefix") + ".HSX"
        if PurePosixPath(filename).name != filename:
            raise ValueError("Invalid SIESTA prefix.")
        structure = self.inputs.structure
        sites = structure.sites
        kinds = [s.kind_name for s in sites]
        geometry = dict(cell=structure.cell, positions=[s.position for s in sites], pbc=structure.pbc,
                        kinds=kinds, atomic_numbers=[atomic_numbers[structure.get_kind(k).symbol] for k in kinds])
        with folder.open("input.json", "w") as handle:
            json.dump(dict(geometry=geometry, request=self.inputs[self.request_port].get_dict()), handle)
        code = CodeInfo()
        code.code_uuid = self.inputs.code.uuid
        code.stderr_name = "projection.err"
        calc = CalcInfo()
        calc.codes_info = [code]
        if "remote_hsx" in self.inputs:
            remote = self.inputs.remote_hsx
            if remote.creator != original or remote.computer.uuid != self.node.computer.uuid:
                raise ValueError("The HSX must belong to the selected calculation and computer.")
            calc.remote_symlink_list = [(remote.computer.uuid, str(PurePosixPath(remote.get_remote_path()) / filename), "source.HSX")]
        else:
            calc.local_copy_list = [(self.inputs[self.source_port].uuid, filename, "source.HSX")]
        calc.retrieve_list = [self.result_filename, "projection.err"]
        return calc


class HsxPdosParser(Parser):
    def parse(self, **kwargs):
        if self.node.exit_status:
            from aiida.engine import ExitCode
            return ExitCode(self.node.exit_status, self.node.exit_message)
        files = self.retrieved.base.repository
        if self.node.process_class.result_filename not in files.list_object_names():
            reason = "The executable produced no projection. Check the scheduler report."
            if "projection.err" in files.list_object_names():
                lines = files.get_object_content("projection.err").strip().splitlines()
                if lines:
                    reason = lines[-1]
            return self.exit_codes.ERROR_PROJECTION.format(reason=reason)
