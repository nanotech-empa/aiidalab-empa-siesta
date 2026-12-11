from pathlib import Path
from io import BytesIO
import gzip
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from aiida import orm
from aiida.common import LinkType
from plumpy import ProcessState

from empasiesta_tools import pdos
from empasiesta_tools.hsx_pdos import project

FIXTURES = Path(__file__).parent / "fixtures" / "pdos"
REQUEST = dict(emin=-8., emax=6., width=.20, points=71, mesh=[4, 1, 1], offset=[.5, 0., 0.])
GEOMETRY = dict(cell=np.diag([3.2, 9., 9.]).tolist(), positions=[[.15, 4.5, 4.5], [1.25, 4.5, 4.5]],
                pbc=[True]*3, atomic_numbers=[1, 1], kinds=["H", "H"])


@pytest.mark.parametrize("case", ["h-simple", "h-spin"])
def test_hsx_matches_native_orbitals(case, tmp_path):
    path = tmp_path / "source.HSX"
    path.write_bytes(gzip.decompress((FIXTURES / f"{case}.HSX.gz").read_bytes()))
    expected = ET.fromstring(gzip.decompress((FIXTURES / f"{case}.PDOS.gz").read_bytes()))
    actual = project(path, REQUEST, GEOMETRY).getroot()
    assert actual.findtext("nspin") == expected.findtext("nspin")
    np.testing.assert_allclose(float(actual.findtext("fermi_energy")), float(expected.findtext("fermi_energy")))
    np.testing.assert_allclose(np.fromstring(actual.findtext("energy_values"), sep=" "),
                               np.fromstring(expected.findtext("energy_values"), sep=" "), atol=1e-7)
    for result, native in zip(actual.findall("orbital"), expected.findall("orbital"), strict=True):
        for key in ("atom_index", "species", "n", "l", "m", "z"):
            assert result.get(key) == native.get(key).strip()
        np.testing.assert_allclose(np.fromstring(result.findtext("data"), sep=" "),
                                   np.fromstring(native.findtext("data"), sep=" "), atol=6e-6, rtol=2e-7)
    with pytest.raises(ValueError, match="positions"):
        project(path, REQUEST, {**GEOMETRY, "positions": [[0, 0, 0], [1.25, 4.5, 4.5]]})


@pytest.fixture
def source(aiida_profile_clean, aiida_localhost, tmp_path):
    def make(files=(), params=None):
        wc = orm.WorkChainNode(process_type="aiida.workflows:siesta.recovery").store()
        job = orm.CalcJobNode(computer=aiida_localhost, process_type="aiida.calculations:siesta.siesta")
        job.set_option("prefix", "custom")
        job.set_option("resources", {"num_machines": 1})
        job.set_option("max_wallclock_seconds", 100)
        job.base.links.add_incoming(wc, LinkType.CALL_CALC, "iteration_01_walltime_02")
        structure = orm.StructureData(cell=GEOMETRY["cell"])
        for position in GEOMETRY["positions"]:
            structure.append_atom(position=position, symbols="H")
        job.base.links.add_incoming(structure.store(), LinkType.INPUT_CALC, "structure")
        parameters = orm.Dict(params or {
            "%block ProjectedDensityOfStates": "\nEF -8.0 6.0 0.20 71 eV\n%endblock ProjectedDensityOfStates",
            "%block PDOS_kgrid_Monkhorst_Pack": "\n4 0 0 0.5\n0 1 0 0.0\n0 0 1 0.0\n%endblock PDOS_kgrid_Monkhorst_Pack"
        }).store()
        job.base.links.add_incoming(parameters, LinkType.INPUT_CALC, "parameters")
        job.store()
        work = tmp_path / "job"
        work.mkdir()
        archive = orm.FolderData()
        for name in files:
            archive.base.repository.put_object_from_filelike(BytesIO(b"saved"), name)
        for label, output in [("retrieved", archive), ("output_parameters", orm.Dict({"E_Fermi": -2.})),
                              ("remote_folder", orm.RemoteData(computer=aiida_localhost, remote_path=str(work)))]:
            output.base.links.add_incoming(job, LinkType.CREATE, label)
            output.store()
            output.base.links.add_incoming(wc, LinkType.RETURN, label)
        for node in (job, wc):
            node.set_process_state(ProcessState.FINISHED)
            node.set_exit_status(0)
        return wc, job, work
    return make


def test_reuse_archived_without_transport_or_submission(source, monkeypatch):
    wc, job, work = source(["custom.PDOS.xml"])
    work.rmdir()
    monkeypatch.setattr(orm.RemoteData, "get_authinfo", lambda self: pytest.fail("unexpected connection"))
    monkeypatch.setattr(pdos, "submit", lambda _: pytest.fail("unexpected submission"))
    outcome, result = pdos.launch(wc.uuid, REQUEST, "hsx")
    assert outcome == "open" and result.process_pk == job.pk
    with result.open() as handle:
        assert handle.read() == b"saved"


def test_recheck_remote_cleanup_and_offline(source, monkeypatch):
    wc, _, work = source()
    (work / "custom.PDOS").write_bytes(b"remote result")
    (work / "custom.HSX").write_bytes(b"example")
    (work / "custom.DM").write_bytes(b"example")
    info = pdos.inventory(wc.uuid)
    route, result = pdos.plan(info, REQUEST)
    assert route == "open" and result.location == "workdir"
    with result.open() as handle:
        assert handle.read() == b"remote result"
    changed = {**REQUEST, "mesh": [6, 1, 1]}
    assert pdos.plan(info, changed) == ("hsx", "workdir")
    (work / "custom.HSX").unlink()
    assert pdos.plan(pdos.inventory(wc.uuid), changed)[0] == "scf-dm"
    (work / "custom.DM").unlink()
    (work / "custom.PDOS").unlink()
    work.rmdir()
    assert pdos.plan(pdos.inventory(wc.uuid), changed)[0] == "scf"
    with pytest.raises(ValueError, match="changed"):
        pdos.launch(wc.uuid, changed, "hsx")
    def offline(self):
        raise FileNotFoundError(2, "SSH key unavailable")
    monkeypatch.setattr(orm.RemoteData, "get_authinfo", offline)
    assert pdos.plan(pdos.inventory(wc.uuid), changed)[0] == "unavailable"


def test_prior_projection_and_active_process(source):
    wc, job, _ = source()
    run = orm.CalcJobNode(computer=job.computer, process_type="aiida.calculations:siesta_app.hsx_pdos")
    run.base.links.add_incoming(job.outputs.retrieved, LinkType.INPUT_CALC, "pdos_source")
    run.base.links.add_incoming(orm.Dict(REQUEST).store(), LinkType.INPUT_CALC, "pdos_request")
    run.store()
    run.set_process_state(ProcessState.WAITING)
    assert pdos.launch(wc.uuid, REQUEST, "hsx") == ("pending", run.pk)
    folder = orm.FolderData()
    folder.base.repository.put_object_from_filelike(BytesIO(b"previous"), "aiida.PDOS")
    folder.base.links.add_incoming(run, LinkType.CREATE, "retrieved")
    folder.store()
    run.set_process_state(ProcessState.FINISHED)
    run.set_exit_status(0)
    narrower = {**REQUEST, "emin": -4., "emax": 4., "points": 41}
    action, file = pdos.launch(wc.uuid, narrower, "scf")
    assert action == "open" and file.process_pk == run.pk
    assert not pdos.covers(REQUEST, {**REQUEST, "width": .25})
    assert not pdos.covers(REQUEST, {**REQUEST, "offset": [0., 0., 0.]})
