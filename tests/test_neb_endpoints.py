"""Endpoint checks shared by the app's two SIESTA relaxations."""

from types import SimpleNamespace

import numpy as np
import pytest
from aiida import orm
from aiida.common import AttributeDict

from empasiesta_tools import neb_endpoints as endpoints


@pytest.fixture
def endpoint(aiida_profile_clean, monkeypatch):
    s = orm.StructureData(cell=np.eye(3) * 10)
    s.append_atom(position=(5, 5, 5), symbols="H")
    s.append_atom(position=(6, 5, 5), symbols="H")
    relaxed = s.clone()
    relaxed.reset_sites_positions([[5, 5, 5], [5.75, 5, 5]])
    forces = orm.ArrayData()
    forces.set_array("forces", np.array([[0.5, 0, 0], [0, 0, 0.02]]))
    job = SimpleNamespace(
        pk=3, outputs=AttributeDict({"output_structure": relaxed, "forces_and_stress": forces})
    )
    monkeypatch.setattr(endpoints, "final_calculation", lambda uid: job)
    monkeypatch.setattr(endpoints, "final_geometry", lambda job: relaxed)
    return SimpleNamespace(uuid="example"), s, job


def test_endpoint_forces_and_constraints(endpoint):
    pytest.importorskip("surfaces_tools.widgets.inputs")
    process, original, job = endpoint
    result = endpoints.checked_endpoint(process, original, [0], 0.04)
    assert result is job.outputs["output_structure"]
    with pytest.raises(ValueError, match="exceeds"):
        endpoints.checked_endpoint(process, original, [], 0.04)
    with pytest.raises(ValueError, match="Fixed atoms moved"):
        endpoints.checked_endpoint(process, original, [1], 0.04)


def test_missing_endpoint_forces_stop_preparation(endpoint):
    process, original, job = endpoint
    del job.outputs["forces_and_stress"]
    with pytest.raises(ValueError, match="Missing endpoint geometry or forces"):
        endpoints.checked_endpoint(process, original, [], 0.04)


def test_no_fallback_to_original_geometry(endpoint, monkeypatch):
    process, original, _ = endpoint

    def reject(job):
        raise ValueError("SIESTA's parser could not establish the final geometry.")

    monkeypatch.setattr(endpoints, "final_geometry", reject)
    with pytest.raises(ValueError, match="parser"):
        endpoints.checked_endpoint(process, original, [], 0.04)


@pytest.mark.parametrize("bad", [np.zeros((1, 3)), np.full((2, 3), np.nan)])
def test_bad_forces_stop_preparation(endpoint, bad):
    pytest.importorskip("surfaces_tools.widgets.inputs")
    process, original, job = endpoint
    job.outputs["forces_and_stress"].set_array("forces", bad)
    with pytest.raises(ValueError, match="Invalid endpoint"):
        endpoints.checked_endpoint(process, original, [], 0.04)


def test_relaxed_path_replaces_only_endpoints(aiida_profile_clean):
    pytest.importorskip("surfaces_tools.widgets.inputs")
    from empasiesta_tools.neb_endpoints import SiestaNEBWorkChain

    def structure(x):
        geometry = orm.StructureData(cell=np.eye(3) * 10)
        geometry.append_atom(position=(x, 5, 5), symbols="H")
        return geometry.store()

    original = {"image_0": structure(1), "image_1": structure(4), "image_2": structure(8)}
    outputs = {"relaxed_initial": structure(2), "relaxed_final": structure(7)}
    preparation = SimpleNamespace(
        inputs=SimpleNamespace(anchors=original, intermediates=orm.Int(1)),
        outputs=outputs,
        out=outputs.__setitem__,
    )
    SiestaNEBWorkChain.prepare_path(preparation)
    path = outputs["starting_path"]
    np.testing.assert_allclose(path.get_array("positions")[:, 0, 0], [2, 3, 4, 5.5, 7])
    assert path.creator.inputs.image_0.uuid == outputs["relaxed_initial"].uuid
    assert path.creator.inputs.image_1.uuid == original["image_1"].uuid
    assert path.creator.inputs.image_2.uuid == outputs["relaxed_final"].uuid
    assert original["image_0"].get_ase().positions[0, 0] == 1


def test_preparation_view_identifies_paused_child(aiida_profile_clean):
    from aiida.common.links import LinkType
    from aiida_siesta.utils.neb_driver import neb_script
    from plumpy import ProcessState

    from empasiesta_tools.neb import PREPARED_NEB
    from empasiesta_tools.widgets.neb import result_widget

    parent = orm.WorkChainNode(process_type=PREPARED_NEB)
    for i in range(2):
        structure = orm.StructureData(cell=np.eye(3) * 10)
        structure.append_atom(position=(1 + i, 5, 5), symbols="H")
        parent.base.links.add_incoming(
            structure.store(), LinkType.INPUT_WORK, f"anchors__image_{i}"
        )
    parent.base.links.add_incoming(neb_script().store(), LinkType.INPUT_WORK, "neb_script")
    parent.store()
    parent.set_process_state(ProcessState.WAITING)
    child = orm.WorkChainNode(process_type="aiida.workflows:siesta.recovery")
    child.base.links.add_incoming(parent, LinkType.CALL_WORK, "relax_initial")
    child.store()
    child.set_process_state(ProcessState.RUNNING)
    child.set_process_status("Check the <checkpoint>")
    child.pause()
    widget = result_widget(parent.uuid)
    assert f"CG {child.pk} (paused)" in widget.value
    assert "&lt;checkpoint&gt;" in widget.value
    assert "Final endpoint" in widget.value and "not started" in widget.value
    assert (
        widget.checkpoint_summary["endpoint_relaxations"]["initial"]["workflow_uuid"] == child.uuid
    )
    assert "path_uuid" not in widget.checkpoint_summary
