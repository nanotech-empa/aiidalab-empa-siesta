"""Stored geometry links in the SIESTA NEB viewer."""

import asyncio
from base64 import b64decode
from io import StringIO
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from aiida import orm
from aiida.common import LinkType
from ase.io import read
from plumpy import ProcessState

from empasiesta_tools.widgets.neb import result_widget


@pytest.fixture
def path_result(aiida_profile_clean):
    frames = []
    for x in (1.0, 1.2, 1.4):
        frame = orm.StructureData(cell=np.diag([8.0, 7.0, 9.0]), pbc=(True, False, True))
        frame.append_atom(position=(x, 1.0, 1.0), symbols="H", name="H1", mass=2.0)
        frames.append(frame)
    path = orm.TrajectoryData(structurelist=frames)
    path.base.attributes.set_many(
        {"kinds": [k.get_raw() for k in frames[0].kinds], "neb_iterations": 8}
    )
    path.set_array("energies", np.array([-1.0, -0.8, -0.9]))
    path.set_array("reaction_coordinates", np.array([0.0, 0.2, 0.4]))
    path.set_array("max_force", np.array([0.2, 0.03, 0.25]))
    path.store()
    work = orm.WorkChainNode(process_type="aiida.workflows:siesta.neb_recovery").store()
    path.base.links.add_incoming(work, LinkType.RETURN, "neb_output_package")
    work.set_process_state(ProcessState.FINISHED)
    work.set_exit_status(0)
    return work.uuid


def assert_link(html, ref):
    assert f'./export_structure.ipynb?uuid={ref["uuid"]}"' in html
    assert f'PK {ref["pk"]} · View &amp; export' in html
    assert 'target="_blank"' in html


def read_download(link):
    return read(StringIO(b64decode(re.search('base64,([^"]+)', link.value)[1]).decode()), ":", format="extxyz")


def test_xyz_downloads_do_not_store_nodes(path_result):
    path = orm.load_node(path_result).outputs.neb_output_package
    count = orm.QueryBuilder().append(orm.Node).count()
    widget = result_widget(path_result)
    frames = read_download(widget.download_path)
    assert len(frames) == 3
    for i in (0, 2, 1):
        widget.image_slider.value = i
        assert not widget.replica_link.value
        assert f"image {i}" in widget.save_replica.description
        (single,) = read_download(widget.download_replica)
        for atoms in (single, frames[i]):
            np.testing.assert_allclose(atoms.positions, path.get_array("positions")[i])
            np.testing.assert_allclose(atoms.cell, path.get_array("cells")[i])
            assert tuple(atoms.pbc) == tuple(path.pbc)
            assert atoms.info["neb_image"] == i
            assert atoms.arrays["kind_name"].tolist() == ["H1"]
            assert atoms.get_chemical_symbols() == ["H"]
            np.testing.assert_allclose(atoms.get_masses(), [2.0])
    assert orm.QueryBuilder().append(orm.Node).count() == count


def test_save_one_replica_once(path_result, monkeypatch):
    path = orm.load_node(path_result).outputs.neb_output_package
    monkeypatch.setitem(
        sys.modules, "surfaces_tools.utils", SimpleNamespace(ase_to_thumbnail=lambda atoms: "png")
    )
    widget = result_widget(path_result)
    other = result_widget(path_result)
    widget.image_slider.value = 1
    next(c for c in widget.children if getattr(c, "description", "") == "Show replica overview").click()
    assert "export_structure" not in widget.children[-1].value
    assert orm.QueryBuilder().append(orm.StructureData).count() == 0
    async def save_from_widget():
        widget.save_replica.click()
        assert widget.save_replica.disabled
        await widget.save_replica.task
        assert not widget.save_replica.disabled

    asyncio.run(save_from_widget())
    ref = widget.checkpoint_summary["saved_replicas"][1]
    assert_link(widget.replica_link.value, ref)
    assert widget.save_replica.layout.display == "none"
    cards = widget.children[-1].value.split("<figure>")[1:]
    assert len(cards) == 3
    assert_link(cards[1], ref)
    assert all("export_structure" not in cards[i] for i in (0, 2))
    saved = orm.load_node(ref["uuid"])
    assert saved.creator.inputs.trajectory.uuid == path.uuid
    assert saved.creator.inputs.index.value == 1
    assert saved.get_kind("H1").mass == 2.0
    assert saved.pbc == tuple(path.pbc)
    np.testing.assert_allclose(saved.cell, path.get_array("cells")[1])
    np.testing.assert_allclose(saved.get_ase().positions, path.get_array("positions")[1])
    for view in (widget, other, result_widget(path_result)):
        view.image_slider.value = 0
        assert not view.replica_link.value
        view.image_slider.value = 1
        if view is other:
            view.save_replica.click()
        assert_link(view.replica_link.value, ref)
    assert orm.QueryBuilder().append(orm.StructureData).count() == 1
