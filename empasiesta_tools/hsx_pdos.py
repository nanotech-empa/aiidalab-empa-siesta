"""Portable HSX postprocessor. The file is staged as the executable by AiiDA."""
import hashlib
import json
from pathlib import Path
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import sisl
from sisl.io.sile import MissingFermiLevelWarning


def read_hamiltonian(hsx, geometry):
    hsx = Path(hsx)
    original = hsx.stat()
    reader = sisl.get_sile(hsx)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingFermiLevelWarning)
        ef = reader.read_fermi_level()
        if ef is None or not np.isfinite(ef):
            raise ValueError("The HSX has no usable Fermi level.")
        h = reader.read_hamiltonian()  # sisl references its eigenvalues to the stored Ef.
    g = h.geometry
    if not h.spin.is_diagonal:
        raise ValueError("Use native SIESTA for this spin representation.")
    if not np.allclose(g.cell, geometry["cell"], atol=5e-5, rtol=0):
        raise ValueError("HSX cell differs from the selected final structure.")
    if list(g.atoms.Z) != geometry["atomic_numbers"] or [a.tag for a in g.atoms] != geometry["kinds"]:
        raise ValueError("HSX species or site order differs from the final structure.")
    fractional = (g.xyz - geometry["positions"]) @ np.linalg.inv(g.cell)
    periodic = np.asarray(geometry["pbc"], dtype=bool)
    fractional[:, periodic] -= np.rint(fractional[:, periodic])
    if not np.allclose(fractional @ g.cell, 0, atol=5e-5):
        raise ValueError("HSX atomic positions differ from the final structure.")

    return h, ef, original


def source_digest(hsx, original):
    with hsx.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    current = hsx.stat()
    if (original.st_ino, original.st_size, original.st_mtime_ns) != (current.st_ino, current.st_size, current.st_mtime_ns):
        raise ValueError("The HSX changed during projection.")
    return digest


def project(hsx, request, geometry):
    hsx = Path(hsx)
    h, ef, original = read_hamiltonian(hsx, geometry)
    g = h.geometry
    energy = np.linspace(request["emin"], request["emax"], request["points"])
    width = request["width"]

    def gaussian(delta):
        # SIESTA pdosk.F90 uses exp(-(delta/w)**2) truncated at sqrt(20)*w.
        return np.where(abs(delta) < np.sqrt(20) * width,
                        np.exp(-(delta / width)**2) / (np.sqrt(np.pi) * width), 0.0)

    nspin = 2 if h.spin.is_polarized else 1
    mesh = np.array(request["mesh"])
    offset = np.array(request["offset"])
    pdos = np.zeros((nspin, h.no, energy.size))
    for index in np.ndindex(*mesh):
        k = (index + offset) / mesh
        for spin in range(nspin):
            state = h.eigenstate(k=k, spin=spin)
            pdos[spin] += state.PDOS(energy, distribution=gaussian)[0]
    pdos /= np.prod(mesh)
    if not np.isfinite(pdos).all():
        raise ValueError("Non-finite orbital projections.")

    digest = source_digest(hsx, original)
    root = ET.Element("pdos", generator=f"sisl {sisl.__version__}", hsx_sha256=digest)
    ET.SubElement(root, "nspin").text = str(nspin)
    ET.SubElement(root, "norbitals").text = str(h.no)
    ET.SubElement(root, "fermi_energy", units="eV").text = str(ef)
    ET.SubElement(root, "energy_values", units="eV").text = " ".join(map(str, energy + ef))
    io = 0
    for ia, atom in enumerate(g.atoms):
        for orb in atom.orbitals:
            attrs = dict(index=io + 1, atom_index=ia + 1, species=atom.tag, Z=atom.Z,
                         n=orb.n, l=orb.l, m=orb.m, z=orb.zeta)
            elem = ET.SubElement(root, "orbital", {k: str(v) for k, v in attrs.items()})
            ET.SubElement(elem, "data").text = " ".join(map(str, pdos[:, io].T.flat))
            io += 1
    return ET.ElementTree(root)


def projected_bands(hsx, request, geometry):
    """Energies relative to Ef and signed orbital Mulliken weights, for each spin and k."""
    hsx = Path(hsx)
    h, ef, original = read_hamiltonian(hsx, geometry)
    vertices = np.asarray(request["vertices"], dtype=float)
    steps = request["intervals"]
    k = np.vstack([vertices[:1], *[np.linspace(a, b, steps + 1)[1:]
                                    for a, b in zip(vertices[:-1], vertices[1:])]])
    bands = slice(request["first"] - 1, request["last"] or h.no)
    if bands.start >= h.no or bands.stop > h.no:
        raise ValueError(f"This Hamiltonian has {h.no} bands per spin.")
    nspin = 2 if h.spin.is_polarized else 1
    energies = np.empty((nspin, len(k), bands.stop - bands.start))
    weights = np.empty((*energies.shape, h.no), dtype=np.float32)
    for spin in range(nspin):
        for i, point in enumerate(k):
            state = h.eigenstate(k=point, spin=spin)
            energies[spin, i] = state.eig[bands]
            population = state.sub(np.arange(bands.start, bands.stop)).norm2(projection="orbital").real
            if not np.allclose(population.sum(axis=1), 1.0, atol=1e-6, rtol=0):
                raise ValueError("Orbital weights do not sum to one.")
            weights[spin, i] = population
    if not np.isfinite(energies).all() or not np.isfinite(weights).all():
        raise ValueError("Non-finite band energies or orbital weights.")
    sites, shells, kinds = [], [], []
    for site, atom in enumerate(h.geometry.atoms):
        for orbital in atom.orbitals:
            sites.append(site + 1)
            shells.append("spdfgh"[orbital.l] if 0 <= orbital.l < 6 else f"l={orbital.l}")
            kinds.append(atom.tag)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(k, axis=0) @ h.geometry.rcell, axis=1))]
    return dict(energies=energies, weights=weights, site=sites, shell=shells, kind=kinds, kpoints=k,
                distance=distance, vertices=np.arange(len(vertices)) * steps, fermi_eV=ef,
                hsx_sha256=source_digest(hsx, original))


if __name__ == "__main__":
    config = json.loads(Path("input.json").read_text())
    if "vertices" in config["request"]:
        result = projected_bands(Path("source.HSX"), config["request"], config["geometry"])
        np.savez_compressed("fatbands.npz", **result)
    else:
        tree = project(Path("source.HSX"), config["request"], config["geometry"])
        tree.write("pdos.tmp", encoding="utf-8")
        Path("pdos.tmp").replace("aiida.PDOS")
