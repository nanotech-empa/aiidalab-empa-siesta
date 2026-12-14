"""Reading structure files and turning them into 2D layers (no widgets).

A layer has its two periodic vectors in the xy plane (right-handed, a1 along x) and the vacuum along z.
Files are accepted with the vacuum along any cell vector; the layer is rotated into this frame.
"""
import os
import tempfile

import numpy as np
from ase import Atoms
from ase.formula import Formula
from ase.io import read
from ase.neighborlist import natural_cutoffs, neighbor_list


def read_structure(name, data):
    """Read a structure from the bytes of an uploaded file, using the file name to pick the format."""
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, os.path.basename(name) or "structure")
    with open(path, "wb") as handle:
        handle.write(bytes(data))
    try:
        return read(path)                      # last image if the file has several
    except Exception as first:
        try:
            return read(path, format="vasp")   # POSCAR / CONTCAR without extension
        except Exception:
            raise ValueError(f"could not read {name}: {first}") from None


def upload_contents(upload):
    """(name, bytes) of the most recently chosen file in an ipywidgets FileUpload (versions 7 and 8).

    With `multiple=False`, picking a file a second time still only lets the person choose one file at a
    time, but some ipywidgets versions leave the previous pick in `.value` instead of replacing it (the
    button's own "(2)", "(3)" ... label is this showing through) — so this always takes the *last* entry,
    the one the person just picked, rather than the first (stale) one. The caller replaces the whole
    widget afterwards (see `ui.fresh_upload`), collapsing its value down to that one entry, so the label
    settles on "(1)" for the file that's actually in use instead of accumulating further.
    """
    value = upload.value
    if isinstance(value, dict):                # ipywidgets 7
        name, item = list(value.items())[-1]
    else:                                      # ipywidgets 8
        item = value[-1]
        name = item["name"]
    return name, bytes(item["content"])


def vacuum_axis(atoms):
    """(axis, gap in Å) of the cell vector with the widest empty slab of space."""
    cell = atoms.cell.array
    frac = atoms.get_scaled_positions(wrap=True)
    best = (None, -1.0)
    for k in range(3):
        i, j = [x for x in range(3) if x != k]
        normal = np.cross(cell[i], cell[j])
        spacing = abs(np.linalg.det(cell)) / np.linalg.norm(normal)   # distance between periodic images
        f = np.sort(frac[:, k])
        gaps = np.diff(np.append(f, f[0] + 1.0))
        gap = gaps.max() * spacing
        if gap > best[1]:
            best = (k, gap)
    return best


def orient_layer(atoms, min_vacuum=4.0):
    """The structure as a 2D layer in the standard frame. Raises ValueError for bulk crystals."""
    if len(atoms) == 0:
        raise ValueError("the file contains no atoms")
    if atoms.cell.rank < 3:
        raise ValueError("the file has no complete 3D cell")
    k, gap = vacuum_axis(atoms)
    if gap < min_vacuum:
        raise ValueError(f"no vacuum found (largest empty gap {gap:.1f} Å): this looks like a bulk crystal, "
                         f"not a layer")
    i, j = [x for x in range(3) if x != k]
    cell = atoms.cell.array
    a1, a2 = cell[i], cell[j]
    n = np.cross(a1, a2)
    n /= np.linalg.norm(n)
    # unwrap along the vacuum axis so the layer is in one piece
    frac = atoms.get_scaled_positions(wrap=True)
    f = np.sort(frac[:, k])
    gaps = np.diff(np.append(f, f[0] + 1.0))
    start = f[(np.argmax(gaps) + 1) % len(f)]
    frac[:, k] = (frac[:, k] - start) % 1.0
    cart = frac @ cell
    # standard frame: x along a1, z along the layer normal
    x = a1 / np.linalg.norm(a1)
    y = np.cross(n, x)
    R = np.array([x, y, n])
    pos = cart @ R.T
    spacing = abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(a1, a2))
    new_cell = np.array([a1 @ R.T, a2 @ R.T, [0.0, 0.0, spacing]])
    new_cell[:2, 2] = 0.0
    layer = Atoms(atoms.get_chemical_symbols(), positions=pos, cell=new_cell, pbc=(True, True, False))
    layer.positions[:, 2] -= layer.positions[:, 2].min()
    if atoms.has("initial_magmoms"):
        layer.set_initial_magnetic_moments(atoms.get_initial_magnetic_moments())
    return layer


def separate_layers(layer, mult=1.15):
    """Groups of atom indices that are not bonded to each other, from bottom to top (e.g. the two
    MoS2 layers of a bulk-like file). Bonds use covalent radii x mult."""
    i, j = neighbor_list("ij", layer, natural_cutoffs(layer, mult=mult))
    parent = list(range(len(layer)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in zip(i, j):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[ra] = rb
    groups = {}
    for a in range(len(layer)):
        groups.setdefault(root(a), []).append(a)
    z = layer.positions[:, 2]
    return sorted(groups.values(), key=lambda g: z[g].mean())


def keep_atoms(layer, indices):
    out = layer[sorted(indices)]
    out.positions[:, 2] -= out.positions[:, 2].min()
    return out


def describe(layer):
    """One-line description: formula, in-plane cell, thickness, atoms."""
    a, b, _, _, _, gamma = layer.cell.cellpar()
    z = layer.positions[:, 2]
    formula = Formula("".join(layer.get_chemical_symbols())).format("metal")
    return (f"{formula} · a = {a:.3f} Å, b = {b:.3f} Å, γ = {gamma:.1f}° · thickness {z.max() - z.min():.2f} Å"
            f" · {len(layer)} atoms")
