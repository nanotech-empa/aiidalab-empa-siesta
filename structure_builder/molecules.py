"""Molecules: a library (ASE's G2 set) or built from a SMILES string, and finding the symmetrically
unique adsorption sites (ontop, bridge, hollow) on an arbitrary slab-like substrate so one can be placed
there - not limited to the surfaces ASE's own `add_adsorbate` named sites cover, which only work for a
slab built from `ase.build` in the same session.
"""
import numpy as np
from ase import Atoms
from ase.build import molecule as _ase_molecule
from ase.collections import g2
from scipy.spatial import Delaunay, Voronoi, cKDTree

MOLECULES = sorted(g2.names)

SITE_TOL = 0.3          # Å: atoms within this of the highest surface atom count as "the surface layer"
LAYER_TOL = 0.3         # Å: z-spacing used to group atoms into atomic layers below the surface
MERGE_TOL = 0.2         # Å: candidate sites closer than this (after wrapping) are the same site


def molecule_from_library(name):
    """A copy of a named molecule from ASE's G2 database, centred on its own centre of mass."""
    atoms = _ase_molecule(name)
    atoms.positions -= atoms.get_center_of_mass()
    return atoms


def molecule_from_smiles(smiles, seed=0xC0FFEE):
    """A 3D structure for a SMILES string, built with RDKit: explicit hydrogens, one embedded
    conformer, a quick MMFF cleanup where force-field parameters exist for it. Centred on its own
    centre of mass, same as `molecule_from_library`."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError:
        raise ValueError("reading a SMILES string needs the 'rdkit' package, which is not installed")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"'{smiles}' is not a valid SMILES string")
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True) != 0:
        raise ValueError(f"could not generate 3D coordinates for '{smiles}'")
    try:
        AllChem.MMFFOptimizeMolecule(mol)
    except Exception:
        pass             # no force-field parameters for this molecule: keep the raw embedding
    conf = mol.GetConformer()
    positions = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    atoms = Atoms(symbols, positions=positions)
    atoms.positions -= atoms.get_center_of_mass()
    return atoms


def rotate(atoms, angle, axis):
    """A copy of `atoms` rotated about its own centre of mass (not the cell origin)."""
    out = atoms.copy()
    com = out.get_center_of_mass()
    out.positions -= com
    out.rotate(angle, axis)
    out.positions += com
    return out


def molecule_bonds(mol, mult=1.15):
    """Index pairs (i, j), i < j, of atoms in `mol` within `mult` times the sum of their covalent radii -
    a simple bond list for drawing a molecule as sticks, not a rigorous valence/bond-order assignment."""
    from ase.neighborlist import natural_cutoffs, neighbor_list
    if len(mol) < 2:
        return []
    i, j = neighbor_list("ij", mol, natural_cutoffs(mol, mult=mult))
    return sorted({(int(a), int(b)) if a < b else (int(b), int(a)) for a, b in zip(i, j)})


def place(slab, adsorbate, xy, height, anchor=0):
    """`slab` with `adsorbate` translated so its `anchor`-th atom sits at (xy, top layer z + height),
    the rest of the molecule carried along rigidly (its orientation is whatever the caller already set,
    e.g. with `rotate`) - the same convention as `ase.build.add_adsorbate`."""
    out = slab.copy()
    mol = adsorbate.copy()
    z_top = out.positions[_surface_layer(out), 2].max()
    shift = np.array([xy[0], xy[1], z_top + height]) - mol.positions[anchor]
    mol.positions += shift
    combined = out + mol
    combined.pbc = out.pbc
    return combined


def _surface_layer(slab, tol=SITE_TOL):
    """Indices of the slab's top atomic layer (every atom within `tol` of the highest z)."""
    z = slab.positions[:, 2]
    return np.where(z >= z.max() - tol)[0]


def atomic_layers(slab, tol=LAYER_TOL):
    """Atom indices grouped into atomic layers, top layer first, by clustering z within `tol` of the
    first (highest) atom of each layer."""
    order = np.argsort(-slab.positions[:, 2])
    layers, current, ref_z = [], [order[0]], slab.positions[order[0], 2]
    for idx in order[1:]:
        zi = slab.positions[idx, 2]
        if ref_z - zi > tol:
            layers.append(current)
            current, ref_z = [idx], zi
        else:
            current.append(idx)
    layers.append(current)
    return layers


def _periodic_points(xy, cell2d, radius):
    """`xy` (N, 2) plus every periodic image within `radius` of the cell, as a flat (M, 2) array,
    for a Delaunay/Voronoi construction that is correct across the periodic cell boundary."""
    ks = [int(np.ceil(radius / np.linalg.norm(cell2d[i]))) + 1 for i in range(2)]
    shifts = [(i, j) for i in range(-ks[0], ks[0] + 1) for j in range(-ks[1], ks[1] + 1)]
    return np.concatenate([xy + i * cell2d[0] + j * cell2d[1] for i, j in shifts])


def _wrap(xy, cell2d):
    """`xy` (N, 2) wrapped into the [0, 1) fractional cell, back in Cartesian coordinates."""
    frac = xy @ np.linalg.inv(cell2d.T).T
    frac -= np.floor(frac + 1e-7)
    return frac @ cell2d


def _dedupe(xy, cell2d, tol=MERGE_TOL):
    """Unique points of `xy` (already wrapped into the cell), merging ones within `tol` of each other
    across the periodic boundary. A large supercell hands this a raw candidate for every repeat of the
    same site across the whole cell (thousands of them), but wrapping already puts every repeat at very
    nearly the same point except the rare one split across a cell edge - so an exact-grid `np.unique`
    collapses almost everything cheaply first, leaving only a handful of points for the slower
    boundary-aware KD-tree + union-find pass that follows."""
    if len(xy) == 0:
        return xy
    grid = tol / 2
    _, first = np.unique(np.round(xy / grid).astype(np.int64), axis=0, return_index=True)
    xy = xy[first]

    shifts = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]) @ cell2d
    center = len(shifts) // 2                               # shift (0, 0)
    expanded = np.concatenate([xy + s for s in shifts])
    origin = np.tile(np.arange(len(xy)), len(shifts))
    is_center = np.arange(len(expanded)) // len(xy) == center

    parent = list(range(len(expanded)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in cKDTree(expanded).query_pairs(tol, output_type="ndarray"):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[ra] = rb

    groups = {}
    for i in range(len(expanded)):
        groups.setdefault(root(i), []).append(i)
    kept = [xy[origin[next(m for m in members if is_center[m])]]
           for members in groups.values() if any(is_center[m] for m in members)]
    return np.array(kept) if kept else np.empty((0, 2))


def _site_degree(xy_site, tree, tol=0.15):
    """How many surface atoms are (equally) nearest to `xy_site`: 3 for a triangular hollow, 4 for a
    square one. `tree` is a cKDTree of the periodic-image-extended surface points."""
    d, _ = tree.query(xy_site, k=6)
    return int(np.sum(d < d[0] + tol))


def _hollow_subtype(xy_site, slab, layers, tol=0.4):
    """"fcc" if a 3rd-layer atom sits under this site, "hcp" if a 2nd-layer atom does, else ""."""
    if len(layers) >= 2:
        below2 = slab.positions[layers[1], :2]
        if np.any(np.linalg.norm(below2 - xy_site, axis=1) < tol):
            return "hcp"
    if len(layers) >= 3:
        below3 = slab.positions[layers[2], :2]
        if np.any(np.linalg.norm(below3 - xy_site, axis=1) < tol):
            return "fcc"
    return ""


def find_adsorption_sites(slab, tol=SITE_TOL):
    """The symmetrically unique ontop, bridge and hollow sites on `slab`'s top surface.

    Returns a list of (xy, label) pairs, (x, y) in the structure's own coordinates. Sites are found
    geometrically (Delaunay edges for bridges, Voronoi vertices for hollows - both generalize correctly
    to square as well as triangular surface lattices) and reduced to one representative per symmetry
    orbit with spglib when it is installed; without it, only exact periodic duplicates are merged, so a
    few extra symmetry-equivalent sites may be listed.
    """
    cell2d = slab.cell.array[:2, :2]
    surf = _surface_layer(slab, tol)
    xy = slab.positions[surf, :2]
    symbols = np.array(slab.get_chemical_symbols())[surf]
    layers = atomic_layers(slab)

    spacing = min(np.linalg.norm(cell2d[0]), np.linalg.norm(cell2d[1]))
    radius = 2 * spacing + 6.0
    pts = _periodic_points(xy, cell2d, radius)
    tile = max(1, len(pts) // len(xy))
    sym_tiled = np.tile(symbols, tile)[: len(pts)]
    tree = cKDTree(pts)

    # the nearest-neighbour distance sets the scale for a real bond: Delaunay triangulating a square (or
    # near-square) lattice is degenerate and also produces a diagonal edge across each cell, almost twice
    # as long as a real bond and landing exactly on the hollow site it would otherwise be confused with
    nn_dist, _ = tree.query(xy, k=2)
    nn_scale = np.median(nn_dist[:, 1])

    tri = Delaunay(pts)
    edges = {tuple(sorted((s[a], s[b]))) for s in tri.simplices for a, b in ((0, 1), (1, 2), (2, 0))
            if np.linalg.norm(pts[s[a]] - pts[s[b]]) <= 1.3 * nn_scale}

    out = []
    for xy0, sym in zip(_wrap(xy, cell2d), symbols):
        out.append((xy0, f"ontop ({sym})"))

    bridge_xy = _dedupe(_wrap(np.array([(pts[a] + pts[b]) / 2 for a, b in edges]), cell2d), cell2d)
    for xy0 in bridge_xy:
        d, i = tree.query(xy0, k=2)
        a, b = sorted((sym_tiled[i[0]], sym_tiled[i[1]]))
        out.append((xy0, f"bridge ({a}–{b}, {d.sum():.2f} Å)"))

    vor = Voronoi(pts)
    hollow_xy = _dedupe(_wrap(vor.vertices, cell2d), cell2d)
    for xy0 in hollow_xy:
        degree = _site_degree(xy0, tree)
        if degree >= 4:
            out.append((xy0, "hollow (4-fold)"))
        else:
            sub = _hollow_subtype(xy0, slab, layers)
            out.append((xy0, f"hollow ({sub})" if sub else "hollow"))

    return _reduce_by_symmetry(out, slab, cell2d)


def _top_layer_operations(slab, top_frac, symprec=1e-3):
    """spglib's symmetry operations of the full 3D cell, kept only if they also map the top layer's own
    atoms onto the top layer (not onto some other layer): a slab's artificial vacuum-direction periodicity
    makes spglib report extra operations that relate different layers through the vacuum gap, which are
    not real symmetries of "the top surface" and would otherwise merge unrelated site types.

    spglib itself is fast even for a large supercell (it works from the primitive cell outward), but
    checking each of its operations against every top-layer atom with an all-pairs distance matrix is
    O(n_ops x n_atoms^2) and dominates the runtime for a big slab - a KD-tree nearest-neighbour query
    brings each check down to O(n_atoms log n_atoms)."""
    import spglib
    cell = slab.cell.array
    frac = slab.get_scaled_positions(wrap=True)
    numbers = slab.get_atomic_numbers()
    dataset = spglib.get_symmetry((cell, frac, numbers), symprec=symprec)
    if dataset is None:
        return []
    cell2d = cell[:2, :2]
    xy_top, z_top = (top_frac @ cell)[:, :2], top_frac[:, 2]
    pad_xy = np.concatenate([xy_top + i * cell2d[0] + j * cell2d[1]
                             for i in (-1, 0, 1) for j in (-1, 0, 1)])
    pad_z = np.tile(z_top, 9)
    tree = cKDTree(pad_xy)
    tol_cart = max(symprec * np.linalg.norm(cell2d[0]), 0.02)
    z_tol = 10 * symprec

    kept = []
    for R, t in zip(dataset["rotations"], dataset["translations"]):
        image = (top_frac @ R.T + t) % 1.0
        d, idx = tree.query((image @ cell)[:, :2])
        dz = np.abs(pad_z[idx] - image[:, 2]) % 1.0
        if np.all(d < tol_cart) and np.all(np.minimum(dz, 1 - dz) < z_tol):
            kept.append((R, t))
    return kept


def _reduce_by_symmetry(sites, slab, cell2d):
    """One representative per symmetry orbit of `sites`, using the slab's own symmetry operations
    restricted to ones that keep the top layer invariant (see `_top_layer_operations`).

    The orbit of every site under every operation is computed in one batched numpy call rather than a
    Python loop over (site, operation) pairs: for a few hundred sites and a few hundred operations (a
    highly symmetric, large supercell can have both), that loop means millions of tiny individual numpy
    calls, whose per-call overhead dominates the runtime even though each one is trivial.
    """
    cell = slab.cell.array
    frac_all = slab.get_scaled_positions(wrap=True)
    z = slab.positions[:, 2]
    top_frac = frac_all[z >= z.max() - SITE_TOL]
    z_top_frac = top_frac[:, 2].mean()
    try:
        ops = _top_layer_operations(slab, top_frac)
    except ImportError:
        return [(xy, label) for xy, label in sites]       # translational duplicates only, already merged
    if not ops:
        return sites

    R = np.array([r for r, _ in ops])                                  # (n_ops, 3, 3)
    t = np.array([tt for _, tt in ops])                                # (n_ops, 3)
    site_frac = np.array([np.linalg.solve(cell.T, [xy[0], xy[1], z_top_frac]) for xy, _ in sites])

    images = (np.einsum("oij,sj->soi", R, site_frac) + t[None, :, :]) % 1.0
    image_xy = np.round(np.einsum("soj,jk->sok", images, cell)[:, :, :2], 2)

    seen, out = set(), []
    for (xy, label), keys in zip(sites, image_xy):
        keys = {tuple(k) for k in keys}
        if seen.isdisjoint(keys):
            out.append((xy, label))
            seen |= keys
    return out
