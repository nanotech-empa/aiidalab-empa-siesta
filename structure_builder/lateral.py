"""Lateral (in-plane) heterostructures: two 2D materials joined side by side along a common edge.

Both materials are cut into strips with RibbonCutter along their edge direction T. Along the interface
the strips are matched in one dimension (m * |T_A| ~ n * |T_B|) and strained uniaxially; perpendicular
to it nothing is strained. Material B is placed where the broken bonds of A's edge expect partners, so
the interface bonds continue the lattices. Output: a periodic superlattice ...A|B|A|B... or a two-material
ribbon with vacuum on both outer edges. Frame: sheet in the xy plane, interface along y, normal along z.
"""
from dataclasses import dataclass
from math import gcd, sqrt

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from scipy.spatial import cKDTree


@dataclass
class LateralMatch:
    m: int              # periods of A along the interface
    n: int              # periods of B
    length: float       # unstrained length of A along the interface (m |T_A|), Å
    strain: float       # relative strain of B if B alone adapts: m|T_A| / (n|T_B|) - 1

    def label(self):
        return f"{self.m} × A / {self.n} × B · {self.length:.2f} Å · strain {100 * self.strain:+.2f} %"


def find_lateral_matches(len_a, len_b, max_strain=0.03, max_length=40.0, max_results=12):
    """Small (m, n) with m * len_a ~ n * len_b, sorted by length then strain."""
    out = []
    for m in range(1, int(max_length // len_a) + 1):
        for n in range(1, int(max_length // len_b) + 2):
            if gcd(m, n) != 1:
                continue
            e = m * len_a / (n * len_b) - 1
            if abs(e) <= max_strain:
                out.append(LateralMatch(m, n, m * len_a, e))
    out.sort(key=lambda x: (round(x.length, 6), abs(x.strain)))
    return out[:max_results]


# ---------------------------------------------------------------- building blocks

def interface_side(cutter):
    """Which of a Cut's `left` / `right` composition ends up on the +x side of the strip frame that
    build_lateral uses (x across the strip, y along the interface, z the sheet normal). Depends on the
    material's own cell vectors, so it must be computed per cutter rather than assumed."""
    T, W = cutter.cell.cell[0], cutter.cell.cell[1]
    e1 = np.cross(T / np.linalg.norm(T), [0.0, 0.0, 1.0])
    return "right" if W @ e1 > 0 else "left"


class _Strip:
    """A strip of one material in the interface frame: x across, y along the interface, z normal."""

    def __init__(self, cutter, rows, cut, passivant, outer_side):
        symbols, pos, edges, origin, notes = cutter.strip(rows, cut, cut, passivant)
        T = cutter.cell.cell[0]
        t = T / np.linalg.norm(T)
        z = np.array([0.0, 0.0, 1.0])
        e1 = np.cross(t, z)                      # (e1, t, z) is right-handed: a proper rotation
        R = np.array([e1, t, z])
        plus = interface_side(cutter)              # cut side that lies at +x
        self.period = np.linalg.norm(T)
        self.notes = notes
        self.n_main = len(origin)
        # drop passivants on the interface side; outer_side ('+x' or '-x') keeps its passivants
        keep_side = plus if outer_side == "+x" else ("left" if plus == "right" else "right")
        drop = {p for _, _, side, p in edges if p is not None and side != keep_side}
        keep = [k for k in range(len(symbols)) if k not in drop]
        new_index = {old: new for new, old in enumerate(keep)}
        self.symbols = [symbols[k] for k in keep]
        self.pos = pos[keep] @ R.T
        self.edges = [(new_index[a], D @ R.T, "+x" if side == plus else "-x")
                      for a, D, side, p in edges if a in new_index]

    def replicate(self, copies, scale):
        """Repeat `copies` times along the interface and stretch y by `scale`."""
        shift = np.array([0.0, self.period, 0.0])
        pos = np.concatenate([self.pos + c * shift for c in range(copies)])
        pos[:, 1] *= scale
        n = len(self.pos)
        edges = [(a + c * n, D * [1, scale, 1], side) for c in range(copies) for a, D, side in self.edges]
        return list(self.symbols) * copies, pos, edges


def _best_translation(pos_a, edges_a, pos_b, edges_b, side_a, side_b, period, tol=0.6):
    """Translation of B that puts its `side_b` edge atoms where the `side_a` broken bonds of A point,
    maximising the number of matched bonds (positions compared modulo the period along y).

    Candidate translations are the same ones a direct pairwise search would try (one per (A bond,
    B atom) pair); this version scores them with vectorised numpy instead of four nested Python loops,
    which matters once a lateral match replicates a material tens of times (m, n large) and the edge
    lists grow with it — the direct search is O(Ka^2 Kb^2) in slow per-element Python calls, this is the
    same O(Ka^2 Kb^2) comparisons but as batched array ops, orders of magnitude faster in practice.
    """
    ia = [k for k, (_, _, s) in enumerate(edges_a) if s == side_a]
    ib = [k for k, (_, _, s) in enumerate(edges_b) if s == side_b]
    if not ia or not ib:
        raise ValueError("no broken bonds at the interface: choose another edge termination")
    Pa = np.array([pos_a[edges_a[k][0]] for k in ia])     # (Ka, 3)
    Da = np.array([edges_a[k][1] for k in ia])            # (Ka, 3)
    Pb = np.array([pos_b[edges_b[k][0]] for k in ib])     # (Kb, 3)
    Db = np.array([edges_b[k][1] for k in ib])            # (Kb, 3)
    targets = Pa + Da                                      # (Ka, 3): where each A bond points

    best_key, best_t = None, None
    for i in range(len(Pa)):                              # chunk over A's bonds to bound memory
        cand = Pa[i] + (Da[i] - Db) / 2 - Pb               # (Kb, 3): one candidate t per B atom
        src = Pb[None, :, :] + cand[:, None, :]            # (Kb_cand, Kb_src, 3)
        diff = src[:, :, None, :] - targets[None, None, :, :]      # (Kb_cand, Kb_src, Ka, 3)
        diff[..., 1] -= period * np.round(diff[..., 1] / period)   # periodic along the interface
        close = np.linalg.norm(diff, axis=-1) < tol                # (Kb_cand, Kb_src, Ka)
        scores = close.any(axis=1).sum(axis=1)                     # (Kb_cand,): matched targets per t
        for j in range(len(cand)):                         # same tie-break and first-wins order as a
            key = (int(scores[j]), -abs(cand[j, 1]))        # direct nested search over (i, j)
            if best_key is None or key > best_key:
                best_key, best_t = key, cand[j]
    return best_t, best_key[0], len(Pa)


def _wrap_periodic(pos, cell, pbc):
    """`pos` with its periodic-axis components folded into [-half cell, +half cell).

    Two atoms can be many whole unit cells apart in their raw coordinates (e.g. two independently built
    strips placed by translating one of them) and still end up physically close once that periodicity is
    accounted for; wrapping first guarantees every point is within one cell of the origin, so a small,
    fixed number of neighbouring images (`_periodic_images`) is always enough to find the true nearest
    periodic copy — without it, a fixed image count can miss a pair that only coincides several cells over.
    """
    periodic = [a for a in range(3) if pbc[a]]
    if not periodic:
        return pos
    M = cell[np.ix_(periodic, periodic)]             # periodic lattice vectors, periodic-axis components
    frac = np.linalg.solve(M.T, pos[:, periodic].T).T
    frac -= np.round(frac)
    pos = pos.copy()
    pos[:, periodic] = frac @ M
    return pos


def _periodic_images(pos, cell, pbc, radius):
    """`pos` (already wrapped near the origin by `_wrap_periodic`) plus its periodic images, along
    whichever axes `pbc` marks periodic, out to `radius`. One image each way is not always enough — if a
    periodic axis is itself short (as the interface-side one briefly is here, before `_widen` has opened
    it up), a point within `radius` of the origin can still need two or more cells of shift to reach.
    """
    shifts = [np.zeros(3)]
    for axis in range(3):
        if pbc[axis]:
            k = max(1, int(np.ceil(radius / np.linalg.norm(cell[axis]))))
            shifts = [s + d * cell[axis] for s in shifts for d in range(-k, k + 1)]
    return np.concatenate([pos + s for s in shifts]), len(shifts)


_SEARCH_RADIUS = 4.0   # Å: comfortably past any realistic covalent-contact distance


def _min_cross_ratio(symbols, positions, tags, cell, pbc):
    """Smallest (distance / sum of covalent radii) between an atom of A and an atom of B, out to
    `_SEARCH_RADIUS` (closer pairs always found; a true separation beyond it is reported as `inf`,
    which reads as "not clashing" either way, so the cutoff only needs to clear the clash threshold).

    A direct nearest-neighbour query (a KD-tree plus explicit periodic images), not ase.neighbor_list:
    that bins the whole cell, so its cost depends on the cell's size rather than on how many atoms are
    in it — pathologically slow (and, for a wide ribbon with a long interface period, liable to exhaust
    memory) on the oversized scratch cells `_widen` briefly builds while probing a gap.
    """
    wrapped = _wrap_periodic(positions, cell, pbc)
    pos0, pos1 = wrapped[tags == 0], wrapped[tags == 1]
    if len(pos0) == 0 or len(pos1) == 0:
        return np.inf
    images1, n_images = _periodic_images(pos1, cell, pbc, _SEARCH_RADIUS)
    d, nearest = cKDTree(images1).query(pos0)
    r = np.array([covalent_radii[atomic_numbers[x]] for x in symbols])
    r0, r1 = r[tags == 0], np.tile(r[tags == 1], n_images)
    return float(np.min(d / (r0 + r1[nearest])))


def _widen(symbols, pos, tags, cell, pbc, move, min_ratio=0.85, step=0.05, limit=3.0):
    """Increase a gap (move(delta) returns new positions and cell) until no A-B pair is closer than
    min_ratio x (sum of covalent radii). Returns (positions, cell, widened by Å)."""
    widened = 0.0
    while _min_cross_ratio(symbols, pos, tags, cell, pbc) < min_ratio and widened < limit:
        widened += step
        pos, cell = move(widened)
    return pos, cell, widened


def build_lateral(cutter_a, rows_a, cut_a, cutter_b, rows_b, cut_b, match, strained="B",
                  kind="superlattice", passivant="", vacuum=7.5, shift=0.0):
    """Join strip A (left) and strip B (right).

    strained: 'A', 'B' or 'both' (uniaxial strain along the interface, shared as a geometric mean);
    kind: 'superlattice' (periodic across, two interfaces) or 'ribbon' (vacuum, outer edges passivated);
    shift: extra translation of B along the interface (Å).
    Returns (atoms, info).
    """
    ribbon = kind == "ribbon"
    A = _Strip(cutter_a, rows_a, cut_a, passivant if ribbon else "", "-x")
    B = _Strip(cutter_b, rows_b, cut_b, passivant if ribbon else "", "+x")
    La, Lb = match.m * A.period, match.n * B.period
    L = {"A": Lb, "B": La, "both": sqrt(La * Lb)}[strained]
    sym_a, pos_a, edges_a = A.replicate(match.m, L / La)
    sym_b, pos_b, edges_b = B.replicate(match.n, L / Lb)

    t, matched, total = _best_translation(pos_a, edges_a, pos_b, edges_b, "+x", "-x", L)
    pos_b = pos_b + t + [0.0, shift, 0.0]
    info = {"length": L, "strain_A": L / La - 1, "strain_B": L / Lb - 1,
            "interface_bonds": [(matched, total)], "widened": [], "notes": A.notes + B.notes}
    symbols = sym_a + sym_b
    tags = np.array([0] * len(sym_a) + [1] * len(sym_b))
    span = np.ptp(np.concatenate([pos_a, pos_b]), axis=0)
    # x and z are never periodic in this probe (pbc below), so their size plays no part in the distance
    # check and only needs to be large enough for a well-formed cell; only y (the true, periodic
    # interface length L) matters for correctness here.
    big = np.array([[span[0] + 2.0, 0, 0], [0, L, 0], [0, 0, span[2] + 2.0]])

    # first interface (A | B): open it up if the lattices do not continue into each other
    def move_b(delta):
        return np.concatenate([pos_a, pos_b + [delta, 0, 0]]), big
    positions, _, widened = _widen(symbols, np.concatenate([pos_a, pos_b]), tags, big, (False, True, False),
                                   move_b)
    pos_b = positions[len(sym_a):]
    info["widened"].append(widened)

    if ribbon:
        span = positions.max(axis=0) - positions.min(axis=0)
        cell_x = np.array([span[0] + 2 * vacuum, 0.0, 0.0])
    else:
        # second interface: B's right edge bonds to the periodic image of A's left edge
        t2, matched2, total2 = _best_translation(pos_b, edges_b, pos_a, edges_a, "+x", "-x", L)
        cell_x = np.array([t2[0], t2[1] - L * np.round(t2[1] / L), 0.0])
        info["interface_bonds"].append((matched2, total2))
        height = span[2] + 2.0   # z is never periodic here either; see the note above `big`

        def move_cell(delta):
            return positions, np.array([cell_x + [delta, 0, 0], [0, L, 0], [0, 0, height]])
        _, c, widened2 = _widen(symbols, positions, tags, np.array([cell_x, [0, L, 0], [0, 0, height]]),
                                (True, True, False), move_cell)
        cell_x = c[0]
        info["widened"].append(widened2)
    positions = positions - [positions[:len(sym_a), 0].min() - 0.5, 0, 0]   # A starts on the left
    z = positions[:, 2]
    thickness = z.max() - z.min()
    cell = np.array([cell_x, [0.0, L, 0.0], [0.0, 0.0, thickness + 2 * vacuum]])
    atoms = Atoms(symbols, positions=positions, cell=cell, pbc=True)
    atoms.positions[:, 2] += vacuum - z.min()
    if ribbon:
        atoms.positions[:, 0] += vacuum - 0.5
    atoms.wrap()
    atoms.set_tags([0] * len(sym_a) + [1] * len(sym_b))
    return atoms, info
