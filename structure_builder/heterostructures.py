"""Lattice matching and stacking of 2D layers (van der Waals heterostructures, twisted bilayers).

Written from scratch; the method follows Zur & McGill, J. Appl. Phys. 55, 378 (1984):

1. every supercell of each layer with area n * (cell area) is a 2x2 integer matrix in Hermite normal
   form (HNF); n is limited by a maximum supercell area;
2. each supercell basis is reduced (Lagrange-Gauss, keeping its handedness);
3. two supercells match when their reduced bases have the same lengths and angle within tolerances;
4. the matrix T that maps the top supercell onto the bottom one is split (polar decomposition)
   into a rotation R (the twist angle) and a symmetric stretch U (the strain).

A fixed twist angle (twisted bilayers, chosen orientations) is handled by rotating the top lattice first
and keeping only matches that need no further rotation.
Conventions: layers lie in the xy plane, cell rows are lattice vectors, the third cell vector is along z.
"""
from dataclasses import dataclass
from math import degrees, gcd, radians

import numpy as np
from ase import Atoms

# ---------------------------------------------------------------- 2D lattice algebra


def cross2(u, v):
    """z component of u x v for 2D vectors."""
    return u[0] * v[1] - u[1] * v[0]


def hnf_matrices(n):
    """All 2x2 Hermite-normal-form matrices of determinant n: [[a, b], [0, d]], a*d = n, 0 <= b < d."""
    out = []
    for a in range(1, n + 1):
        if n % a == 0:
            d = n // a
            out += [np.array([[a, b], [0, d]]) for b in range(d)]
    return out


def reduce_basis(u, v):
    """Lagrange-Gauss reduction that keeps the orientation (det > 0 stays det > 0).

    Returns (u, v, M) with |u| <= |v|, |u.v| <= |u|^2 / 2 and [u, v] = M @ [u0, v0], M integer.
    """
    M = np.eye(2, dtype=int)
    for _ in range(100):
        if v @ v < u @ u - 1e-12:              # swap as (u, v) -> (v, -u): a rotation, not a mirror
            u, v = v, -u
            M = np.array([M[1], -M[0]])
        k = int(np.round((u @ v) / (u @ u)))
        if k == 0:
            break
        v = v - k * u
        M = np.array([M[0], M[1] - k * M[0]])
    return u, v, M


def polar(T):
    """T = R @ U with R a rotation and U symmetric positive definite (2x2)."""
    w, V = np.linalg.eigh(T.T @ T)
    U = V @ np.diag(np.sqrt(w)) @ V.T
    return T @ np.linalg.inv(U), U


def polar_batch(T):
    """`polar`, batched: T has shape (N, 2, 2); returns (R, U) each (N, 2, 2).

    Every numpy call here (eigh, inv, matmul) already operates on a whole stack of 2x2 matrices at once,
    so this is the same maths as calling `polar` once per candidate, just without Python's per-call
    overhead — which matters because a generously-sized search can produce hundreds of thousands of
    length-and-angle-matched candidates (see the comment in find_matches), each needing this check to
    find the handful that also survive the exact strain tolerance.
    """
    w, V = np.linalg.eigh(np.transpose(T, (0, 2, 1)) @ T)
    U = (V * np.sqrt(w)[:, None, :]) @ np.transpose(V, (0, 2, 1))
    return T @ np.linalg.inv(U), U


def sqrt_sym(U):
    w, V = np.linalg.eigh(U)
    return V @ np.diag(np.sqrt(w)) @ V.T


def rotation(theta_deg):
    t = radians(theta_deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def rotational_symmetry(lattice2d, tol=1e-3):
    """Smallest rotation angle (deg) that maps the 2D lattice onto itself: 60, 90 or 180."""
    u, v, _ = reduce_basis(*lattice2d)
    lu, lv = np.linalg.norm(u), np.linalg.norm(v)
    cos = abs(u @ v) / (lu * lv)
    if abs(lu - lv) < tol * lu and abs(cos - 0.5) < tol:
        return 60.0
    if abs(lu - lv) < tol * lu and cos < tol:
        return 90.0
    return 180.0


# ---------------------------------------------------------------- matching

@dataclass
class Match:
    S_bottom: np.ndarray      # 2x2 integer supercell matrix of the bottom layer (rows: new vectors)
    S_top: np.ndarray         # same for the top layer
    T: np.ndarray             # maps top supercell vectors onto bottom ones (column convention)
    twist: float              # rotation of the top layer, degrees
    strain: np.ndarray        # principal strains of the top layer if it alone is strained
    atoms: int
    area: float

    @property
    def max_strain(self):
        return float(np.max(np.abs(self.strain)))

    def label(self):
        return (f"{self.atoms} atoms · strain {100 * self.max_strain:.2f} % · twist {self.twist:.2f}° · "
                f"{self.area:.0f} Å²")


def _angle(u, v):
    """Signed angle (deg) from u to v; arrays of 2D vectors allowed (last axis)."""
    return np.degrees(np.arctan2(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0], np.sum(u * v, axis=-1)))


# integer maps from a reduced basis (u, v) to the other reduced bases of the same lattice (det = +1)
_EQUIV = [np.array(E) for E in ([[1, 0], [0, 1]], [[0, 1], [-1, 0]], [[1, 0], [1, 1]], [[1, 0], [-1, 1]],
                                [[0, 1], [-1, 1]], [[0, 1], [-1, -1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]])]


def _supercells(L, area, max_area, expand):
    """{n: (S (k,2,2) integer matrices, U (k,2), V (k,2) reduced vectors)} for all supercells of area n."""
    cells = {}
    for n in range(1, int(max_area // area) + 1):
        S, U, V = [], [], []
        for H in hnf_matrices(n):
            u, v, M = reduce_basis(*(H @ L))
            for E in (_EQUIV if expand else _EQUIV[:1]):
                S.append(E @ M @ H)
                U.append(E[0, 0] * u + E[0, 1] * v)
                V.append(E[1, 0] * u + E[1, 1] * v)
        cells[n] = (np.array(S), np.array(U), np.array(V))
    return cells


def find_matches(bottom, top, max_area=400.0, max_strain=0.03, max_angle_tol=1.0, twist=None,
                 twist_tol=0.1, max_results=20):
    """Coincident supercells of two 2D layers (ase.Atoms; in-plane cell rows 0 and 1).

    max_strain: largest principal strain allowed (also the tolerance on vector lengths);
    max_angle_tol: tolerance on the angle between the matched vectors (deg);
    twist: None = any orientation, or the rotation of the top layer in degrees (twisted bilayers);
    twist_tol: allowed deviation from that twist (deg).
    Returns distinct matches sorted by number of atoms, then strain. Supercells that are just multiples
    of a smaller match (same twist and strain) are dropped.
    """
    A = bottom.cell.array[:2, :2]
    B = top.cell.array[:2, :2]
    if cross2(*A) <= 0 or cross2(*B) <= 0:
        raise ValueError("in-plane cell vectors must be right-handed")
    if twist is not None:
        B = (rotation(twist) @ B.T).T
    area_a, area_b = cross2(*A), cross2(*B)
    sym_top = rotational_symmetry(B)
    cells_a = _supercells(A, area_a, max_area, expand=False)
    cells_b = _supercells(B, area_b, max_area, expand=True)

    # Every candidate surviving the exact check below gets collected as plain arrays, not a Match
    # object: a generous max_area (or a pair of materials with no small good match) can leave hundreds
    # of thousands of candidates needing the final (twist, strain)-deduplication, and almost all of them
    # lose to a smaller or lower-strain duplicate once that runs — building a Match for every one of
    # them, including the per-candidate twist bookkeeping, was most of the remaining cost. Each group
    # below is one (n, m) pair's survivors; `meta` holds what a kept group needs to build its Matches.
    groups, meta = [], []
    for n, (Sa, Ua, Va) in cells_a.items():
        la, lva, anga = np.linalg.norm(Ua, axis=1), np.linalg.norm(Va, axis=1), _angle(Ua, Va)
        for m, (Sb, Ub, Vb) in cells_b.items():
            if abs(m * area_b / (n * area_a) - 1) > 2.1 * max_strain:      # areas must agree
                continue
            lb, lvb, angb = np.linalg.norm(Ub, axis=1), np.linalg.norm(Vb, axis=1), _angle(Ub, Vb)
            # candidate (i, j) pairs with la[i] ~ lb[j], found by sorting instead of comparing every i
            # against every j: that O(len(Ua) * len(Ub)) broadcast, repeated once per (n, m) pair that
            # passes the area filter above (which can itself be thousands of pairs), is what made this
            # pathologically slow — len(Ub) alone is already 8x len(Sb) from the equivalent-basis
            # expansion above.
            order = np.argsort(lb)
            lb_sorted = lb[order]
            lo = np.searchsorted(lb_sorted, la * (1 - max_strain), side="left")
            hi = np.searchsorted(lb_sorted, la * (1 + max_strain), side="right")
            pairs_i, pairs_j = [], []
            for i in range(len(la)):
                js = order[lo[i]:hi[i]]
                if len(js) == 0:
                    continue
                keep = ((np.abs(lvb[js] / lva[i] - 1) <= max_strain)
                       & (np.abs(angb[js] - anga[i]) <= max_angle_tol))
                pairs_i.append(np.full(keep.sum(), i))
                pairs_j.append(js[keep])
            if not pairs_i:
                continue
            ci, cj = np.concatenate(pairs_i), np.concatenate(pairs_j)
            # exact check (polar decomposition) for every length-and-angle-matched candidate at once,
            # instead of one Python-level call per candidate — see polar_batch's docstring
            Ma = np.stack([Ua[ci], Va[ci]], axis=1).transpose(0, 2, 1)   # (N, 2, 2): Ua, Va as columns
            Mb = np.stack([Ub[cj], Vb[cj]], axis=1).transpose(0, 2, 1)
            T_batch = Ma @ np.linalg.inv(Mb)
            R_batch, U_batch = polar_batch(T_batch)
            principal_batch = np.linalg.eigvalsh(U_batch) - 1
            keep = np.max(np.abs(principal_batch), axis=1) <= max_strain
            if not keep.any():
                continue
            ci, cj, T_batch = ci[keep], cj[keep], T_batch[keep]
            R_batch, principal_batch = R_batch[keep], principal_batch[keep]
            theta_batch = np.degrees(np.arctan2(R_batch[:, 1, 0], R_batch[:, 0, 0]))
            if twist is not None:
                dev = (theta_batch + sym_top / 2) % sym_top - sym_top / 2
                keep2 = np.abs(dev) <= twist_tol
                if not keep2.any():
                    continue
                ci, cj, T_batch = ci[keep2], cj[keep2], T_batch[keep2]
                theta_batch, principal_batch = theta_batch[keep2], principal_batch[keep2]
                T_batch = T_batch @ rotation(twist)[None, :, :]    # map from the unrotated top lattice
                theta_batch = theta_batch + twist
            theta_batch = np.round((theta_batch + sym_top / 2) % sym_top - sym_top / 2, 4) + 0.0
            groups.append((ci, cj, T_batch, theta_batch, principal_batch))
            meta.append((Sa, Sb, n * len(bottom) + m * len(top), n * area_a))

    if not groups:
        return []
    group_of = np.concatenate([np.full(len(g[0]), k) for k, g in enumerate(groups)])
    local = np.concatenate([np.arange(len(g[0])) for g in groups])
    all_theta = np.concatenate([g[3] for g in groups])
    all_principal = np.concatenate([g[4] for g in groups])
    all_max_strain = np.max(np.abs(all_principal), axis=1)
    all_min_strain = np.min(np.abs(all_principal), axis=1)
    all_atoms = np.concatenate([np.full(len(g[0]), meta[k][2]) for k, g in enumerate(groups)])

    # smallest supercell first, strain second — same order as sorting full Match objects would give,
    # at a fraction of the cost since nothing here has been built into a Match yet
    order = np.lexsort((all_max_strain, all_atoms))
    unique, seen = [], set()
    for idx in order:
        key = (round(float(all_theta[idx]), 2), round(float(all_max_strain[idx]), 4),
              round(float(all_min_strain[idx]), 4))
        if key in seen:
            continue
        seen.add(key)
        unique.append(idx)
        if len(unique) >= max_results:      # the rest of `order` can only add lower-priority matches
            break

    out = []
    for idx in unique:
        g, k = group_of[idx], local[idx]
        ci, cj, T_batch, theta_batch, principal_batch = groups[g]
        Sa, Sb, atoms, area = meta[g]
        out.append(Match(Sa[ci[k]], Sb[cj[k]], T_batch[k], float(theta_batch[k]), principal_batch[k],
                         atoms, area))
    return out


# ---------------------------------------------------------------- building

def supercell(layer, S):
    """Supercell of a 2D layer for an integer 2x2 matrix S (rows = new in-plane vectors)."""
    S = np.asarray(S, int)
    n = abs(int(round(np.linalg.det(S))))
    cell = layer.cell.array
    new_cell = np.array([S[0, 0] * cell[0] + S[0, 1] * cell[1], S[1, 0] * cell[0] + S[1, 1] * cell[1], cell[2]])
    corners = np.array([[0, 0], S[0], S[1], S[0] + S[1]])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    inv = np.linalg.inv(new_cell[:2, :2])
    symbols, positions = [], []
    for i in range(lo[0] - 1, hi[0] + 2):
        for j in range(lo[1] - 1, hi[1] + 2):
            shift = i * cell[0] + j * cell[1]
            for atom in layer:
                p = atom.position + shift
                f = p[:2] @ inv
                if np.all(f >= -1e-6) and np.all(f < 1 - 1e-6):
                    symbols.append(atom.symbol)
                    positions.append(p)
    out = Atoms(symbols, positions=positions, cell=new_cell, pbc=layer.pbc)
    if len(out) != n * len(layer):
        raise RuntimeError(f"supercell has {len(out)} atoms, expected {n * len(layer)}")
    return out


def deform_inplane(atoms, F, new_cell2d):
    """Apply the in-plane linear map F (2x2, column convention) to positions; set the in-plane cell."""
    out = atoms.copy()
    pos = out.positions.copy()
    pos[:, :2] = pos[:, :2] @ F.T
    out.positions = pos
    cell = out.cell.array.copy()
    cell[:2, :2] = new_cell2d
    out.set_cell(cell, scale_atoms=False)
    return out


def build_heterostructure(bottom, top, match, strained="top", distance=3.4, shift=(0.0, 0.0), vacuum=7.5):
    """Stack `top` on `bottom` for a Match.

    strained: 'top' (bottom keeps its lattice), 'bottom', or 'both' (strain shared equally).
    distance: vertical gap between the highest bottom atom and the lowest top atom (Å).
    shift: in-plane shift of the top layer, in fractions of its primitive cell vectors.
    Returns (atoms, info) where info gives the strain of each layer and the twist angle.
    """
    bot = supercell(bottom, match.S_bottom)
    tp = supercell(top, match.S_top)
    # top layer: shift inside its own lattice before deforming
    cell_t = top.cell.array
    tp.positions[:, :2] += (shift[0] * cell_t[0] + shift[1] * cell_t[1])[:2]
    A_s = bot.cell.array[:2, :2]            # rows
    B_s = tp.cell.array[:2, :2]
    R, U = polar(match.T)
    if strained == "top":
        C = A_s
    elif strained == "bottom":
        C = (R @ B_s.T).T
    else:
        C = (R @ sqrt_sym(U) @ B_s.T).T
    F_top = C.T @ np.linalg.inv(B_s.T)
    F_bot = C.T @ np.linalg.inv(A_s.T)
    bot = deform_inplane(bot, F_bot, C)
    tp = deform_inplane(tp, F_top, C)
    tp.wrap(pbc=(True, True, False))
    bot.wrap(pbc=(True, True, False))
    # vertical stacking
    tp.positions[:, 2] += bot.positions[:, 2].max() + distance - tp.positions[:, 2].min()
    stack = bot + tp
    z = stack.positions[:, 2]
    cell = stack.cell.array.copy()
    cell[2] = [0, 0, z.max() - z.min() + 2 * vacuum]
    stack.set_cell(cell, scale_atoms=False)
    stack.positions[:, 2] += vacuum - z.min()
    stack.pbc = True
    stack.set_tags([0] * len(bot) + [1] * len(tp))       # 0 = bottom layer, 1 = top layer

    def principal(F):
        _, Uf = polar(F)
        return np.linalg.eigvalsh(Uf) - 1
    info = {"strain_bottom": principal(F_bot), "strain_top": principal(F_top), "twist": match.twist,
            "n_bottom": len(bot), "n_top": len(tp)}
    return stack, info


def commensurate_twist_angles(m_max=10):
    """Commensurate twist angles of a hexagonal bilayer: cos t = (n^2 + 4nm + m^2) / (2(n^2 + nm + m^2))."""
    out = {}
    for m in range(1, m_max + 1):
        for n in range(m + 1, m_max + 2):
            if gcd(m, n) != 1:
                continue
            c = (n * n + 4 * n * m + m * m) / (2 * (n * n + n * m + m * m))
            out[(n, m)] = degrees(np.arccos(np.clip(c, -1, 1)))
    return dict(sorted(out.items(), key=lambda kv: kv[1]))
