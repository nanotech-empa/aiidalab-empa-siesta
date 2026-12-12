"""General nanoribbon cutter for any 2D sheet (see sheets2d.py).

A ribbon is periodic along a lattice vector T = n*a1 + m*a2 of the sheet and N rows wide along a
complementary vector W (det[T, W] = 1). Every distinct way of cutting the edges is enumerated and
scored by the number of bonds it breaks; cut bonds can be passivated along their original direction.
Output convention: ribbon periodic along z, width along x, sheet normal along y.
"""
from dataclasses import dataclass
from math import gcd

import numpy as np
from ase import Atoms
from ase.build import make_supercell
from ase.data import atomic_numbers, covalent_radii
from ase.neighborlist import neighbor_list

# X-H and X-F bond lengths of small molecules (XHn / XFn), Å
BOND_H = {"C": 1.09, "B": 1.19, "N": 1.01, "O": 0.96, "Si": 1.48, "Ge": 1.53, "Sn": 1.71, "P": 1.42,
          "As": 1.52, "Sb": 1.70, "S": 1.34, "Se": 1.46}
BOND_F = {"C": 1.35, "B": 1.31, "N": 1.37, "Si": 1.55, "P": 1.57}


def passivant_bond(parent, passivant):
    table = {"H": BOND_H, "F": BOND_F}.get(passivant, {})
    if parent in table:
        return table[parent], True
    r = covalent_radii[atomic_numbers[parent]] + covalent_radii[atomic_numbers[passivant]]
    return round(r, 2), False


def bond_cutoffs(sheet, expected=None, factor=1.15):
    """{(sym1, sym2): cutoff} from the expected bonds of a library sheet, else from covalent radii."""
    if expected:
        out = {}
        for pair, d in expected.items():
            s1, s2 = pair.split("-")
            out[(s1, s2)] = out[(s2, s1)] = d * factor
        return out
    syms = sorted(set(sheet.get_chemical_symbols()))
    return {(a, b): factor * (covalent_radii[atomic_numbers[a]] + covalent_radii[atomic_numbers[b]])
            for a in syms for b in syms}


def bonds(atoms, cutoffs):
    """Bonds (i, j, vector i->j) under periodic boundary conditions."""
    i, j, D = neighbor_list("ijD", atoms, max(cutoffs.values()))
    syms = atoms.get_chemical_symbols()
    d = np.linalg.norm(D, axis=1)
    keep = [k for k in range(len(i)) if d[k] < cutoffs.get((syms[i[k]], syms[j[k]]), 0)]
    return i[keep], j[keep], D[keep]


# ---------------------------------------------------------------- edge directions

def edge_vector(sheet, edge, chiral=(1, 0)):
    """(n, m) of the ribbon axis in units of the sheet's a1, a2.

    'zigzag' = shortest lattice vector a1, 'armchair' = shortest lattice vector perpendicular to it,
    'chiral' = (n, m) in the usual GNR convention: 60-degree basis for hexagonal sheets, so that
    (1, 0) is zigzag and (1, 1) is armchair; plain (a1, a2) for other lattices.
    """
    if edge == "chiral":
        n, m = chiral
        if is_hexagonal(sheet):
            n, m = n + m, m          # 60-degree basis (a1, a1 + a2) -> 120-degree basis (a1, a2)
    elif edge == "zigzag":
        n, m = 1, 0
    else:
        a1, a2 = sheet.cell[0, :2], sheet.cell[1, :2]
        best = None
        for p in range(-4, 5):
            for q in range(1, 5):
                v = p * a1 + q * a2
                if abs(v @ a1) < 1e-6 * (v @ v) and (best is None or v @ v < best[0] - 1e-9):
                    best = (v @ v, p, q)
        if best is None:
            raise ValueError("no lattice vector perpendicular to a1: use a chiral (n, m) edge")
        n, m = best[1], best[2]
    if (n, m) == (0, 0) or gcd(n, m) != 1:
        raise ValueError(f"(n, m) = ({n}, {m}) must be coprime integers")
    return n, m


def is_hexagonal(sheet):
    a1, a2 = sheet.cell[0, :2], sheet.cell[1, :2]
    cos = a1 @ a2 / np.linalg.norm(a1) / np.linalg.norm(a2)
    return abs(np.linalg.norm(a1) - np.linalg.norm(a2)) < 1e-3 and abs(cos + 0.5) < 1e-3


def complement(n, m):
    """(p, q) with n*q - m*p = 1 (extended Euclid), chosen as short as possible."""
    def egcd(a, b):
        if b == 0:
            return a, 1, 0
        g, x, y = egcd(b, a % b)
        return g, y, x - (a // b) * y
    g, x, y = egcd(n, m)            # n*x + m*y = g = +-1
    q, p = x * g, -y * g             # n*q - m*p = 1
    return p, q


# ---------------------------------------------------------------- the cutter

@dataclass
class Cut:
    offset: float          # cut position along W (fraction of one row)
    broken: int            # bonds broken per period by this cut
    left: str              # composition of the edge atoms if used as the left edge
    right: str             # ... if used as the right edge

    def label(self, side):
        return f"{self.left if side == 'left' else self.right} edge · {self.broken} broken bond(s)"


class RibbonCutter:
    def __init__(self, sheet, n, m, expected_bonds=None):
        p, q = complement(n, m)
        self.T = (n, m)
        cell = make_supercell(sheet, [[n, m, 0], [p, q, 0], [0, 0, 1]], wrap=True)
        cell.pbc = (True, True, False)
        self.cell = cell
        self.cutoffs = bond_cutoffs(sheet, expected_bonds)
        self.i, self.j, self.D = bonds(cell, self.cutoffs)
        self.bulk_cn = np.bincount(self.i, minlength=len(cell))
        self.w = np.round(cell.get_scaled_positions(wrap=True)[:, 1], 8) % 1.0  # 1.0 -> 0.0
        # w-coordinate of each bond partner (unwrapped)
        inv = np.linalg.inv(cell.cell.array)
        self.wj = self.w[self.i] + (self.D @ inv)[:, 1]
        self.cuts = self._enumerate_cuts()

    def _edge_atoms(self, c, side):
        """Composition of the atoms that lose bonds when the edge line sits at c."""
        syms = self.cell.get_chemical_symbols()
        atoms = set()
        for b in range(len(self.i)):
            wi, wj = self.w[self.i[b]], self.wj[b]
            for shift in (-1, 0, 1):        # the edge line at c + shift, atom in the row adjacent to it
                line = c + shift
                if side == "left" and wi >= line > wj and wi < line + 1:
                    atoms.add(self.i[b])
                if side == "right" and wi < line <= wj and wi >= line - 1:
                    atoms.add(self.i[b])
        counts = {}
        for a in atoms:
            counts[syms[a]] = counts.get(syms[a], 0) + 1
        return "".join(f"{s}{n if n > 1 else ''}" for s, n in sorted(counts.items())) or "—"

    def _enumerate_cuts(self):
        cuts, seen = [], set()
        for wv in sorted(self.w):
            c = round(wv - 1e-4, 6) % 1.0
            key = round(c, 3)
            if key in seen:
                continue
            seen.add(key)
            broken = sum(1 for b in range(len(self.i)) if np.floor(self.w[self.i[b]] - c) != np.floor(self.wj[b] - c))
            cuts.append(Cut(c, broken // 2, self._edge_atoms(c, "left"), self._edge_atoms(c, "right")))
        return sorted(cuts, key=lambda k: k.broken)

    def strip(self, rows, left=None, right=None, passivant=""):
        """Atoms of a ribbon in the sheet frame (not rotated, not periodic yet).

        Returns (symbols, positions, edges, origin, notes); edges lists every cut bond as
        (atom index, bond vector, side 'left'/'right', passivant index or None); origin maps each atom of
        the material to its atom in the repeat cell.
        """
        left = left or self.cuts[0]
        right = right or left
        lo, hi = left.offset, rows + right.offset
        cell, w = self.cell, self.w
        Wvec = cell.cell[1]
        pos0, syms0 = cell.positions, cell.get_chemical_symbols()
        index, symbols, positions, origin = {}, [], [], []
        for k in range(-1, rows + 2):
            for a in range(len(cell)):
                if lo <= w[a] + k < hi:
                    index[(a, k)] = len(symbols)
                    symbols.append(syms0[a])
                    positions.append(pos0[a] + k * Wvec)
                    origin.append(a)
        if not symbols:
            raise ValueError("empty ribbon: increase the width")
        notes, guessed, edges = [], set(), []
        for b in range(len(self.i)):
            a, wj = self.i[b], self.wj[b]
            for k in range(-1, rows + 2):
                if (a, k) in index and not lo <= wj + k < hi:
                    side = "left" if wj + k < lo else "right"
                    p_index = None
                    if passivant:
                        d, known = passivant_bond(syms0[a], passivant)
                        if not known:
                            guessed.add(f"{syms0[a]}-{passivant}")
                        vec = self.D[b] / np.linalg.norm(self.D[b])
                        p_index = len(symbols)
                        symbols.append(passivant)
                        positions.append(positions[index[(a, k)]] + d * vec)
                    edges.append((index[(a, k)], self.D[b].copy(), side, p_index))
        if guessed:
            notes.append(f"{', '.join(sorted(guessed))} bond length from covalent radii")
        return symbols, np.array(positions), edges, origin, notes

    def build(self, rows, left=None, right=None, passivant="", length=1, vacuum=7.5):
        """Ribbon of `rows` rows; left/right are Cut objects (default: fewest broken bonds)."""
        symbols, positions, _, origin, notes = self.strip(rows, left, right, passivant)
        n_main = len(origin)
        ribbon = self._orient(Atoms(symbols, positions=positions), self.cell.cell[0], vacuum)
        ribbon = ribbon.repeat((1, 1, length))
        # dangling atoms: lost more than half of their bonds and kept at most one
        i, _, _ = bonds(ribbon, {**self.cutoffs})
        cn = np.bincount(i, minlength=len(ribbon))
        weak = sum(1 for x in range(n_main) if cn[x] <= 1 and cn[x] < self.bulk_cn[origin[x]] / 2)
        if weak:
            notes.append(f"{weak} weakly bound edge atom(s) per cell: try another edge termination")
        return ribbon, notes

    @staticmethod
    def _orient(atoms, Tvec, vacuum):
        """Rotate so the ribbon axis is z, the width x and the sheet normal y; add vacuum."""
        t = Tvec / np.linalg.norm(Tvec)
        nrm = np.array([0.0, 0.0, 1.0])
        u = np.cross(nrm, t)
        pos = atoms.positions
        new = np.column_stack([pos @ u, pos @ nrm, pos @ t])
        L = np.linalg.norm(Tvec)
        out = Atoms(atoms.get_chemical_symbols(), positions=new, cell=[1, 1, L], pbc=(False, False, True))
        out.wrap()
        span = out.positions.max(axis=0) - out.positions.min(axis=0)
        out.cell = [span[0] + 2 * vacuum, span[1] + 2 * vacuum, L]
        out.center(axis=(0, 1))
        out.pbc = True
        return out


def width(ribbon, main_symbols):
    x = [p[0] for p, s in zip(ribbon.positions, ribbon.get_chemical_symbols()) if s in main_symbols]
    return max(x) - min(x)
