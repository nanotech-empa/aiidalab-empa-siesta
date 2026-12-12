"""Surface slabs from any bulk crystal and Miller index, with a choice of termination.

The (hkl) repeat unit from ase.build.surface is split into atomic planes; any plane can be put at the
bottom of the slab (termination), the slab can be made symmetric by adding that plane on top, and the
bottom layers can be fixed. The surface normal is z; the cell is orthogonal in z with vacuum on both sides.
"""
import numpy as np
from ase.formula import Formula
from ase.build import surface
from ase.constraints import FixAtoms
from ase.neighborlist import natural_cutoffs, neighbor_list


def formula_of(symbols):
    """Chemists' order: metals first (SrO, TiO2, NaCl)."""
    return Formula("".join(symbols)).format("metal")


def primitive_indices(hkl, conventional, primitive):
    """Miller indices of the conventional cell expressed in the primitive cell (smallest integers)."""
    P = primitive.cell.array @ np.linalg.inv(conventional.cell.array)   # primitive = P @ conventional
    h = P @ np.asarray(hkl, float)
    for scale in range(1, 13):
        v = h * scale
        if np.allclose(v, np.round(v), atol=1e-6):
            v = np.round(v).astype(int)
            g = np.gcd.reduce(np.abs(v[v != 0]))
            return tuple(int(x) for x in v // g)
    raise ValueError("could not convert Miller indices to the primitive cell")


class SlabCutter:
    def __init__(self, bulk, hkl, tol=0.05, primitive=None):
        """bulk: cell in which hkl is given (e.g. conventional cubic); primitive: optional smaller cell of
        the same crystal, used to get the smallest surface cell."""
        if not any(hkl):
            raise ValueError("Miller index (000) is not a plane")
        if primitive is not None:
            bulk, hkl = primitive, primitive_indices(hkl, bulk, primitive)
        self.hkl_used = hkl
        # one repeat unit along the normal, with the TRUE out-of-plane lattice vector (keeps ABC... stacking)
        one = surface(bulk, hkl, 1, vacuum=None)
        two = surface(bulk, hkl, 2, vacuum=None)
        cell = one.cell.array
        self.normal = np.cross(cell[0], cell[1]) / np.linalg.norm(np.cross(cell[0], cell[1]))
        c_true = self._repeat_vector(one, two)
        self.unit = one.copy()
        self.unit.cell[2] = c_true
        self.unit.pbc = True
        self.unit.wrap()
        self.period = c_true @ self.normal             # interplanar repeat along the normal
        h = self.unit.positions @ self.normal
        order = np.argsort(h)
        planes, current = [], [order[0]]
        for a, b in zip(order[:-1], order[1:]):
            if h[b] - h[a] > tol:
                planes.append(current)
                current = []
            current.append(b)
        planes.append(current)
        syms = self.unit.get_chemical_symbols()
        self.planes = [(float(np.mean(h[p])), p, formula_of([syms[i] for i in p])) for p in planes]
        self.bulk_ratio = self._ratio(syms)
        # bonds of the bulk (periodic in 3D), to count what each cut breaks
        unit = self.unit.copy()
        unit.pbc = True
        self._i, _, D = neighbor_list("ijD", unit, natural_cutoffs(unit, mult=1.15))
        self._h = h
        self._dh = D @ self.normal
        self.broken = [self._broken(plane[0] - 1e-3) for plane in self.planes]

    def _repeat_vector(self, one, two, tol=1e-3):
        """Translation that maps the 1-layer unit onto the second layer of the 2-layer surface."""
        inplane = np.linalg.inv(one.cell.array[:2, :2])
        def same_site(p, q):              # equal modulo the in-plane lattice
            d = (p - q)[:2] @ inplane
            return abs(p[2] - q[2]) < tol and np.allclose(d, np.round(d), atol=tol)
        pos2, sym2 = two.positions, two.get_chemical_symbols()
        candidates = sorted((pos2[k] - one.positions[0] for k in range(len(two))
                             if sym2[k] == one[0].symbol and (pos2[k] - one.positions[0]) @ self.normal > tol),
                            key=lambda v: v @ self.normal)
        for v in candidates:
            if all(any(same_site(p + v, q) and s == t for q, t in zip(pos2, sym2))
                   for p, s in zip(one.positions, one.get_chemical_symbols())):
                return v
        raise ValueError("could not find the out-of-plane lattice vector")

    def _broken(self, h0):
        hi = self._h[self._i]
        cross = np.floor((hi - h0) / self.period) != np.floor((hi + self._dh - h0) / self.period)
        return int(cross.sum()) // 2

    @staticmethod
    def _ratio(symbols):
        counts = {}
        for s in symbols:
            counts[s] = counts.get(s, 0) + 1
        total = sum(counts.values())
        return {s: n / total for s, n in counts.items()}

    def terminations(self):
        """[(label, plane index)] of distinct terminations (same composition and broken bonds merged)."""
        out, seen = [], set()
        for k, (_, _, comp) in enumerate(self.planes):
            key = (comp, self.broken[k])
            if key not in seen:
                seen.add(key)
                out.append((f"{comp} · {self.broken[k]} broken bond(s)/cell", k))
        return sorted(out, key=lambda t: self.broken[t[1]])

    def build(self, layers, termination=0, symmetric=False, vacuum=7.5, repeat=(1, 1), fix_bottom=0):
        unit = self.unit.copy()
        h0 = self.planes[termination][0] - 1e-3
        h = unit.positions @ self.normal
        shift = h < h0                                 # planes below the chosen one move up one period
        unit.positions[shift] += unit.cell[2]
        slab = unit.repeat((1, 1, layers))
        if symmetric:                                  # add the bottom plane again on top
            bottom = [i for i in self.planes[termination][1]]
            extra = unit[bottom]
            extra.positions += layers * unit.cell[2]
            slab += extra
        # orthogonal cell along the normal, vacuum on both sides
        hz = slab.positions @ self.normal
        thickness = hz.max() - hz.min()
        slab.cell[2] = self.normal * (thickness + 2 * vacuum)
        slab.positions += self.normal * (vacuum - hz.min())
        slab.wrap(pbc=(True, True, False))
        slab = slab.repeat((repeat[0], repeat[1], 1))
        slab.pbc = True
        # layer index (0 = bottom) from the plane height
        hz = slab.positions @ self.normal
        levels = np.unique(np.round(hz, 1))
        layer_of = np.searchsorted(levels, np.round(hz, 1))
        slab.set_tags(layer_of)
        if fix_bottom:
            slab.set_constraint(FixAtoms(mask=layer_of < fix_bottom))
        return slab, self._warnings(slab, termination, symmetric, thickness, vacuum)

    def _warnings(self, slab, termination, symmetric, thickness, vacuum):
        notes = []
        syms = slab.get_chemical_symbols()
        if len(self.bulk_ratio) > 1:
            plane_ratios = [self._ratio(comp_syms(c)) for _, _, c in self.planes]
            if any(r != self.bulk_ratio for r in plane_ratios):
                notes.append("non-stoichiometric planes: possibly polar surface (Tasker II/III); "
                             "use a symmetric slab or a dipole correction")
            if not symmetric and len(self.planes) > 1:
                top = self.planes[termination - 1][2]
                bottom = self.planes[termination][2]
                if top != bottom:
                    notes.append(f"different terminations: bottom {bottom}, top {top} (net dipole)")
        if symmetric and self._ratio(syms) != self.bulk_ratio:
            notes.append("symmetric slab is not stoichiometric")
        if thickness < 6:
            notes.append(f"slab only {thickness:.1f} Å thick: check convergence with more layers")
        if vacuum < 5:
            notes.append("vacuum below 5 Å per side: periodic images may interact")
        return notes


def comp_syms(formula):
    """'O2Ti' -> ['O', 'O', 'Ti']"""
    import re
    out = []
    for s, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        out += [s] * int(n or 1)
    return out
