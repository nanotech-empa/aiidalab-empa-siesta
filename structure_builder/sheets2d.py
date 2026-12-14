"""Library of 2D monolayers: the common base for nanoribbons and heterostructures.

Every sheet is built from a few physical parameters (lattice constant, bond lengths, buckling ...)
so all values stay editable. Defaults are experimental where available, otherwise DFT (mostly PBE);
`source` says which. These are starting geometries: relax them before computing properties.

Conventions: the layer lies in the xy plane, centred at z = 0, a1 = (a, 0, 0),
a2 = (-a/2, a*sqrt(3)/2, 0) for hexagonal sheets (rectangular cell for black phosphorene).
"""
from dataclasses import dataclass, field
from math import sqrt

import numpy as np
from ase import Atoms
from ase.build import make_supercell
from ase.neighborlist import neighbor_list
from ase.spacegroup import crystal

# hexagonal sublattice sites (fractional): A = (0, 0), B = (1/3, 2/3), C = (2/3, 1/3)
SITE = {"A": (0.0, 0.0), "B": (1 / 3, 2 / 3), "C": (2 / 3, 1 / 3)}


def hex_sheet(a, atoms):
    """Hexagonal monolayer from [(symbol, site, z), ...]."""
    cell = [[a, 0, 0], [-a / 2, a * sqrt(3) / 2, 0], [0, 0, 1]]
    sheet = Atoms([s for s, _, _ in atoms], cell=cell, pbc=(True, True, False))
    frac = np.array([[*SITE[site], 0.0] for _, site, _ in atoms])
    pos = frac @ np.array(cell)
    pos[:, 2] = [z for _, _, z in atoms]
    sheet.positions = pos
    return sheet


def height(bond, a):
    """Vertical separation of two atoms on different hexagonal sites joined by `bond`."""
    inplane = a / sqrt(3)
    if bond <= inplane:
        raise ValueError(f"bond {bond:.3f} Å is shorter than the in-plane distance {inplane:.3f} Å")
    return sqrt(bond ** 2 - inplane ** 2)


# ---------------------------------------------------------------- prototypes

def honeycomb(A, B, a, h=0.0):
    """Graphene-like honeycomb; h = buckling (vertical distance between the two sublattices)."""
    return hex_sheet(a, [(A, "B", h / 2), (B, "C", -h / 2)])


def mx2_2h(M, X_top, X_bottom, a, d_top, d_bottom):
    """2H (trigonal-prismatic) MX2 or Janus MXY; d = metal-chalcogen bond lengths."""
    return hex_sheet(a, [(M, "B", 0.0), (X_top, "C", height(d_top, a)), (X_bottom, "C", -height(d_bottom, a))])


def monochalcogenide(M, X, a, d_mm, d_mx):
    """X-M-M-X quadruple layer (GaS, GaSe, InSe; D3h): vertical M-M bond, X on the other site."""
    z_x = d_mm / 2 + height(d_mx, a)
    return hex_sheet(a, [(M, "B", d_mm / 2), (M, "B", -d_mm / 2), (X, "C", z_x), (X, "C", -z_x)])


def mxene(M, X, a, d_mx, termination="", d_mt=2.0, site="A"):
    """M2X MXene (Ti2C ...), optionally terminated (Ti2CO2 ...) on both sides.

    X at A, M on B (top) and C (bottom); terminations above `site`: 'A' = hollow site above X.
    """
    h = height(d_mx, a)
    layers = [(X, "A", 0.0), (M, "B", h), (M, "C", -h)]
    if termination:
        top_site, bottom_site = (site, site) if site == "A" else ("C", "B")  # 'M' = above the opposite M
        layers += [(termination, top_site, h + height(d_mt, a)), (termination, bottom_site, -h - height(d_mt, a))]
    return hex_sheet(a, layers)


def cri3_type(M, X, a, d_mx):
    """CrI3-type: 1T-MX2 parent (a/sqrt3) in a sqrt3 x sqrt3 cell with one third of M removed."""
    ap = a / sqrt(3)
    parent = hex_sheet(ap, [(M, "A", 0.0), (X, "B", height(d_mx, ap)), (X, "C", -height(d_mx, ap))])
    parent.cell[2, 2] = 10.0
    sheet = make_supercell(parent, [[2, 1, 0], [-1, 1, 0], [0, 0, 1]])
    metals = [i for i, s in enumerate(sheet.get_chemical_symbols()) if s == M]
    del sheet[metals[0]]  # remaining metals form a honeycomb
    sheet.pbc = (True, True, False)
    return sheet


def black_phosphorene(a_zigzag, a_armchair):
    """Puckered black phosphorene: one layer of bulk A17 black P (Cmca), scaled to (a_zigzag, a_armchair).

    Internal coordinates from the experimental bulk structure (Brown & Rundqvist 1965).
    """
    bulk = crystal("P", [(0, 0.10168, 0.08056)], spacegroup=64, cellpar=[3.3136, 10.478, 4.3763, 90, 90, 90])
    frac = bulk.get_scaled_positions()
    y = (frac[:, 1] + 0.5) % 1 - 0.5            # unwrap the stacking coordinate around the layer at y = 0
    keep = np.abs(y) < 0.2
    pos = frac[keep] * [3.3136, 10.478, 4.3763]
    pos[:, 1] = y[keep] * 10.478
    # bulk axes: x = zigzag (3.31), y = stacking (10.48), z = armchair (4.38) -> sheet in xy
    layer = Atoms(["P"] * int(keep.sum()))
    pos = pos[:, [0, 2, 1]]
    pos[:, 0] *= a_zigzag / 3.3136
    pos[:, 1] *= a_armchair / 4.3763
    sheet = Atoms(layer.get_chemical_symbols(), positions=pos,
                  cell=[[a_zigzag, 0, 0], [0, a_armchair, 0], [0, 0, 1]], pbc=(True, True, False))
    sheet.wrap()
    return sheet


# ---------------------------------------------------------------- library

@dataclass
class Sheet:
    builder: callable
    params: dict                    # name -> default value (Å unless stated)
    source: str
    group: str
    bonds: dict = field(default_factory=dict)   # expected nearest-neighbour bonds, for checks
    note: str = ""

    def build(self, vacuum=7.5, **overrides):
        kwargs = {**self.params, **overrides}
        sheet = self.builder(**kwargs)
        z = sheet.positions[:, 2]
        sheet.positions[:, 2] -= (z.max() + z.min()) / 2
        sheet.cell[2] = [0, 0, z.max() - z.min() + 2 * vacuum]
        sheet.center(axis=2)
        sheet.info["source"] = self.source
        return sheet


EXP, PBE = "experimental", "DFT (PBE)"
SHEETS = {
    # --- A: honeycomb
    "Graphene": Sheet(lambda a: honeycomb("C", "C", a), {"a": 2.46}, EXP, "Honeycomb", {"C-C": 1.42}),
    "h-BN": Sheet(lambda a: honeycomb("B", "N", a), {"a": 2.504}, EXP, "Honeycomb", {"B-N": 1.446}),
    "Silicene": Sheet(lambda a, h: honeycomb("Si", "Si", a, h), {"a": 3.87, "h": 0.44}, PBE, "Honeycomb",
                      {"Si-Si": 2.28}),
    "Germanene": Sheet(lambda a, h: honeycomb("Ge", "Ge", a, h), {"a": 4.06, "h": 0.69}, PBE, "Honeycomb",
                       {"Ge-Ge": 2.44}),
    "Stanene": Sheet(lambda a, h: honeycomb("Sn", "Sn", a, h), {"a": 4.67, "h": 0.85}, PBE, "Honeycomb",
                     {"Sn-Sn": 2.83}),
    "Blue phosphorene": Sheet(lambda a, h: honeycomb("P", "P", a, h), {"a": 3.268, "h": 1.245}, PBE, "Honeycomb",
                              {"P-P": 2.261}),
    "Arsenene (β)": Sheet(lambda a, h: honeycomb("As", "As", a, h), {"a": 3.585, "h": 1.409}, PBE, "Honeycomb",
                          {"As-As": 2.503}),
    "Antimonene (β)": Sheet(lambda a, h: honeycomb("Sb", "Sb", a, h), {"a": 4.077, "h": 1.662}, PBE, "Honeycomb",
                            {"Sb-Sb": 2.881}),
    # --- B: transition-metal dichalcogenides (2H)
    "MoS2": Sheet(lambda a, d: mx2_2h("Mo", "S", "S", a, d, d), {"a": 3.16, "d": 2.41}, EXP, "TMD", {"Mo-S": 2.41}),
    "WS2": Sheet(lambda a, d: mx2_2h("W", "S", "S", a, d, d), {"a": 3.153, "d": 2.40}, EXP, "TMD", {"S-W": 2.40}),
    "MoSe2": Sheet(lambda a, d: mx2_2h("Mo", "Se", "Se", a, d, d), {"a": 3.288, "d": 2.53}, EXP, "TMD",
                   {"Mo-Se": 2.53}),
    "WSe2": Sheet(lambda a, d: mx2_2h("W", "Se", "Se", a, d, d), {"a": 3.28, "d": 2.54}, EXP, "TMD",
                  {"Se-W": 2.54}),
    "MoTe2": Sheet(lambda a, d: mx2_2h("Mo", "Te", "Te", a, d, d), {"a": 3.55, "d": 2.73}, EXP, "TMD",
                   {"Mo-Te": 2.73}),
    "Janus MoSSe": Sheet(lambda a, d_S, d_Se: mx2_2h("Mo", "S", "Se", a, d_S, d_Se),
                         {"a": 3.22, "d_S": 2.42, "d_Se": 2.54}, "a: experimental (LEED); bonds: DFT", "TMD",
                         {"Mo-S": 2.42, "Mo-Se": 2.54}),
    # --- C: other structures
    "Black phosphorene": Sheet(black_phosphorene, {"a_zigzag": 3.314, "a_armchair": 4.376},
                               "experimental bulk layer (monolayer PBE: 3.30 x 4.62)", "Other", {"P-P": 2.23},
                               "puckered; anisotropic (zigzag along x, armchair along y)"),
    "GaS": Sheet(lambda a, d_mm, d_mx: monochalcogenide("Ga", "S", a, d_mm, d_mx),
                 {"a": 3.587, "d_mm": 2.47, "d_mx": 2.37}, "a: experimental bulk; bonds: DFT", "Other",
                 {"Ga-Ga": 2.47, "Ga-S": 2.37}),
    "GaSe": Sheet(lambda a, d_mm, d_mx: monochalcogenide("Ga", "Se", a, d_mm, d_mx),
                  {"a": 3.755, "d_mm": 2.47, "d_mx": 2.47}, "a: experimental; bonds: DFT", "Other",
                  {"Ga-Ga": 2.47, "Ga-Se": 2.47}),
    "InSe": Sheet(lambda a, d_mm, d_mx: monochalcogenide("In", "Se", a, d_mm, d_mx),
                  {"a": 4.00, "d_mm": 2.82, "d_mx": 2.67}, "a: experimental bulk; bonds: DFT (PBE)", "Other",
                  {"In-In": 2.82, "In-Se": 2.67}),
    # --- D: complex
    "CrI3": Sheet(lambda a, d: cri3_type("Cr", "I", a, d), {"a": 6.87, "d": 2.73}, "experimental / STM", "Complex",
                  {"Cr-I": 2.73}, "ferromagnetic: set initial moments (3 μB/Cr); PBE+U enlarges a to ~7.0"),
    "Ti2C": Sheet(lambda a, d: mxene("Ti", "C", a, d), {"a": 3.05, "d": 2.10}, "DFT (approx.)", "Complex",
                  {"C-Ti": 2.10}, "bare MXene; magnetic in DFT"),
    "Ti2CO2": Sheet(lambda a, d, d_O: mxene("Ti", "C", a, d, "O", d_O, "A"), {"a": 3.03, "d": 2.22, "d_O": 2.00},
                    "DFT (approx.)", "Complex", {"C-Ti": 2.22, "O-Ti": 2.00},
                    "O on the hollow site above C (Eames et al. 2014)"),
}


def make_sheet(name, vacuum=7.5, **overrides):
    return SHEETS[name].build(vacuum=vacuum, **overrides)


def check_sheet(sheet, expected, tol=0.03):
    """Nearest-neighbour bonds and coordination; returns list of problems (empty = fine)."""
    problems = []
    i, j, d = neighbor_list("ijd", sheet, 3.2)
    syms = sheet.get_chemical_symbols()
    found = {}
    for a, b, x in zip(i, j, d):
        found.setdefault("-".join(sorted((syms[a], syms[b]))), []).append(x)
    for pair, target in expected.items():
        if pair not in found or abs(min(found[pair]) - target) > tol:
            got = min(found[pair]) if pair in found else None
            problems.append(f"{pair}: expected {target}, got {got}")
    if d.min() < 1.0:
        problems.append(f"atoms too close: {d.min():.2f} Å")
    return problems
