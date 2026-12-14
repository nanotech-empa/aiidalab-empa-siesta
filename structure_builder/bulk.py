"""Bulk crystals: reference lattice constants, formula checks and construction."""
from math import sqrt

from ase.build import bulk
from ase.data import atomic_numbers, reference_states
from ase.formula import Formula
from ase.spacegroup import crystal

BULK_LATTICES = ["fcc", "bcc", "hcp", "diamond", "sc", "rocksalt", "zincblende", "wurtzite", "perovskite"]
BINARY = {"rocksalt", "zincblende", "wurtzite"}

# Nearest-neighbour distance / a for each structure (ideal c/a and u for hcp and wurtzite).
NN_OVER_A = {"fcc": 1 / sqrt(2), "bcc": sqrt(3) / 2, "sc": 1.0, "diamond": sqrt(3) / 4, "hcp": 1.0,
             "rocksalt": 0.5, "zincblende": sqrt(3) / 4, "wurtzite": sqrt(3 / 8), "perovskite": 0.5}

# Experimental room-temperature lattice constants of common AB compounds: (structure, a, c, u).
COMPOUNDS = {
    "NaCl": ("rocksalt", 5.640, 0, 0), "KCl": ("rocksalt", 6.293, 0, 0), "LiF": ("rocksalt", 4.026, 0, 0),
    "MgO": ("rocksalt", 4.212, 0, 0), "PbS": ("rocksalt", 5.936, 0, 0),
    "GaAs": ("zincblende", 5.653, 0, 0), "AlAs": ("zincblende", 5.661, 0, 0), "GaP": ("zincblende", 5.451, 0, 0),
    "InP": ("zincblende", 5.869, 0, 0), "InAs": ("zincblende", 6.058, 0, 0), "ZnS": ("zincblende", 5.409, 0, 0),
    "CdTe": ("zincblende", 6.481, 0, 0), "SiC": ("zincblende", 4.360, 0, 0),
    "ZnO": ("wurtzite", 3.250, 5.207, 0.382), "GaN": ("wurtzite", 3.189, 5.185, 0.377),
    "AlN": ("wurtzite", 3.112, 4.982, 0.382),
    "SrTiO3": ("perovskite", 3.905, 0, 0), "BaTiO3": ("perovskite", 4.00, 0, 0),   # cubic phase
}


def element_counts(text):
    """{'Na': 1, 'Cl': 1} for 'NaCl' (in written order), or None if the text is not a valid formula."""
    try:
        counts = Formula(text.strip()).count()
    except Exception:
        return None
    if not counts or any(s not in atomic_numbers or s == "X" for s in counts):
        return None
    return counts


def bulk_reference(text):
    """(structure, a, c, u, source) for a single element (ASE reference_states) or a tabulated compound."""
    counts = element_counts(text)
    if counts is None:
        return None
    if len(counts) == 1:
        ref = reference_states[atomic_numbers[next(iter(counts))]] or {}
        if "a" not in ref:
            return None
        c = round(ref["a"] * ref["c/a"], 3) if ref["symmetry"] == "hcp" and "c/a" in ref else 0
        return ref["symmetry"], ref["a"], c, 0, "ASE reference (experimental)"
    for formula, (structure, a, c, u) in COMPOUNDS.items():
        if Formula(formula).count() == counts:
            return structure, a, c, u, "experimental"
    return None


def check_bulk_formula(counts, lattice):
    if lattice == "perovskite":
        if len(counts) != 3 or sorted(counts.values()) != [1, 1, 3]:
            return "perovskite needs an ABX3 formula, e.g. SrTiO3"
        return None
    if lattice in BINARY and (len(counts) != 2 or len(set(counts.values())) != 1):
        return f"{lattice} needs a 1:1 compound, e.g. NaCl, GaAs, ZnO"
    if lattice not in BINARY and len(counts) != 1:
        return f"{lattice} needs one element (use rocksalt, zincblende or wurtzite for AB compounds)"
    return None


def make_bulk(text, lattice, a, c=None, u=None, cubic=False, orthorhombic=False):
    """ase.build.bulk plus the cubic perovskite ABX3 (Pm-3m: A corner, B body centre, X face centres)."""
    if lattice == "perovskite":
        counts = element_counts(text)
        (A, _), (B, _) = [(s, n) for s, n in counts.items() if n == 1]
        X = next(s for s, n in counts.items() if n == 3)
        return crystal([A, B, X], [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)], spacegroup=221,
                       cellpar=[a, a, a, 90, 90, 90])
    return bulk(text, lattice, a=a, c=c, u=u, cubic=cubic, orthorhombic=orthorhombic)
