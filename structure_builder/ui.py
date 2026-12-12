"""ipywidgets front end: Bulk, Slab, Nanoribbon and Heterostructure builders.

Every builder is an ipw.VBox with a `title` and a `structure` trait (ase.Atoms) that is set on Apply.
"""
import io

import matplotlib
import matplotlib.pyplot as plt
import ase.build as build
import ipywidgets as ipw
import numpy as np
import traitlets
from ase.data import atomic_numbers
from ase.visualize.plot import Matplotlib as _AseMatplotlibWriter

from .bulk import (BULK_LATTICES, NN_OVER_A, bulk_reference, check_bulk_formula, element_counts,
                   make_bulk)
from .heterostructures import build_heterostructure, find_matches
from .lateral import build_lateral, find_lateral_matches, interface_side
from .layers import describe, keep_atoms, orient_layer, read_structure, separate_layers, upload_contents
from .molecules import (MOLECULES, atomic_layers, find_adsorption_sites, molecule_bonds,
                        molecule_from_library, molecule_from_smiles, place, rotate)
from .ribbons import RibbonCutter, edge_vector, width as ribbon_width
from .sheets2d import SHEETS, make_sheet
from .slabs import SlabCutter

PERIODIC_TABLE = """\
H . . . . . . . . . . . . . . . . He
Li Be . . . . . . . . . . B C N O F Ne
Na Mg . . . . . . . . . . Al Si P S Cl Ar
K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe
Cs Ba La Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn"""

# ============================================================ UI helpers

LABEL_W, INPUT_W = "110px", "180px"
NUM = ipw.Layout(width="90px")
SMALL = ipw.Layout(width="60px")
# one colour per atomic layer in the molecule-on-surface preview, top layer first, cycling if there are
# more layers than colours
LAYER_PALETTE = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2", "#9d755d", "#ff9da6", "#79706e"]


class Form:
    """A tidy  label | input | unit  grid whose rows can be shown or hidden."""

    def __init__(self):
        self.rows, self.boxes, self.grid = {}, {}, ipw.VBox(layout=ipw.Layout(grid_gap="4px"))

    def add(self, key, label, widget, unit=""):
        cells = (ipw.HTML(f"<b>{label}</b>"), widget, ipw.HTML(f"<span style='color:#666'>{unit}</span>"))
        self.rows[key] = cells
        # one grid per row, all with the same columns: hiding a row never shifts the others
        self.boxes[key] = ipw.GridBox(cells, layout=ipw.Layout(
            grid_template_columns=f"{LABEL_W} 250px 1fr", grid_gap="0 8px", align_items="center"))
        self.grid.children = [*self.grid.children, self.boxes[key]]
        return widget

    def show(self, key, visible=True):
        self.boxes[key].layout.display = "" if visible else "none"

    def unit(self, key):
        return self.rows[key][2]


def periodic_table(on_pick):
    """Small toggle button + hidden periodic table; on_pick(symbol) is called on click."""
    table = ipw.VBox(layout=ipw.Layout(display="none"))
    lines = []
    for line in PERIODIC_TABLE.splitlines():
        cells = []
        for s in line.split():
            if s == ".":
                cells.append(ipw.Label(layout=ipw.Layout(width="45px")))
            else:
                b = ipw.Button(description=s, layout=ipw.Layout(width="45px"))
                b.on_click(lambda b: on_pick(b.description))
                cells.append(b)
        lines.append(ipw.HBox(cells))
    table.children = lines
    toggle = ipw.Button(icon="table", tooltip="Periodic table", layout=ipw.Layout(width="36px"))
    toggle.on_click(lambda _: setattr(table.layout, "display", "" if table.layout.display == "none" else "none"))
    return toggle, table


def summary_html(atoms=None, label="", source="", warnings=(), error=""):
    """Result card: formula and size, where the numbers come from, and warnings."""
    if error:
        return f"<div style='color:#c62828'>✖ {error}</div>"
    if atoms is None:
        return ""
    cell = " × ".join(f"{x:.1f}" for x in atoms.cell.lengths())
    html = (f"<div style='font-size:1.05em'><b>{atoms.get_chemical_formula()}</b> · {len(atoms)} atom{'s' * (len(atoms) != 1)}"
            f" · cell {cell} Å</div><div>{label}</div>")
    if source:
        html += f"<div style='color:#666'>ⓘ {source}. Relax before use.</div>"
    for w in warnings:
        html += f"<div style='color:#b36b00'>⚠ {w}</div>"
    return html


def for_aiida(atoms):
    """Structure handed to AiiDA: tags cleared, because StructureData turns every non-zero ASE tag into a
    separate kind (Pt with tag 2 -> kind 'Pt2', i.e. a separate SIESTA species needing its own
    pseudopotential). ASE constraints are dropped by StructureData anyway."""
    atoms = atoms.copy()
    atoms.set_tags(0)
    atoms.set_constraint()
    return atoms


def footer(summary, apply):
    return ipw.HBox([summary, apply], layout=ipw.Layout(
        justify_content="space-between", align_items="flex-start", border_top="1px solid #ddd",
        padding="6px 0 0 0", margin="8px 0 0 0"))


def dedupe_labels(labels):
    """Append a distinguishing number to any label that repeats (some materials have edge cuts at
    different offsets that read the same way, e.g. black phosphorene's two P-only zigzag edges);
    labels that are already unique, which is the common case, are left exactly as they are."""
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    seen, out = {}, []
    for label in labels:
        if counts[label] > 1:
            seen[label] = seen.get(label, 0) + 1
            out.append(f"{label} ({seen[label]})")
        else:
            out.append(label)
    return out


def single_entry_value(value):
    """`value` (an ipywidgets FileUpload's raw `.value`) collapsed to just its most-recently-picked
    entry, in the same container type (a dict keyed by name on ipywidgets 7, a tuple of dicts on
    ipywidgets 8+). Picking a file a second time can leave the previous one in `.value` too (`multiple`
    doesn't fully prevent this in every ipywidgets version) - this is what keeps the button's "... (N)"
    count settling back to exactly 1 (one file picked) instead of accumulating to 2, 3, ..."""
    if isinstance(value, dict):
        name, item = list(value.items())[-1]
        return {name: item}
    return (value[-1],)


def fresh_upload(old):
    """A new FileUpload with the same configuration as `old` and its value collapsed to just the one
    most-recently-picked file (see `single_entry_value`), to swap in for it once a file has been read: the
    button's "... (N)" file count (part of ipywidgets' own FileUpload button label, not controllable from
    Python) then settles on "... (1)" - a file is attached - instead of accumulating or going stale.
    `tooltip` isn't a FileUpload trait in every ipywidgets version, so it's only copied where it exists;
    `layout` is rebuilt rather than shared, since two widgets sharing one Layout object can hide or resize
    together."""
    kwargs = dict(accept=old.accept, multiple=old.multiple, description=old.description, icon=old.icon)
    if "tooltip" in old.trait_names():
        kwargs["tooltip"] = old.tooltip
    try:
        kwargs["layout"] = ipw.Layout(width=old.layout.width)
    except Exception:
        pass
    new = ipw.FileUpload(**kwargs)
    try:
        new.set_trait("value", single_entry_value(old.value))
    except Exception:
        pass
    return new


def replace_upload(old, observer):
    """Swap `old` for a fresh FileUpload (see `fresh_upload`) with `observer` attached to its "value".
    Building the replacement must never be allowed to break the upload it's cleaning up after, so on any
    failure (an ipywidgets build with a FileUpload we didn't anticipate) this falls back to collapsing
    `old`'s own value down to one entry in place (see `single_entry_value`) and keeps using it."""
    try:
        new = fresh_upload(old)
    except Exception:
        try:
            old.set_trait("value", single_entry_value(old.value))
        except Exception:
            pass
        return old
    new.observe(observer, "value")
    return new


# ============================================================ bulk builder

def bulk_builder(title="Bulk"):
    """Bulk crystal builder (ase.build.bulk)."""
    form = Form()
    formula = ipw.Text(placeholder="Cu, Si, NaCl, GaN", layout=ipw.Layout(width="140px"))
    table_button, table = periodic_table(lambda s: setattr(formula, "value", formula.value + s))
    form.add("formula", "Formula", ipw.HBox([formula, table_button]))
    lattice = form.add("lattice", "Structure", ipw.Dropdown(options=BULK_LATTICES, layout=ipw.Layout(width=INPUT_W)))
    a = form.add("a", "a", ipw.BoundedFloatText(3.61, min=0.5, max=30, step=0.001, layout=NUM), "Å")
    c = form.add("c", "c", ipw.BoundedFloatText(0, min=0, max=50, step=0.001, layout=NUM), "Å · 0 = ideal c/a")
    u = form.add("u", "u", ipw.BoundedFloatText(0, min=0, max=0.5, step=0.001, layout=NUM), "0 = equal bonds")
    cell = form.add("cell", "Cell", ipw.Dropdown(options=["primitive", "cubic", "orthorhombic"],
                                                 layout=ipw.Layout(width=INPUT_W)))
    x, y, z = (ipw.BoundedIntText(1, min=1, max=30, layout=SMALL) for _ in range(3))
    form.add("size", "Size", ipw.HBox([x, y, z]), "unit cells (x, y, z)")
    summary = ipw.HTML()
    apply = ipw.Button(description="Apply", button_style="primary")

    box = ipw.VBox([form.grid, table, footer(summary, apply)])
    box.add_traits(structure=traitlets.Any(allow_none=True))
    box.title = title
    state = {"busy": False, "source": "", "note": ""}

    def defaults(change=None):
        """Fill structure and lattice constants from references (still editable)."""
        if state["busy"]:
            return
        ref = bulk_reference(formula.value)
        state["busy"] = True
        try:
            if ref and change is not None and change["owner"] is formula and ref[0] in BULK_LATTICES:
                lattice.value = ref[0]
            state["note"] = ""
            if ref and ref[0] == lattice.value:
                a.value, c.value, u.value = ref[1], ref[2], ref[3]
                state["source"] = f"Lattice constants: {ref[4]}"
            elif ref and ref[0] in NN_OVER_A:  # keep the nearest-neighbour distance of the reference phase
                a.value = round(ref[1] * NN_OVER_A[ref[0]] / NN_OVER_A[lattice.value], 3)
                c.value, u.value = 0, 0
                state["source"] = f"a estimated from the nearest-neighbour distance of {ref[0]}"
                state["note"] = f"reference structure of {formula.value.strip()} is {ref[0]}"
            else:
                state["source"] = ""
                state["note"] = "no reference value: enter the lattice constant yourself"
        finally:
            state["busy"] = False
        make()

    def make(_=None):
        form.show("c", lattice.value in ("hcp", "wurtzite"))
        form.show("u", lattice.value == "wurtzite")
        if state["busy"]:
            return None
        text = formula.value.strip()
        if not text:
            summary.value = ""
            return None
        counts = element_counts(text)
        error = check_bulk_formula(counts, lattice.value) if counts else f"'{text}' is not a valid formula"
        if error:
            summary.value = summary_html(error=error)
            return None
        try:
            atoms = make_bulk(text, lattice.value, a=a.value, c=c.value or None, u=u.value or None,
                              cubic=cell.value == "cubic", orthorhombic=cell.value == "orthorhombic")
        except Exception as err:
            summary.value = summary_html(error=str(err))
            return None
        atoms = atoms.repeat((x.value, y.value, z.value))
        warnings = [state["note"]] if state["note"] else []
        summary.value = summary_html(atoms, f"{lattice.value} · {atoms.get_volume() / len(atoms):.2f} Å³/atom",
                                     state["source"], warnings)
        return atoms

    def do_apply(_=None):
        atoms = make()
        if atoms is not None:
            box.structure = for_aiida(atoms)

    formula.observe(defaults, "value")
    lattice.observe(defaults, "value")
    for w in (a, c, u, cell, x, y, z):
        w.observe(make, "value")
    apply.on_click(do_apply)
    defaults()
    return box


# ============================================================ general nanoribbon builder (library based)




PARAM_LABELS = {"a": ("a", "Å"), "h": ("Buckling", "Å"), "d": ("M–X bond", "Å"), "d_S": ("Mo–S bond", "Å"),
                "d_Se": ("Mo–Se bond", "Å"), "a_zigzag": ("a (zigzag)", "Å"), "a_armchair": ("b (armchair)", "Å"),
                "d_mm": ("M–M bond", "Å"), "d_mx": ("M–X bond", "Å"), "d_O": ("Ti–O bond", "Å")}
HONEYCOMB_SHEETS = {k for k, s in SHEETS.items() if s.group == "Honeycomb"}


def form_row(label, widget, unit=""):
    return ipw.GridBox([ipw.HTML(f"<b>{label}</b>"), widget, ipw.HTML(f"<span style='color:#666'>{unit}</span>")],
                       layout=ipw.Layout(grid_template_columns=f"{LABEL_W} 250px 1fr", grid_gap="0 8px",
                                         align_items="center"))


def nanoribbon_builder(title="Nanoribbon"):
    """Nanoribbon cut from any sheet of the 2D library (or a sheet read from a file)."""
    form = Form()
    # a plain Dropdown (not a Combobox): a Combobox only lists options matching what's already typed, so
    # once one is picked you'd have to clear the text again to see the rest of the library
    material = ipw.Dropdown(options=[("choose a material...", "")] + [(name, name) for name in SHEETS],
                            value="", layout=ipw.Layout(width="180px"))
    upload = ipw.FileUpload(accept=".cif,.vasp,.xyz,.extxyz,POSCAR,CONTCAR", multiple=False,
                            description="", icon="upload", tooltip="Read a 2D sheet from a file (CIF, POSCAR, xyz)",
                            layout=ipw.Layout(width="40px"))
    upload_box = ipw.HBox([material, upload])
    form.add("material", "Material", upload_box, "library or your own sheet")
    params_box = ipw.VBox(layout=ipw.Layout(grid_gap="4px"))
    form.grid.children = [*form.grid.children, params_box]
    edge = form.add("edge", "Edge", ipw.ToggleButtons(options=["zigzag", "armchair", "chiral"],
                                                      style={"button_width": "78px"}))
    n, m = ipw.BoundedIntText(3, min=-20, max=20, layout=SMALL), ipw.BoundedIntText(1, min=-20, max=20, layout=SMALL)
    form.add("chiral", "Chirality", ipw.HBox([n, m]), "(n, m), GNR convention")
    rows = form.add("rows", "Width N", ipw.BoundedIntText(7, min=1, max=200, layout=NUM), "")
    left = form.add("left", "Left edge", ipw.Dropdown(layout=ipw.Layout(width="220px")))
    right = form.add("right", "Right edge", ipw.Dropdown(layout=ipw.Layout(width="220px")))
    passivant = form.add("passivant", "Passivation", ipw.ToggleButtons(options=["none", "H", "F"],
                                                                       style={"button_width": "56px"}))
    length = form.add("length", "Length", ipw.BoundedIntText(1, min=1, max=50, layout=NUM), "unit cells")
    vacuum = form.add("vacuum", "Vacuum", ipw.BoundedFloatText(7.5, min=2, max=40, step=0.1, layout=NUM),
                      "Å per side")
    summary = ipw.HTML()
    apply = ipw.Button(description="Apply", button_style="primary")
    box = ipw.VBox([form.grid, footer(summary, apply)])
    box.add_traits(structure=traitlets.Any(allow_none=True))
    box.title = title
    state = {"busy": False, "cutter": None, "sheet": None, "params": {}, "file": None}

    def sheet_info():
        if state["file"] is not None:
            return None
        return SHEETS.get(material.value)

    def on_material(_=None):
        info = sheet_info()
        widgets = {}
        if info is not None:
            for key, value in info.params.items():
                label, unit = PARAM_LABELS.get(key, (key, "Å"))
                widgets[key] = ipw.BoundedFloatText(value, min=0.1, max=50, step=0.001, layout=NUM)
                widgets[key].observe(on_geometry, "value")
            params_box.children = [form_row(PARAM_LABELS.get(k, (k,))[0], w, PARAM_LABELS.get(k, (k, "Å"))[1])
                                   for k, w in widgets.items()]
        else:
            params_box.children = []
        state["params"] = widgets
        # usual choice in the literature: H for honeycomb sheets and phosphorene, bare edges otherwise
        state["busy"] = True
        passivant.value = "H" if info is not None and (info.group == "Honeycomb" or "phosphorene" in
                                                        material.value) else "none"
        state["busy"] = False
        on_geometry()

    def on_upload(change):
        nonlocal upload
        if not upload.value:
            return
        old_upload = upload
        try:
            name, data = upload_contents(old_upload)
            sheet = orient_layer(read_structure(name, data))
        except Exception as err:
            summary.value = summary_html(error=str(err))
            return
        finally:
            upload = replace_upload(old_upload, on_upload)
            upload_box.children = [material, upload]
        state["file"] = (name, sheet)
        state["busy"] = True
        material.value = ""
        state["busy"] = False
        on_material()

    def on_material_picked(_=None):
        if state["busy"]:
            return
        if material.value in SHEETS:
            state["file"] = None
            on_material()

    def on_geometry(_=None):
        """Sheet, edge direction or parameters changed: rebuild the cutter and the edge options."""
        form.show("chiral", edge.value == "chiral")
        try:
            if state["file"] is not None:
                sheet, expected = state["file"][1], None
            else:
                info = sheet_info()
                if info is None:
                    return
                sheet = make_sheet(material.value, **{k: w.value for k, w in state["params"].items()})
                expected = info.bonds
            nn, mm = edge_vector(sheet, edge.value, (n.value, m.value))
            cutter = RibbonCutter(sheet, nn, mm, expected)
        except Exception as err:
            state["cutter"] = None
            summary.value = summary_html(error=str(err))
            return
        state["cutter"], state["sheet"] = cutter, sheet
        state["busy"] = True
        left.options = list(zip(dedupe_labels([c.label("left") for c in cutter.cuts]), range(len(cutter.cuts))))
        right.options = list(zip(dedupe_labels([c.label("right") for c in cutter.cuts]), range(len(cutter.cuts))))
        left.value = right.value = 0
        state["busy"] = False
        spacing = cutter.cell.get_volume() / cutter.cell.cell[2, 2] / np.linalg.norm(cutter.cell.cell[0])
        honey = state["file"] is None and material.value in HONEYCOMB_SHEETS
        unit = {"zigzag": "zigzag chains (N-ZGNR)" if honey else "rows",
                "armchair": "dimer lines (N-AGNR)" if honey else "rows"}.get(edge.value, "rows")
        form.unit("rows").value = f"<span style='color:#666'>{unit} · {spacing:.2f} Å each</span>"
        make()

    def make(_=None):
        if state["busy"] or state["cutter"] is None:
            return None
        cutter = state["cutter"]
        try:
            ribbon, notes = cutter.build(rows.value, cutter.cuts[left.value], cutter.cuts[right.value],
                                         "" if passivant.value == "none" else passivant.value, length.value,
                                         vacuum.value)
        except Exception as err:
            summary.value = summary_html(error=str(err))
            return None
        if state["file"] is not None:
            name, source, extra = state["file"][0], "imported sheet", ""
        else:
            info = SHEETS[material.value]
            name, source, extra = material.value, info.source, info.note
        main = set(state["sheet"].get_chemical_symbols())
        label = (f"{rows.value}-{edge.value} {name} nanoribbon · width {ribbon_width(ribbon, main):.1f} Å"
                 f" · periodic along z")
        warnings = list(notes)
        if extra:
            warnings.append(extra)
        if edge.value == "zigzag" and passivant.value == "none" and name in ("Graphene", "MoS2", "WS2", "MoSe2"):
            warnings.append("zigzag edges can be magnetic: set initial magnetic moments")
        summary.value = summary_html(ribbon, label, source, warnings)
        return ribbon

    def do_apply(_=None):
        ribbon = make()
        if ribbon is not None:
            box.structure = for_aiida(ribbon)

    material.observe(on_material_picked, "value")
    upload.observe(on_upload, "value")
    for w in (edge, n, m):
        w.observe(on_geometry, "value")
    for w in (rows, left, right, passivant, length, vacuum):
        w.observe(make, "value")
    apply.on_click(do_apply)
    on_material()
    return box


# ============================================================ slab builder



# Same surfaces as the ASE GUI: name -> (crystal, orthogonal cell, ASE function)
SURFACES = {
    "FCC(100)": ("fcc", "ortho", build.fcc100), "FCC(110)": ("fcc", "ortho", build.fcc110),
    "FCC(111)": ("fcc", "both", build.fcc111), "FCC(211)": ("fcc", "ortho", build.fcc211),
    "BCC(100)": ("bcc", "ortho", build.bcc100), "BCC(110)": ("bcc", "both", build.bcc110),
    "BCC(111)": ("bcc", "both", build.bcc111), "HCP(0001)": ("hcp", "both", build.hcp0001),
    "HCP(10-10)": ("hcp", "ortho", build.hcp10m10), "DIAMOND(100)": ("diamond", "ortho", build.diamond100),
    "DIAMOND(111)": ("diamond", "non-ortho", build.diamond111),
}
CUBIC = {"fcc", "bcc", "sc", "diamond", "rocksalt", "zincblende"}


def slab_builder(title="Slab"):
    """Surface slab: the ASE-GUI surfaces, or any (hkl) of any bulk crystal with a choice of termination."""
    form = Form()
    mode = form.add("mode", "Surface from", ipw.ToggleButtons(options=["ASE surfaces", "Miller (hkl)"],
                                                              style={"button_width": "112px"}))
    formula = ipw.Text(placeholder="Cu, Pt, Si, NaCl", layout=ipw.Layout(width="140px"))
    table_button, table = periodic_table(lambda s: setattr(formula, "value", formula.value + s))
    upload = ipw.FileUpload(accept=".cif,.vasp,.xyz,.extxyz,POSCAR,CONTCAR", multiple=False, description="",
                            icon="upload", tooltip="Read a bulk crystal from a file", layout=ipw.Layout(width="40px"))
    upload_box = ipw.HBox([formula, table_button, upload])
    form.add("formula", "Material", upload_box)
    surface_kind = form.add("surface", "Surface", ipw.Dropdown(options=list(SURFACES), layout=ipw.Layout(width="180px")))
    lattice = form.add("lattice", "Bulk structure", ipw.Dropdown(options=BULK_LATTICES, layout=ipw.Layout(width="180px")))
    h, k, l = (ipw.BoundedIntText(v, min=-12, max=12, layout=SMALL) for v in (1, 1, 1))
    form.add("hkl", "Miller (hkl)", ipw.HBox([h, k, l]), "hexagonal: (hkil) → enter h k l")
    a = form.add("a", "a", ipw.BoundedFloatText(3.61, min=0.5, max=30, step=0.001, layout=NUM), "Å")
    c = form.add("c", "c", ipw.BoundedFloatText(0, min=0, max=50, step=0.001, layout=NUM), "Å · 0 = ideal c/a")
    ortho = form.add("ortho", "Orthogonal cell", ipw.Checkbox(True, indent=False))
    termination = form.add("termination", "Termination", ipw.Dropdown(layout=ipw.Layout(width="250px")),
                           "surface plane")
    symmetric = form.add("symmetric", "Symmetric slab", ipw.Checkbox(False, indent=False),
                         "same plane on top and bottom")
    layers = form.add("layers", "Layers", ipw.BoundedIntText(4, min=1, max=60, layout=NUM), "")
    x, y = ipw.BoundedIntText(1, min=1, max=20, layout=SMALL), ipw.BoundedIntText(1, min=1, max=20, layout=SMALL)
    form.add("repeat", "In-plane size", ipw.HBox([x, ipw.HTML("×"), y]), "surface cells")
    vacuum = form.add("vacuum", "Vacuum", ipw.BoundedFloatText(7.5, min=2, max=40, step=0.1, layout=NUM),
                      "Å per side")
    summary = ipw.HTML()
    apply = ipw.Button(description="Apply", button_style="primary")
    box = ipw.VBox([form.grid, table, footer(summary, apply)])
    box.add_traits(structure=traitlets.Any(allow_none=True))
    box.title = title
    state = {"busy": False, "file": None, "cutter": None, "source": "", "note": ""}

    def crystal():
        return SURFACES[surface_kind.value][0] if mode.value == "ASE surfaces" else lattice.value

    def defaults(change=None):
        """Lattice constants from the references (still editable), as in the Bulk tab."""
        if state["busy"]:
            return
        state["busy"] = True
        try:
            ref = bulk_reference(formula.value)
            if (ref and mode.value == "Miller (hkl)" and change is not None and change["owner"] is formula
                    and ref[0] in BULK_LATTICES):
                lattice.value = ref[0]
            target = crystal()
            state["note"] = ""
            if ref and ref[0] == target:
                a.value, c.value = ref[1], ref[2]
                state["source"] = f"Lattice constants: {ref[4]}"
            elif ref and ref[0] in NN_OVER_A and target in NN_OVER_A:
                a.value, c.value = round(ref[1] * NN_OVER_A[ref[0]] / NN_OVER_A[target], 3), 0
                state["source"] = f"a estimated from the nearest-neighbour distance of {ref[0]}"
                state["note"] = f"reference structure of {formula.value.strip()} is {ref[0]}, not {target}"
            else:
                state["source"] = ""
                state["note"] = "no reference value: enter the lattice constant yourself" if formula.value else ""
        finally:
            state["busy"] = False
        refresh()

    def refresh(_=None):
        """Show the right rows; in Miller mode rebuild the termination list."""
        common, use_file = mode.value == "ASE surfaces", state["file"] is not None and mode.value != "ASE surfaces"
        kind = SURFACES[surface_kind.value][1]
        form.show("surface", common)
        form.show("ortho", common and kind == "both")
        if common and kind != "both":
            ortho.value = kind == "ortho"
        elif common and state.get("last_surface") != surface_kind.value:
            ortho.value = False                       # an orthogonal cell needs an even y size
        state["last_surface"] = surface_kind.value
        for key in ("hkl", "termination", "symmetric"):
            form.show(key, not common)
        form.show("lattice", not common and not use_file)
        form.show("a", not use_file)
        form.show("c", not use_file and crystal() in ("hcp", "wurtzite"))
        upload.layout.display = "none" if common else ""
        form.unit("layers").value = ("<span style='color:#666'>atomic layers</span>" if common else
                                     "<span style='color:#666'>repeat units along the normal</span>")
        state["cutter"] = None
        if not common:
            try:
                bulk_conv, bulk_prim = miller_bulk()
                cutter = SlabCutter(bulk_conv, (h.value, k.value, l.value), primitive=bulk_prim)
            except Exception as err:
                termination.options = []
                summary.value = summary_html(error=str(err)) if formula.value or use_file else ""
                return
            state["cutter"] = cutter
            state["busy"] = True
            termination.options = cutter.terminations()
            termination.value = termination.options[0][1]
            state["busy"] = False
        make()

    def miller_bulk():
        if state["file"] is not None:
            return state["file"][1], None
        text = formula.value.strip()
        counts = element_counts(text)
        if not counts:
            raise ValueError(f"'{text}' is not a valid formula")
        error = check_bulk_formula(counts, lattice.value)
        if error:
            raise ValueError(error)
        kw = dict(a=a.value, c=c.value or None)
        conv = make_bulk(text, lattice.value, cubic=lattice.value in CUBIC, **kw)
        prim = make_bulk(text, lattice.value, **kw) if lattice.value in CUBIC else None
        return conv, prim

    def make(_=None):
        if state["busy"]:
            return None
        warnings = [state["note"]] if state["note"] else []
        try:
            if mode.value == "ASE surfaces":
                sym = formula.value.strip()
                if not sym:
                    summary.value = ""
                    return None
                if sym not in atomic_numbers:
                    raise ValueError("common surfaces need a single element; use Miller (hkl) for compounds")
                kind, _, func = SURFACES[surface_kind.value]
                extra = {"c": c.value} if kind == "hcp" and c.value else {}
                slab = func(sym, (x.value, y.value, layers.value), a=a.value, vacuum=vacuum.value,
                            orthogonal=ortho.value, **extra)
                label = f"{sym}{surface_kind.value[surface_kind.value.index('('):]} · {layers.value} layers"
                source = state["source"]
            else:
                cutter = state["cutter"]
                if cutter is None:
                    return None
                slab, notes = cutter.build(layers.value, termination.value, symmetric.value, vacuum.value,
                                           (x.value, y.value))
                warnings += notes
                name = state["file"][0] if state["file"] is not None else formula.value.strip()
                label = f"{name}({h.value}{k.value}{l.value}) · {slab.get_tags().max() + 1} atomic layers"
                source = "imported bulk" if state["file"] is not None else state["source"]
        except Exception as err:
            text = str(err)
            if "must be even" in text:
                text = "the orthogonal cell needs an even in-plane y size (or untick Orthogonal cell)"
            summary.value = summary_html(error=text)
            return None
        slab.pbc = True
        z = slab.positions[:, 2]
        area = np.linalg.norm(np.cross(slab.cell[0], slab.cell[1]))
        label += f" · thickness {z.max() - z.min():.1f} Å · area {area:.1f} Å²"
        summary.value = summary_html(slab, label, source, warnings)
        return slab

    def on_upload(_=None):
        nonlocal upload
        if not upload.value:
            return
        old_upload = upload
        try:
            name, data = upload_contents(old_upload)
            structure = read_structure(name, data)
        except Exception as err:
            summary.value = summary_html(error=f"could not read the file: {err}")
            return
        finally:
            upload = replace_upload(old_upload, on_upload)
            upload_box.children = [formula, table_button, upload]
        state["file"] = (name, structure)
        state["busy"] = True
        formula.value = ""
        state["busy"] = False
        state["source"] = ""
        refresh()

    def on_formula(change):
        state["file"] = None
        defaults(change)

    def do_apply(_=None):
        slab = make()
        if slab is not None:
            box.structure = for_aiida(slab)

    formula.observe(on_formula, "value")
    for w in (mode, surface_kind, lattice):
        w.observe(defaults, "value")
    for w in (h, k, l, a, c):
        w.observe(refresh, "value")
    upload.observe(on_upload, "value")
    for w in (ortho, termination, symmetric, layers, x, y, vacuum):
        w.observe(make, "value")
    apply.on_click(do_apply)
    defaults()
    return box


# ============================================================ heterostructure builder

def preview_png(atoms, repeat=(2, 2), width=7.0, sites=None, cell2d=None, extra=None, mark=None,
               layer_colors=None, extra_color="#d81b60", bonds=None):
    """Top and side view of a structure as PNG bytes (matplotlib, no display needed).

    `extra`: atoms added once, at their own absolute positions, after `atoms` has been repeated - for an
    adsorbed molecule, so the picture can repeat the bare substrate for clarity without also duplicating
    the one molecule sitting on it. `extra_color`: its atoms' colour, when `layer_colors` is given.

    `bonds`: (i, j) index pairs (see `molecules.molecule_bonds`) into `extra` if given, else into `atoms`
    itself - drawn as sticks on the top view only, so a free-standing molecule's shape reads at a glance;
    never drawn for a substrate, which has no `bonds` passed for it.

    `layer_colors`: one colour per atom of `atoms` (same order, same length), typically one colour per
    atomic layer repeated for every atom of that layer (see `molecules.atomic_layers`) - so the layers of
    a substrate are easy to tell apart regardless of which elements they happen to share. Left as None,
    `plot_atoms` falls back to its own per-element colouring.

    `sites`, with `cell2d` (the substrate's in-plane cell, 2x2): a list of (xy, label) adsorption sites
    (see `molecules.find_adsorption_sites`) to mark on the top view, numbered 1, 2, 3, ... in the same
    order as a Select built from them - so a site picked there can be found in the picture and vice versa,
    without having to tell site types apart only by their symmetry label. `mark`: one (x, y) point - the
    molecule's actual placement, whether or not it coincides with one of `sites` - drawn filled on top of
    them, so wherever the molecule is actually going stands out in the picture."""
    matplotlib.use("Agg")
    fig, (top, side) = plt.subplots(1, 2, figsize=(width, width * 0.45),
                                    gridspec_kw={"width_ratios": [2.2, 1]})

    def draw(ax, rep, rotation=""):
        """Builds `atoms` (repeated `rep`, plus `extra` once) and renders it with ASE's own low-level
        writer (not the `plot_atoms` convenience wrapper), so `writer.positions` - the exact image-plane
        coordinates ASE placed each atom's circle at, after its own rotation/scale/centering - is still
        available afterwards for drawing bonds and the site/mark overlays in the SAME coordinate frame.
        Using the raw atomic (x, y) for those instead (as a plain `ax.plot` would) is wrong whenever ASE's
        transform isn't the identity, which is only the case by accident, e.g. for an unrotated top view
        of a structure that happens to sit near the origin."""
        out = atoms.repeat((*rep, 1))
        colors = list(layer_colors) * (rep[0] * rep[1]) if layer_colors is not None else None
        if extra is not None:
            out = out + extra
            if colors is not None:
                colors = colors + [extra_color] * len(extra)
        writer = _AseMatplotlibWriter(out, ax, rotation=rotation, radii=0.4, show_unit_cell=0,
                                      **({"colors": colors} if colors else {}))
        writer.write()
        return writer

    writer_top = draw(top, repeat)
    draw(side, (repeat[0], 1), rotation="-90x")

    extra_start = len(writer_top.positions) - len(extra) if extra is not None else 0
    if bonds:
        # zorder 0, strictly below the atom patches' default zorder of 1 (ASE's writer doesn't set one
        # explicitly), so the sticks end up behind the atom circles rather than drawn over them
        bond_pos = writer_top.positions[extra_start:, :2]
        for i, j in bonds:
            top.plot([bond_pos[i, 0], bond_pos[j, 0]], [bond_pos[i, 1], bond_pos[j, 1]], "-",
                    color="#444", lw=1.6, zorder=0, solid_capstyle="round")
    # site numbers disabled for now (favouring the per-layer colouring instead) - uncomment to bring back
    # if sites and cell2d is not None:
    #     for i, (xy, _) in enumerate(sites):
    #         for a in range(repeat[0]):
    #             for b in range(repeat[1]):
    #                 px, py = writer_top.to_image_plane_positions(
    #                     np.append(xy + a * cell2d[0] + b * cell2d[1], 0.0))[:2]
    #                 top.plot(px, py, "o", mfc="none", mec="#d81b60", ms=11, mew=1.4, zorder=5)
    #                 top.annotate(str(i + 1), (px, py), ha="center", va="center", fontsize=6.5,
    #                             color="#d81b60", fontweight="bold", zorder=6)
    if mark is not None:
        mx, my = writer_top.to_image_plane_positions(np.append(mark, 0.0))[:2]
        top.plot(mx, my, "o", mfc="#d81b60", mec="white", ms=14, mew=1.4, zorder=7)
    for ax, title in ((top, "top view"), (side, "side view")):
        ax.set_title(title, fontsize=9, color="#555")
        ax.axis("off")
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=90)
    plt.close(fig)
    return buffer.getvalue()


BUILTIN_OPTIONS = [(f"{name}  ·  {sheet.group}", name) for group in ("Honeycomb", "TMD", "Other", "Complex")
                   for name, sheet in SHEETS.items() if sheet.group == group]


def section(title, first=False):
    """Small header that separates the parts of a form."""
    line = "" if first else "border-top:1px solid #e0e0e0;"
    return ipw.HTML(f"<div style='margin:10px 0 4px 0;padding-top:6px;{line}"
                    f"color:#666;font-size:0.85em;letter-spacing:0.06em;text-transform:uppercase'>{title}</div>")


CARD = dict(border="1px solid #dcdcdc", padding="8px 10px", margin="0 8px 0 0", width="48%",
           box_sizing="border-box")


class LayerPicker(ipw.VBox):
    """One layer of a heterostructure, shown as a card: a built-in 2D material or a file.
    `layer` holds the result (ase.Atoms in the standard 2D frame) or None."""
    layer = traitlets.Any(allow_none=True)

    def __init__(self, label, default):
        self.name, self.source, self.note, self._file, self._parts = default, "", "", None, []
        self.bonds = None
        def full():                    # one Layout per widget: a shared Layout would hide them all together
            return ipw.Layout(width="100%")
        self.kind = ipw.ToggleButtons(options=["Built-in", "From file"], style={"button_width": "110px"})
        self.builtin = ipw.Dropdown(options=BUILTIN_OPTIONS, value=default, layout=full())
        self.upload = ipw.FileUpload(accept=".cif,.vasp,.xyz,.extxyz,.xsf,.pdb,POSCAR,CONTCAR", multiple=False,
                                     description="Choose file", icon="upload", layout=ipw.Layout(width="140px"))
        self.file_label = ipw.HTML("<span style='color:#888'>CIF, POSCAR, xyz …</span>")
        self.use = ipw.Dropdown(description="Use", layout=full(), style={"description_width": "30px"})
        self.info = ipw.HTML()
        self.file_box = ipw.HBox([self.upload, self.file_label], layout=ipw.Layout(align_items="center",
                                                                                  grid_gap="8px"))
        super().__init__([ipw.HTML(f"<b>{label}</b>"), self.kind, self.builtin, self.file_box, self.use, self.info],
                         layout=ipw.Layout(**CARD, grid_gap="6px"))
        self.kind.observe(self._update, "value")
        self.builtin.observe(self._update, "value")
        self.use.observe(self._update, "value")
        self.upload.observe(self._on_upload, "value")
        self._update()

    def _on_upload(self, _=None):
        if not self.upload.value:
            return
        old_upload = self.upload
        try:
            name, data = upload_contents(old_upload)
            full = orient_layer(read_structure(name, data))
        except Exception as err:
            self._file, self._parts = None, []
            self.file_label.value = f"<span style='color:#c62828'>✖ {err}</span>"
            self._update()
            return
        finally:
            self.upload = replace_upload(old_upload, self._on_upload)
            self.file_box.children = [self.upload, self.file_label]
        self._file, self._parts = (name, full), separate_layers(full)
        self.file_label.value = f"<b>{name}</b>"
        n = len(self._parts)
        self.use.options = [("whole file", -1)] + ([(f"only layer {k + 1} (from the bottom)", k)
                                                    for k in range(n)] if n > 1 else [])
        self.use.value = -1
        self._update()

    def _update(self, _=None):
        builtin = self.kind.value == "Built-in"
        self.builtin.layout.display = "" if builtin else "none"
        self.file_box.layout.display = "none" if builtin else ""
        self.use.layout.display = "" if not builtin and len(self._parts) > 1 else "none"
        if builtin:
            self.name = self.builtin.value
            self.source = SHEETS[self.name].source
            self.note = SHEETS[self.name].note
            self.bonds = SHEETS[self.name].bonds
            layer = make_sheet(self.name, vacuum=5.0)
        elif self._file is not None:
            name, full = self._file
            layer = full if self.use.value in (None, -1) else keep_atoms(full, self._parts[self.use.value])
            self.name, self.source, self.note, self.bonds = name, "imported", "", None
        else:
            self.layer = None
            self.info.value = "<span style='color:#888;font-size:0.9em'>no file yet</span>"
            return
        self.info.value = f"<span style='color:#555;font-size:0.9em'>{describe(layer)}</span>"
        self.layer = layer


def heterostructure_builder(title="Hetero (vertical)"):
    """Two 2D layers matched into a common supercell (lattice matching) and stacked."""
    bottom = LayerPicker("Bottom layer", "Graphene")
    top = LayerPicker("Top layer", "h-BN")
    layers = ipw.HBox([bottom, top], layout=ipw.Layout(width="100%"))

    match_form = Form()
    twist_mode = match_form.add("twist_mode", "Twist angle", ipw.ToggleButtons(
        options=["Search all", "Fixed"], style={"button_width": "96px"}), "rotation of the top layer")
    twist = match_form.add("twist", "Angle", ipw.BoundedFloatText(21.787, min=-180, max=180, step=0.01,
                                                                  layout=NUM),
                           "° · e.g. twisted graphene: 21.79, 13.17, 9.43, 7.34")
    max_strain = match_form.add("max_strain", "Max strain", ipw.BoundedFloatText(3.0, min=0.0, max=15, step=0.1,
                                                                                layout=NUM), "%")
    # 500 keeps the search well under a couple of seconds even for a worst-case (poorly-matched) pair:
    # the search enumerates every candidate supercell up to this size before it can tell which pair is
    # actually the best match, so the cost is set by this ceiling itself, not by how well the two
    # materials happen to match — and the matches worth using are the small ones in any case.
    max_atoms = match_form.add("max_atoms", "Max atoms", ipw.BoundedIntText(200, min=2, max=500, step=50,
                                                                           layout=NUM), "larger = slower")
    strained = match_form.add("strained", "Strained layer", ipw.ToggleButtons(
        options=[("Top", "top"), ("Shared", "both"), ("Bottom", "bottom")], style={"button_width": "70px"}),
        "which lattice is stretched to fit")
    find = match_form.add("find", "", ipw.Button(description="Find matches", icon="search", button_style="info",
                                                 layout=ipw.Layout(width="160px")))

    results = ipw.Select(rows=6, layout=ipw.Layout(width="100%"))
    stack_form = Form()
    distance = stack_form.add("distance", "Interlayer gap", ipw.BoundedFloatText(3.4, min=1.0, max=10, step=0.05,
                                                                                 layout=NUM), "Å · vdW ≈ 3.2–3.6")
    s1, s2 = (ipw.BoundedFloatText(0.0, min=-1, max=1, step=1 / 3, layout=SMALL) for _ in range(2))
    stack_form.add("shift", "Top shift", ipw.HBox([s1, s2]), "fractions of the top cell, e.g. 1/3 2/3")
    vacuum = stack_form.add("vacuum", "Vacuum", ipw.BoundedFloatText(7.5, min=2, max=40, step=0.1, layout=NUM),
                            "Å per side")
    image = ipw.Image(format="png", layout=ipw.Layout(max_width="620px"))
    status = ipw.HTML()
    summary = ipw.HTML()
    apply = ipw.Button(description="Apply", button_style="primary")
    result_part = ipw.VBox([
        section("Result"),
        ipw.HTML("<span style='color:#666;font-size:0.9em'>atoms · largest strain · twist · area "
                 "(± = two mirror-image twists with the same energy)</span>"),
        results, stack_form.grid, image])

    box = ipw.VBox([section("Layers", first=True), layers, section("Matching"), match_form.grid, status,
                    result_part, footer(summary, apply)])
    box.add_traits(structure=traitlets.Any(allow_none=True))
    box.title = title
    state = {"matches": [], "layers": None, "busy": False}

    def invalidate(_=None):
        """Inputs of the search changed: old matches are no longer valid."""
        match_form.show("twist", twist_mode.value == "Fixed")
        state["matches"] = []
        result_part.layout.display = "none"
        summary.value = ""
        missing = [w for w, p in (("bottom", bottom), ("top", top)) if p.layer is None]
        status.value = (f"<span style='color:#888'>Choose the {' and '.join(missing)} layer.</span>" if missing
                        else "<span style='color:#888'>Press <b>Find matches</b> to list the possible "
                             "supercells.</span>")
        find.disabled = bool(missing)

    def search(_=None):
        B, T = bottom.layer, top.layer
        if B is None or T is None:
            return
        density = (len(B) / abs(np.linalg.det(B.cell.array[:2, :2]))
                   + len(T) / abs(np.linalg.det(T.cell.array[:2, :2])))
        find.disabled, find.description = True, "Searching…"
        try:
            matches = find_matches(B, T, max_area=max_atoms.value / density * 1.05,
                                   max_strain=max_strain.value / 100,
                                   twist=twist.value if twist_mode.value == "Fixed" else None, max_results=40)
            matches = [m for m in matches if m.atoms <= max_atoms.value]
            if twist_mode.value != "Fixed":           # +θ and −θ are mirror images: list them once
                merged, seen = [], set()
                for m in matches:
                    key = (m.atoms, round(m.max_strain, 4), round(abs(m.twist), 2))
                    if key not in seen:
                        seen.add(key)
                        m.mirror = any(abs(o.twist + m.twist) < 0.01 and o.atoms == m.atoms and abs(m.twist) > 0.01
                                       and abs(o.max_strain - m.max_strain) < 1e-4 for o in matches)
                        merged.append(m)
                matches = merged
        except Exception as err:
            status.value = summary_html(error=str(err))
            return
        finally:
            find.disabled, find.description = False, "Find matches"
        if not matches:
            result_part.layout.display = "none"
            status.value = summary_html(error="no match: increase Max strain or Max atoms"
                                        + (", or check the angle" if twist_mode.value == "Fixed" else ""))
            return
        status.value = f"<span style='color:#2e7d32'>✔ {len(matches)} match(es) found</span>"
        state["matches"], state["layers"] = matches, (B, T)

        def angle(m):
            return f"±{abs(m.twist):.2f}°" if getattr(m, "mirror", False) else f"{m.twist:+.2f}°"
        state["busy"] = True
        results.options = [(f"{k + 1:>2}.  {m.atoms} atoms  ·  {100 * m.max_strain:.2f} %  ·  {angle(m)}  ·  "
                            f"{m.area:.0f} Å²", k) for k, m in enumerate(matches)]
        results.value = 0
        state["busy"] = False
        result_part.layout.display = ""
        make()

    def make(_=None):
        if state["busy"] or not state["matches"]:
            return None
        B, T = state["layers"]
        mt = state["matches"][results.value]
        try:
            stack, info = build_heterostructure(B, T, mt, strained=strained.value, distance=distance.value,
                                                shift=(s1.value, s2.value), vacuum=vacuum.value)
        except Exception as err:
            summary.value = summary_html(error=str(err))
            return None
        pct = lambda e: " / ".join(f"{round(100 * x, 2) + 0.0:+.2f}" for x in e)
        label = (f"{top.name} on {bottom.name} · twist {info['twist']:+.2f}° · {info['n_bottom']} + "
                 f"{info['n_top']} atoms<br>strain: bottom {pct(info['strain_bottom'])} %, "
                 f"top {pct(info['strain_top'])} % (principal values)")
        warnings = [n for n in dict.fromkeys((bottom.note, top.note)) if n]
        if max(abs(x) for x in [*info["strain_bottom"], *info["strain_top"]]) > 0.02:
            warnings.append("strain above 2 %: electronic structure can change noticeably")
        warnings.append("interlayer gap is a starting guess: relax with a dispersion-corrected functional "
                        "(e.g. DFT-D3)")
        source = " · ".join(dict.fromkeys((bottom.source, top.source)))
        summary.value = summary_html(stack, label, source, warnings)
        image.value = preview_png(stack)
        return stack

    def do_apply(_=None):
        stack = make()
        if stack is not None:
            box.structure = for_aiida(stack)

    for picker in (bottom, top):
        picker.observe(invalidate, "layer")
    for w in (twist_mode, twist, max_strain, max_atoms):
        w.observe(invalidate, "value")
    find.on_click(search)
    for w in (results, strained, distance, s1, s2, vacuum):     # strain choice only rebuilds, no new search
        w.observe(make, "value")
    apply.on_click(do_apply)
    invalidate()
    return box


# ============================================================ lateral (in-plane) heterostructure builder

def lateral_builder(title="Hetero (lateral)"):
    """Two 2D materials joined side by side (in-plane heterojunction), as a superlattice or a ribbon."""
    left = LayerPicker("Left material (A)", "Graphene")
    right = LayerPicker("Right material (B)", "h-BN")
    materials = ipw.HBox([left, right], layout=ipw.Layout(width="100%"))

    form = Form()
    edge = form.add("edge", "Interface", ipw.ToggleButtons(options=["zigzag", "armchair", "chiral"],
                                                           style={"button_width": "78px"}),
                    "edge direction shared by both materials")
    n, m = ipw.BoundedIntText(3, min=-20, max=20, layout=SMALL), ipw.BoundedIntText(1, min=-20, max=20, layout=SMALL)
    form.add("chiral", "Chirality", ipw.HBox([n, m]), "(n, m), GNR convention")
    term_a = form.add("term_a", "A's edge", ipw.Dropdown(layout=ipw.Layout(width="250px")),
                      "which atoms of A touch B")
    term_b = form.add("term_b", "B's edge", ipw.Dropdown(layout=ipw.Layout(width="250px")),
                      "which atoms of B touch A")
    rows_a = form.add("rows_a", "Width of A", ipw.BoundedIntText(6, min=1, max=200, layout=NUM), "rows")
    rows_b = form.add("rows_b", "Width of B", ipw.BoundedIntText(6, min=1, max=200, layout=NUM), "rows")
    max_strain = form.add("max_strain", "Max strain", ipw.BoundedFloatText(3.0, min=0, max=15, step=0.1,
                                                                          layout=NUM), "% along the interface")
    max_length = form.add("max_length", "Max length", ipw.BoundedFloatText(40, min=2, max=200, step=5,
                                                                          layout=NUM), "Å along the interface")
    results = ipw.Select(rows=4, layout=ipw.Layout(width="100%"))

    out = Form()
    kind = out.add("kind", "Structure", ipw.ToggleButtons(options=[("Superlattice", "superlattice"),
                                                                   ("Ribbon", "ribbon")],
                                                          style={"button_width": "100px"}),
                   "periodic …A|B|A… or A|B with vacuum")
    passivant = out.add("passivant", "Outer edges", ipw.ToggleButtons(options=["none", "H", "F"],
                                                                      style={"button_width": "56px"}),
                        "passivation (ribbon only)")
    strained = out.add("strained", "Strained", ipw.ToggleButtons(
        options=[("A", "A"), ("Shared", "both"), ("B", "B")], value="B", style={"button_width": "70px"}),
        "which material adapts")
    shift = out.add("shift", "Shift of B", ipw.BoundedFloatText(0.0, min=-50, max=50, step=0.1, layout=NUM),
                    "Å along the interface")
    vacuum = out.add("vacuum", "Vacuum", ipw.BoundedFloatText(7.5, min=2, max=40, step=0.1, layout=NUM),
                     "Å per side")
    image = ipw.Image(format="png", layout=ipw.Layout(max_width="620px"))
    status = ipw.HTML()
    summary = ipw.HTML()
    apply = ipw.Button(description="Apply", button_style="primary")
    result_part = ipw.VBox([section("Result"),
                            ipw.HTML("<span style='color:#666;font-size:0.9em'>periods of A / periods of B · "
                                     "length along the interface · strain of B if B adapts</span>"),
                            results, out.grid, image])
    box = ipw.VBox([section("Materials", first=True), materials, section("Interface"), form.grid, status,
                    result_part, footer(summary, apply)])
    box.add_traits(structure=traitlets.Any(allow_none=True))
    box.title = title
    state = {"cutters": None, "matches": [], "busy": False}

    def cutter(picker):
        nn, mm = edge_vector(picker.layer, edge.value, (n.value, m.value))
        return RibbonCutter(picker.layer, nn, mm, picker.bonds)

    def on_geometry(_=None):
        """Materials or edge changed: new cutters, edge terminations and matches."""
        form.show("chiral", edge.value == "chiral")
        state["cutters"] = None
        if left.layer is None or right.layer is None:
            missing = [w for w, p in (("left", left), ("right", right)) if p.layer is None]
            status.value = f"<span style='color:#888'>Choose the {' and '.join(missing)} material.</span>"
            result_part.layout.display = "none"
            summary.value = ""
            return
        try:
            ca, cb = cutter(left), cutter(right)
        except Exception as err:
            status.value = summary_html(error=str(err))
            result_part.layout.display = "none"
            return
        state["cutters"] = (ca, cb)
        # which raw cut side ends up facing the other material, for each strip (depends on each
        # material's own cell, not just left/right in the abstract): A's interface side is always "+x";
        # B's is always "-x" (see build_lateral / _Strip), so B's near side is the one opposite its +x.
        near_a = interface_side(ca)
        near_b = "left" if interface_side(cb) == "right" else "right"
        state["busy"] = True
        for widget, c, near, other in ((term_a, ca, near_a, "B"), (term_b, cb, near_b, "A")):
            far = "left" if near == "right" else "right"
            labels = [f"{getattr(cut, near)} touches {other}  ·  {getattr(cut, far)} on the far edge  ·  "
                     f"{cut.broken} broken bond(s)" for cut in c.cuts]
            widget.options = list(zip(dedupe_labels(labels), range(len(c.cuts))))
            widget.value = 0
        state["busy"] = False
        on_search()

    def on_search(_=None):
        """1D matching along the interface (instant)."""
        if state["busy"] or state["cutters"] is None:
            return
        ca, cb = state["cutters"]
        la, lb = np.linalg.norm(ca.cell.cell[0]), np.linalg.norm(cb.cell.cell[0])
        matches = find_lateral_matches(la, lb, max_strain.value / 100, max_length.value)
        state["matches"] = matches
        if not matches:
            status.value = summary_html(error=f"no match along the interface (|T_A| = {la:.3f} Å, "
                                              f"|T_B| = {lb:.3f} Å): increase Max strain or Max length")
            result_part.layout.display = "none"
            summary.value = ""
            return
        status.value = (f"<span style='color:#2e7d32'>✔ {len(matches)} match(es)</span> "
                        f"<span style='color:#888'>· |T_A| = {la:.3f} Å, |T_B| = {lb:.3f} Å</span>")
        state["busy"] = True
        results.options = [(f"{k + 1:>2}.  {mt.label()}", k) for k, mt in enumerate(matches)]
        results.value = 0
        state["busy"] = False
        result_part.layout.display = ""
        make()

    def make(_=None):
        out.show("passivant", kind.value == "ribbon")
        if state["busy"] or state["cutters"] is None or not state["matches"]:
            return None
        ca, cb = state["cutters"]
        mt = state["matches"][results.value]
        try:
            atoms, info = build_lateral(ca, rows_a.value, ca.cuts[term_a.value], cb, rows_b.value,
                                        cb.cuts[term_b.value], mt, strained.value, kind.value,
                                        "" if passivant.value == "none" else passivant.value, vacuum.value,
                                        shift.value)
        except Exception as err:
            summary.value = summary_html(error=str(err))
            image.value = b""
            return None
        bonds_text = " and ".join(f"{a}/{b}" for a, b in info["interface_bonds"])
        label = (f"{left.name} | {right.name} · {edge.value} interface · {kind.value} · length "
                 f"{info['length']:.2f} Å<br>strain along the interface: A {100 * info['strain_A']:+.2f} %, "
                 f"B {100 * info['strain_B']:+.2f} % · interface bonds continued: {bonds_text}")
        warnings = list(info["notes"]) + [n for n in dict.fromkeys((left.note, right.note)) if n]
        if any(a < b for a, b in info["interface_bonds"]):
            warnings.append("not all broken bonds at the interface find a partner: the two lattices do not "
                            "continue into each other here (try other edge terminations, or the materials "
                            "are structurally different)")
        if any(w > 0 for w in info["widened"]):
            warnings.append(f"interface opened by {max(info['widened']):.2f} Å to avoid atoms being too close")
        if max(abs(info["strain_A"]), abs(info["strain_B"])) > 0.02:
            warnings.append("strain above 2 %: real interfaces this mismatched usually form misfit dislocations")
        warnings.append("interface geometry is a starting guess: relax it")
        source = " · ".join(dict.fromkeys((left.source, right.source)))
        summary.value = summary_html(atoms, label, source, warnings)
        image.value = preview_png(atoms, repeat=(1, max(2, int(np.ceil(12 / info["length"])))))
        return atoms

    def do_apply(_=None):
        atoms = make()
        if atoms is not None:
            box.structure = for_aiida(atoms)

    for picker in (left, right):
        picker.observe(on_geometry, "layer")
    for w in (edge, n, m):
        w.observe(on_geometry, "value")
    for w in (max_strain, max_length):
        w.observe(on_search, "value")
    for w in (term_a, term_b, rows_a, rows_b, results, kind, passivant, strained, shift, vacuum):
        w.observe(make, "value")
    apply.on_click(do_apply)
    on_geometry()
    return box


# ============================================================ molecule builder

def molecule_builder(title="Molecule"):
    """A molecule (from the library, a SMILES string, or a file), free in a vacuum box or placed on one
    of a substrate's automatically detected adsorption sites (ontop, bridge, hollow - found geometrically
    and reduced to one per symmetry orbit, not limited to the sites ASE's own `add_adsorbate` knows about)."""
    FOOTPRINT_MARGIN = 6.0   # Å of substrate kept clear around the molecule on every side
    form = Form()
    kind = form.add("kind", "Molecule", ipw.ToggleButtons(options=["Library", "SMILES", "From file"],
                                                           style={"button_width": "78px"}))
    library = form.add("library", "", ipw.Dropdown(
        options=[("choose a molecule...", "")] + [(n, n) for n in MOLECULES], value="",
        layout=ipw.Layout(width="220px")))
    smiles = form.add("smiles", "", ipw.Text(placeholder="e.g. O=C=O, c1ccccc1",
                                             layout=ipw.Layout(width="220px")))
    mol_upload = ipw.FileUpload(accept=".xyz,.cif,.pdb,.mol,.sdf", multiple=False, description="Choose file",
                                icon="upload", layout=ipw.Layout(width="140px"))
    mol_file_label = ipw.HTML("<span style='color:#888'>xyz, cif, pdb, mol, sdf …</span>")
    mol_upload_box = ipw.HBox([mol_upload, mol_file_label], layout=ipw.Layout(align_items="center",
                                                                              grid_gap="8px"))
    form.add("mol_file", "", mol_upload_box)
    rx, ry, rz = (ipw.BoundedFloatText(0, min=-180, max=180, step=1, layout=SMALL) for _ in range(3))
    form.add("rotation", "Rotation", ipw.HBox([ipw.HTML("x"), rx, ipw.HTML("y"), ry, ipw.HTML("z"), rz]),
            "° about its own centre, applied x then y then z")

    mode = form.add("mode", "Placement", ipw.ToggleButtons(
        options=[("Free (vacuum box)", "free"), ("On a surface", "surface")], style={"button_width": "130px"}))
    bx, by, bz = (ipw.BoundedFloatText(12, min=3, max=60, step=0.5, layout=SMALL) for _ in range(3))
    form.add("box", "Box size", ipw.HBox([bx, by, bz]), "Å (x, y, z)")

    substrate_kind = form.add("substrate", "Substrate", ipw.ToggleButtons(
        options=[("Current", "current"), ("From file", "file")], style={"button_width": "112px"}))
    sub_upload = ipw.FileUpload(accept=".cif,.vasp,.xyz,.extxyz,POSCAR,CONTCAR", multiple=False,
                                description="Choose file", icon="upload", layout=ipw.Layout(width="140px"))
    sub_file_label = ipw.HTML("<span style='color:#888'>CIF, POSCAR, xyz …</span>")
    sub_upload_box = ipw.HBox([sub_upload, sub_file_label], layout=ipw.Layout(align_items="center",
                                                                              grid_gap="8px"))
    form.add("sub_file", "", sub_upload_box)
    rep_x, rep_y = (ipw.BoundedIntText(1, min=1, max=10, layout=SMALL) for _ in range(2))
    form.add("repeat", "Repeat", ipw.HBox([rep_x, ipw.HTML("×"), rep_y]),
             "the substrate, before placing the molecule")
    where = form.add("where", "Position", ipw.ToggleButtons(
        options=[("Detected site", "site"), ("Custom position", "custom")], style={"button_width": "120px"}))
    site = form.add("site", "Site", ipw.Select(rows=6, layout=ipw.Layout(width="235px")),
                    "ontop / bridge / hollow, found automatically")
    fx, fy = (ipw.BoundedFloatText(0.5, min=0, max=1, step=0.01, layout=SMALL) for _ in range(2))
    form.add("custom", "Custom x, y", ipw.HBox([ipw.HTML("x"), fx, ipw.HTML("y"), fy]),
            "fraction of the substrate cell · 0.5, 0.5 = the middle")
    anchor = form.add("anchor", "Anchor atom", ipw.Dropdown(layout=ipw.Layout(width="200px")),
                      "which atom of the molecule sits at the site")
    height = form.add("height", "Height", ipw.BoundedFloatText(2.0, min=0.3, max=10, step=0.05, layout=NUM),
                      "Å above the top layer")
    vacuum = form.add("vacuum", "Vacuum", ipw.BoundedFloatText(7.5, min=2, max=40, step=0.1, layout=NUM),
                      "Å above the molecule")

    image = ipw.Image(format="png", layout=ipw.Layout(max_width="620px"))
    mol_status = ipw.HTML()    # molecule-source errors (library/SMILES/file) - separate from `status`
    status = ipw.HTML()        # substrate/site status - so neither ever clobbers or outlives the other
    summary = ipw.HTML()
    apply = ipw.Button(description="Apply", button_style="primary")
    box = ipw.VBox([form.grid, mol_status, status, image, footer(summary, apply)])
    box.add_traits(structure=traitlets.Any(allow_none=True), external_structure=traitlets.Any(allow_none=True))
    box.title = title
    state = {"busy": False, "molecule": None, "mol_file": None, "substrate": None, "sub_file": None,
            "sites": []}

    def show_rows():
        form.show("library", kind.value == "Library")
        form.show("smiles", kind.value == "SMILES")
        form.show("mol_file", kind.value == "From file")
        free = mode.value == "free"
        form.show("box", free)
        for key in ("substrate", "sub_file", "repeat", "where", "anchor", "height", "vacuum"):
            form.show(key, not free)
        form.show("sub_file", not free and substrate_kind.value == "file")
        form.show("site", not free and where.value == "site")
        form.show("custom", not free and where.value == "custom")

    def current_molecule():
        mol_status.value = ""        # cleared on every call, not just on success, so a fixed (e.g.
                                     # completed) SMILES string doesn't leave a stale error showing
        try:
            if kind.value == "Library":
                return molecule_from_library(library.value) if library.value else None
            if kind.value == "SMILES":
                return molecule_from_smiles(smiles.value) if smiles.value.strip() else None
            return state["mol_file"]
        except Exception as err:
            mol_status.value = summary_html(error=str(err))
            return None

    def oriented_molecule():
        base = state["molecule"]
        if base is None:
            return None
        out = base
        for angle, axis in ((rx.value, "x"), (ry.value, "y"), (rz.value, "z")):
            if angle:
                out = rotate(out, angle, axis)
        return out

    def required_size(sub, mol):
        """Smallest substrate repeat (nx, ny) that keeps the molecule's footprint clear of its own
        periodic image - only ever used to word a warning, never to move the user's own setting."""
        span = mol.positions[:, :2].max(axis=0) - mol.positions[:, :2].min(axis=0)
        cell2d = sub.cell.array[:2, :2]
        nx = max(1, int(np.ceil((span[0] + FOOTPRINT_MARGIN) / np.linalg.norm(cell2d[0]))))
        ny = max(1, int(np.ceil((span[1] + FOOTPRINT_MARGIN) / np.linalg.norm(cell2d[1]))))
        return nx, ny

    def on_mol_source(_=None):
        state["molecule"] = current_molecule()
        state["busy"] = True
        mol = state["molecule"]
        anchor.options = ([(f"{i + 1}: {sym}", i) for i, sym in enumerate(mol.get_chemical_symbols())]
                          if mol is not None else [])
        if anchor.options:
            anchor.value = 0
        state["busy"] = False
        refresh()

    def on_mol_upload(change):
        nonlocal mol_upload
        if not mol_upload.value:
            return
        old_upload = mol_upload
        try:
            name, data = upload_contents(old_upload)
            atoms = read_structure(name, data)
        except Exception as err:
            mol_status.value = summary_html(error=str(err))
            return
        finally:
            mol_upload = replace_upload(old_upload, on_mol_upload)
            mol_upload_box.children = [mol_upload, mol_file_label]
        atoms.positions -= atoms.get_center_of_mass()
        state["mol_file"] = atoms
        mol_file_label.value = f"<b>{name}</b>"
        on_mol_source()

    def current_substrate():
        if substrate_kind.value == "file":
            return state["sub_file"]
        ext = box.external_structure
        if ext is None:
            return None
        try:
            if hasattr(ext, "get_ase"):       # an AiiDA StructureData node, not a plain ase.Atoms
                ext = ext.get_ase()
            return orient_layer(ext, min_vacuum=2.0)
        except Exception as err:
            status.value = summary_html(error=f"current structure ({type(ext).__name__}) can't be used "
                                        f"as a substrate: {err}")
            return None

    def on_substrate(_=None):
        state["substrate"] = current_substrate()
        state["sites"] = []
        if state["substrate"] is None:
            if substrate_kind.value == "current" and box.external_structure is None:
                status.value = ("<span style='color:#888'>No structure has been built yet in another "
                               "tab.</span>")
        else:
            try:
                state["sites"] = find_adsorption_sites(state["substrate"])
                status.value = (f"<span style='color:#2e7d32'>✔ {len(state['sites'])} site(s) found"
                                "</span>" if state["sites"] else
                                "<span style='color:#b36b00'>no adsorption sites found on this "
                                "substrate</span>")
            except Exception as err:
                status.value = summary_html(error=f"could not find adsorption sites: {err}")
        state["busy"] = True
        site.options = [(f"{k + 1}. {label}", k) for k, (_, label) in enumerate(state["sites"])]
        if site.options:
            site.value = 0
        state["busy"] = False
        refresh()

    def on_sub_upload(_=None):
        nonlocal sub_upload
        if not sub_upload.value:
            return
        old_upload = sub_upload
        try:
            name, data = upload_contents(old_upload)
            atoms = read_structure(name, data)
        except Exception as err:
            status.value = summary_html(error=str(err))
            return
        finally:
            sub_upload = replace_upload(old_upload, on_sub_upload)
            sub_upload_box.children = [sub_upload, sub_file_label]
        state["sub_file"] = atoms
        sub_file_label.value = f"<b>{name}</b>"
        on_substrate()

    def make(_=None):
        show_rows()
        if state["busy"]:
            return None
        mol = oriented_molecule()
        if mol is None:
            summary.value, image.value = "", b""
            return None
        bonds = molecule_bonds(mol)
        preview_kwargs = {}
        warnings = []
        try:
            if mode.value == "free":
                atoms = mol.copy()
                atoms.cell = [bx.value, by.value, bz.value]
                atoms.pbc = True
                atoms.positions += np.array([bx.value, by.value, bz.value]) / 2
                label = "free molecule · vacuum box"
                preview_atoms, preview_repeat = atoms, (1, 1)
                preview_kwargs = dict(bonds=bonds)
            else:
                if state["substrate"] is None:
                    summary.value, image.value = "", b""
                    return None
                sub = state["substrate"]
                cell2d = sub.cell.array[:2, :2]
                if where.value == "site":
                    if not state["sites"]:
                        summary.value, image.value = "", b""
                        return None
                    xy, site_label = state["sites"][site.value]
                else:
                    xy = fx.value * cell2d[0] + fy.value * cell2d[1]
                    site_label = f"({fx.value:.2f}, {fy.value:.2f}) of the cell"
                # `xy` is still a valid position after repeating, since repeating only adds more copies of
                # the substrate beyond the first one - the user picks how much (Repeat), this only warns
                # if that isn't enough for the molecule to clear its own periodic image
                need_x, need_y = required_size(sub, mol)
                if rep_x.value < need_x or rep_y.value < need_y:
                    warnings.append(f"molecule may reach its own periodic image on this substrate; "
                                    f"increase Repeat to at least {need_x} × {need_y}")
                if rep_x.value > 1 or rep_y.value > 1:
                    sub = sub.repeat((rep_x.value, rep_y.value, 1))
                atoms = place(sub, mol, xy, height.value, anchor=anchor.value or 0)
                z = atoms.positions[:, 2]
                atoms.cell[2, 2] = z.max() - z.min() + vacuum.value
                atoms.positions[:, 2] -= z.min() - vacuum.value / 2
                atoms.pbc = True
                label = f"{mol.get_chemical_formula()} on {site_label} · {height.value:.2f} Å above the surface"
                # the substrate slice of `atoms` (not `sub` itself), since `atoms` has just been shifted in
                # z for the vacuum above - using the unshifted substrate here would put it and the molecule
                # in two different z frames, visibly misplacing one against the other
                preview_atoms, preview_repeat = atoms[: len(sub)], (1, 1)
                layer_colors = [None] * len(sub)
                for i, layer in enumerate(atomic_layers(sub)):
                    for idx in layer:
                        layer_colors[idx] = LAYER_PALETTE[i % len(LAYER_PALETTE)]
                preview_kwargs = dict(sites=state["sites"], cell2d=cell2d,
                                      extra=atoms[len(sub):], mark=xy,
                                      layer_colors=layer_colors, extra_color="#d81b60", bonds=bonds)
        except Exception as err:
            summary.value = summary_html(error=str(err))
            image.value = b""
            return None
        summary.value = summary_html(atoms, label, warnings=warnings)
        image.value = preview_png(preview_atoms, repeat=preview_repeat, **preview_kwargs)
        return atoms

    def refresh(_=None):
        show_rows()
        make()

    def do_apply(_=None):
        atoms = make()
        if atoms is not None:
            box.structure = for_aiida(atoms)

    kind.observe(on_mol_source, "value")
    library.observe(on_mol_source, "value")
    smiles.observe(on_mol_source, "value")
    mol_upload.observe(on_mol_upload, "value")
    for w in (rx, ry, rz):
        w.observe(make, "value")
    mode.observe(refresh, "value")
    substrate_kind.observe(on_substrate, "value")
    sub_upload.observe(on_sub_upload, "value")
    box.observe(lambda _: on_substrate() if substrate_kind.value == "current" else None, "external_structure")
    where.observe(refresh, "value")
    for w in (bx, by, bz, height, vacuum, fx, fy):
        w.observe(make, "value")
    site.observe(make, "value")
    anchor.observe(make, "value")
    for w in (rep_x, rep_y):
        w.observe(make, "value")
    apply.on_click(do_apply)
    show_rows()
    on_substrate()
    return box


# ============================================================ all builders in tabs

def builder_tabs(title="Build structure"):
    """The five builders in tabs; the tab widget's `structure` follows whichever builder applied last."""
    builders = [bulk_builder(), slab_builder(), nanoribbon_builder(), heterostructure_builder(),
               lateral_builder(), molecule_builder()]
    tabs = ipw.Tab(children=builders)
    tabs.add_traits(structure=traitlets.Any(allow_none=True))
    tabs.title = title
    for i, b in enumerate(builders):
        tabs.set_title(i, b.title)
        traitlets.dlink((b, "structure"), (tabs, "structure"))
    # the molecule tab's own output must not feed back into its own "Current" substrate
    for b in builders[:-1]:
        traitlets.dlink((b, "structure"), (builders[-1], "external_structure"))
    return tabs
