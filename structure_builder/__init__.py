"""Structure builders for the notebook: bulk crystals, surface slabs, nanoribbons, vertical and lateral
2D heterostructures, and molecules (library/SMILES/file, free or placed on a surface's adsorption sites).

In the notebook:

    from structure_builder import builder_tabs          # all six builders in tabs
    from structure_builder import slab_builder, ...     # or one at a time

Science (no widgets), usable from scripts:

    from structure_builder.sheets2d import make_sheet, SHEETS
    from structure_builder.ribbons import RibbonCutter
    from structure_builder.slabs import SlabCutter
    from structure_builder.heterostructures import find_matches, build_heterostructure
    from structure_builder.molecules import find_adsorption_sites, molecule_from_library
"""
from .ui import (builder_tabs, bulk_builder, heterostructure_builder, lateral_builder, molecule_builder,
                 nanoribbon_builder, slab_builder)

__all__ = ["builder_tabs", "bulk_builder", "slab_builder", "nanoribbon_builder", "heterostructure_builder",
          "lateral_builder", "molecule_builder"]
