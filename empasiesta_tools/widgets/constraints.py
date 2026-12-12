"""SIESTA relaxation constraints for atoms selected in the structure viewer."""

import ipywidgets as ipw


def _atom_ranges(indices):
    """Convert zero-based site indices to consecutive, one-based FDF ranges."""
    ranges = []
    for index in sorted(indices):
        number = index + 1
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], number)
        else:
            ranges.append((number, number))
    return ranges


class ConstraintsWidget(ipw.VBox):
    """Manage fixed atoms separately from the viewer's transient selection."""

    def __init__(self, structure_manager):
        self._viewer = structure_manager.viewer
        self._fixed = set()
        self.needs_selection = False
        self.status = ipw.HTML()
        self.fix_button = ipw.Button(description="Fix selected atoms")
        self.release_button = ipw.Button(description="Release selected atoms")
        self.clear_button = ipw.Button(description="Use no constraints")
        for button in (self.fix_button, self.release_button, self.clear_button):
            button.layout.width = "auto"
        super().__init__(
            [
                ipw.HTML(
                    "<b>Constraints</b> · Select atoms in the viewer to fix them during relaxation."
                ),
                ipw.HBox([self.fix_button, self.release_button, self.clear_button]),
                self.status,
            ]
        )
        self.fix_button.on_click(self._fix)
        self.release_button.on_click(self._release)
        self.clear_button.on_click(self._clear)
        self._viewer.observe(self._refresh, names="selection")
        structure_manager.observe(
            self._structure_changed, names=["input_structure", "structure"]
        )
        self._refresh()

    def _structure_changed(self, _):
        if self._fixed:
            self._fixed.clear()
            self.needs_selection = True
            self._viewer.displayed_selection = []
        self._refresh()

    def _fix(self, _):
        self._fixed.update(self._viewer.selection)
        self.needs_selection = False
        self._refresh()

    def _release(self, _):
        self._fixed.difference_update(self._viewer.selection)
        self._refresh()

    def _clear(self, _):
        self._fixed.clear()
        self.needs_selection = False
        self._refresh()

    def _refresh(self, _=None):
        selection = set(self._viewer.selection)
        self.fix_button.disabled = not selection.difference(self._fixed)
        self.release_button.disabled = not selection.intersection(self._fixed)
        self.clear_button.disabled = not (self._fixed or self.needs_selection)
        if self.needs_selection:
            self.status.value = (
                "Structure changed. Select the atoms to fix again, or choose "
                "“Use no constraints”."
            )
        elif self._fixed:
            atoms = ", ".join(
                str(a) if a == b else f"{a}–{b}" for a, b in _atom_ranges(self._fixed)
            )
            self.status.value = f"Fixed atoms (1-based): {atoms}"
        else:
            self.status.value = "No atoms fixed."

    @property
    def fixed_indices(self):
        return tuple(sorted(self._fixed))

    def fdf_parameters(self):
        """Return the fixed-atom block for the current relaxation."""
        if self.needs_selection:
            raise ValueError(self.status.value)
        if not self._fixed:
            return {}
        lines = [
            f"atom {a}" if a == b else f"atom [{a} -- {b}]"
            for a, b in _atom_ranges(self._fixed)
        ]
        block = "\n".join(["", *lines, "%endblock Geometry-Constraints"])
        return {"%block Geometry-Constraints": block}
