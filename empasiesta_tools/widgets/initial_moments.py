"""Collinear SIESTA starting moments for sites selected in the unit cell."""

from collections import defaultdict
from math import isfinite

import ipywidgets as ipw
from aiidalab_widgets_base.utils import list_to_string_range


class InitialMomentsWidget(ipw.VBox):
    def __init__(self, structure_manager, spin_checkbox):
        self._viewer = structure_manager.viewer
        self._spin = spin_checkbox
        self._moments = {}
        self.needs_selection = False
        self.moment = ipw.FloatText(
            description="Moment (μB)", value=1.0, layout={"width": "200px"}
        )
        self.assign_button = ipw.Button(description="Assign to selection")
        self.remove_button = ipw.Button(description="Remove from selection")
        self.default_button = ipw.Button(description="Use SIESTA defaults")
        for button in (self.assign_button, self.remove_button, self.default_button):
            button.layout.width = "auto"
        self.selection = ipw.Label()
        self.status = ipw.HTML()
        super().__init__([
            ipw.HTML("<b>Initial magnetic moments</b> · Select atoms in the structure viewer."),
            self.selection,
            ipw.Box([self.moment, self.assign_button, self.remove_button, self.default_button],
                    layout={"display": "flex", "flex_flow": "row wrap"}),
            self.status,
        ])
        self.assign_button.on_click(self._assign)
        self.remove_button.on_click(self._remove)
        self.default_button.on_click(self._reset)
        self.moment.observe(self._refresh, names="value")
        self._viewer.observe(self._refresh, names="selection")
        self._spin.observe(self._refresh, names="value")
        structure_manager.observe(self._structure_changed, names=["input_structure", "structure"])
        self._refresh()

    def _structure_changed(self, _):
        if self._moments:
            self._moments.clear()
            self.needs_selection = True
            self._viewer.displayed_selection = []
        self._refresh()

    def _assign(self, _):
        if self.assign_button.disabled:
            return
        self._moments.update(dict.fromkeys(self._viewer.selection, self.moment.value))
        self.needs_selection = False
        self._refresh()

    def _remove(self, _):
        for site in self._viewer.selection:
            self._moments.pop(site, None)
        self._refresh()

    def _reset(self, _):
        self._moments.clear()
        self.needs_selection = False
        self._refresh()

    def _refresh(self, _=None):
        self.layout.display = "" if self._spin.value else "none"
        selected = set(self._viewer.selection)
        self.selection.value = f"Selected sites (1-based): {list_to_string_range(selected) or 'none'}"
        self.assign_button.disabled = not selected or not isfinite(self.moment.value)
        self.remove_button.disabled = not selected.intersection(self._moments)
        self.default_button.disabled = not (self._moments or self.needs_selection)
        if self.needs_selection:
            self.status.value = "Structure changed. Assign moments again or choose “Use SIESTA defaults”."
        elif self._moments:
            groups = defaultdict(list)
            for site, moment in sorted(self._moments.items()):
                groups[moment].append(site)
            self.status.value = "<br>".join(
                f"Sites {list_to_string_range(sites)}: {moment:+} μB"
                for moment, sites in groups.items()
            ) + "<br>Other sites start at 0 μB."
        else:
            self.status.value = "SIESTA will use its default spin initialization."

    def fdf_parameters(self):
        if not self._spin.value:
            return {}
        if self.needs_selection:
            raise ValueError(self.status.value)
        if not self._moments:
            return {}
        lines = [f"{site + 1} {moment}" for site, moment in sorted(self._moments.items())]
        # AiiDA attribute keys cannot contain dots. SIESTA accepts DMInitSpin.
        return {"%block DMInitSpin": "\n".join(["", *lines, "%endblock DMInitSpin"])}
