from html import escape

import ipywidgets as ipw

from empasiesta_tools import pdos
from empasiesta_tools.pdos_jobs import validate_request


class PdosContinuationWidget(ipw.VBox):
    """Refresh file availability when opened and before a deliberate submission."""

    def __init__(self, identifier, render):
        self.identifier = str(identifier)
        self.render = render
        self.saved = ipw.Dropdown(description="Saved PDOS", layout={"width": "auto"})
        self.open_file = ipw.Button(description="Open saved PDOS")
        self.open_file.on_click(self._open)
        self.settings = ipw.ToggleButton(description="Specify a PDOS request")
        self.low = ipw.FloatText(description="Min (eV)", value=-6)
        self.high = ipw.FloatText(description="Max (eV)", value=4)
        self.width = ipw.FloatText(description="Width (eV)", value=0.1)
        self.points = ipw.IntText(description="Points", value=501)
        self.mesh = ipw.Text(description="k mesh")
        self.offset = ipw.Text(description="k shifts")
        self.native = ipw.Checkbox(description="Use native SIESTA if a new result is needed", indent=False)
        self.check = ipw.Button(description="Check availability")
        self.action = ipw.Button(description="Check availability first", disabled=True)
        self.status = ipw.HTML()
        self.output = ipw.Output()
        self._approved = None
        self.check.on_click(self._refresh)
        self.action.on_click(self._act)
        controls = (self.low, self.high, self.width, self.points, self.mesh, self.offset, self.native)
        for control in controls:
            control.observe(self._invalidate, names="value")
        self.request_panel = ipw.VBox([ipw.HTML("Energy window relative to E<sub>F</sub>. Width is the SIESTA Gaussian peak width."),
                          ipw.HBox([self.low, self.high]), ipw.HBox([self.width, self.points]),
                          ipw.HBox([self.mesh, self.offset]), self.native,
                          ipw.HBox([self.check, self.action])])
        super().__init__([ipw.HBox([self.saved, self.open_file]), self.settings,
                          self.request_panel, self.status, self.output])
        self.settings.observe(self._mode, names="value")
        info = pdos.inventory(self.identifier, remote=False)
        if not info["saved"]:
            info = pdos.inventory(self.identifier)
        previous = next((file.request for file in info["saved"] if file.request), {})
        self.mesh.value = " ".join(map(str, previous.get("mesh", info["mesh"])))
        self.offset.value = " ".join(map(str, previous.get("offset", info["offset"])))
        if previous:
            self.low.value, self.high.value = previous["emin"], previous["emax"]
            self.width.value, self.points.value = previous["width"], previous["points"]
        self._files = info["saved"]
        self.settings.value = not bool(self._files)
        self._mode()
        self._show(info)
        if not self.settings.value:
            self.status.value = "Open a saved result to select atoms and orbitals."

    def _mode(self, *_):
        self.request_panel.layout.display = "" if self.settings.value else "none"
        if self.settings.value:
            self._invalidate()
        elif self._files:
            self.status.value = "Open a saved result to select atoms and orbitals."

    def _request(self):
        r = dict(emin=self.low.value, emax=self.high.value, points=self.points.value, width=self.width.value,
                 mesh=[int(x) for x in self.mesh.value.split()], offset=[float(x) for x in self.offset.value.split()])
        error = validate_request(r)
        if error:
            raise ValueError(error)
        return r

    def _invalidate(self, *_):
        self._approved = None
        self.action.disabled = True
        self.action.description = "Check availability first"
        self.status.value = "Settings changed. Check the available files again."

    def _show(self, info):
        self._files = info["saved"]
        options = []
        for i, file in enumerate(self._files):
            r = file.request
            settings = (f'{r["emin"]:g}…{r["emax"]:g} eV, w={r["width"]:g}, '
                        f'{r["points"]} points, k={r["mesh"]}, shifts={r["offset"]}') if r else "original settings"
            options.append((f"{file.process_pk} · {file.location} · {settings}", i))
        self.saved.options = options
        if options and self.saved.value is None:
            self.saved.index = 0
        self.open_file.disabled = not options
        route, data = pdos.verified_plan(info, self._request(), native=self.native.value)
        self._approved = route
        labels = {"open": "Open matching PDOS", "hsx": "Compute from HSX", "scf-dm": "Run SCF with DM",
                  "scf": "Run new SCF", "pending": "Already submitted", "unavailable": "Check availability"}
        messages = {
            "open": "A saved PDOS covers this request.",
            "pending": f"An existing process covers this request. Process {data}. Refresh to see the result.",
            "hsx": f"Use the saved Hamiltonian ({info['hsx']}) on {info['computer']}. No SCF is needed.",
            "scf-dm": "A new single-point SCF is required. The source DM is present and will be validated.",
            "scf": "A new single-point SCF is required at the final geometry, starting without a saved DM.",
            "unavailable": f"Cannot verify the work directory: {data}",
        }
        note = messages[route]
        if route == "scf" and data:
            note += " " + data
        if route.startswith("scf") and info["spinor"]:
            note += " Spinor projections use native SIESTA."
        if route == "pending" and data in info["paused"]:
            note = f"The existing calculation is paused. Inspect it with verdi process report {data}."
        if info["failed"]:
            pk, reason = info["failed"][-1]
            note += f" Previous continuation {pk}: {reason}. See verdi process report {pk}."
        self.status.value = escape(f"Source CalcJob {info['job']} · {note}")
        self.action.description = labels[route]
        self.action.disabled = route in ("pending", "unavailable")

    def _refresh(self, *_):
        self._invalidate()
        try:
            self._show(pdos.inventory(self.identifier))
        except Exception as exc:
            self._invalidate()
            self.status.value = escape(str(exc))

    def _display(self, item):
        with self.output:
            self.output.clear_output(wait=True)
            self.render(item)

    def _open(self, *_):
        try:
            self._display(self._files[self.saved.value])
        except Exception as exc:
            self.status.value = escape(f"Cannot open this file. Check availability again. {exc}")

    def _act(self, *_):
        if self.action.disabled or not self.settings.value:
            return
        self.action.disabled = True
        try:
            outcome, value = pdos.launch(self.identifier, self._request(), self._approved, self.native.value)
            if outcome == "open":
                self._display(value)
                self.action.disabled = False
            else:
                self.status.value = escape(f"PDOS process {value}. Refresh to see its state and saved result.")
        except Exception as exc:
            self._invalidate()
            self.status.value = escape(str(exc))
