"""Deferred analysis controls for the selected SIESTA calculation."""

from html import escape

from aiida import orm
import ipywidgets as ipw
import numpy as np
import plotly.graph_objects as go

from .. import continuation as analysis
from .. import pdos


def plot_bands(stream, labels):
    with np.load(stream, allow_pickle=False) as data:
        energy, weights, distance, vertices, sites, shells, kinds = (
            data[k]
            for k in (
                "energies",
                "weights",
                "distance",
                "vertices",
                "site",
                "shell",
                "kind",
            )
        )
    site = ipw.Dropdown(
        description="Site",
        options=[("All", 0)]
        + [
            (f"{i} · {kinds[np.where(sites == i)[0][0]]}", int(i))
            for i in np.unique(sites)
        ],
    )
    shell = ipw.Dropdown(description="Orbital", options=["All", *dict.fromkeys(shells)])
    graph = go.FigureWidget()

    def draw(_=None):
        mask = (sites == site.value) if site.value else np.ones(sites.shape, bool)
        if shell.value != "All":
            mask &= shells == shell.value
        selected = weights[..., mask].sum(axis=-1)
        with graph.batch_update():
            graph.data = []
            for spin, values in enumerate(energy):
                channel = ("↑", "↓")[spin] if len(energy) == 2 else "bands"
                color = ("#24598e", "#c65f25")[spin]
                for band in range(values.shape[1]):
                    w = selected[spin, :, band]
                    graph.add_scatter(
                        x=distance,
                        y=values[:, band],
                        mode="lines+markers",
                        name=channel,
                        legendgroup=channel,
                        showlegend=band == 0,
                        line=dict(color=color, width=1),
                        customdata=w,
                        marker=dict(
                            color=color,
                            size=12 * np.sqrt(abs(w)),
                            symbol=np.where(w < 0, "circle-open", "circle"),
                        ),
                        hovertemplate="E − EF: %{y:.4f} eV<br>Mulliken weight: %{customdata:.5f}<extra></extra>",
                    )
            graph.update_xaxes(
                title="k path (Å⁻¹)", tickvals=distance[vertices], ticktext=labels
            )
            graph.update_yaxes(title="E − EF (eV)")
            graph.update_layout(height=470)

    site.observe(draw, names="value")
    shell.observe(draw, names="value")
    draw()
    return ipw.VBox(
        [
            ipw.HBox([site, shell]),
            graph,
            ipw.HTML(
                "Marker area shows the absolute Mulliken weight. Open circles indicate negative weights."
            ),
        ]
    )


class AnalysisWidget(ipw.VBox):
    def __init__(self, identifier, kind, render_stm=None):
        self.identifier = str(identifier)
        self.kind = kind
        self.render_stm = render_stm
        self.approved = None
        self.path = ipw.Textarea(
            description="Vertices",
            value="Γ 0 0 0\nA 0.5 0 0",
            layout={"width": "350px", "height": "95px"},
        )
        self.steps = ipw.IntText(
            description="Intervals/segment",
            value=12,
            style={"description_width": "initial"},
        )
        self.first = ipw.IntText(description="First band", value=1)
        self.last = ipw.IntText(description="Last (0 = all)", value=0)
        self.low = ipw.FloatText(description="From (eV)", value=-1)
        self.high = ipw.FloatText(description="To (eV)", value=0)
        self.check = ipw.Button(
            description="Check availability", layout={"width": "auto"}
        )
        self.action = ipw.Button(
            description="Check first", disabled=True, layout={"width": "auto"}
        )
        self.status = ipw.HTML()
        self.output = ipw.Output()
        if kind == "bands":
            fields = [
                ipw.HTML(
                    "One vertex per line: label and three fractional reciprocal coordinates."
                ),
                self.path,
                self.steps,
                ipw.HBox([self.first, self.last]),
            ]
        else:
            fields = [
                ipw.HTML("Integrated LDOS window relative to the Fermi energy."),
                ipw.HBox([self.low, self.high]),
            ]
        job = pdos.final_calculation(identifier)
        self.requests = []
        if kind == "stm" and (window := analysis.ldos_window(job)):
            self.requests.append({"kind": "stm", "low": window[0], "high": window[1]})
        for link in job.outputs.retrieved.base.links.get_outgoing(
            link_label_filter="analysis_origin"
        ).all():
            if link.node.is_finished_ok and "analysis_request" in link.node.inputs:
                r = link.node.inputs.analysis_request.get_dict()
                if r.get("kind") == kind and r not in self.requests:
                    self.requests.append(r)
        self.previous = ipw.Dropdown(
            description="Request",
            options=[("Custom", -1)]
            + [
                (
                    f"{r['low']:.3g}…{r['high']:.3g} eV"
                    if kind == "stm"
                    else f"{len(r['vertices'])} vertices · {r['intervals']} intervals · bands {r['first']}–{r['last'] or 'last'} · #{i + 1}",
                    i,
                )
                for i, r in enumerate(self.requests)
            ],
        )
        super().__init__(
            [
                *([self.previous] if self.requests else []),
                *fields,
                ipw.HBox([self.check, self.action]),
                self.status,
                self.output,
            ]
        )
        for item in (self.path, self.steps, self.first, self.last, self.low, self.high):
            item.observe(self.invalidate, names="value")
        self.check.on_click(self.refresh)
        self.action.on_click(self.act)
        self.previous.observe(self.restore, names="value")
        if self.requests:
            self.previous.value = 0

    def restore(self, change):
        if change["new"] < 0:
            return
        r = self.requests[change["new"]]
        if self.kind == "stm":
            self.low.value, self.high.value = r["low"], r["high"]
        else:
            self.path.value = "\n".join(
                f"K{i + 1} " + " ".join(map(str, v))
                for i, v in enumerate(r["vertices"])
            )
            self.steps.value, self.first.value, self.last.value = (
                r["intervals"],
                r["first"],
                r["last"],
            )

    def request(self):
        if self.kind == "stm":
            return {"kind": "stm", "low": self.low.value, "high": self.high.value}
        rows = [line.split() for line in self.path.value.splitlines() if line.strip()]
        if any(len(row) != 4 for row in rows):
            raise ValueError(
                "Each vertex needs a label and three fractional coordinates."
            )
        return dict(
            kind="bands",
            vertices=[[float(x) for x in line[1:]] for line in rows],
            intervals=self.steps.value,
            first=self.first.value,
            last=self.last.value,
        )

    def invalidate(self, _=None):
        self.approved = None
        self.action.disabled = True
        self.status.value = "Check the current request."
        self.output.clear_output()

    def refresh(self, _=None):
        self.invalidate()
        try:
            self.approved = analysis.plan(self.identifier, self.request())
            self.status.value = escape(self.approved.message)
            self.action.description = {
                "open": "Open saved result",
                "project": "Compute fat bands from HSX",
                "scf-dm": "Run single-point SCF with DM",
                "scf": "Run new single-point SCF",
            }.get(self.approved.route, "Check again")
            self.action.disabled = self.approved.route not in (
                "open",
                "project",
                "scf-dm",
                "scf",
            )
        except Exception as exc:
            self.status.value = escape(str(exc))

    def act(self, _=None):
        if self.action.disabled:
            return
        self.action.disabled = True
        try:
            r = self.request()
            choice = analysis.launch(self.identifier, r, self.approved)
            self.status.value = escape(choice.message)
            if choice.route == "open":
                from IPython.display import display

                with self.output:
                    self.output.clear_output(wait=True)
                    with analysis.open_result(choice, self.kind == "bands") as stream:
                        if self.kind == "bands":
                            labels = [
                                line.split()[0]
                                for line in self.path.value.splitlines()
                                if line.strip()
                            ]
                            display(plot_bands(stream, labels))
                        else:
                            job = pdos.final_calculation(self.identifier)
                            self.render_stm(
                                stream.read(), pdos.final_geometry(job).get_ase(), r
                            )
                self.action.disabled = False
        except Exception as exc:
            self.invalidate()
            self.status.value = escape(str(exc))
