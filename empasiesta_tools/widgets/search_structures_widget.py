import ipywidgets as ipw
from aiida.common import LinkType
from aiida.orm import CalcJobNode, WorkChainNode, QueryBuilder
from datetime import datetime, timedelta
from html import escape
from IPython.display import display
from empasiesta_tools import utils
from empasiesta_tools.neb import NEB_TYPES, PREPARED_NEB


VIEWERS = {
    "SIESTA_calc": "view_calc.ipynb",
}


class SearchStructuresWidget(ipw.VBox):
    """
    A widget for searching SIESTA_calc workchains in a date range
    and displaying them in an interactive HTML table.
    """

    def __init__(self):
        # ----------------------------------------------
        # Default dates: today and 7 days ago
        # ----------------------------------------------
        today = datetime.today().date()
        one_week_ago = today - timedelta(days=7)

        self.start_date = ipw.DatePicker(
            description="Start date",
            value=one_week_ago
        )

        self.end_date = ipw.DatePicker(
            description="End date",
            value=today
        )

        self.run_button = ipw.Button(
            description="Search",
            button_style="success"
        )

        self.output_area = ipw.Output()

        # connect callback
        self.run_button.on_click(self._on_search_clicked)

        # layout
        super().__init__([
            self.start_date,
            self.end_date,
            self.run_button,
            self.output_area
        ])

    # ------------------------------------------------------------------
    # Query method
    # ------------------------------------------------------------------
    def _find_siesta_workchains(self, start, end):
        filters = {
            "or": [{"label": "SIESTA_calc"}, {"process_type": {"in": list(NEB_TYPES)}}],
            "ctime": {
                "and": [
                    {"<=": end},
                    {">=": start}
                ]
            }
        }

        qb = QueryBuilder()
        qb.append(WorkChainNode, filters=filters, project=["*"])
        qb.order_by({WorkChainNode: {"ctime": "desc"}})
        workchains = [wc[0] for wc in qb.all()]

        # Filter out obsolete nodes
        clean_wcs = [
            wc for wc in workchains
            if not wc.base.extras.get("obsolete", False)
            and not (wc.process_type in NEB_TYPES and getattr(wc.caller, "process_type", None) == PREPARED_NEB)
        ]

        return clean_wcs

    @staticmethod
    def _status_lines(wc):
        state = "paused" if wc.paused else wc.process_state.value
        if wc.is_finished:
            state = "finished OK" if wc.is_finished_ok else f"failed (exit {wc.exit_status})"
        links = wc.base.links.get_outgoing(link_type=LinkType.CALL_CALC).all()
        attempts = sorted((link.node for link in links if isinstance(link.node, CalcJobNode)), key=lambda node: (node.ctime, node.pk))
        lines = [f"{state} · {len(attempts)} calculation attempts"]
        restarts = [link.node for link in links if "_walltime_" in link.link_label]
        if restarts:
            last_restart = max(restarts, key=lambda node: node.pk)
            geometry_source = last_restart.inputs.structure.creator
            donor = last_restart.inputs.parent_calc_folder.creator if "parent_calc_folder" in last_restart.inputs else None
            if geometry_source:
                dm = f"DM from CalcJob {donor.pk}" if donor else "fresh SCF"
                lines.append(f"Last walltime restart: XV from CalcJob {geometry_source.pk}, {dm}")
        if not wc.is_finished_ok and attempts:
            last = attempts[-1]
            cause = last.exit_message or last.process_state.value
            if last.paused:
                cause = last.process_status or "paused"
            lines.append(f"Last CalcJob {last.pk}: {escape(cause)}")
            if last.is_failed and "retrieved" in last.outputs:
                files = last.outputs.retrieved.base.repository
                if "MESSAGES" in files.list_object_names():
                    with files.open("MESSAGES", mode="rb") as handle:
                        handle.seek(0, 2)
                        handle.seek(max(0, handle.tell() - 8192))
                        messages = handle.read().decode(errors="replace").splitlines()
                    fatal = next((line for line in reversed(messages) if line.lstrip().startswith("FATAL:")), None)
                    if fatal:
                        lines.append(escape(fatal))
            if last.paused:
                lines.append(f"Inspect the paused calculation: <code>verdi process report {last.pk}</code>")
            checkpoint = next((job.outputs.checkpoint_structure for job in reversed(attempts)
                               if "checkpoint_structure" in job.outputs), None)
            if checkpoint:
                lines.append(f'Last XV geometry: <a href="./export_structure.ipynb?uuid={checkpoint.uuid}">'
                             f'StructureData {checkpoint.pk}</a>')
        if wc.paused:
            lines.append(escape(wc.process_status or "Paused for inspection"))
            lines.append(f"Inspect the cause and restart instructions: <code>verdi process report {wc.pk}</code>")
        elif wc.is_failed or wc.is_excepted or wc.is_killed:
            lines.append(f"<code>verdi process report {wc.pk}</code>")
        return lines


    # ------------------------------------------------------------------
    # Thumbnail and table builder
    # ------------------------------------------------------------------
    def _build_workchain_table(self, workchains):
        html = """
        <table style="border-collapse: collapse; width: 100%;">
          <tr style="background-color: #e0e0e0;">
            <th style="border: 1px solid #aaa; padding: 6px;">Creation Time</th>
            <th style="border: 1px solid #aaa; padding: 6px;">Info</th>
            <th style="border: 1px solid #aaa; padding: 6px;">Input Structure</th>
          </tr>
        """

        for wc in workchains:

            # ---------------------- Column 1 ----------------------
            ctime_str = wc.ctime.strftime("%Y-%m-%d")

            # ---------------------- Column 2 ----------------------
            description = f"PK: {wc.pk} {escape(wc.description)}"
            wc_label = wc.label
            wc_pk = wc.pk

            if wc.process_type in NEB_TYPES:
                link = f'<a target="_blank" href="./view_neb.ipynb?uuid={wc.uuid}">SIESTA NEB {wc.pk}</a>'
                if wc.process_type == PREPARED_NEB:
                    count = 1 + (len(wc.inputs.anchors) - 1) * (1 + wc.inputs.intermediates.value)
                    children = [child for child in wc.called if isinstance(child, WorkChainNode)]
                    status = "<br>".join(
                        f"{escape(child.description or child.label)} · {child.pk} · "
                        + ("paused" if child.paused else child.process_state.value)
                        for child in children
                    )
                    status = escape(wc.exit_message or wc.process_state.value) + "<br>" + status
                else:
                    count = wc.inputs.starting_path.numsteps
                    status = "<br>".join(self._status_lines(wc))
                html += (f"<tr><td>{ctime_str}</td><td>{link}<br>{escape(wc.description)}<br>{status}</td>"
                         f"<td>{count} images</td></tr>")
                continue

            # clickable description
            viewer = VIEWERS.get(wc_label, None)
            if viewer and wc.is_finished_ok:
                desc_html = (
                    f'<a target="_blank" href="./{viewer}?pk={wc_pk}">'
                    f'{description}</a>'
                )
            else:
                desc_html = description

            info_lines = [desc_html, *self._status_lines(wc)]

            if wc.is_finished_ok and wc_label in VIEWERS:
                for action, title in (("pdos", "Continue with PDOS"), ("bands", "Fat bands"), ("stm", "STM")):
                    info_lines.append(f'<a target="_blank" href="./view_calc.ipynb?uuid={wc.uuid}&amp;analysis={action}">'
                                      f'{title}</a>')

            # FreeE
            try:
                free_e = wc.outputs.output_parameters.get_dict().get("FreeE")
                if free_e is not None:
                    info_lines.append(f"{free_e} eV")
            except Exception:
                pass

            # clickable output structure PK
            if "output_structure" in wc.outputs:
                out_struct = wc.outputs.output_structure
                out_pk = out_struct.pk
                out_html = (
                    f'<a target="_blank" href="./export_structure.ipynb?uuid={out_pk}">'
                    f'Equilibrium geometry PK: {out_pk}</a>'
                )
                info_lines.append(out_html)

            info_html = "<br>".join(info_lines)

            # ---------------------- Column 3 ----------------------
            structure = wc.inputs.structure
            struct_uuid = structure.uuid

            # retrieve or generate thumbnail
            thumb_b64 = structure.base.extras.get("thumbnail", None)
            if not isinstance(thumb_b64, str):
                thumb_b64 = utils.ase_to_thumbnail(structure.get_ase())
                structure.base.extras.set("thumbnail", thumb_b64)


            # clickable thumbnail
            image_html = (
                f'<a target="_blank" href="./export_structure.ipynb?uuid={struct_uuid}">'
                f'<img src="data:image/png;base64,{escape(thumb_b64, quote=True)}" '
                f'style="max-height: 80px; cursor: pointer;" '
                f'title="Input structure PK: {structure.pk}"></a>'
            )

            # ---------------------- Row ----------------------
            html += f"""
            <tr>
              <td style="border: 1px solid #aaa; padding: 6px;">{ctime_str}</td>
              <td style="border: 1px solid #aaa; padding: 6px;">{info_html}</td>
              <td style="border: 1px solid #aaa; padding: 6px;">{image_html}</td>
            </tr>
            """

        html += "</table>"
        return ipw.HTML(value=html)

    # ------------------------------------------------------------------
    # Button callback
    # ------------------------------------------------------------------
    def _on_search_clicked(self, b):
        self.output_area.clear_output()

        start = datetime.combine(self.start_date.value, datetime.min.time())
        end = datetime.combine(self.end_date.value, datetime.max.time())

        with self.output_area:
            print(f"Querying from {start} to {end} …")
            wcs = self._find_siesta_workchains(start, end)
            print(f"Found {len(wcs)} workchains:")

            table = self._build_workchain_table(wcs)
            display(table)
