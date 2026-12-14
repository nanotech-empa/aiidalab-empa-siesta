# SIESTA in AiiDAlab

Use the SIESTA app returned by `list_apps`. Choose **New calculation** for fixed-geometry SCF or relaxation and **NEB** for a native SIESTA/FLOS path. Calculation History opens existing results and electronic continuations. The embedded panel shares conversations and per-user skills with the standalone assistant.

| Task | Workflow for `open_app` | Native controls |
| --- | --- | --- |
| New single point or relaxation | `workbench` | Choose structure, protocol, relax mode, spin, SIESTA code and resources. Preview the FDF. |
| New path | `neb` | Use the [SIESTA/FLOS controls](neb.md) on the NEB form. Select the endpoints and use **Show** on the initial replica before assigning constraints or moments. |
| Existing calculation | `history`, `results` or `neb_results` | Pass the source WorkChain UUID. Follow **Open selected SIESTA result** in History. |
| PDOS, fat bands or STM after relaxation | `pdos`, `bands` or `stm` | Pass the successful electronic WorkChain UUID. Open the selected result and use **Check availability** for the requested observable. |

With no matching source, use **Search** in History. Use the displayed result UUID for questions about the current viewer. A source chosen in a different chat turn may refer to another process. Use `inspect_process` for current state. The NEB viewer supplies its displayed checkpoint and termination criterion through `app_get_state`.

Read the visible form with `app_get_state`. Apply requested draft changes through `app_update_draft` using its current revision. Changing a protocol can reset the resources. For a NEB draft, fill the endpoint PKs from the current AiiDA profile and use the declared insert controls for an explicit intermediate. Use the initial replica’s Show control before assigning site-specific settings. Select atoms by their one-based unit-cell indices, then apply the relevant constraint or initial-moment action. The workbench provides **Preview input** and **Submit**. The path editor provides **Submit SIESTA NEB**. The analysis viewer checks archived data, prior continuations and the source work directory. A matching existing result opens directly.

For detailed operation the catalog offers `siesta-workbench`, `siesta-analysis` and `siesta-neb`. For NEB results report both directional sampled barriers, the maximum internal-image force and whether native forces converged or the workflow accepted a stable barrier at walltime.
