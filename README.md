# aiidalab-empa-siesta
AiiDAlab app to run simulations with siesta

## Modern development line

Masoumeh Alihosseini developed the SIESTA calculation workbench and results views
ported here. The workbench includes structure builders, fixed-atom constraints,
pseudopotential selection and an FDF input preview. The history view opens the
outputs of a selected calculation, including bands, DOS, PDOS, charges and STM
when the corresponding files are available.

This line continues the existing `newfeatures` application with Python 3.12,
AiiDA 2.9.4 or newer in the 2.x series, AiiDAlab 26.9 or newer and ipywidgets 8.
Its compatibility tests use widgets-base 3.0.1. The notebook entry points use
packaged protocols/examples and the Code registrations selected in EMPA Setup.
Each submission has its own in-memory protocol registry; it does not overwrite
files in the installed app. Result callbacks retain UUIDs and reload AiiDA data
when needed.

The maintained plugin is the
[EMPA compatibility fork](https://github.com/nanotech-empa/aiida_siesta_plugin),
with the original Python modules, entry points, author credits and licence.
The app requirement pins its immutable development source. The original plugin
releases and existing scientific provenance remain separate.

The preview pins a plugin revision that preserves the spherical orbital and
cutoff from the SIESTA ION file. Its regression tests compare radial samples,
quantum labels, cutoffs and occupations for 98 orbitals.

For the SIESTA executable, select this app and Localhost in EMPA Setup. The
[native catalog and Spack guide](https://github.com/nanotech-empa/aiidalab-alps-files/blob/feature/siesta-runtimes/docs/siesta-installation.md)
describe ARM64/Intel installation, checked shared MPI providers and Sasha's Tigu
recipe. Cluster registration awaits its confirmed shared prefix and module.

The compatibility tests cover notebook initialization, the real submission
builder, result loading and UUID-based callbacks. The inherited FIRE/BROYDEN
choices, automatic XC selection and STM algorithms need their own scientific
review; these tests do not qualify those options for production.

### Interrupted geometry optimizations

The workbench allows five automatic walltime resubmissions. Each uses the
latest complete XV geometry and repeats the SCF from a compatible DM if
available. If the latest DM is missing, the workflow can use an earlier
attempt's DM from the same optimization. Otherwise it starts a fresh SCF.
History shows the calculation that supplied each file.

After the sixth walltime the workflow pauses. Each explicit play permits one
further attempt. An unhandled failure pauses on its first occurrence. Open
History for the cause, calculation identifiers and the report command.
If the XV is missing or incomplete, start a new workflow with a selected
structure. For an error requiring different inputs, correct them in a new
submission.

### Continue with PDOS

Open **History → Continue with PDOS** on a successful calculation. The app
uses the CalcJob that produced the final electronic results. Open a saved
PDOS to select atoms and orbitals. This also works for files stored only in
the work directory. Archived results open even when the computer is offline.

Use **Specify a PDOS request** to change the energy grid (eV relative to the
Fermi level), Gaussian peak width or k-point sampling. **Check availability**
checks for a covering result and for work already in progress. With a saved
HSX, **Compute from HSX** runs an orbital projection on the source computer.
This path supports unpolarized and collinear spin. It verifies the final
cell, positions and species and records the sisl version and HSX SHA-256 in
the resulting PDOS. On a remote computer the batch environment needs Python 3
with NumPy and sisl. The localhost reference uses sisl 0.20.

When a single-point SCF is necessary, the button states whether it will
reuse a validated DM. Review the proposed action before submitting. Refresh
to open the result or see its process identifier. Continuations link to
the original CalcJob's retrieved folder and record the requested sampling.

### Fat bands and STM from history

**Calculation History → Fat bands** accepts a path in fractional reciprocal
coordinates and a band range. A matching archived projection opens directly.
An unfolded HSX can serve multiple paths. A Γ-folded Hamiltonian requires one
fixed-geometry SCF to archive an unfolded HSX for later use. The plot displays
signed orbital Mulliken weights, selectable by site and angular momentum, for
unpolarized or collinear calculations.

**Calculation History → STM** accepts an integrated LDOS window in eV relative
to the Fermi energy. A matching LDOS opens from the archive or work directory.
For a new window, review the proposed single-point SCF and its DM availability.
The map viewer supports scalar and collinear LDOS on a slab parallel to xy.

### Native SIESTA nudged elastic band

Choose **NEB** on the SIESTA home page to open the path editor directly.
**New calculation** opens the single-point and relaxation form.
In the NEB form, the Empa Surfaces replica editor selects and interpolates
structures. Keep atom order, kinds, cell and periodic
boundaries consistent across the path. Cartesian interpolation uses the supplied
coordinates directly. Use zero interpolated images to submit an explicit path.
Click **Show** on the initial endpoint to open the viewer before assigning
common electronic settings, spin and fixed atoms. The native Lua driver runs to the selected
force tolerance within the walltime requested in the resource settings.

By default the supplied endpoints stay fixed. Select **Relax both endpoints
with SIESTA before NEB** to run two fixed-cell CG relaxations in sequence
with the NEB electronic settings, constraints and force tolerance. Each
relaxation uses the selected resources and walltime restart budget. The
app checks both output geometries and the forces on mobile atoms, then
interpolates between the relaxed endpoints and any supplied intermediate
structures. Only then does the fixed-end NEB start. The results page
lists the original and relaxed structure PKs. If a child pauses, inspect
that child's report before resuming it.

Use **Path optimization → NEB optimizer** to choose one FLOS optimizer
per moving image. **CG** is the default, with a Polak–Ribière update,
Powell restart and an L-BFGS line search. **L-BFGS** runs on its own with
an initial inverse Hessian scale of 1/50. **FIRE** uses the global direction
and displacement correction with an initial time step of 1 fs from the
[FLOS NEB example](https://github.com/siesta-project/flos/blob/756672a6d3437d65cfc094e24e28f390fe50e315/examples/neb_simple.lua#L59-L67).
The selected optimizer travels with the stored Lua script on every attempt.

**FIRE can hold atom 1 in place.** For each image, [FLOS 0.2.2](https://github.com/siesta-project/flos/blob/756672a6d3437d65cfc094e24e28f390fe50e315/flos/optima/fire.lua#L229-L254)
checks convergence first. If every atom has a nonzero NEB force, FIRE
then zeros the force on atom 1 for the step. Check that this behavior
is appropriate for the first site in your atom ordering.

**NEB steps before climbing** sets the number of ordinary NEB iterations in
FLOS. The default is 5. Iteration 6 can then use a climbing image. Set 0 to
start immediately. FLOS selects qualifying local maxima of the energy profile.
The global iteration counter continues across walltime restarts. New runs
cannot finish on force convergence during warm-up. If the forces converge
without a qualifying maximum, inspect the paused workflow and the energy
profile before deciding how to continue.

The calculation computer needs a Lua-enabled SIESTA and FLOS, including its
middleclass submodule. The tested localhost installation uses the following
command, run once in the notebook terminal.

```bash
git clone --branch v0.2.2 --recurse-submodules https://github.com/siesta-project/flos.git ~/opt/flos-0.2.2
```

For another computer, use **FLOS path override** or make the module available
in its batch Lua path. The path builder needs the NEB replica editor from the
[Empa Surfaces app](https://github.com/nanotech-empa/aiidalab-empa-surfaces).
Open the calculation in History to inspect the sampled energy profile, both
directional barriers, forces, individual structures and convergence status.
New NEBs checkpoint all images together after each complete FLOS iteration.
After a confirmed walltime the workflow validates the checkpoint against
NEB.results, per-image SCF convergence, energies and the native force report.
It restarts from that path, retaining the climbing-image iteration counter.
Each segment reinitializes the optimizer and the per-image electronic guesses.
The default budget is five automatic walltime restarts. At the limit the
workflow pauses. Playing it grants one more attempt. An unhandled failure
pauses immediately. A missing or inconsistent checkpoint requires inspection.

For force convergence alone, leave **Barrier tolerance (eV)** empty. Entering
a positive tolerance also permits acceptance at a walltime if both directional
barriers satisfy it. For each of the last three consecutive verified profiles
with an active climbing image, the forward barrier is the highest image
energy minus the initial energy, and the reverse barrier uses the final energy.
The range of each series must fit the tolerance. A repeated checkpoint counts
once. If fresh SCFs change the replica energies at the repeated geometry,
the stability window starts again. History shows both ranges and the maximum NEB force and identifies which
criterion ended the workflow. Earlier native NEBs retain their original
outputs and can still be opened from History.

The NEB viewer downloads the displayed path or one selected image as Extended
XYZ. The path file contains one frame per replica in order, including both
endpoints. It represents one iteration of the optimizer. Previewing and
downloading leave the database unchanged.

Use **Save image … in AiiDA** to create one reusable StructureData with links
to its trajectory and zero-based image index. **PK · View & export** opens
the saved structure from the slider or the replica overview. Reopening the
same path reuses the saved PK. Restarting uses the checkpoint trajectory
directly and does not require this step.

### AI assistant

Open **AI assistant** in New calculation, NEB, Calculation History, or a result viewer. The panel uses the
shared AiiDAlab AI Assistant when installed. It can read the visible draft, load a stored structure,
set starting moments and constraints, and help interpret the selected result. Use the notebook's
native preview, availability check and submission controls to run calculations.

The **Skills** panel supports `siesta-workbench` for SCF and relaxation, `siesta-analysis` for
saved PDOS, fat bands and STM, and `siesta-neb` for paths, walltime recovery and barrier convergence.
The [app guide](docs/agents/siesta.md) lists the available pages and conversation handoffs.

## Software attribution and scientific acknowledgements

Please credit [aiidalab-empa-siesta](https://github.com/nanotech-empa/aiidalab-empa-siesta) and its
[contributors](https://github.com/nanotech-empa/aiidalab-empa-siesta/graphs/contributors),
and identify the release or immutable commit used. Existing author,
contributor and funding acknowledgements remain authoritative.

Preserve the copyright and permission notices in [LICENSE](LICENSE)
when copying or distributing copies or substantial portions of MIT-licensed
code. Separately licensed components retain their own notices. A name or
repository link does not replace the applicable licence notices.

For research using this app, acknowledge the [AiiDA team](https://github.com/nanotech-empa/.github/blob/main/CITATION_GUIDANCE.md#aiida)
and [AiiDAlab team](https://github.com/nanotech-empa/.github/blob/main/CITATION_GUIDANCE.md#aiidalab), and cite the three AiiDA papers
and both AiiDAlab platform papers listed in that guide.

Also credit SIESTA, its AiiDA plugin and the scientific methods actually used; their authorship and citation instructions remain separate from this app.

The [shared credit guide](https://github.com/nanotech-empa/.github/blob/main/CITATION_GUIDANCE.md) keeps software attribution, licence
compliance and scientific citation requests separate. Scientific citation
requests are not additional MIT licence conditions.
