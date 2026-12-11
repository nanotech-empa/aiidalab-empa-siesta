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
