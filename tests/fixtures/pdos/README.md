The reference HSX matrices and orbital-resolved PDOS were produced with SIESTA
5.4.2 on localhost, using input.fdf and empasiesta_tools/nnin_gga_psf/H.psf.
For h-spin, append `Spin polarized` and a DM.InitSpin block with rows
`1 1.0` and `2 -1.0`. Run SIESTA separately in each directory with the
pseudopotential named H.psf. Both calculations completed normally. The test
compares every stored orbital, energy and spin channel on a shifted 4×1×1
PDOS mesh, with a different mesh for the original SCF.

The two ref.site*.EIGFAT files come from the same collinear h-spin Hamiltonian
using SIESTA 5.4.2 with ForceAuxCell true, WFS.Write.For.Bands true and four
equal intervals between Γ and (0.5, 0, 0) in reciprocal lattice coordinates.
The native fat utility used orbital selectors 1_1s and 2_1s on bands 1–4.
The text precision is 0.0001 eV for energies and 0.00001 for weights.
