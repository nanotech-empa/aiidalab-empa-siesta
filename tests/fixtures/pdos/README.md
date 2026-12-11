The reference HSX matrices and orbital-resolved PDOS were produced with SIESTA
5.4.2 on localhost, using input.fdf and empasiesta_tools/nnin_gga_psf/H.psf.
For h-spin, append `Spin polarized` and a DM.InitSpin block with rows
`1 1.0` and `2 -1.0`. Run SIESTA separately in each directory with the
pseudopotential named H.psf. Both calculations completed normally. The test
compares every stored orbital, energy and spin channel on a shifted 4×1×1
PDOS mesh, with a different mesh for the original SCF.
