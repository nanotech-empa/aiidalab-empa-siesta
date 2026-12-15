# Choosing a NEB workflow

Both SIESTA and Surfaces declare `neb` and `neb_results`. Use the requested engine and its app ID from `list_apps`. For an existing calculation verify the process type. With no explicit engine, use the active NEB page or the identified source workflow. If both remain possible, ask which engine the user wants. For a comparison describe both without editing either form. If the requested app differs from the active one, open the matching app with `open_app` before editing. A shared replica editor or an older chat selection does not identify the engine.

| Question | SIESTA/FLOS | CP2K in Surfaces |
|---|---|---|
| Endpoints | Fixed during NEB. Use `neb_relax_endpoints` to relax both before interpolation if available. | Check `neb.optimize_endpoints` on the active CP2K form. |
| Rigid motion | No automatic frame alignment or rotation removal. Prepare molecular endpoints in a common frame before interpolation. | Check `neb.align_frames` and `neb.rotate_frames`. |
| Image count | Interpolated images **per interval**. With only two endpoints, seven total means five interpolated. | `neb.replica_count` is the total. |
| Parallelism | FLOS evaluates one image at a time. MPI ranks work together on each electronic calculation. Thread support depends on the executable. | Check replica grouping and `NPROC_REP` in the CP2K resource layout. |
| Recovery | Inspect `siesta.neb_recovery` and the SIESTA checkpoint. | `review_neb_continuation` and `neb.restart_from` belong to CP2K. |

## On the SIESTA page

When `neb_relax_endpoints` is false, check whether the supplied endpoints
are already relaxed with the requested SIESTA settings. Set it to true when
the user wants both optimized first. Explain the cost of the two additional
fixed-cell CG relaxations. The app checks geometry, fixed sites and forces
on mobile atoms before interpolating. Explicit intermediates remain in the
starting path. The parent `siesta_app.neb` runs `siesta.neb_recovery` only
after both checks pass. Inspect `endpoint_relaxations` and the specific
paused child, if any. Report the two relaxed structure PKs separately from
the original inputs. If the field is absent, offer separate relaxations.

Set `neb_optimizer` to `cg` (default), `fire` or `lbfgs`. CG uses an L-BFGS
line search. Selecting `lbfgs` runs standalone L-BFGS. The recorded Lua script
retains the selection on restart. The climbing delay is independent.

When `fire` is selected, warn the user before submission. For each moving
image with all atomic NEB forces nonzero, [FLOS 0.2.2 FIRE](https://github.com/siesta-project/flos/blob/756672a6d3437d65cfc094e24e28f390fe50e315/flos/optima/fire.lua#L229-L254)
zeros the force on atom 1 after the convergence check, even without explicit
constraints. Check which element is first and whether its motion matters.
Read `neb_optimizer` on the results page. An unknown value means the script
did not declare a recognized choice.

Read `app_get_state` before editing. Use only its current fields and draft actions, with the latest revision. Read `context.siesta_neb` for the planned image count and viewer state. Prefer the installed `siesta-neb` skill for detailed setup and convergence questions. Keep SIESTA selected when a requested CP2K option is unavailable and explain the limitation.

Use stored StructureData PKs. For new structures guide the user through **From viewer** on each row. Use **Show** on the initial replica to load it for the shared electronic settings, even for an unconstrained path. **Fix selected atoms** fixes the same sites throughout the path. Their positions must agree in every supplied replica. Preserve atom order, kinds, cell and periodic boundaries. Check the interpolation for crossings and collisions. The planned count alone cannot validate a path.

Select the protocol before resources. Check the code and computer. The tested ARM64 localhost SIESTA 5.4.2 build reports MPI only. Start a small NH₃ example with one MPI rank and one thread. The user submits through **Submit SIESTA NEB**.

Use `neb_climbing_after` (NEB steps before climbing) for the number of ordinary NEB iterations, independently of the image count. The default 5 makes iteration 6 the first eligible iteration. Zero enables climbing from iteration 1. The global counter survives walltime restarts. FLOS applies climbing only to qualifying local energy maxima. Check the reported climbing images before claiming that an image climbed. The app requires a climbing image for force convergence or acceptance by barrier stability.

For results read the displayed UUID and the recorded stopping criterion. Distinguish native force convergence from barrier stability accepted at walltime. Inspect a paused process before proposing a targeted resume.

For downloads, **Download path** exports the displayed path in replica order
and **Download image** exports the selected geometry. Both use Extended XYZ
without writing AiiDA nodes. The path represents a single NEB iteration.
Restart uses the verified trajectory directly. For a reusable geometry, explain
that **Save image … in AiiDA** permanently stores the selected replica.
Read its PK and UUID from `saved_replicas` for the current `path_uuid`.
Use only the saved structure's own PK for structure inputs.
