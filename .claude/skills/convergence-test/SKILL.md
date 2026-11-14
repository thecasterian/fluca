---
name: convergence-test
description: Use when measuring spatial or temporal order of accuracy in Fluca — of the NS solver, a FlucaFD operator, or any new discretization — or when an observed convergence rate looks wrong
---

# Convergence Test

## Overview

Measure observed order p from errors on a refinement sequence and compare it with the expected order. An order is only meaningful when the swept error dominates every other error source (the other discretization, solver tolerance, round-off).

## Procedure

1. **Confirm with the user before running anything:** case, study type (space or time), grid sequence, final time T and dt sequence (if time-dependent), physical parameters, expected order per field.
2. **Hit T exactly** (time-dependent runs). Set `-ns_max_steps = T/dt` (integer for every dt) and leave `-ns_max_time` unset: NS stops at the first `t >= max_time`, so accumulated round-off can add a step. Check that every run prints a time equal to T.
3. **Measure against the error floor (self-convergence).** Do not use the error against the exact solution: the other discretization's error floor hides the swept error (for time, even on 64^2). Instead compute e = ||q - q_ref||, where q_ref is a reference run in which the swept error has vanished and only the floor of the other discretization remains. The other error is identical in q and q_ref, so it cancels.
   - Temporal study: q_ref is on the same grid with dt_ref at least 4x smaller than the smallest swept dt (a reference only 2x finer biases the last order, e.g. 2.3 instead of 2). The grid need not be fine. Repeat on a second grid (2x finer) to show the order is grid-independent.
   - Spatial study: q_ref uses the same dt on a grid at least 4x finer than the finest swept grid. The time error cancels, so dt need not be small. Restrict q_ref to each coarse grid before differencing: average the r^d fine cells in each coarse cell (cell fields) and the r^(d-1) fine faces on each coarse face (face fields). This transfer is 2nd-order accurate, so it cannot confirm orders above 2.
   - Dump full-precision solutions with `-ns_snes_view_solution binary:<file>::append` (one vector per step). `-ns_view_solution` is not usable: its format field is ignored (ascii prints `%g`) and cgns writes no field data.
   - In the dump, the velocity entries are the solution, but the pressure entry is the per-step increment dp (see `NSStep_CNLinear` in `cnlinear.c`). Rebuild the solution pressure as p0 + sum(dp) + dp_N/2 (N >= 2 steps). In a temporal study p0 is the same in q and q_ref and cancels; in a spatial study it does not, so fill p0 from the initial condition on each grid. Remove the mean before differencing.
   - Validate the reconstruction first: from one dump, reproduce the error line the tutorial prints.
4. **Tighten solvers** (when the case solves a system). The NS defaults are loose (SNES rtol 1e-5, KSP rtol 1e-5) and will create an error floor. Use at least
   `-ns_snes_rtol 1e-12 -ns_snes_atol 1e-14 -ns_ksp_rtol 1e-12 -ns_ksp_atol 1e-14 -ns_snes_converged_reason -ns_ksp_converged_reason`.
   PCABF sub-solvers use the `-ns_abf_momentum_` and `-ns_abf_schur_` prefixes; if either uses a factorization, do not add a shift (`pc_factor_shift_type`). Discard any run whose solve did not converge.
5. **Run each level**, saving logs to the scratchpad directory.
6. **Compute** p = log(e_coarse / e_fine) / log(r) with r the refinement ratio between consecutive levels.

## Output

One table per study, followed by the exact command lines of the finest run and of the reference run:

| h or dt | e_<field> | p_<field> | ... |
|---------|-----------|-----------|-----|

One e/p column pair per field (e.g. velocity, pressure): e is the error at that level (||q - q_ref|| against the floor reference), p the observed order from the previous level.

Then state the solver settings, and flag every order that differs from the expected one by more than 0.3.

## Diagnosing Bad Orders

List causes as hypotheses to check, not conclusions.

| Symptom | Likely cause |
|---------|--------------|
| p near 0 on the finest levels, error flat | Error floor: other discretization error, solver tolerance, or round-off. Coarsen the other parameter's contribution or tighten the solver |
| Erratic p between levels (temporal) | T not reached exactly, or a non-integer T/dt |
| Low pressure order with walls | Long-standing walled pressure checkerboard (measured against d240aaf), not a regression |
| Pressure order below velocity order in time | Pressure extrapolation or reconstruction error (the periodic Taylor-Green pressure is 2nd order in time) |
| Order drops only with walls | Boundary closure is lower order than the interior stencil |
| p above expected on coarse levels | Not yet in the asymptotic range; add a finer level |
