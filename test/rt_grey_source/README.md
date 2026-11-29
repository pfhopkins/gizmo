# rt_grey_source

A point source in a uniform grey pure absorber, compared with its exact solution. The test runs the production
STARFORGE radiation path (M1 with `RT_COMOVING`, discrete injection with the local-extinction kick and the
angle-weighted sink coupling, radiation pressure) on one band whose exact solution is known: the grey test band of
`RT_GREY_ABSORBER_TEST` (constant opacity, albedo 0, no re-emission). The star's own bands are switched off with
`StellarLuminosityFactor = 0`.

## Setup

- 8 pc periodic box of uniform static gas (`FREEZE_HYDRO`), n_H = 100, glass ICs at 16^3 to 64^3
  (`make_rt_grey_source_ics.py`, glasses from `https://users.flatironinstitute.org/~mgrudic/glass/`).
- One 30 Msun main-sequence star (type 5) at the box centre, either between cells (default) or on a cell.
- Grey band: `GreyTest_Kappa_cgs` sets kappa (kappa rho = 0.625 / pc by default: optical depth 2.5 from the star to a
  face, 0.156 per cell at 32^3); `GreyTest_Luminosity_Lsun` = 10 (small, so the gas velocities the radiation gives it
  stay below 1 m/s and their terms are negligible). `GreyTest_PulseAmplitude`, `GreyTest_PulsePeriod` make the
  luminosity L0 (1 + A sin(2 pi t / P)).
- Reduced speed of light c_r = 1e-4 c, and 3e-4 c for the invariance check. No ISRF (`RT_ISRF_BACKGROUND=0`).

## Exact solution in the code's variables

The source injects (c_r/c) L dt per step and the transport runs at c_r, so (`rt_grey_exact.py`, which sums the periodic
images of the source):

    e(r, t) = L(t - r/c_r) exp(-kappa rho r) / (4 pi r^2 c)     for r < c_r t     stored energy density (physical)
    F(r, t) = c_r e(r, t) r_hat                                                     stored flux density (c_r/c x physical)
    absorption rate inside R:      (c_r/c) L (1 - exp(-kappa rho R))
    momentum given to the gas per time inside R:  (L/c) (1 - exp(-kappa rho R))

The momentum integral holds however the absorption is resolved, so it is the direct check of the radiation force and the
injection kick together.

## What is asserted

See the module docstring and each assertion's comment for the tolerance and where it comes from. Known defects are
strict expected failures that name the defect and the measured value.

## FREEZE_HYDRO_FULL

`test_rt_grey_source_freeze_full.py` runs the 16^3 own-step case with `FREEZE_HYDRO_FULL` in place of `FREEZE_HYDRO`.
Under `FREEZE_HYDRO` the cells do not move, but the radiation force and the injection kick still accumulate in the gas
velocity, and densities and kernel sizes drift with div v between density updates. With `FREEZE_HYDRO_FULL` the gas
velocity stays at its initial value (no force or kick is applied to gas), density and kernel size do not drift, and the
momentum the gas would have received from radiation is written per cell to `FrozenGasRadMomentumForce` (M1 force) and
`FrozenGasRadMomentumInjection` (injection kick), in code units, summed over the run. Internal energy, chemistry, dust
and radiation keep their own source terms. Sinks and stars are unchanged: as under `FREEZE_HYDRO` they do not move
(positions are frozen for every particle type), their velocities are still kicked by gravity, and accretion and feedback
run as usual (discrete stellar feedback that kicks gas directly is not frozen). The test asserts that the gas velocity,
density, kernel size, mass, position and internal energy are identical in the first and last snapshots, that the energy
ledger closes, and that the recorded momentum matches what the gas receives under `FREEZE_HYDRO` alone.

## Convergence

`python test/rt_convergence.py grey --out <dir>` runs the space, time and reduced-speed-of-light matrix on the tree it is
started in and fits the orders (see that script's header).
