# rt_isrf_edge

The interstellar background (`RT_ISRF_BACKGROUND`) entering a box, in its two limits, at several timesteps.

## Setup

- 4 pc periodic box (16^3 glass) of static STARFORGE gas (`FREEZE_HYDRO`, `COOLING`), no sources, radiation pressure off,
  `InterstellarRadiationFieldStrength = 100`. Generator: `make_rt_isrf_edge_ics.py`.
- Absorbing box: n_H = 1e5 inside, n_H = 10 and no metals (so no dust opacity) within 10% of the box size of a face;
  the bands start at the background.
- Transparent box: n_H = 1 everywhere, the bands start at 1e-3 of the background.

## Exact answers

- A convex absorber in an isotropic field of energy density u absorbs c u A / 4 per unit time over its surface A
  (A = 6 (0.8 L)^2 here; c is the reduced speed of light the field moves at). It does not depend on the timestep.
  Measured: the absorption in the box (`RT_DIAG_IR_DOUBLE_COUNT` ledger) over the second half of the run.
- A transparent box fills to the background and stays there: the net flux through its edge vanishes once the interior
  holds u.

Both must hold at the own step and at steps 4 and 16 times shorter (`MaxSizeTimestep`).

## Boundary treatments

- Default (`rt_apply_boundary_conditions`): the cells within 10% of a face are reset to u with zero flux at every kick.
  The transparent limit holds; the absorbing limit does not (the inflow is proportional to the step: a strict expected
  failure).
- `RT_OPEN_BOX_BOUNDARY` (when the tree has it): no reset; at the box faces the background enters at c u / 4 and the
  cells' own field leaves at its outgoing half-range flux. Both limits must hold.

## Known limit: compact absorbers in the isotropic background

The tests above use a plane absorber, for which M1 delivers the exact inflow (1.01 of it). A compact optically thick
absorber (a clump much smaller than the box) is different: an isotropic field converging on a sphere cannot be
represented by two moments, and M1 delivers about twice the exact power, pi R^2 c u (c the reduced speed of light), to a black sphere of radius R
(1.94-2.05 for the Levermore closure solved exactly; 2.00-2.03 for the Kershaw and Minerbo closures, so the choice of
closure does not help). With the default flux update the code gives 2.5-2.9 at 3 to 26 cells per radius, falling by
about 4% per doubling of the resolution. Photoelectric heating and dissociation rates inside dense clumps bathed in
`RT_ISRF_BACKGROUND` are overestimated accordingly. This is a property of the method, not of the boundary treatment, and
is not tested here.

