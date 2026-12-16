# stella_imf_accretion_modes

The three ways a new star collects its drawn mass, chosen by the parameter `IMFAccretionMode`:

- 0 (default): the walk as before. The radius comes from the formation density, at most 10 passes.
- 1: at most one star per cell and step. The star takes its own cell first: a star lighter than the cell is taken from
  that cell alone, a heavier one takes the whole cell (the cell is removed) and the rest from the gas within the radius
  that holds 2 to 2.5 times the mass still missing. A cell gives to one star per collection. No star formation cool-down;
  a star formation timestep limit instead.
- 2: full sampling. A star heavier than its cell takes the whole cell, the rest comes from the radius that holds 2 to 2.5
  times the mass still missing. A lighter star takes equal shares from that radius.

## Setup

- Stella molecular-cloud configuration (`Config_stella_cloud.sh`, values of `stella_cloud.params`), built with
  `TEST_IMF_FAILED_DRAW_RESTORE_CHECK`, which prints one line per collection.
- Periodic 1.05 pc box, 16^3 gas cells of 1 Msun at rest, n_H about 1e5 cm^-3, 10 K, molecular, 2 ranks.
- Five runs from the initial conditions: modes 0, 1 and 2 for 32 steps; modes 1 and 2 for 1.5e-6 at 80 times the star
  formation efficiency, where one cell would form several stars in the first step.

## What is tested

- Every run: in every collection gas plus new stars keep their mass (1e-13) and each cell ends with its mass less what
  it gave (1e-12); the mass trace holds at every checkpoint; every kept star holds its drawn mass to 1% and not more.
- Mode 1: every new star takes mass from its own cell; a star with one donor has its own cell as the donor; no cell
  gives to two stars in one collection; one star per cell and step also at the high rate; the second step of the
  high-rate run is at most half the first.
- Mode 2: only stars that take their whole cell take from it directly, and some do; at the high rate some cell forms
  more than one star in a step.
- Mode 0: the own-cell pass does not run.

## What is not tested

The stop of the radius search after 8 doublings without more gas (the box has gas everywhere), the density cut
`nHcutoffSF` (not compiled in this configuration), the star at the centre of mass of its gas in mode 1, runs in which
the gas is used up, and more than 2 ranks.
