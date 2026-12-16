# stella_birth_position

A new star does not stay on the position of its parent cell or of another star. A star is spawned as a copy of its parent
cell and collects its mass afterwards; where the parent cell survives, the star is set 0.01 of the parent's kernel radius off
it, in a direction of its own. So is every further star born from one cell in one step. A star that took its whole cell stays
where the cell was: the cell is removed in the same step. This is a rule of the model, not a switch.

## Setup

- Stella molecular-cloud configuration (`Config_stella_cloud.sh`) plus the density cut
  (`GALSF_RESOLVEDISM_SF_INSTANT_CUTOFF`), values of `stella_cloud.params`.
- Periodic 1.05 pc box, 16^3 gas cells at rest, 10 K, molecular, solar composition; 1 Msun per cell, 1.8 Msun in a block of
  5^3 cells, whose 27 inner cells are 1.8 times denser than the rest.
- Three regular runs from the initial conditions to 2e-5 (19.6 kyr), 2 ranks, a snapshot at every step:
  `IMFAccretionMode` 0; `IMFAccretionMode` 1 with the density cut at 1.75e5 cm^-3 (between the box and the block);
  `IMFAccretionMode` 2. All three form stars on the Jeans path (`FacSfThreshMJ` 1).

## What is tested

Each star is taken from the first snapshot that holds it and moved back by its age times its velocity. Its parent is the
gas cell with its ID; the parent's position at birth is read from the snapshot written at the birth time.

- No two of the gas cells and stars of a snapshot have the same coordinates.
- Every star whose parent cell is still there was born 0.5 to 2 times 0.01 kernel radii from it.
- Stars born from one cell at one time are apart at birth.
- The total mass of gas and stars in the run's mass record stays within 1e-12.
- The paths are used: stars with a surviving parent in every run, stars that took their whole cell in modes 1 and 2, a star
  from the density cut in the first two steps.
- All runs exit cleanly at their `TimeMax`.

Without the placement every star with a surviving parent is born at distance 0 and the second check fails.

## What is not tested

Momentum and energy of the birth itself (the end state is printed, without a bar), metal-free star formation, cosmological
runs, and the floor of the distance (2e-4 softening kernel radii), which is 20 times below 0.01 kernel radii here.
