# stella_restart_reread

A run that is continued from its restart files takes the star formation thresholds from the parameter file it is continued
with, not from the restart files. This test changes one of them, the Jeans factor `FacSfThreshMJ`, between the two parts of
a run and checks that the continued part follows the new value.

This is the one test that continues a run from restart files (GIZMO's second argument 1). Every other test and run starts
from its initial conditions; here the restart is the thing under test, because the restart files carry the values of the
first part and only a continued run can show which value is in use.

## Setup

- Stella molecular-cloud configuration (`Config_stella_cloud.sh`, values of `stella_cloud.params`). The density cut is not
  compiled, so a star forms on the Jeans path only: Jeans mass below `FacSfThreshMJ` x `DesNumNgb` x cell mass.
- Periodic 1.05 pc box, 16^3 gas cells of 1 Msun at rest, n_H about 1e5 cm^-3, 10 K, molecular, solar composition. The Jeans
  mass is a few Msun against 32 Msun at `FacSfThreshMJ` 1; the free-fall time is 136 kyr (1.4e-4 in code time).
- Part A: 0 to t1 = 2e-5 with `FacSfThreshMJ` 0, which closes the Jeans path. The run ends at its `TimeMax` and writes
  restart files.
- Changed continuation: from the restart files of part A to 4e-5, with `FacSfThreshMJ` 1 and the later `TimeMax`.
- Unchanged continuation (control): from the same restart files to 4e-5, with the later `TimeMax` only.
- 2 ranks, at least 32 steps per part (`MaxSizeTimestep` 1e-6).

## What is tested

Stars are counted as star particles in the last snapshot of each part.

- Part A ends at t1 with no star and one restart file per rank.
- The changed continuation has at least one star, none with a formation time before t1 (several hundred are expected: half
  the gas per free-fall time, 0.14 free-fall times).
- The unchanged continuation has no star.
- All three parts exit cleanly at their `TimeMax`.

With the threshold kept from the restart files the changed continuation forms no star and the second check fails.

## What is not tested

The other thresholds read again at a restart (cool-down fraction, density cut, the thresholds of metal-free star formation)
and the conservation step traces across a restart.
