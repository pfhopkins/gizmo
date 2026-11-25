# hbt_tree_unit

Unit tests for the tree potential provider of SUBFIND-HBT (`structure/hbt/hbt_tree_potential.h`), tests T-T1 to T-T4
of `reports/subfind_hbt_study.md` section 12.7.

- T-T1: with theta = 0 (every node opened) the tree equals the direct sum to 1e-12: 5,000 clustered particles with
  mixed kernel radii across a periodic edge, leaf sizes 1, 8, 64, sources different from targets; 100 particles at
  one point; one source; no source.
- T-T2: Plummer sphere of 20,000 particles at theta = 0.5: median relative error at most 1e-3, maximum 2e-2; the rms
  error falls from theta 0.7 to 0.5 to 0.3.
- T-T3: unbinding of the Plummer sphere with 100 fast stars through the tree: same bars as the direct sum, bound set
  within 5 stars of it.
- T-T4: at or below `direct_below` sources the result is bit-identical to the direct sum; above, the tree is used.

Run in a batch job: `module load gcc openmpi; python3 -m pytest -s test/hbt_tree_unit`.
