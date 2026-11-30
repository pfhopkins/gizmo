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
- T-T4: when sources x targets is at most `direct_below`^2 the result is bit-identical to the direct sum; above, the
  tree is used.
- T-T7 (after review): a node holding a particle inside the pair kernel radius of the target is never taken as a point
  mass: a three-particle case equal to the direct sum, and the invariant (smallest distance minus kernel radius over
  all accepted nodes positive) on a clustered set with mixed kernel radii, far targets and zero-mass sources.
- T-T8 (after review): thin slab with everything opened; a set wider than half a period falls back to the direct sum
  (bit-identical); negative theta counts as 0; OpenMP build: 1 and 4 threads bit-identical.

Run in a batch job: `module load gcc openmpi; python3 -m pytest -s test/hbt_tree_unit`.
