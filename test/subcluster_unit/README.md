# subcluster_unit

Unit tests for SUBCLUSTER, the star-cluster finder inside one host (`structure/subcluster/subcluster_core.h`,
`subcluster_search.h`), tests T-S1 to T-S7 of `reports/subfind_hbt_study.md` section 12.8. Synthetic sets with known
answers, units pc, km/s, Msun.

- T-S1: stars-only FOF equal to a brute-force union-find (3,000 points, also across a periodic edge); strict linking.
- T-S2: a Plummer cluster of 500 stars in 2,000 fast background stars: one cluster, at least 90% recovered, at most 2%
  background members.
- T-S3: a 10 AU binary and a hierarchical triple among unsoftened stars: found as multiples with the analytic energy
  and semi-major axis; with the multiples step the cluster centre is the true one, without it the centre sits on a
  tight system (control).
- T-S4: a cluster of single stars gives at most 5% of its stars in chance multiples.
- T-S5: stars at 1.6 times their virial speed are a cluster only with the gas in the binding energy; gas is never a
  member.
- T-S6: mass, half-mass radius and velocity dispersion of a Plummer cluster; Jacobi radius formula.
- T-S7: two equal clusters at separations 0 to 40 pc: one cluster at 0, two clean ones at 20 and 40 pc.
- Added after review: T-S9 the same host with a permuted star list (bit-identical clusters) and in comoving, wrapped
  coordinates (same members and physical properties); T-S10 the external gas term of `hbt_unbind_ext` against a direct
  sum; T-S11 a Keplerian 10 AU pair under the softened kernel is no multiple (needs the KETJU pair rule), and the star
  softening override.
- `subcluster_file.cc`: file driver for hosts taken from reference catalogues (T-S8; the extraction tool needs the
  reference data and lives outside the repository). The pytest runs it on a small host.

Run in a batch job: `module load gcc openmpi; python3 -m pytest -s test/subcluster_unit`.
