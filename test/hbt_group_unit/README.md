# hbt_group_unit

Unit tests for the SUBFIND-HBT group-processing core (`structure/hbt/hbt_group_core.h`), test T-G1 of
`reports/subfind_hbt_study.md` section 12.11: a group of a 2,000-particle main halo and a 300-particle satellite with
known previous subhaloes.

- (a) two subhaloes: the pool (background) subhalo with the main halo, the satellite with its previous number; a
  10-particle candidate is dropped;
- (b) a satellite at 10 escape speeds is lost; (c) without previous information the group is one subhalo (the seed);
- (d) the background is the candidate with the largest summed previous length (rule 0: with the most members here);
- (e) members in binding-energy order; mass, counts by type, position, half-mass radius, velocity dispersion.
- `hbt_group_file.cc`: file driver for the GADGET-4 reference comparison without GIZMO (T-G2; the tool needs the
  reference data and lives outside the repository). The pytest runs it on two clumps.

Run in a batch job: `module load gcc openmpi; python3 -m pytest -s test/hbt_group_unit`.
