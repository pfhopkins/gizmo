# hbt_history_unit

Unit tests for the history core of SUBFIND-HBT and SUBCLUSTER (`structure/hbt/hbt_history_core.h`), tests T-D1 and
T-D2 of `reports/subfind_hbt_study.md` section 12.4.

- T-D1: table of 20,000 previous member keys; current keys are survivors, split children up to 3 generations (also of
  parents that vanished) and new IDs. With the lineage rule every child gets its ancestor's (object, rank), without
  it no child resolves; new IDs never resolve; match counts exact; a duplicated key is reported.
- T-D2: descendant / progenitor links after GADGET-4: hand-built cases (weight beats count, ranks of 16 and above
  carry no weight, equal scores give the lower number, chain order), random catalogues against a brute-force
  reference (0 differences in the six link arrays), controls with 1 tracked particle and with equal weights.
- Added after review: a parent that existed without an object stops the lineage walk (its child gets no object;
  control: a members-only table hands the child to the grandparent); a previous member with two current carriers
  counts once (control: `share_weight = 0` flips the descendant); two descendants of one progenitor (NextDesc chain);
  object numbers out of range are refused.
- `hbt_history_file.cc`: file driver for the GADGET-4 reference comparison (T-D3; the checker needs the reference
  trees and lives outside the repository). The pytest runs it on a small case with split children, lineage on and off.

Run in a batch job: `module load gcc openmpi; python3 -m pytest -s test/hbt_history_unit`.
