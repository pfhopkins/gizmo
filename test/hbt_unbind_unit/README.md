# hbt_unbind_unit

Unit tests for the unbinding kernel of SUBFIND-HBT and SUBCLUSTER (`structure/hbt/hbt_unbind_core.h`,
`hbt_kernel_gizmo.h`), tests T-U1 and T-U2 of `reports/subfind_hbt_study.md` section 12.3.

- T-U1: direct-sum softened potential of 2,000 particles in a periodic box against an independent long-double
  reference (bar 1e-12); partial source sums add up to the full sum (1e-12).
- T-U2: Plummer sphere of 1,000 stars in virial equilibrium plus 100 stars at 1.5-3 escape speeds: at least 99% of the
  Plummer stars kept and 99% of the fast stars removed; bound set unchanged by a boost and a translation and by a
  permuted input list (energies bit-identical); comoving coordinates with Hubble flow and a periodic wrap (energies
  against the reference 1e-12, second call removes nothing); final potentials against a from-scratch reference
  (1e-10); control with every star at 3 escape speeds (nothing left); a 10-star set with 2 fast stars.
- Added after review: permuted storage order (same particles, energies 1e-12); runs stopped after k potential
  evaluations, whose corrected potentials must equal the potential of members plus last-removed particles (1e-10; the
  correction pass is otherwise hidden by the final full recompute); a cold clump whose members all start with
  positive energy in the frame shifted by 5 fast particles (kept whole; control: removing every positive energy in
  one pass dissolves it); edge cases (4 particles, zero masses and a coincident unsoftened pair give status 2,
  per-pass minimum 0).
- `hbt_unbind_file.cc`: file driver for the GADGET-4 reference comparison (T-U3; the checker needs the reference
  catalogues and lives outside the repository). The pytest runs it on two small sets.

Run in a batch job: `module load gcc openmpi; python3 -m pytest -s test/hbt_unbind_unit`.
