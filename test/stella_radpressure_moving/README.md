# stella_radpressure_moving

A single star that pushes the gas (`GALSF_RESOLVEDISM_RADPRESSURE`) must use the kernel of the step it pushes in: the density loop
refreshes the kernel of every star that shines (`density_isactive`), also after the 35 Myr for which star kernels are refreshed anyway.
`test/stella_radpressure` cannot see this, because its gas and stars do not move.

Set-up: periodic box of 0.32 kpc, cold gas at rest in equal-mass cells, no gravity, 2 ranks. The half x < 0.16 kpc is a lattice 10 pc
apart, the other half a lattice 20 pc apart (an eighth of the density). A 6 Msun star, 70% through its main sequence and older than
40 Myr, flies at 1000 km/s from the middle of the thin half to the middle of the dense half in 128 steps. The initial conditions are
written by the test. The stellar tables are found as in `test/stella_radpressure`.

Checked between the last two snapshots, where the star moves two cells deep inside the dense half:

- at least 32 cells are pushed (more than 2% of the largest kick) and all of them lie within 3 cells of the star's path. A kernel of
  96 neighbours reaches 2.84 cells on this lattice; the kernel the star started with reaches more than 5.
- the density around the star in the last snapshot is that of the dense gas within 5%. In the thin gas it was an eighth of it.

Both checks fail with the text `KERNEL STALE` when the refresh of shining stars is taken out of `density_isactive`.
