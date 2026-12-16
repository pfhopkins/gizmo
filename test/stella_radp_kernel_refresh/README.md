# stella_radp_kernel_refresh

The star-side radiation pressure walk pushes every gas cell inside the star's kernel radius, every star step, for stars of 2 Msun
and more. This test checks that the kernel it uses is the one of the step (STL-688).

Setup: the configuration of `radp_starside` (production cooling and chemistry, no winds, no gravity) plus `INPUT_READ_STELLA_STARS`
and the receiver printout of `TEST_KICK_FLOOR_DUMP`. Periodic 16 pc box of 0.8 Msun cells, thin gas (n_H about 5.6) for x < 9.6 pc
and dense gas (n_H about 360) beyond, at equal pressure. A 3 Msun star read from the IC flies at 100 km/s from the
thin gas (x = 4.8 pc) into the dense gas (x = 12.8 pc) in 78 kyr; it turns 35 Myr old 4 kyr into the run, in the thin gas. 2 ranks.

What is tested (bars in `test_stella_radp_kernel_refresh.py`, set before the first run): with the star at least 2 pc inside the
dense gas every deposit has 21 to 192 receivers, all within 1.3 pc of the star; the delivered momentum equals the booked momentum
and the star-side budget to 1e-12 in every step; the first deposit in the thin gas has 21 to 192 receivers; the step traces close.

The reference is the density loop's own target for stars (64 neighbours, 32 to 96 accepted), not a stored run.

Record (2026-12-16, one run each, 2 ranks): with the fix 56 to 64 receivers deep in the dense gas, farthest 1.000 pc. Without the
fix (same test on caa7f3c8d) 3204 to 3520 receivers out to 3.83 pc: the receiver check fails, the other four pass.
