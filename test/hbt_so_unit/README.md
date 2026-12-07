# hbt_so_unit

Unit tests T-O1 to T-O4 for `structure/hbt/hbt_so_core.h` (spherical-overdensity masses of SUBFIND_HBT: Group_M_Crit200
and relatives): the mass of all particles inside a sphere from the flat tree against the direct count (open box,
periodic box with spheres across the edges, particles split over several trees as over MPI tasks), and the radius
search on an analytic profile. Serial and with OpenMP.

    pytest test/hbt_so_unit/test_hbt_so_unit.py
