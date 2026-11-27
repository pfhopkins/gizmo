# cosmo_age

Links `cosmo_age_driver.cc` against the build in place of `core/main.o` and compares
`evaluate_time_since_t_initial_in_Gyr()` (`gravity/cosmology.cc`, the cosmic time between a formation scale factor and
the present one, which sets every stellar age in a comoving run) with a GSL adaptive integral of da / (a H(a)) using the
code's own `hubble_function()`. Cosmologies: flat (Omega_m = 0.05-1, no radiation), open, closed, and one non-flat case
with radiation; present scale factors 0.05-1; formation scale factors from 1e-6 below the present one down to 0.01.
Every case must agree to 1e-6.

The flat branch is a closed form that ignores radiation and curvature up to |1 - Omega_m - Omega_Lambda| = 0.01, so the
flat cases here have neither.

## Known sensitivity

Fails with a single Simpson panel for non-flat cosmologies (ages of a few Gyr 4-11% too young), and when the flat
closed form divides by 1 - Omega_m (Omega_m = 1 returns 0 for every age).
