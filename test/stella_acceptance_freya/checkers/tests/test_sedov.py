#!/usr/bin/env python3
"""Known-answer tests for the Sedov-Taylor reference in tools/gates/sedov.py.

The answers here come from the closed form and from the real runs, never from the module itself.
Written 2026-12-05, when the audit found that neither branch checks a single closed-form property
of a supernova.
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sedov as S


class Constants(unittest.TestCase):
    def test_xi_for_the_adiabatic_index_the_tests_run_at(self):
        self.assertAlmostEqual(S.xi_of(5.0 / 3.0), 1.15167, places=5)

    def test_an_untabulated_gamma_refuses_rather_than_guessing(self):
        with self.assertRaises(KeyError):
            S.xi_of(1.2)

    def test_the_partition_sums_to_one(self):
        self.assertAlmostEqual(S.F_THERMAL + S.F_KINETIC, 1.0, places=3)

    def test_the_code_time_unit_is_the_kpc_over_km_s_system(self):
        # 3.085678e21 cm / 1e5 cm/s = 3.0857e16 s = 0.978 Gyr
        self.assertAlmostEqual(S.UNIT_TIME_S / 3.1557e16, 0.9778, places=3)


class Density(unittest.TestCase):
    def test_the_measured_case_density(self):
        # n_H = 10 at 0.1 Zsun, X_H = 1 - 0.275 - 0.0014 = 0.7236
        self.assertAlmostEqual(S.density_from_nH(10.0) / 2.3115e-23, 1.0, places=3)

    def test_density_scales_linearly_with_nH(self):
        self.assertAlmostEqual(S.density_from_nH(20.0) / S.density_from_nH(10.0), 2.0)

    def test_a_higher_hydrogen_fraction_lowers_the_density(self):
        self.assertLess(S.density_from_nH(10.0, X_H=0.76), S.density_from_nH(10.0, X_H=0.72))


class Radius(unittest.TestCase):
    RHO = 2.3115e-23

    def test_the_two_radii_of_the_forced_run_window(self):
        # t_code 2.0e-05 and 4.0e-05 with the explosion at 1.0e-06
        for t_code, want in ((2.0e-05, 10.15), (4.0e-05, 13.53)):
            t = S.code_time_to_s(t_code - 1.0e-06)
            self.assertAlmostEqual(S.shock_radius_pc(S.E_SN_ERG, self.RHO, t), want, delta=0.02)

    def test_the_two_fifths_power_law_in_time(self):
        t = 1.0e12
        r1 = S.shock_radius_cm(S.E_SN_ERG, self.RHO, t)
        r2 = S.shock_radius_cm(S.E_SN_ERG, self.RHO, 10.0 * t)
        self.assertAlmostEqual(math.log10(r2 / r1), 0.4, places=9)

    def test_the_one_fifth_power_law_in_energy(self):
        t = 1.0e12
        r1 = S.shock_radius_cm(1.0e51, self.RHO, t)
        r2 = S.shock_radius_cm(1.0e52, self.RHO, t)
        self.assertAlmostEqual(math.log10(r2 / r1), 0.2, places=9)

    def test_a_denser_medium_gives_a_smaller_radius(self):
        t = 1.0e12
        self.assertLess(S.shock_radius_cm(S.E_SN_ERG, 10.0 * self.RHO, t),
                        S.shock_radius_cm(S.E_SN_ERG, self.RHO, t))

    def test_before_the_explosion_the_radius_is_zero_not_a_crash(self):
        self.assertEqual(S.shock_radius_cm(S.E_SN_ERG, self.RHO, 0.0), 0.0)
        self.assertEqual(S.shock_radius_cm(S.E_SN_ERG, self.RHO, -1.0), 0.0)

    def test_the_speed_is_two_fifths_of_R_over_t(self):
        t = 1.0e12
        r = S.shock_radius_cm(S.E_SN_ERG, self.RHO, t)
        self.assertAlmostEqual(S.shock_speed_cm_s(S.E_SN_ERG, self.RHO, t), 0.4 * r / t)

    def test_swept_mass_at_the_measured_radius(self):
        # 13.53 pc in the forced run's medium sweeps ~3540 Msun against 10.478 of ejecta
        m = S.swept_mass_msun(self.RHO, 13.53 * S.PC_CM)
        self.assertAlmostEqual(m / 3544.0, 1.0, places=2)

    def test_swept_mass_scales_as_the_cube(self):
        a = S.swept_mass_msun(self.RHO, 5.0 * S.PC_CM)
        b = S.swept_mass_msun(self.RHO, 10.0 * S.PC_CM)
        self.assertAlmostEqual(b / a, 8.0, places=6)


class Window(unittest.TestCase):
    RHO = 2.3115e-23

    def test_the_existing_30pc_case_admits_no_window(self):
        """stella_sn_merge_energy: 30 pc box, half 15 pc, M_ej 10.478. The 100x-sweep radius is
        9.0 pc and 0.3 of the half-box is 4.5 pc, so the two conditions never hold together --
        which is why a 3% radius bar could NOT be placed in that case, as was first proposed."""
        self.assertEqual(S.self_similar_window(self.RHO, 10.478, 15.0), (None, None))

    def test_the_proposed_64cubed_box_admits_a_wide_window(self):
        # 64^3 x 1 Msun at n_H = 10 is 2.621e5 Msun in a 91.6 pc box, half 45.8 pc
        lo, hi = S.self_similar_window(self.RHO, 10.478, 45.8)
        self.assertAlmostEqual(lo / S.YR_S / 1.0e3, 13.84, delta=0.1)
        self.assertAlmostEqual(hi / S.YR_S / 1.0e3, 39.58, delta=0.1)

    def test_a_stricter_sweep_requirement_starts_later(self):
        lo1, _ = S.self_similar_window(self.RHO, 10.478, 45.8, sweep_factor=100.0)
        lo2, _ = S.self_similar_window(self.RHO, 10.478, 45.8, sweep_factor=300.0)
        self.assertGreater(lo2, lo1)

    def test_a_stricter_box_fraction_ends_earlier(self):
        _, hi1 = S.self_similar_window(self.RHO, 10.478, 45.8, box_fraction=0.3)
        _, hi2 = S.self_similar_window(self.RHO, 10.478, 45.8, box_fraction=0.2)
        self.assertLess(hi2, hi1)

    def test_lighter_ejecta_opens_the_window_earlier(self):
        lo_heavy, _ = S.self_similar_window(self.RHO, 18.458, 45.8)   # the 20 Msun SN
        lo_light, _ = S.self_similar_window(self.RHO, 10.478, 45.8)   # the 12 Msun SN
        self.assertLess(lo_light, lo_heavy)

    def test_the_window_times_round_trip_through_the_radius(self):
        lo, hi = S.self_similar_window(self.RHO, 10.478, 45.8)
        self.assertAlmostEqual(S.shock_radius_pc(S.E_SN_ERG, self.RHO, hi), 0.3 * 45.8, places=3)


class Partition(unittest.TestCase):
    def test_the_measured_forced_run_values(self):
        # run.log of job 1147842, baseline E_int = 1.900010e-04 before the explosion
        for dth, ek, want in ((4.0655e-03, 9.7796e-04, 0.1939),
                              (3.8809e-03, 1.1625e-03, 0.2305),
                              (3.7907e-03, 1.2526e-03, 0.2484)):
            self.assertAlmostEqual(S.kinetic_fraction(dth, ek), want, places=4)

    def test_the_measured_run_is_below_the_analytic_value_and_rising(self):
        early = S.kinetic_fraction(4.0655e-03, 9.7796e-04)
        late = S.kinetic_fraction(3.7907e-03, 1.2526e-03)
        self.assertLess(late, S.F_KINETIC)
        self.assertGreater(late, early)
        self.assertAlmostEqual((S.F_KINETIC - late) / S.F_KINETIC, 0.122, places=2)

    def test_a_purely_thermal_deposit_reads_zero(self):
        self.assertEqual(S.kinetic_fraction(1.0e-03, 0.0), 0.0)

    def test_a_purely_kinetic_deposit_reads_one(self):
        self.assertEqual(S.kinetic_fraction(0.0, 1.0e-03), 1.0)

    def test_nothing_deposited_is_undefined_not_a_division_error(self):
        self.assertIsNone(S.kinetic_fraction(0.0, 0.0))
        self.assertIsNone(S.kinetic_fraction(-1.0e-03, 1.0e-03))


if __name__ == '__main__':
    unittest.main()
