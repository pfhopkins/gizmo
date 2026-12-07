#!/usr/bin/env python3
"""Known-answer tests for ledger_compare: planted answers, never '> 0'.

Rule 4 of FREYA_BUILD_AND_VERIFY_RULES.md: a gate that cannot fail is not a gate. Each case
plants a number whose verdict is known in advance, including the real 2026-12-04 measurement.
"""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ledger_compare as lc


class TestRatio(unittest.TestCase):
    def test_both_zero_is_unity(self):
        self.assertEqual(lc.ratio(0.0, 0.0), 1.0)          # no SN on either side is agreement

    def test_one_sided_zero_is_infinite(self):
        self.assertEqual(lc.ratio(1.0e-3, 0.0), float('inf'))

    def test_orientation_free(self):
        self.assertAlmostEqual(lc.ratio(4.0, 2.0), 2.0)
        self.assertAlmostEqual(lc.ratio(2.0, 4.0), 2.0)

    def test_equal_values(self):
        self.assertAlmostEqual(lc.ratio(7.25e-5, 7.25e-5), 1.0)


class TestCompare(unittest.TestCase):
    # Uli's ruling, 2026-12-05: "report ratios, no verdict". There is no cross-code threshold,
    # so the only flags are SIGN and ONE_SIDED; a ratio is data.
    def flags(self, left, right, **kw):
        return {f[0]: f[4] for f in lc.compare(left, right,
                                               keys=tuple(set(left) | set(right)), **kw)}

    def ratios(self, left, right, **kw):
        return {f[0]: f[3] for f in lc.compare(left, right,
                                               keys=tuple(set(left) | set(right)), **kw)}

    def test_identical_ledgers_are_unflagged_and_report_unity(self):
        book = {'b_fb_wind': 7.4e-6, 'E_kin': 5.9e-6, 'E_th': 1.9e-5}
        self.assertEqual(set(self.flags(book, dict(book)).values()), {'-'})
        self.assertEqual(set(self.ratios(book, dict(book)).values()), {1.0})

    def test_the_real_wind_gap_is_reported_as_a_number_not_a_failure(self):
        # The measured 2026-12-04 pair. The 142x is a population difference (gku's cloud formed
        # more wind-phase stars), which is why it is reported and not judged -- Uli's ruling on
        # fixed populations, rule 11.
        gku = {'b_fb_wind': 1.0499e-03, 'E_kin': 1.3054e-04, 'E_th': 2.4470e-04}
        sd = {'b_fb_wind': 7.3996e-06, 'E_kin': 5.9418e-06, 'E_th': 1.9435e-05}
        self.assertEqual(set(self.flags(gku, sd).values()), {'-'})
        self.assertAlmostEqual(self.ratios(gku, sd)['b_fb_wind'], 141.887, places=2)
        self.assertAlmostEqual(self.ratios(gku, sd)['E_kin'], 21.970, places=2)

    def test_the_magnetic_pair_reports_its_real_ratio(self):
        # 9.91694e-05 / 8.87849e-05, measured. Under the old tol=1.5 this test asserted that an
        # 11.7% cross-code gap was ACCEPTABLE -- i.e. it pinned the invented bar as a spec.
        self.assertAlmostEqual(self.ratios({'E_mag': 9.91694e-05},
                                           {'E_mag': 8.87849e-05})['E_mag'], 1.1170, places=4)
        self.assertEqual(self.flags({'E_mag': 9.91694e-05}, {'E_mag': 8.87849e-05})['E_mag'], '-')

    def test_a_sign_flip_is_flagged_whatever_the_magnitude(self):
        self.assertEqual(self.flags({'E_th': 2.447e-04}, {'E_th': -2.447e-04})['E_th'], 'SIGN')
        self.assertEqual(self.flags({'E_th': 2.447e-04}, {'E_th': -9.9e-01})['E_th'], 'SIGN')

    def test_key_on_one_side_only_is_flagged(self):
        # a symbol present in one code and absent in the other is the port gap itself
        self.assertEqual(self.flags({'b_fb_wind': 1.0e-3}, {})['b_fb_wind'], 'ONE_SIDED')
        self.assertEqual(self.ratios({'b_fb_wind': 1.0e-3}, {})['b_fb_wind'], float('inf'))

    def test_sn_zero_on_both_is_not_flagged(self):
        # both 9.8 Myr clouds booked b_fb_sn = 0: agreement, not a missing key
        self.assertEqual(self.flags({'b_fb_sn': 0.0}, {'b_fb_sn': 0.0})['b_fb_sn'], '-')

    def test_zero_against_a_value_reports_inf_without_a_sign_flag(self):
        f = lc.compare({'b_fb_sn': 0.0}, {'b_fb_sn': 5.03e-3}, keys=('b_fb_sn',))[0]
        self.assertEqual((f[3], f[4]), (float('inf'), '-'))

    def test_compare_takes_no_tolerance_any_more(self):
        with self.assertRaises(TypeError):
            lc.compare({'E_th': 1.0}, {'E_th': 2.0}, keys=('E_th',), tol=1.5)


class SignErrors(unittest.TestCase):
    # A sign-flipped booking was read as perfect agreement until 2026-12-05: ratio() takes
    # absolute values, so +2.447e-04 against -2.447e-04 came back as 1.0 and reported `ok`.
    # A sign error is the most likely defect in a ported energy ledger.

    def test_a_sign_flip_is_a_failure_not_a_ratio_of_one(self):
        v = 2.4470e-04
        self.assertEqual(lc.ratio(v, -v), 1.0)            # the magnitude ratio cannot see it
        self.assertTrue(lc.signs_differ(v, -v))
        got = lc.compare({'b_fb_sn': v}, {'b_fb_sn': -v}, keys=('b_fb_sn',))
        self.assertEqual(got[0][4], 'SIGN')

    def test_same_sign_is_not_flagged(self):
        self.assertFalse(lc.signs_differ(1.0, 2.0))
        self.assertFalse(lc.signs_differ(-1.0, -2.0))

    def test_zero_against_a_value_is_not_a_sign_error(self):
        # that is the one-sided / inf case, which the ratio already reports
        self.assertFalse(lc.signs_differ(0.0, 1.0))
        self.assertFalse(lc.signs_differ(0.0, -1.0))

    def test_the_real_cooling_pair_keeps_its_sign(self):
        # both branches book cooling negative: -1.0499e-03 / -1.0478e-03, measured 2026-12-04
        self.assertFalse(lc.signs_differ(-1.0499e-03, -1.0478e-03))

    def test_the_default_key_list_is_what_the_cli_compares(self):
        # every other test passes its own keys=, so deleting a key from LEDGER_KEYS broke nothing
        self.assertIn('b_fb_sn', lc.LEDGER_KEYS)
        self.assertIn('b_fb_wind', lc.LEDGER_KEYS)
        got = lc.compare({'b_fb_sn': 1.0}, {'b_fb_sn': -1.0})       # no keys= : the default
        self.assertEqual([(g[0], g[4]) for g in got], [('b_fb_sn', 'SIGN')])


if __name__ == '__main__':
    unittest.main(verbosity=2)
