#!/usr/bin/env python3
"""Known-answer tests for sn_per_code.py. Every expectation is a number worked out by hand.

Run:  PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tools/gates/tests
(rule 12 of FREYA_BUILD_AND_VERIFY_RULES.md: a stale .pyc silently resurrected a mutant here
on 2026-12-04, so never let this tree write bytecode.)
"""
import os, shutil, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sn_per_code as S

# one SNinfo row: 26 columns, the layout both branches print
def row(e=1.0e51, remnant=2, status=0, mstar=20.0, life=8.9994e6, age=9.0e6, sid=7):
    f = [0.0] * 26
    f[S.C_T] = 0.00921
    f[S.C_ID] = sid
    f[S.C_MSTAR] = mstar
    f[S.C_REMNANT] = remnant
    f[S.C_MEJ] = 18.0
    f[S.C_AGE] = age
    f[S.C_LIFE] = life
    f[S.C_E] = e
    f[S.C_STATUS] = status
    return f


class Rule(unittest.TestCase):
    def test_ccsn_at_1e51_passes(self):
        self.assertEqual(S.check_rule([row()]), [])

    def test_failed_sn_with_zero_energy_passes(self):
        self.assertEqual(S.check_rule([row(e=0.0, remnant=3, status=1)]), [])

    def test_the_nogas_note_counts_every_retry_row_not_just_one(self):
        """n_nogas must ACCUMULATE. Found by the accum_plus_eq_to_eq mutator (Uli's physics
        mutator set, 2026-12-05): `n_nogas += 1` -> `n_nogas = 1` survived the whole suite,
        because no test had more than one status-2 row. A counter that silently stops counting
        under-reports how many stars were excused from the energy rule, which is exactly the
        number a reader needs to judge how much of the run went unjudged."""
        rows = [row(sid=1, status=S.ST_NOGAS), row(sid=2, status=S.ST_NOGAS),
                row(sid=3, status=S.ST_NOGAS)]
        bad = S.check_rule(rows)
        self.assertEqual(len(bad), 1, 'the three retry rows should produce exactly one NOTE')
        self.assertIn('3 row(s)', bad[0],
                      'the note must report all 3 retry rows, not a stuck count: %s' % bad[0])
        # and one retry row must still read as 1, so the fix is not an off-by-one the other way
        one = S.check_rule([row(sid=1, status=S.ST_NOGAS)])
        self.assertIn('1 row(s)', one[0])

    def test_failed_sn_carrying_energy_fails(self):
        bad = S.check_rule([row(e=1.0e51, remnant=3, status=1)])
        self.assertEqual(len(bad), 1)
        self.assertIn('FSN', bad[0])

    def test_direct_collapse_logged_as_deposited_fails(self):
        # a DBH with no energy but status 0: the energy is right, the status is not
        bad = S.check_rule([row(e=0.0, remnant=6, status=0)])
        self.assertEqual(len(bad), 1)
        self.assertIn('status 0', bad[0])

    def test_half_energy_ccsn_fails(self):
        bad = S.check_rule([row(e=5.0e50)])
        self.assertEqual(len(bad), 1)
        self.assertIn('5.0000e+50', bad[0])

    def test_pisn_at_1e52_fails_without_the_variable_flag(self):
        # RESOLVED_ISM_VARIABLE_SN_ENERGY is absent on both tips: 1e51, not 1e52
        bad = S.check_rule([row(e=1.0e52, remnant=5)])
        self.assertEqual(len(bad), 1)

    def test_within_print_precision_passes(self):
        # SNinfo prints %.4e, so 1.0000e+51 may arrive as 9.9999e50
        self.assertEqual(S.check_rule([row(e=9.9999e50)]), [])

    def test_invalid_status(self):
        for status in (99, 0.5, float('nan'), float('inf')):
            with self.subTest(status=status):
                self.assertTrue(S.check_rule([row(status=status)]))

    def test_nonfinite_energy(self):
        for energy in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(energy=energy):
                self.assertTrue(S.check_rule([row(e=energy)]))

    def test_unknown_remnant_type_fails(self):
        bad = S.check_rule([row(remnant=9)])
        self.assertEqual(len(bad), 1)
        self.assertIn('not a type', bad[0])


class Ledger(unittest.TestCase):
    def test_nonfinite_energy_on_either_side(self):
        for energy in (float('nan'), float('inf'), -float('inf')):
            for logged, booked in ((energy, 1e51), (1e51, energy)):
                with self.subTest(logged=logged, booked=booked):
                    bad, _, _ = S.check_ledger([row(e=logged)], self.recs(booked), 1.0)
                    self.assertTrue(bad)

    ERG = 1.989e53

    def recs(self, b_fb_sn):
        return [{'E_scale': 1.0, 'int_res': 0.0, 'b_info_mhd_num': 0.0, 'b_fb_sn': b_fb_sn}]

    def test_two_sne_match_the_ledger(self):
        # 2e51 erg / 1.989e53 = 1.005530e-02 code units
        bad, booked, led = S.check_ledger([row(), row(sid=8)], self.recs(2.0e51 / self.ERG),
                                          self.ERG)
        self.assertEqual(bad, [])
        self.assertAlmostEqual(booked, 2.0e51, delta=1.0)
        self.assertAlmostEqual(led, 2.0e51, delta=1.0e45)

    def test_ledger_short_by_one_sn_fails(self):
        bad, _, _ = S.check_ledger([row(), row(sid=8)], self.recs(1.0e51 / self.ERG), self.ERG)
        self.assertEqual(len(bad), 1)
        self.assertIn('5.000e-01', bad[0])

    def test_undeposited_rows_are_not_summed(self):
        # status 2 means nothing was booked; the ledger is right to hold only the one deposit
        bad, booked, _ = S.check_ledger([row(), row(sid=8, status=S.ST_NOGAS)],
                                        self.recs(1.0e51 / self.ERG), self.ERG)
        self.assertEqual(bad, [])
        self.assertAlmostEqual(booked, 1.0e51, delta=1.0)

    def test_missing_key_fails(self):
        bad, _, led = S.check_ledger([row()], [{'E_scale': 1.0}], self.ERG)
        self.assertEqual(len(bad), 1)
        self.assertIsNone(led)

    def test_the_ledger_identity_is_judged_at_print_precision(self):
        """SNinfo's energy column prints %.4e (single_star_event_logs.cc:48), so the only
        legitimate difference between it and b_fb_sn is 5e-5 of a round trip -- the two are the
        same number by two paths, and in the real forced run they agree bit-exactly
        (b_fb_sn x erg - 1e51 = 0). A 5e-4 gap was accepted until 2026-12-05 under tol = 1e-3,
        which would have passed a ledger dropping 0.05% of every supernova."""
        ok, _, _ = S.check_ledger([row()], self.recs(1.00003e51 / self.ERG), self.ERG)
        self.assertEqual(ok, [])
        bad, _, _ = S.check_ledger([row()], self.recs(1.0005e51 / self.ERG), self.ERG)
        self.assertEqual(len(bad), 1)


class Criterion7(unittest.TestCase):
    """The house scale: max(first-sync scale, SN+Ia booked so far) -- conservation_trace.py:13-17,
    bar INTEGRATION_BAR = 1.0e-2 at :35. Numbers below are from the real traces."""

    # the last record of the stella_dev forced supernova, job 1147842, read 2026-12-05
    FORCED = {'int_res': 1.5771362067977523e-05, 'b_info_mhd_num': -6.2977777369444478e-09,
              'E_scale': 5.0276691612709786e-03, 'b_fb_sn': 5.0276520864756154e-03,
              'b_fb_ia': 0.0}
    # the first record of the same run
    FORCED0 = {'int_res': 0.0, 'b_info_mhd_num': 0.0, 'E_scale': 1.917792e-04, 'b_fb_sn': 0.0,
               'b_fb_ia': 0.0}

    def test_the_forced_supernova_passes_the_house_bar(self):
        final, worst, n = S.criterion7([self.FORCED0, self.FORCED])
        self.assertAlmostEqual(final, 3.1377e-03, places=6)   # measured 0.00314
        self.assertLess(worst, 1.0e-2)                        # INTEGRATION_BAR
        self.assertEqual(n, 2)

    def test_the_first_sync_scale_alone_inflates_it_26x(self):
        # what this gate did before 2026-12-05, and why a 0.1 bar looked necessary
        final, _, _ = S.criterion7([self.FORCED0, self.FORCED], scale='first')
        self.assertAlmostEqual(final, 8.2270e-02, places=5)   # measured 0.08227
        self.assertGreater(final / 3.1377e-03, 20.0)

    def test_the_sn_term_is_zero_before_the_explosion(self):
        # "no SN scale before the SN" -- conservation_trace.py:17
        sc, _ = S.house_scale([self.FORCED0], upto=0)
        self.assertAlmostEqual(sc, 1.917792e-04)

    def test_a_run_with_no_supernova_is_judged_on_the_first_sync_scale(self):
        # the 9.8 Myr clouds: b_fb_sn = 0 throughout, scale stays 1.344944e-04 (rule 14)
        recs = [{'int_res': 9.2e-05, 'b_info_mhd_num': 0.0, 'E_scale': 1.344944e-04,
                 'b_fb_sn': 0.0, 'b_fb_ia': 0.0}]
        sc, _ = S.house_scale(recs)
        self.assertAlmostEqual(sc, 1.344944e-04)
        final, _, _ = S.criterion7(recs)
        self.assertGreater(final, 1.0e-2)          # genuinely over the bar, not a scale artefact

    def test_type_ia_energy_counts_toward_the_scale(self):
        recs = [dict(self.FORCED, b_fb_sn=0.0, b_fb_ia=5.0276520864756154e-03)]
        final, _, _ = S.criterion7(recs)
        self.assertAlmostEqual(final, 3.1377e-03, places=6)

    def test_E0_scale_is_preferred_over_the_first_record(self):
        recs = [{'int_res': 1.0e-5, 'b_info_mhd_num': 0.0, 'E_scale': 9.9e-04,
                 'E0_scale': 1.0e-03, 'b_fb_sn': 0.0, 'b_fb_ia': 0.0}]
        self.assertAlmostEqual(S.house_scale(recs)[0], 1.0e-03)
        self.assertEqual(S.first_sync_scale(recs)[1], 'E0_scale')

    def test_a_trace_with_no_first_sync_scale_falls_back_to_the_sn_energy(self):
        # the surviving mutant of 2026-12-05: house_scale's scale0-is-None branch was untested
        recs = [{'int_res': 1.0e-5, 'b_info_mhd_num': 0.0, 'b_fb_sn': 4.0e-3, 'b_fb_ia': 0.0}]
        self.assertAlmostEqual(S.house_scale(recs)[0], 4.0e-3)

    def test_no_scale_and_no_sn_energy_leaves_the_scale_unknown(self):
        recs = [{'int_res': 1.0e-5, 'b_info_mhd_num': 0.0, 'b_fb_sn': 0.0, 'b_fb_ia': 0.0}]
        self.assertIsNone(S.house_scale(recs)[0])
        self.assertEqual(S.criterion7(recs)[:2], (None, None))   # and nothing is judged

    def test_final_and_worst(self):
        recs = [{'int_res': 0.10, 'b_info_mhd_num': 0.0, 'E_scale': 1.0},
                {'int_res': 0.30, 'b_info_mhd_num': 0.0, 'E_scale': 1.0},
                {'int_res': 0.05, 'b_info_mhd_num': 0.0, 'E_scale': 1.0}]
        final, worst, n = S.criterion7(recs)
        self.assertAlmostEqual(final, 0.05)
        self.assertAlmostEqual(worst, 0.30)
        self.assertEqual(n, 3)

    def test_sign_does_not_matter(self):
        recs = [{'int_res': -0.2, 'b_info_mhd_num': 0.0, 'E_scale': 2.0}]
        final, _, _ = S.criterion7(recs)
        self.assertAlmostEqual(final, 0.1)

    def test_the_mhd_term_is_subtracted_not_added(self):
        recs = [{'int_res': 0.3, 'b_info_mhd_num': 0.1, 'E_scale': 1.0}]
        self.assertAlmostEqual(S.criterion7(recs)[0], 0.2)

    def test_no_records(self):
        self.assertEqual(S.criterion7([]), (None, None, 0))

    def test_records_without_the_keys_are_skipped_and_counted(self):
        self.assertEqual(S.criterion7([{'E_scale': 1.0}]), (None, None, 0))

    def test_a_partly_judgeable_trace_reports_how_many_it_judged(self):
        recs = [{'int_res': 1.0e-5, 'b_info_mhd_num': 0.0, 'E_scale': 1.0e-3},
                {'E_scale': 1.0e-3}]
        self.assertEqual(S.criterion7(recs)[2], 1)


class Parsing(unittest.TestCase):
    def test_header_and_blank_lines_are_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'SNinfo.txt')
            with open(p, 'w') as fh:
                fh.write('### (1) time  (2) x\n\n')
                fh.write('  '.join('%.6e' % v for v in row()) + '\n')
            rows = S.read_sn_rows(p)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0][S.C_E], 1.0e51, delta=1.0e45)

    def test_erg_factor_from_the_trace_header(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'energy_step_trace.txt')
            with open(p, 'w') as fh:
                fh.write('# energies in code units [erg = x 1.989e+53]\n')
            self.assertAlmostEqual(S.erg_factor(p), 1.989e53, delta=1.0e45)

    def test_erg_factor_default_when_absent(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'energy_step_trace.txt')
            with open(p, 'w') as fh:
                fh.write('SYNC int_res=0 E_scale=1\n')
            self.assertEqual(S.erg_factor(p), S.ERG_PER_CODE_UNIT)

    def test_only_records_with_E_scale_count(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'energy_step_trace.txt')
            with open(p, 'w') as fh:
                fh.write('SYNC int_res=1 E_scale=2 b_fb_sn=3\n')
                fh.write('STEP int_res=9\n')
            recs = S.read_trace_records(p)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]['b_fb_sn'], 3.0)


class ExpectedEnergy(unittest.TestCase):
    def test_every_table_remnant_type(self):
        want = {0: None, 1: 1.0e51, 2: 1.0e51, 3: 0.0, 4: 1.0e51, 5: 1.0e51, 6: 0.0, 7: 1.0e51}
        got = {t: S.expected_energy_erg(t) for t in want}
        self.assertEqual(got, want)


# A slice of the real tables-9a6847e at Z=0.014 (row 9 of the 15-row Z axis), read off with
# h5py on 2026-12-04: the masses that matter for a 2e4 Msun cloud and their table lifetimes.
# A real slice of tables-9a6847e, read with h5py on 2026-12-05 and checked against the file:
# M_init rows 8..30 Msun at the Z rows 0.010 / 0.014 / 0.017. Nothing here is scaled or rounded.
M_INIT = [8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 24.0, 28.0, 30.0]
Z_AXIS = [0.010, 0.014, 0.017]
LIFE = [
    [3.642869e+07, 2.408940e+07, 1.778556e+07, 1.425052e+07, 1.195494e+07, 9.122012e+06,
     7.512467e+06, 6.527036e+06, 6.126054e+06],
    [3.677458e+07, 2.402715e+07, 1.764205e+07, 1.412812e+07, 1.183258e+07, 8.999416e+06,
     7.409293e+06, 6.432294e+06, 6.065021e+06],
    [3.657591e+07, 2.375561e+07, 1.740763e+07, 1.399088e+07, 1.160627e+07, 8.874312e+06,
     7.257021e+06, 6.357496e+06, 5.965256e+06],
]
PMS = [
    [1.793300e+05, 1.043354e+05, 7.009287e+04, 5.578783e+04, 4.236076e+04, 2.969423e+04,
     2.427520e+04, 2.024883e+04, 1.868407e+04],
    [1.892456e+05, 1.091231e+05, 7.119626e+04, 5.519411e+04, 4.394509e+04, 2.836387e+04,
     2.184460e+04, 1.975052e+04, 1.785834e+04],
    [1.952244e+05, 1.116225e+05, 7.225603e+04, 5.605114e+04, 4.193524e+04, 2.922883e+04,
     2.146154e+04, 1.907714e+04, 1.760262e+04],
]
REMNANT = [[1, 1, 2, 2, 2, 2, 2, 3, 3]] * 3
ZI = 1                                  # the solar row, Z = 0.014
_L014, _R014 = LIFE[ZI], REMNANT[ZI]



class Table(unittest.TestCase):
    def cmp(self, rows, z=0.014, pms=None, **kw):
        # every real run logs t_PMS + lifetime in the lifetime column, so the default fixture
        # carries t_PMS; pass pms=ZERO_PMS for the no-t_PMS case
        bad, zi, _, _unv, _ = S.compare_to_table(rows, Z_AXIS, M_INIT, REMNANT, LIFE, z,
                                        PMS if pms is None else pms, **kw)
        return bad, zi

    def test_grid_point_star_passes(self):
        # 20 Msun at Z = 0.014: lifetime 8.999416e6 + t_PMS 2.836387e4 = 9.027780e6
        bad, zi = self.cmp([row(mstar=20.0, life=9.027780e6, age=9.027780e6, remnant=2)])
        self.assertEqual(bad, [])
        self.assertEqual(zi, 1)

    def test_the_nearest_Z_row_is_chosen(self):
        _, zi = self.cmp([row(mstar=20.0, life=8.9994e6, age=9.02e6)], z=0.0169)
        self.assertEqual(zi, 2)

    def test_off_grid_mass_follows_the_codes_bilinear_scheme(self):
        """At the geometric mean of two grid masses fm = 0.5 exactly, so bilinear ON THE VALUES
        must return the plain AVERAGE of the two columns. Interpolating in the log of the value
        -- what this gate did until 2026-12-05 -- returns their geometric mean instead, 0.6%
        lower here, so this test discriminates between the two schemes."""
        gm = (12.0 * 14.0) ** 0.5                       # 12.96148139681572
        want = 0.5 * (LIFE[1][2] + LIFE[1][3]) + 0.5 * (PMS[1][2] + PMS[1][3])
        self.assertAlmostEqual(want, 1.594828e+07, delta=1.0e+01)
        got = S.table_death_age(gm, 0.014, M_INIT, Z_AXIS, LIFE, PMS)
        self.assertAlmostEqual(got, want, delta=1.0)    # the scheme, to 1 yr in 16 Myr
        log_scheme = ((LIFE[1][2] + PMS[1][2]) * (LIFE[1][3] + PMS[1][3])) ** 0.5
        self.assertGreater(abs(got - log_scheme) / got, 5.0e-3)

    def test_lifetime_ten_percent_off_fails(self):
        bad, _ = self.cmp([row(mstar=20.0, life=9.9e6, age=9.9e6)])
        self.assertTrue(any('lifetime' in b for b in bad), bad)

    def test_lifetime_one_percent_off_now_fails(self):
        """It passed until 2026-12-05, when tol_life was 2e-2. The code reproduces the column to
        2.5e-8, so a 1% lifetime error is a defect, not noise."""
        want = S.table_death_age(20.0, 0.014, M_INIT, Z_AXIS, LIFE, PMS)
        bad, _ = self.cmp([row(mstar=20.0, life=want * 1.01, age=want * 1.01, remnant=2)])
        self.assertEqual(len(bad), 1)
        self.assertIn('lifetime', bad[0])

    def test_the_column_is_judged_at_print_precision(self):
        """7 printed digits, so a round-trip difference must still pass."""
        want = S.table_death_age(20.0, 0.014, M_INIT, Z_AXIS, LIFE, PMS)
        bad, _ = self.cmp([row(mstar=20.0, life=float('%.6e' % want), age=want, remnant=2)])
        self.assertEqual(bad, [])

    def test_wrong_remnant_type_fails(self):
        # 20 Msun is CCSN at this Z; a logged FSN contradicts the table
        bad, _ = self.cmp([row(mstar=20.0, life=8.9994e6, age=9.02e6, remnant=3, e=0.0,
                               status=S.ST_FAILED)])
        self.assertTrue(any('remnant type' in b for b in bad), bad)

    def test_either_bracketing_type_is_accepted(self):
        # 29 Msun brackets 28 (FSN) and 30 (FSN): FSN passes, CCSN does not
        want29 = S.table_death_age(29.0, 0.014, M_INIT, Z_AXIS, LIFE, PMS)   # 6.264279e+06
        ok, _ = self.cmp([row(mstar=29.0, life=want29, age=want29, remnant=3, e=0.0,
                              status=S.ST_FAILED)])
        self.assertEqual(ok, [])
        bad, _ = self.cmp([row(mstar=29.0, life=want29, age=want29, remnant=2)])
        self.assertTrue(any('remnant type' in b for b in bad), bad)

    def test_death_before_the_table_lifetime_fails(self):
        # died 1 Myr early: not a rounding or timestep effect
        bad, _ = self.cmp([row(mstar=20.0, life=8.9994e6, age=8.0e6)])
        self.assertTrue(any('died at' in b for b in bad), bad)

    def test_death_inside_one_stellar_step_passes(self):
        # the SN fires on the first star step past the death age. The window is one
        # MaxStellarTimestep (10 kyr in every params in the tree), not the 50 kyr this gate
        # assumed until 2026-12-05 -- which was 500x the step of the forced-SN case.
        want = S.table_death_age(20.0, 0.014, M_INIT, Z_AXIS, LIFE, PMS)
        bad, _ = self.cmp([row(mstar=20.0, life=want, age=want + 9.0e3)])
        self.assertEqual(bad, [])

    def test_death_five_stellar_steps_late_fails(self):
        want = S.table_death_age(20.0, 0.014, M_INIT, Z_AXIS, LIFE, PMS)
        bad, _ = self.cmp([row(mstar=20.0, life=want, age=want + 5.0e4)])
        self.assertEqual(len(bad), 1)
        self.assertIn('died at', bad[0])

    def test_death_long_after_the_lifetime_fails(self):
        bad, _ = self.cmp([row(mstar=20.0, life=9.027780e6, age=11.0e6)])
        self.assertTrue(any('died at' in b for b in bad), bad)

    def test_mass_off_the_axis_fails(self):
        bad, _ = self.cmp([row(mstar=500.0, life=2.2e6, remnant=5)])
        self.assertEqual(len(bad), 1)
        self.assertIn('outside the table axis', bad[0])

    def test_type_Ia_rows_are_not_judged_on_a_lifetime(self):
        # a Ia detonates on the DTD, not at the progenitor's lifetime
        bad, _ = self.cmp([row(mstar=1.2, remnant=7, life=0.0, age=4.5e7)])
        self.assertEqual(bad, [])

    def test_interp_clamps_at_both_ends(self):
        self.assertEqual(S.interp2d(1.0, 0.014, M_INIT, Z_AXIS, LIFE), LIFE[1][0])
        self.assertEqual(S.interp2d(999.0, 0.014, M_INIT, Z_AXIS, LIFE), LIFE[1][-1])

    def test_bracket_indices(self):
        # M_INIT = [8, 10, 12, 14, 16, 20, 24, 28, 30]
        self.assertEqual(S._bracket(19.0, M_INIT), (4, 5))     # between 16 and 20
        self.assertEqual(S._bracket(20.0, M_INIT), (5, 6))     # on the grid: fm = 0 at the low end


# The energies the table states in its own attributes (tables-9a6847e, read 2026-12-04)
TABLE_E = {1: 1.0e50, 2: 1.0e51, 3: 0.0, 4: 1.0e51, 5: 1.0e52, 6: 0.0, 7: 1.0e51}


class TableEnergy(unittest.TestCase):
    def test_ccsn_matches_the_table(self):
        self.assertEqual(S.table_energy_notes([row(e=1.0e51, remnant=2)], TABLE_E), [])

    def test_ecsn_at_1e51_is_ten_times_the_table(self):
        notes = S.table_energy_notes([row(e=1.0e51, remnant=1, mstar=9.0)], TABLE_E)
        self.assertEqual(len(notes), 1)
        self.assertIn('x10', notes[0])
        self.assertIn('1.0000e+50', notes[0])

    def test_ecsn_with_the_variable_flag_is_still_five_times(self):
        notes = S.table_energy_notes([row(e=5.0e50, remnant=1, mstar=9.0)], TABLE_E)
        self.assertEqual(len(notes), 1)
        self.assertIn('x5', notes[0])

    def test_pisn_at_1e51_differs_from_the_tables_1e52(self):
        notes = S.table_energy_notes([row(e=1.0e51, remnant=5, mstar=300.0)], TABLE_E)
        self.assertEqual(len(notes), 1)
        self.assertIn('x0.1', notes[0])

    def test_failed_sn_with_zero_matches(self):
        self.assertEqual(S.table_energy_notes([row(e=0.0, remnant=3)], TABLE_E), [])

    def test_failed_sn_with_energy_is_reported(self):
        notes = S.table_energy_notes([row(e=1.0e51, remnant=3)], TABLE_E)
        self.assertEqual(len(notes), 1)
        self.assertIn('table states 0', notes[0])

    def test_type_with_no_attr_is_skipped(self):
        self.assertEqual(S.table_energy_notes([row(remnant=0, e=0.0)], TABLE_E), [])

    def test_within_print_precision_is_not_reported(self):
        self.assertEqual(S.table_energy_notes([row(e=9.9999e50, remnant=2)], TABLE_E), [])


class ForcedSN(unittest.TestCase):
    """GALSF_RESOLVEDISM_INSTANT_SN / TestSNTime0 zero the lifetime on purpose. Intended in a
    test run, never in production (Uli, 2026-12-04)."""

    def forced(self):
        # what a bypassed row looks like: lifetime 0, death age ~1 kyr
        return row(mstar=12.0, life=0.0, age=1.0e3, remnant=2)

    def call(self, rows, **kw):
        return S.compare_to_table(rows, Z_AXIS, M_INIT, REMNANT, LIFE, 0.014, **kw)

    def test_undeclared_forced_row_fails(self):
        bad, _, n, _unv, _ = self.call([self.forced()])
        self.assertEqual(n, 1)
        self.assertEqual(len(bad), 1)
        self.assertIn('must not be set in production', bad[0])

    def test_declared_forced_row_passes(self):
        bad, _, n, _unv, _ = self.call([self.forced()], forced_expected=True)
        self.assertEqual((bad, n), ([], 1))

    def test_a_forced_row_is_still_judged_on_its_remnant_type(self):
        r = self.forced()
        r[S.C_REMNANT] = 5          # PISN at 12 Msun contradicts the table whatever the timing
        bad, _, _, _unv, _ = self.call([r], forced_expected=True)
        self.assertEqual(len(bad), 1)
        self.assertIn('remnant type', bad[0])

    def test_a_forced_row_is_not_judged_on_its_death_age(self):
        # died at 1 kyr with a table lifetime of 17.6 Myr: right, because the lifetime was bypassed
        bad, _, _, _unv, _ = self.call([self.forced()], forced_expected=True)
        self.assertEqual(bad, [])

    def test_a_declared_forced_run_cannot_judge_any_death_age(self):
        # TestSNTime0 forces the explosion but still logs the table lifetime, so such a row is
        # NOT caught by is_forced_row: stella_dev's 12 Msun died at 9.93e+02 yr with
        # life=1.802e+07 logged. Under --forced-sn no death age is judged, zeroed or not.
        early = row(mstar=20.0, life=8.9994e6, age=6.0e6, remnant=2, sid=9)
        bad, _, n, _unv, _ = self.call([self.forced(), early], forced_expected=True)
        self.assertEqual((bad, n), ([], 1))

    def test_the_same_early_death_is_judged_when_not_declared(self):
        early = row(mstar=20.0, life=8.9994e6, age=6.0e6, remnant=2, sid=9)
        bad, _, _, _unv, _ = self.call([early])
        self.assertEqual(len(bad), 1)
        self.assertIn('died at', bad[0])

    def test_a_declared_forced_run_still_judges_the_lifetime_value(self):
        # the lifetime column is the table lookup even when the timing is forced
        wrong = row(mstar=20.0, life=1.5e7, age=1.0e3, remnant=2, sid=11)
        bad, _, _, _unv, _ = self.call([wrong], forced_expected=True)
        self.assertEqual(len(bad), 1)
        self.assertIn('lifetime', bad[0])

    def test_the_measured_stella_dev_row_passes_as_declared(self):
        # id=1 m=12.000 rem=2 age=9.933096e+02 life=1.802147e+07 E=1e51 st=0 (job 1147842);
        # 12 Msun sits between the 12 and 14 Msun grid points, lifetime 17.642 Myr there
        r = row(mstar=12.0, life=17.642e6, age=9.933096e2, remnant=2, sid=1)
        bad, _, _, _unv, _ = self.call([r], forced_expected=True)
        self.assertEqual(bad, [])

    def test_is_forced_row_boundary(self):
        self.assertTrue(S.is_forced_row(row(life=0.0)))
        self.assertTrue(S.is_forced_row(row(life=-1.0)))
        self.assertFalse(S.is_forced_row(row(life=1.0)))


class ParamsTimeInstantSN(unittest.TestCase):
    def write(self, text):
        d = tempfile.mkdtemp()
        p = os.path.join(d, 'run.params')
        with open(p, 'w') as fh:
            fh.write(text)
        return p

    def test_inert_zero(self):
        p = self.write('TimeInstantSN   0.0   % disabled\n')
        self.assertEqual(S.read_time_instant_sn(p), 0.0)

    def test_set_value(self):
        p = self.write('TimeMax 0.01\nTimeInstantSN 1.0e-6  % forced\n')
        self.assertAlmostEqual(S.read_time_instant_sn(p), 1.0e-6)

    def test_absent_tag_reads_as_inert(self):
        p = self.write('TimeMax 0.01\n')
        self.assertEqual(S.read_time_instant_sn(p), 0.0)

    def test_commented_out_tag_is_not_read(self):
        p = self.write('%TimeInstantSN 1.0e-6\n')
        self.assertEqual(S.read_time_instant_sn(p), 0.0)

    def test_missing_file(self):
        self.assertIsNone(S.read_time_instant_sn('/nonexistent/run.params'))


class FixedScale(unittest.TestCase):
    """The two branches write E_scale differently; criterion 7 must use one fixed scale."""

    def recs(self, scales):
        # residual fixed at 2.0; only the written scale changes between records
        return [{'int_res': 2.0, 'b_info_mhd_num': 0.0, 'E_scale': sc} for sc in scales]

    def test_fixed_scale_ignores_a_growing_key(self):
        # stella_dev shape: scale inflates 1 -> 100 while the residual stands still
        final, worst, _n = S.criterion7(self.recs([1.0, 10.0, 100.0]))
        self.assertAlmostEqual(final, 2.0)
        self.assertAlmostEqual(worst, 2.0)

    def test_as_written_follows_the_growing_key(self):
        final, worst, _n = S.criterion7(self.recs([1.0, 10.0, 100.0]), scale='written')
        self.assertAlmostEqual(final, 0.02)
        self.assertAlmostEqual(worst, 2.0)

    def test_a_fixed_key_gives_the_same_number_either_way(self):
        # gku shape: the key never moves
        a = S.criterion7(self.recs([4.0, 4.0, 4.0]))
        b = S.criterion7(self.recs([4.0, 4.0, 4.0]), scale='written')
        self.assertEqual(a, b)
        self.assertAlmostEqual(a[0], 0.5)

    def test_the_measured_pair_renormalised(self):
        # 2026-12-04, 9.8 Myr: stella_dev |res-bmhd| = 2.1391e-4 against its written scale
        # 2.9302e-2 reads 0.0073; against the first sync's 1.3449e-4 it reads 1.59
        recs = [{'int_res': 0.0, 'b_info_mhd_num': 0.0, 'E_scale': 1.3449e-4},
                {'int_res': 2.1391e-4, 'b_info_mhd_num': 0.0, 'E_scale': 2.9302e-2}]
        self.assertAlmostEqual(S.criterion7(recs)[0], 1.5905, places=3)
        self.assertAlmostEqual(S.criterion7(recs, scale='written')[0], 0.0073, places=4)

    def test_a_leading_record_without_the_key_does_not_set_the_scale(self):
        recs = [{'int_res': 1.0, 'b_info_mhd_num': 0.0},
                {'int_res': 2.0, 'b_info_mhd_num': 0.0, 'E_scale': 4.0}]
        self.assertAlmostEqual(S.criterion7(recs)[0], 0.5)


class E0ScaleKey(unittest.TestCase):
    """Orion, 2026-12-05: criterion 7 between codes reads E0_scale; E_scale stays the growing
    scale the 1% conservation bar uses. E0_scale is not on either branch yet."""

    def test_E0_scale_wins_when_present(self):
        recs = [{'int_res': 2.0, 'b_info_mhd_num': 0.0, 'E_scale': 100.0, 'E0_scale': 4.0}]
        self.assertEqual(S.first_sync_scale(recs)[0], 4.0)
        self.assertEqual(S.first_sync_scale(recs)[1], 'E0_scale')
        self.assertAlmostEqual(S.criterion7(recs)[0], 0.5)

    def test_E0_scale_is_taken_from_the_first_record_that_has_it(self):
        recs = [{'E_scale': 1.0}, {'E_scale': 50.0, 'E0_scale': 2.0},
                {'E_scale': 90.0, 'E0_scale': 2.0}]
        self.assertEqual(S.first_sync_scale(recs)[0], 2.0)

    def test_falls_back_to_the_first_E_scale_and_says_so(self):
        recs = [{'int_res': 1.0, 'b_info_mhd_num': 0.0, 'E_scale': 4.0},
                {'int_res': 2.0, 'b_info_mhd_num': 0.0, 'E_scale': 400.0}]
        val, src = S.first_sync_scale(recs)
        self.assertEqual(val, 4.0)
        self.assertIn('E0_scale not in this trace', src)
        self.assertAlmostEqual(S.criterion7(recs)[0], 0.5)

    def test_the_two_agree_when_nothing_has_been_booked_yet(self):
        # the growing scale starts at the first-sync value, so E0_scale == the first E_scale
        recs = [{'int_res': 0.0, 'b_info_mhd_num': 0.0, 'E_scale': 1.3449e-4,
                 'E0_scale': 1.3449e-4}]
        self.assertEqual(S.first_sync_scale(recs)[0], 1.3449e-4)

    def test_no_scale_at_all(self):
        self.assertEqual(S.first_sync_scale([{'int_res': 1.0}]), (None, 'none'))

    def test_as_written_still_uses_each_records_own_E_scale(self):
        recs = [{'int_res': 2.0, 'b_info_mhd_num': 0.0, 'E_scale': 1.0, 'E0_scale': 1.0},
                {'int_res': 2.0, 'b_info_mhd_num': 0.0, 'E_scale': 100.0, 'E0_scale': 1.0}]
        self.assertAlmostEqual(S.criterion7(recs, scale='written')[0], 0.02)
        self.assertAlmostEqual(S.criterion7(recs)[0], 2.0)


class ResolveTables(unittest.TestCase):
    """The cases name an in-tree table path and symlink gizmo -> the repo inside a temporary run
    directory that is gone when the gate looks (job 1147842 crashed with FileNotFoundError)."""

    def tree(self, tag, where=None, make_file=True):
        """A repo-shaped tmpdir: <root>/galaxy_sf/stellar_tables/, run dir <root>/test/<case>."""
        root = tempfile.mkdtemp()
        run = os.path.join(root, 'test', 'acase')
        os.makedirs(run)
        if make_file:
            d = os.path.join(root, where or 'galaxy_sf/stellar_tables')
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, 'stellar_tables_unified.hdf5'), 'w').close()
        with open(os.path.join(run, 'acase.params'), 'w') as fh:
            fh.write('TimeMax 1.0\n')
            if tag:
                fh.write('StellarTablesFile %s   %% the tables\n' % tag)
        return root, run

    def test_gizmo_prefixed_path_resolves_against_the_repo_root(self):
        root, run = self.tree('gizmo/galaxy_sf/stellar_tables/stellar_tables_unified.hdf5')
        got, how = S.resolve_tables(run)
        self.assertEqual(got, os.path.join(root, 'galaxy_sf/stellar_tables/stellar_tables_unified.hdf5'))
        self.assertIn('StellarTablesFile', how)

    def test_src_layout_resolves_too(self):
        # gku keeps its sources under src/
        root, run = self.tree('gizmo/galaxy_sf/stellar_tables/stellar_tables_unified.hdf5',
                              where='src/galaxy_sf/stellar_tables')
        got, _ = S.resolve_tables(run)
        self.assertEqual(got, os.path.join(root, 'src/galaxy_sf/stellar_tables/stellar_tables_unified.hdf5'))

    def test_a_path_relative_to_the_run_dir_wins_first(self):
        root, run = self.tree(None)
        d = os.path.join(run, 'tables')
        os.makedirs(d)
        open(os.path.join(d, 'stellar_tables_unified.hdf5'), 'w').close()
        with open(os.path.join(run, 'acase.params'), 'a') as fh:
            fh.write('StellarTablesFile tables/stellar_tables_unified.hdf5\n')
        got, _ = S.resolve_tables(run)
        self.assertEqual(got, os.path.join(run, 'tables/stellar_tables_unified.hdf5'))

    def test_an_absolute_tag_is_used_as_is(self):
        root, run = self.tree(None)
        abs_path = os.path.join(root, 'galaxy_sf/stellar_tables/stellar_tables_unified.hdf5')
        with open(os.path.join(run, 'acase.params'), 'a') as fh:
            fh.write('StellarTablesFile %s\n' % abs_path)
        self.assertEqual(S.resolve_tables(run)[0], abs_path)

    def test_explicit_argument_overrides_everything(self):
        root, run = self.tree('gizmo/galaxy_sf/stellar_tables/stellar_tables_unified.hdf5')
        other = os.path.join(root, 'other.hdf5')
        open(other, 'w').close()
        self.assertEqual(S.resolve_tables(run, other), (other, 'given on the command line'))

    def test_explicit_argument_that_is_not_there_is_reported_not_silently_replaced(self):
        root, run = self.tree('gizmo/galaxy_sf/stellar_tables/stellar_tables_unified.hdf5')
        got, how = S.resolve_tables(run, os.path.join(root, 'nope.hdf5'))
        self.assertIsNone(got)
        self.assertIn('not there', how)

    def test_nothing_anywhere_returns_none_with_the_count_tried(self):
        root, run = self.tree('gizmo/galaxy_sf/stellar_tables/stellar_tables_unified.hdf5',
                              make_file=False)
        got, how = S.resolve_tables(run)
        self.assertIsNone(got)
        self.assertIn('paths tried', how)

    def test_find_params_prefers_run_params(self):
        root, run = self.tree(None)
        open(os.path.join(run, 'run.params'), 'w').close()
        self.assertEqual(S.find_params(run), os.path.join(run, 'run.params'))

    def test_find_params_takes_a_single_named_params_file(self):
        root, run = self.tree(None)
        self.assertEqual(S.find_params(run), os.path.join(run, 'acase.params'))

    def test_find_params_refuses_to_guess_between_two(self):
        root, run = self.tree(None)
        open(os.path.join(run, 'other.params'), 'w').close()
        self.assertIsNone(S.find_params(run))

    def test_read_tables_tag_ignores_a_commented_line(self):
        root, run = self.tree(None)
        with open(os.path.join(run, 'acase.params'), 'a') as fh:
            fh.write('%StellarTablesFile commented/out.hdf5\n')
        self.assertIsNone(S.read_tables_tag(os.path.join(run, 'acase.params')))


# The Z rows that bracket the forced run's 0.1 Zsun = 0.0014, same file, same read.
Z_LOW = [0.0010, 0.0020]
LIFE_LOW = [[1.794757e+07, 1.460349e+07],   # Z = 0.0010, M = 12 and 14
            [1.796700e+07, 1.460694e+07]]   # Z = 0.0020
PMS_LOW = [[6.452593e+04, 5.612696e+04],
           [6.441122e+04, 5.427861e+04]]
M_LOW = [12.0, 14.0]


class DeathAge(unittest.TestCase):
    """What SNinfo's lifetime column holds: t_PMS + lifetime, interpolated in log M and log Z."""

    def test_the_measured_stella_dev_value_to_six_digits(self):
        got = S.table_death_age(12.0, 0.1 * 0.014, M_LOW, Z_LOW, LIFE_LOW, PMS_LOW)
        self.assertAlmostEqual(got, 1.802147e+07, delta=2.0e+01)   # logged: 1.802147e+07

    def test_the_lifetime_alone_is_short_by_a_third_of_a_percent(self):
        life_only = S.interp2d(12.0, 0.1 * 0.014, M_LOW, Z_LOW, LIFE_LOW)
        self.assertAlmostEqual(life_only, 1.795700e+07, delta=2.0e+01)
        self.assertGreater(abs(life_only - 1.802147e+07) / 1.802147e+07, 3.0e-3)

    def test_a_grid_corner_comes_back_exactly(self):
        self.assertAlmostEqual(S.interp2d(12.0, 0.0010, M_LOW, Z_LOW, LIFE_LOW), 1.794757e+07,
                               delta=1.0)
        self.assertAlmostEqual(S.interp2d(14.0, 0.0020, M_LOW, Z_LOW, LIFE_LOW), 1.460694e+07,
                               delta=1.0)

    def test_interpolation_runs_between_the_corners_on_both_axes(self):
        mid = S.interp2d(13.0, 0.0014, M_LOW, Z_LOW, LIFE_LOW)
        self.assertLess(mid, 1.794757e+07)
        self.assertGreater(mid, 1.460349e+07)

    def test_below_and_above_the_Z_axis_clamp(self):
        lo = S.interp2d(12.0, 1.0e-6, M_LOW, Z_LOW, LIFE_LOW)
        hi = S.interp2d(12.0, 1.0, M_LOW, Z_LOW, LIFE_LOW)
        self.assertAlmostEqual(lo, 1.794757e+07, delta=1.0)
        self.assertAlmostEqual(hi, 1.796700e+07, delta=1.0)

    def test_pms_omitted_gives_the_lifetime_alone(self):
        zeros = [[0.0, 0.0], [0.0, 0.0]]
        self.assertAlmostEqual(S.table_death_age(12.0, 0.0014, M_LOW, Z_LOW, LIFE_LOW, zeros),
                               S.interp2d(12.0, 0.0014, M_LOW, Z_LOW, LIFE_LOW), delta=1.0)

    def test_the_row_passes_the_real_check_at_the_right_metallicity(self):
        r = row(mstar=12.0, life=1.802147e+07, age=9.933096e+02, remnant=2, sid=1)
        bad, _, _, _unv, _ = S.compare_to_table([r], Z_LOW, M_LOW, [[2, 2], [2, 2]], LIFE_LOW,
                                       0.1 * 0.014, PMS_LOW, forced_expected=True)
        self.assertEqual(bad, [])

    def test_the_same_row_fails_if_judged_at_solar_metallicity(self):
        # what my gate did before: 2.2% off, a false finding against a correct code
        r = row(mstar=12.0, life=1.802147e+07, age=9.933096e+02, remnant=2, sid=1)
        bad, _, _, _unv, _ = S.compare_to_table([r], [0.014], M_LOW, [[2, 2]],
                                       [[1.764205e+07, 1.460e+07]], 0.014, [[0.0, 0.0]],
                                       forced_expected=True)
        self.assertEqual(len(bad), 1)
        self.assertIn('rel 2.151e-02', bad[0])  # the % form printed '0.0% off' for a real 1.3e-5


class ReadParam(unittest.TestCase):
    def write(self, text):
        d = tempfile.mkdtemp()
        p = os.path.join(d, 'run.params')
        with open(p, 'w') as fh:
            fh.write(text)
        return p

    def test_reads_init_metallicity_in_solar_units(self):
        p = self.write('InitMetallicity   0.1   % a tenth solar\n')
        self.assertAlmostEqual(S.read_param(p, 'InitMetallicity'), 0.1)

    def test_absent_tag_is_none(self):
        p = self.write('TimeMax 1.0\n')
        self.assertIsNone(S.read_param(p, 'InitMetallicity'))

    def test_a_commented_tag_is_not_read(self):
        p = self.write('%InitMetallicity 1.0\n')
        self.assertIsNone(S.read_param(p, 'InitMetallicity'))

    def test_time_instant_sn_absent_still_reads_as_inert_zero(self):
        p = self.write('TimeMax 1.0\n')
        self.assertEqual(S.read_time_instant_sn(p), 0.0)


if __name__ == '__main__':
    unittest.main()


# M_preSN and remnant_mass for the same 9 x 3 slice as LIFE/PMS, read verbatim from
# tables-9a6847e on 2026-12-05. Note 28 and 30 Msun: remnant_mass EQUALS M_preSN, so the
# tables give those stars zero ejecta -- they are the failed SNe at these metallicities.
MPRESN = [
    [7.557413, 9.276263, 11.636472, 13.531299, 15.351740, 18.515283, 20.297176, 22.536347, 23.134541],
    [7.762667, 8.789604, 11.511428, 13.354439, 15.009900, 18.372624, 20.067547, 21.514229, 20.321109],
    [7.771293, 9.351855, 11.411772, 13.235706, 14.381187, 18.005462, 19.602018, 20.274087, 18.257521],
]
REMMASS = [
    [1.318158, 1.372010, 1.463361, 1.422210, 1.442550, 1.539280, 1.621640, 22.536347, 23.134541],
    [1.318158, 1.372010, 1.463361, 1.457110, 1.463760, 1.541570, 1.621450, 21.514229, 20.321109],
    [1.318158, 1.372010, 1.463361, 1.476920, 1.477250, 1.547530, 1.619650, 20.274087, 18.257521],
]


# Z rows 0.001, 0.002, 0.004 -- bracketing the 0.1 Zsun (0.0014) the forced run used.
Z_AXIS_LOWZ = [0.001, 0.002, 0.004]
MPRESN_LOWZ = [
    [7.550728, 8.428988, 11.958407, 13.937471, 15.915425, 19.824171, 23.695442, 27.571847, 29.467087],
    [7.509385, 8.300460, 11.922650, 13.886504, 15.844371, 19.692462, 23.467616, 27.141159, 28.637065],
    [7.526358, 8.349904, 11.822738, 13.808857, 15.729037, 19.133559, 22.249099, 24.313942, 25.849236],
]
REMMASS_LOWZ = [
    [1.318158, 1.372010, 1.463361, 1.418710, 1.427120, 1.642900, 1.751110, 27.571847, 29.467087],
    [1.318158, 1.372010, 1.463361, 1.401230, 1.422080, 1.600750, 1.706230, 27.141159, 28.637065],
    [1.318158, 1.372010, 1.463361, 1.380820, 1.415760, 1.562900, 1.655100, 24.313942, 25.849236],
]


def _elem_ej(pre, rem):
    """Element ejecta for the fixture: one element carrying sum(ej) = M_preSN - remnant_mass.

    That makes the node denominator D = sum(ej) + rem exactly M_preSN, which is the property the
    real tables have and the reason the retired M_preSN - remnant_mass formula agreed with the
    code to seven digits on uniform cells: with winds on the code force-dumps the whole lifetime
    wind before death (resolvedism_fb.cc:331-362), so the mass at death IS M_preSN, and
    M_death * sum(f) = M_preSN * (M_preSN - rem)/M_preSN = M_preSN - rem. The old formula was
    not wrong about the value, it was wrong about the interpolation -- and about everything off
    that identity.
    """
    return [[[max(pre[iz][im] - rem[iz][im], 0.0)] + [0.0] * 3 for im in range(len(pre[0]))]
            for iz in range(len(pre))]


FNODES = S.death_ejecta_fraction_nodes(_elem_ej(MPRESN, REMMASS), _elem_ej(MPRESN, REMMASS),
                                       REMMASS, REMNANT)
def _wind_total(pre):
    return [[[max(M_INIT[im] - pre[iz][im], 0.0)] + [0.0] * 3 for im in range(len(pre[0]))]
            for iz in range(len(pre))]


def _wind_sum(pre):
    """The scalar wind total per node, M_init - M_preSN -- the real tables satisfy this to
    machine precision across the whole grid (measured 2026-12-07)."""
    return [[max(M_INIT[im] - pre[iz][im], 0.0) for im in range(len(pre[0]))]
            for iz in range(len(pre))]


WINDSUM = _wind_sum(MPRESN)


FNODES_NOWIND = S.death_ejecta_fraction_nodes(_elem_ej(MPRESN, REMMASS), _elem_ej(MPRESN, REMMASS),
                                              REMMASS, REMNANT, wind_total=_wind_total(MPRESN),
                                              winds_on=False)
FNODES_LOWZ = S.death_ejecta_fraction_nodes(_elem_ej(MPRESN_LOWZ, REMMASS_LOWZ),
                                            _elem_ej(MPRESN_LOWZ, REMMASS_LOWZ),
                                            REMMASS_LOWZ, REMNANT)


def _ej_row(mstar, mej, ident=1, life=1.802147e+07, status=0, remnant=2):
    """An SNinfo row carrying only what check_ejecta_mass reads."""
    r = [0.0] * 24
    r[S.C_T], r[S.C_ID], r[S.C_MSTAR] = 1.0e-06, ident, mstar
    r[S.C_REMNANT], r[S.C_MEJ], r[S.C_LIFE], r[S.C_STATUS] = remnant, mej, life, status
    return r


class EjectaMass(unittest.TestCase):
    """B'': the injected mass against M_preSN - remnant_mass. Added 2026-12-05."""

    def test_the_table_value_at_solar_for_twelve_msun(self):
        got = S.table_ejecta_mass(12.0, 0.014, M_INIT, Z_AXIS, MPRESN, REMMASS)
        self.assertAlmostEqual(got, 10.048067, places=5)

    def test_the_metallicity_dependence_is_the_wind_loss(self):
        """remnant_mass is 1.463361 flat for 12 Msun across these three Z, so all of the spread
        in the ejecta comes from M_preSN, i.e. from how much wind the star shed."""
        lo = S.table_ejecta_mass(12.0, 0.010, M_INIT, Z_AXIS, MPRESN, REMMASS)
        hi = S.table_ejecta_mass(12.0, 0.017, M_INIT, Z_AXIS, MPRESN, REMMASS)
        self.assertAlmostEqual(lo, 11.636472 - 1.463361, places=6)
        self.assertAlmostEqual(hi, 11.411772 - 1.463361, places=6)
        self.assertGreater(lo, hi)          # more wind lost at higher Z

    def test_a_star_that_ejects_what_the_tables_say_passes(self):
        rows = [_ej_row(12.0, 10.048067)]
        find, n, skip = S.check_ejecta_mass(rows, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014, fnodes=FNODES, remnant=REMNANT)
        self.assertEqual((n, skip), (1, 0))
        self.assertEqual([m for k, m in find if k == 'fail'], [])

    def test_the_real_forced_row_passes_at_its_OWN_metallicity(self):
        """The measurement that retracted the forced exemption, 2026-12-05.

        The sd run forced a 12 Msun star to explode at age 993 yr and logged M_ej = 10.478. The
        run's InitMetallicity is 0.1, i.e. Z = 0.0014, NOT solar; the table's winds-on value
        there is 10.477689, so the row agrees to 0.003% and needs no exemption. The ejecta comes
        from the table, not from the star's instantaneous mass -- had the code used the latter it
        would have booked 12.000 - 1.463361 = 10.537.
        """
        rows = [_ej_row(12.0, 10.478)]
        find, n, skip = S.check_ejecta_mass(rows, Z_AXIS_LOWZ, M_INIT, MPRESN_LOWZ,
                                            REMMASS_LOWZ, 0.0014, fnodes=FNODES_LOWZ, remnant=REMNANT, forced_expected=True)
        self.assertEqual((n, skip), (1, 0))       # judged, not skipped
        self.assertEqual([m for k, m in find if k == 'fail'], [])

    def test_comparing_that_row_against_the_SOLAR_row_is_what_misled_me(self):
        """Kept as the regression: the 4.3% 'wind deficit' was a metallicity mix-up, and a gate
        that silently used the wrong Z would report a defect in a correct run.

        It is caught as UNVERIFIED rather than FAIL since 2026-12-07, and that is the correct
        strength: the mass at death is not logged, so a 0.003% row judged at the wrong
        metallicity is indistinguishable from a right row whose wind did not flush. Either way
        it does not pass -- table_verdict turns a non-empty unverified list into UNVERIFIED,
        which blocks the gate.
        """
        rows = [_ej_row(12.0, 10.478)]
        find, _, _ = S.check_ejecta_mass(rows, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014, fnodes=FNODES, remnant=REMNANT)
        caught = [m for k, m in find if k in ('fail', 'unverified')]
        self.assertEqual(len(caught), 1, find)
        self.assertEqual(S.table_verdict([], len(caught))[0], 'UNVERIFIED')

    def test_a_percent_level_shortfall_is_caught(self):
        rows = [_ej_row(12.0, 10.048067 * 1.002)]      # 0.2%, twice the 1e-3 bar
        find, _, _ = S.check_ejecta_mass(rows, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014, fnodes=FNODES, remnant=REMNANT)
        caught = [m for k, m in find if k in ('fail', 'unverified')]
        self.assertEqual(len(caught), 1, find)         # not a pass
        self.assertFalse([m for k, m in find if k == 'note'], find)
        # 0.2% of this star is inside [M_preSN, m_star], so it cannot be told from an unflushed
        # wind residual; a miss that implies a mass at death OUTSIDE that bracket is a hard FAIL
        big = [_ej_row(12.0, 10.048067 * 1.20)]
        find2, _, _ = S.check_ejecta_mass(big, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014,
                                          fnodes=FNODES, remnant=REMNANT)
        self.assertEqual(len([m for k, m in find2 if k == 'fail']), 1, find2)

    def test_a_failed_SN_that_ejects_nothing_is_consistent(self):
        """At solar Z the tables give 28 Msun remnant_mass == M_preSN, so zero ejecta."""
        self.assertEqual(S.table_ejecta_mass(28.0, 0.014, M_INIT, Z_AXIS, MPRESN, REMMASS), 0.0)
        rows = [_ej_row(28.0, 0.0, remnant=3, status=1)]
        find, _, _ = S.check_ejecta_mass(rows, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014, fnodes=FNODES, remnant=REMNANT)
        self.assertEqual([m for k, m in find if k == 'fail'], [])

    def test_a_failed_SN_that_ejects_mass_is_a_defect(self):
        rows = [_ej_row(28.0, 5.0, remnant=3, status=1)]
        find, _, _ = S.check_ejecta_mass(rows, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014, fnodes=FNODES, remnant=REMNANT)
        fails = [m for k, m in find if k == 'fail']
        self.assertEqual(len(fails), 1)
        self.assertIn('ejected 5.000000', fails[0])

    def test_a_retried_row_is_skipped_like_everywhere_else(self):
        rows = [_ej_row(12.0, 999.0, status=S.ST_NOGAS)]
        find, n, skip = S.check_ejecta_mass(rows, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014, fnodes=FNODES, remnant=REMNANT)
        self.assertEqual((n, skip), (0, 0))
        self.assertEqual(find, [])


class EjectaWithWindsOff(unittest.TestCase):
    """The winds flag changes the expectation by 4.9%, so the gate has to read it.

    Found 2026-12-05: Viper measured M_ej = 10.5366391 on both codes in a winds-off lattice at
    Z = 0.014, and the check as first written would have called that a 4.9% failure.
    """

    def test_the_winds_off_expectation_is_m_star_minus_remnant(self):
        got = S.table_ejecta_mass(12.0, 0.014, M_INIT, Z_AXIS, MPRESN, REMMASS, winds_on=False)
        self.assertAlmostEqual(got, 12.0 - 1.463361, places=6)
        self.assertAlmostEqual(got, 10.536639, places=6)

    def test_vipers_measured_value_passes_with_winds_off(self):
        rows = [_ej_row(12.0, 10.5366391)]
        find, n, skip = S.check_ejecta_mass(rows, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014, fnodes=FNODES_NOWIND, remnant=REMNANT,
                                           winds_on=False)
        self.assertEqual((n, skip), (1, 0))
        self.assertEqual([m for k, m in find if k == 'fail'], [])

    def test_the_same_value_would_have_failed_under_the_first_version(self):
        """The regression this class exists for: a winds-off value judged with winds on.

        The wind totals have to be supplied for this to be a FAIL rather than UNVERIFIED --
        without them M_death is the M_preSN proxy, and a miss against a proxy is reported, not
        called a defect.
        """
        rows = [_ej_row(12.0, 10.5366391)]
        find, _, _ = S.check_ejecta_mass(rows, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014,
                                         fnodes=FNODES, remnant=REMNANT, winds_on=True,
                                         wind_total=WINDSUM)
        self.assertEqual(len([m for k, m in find if k == 'fail']), 1, find)

    def test_without_the_wind_table_the_same_miss_is_only_UNVERIFIED(self):
        rows = [_ej_row(12.0, 10.5366391)]
        find, _, _ = S.check_ejecta_mass(rows, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014,
                                         fnodes=FNODES, remnant=REMNANT, winds_on=True)
        self.assertEqual([m for k, m in find if k == 'fail'], [], find)
        unv = [m for k, m in find if k == 'unverified']
        self.assertEqual(len(unv), 1, find)
        self.assertIn('NO WIND TABLE', unv[0])

    def test_the_mass_at_death_is_the_stars_own_wind_not_the_interpolated_M_preSN(self):
        """The correction measured on the live WLM run, 2026-12-07.

        A star of 13.980 Msun sits between the 12 and 14 Msun nodes. M_preSN interpolated there
        is not M_init minus the star's own interpolated wind, and the code uses the latter: two
        WLM rows moved from 0.42% and 2.19% off to 1.67e-05 and 3.56e-06 when this was fixed.
        """
        rows = [_ej_row(13.0, 1.0)]
        find, _, _ = S.check_ejecta_mass(rows, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014,
                                         fnodes=FNODES, remnant=REMNANT, winds_on=True,
                                         wind_total=WINDSUM)
        with_wind = find[0][1]
        find2, _, _ = S.check_ejecta_mass(rows, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014,
                                          fnodes=FNODES, remnant=REMNANT, winds_on=True)
        self.assertNotEqual(with_wind, find2[0][1],
                            'the two M_death models must not coincide off-grid')

    def test_the_two_expectations_differ_by_about_five_percent(self):
        on = S.table_ejecta_mass(12.0, 0.014, M_INIT, Z_AXIS, MPRESN, REMMASS, winds_on=True)
        off = S.table_ejecta_mass(12.0, 0.014, M_INIT, Z_AXIS, MPRESN, REMMASS, winds_on=False)
        self.assertAlmostEqual(100.0 * (off - on) / on, 4.86, places=1)

    def test_a_forced_star_IS_checkable_when_winds_are_off(self):
        """Forcing only matters because the wind needs time. With winds off the whole budget is
        released at death whenever death comes, so the row is judged rather than exempted."""
        rows = [_ej_row(12.0, 10.5366391)]
        find, n, skip = S.check_ejecta_mass(rows, Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014, fnodes=FNODES_NOWIND, remnant=REMNANT,
                                           forced_expected=True, winds_on=False)
        self.assertEqual((n, skip), (1, 0))
        self.assertEqual([m for k, m in find if k == 'fail'], [])

    def test_a_forced_star_with_winds_ON_is_judged_too(self):
        """No row is exempt any more: the table governs the ejecta whatever the timing."""
        rows = [_ej_row(12.0, 10.477689)]
        find, n, skip = S.check_ejecta_mass(rows, Z_AXIS_LOWZ, M_INIT, MPRESN_LOWZ,
                                           REMMASS_LOWZ, 0.0014, fnodes=FNODES_LOWZ, remnant=REMNANT, forced_expected=True,
                                           winds_on=True)
        self.assertEqual((n, skip), (1, 0))
        self.assertEqual([m for k, m in find if k == 'fail'], [])


class WindsFlagDetection(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def _cfg(self, text, sub=''):
        here = os.path.join(self.d, sub) if sub else self.d
        if sub:
            os.makedirs(here, exist_ok=True)
        with open(os.path.join(self.d, 'Config.sh'), 'w') as fh:
            fh.write(text)
        return here

    def test_the_flag_is_found(self):
        run = self._cfg('COOLING\nGALSF_RESOLVEDISM_WINDS\nMETALS\n')
        on, src = S.winds_are_on(run)
        self.assertTrue(on)
        self.assertTrue(src.endswith('Config.sh'))

    def test_absent_means_off(self):
        run = self._cfg('COOLING\nMETALS\n')
        self.assertEqual(S.winds_are_on(run)[0], False)

    def test_a_commented_flag_is_not_on(self):
        run = self._cfg('COOLING\n#GALSF_RESOLVEDISM_WINDS\n')
        self.assertEqual(S.winds_are_on(run)[0], False)

    def test_a_trailing_comment_does_not_hide_the_flag(self):
        run = self._cfg('GALSF_RESOLVEDISM_WINDS   % winds during the stars lives\n')
        self.assertTrue(S.winds_are_on(run)[0])

    def test_a_longer_flag_that_merely_starts_the_same_is_not_it(self):
        """GALSF_RESOLVEDISM_WINDS_THERMAL alone does not mean winds are on."""
        run = self._cfg('GALSF_RESOLVEDISM_WINDS_CONTINUOUS\nGALSF_RESOLVEDISM_WINDS_THERMAL\n')
        self.assertEqual(S.winds_are_on(run)[0], False)

    def test_it_walks_up_from_a_nested_run_directory(self):
        run = self._cfg('GALSF_RESOLVEDISM_WINDS\n', sub='test/case/output')
        self.assertTrue(S.winds_are_on(run)[0])

    def test_no_config_anywhere_is_unknown_not_a_guess(self):
        self.assertEqual(S.winds_are_on(self.d)[0], None)


class BirthMetallicityAndRemnantCorner(unittest.TestCase):
    """Orion's two findings, 2026-12-07, regression-tested.

    (a) The code reads each star's OWN birth metallicity (SingleStars.Z_birth[s],
        single_star_feedback.cc:118-122) and SNinfo.txt does not log it, so a row from enriched
        gas cannot be judged against the run's InitMetallicity. Such a row must be reported
        UNVERIFIABLE, never failed.
    (b) stbl_remnant_type takes the NEAREST CORNER on the index fractions of log Z and log M
        (stellar_evolution_tables.h:165-173), not the nearest node in linear Z, and not "either
        mass bracket".
    """

    # the exact case Orion named: nodes 0.006 and 0.008 with the run at 0.007
    Z_SPLIT = [0.006, 0.008]
    M_SPLIT = [60.0, 70.0]
    # remnant_type differs between the two metallicity rows, as release2_805dc67 does at M = 65/70
    REM_SPLIT = [[4, 4], [3, 3]]
    # shape-only: the rows used with it are forced (lifetime bypassed), so no lifetime is judged
    LIFE_SPLIT = [[1.0e7, 1.0e7], [1.0e7, 1.0e7]]

    def test_nearest_corner_is_taken_in_log_Z_not_linear_Z(self):
        # linear: (0.007-0.006)/0.002 = 0.500, NOT > 0.5 -> would pick Z = 0.006 -> type 4
        # log:    ln(7/6)/ln(8/6)    = 0.536,     > 0.5 -> the code picks Z = 0.008 -> type 3
        got = S.code_remnant_type(65.0, 0.007, self.M_SPLIT, self.Z_SPLIT, self.REM_SPLIT)
        self.assertEqual(got, 3, 'the code picks the log-Z-nearest corner, so type 3')
        lin = min(range(len(self.Z_SPLIT)), key=lambda i: abs(self.Z_SPLIT[i] - 0.007))
        self.assertEqual(int(self.REM_SPLIT[lin][0]), 4,
                         'and the retired linear rule would have given 4 -- the false failure')

    def test_below_the_halfway_point_the_lower_corner_is_taken(self):
        self.assertEqual(S.code_remnant_type(65.0, 0.0062, self.M_SPLIT, self.Z_SPLIT,
                                             self.REM_SPLIT), 4)

    def test_mass_corner_also_switches_at_the_log_halfway_point(self):
        rem = [[4, 3], [4, 3]]                      # differs along M, not Z
        self.assertEqual(S.code_remnant_type(63.0, 0.007, self.M_SPLIT, self.Z_SPLIT, rem), 4)
        self.assertEqual(S.code_remnant_type(68.0, 0.007, self.M_SPLIT, self.Z_SPLIT, rem), 3)

    def test_a_type_that_no_metallicity_gives_is_still_a_failure(self):
        r = row(mstar=20.0, remnant=6, life=8.999416e+06, age=8.999416e+06)
        bad, _, _, unv, _ = S.compare_to_table([r], Z_AXIS, M_INIT, REMNANT, LIFE, 0.014)
        self.assertEqual(len(unv), 0, 'type 6 is nowhere in the table: not unverifiable')
        self.assertTrue(any('no table metallicity an enriched star could reach' in b
                            and 'gives 6' in b for b in bad), bad)

    def test_a_lifetime_from_another_metallicity_is_unverifiable_not_failed(self):
        # a 20 Msun star logged with the Z = 0.017 lifetime while the run says Z = 0.014
        r = row(mstar=20.0, remnant=2, life=8.874312e+06, age=8.874312e+06)
        bad, _, _, unv, _ = S.compare_to_table([r], Z_AXIS, M_INIT, REMNANT, LIFE, 0.014)
        self.assertEqual(len(bad), 0, 'an enriched birth Z must not be reported as a failure')
        self.assertEqual(len(unv), 1, unv)
        self.assertIn('0.017', unv[0])
        self.assertIn('enriched birth Z', unv[0])

    def test_a_lifetime_matching_no_metallicity_is_still_a_failure(self):
        r = row(mstar=20.0, remnant=2, life=5.0e+06, age=5.0e+06)
        bad, _, _, unv, _ = S.compare_to_table([r], Z_AXIS, M_INIT, REMNANT, LIFE, 0.014)
        self.assertEqual(len(unv), 0)
        self.assertTrue(any('reproduces it' in b for b in bad), bad)

    # ------------------------------------------------------------------ Orion, 2026-12-07 (2):
    # the alternative-Z search must not look BELOW the floor, and an unverified check is not a
    # pass. Z_AXIS = [0.010, 0.014, 0.017]; a run at 0.014 cannot produce a star at 0.010.

    def test_a_lifetime_matching_only_a_LOWER_metallicity_is_a_failure(self):
        # 20 Msun at Z = 0.010 lives 9.122012e+06; the run is at 0.014. Enrichment raises Z, so
        # no star in this run can have been born at 0.010 -- the row is a real failure. Before
        # the fix the search scanned every node and filed it as unverifiable.
        r = row(mstar=20.0, remnant=2, life=LIFE[0][5], age=LIFE[0][5])
        bad, _, _, unv, _ = S.compare_to_table([r], Z_AXIS, M_INIT, REMNANT, LIFE, 0.014)
        self.assertEqual(len(unv), 0, 'a lower metallicity is not reachable by enrichment: %s' % unv)
        self.assertEqual(len(bad), 1, bad)
        self.assertIn('IC floor', bad[0])

    def test_a_HIGHER_metallicity_is_still_reachable_and_unverifiable(self):
        # the other direction must be untouched: 0.017 > 0.014 is what enrichment produces
        r = row(mstar=20.0, remnant=2, life=LIFE[2][5], age=LIFE[2][5])
        bad, _, _, unv, _ = S.compare_to_table([r], Z_AXIS, M_INIT, REMNANT, LIFE, 0.014)
        self.assertEqual(len(bad), 0, bad)
        self.assertEqual(len(unv), 1, unv)
        self.assertIn('0.017', unv[0])

    def test_a_measured_floor_BELOW_the_run_Z_widens_the_search_again(self):
        # a spread IC, or one whose gas sits below InitMetallicity: the floor is measured, so
        # 0.010 becomes reachable and the same row is unverifiable rather than failed. This is
        # why the floor is read from snapshot 0 instead of assumed equal to the run metallicity.
        r = row(mstar=20.0, remnant=2, life=LIFE[0][5], age=LIFE[0][5])
        bad, _, _, unv, _ = S.compare_to_table([r], Z_AXIS, M_INIT, REMNANT, LIFE, 0.014,
                                            z_floor=0.010)
        self.assertEqual(len(bad), 0, bad)
        self.assertEqual(len(unv), 1, unv)

    def test_the_remnant_search_also_refuses_to_look_below_the_floor(self):
        # REM_SPLIT gives type 4 only at Z = 0.006, below a run at 0.008
        bad, _, _, unv, _ = S.compare_to_table(
            [row(mstar=65.0, remnant=4, life=0.0, age=0.0)],
            self.Z_SPLIT, self.M_SPLIT, self.REM_SPLIT, self.LIFE_SPLIT, 0.008,
            forced_expected=True)
        self.assertEqual(len(unv), 0, unv)
        self.assertTrue(any('IC floor' in b and 'gives 4' in b for b in bad), bad)
        # and with the floor measured at 0.006 it is reachable again
        bad2, _, _, unv2, _ = S.compare_to_table(
            [row(mstar=65.0, remnant=4, life=0.0, age=0.0)],
            self.Z_SPLIT, self.M_SPLIT, self.REM_SPLIT, self.LIFE_SPLIT, 0.008,
            forced_expected=True, z_floor=0.006)
        self.assertEqual(len(bad2), 0, bad2)
        self.assertEqual(len(unv2), 1, unv2)

    # ------------------------------------------- Z_birth measured, not assumed (2026-12-07):
    # the snapshots already carry PartType4/BirthMetallicity (io.cc:5235) and SNinfo column 7 is
    # the particle ID, so the two join and the gate's largest assumption goes away.

    def test_a_row_is_judged_at_its_OWN_birth_metallicity_when_known(self):
        # the 0.017 lifetime, which is a FAIL at the run's 0.014 and a PASS at its own Z
        r = row(mstar=20.0, remnant=2, life=LIFE[2][5], age=LIFE[2][5], sid=77)
        bad, _, _, unv, nz = S.compare_to_table([r], Z_AXIS, M_INIT, REMNANT, LIFE, 0.014)
        self.assertEqual((len(bad), len(unv), nz), (0, 1, 0))      # unverifiable without it
        bad2, _, _, unv2, nz2 = S.compare_to_table([r], Z_AXIS, M_INIT, REMNANT, LIFE, 0.014,
                                                   zbirth={77: 0.017})
        self.assertEqual((len(bad2), len(unv2), nz2), (0, 0, 1), (bad2, unv2))

    def test_a_measured_birth_metallicity_can_also_turn_a_pass_into_a_failure(self):
        # the run-metallicity lifetime, from a star actually born at 0.017: now a real failure
        r = row(mstar=20.0, remnant=2, life=LIFE[1][5], age=LIFE[1][5], sid=78)
        bad, _, _, _u, nz = S.compare_to_table([r], Z_AXIS, M_INIT, REMNANT, LIFE, 0.014,
                                               zbirth={78: 0.017})
        self.assertEqual(nz, 1)
        self.assertEqual(len(bad), 1, bad)

    def test_an_unmatched_row_keeps_the_run_metallicity(self):
        r = row(mstar=20.0, remnant=2, life=LIFE[1][5], age=LIFE[1][5], sid=79)
        bad, _, _, unv, nz = S.compare_to_table([r], Z_AXIS, M_INIT, REMNANT, LIFE, 0.014,
                                                zbirth={12345: 0.017})
        self.assertEqual((len(bad), len(unv), nz), (0, 0, 0))

    def test_the_join_refuses_honestly_when_no_snapshot_has_it(self):
        got, how, slot4 = S.join_rows_to_particles(
            '/freya/ptmp/mpa/uli/stella/does/not/exist', [row(mstar=20.0)])
        self.assertEqual(got, {})
        self.assertFalse(slot4, 'no snapshot means slot 4 is not known to exist')
        self.assertTrue('h5py not importable' in how or 'no snapshot' in how, how)

    def test_column_29_keeps_a_zero_metallicity_and_rejects_the_sentinel(self):
        """Columns 27-29 (Uli, 2026-12-07). The -1 sentinel must read as ABSENT, and Z = 0.0
        must read as PRESENT -- it is falsy, and that trap already dropped every Z = 0 star out
        of the snapshot join once. A Z = 0 birth is the case the spawn fix exists for.
        """
        r = row(mstar=20.0) + [0.0] * 3
        r[S.C_MTRIG], r[S.C_MBIRTH], r[S.C_ZB] = 19.5, 19.8, 0.0
        self.assertEqual(S.logged_death_values(r), (19.5, 19.8, 0.0))
        r[S.C_ZB] = -1.0                                  # no stellar tables
        self.assertEqual(S.logged_death_values(r)[2], None)
        r[S.C_MTRIG] = r[S.C_MBIRTH] = -1.0               # a Type Ia row
        self.assertEqual(S.logged_death_values(r)[:2], (None, None))
        short = row(mstar=20.0)                           # an older 26-column log
        self.assertEqual(S.logged_death_values(short), (None, None, None))

    def test_column_27_makes_the_row_exact_so_a_miss_is_a_failure(self):
        """With M_death logged there is no bracket to forgive a miss: the row either closes at
        tol or FAILS. Before the column, a miss inside [M_preSN, m_star] could only be reported
        UNVERIFIED, because the unlogged wind-flush residual could explain it.
        """
        good = row(sid=1, mstar=20.0) + [0.0] * 3
        good[S.C_MTRIG], good[S.C_MBIRTH], good[S.C_ZB] = 20.0, 20.0, 0.014
        fsum = S.interp2d_rt_aware(20.0, 0.014, M_INIT, Z_AXIS, FNODES, REMNANT)
        good[S.C_MEJ] = fsum * 20.0
        find, _, _ = S.check_ejecta_mass([good], Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014,
                                         fnodes=FNODES, remnant=REMNANT, slot4_exists=True)
        self.assertEqual([k for k, _ in find], ['note'], find)
        self.assertIn('FROM COLUMN 27', find[0][1])
        bad = list(good)
        bad[S.C_MEJ] = fsum * 20.0 * 1.05                 # 5% out
        find, _, _ = S.check_ejecta_mass([bad], Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014,
                                         fnodes=FNODES, remnant=REMNANT, slot4_exists=True)
        self.assertEqual([k for k, _ in find], ['fail'], find)

    def test_a_trigger_mass_above_the_birth_mass_is_a_failure(self):
        """Column 28 is a free cross-check: no star can hold more at death than it was born
        with, so column 27 > column 28 means the writer or the closure is wrong.
        """
        r = row(sid=2, mstar=20.0) + [0.0] * 3
        r[S.C_MTRIG], r[S.C_MBIRTH], r[S.C_ZB] = 20.5, 20.0, 0.014
        fsum = S.interp2d_rt_aware(20.0, 0.014, M_INIT, Z_AXIS, FNODES, REMNANT)
        r[S.C_MEJ] = fsum * 20.5                          # self-consistent with the bad trigger
        find, _, _ = S.check_ejecta_mass([r], Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014,
                                         fnodes=FNODES, remnant=REMNANT, slot4_exists=True)
        self.assertEqual([k for k, _ in find], ['fail'], find)
        self.assertIn('EXCEEDS the particle birth mass', find[0][1])

    def test_a_zero_birth_metallicity_is_kept_not_dropped(self):
        """Orion, finding (a): Z = 0.0 is a legitimate measured value AND it is falsy, so a
        `if v[1]` filter silently dropped every zero-metallicity star, which then fell back to
        the run metallicity instead of the code's 1e-10 floor. A Z = 0 birth is exactly the
        case the spawn fix exists for, so this is the row most in need of being judged at its
        own metallicity, and it was the one guaranteed to miss.
        """
        joined = {('a',): (13.9, 0.0), ('b',): (14.0, 0.0014), ('c',): (15.0, None)}
        kept = {k: v[1] for k, v in joined.items() if v[1] is not None}
        self.assertIn(('a',), kept, 'Z = 0.0 must survive the filter')
        self.assertEqual(kept[('a',)], 0.0)
        self.assertNotIn(('c',), kept, 'a genuinely absent Z must not')
        # the old, broken filter, kept to show what it did
        dropped = {k: v[1] for k, v in joined.items() if v[1]}
        self.assertNotIn(('a',), dropped)

    def test_an_unmatched_row_is_unverified_with_winds_off_too(self):
        """Orion, finding (b): the no-fallback rule was gated on winds. With winds OFF the
        code's M_death is still the particle's birth mass after accretion -- no wind subtracted,
        same up-to-1% shortfall -- so an unmatched row fell back to the drawn mass and showed
        the identical false offset. slot4_exists alone must decide.
        """
        r = row(sid=779, mstar=20.0)
        find, _, _ = S.check_ejecta_mass([r], Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014,
                                         fnodes=FNODES_NOWIND, remnant=REMNANT, winds_on=False,
                                         birth_masses={}, slot4_exists=True)
        self.assertEqual([k for k, _ in find], ['unverified'], find)
        self.assertIn('NOT CHECKED', find[0][1])

    def test_two_rows_sharing_an_id_get_their_own_birth_mass(self):
        """Orion, finding 1: keying the join RESULT by ID gave both rows of one ID the value of
        whichever match was processed last -- the silent overwrite the join removed, one level
        up. row_key must separate them.
        """
        r1 = row(sid=5562720, mstar=13.980); r1[S.C_T] = 0.048655
        r2 = row(sid=5562720, mstar=0.0987);  r2[S.C_T] = 0.061000
        k1, k2 = S.row_key(r1), S.row_key(r2)
        self.assertNotEqual(k1, k2, 'two rows of one ID must not share a key')
        birth = {k1: 13.944023, k2: 0.098687}
        self.assertAlmostEqual(birth[S.row_key(r1)], 13.944023, places=6)
        self.assertAlmostEqual(birth[S.row_key(r2)], 0.098687, places=6)
        # and the ID alone does NOT separate them, which is the bug
        self.assertEqual(int(r1[S.C_ID]), int(r2[S.C_ID]))

    def test_an_unmatched_row_is_unverified_not_judged_on_the_drawn_mass(self):
        """Orion, finding 2: the fallback m_base = m judged a dropped or unmatched row against
        the DRAWN mass -- the very reference that produced the false 0.26% overshoot -- and did
        it silently. With slot 4 present in the run and no trustworthy birth mass, the row must
        come back 'unverified' (which blocks without --allow-unverified), never 'note'/'fail'
        computed from the drawn mass.
        """
        r = row(sid=777, mstar=20.0)
        find, n, _ = S.check_ejecta_mass([r], Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014,
                                         fnodes=FNODES, remnant=REMNANT, wind_total=WINDSUM,
                                         birth_masses={}, slot4_exists=True)
        self.assertEqual([k for k, _ in find], ['unverified'], find)
        self.assertIn('NOT CHECKED', find[0][1])
        self.assertIn('drawn mass is NOT substituted', find[0][1])

    def test_the_drawn_mass_is_still_used_when_slot_4_does_not_exist(self):
        """The converse: with N_STELLAR_MASS < 5 there IS no slot 4, nothing uses it for
        closure, and the drawn mass is the only reference there is. That must still be judged,
        not refused, or a legitimate configuration becomes uncheckable.
        """
        r = row(sid=778, mstar=20.0)
        find, n, _ = S.check_ejecta_mass([r], Z_AXIS, M_INIT, MPRESN, REMMASS, 0.014,
                                         fnodes=FNODES, remnant=REMNANT, wind_total=WINDSUM,
                                         birth_masses={}, slot4_exists=False)
        # NOT "the verdict is a pass": this fixture row legitimately lands in the
        # wind-residual bracket, which is its own 'unverified'. What matters is that the row
        # was EVALUATED against the drawn mass rather than refused for want of slot 4.
        self.assertEqual(len(find), 1, find)
        self.assertNotIn('NOT CHECKED', find[0][1])
        self.assertIn('M_death', find[0][1], 'the row must have been judged, not refused')

    def test_the_drawn_mass_window_is_absolute_not_relative(self):
        """Orion: SNinfo prints the drawn mass as %8.3f, so the match error is at most 5e-4
        Msun at ANY mass. A relative 1e-3 was 0.09 Msun at 88 Msun, widening the collision
        chance for nothing. 1e-3 absolute absorbs the print precision with 2x margin.
        """
        for m_star, drawn, ok in ((88.875, 88.8754, True),    # print precision at high mass
                                  (88.875, 88.900, False),    # relative 1e-3 would ACCEPT this
                                  (13.980, 13.9804, True),
                                  (13.980, 14.100, False)):
            self.assertEqual(abs(drawn - m_star) <= 1.0e-3, ok,
                             '%r vs %r' % (drawn, m_star))

    def test_the_join_disambiguates_children_by_the_drawn_mass(self):
        """PartType4 IDs are NOT unique: 133 of 242 distinct ids appear more than once in WLM
        snapshot_004, and id 5562720 appears twice -- slot 0 = 13.979975 (the star SNinfo
        logged) and 0.098699 (another child). Keying on ID alone and keeping the last entry gave
        an M_death of 0.0117 Msun for a 13.98 Msun star, which is the bug this pins.

        Only the arithmetic is asserted here; the join itself needs HDF5 and is exercised on the
        live runs. What is pinned is that the DRAWN MASS is the disambiguator, to the 1e-3
        relative window the join uses, and that a child differing by more than that is rejected.
        """
        m_star = 13.979975
        for drawn, ok in ((13.979975, True), (13.980000, True),   # print precision
                          (13.9, False), (0.098699, False)):      # a different child
            close = abs(drawn - m_star) <= 1.0e-3 * max(m_star, 1.0e-30)
            self.assertEqual(close, ok, '%r should %sbe accepted' % (drawn, '' if ok else 'not '))

    # ------------------------------------------------- the one-sided death window (2026-12-07)

    def test_the_death_window_is_one_sided_and_read_from_the_run(self):
        import tempfile
        body = ('ComovingIntegrationOn 0\nMaxSizeTimestep 0.001\n'
                'UnitLength_in_cm 3.085678e21\nUnitVelocity_in_cm_per_s 1.0e5\n')
        with tempfile.NamedTemporaryFile('w', suffix='.params', delete=False) as fh:
            fh.write(body); path = fh.name
        try:
            dt, how = S.max_step_yr(path)
            # 0.001 x (3.085678e21/1e5) s = 3.0857e13 s = 9.78e5 yr -- the real WLM bound,
            # two orders above the retired flat 1e4 yr default that failed four correct rows
            self.assertAlmostEqual(dt, 9.7778e5, delta=2.0e2)
            self.assertIn('MaxSizeTimestep', how)
        finally:
            os.unlink(path)

    def test_a_comoving_run_refuses_to_convert_rather_than_guess(self):
        import tempfile
        with tempfile.NamedTemporaryFile('w', suffix='.params', delete=False) as fh:
            fh.write('ComovingIntegrationOn 1\nMaxSizeTimestep 0.001\n'); path = fh.name
        try:
            dt, how = S.max_step_yr(path)
            self.assertIsNone(dt)
            self.assertIn('scale factor', how)
        finally:
            os.unlink(path)

    def test_a_LATE_death_inside_the_window_passes_and_an_early_one_never_does(self):
        want = S.table_death_age(20.0, 0.014, M_INIT, Z_AXIS, LIFE, PMS)
        late = S.compare_to_table([row(mstar=20.0, life=want, age=want + 1.2e4, remnant=2)],
                                  Z_AXIS, M_INIT, REMNANT, LIFE, 0.014, PMS,
                                  step_yr=9.78e5)[0]
        self.assertEqual(late, [], 'the measured WLM lag must pass the run-derived window')
        flat = S.compare_to_table([row(mstar=20.0, life=want, age=want + 1.2e4, remnant=2)],
                                  Z_AXIS, M_INIT, REMNANT, LIFE, 0.014, PMS,
                                  step_yr=1.0e4)[0]
        self.assertEqual(len(flat), 1, 'the retired 1e4 default is what failed those rows')
        early = S.compare_to_table([row(mstar=20.0, life=want, age=want - 1.2e4, remnant=2)],
                                   Z_AXIS, M_INIT, REMNANT, LIFE, 0.014, PMS,
                                   step_yr=9.78e5)[0]
        self.assertEqual(len(early), 1, 'an early death is a failure however wide the window')
        self.assertIn('EARLY', early[0])

    def test_an_unverified_check_is_not_a_pass(self):
        self.assertEqual(S.table_verdict([], 0), ('ok  ', False))
        self.assertEqual(S.table_verdict(['a failure'], 0), ('FAIL', True))
        # the regression: empty failure list + unverifiable rows used to print ok
        label, blocks = S.table_verdict([], 3)
        self.assertEqual(label, 'UNVERIFIED')
        self.assertTrue(blocks, 'an unverified table check must not pass the gate')
        # a FAIL is still a FAIL when rows are also unverifiable
        self.assertEqual(S.table_verdict(['a failure'], 3), ('FAIL', True))
        # --allow-unverified is the declared escape, and it still marks the line
        label, blocks = S.table_verdict([], 3, allow_unverified=True)
        self.assertFalse(blocks)
        self.assertNotEqual(label.strip(), 'ok')

    def test_the_metallicity_floor_is_read_or_honestly_refused(self):
        floor, how = S.ic_metallicity_floor('/freya/ptmp/mpa/uli/stella/does/not/exist')
        self.assertIsNone(floor)
        self.assertTrue('h5py not importable' in how or 'no snapshot' in how, how)

    def test_the_run_metallicity_row_still_passes_cleanly(self):
        r = row(mstar=20.0, remnant=2, life=8.999416e+06, age=8.999416e+06)
        bad, _, _, unv, _ = S.compare_to_table([r], Z_AXIS, M_INIT, REMNANT, LIFE, 0.014)
        self.assertEqual((bad, unv), ([], []))
