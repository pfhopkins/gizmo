# Stella acceptance checkers and probes (Freya)

Analysis-side checks written for the Stella acceptance campaign on MPA Freya. They judge output
that a GIZMO run has already written; none of them builds or launches anything, so they run
anywhere the output is readable and need only the standard library.

    checkers/        judge a finished run's output files
      sn_per_code.py     per-code supernova check: every b_fb_sn against the stellar tables for
                         that star, and the energy book's closure with SNe in it. Reproduces the
                         code's own interpolation scheme (bilinear in log M, log Z on the
                         reduced-track grid, with the boundary-aware arm) rather than a
                         re-implementation, and fails a run whose rows show a bypassed lifetime
                         unless that run declares itself a forced-SN test -- the bypass flag is
                         not for production.
      ledger_compare.py  reports the ledger keys of two runs side by side: ratio and sign per key,
                         flagging sign flips and one-sided keys. It deliberately issues NO
                         pass/fail verdict: a single cross-code bar is the wrong instrument when
                         the populations differ for legitimate reasons.
      sedov.py           Sedov-Taylor similarity solution and the momentum-weighted shock radius.
      tests/             170 unit tests, including sign-error and bypassed-lifetime cases.
                         Run with: python3 -B -m unittest discover -s checkers/tests

    probes/          attach to an existing test case and measure one thing
      test_zz_sedov_triple.py   radius, energy partition and total energy against the analytic
                                solution. The radius bar uses the MOMENTUM-WEIGHTED radius:
                                R_peak was retired because it measures the binning once cells get
                                smaller than the shell width, so its error GROWS with resolution.
      test_zz_cure_probe.py     2x2 over the exact-pair-flux and pair-force-timestep flags.
      test_zz_timestep_probe.py timebin hierarchy vs FORCE_EQUAL_TIMESTEPS.

Every threshold here is either analytic (the similarity solution's xi = 1.1517, the 0.717/0.283
partition), round-off scaled to the sum being checked, or traceable to a ruling. Numbers that
could not be justified were removed rather than widened, and the one cross-code bar that had no
authority behind it was replaced by reporting rather than a verdict.
