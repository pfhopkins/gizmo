# Stella acceptance checkers (Freya)

Analysis-side checks from the Stella acceptance campaign on MPA Freya. Same files as the
`freya/uli-tooling-gku` branch carries for gku_stella_dev, so one checker judges both codes
(Uli, 2026-12-07: stella_dev gets the same test tooling as gku). They read output a run has
already written, build and launch nothing, and need only the standard library.

    checkers/sn_per_code.py     every b_fb_sn against the stellar tables for that star, plus the
                                energy book's closure with SNe in it. Reproduces the code's own
                                interpolation (bilinear in log M, log Z on the reduced-track grid,
                                with the boundary-aware arm) rather than a re-implementation, so a
                                disagreement means the run is wrong, not the checker. Fails any run
                                whose rows show a bypassed stellar lifetime unless the run declares
                                itself a forced-SN test: that bypass is a test affordance, not
                                production behaviour.
    checkers/ledger_compare.py  the ledger keys of TWO runs side by side -- ratio and sign per key,
                                flagging sign flips and one-sided keys -- with NO pass/fail
                                verdict, because a single cross-code bar is the wrong instrument
                                while the populations differ for legitimate reasons.
    checkers/sedov.py           Sedov-Taylor similarity solution and momentum-weighted shock radius.
    checkers/tests/             170 unit tests, including sign-error and bypassed-lifetime cases.
                                python3 -B -m unittest discover -s checkers/tests

Relation to what this branch already has: `python_src/gizmo/conservation_trace.py` checks mass,
elements and energy WITHIN one run against its own bars. These are complementary, not a
duplicate -- `ledger_compare.py` compares two runs to each other and deliberately returns no
verdict, and `sn_per_code.py` checks feedback events against the tables, which nothing in-repo
does.

Not copied here: the three probes on the gku branch, which drive flags
(HYDRO_EXACT_PAIR_FLUX_EXCHANGE, FORCE_EQUAL_TIMESTEPS) and test-case paths that are gku's.
The Sedov probe is portable and should move here once it has been run even once -- it has not.
