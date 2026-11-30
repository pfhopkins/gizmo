# Stella small fixes (2026-11-29)

Tests of the small feedback / star-formation / I/O fixes decided on 2026-11-29. Solver changes are behind flags, default off;
guards have no flag. Bars and expected-before values are in each file's docstring, fixed before the first run. A test with
`STELLA_SMALL_BEFORE=1` asserts the expected-before state against an origin (or pre-fix) build.

| file | row | flag |
|---|---|---|
| test_sf_cooldown_merge.py (case in ../merge_split_conservation/merge_split_driver.cc) | STL-429 | GALSF_RESOLVEDISM_MERGE_KEEPS_SF_COOLDOWN |
| test_element_abundance_read.py | STL-468 | GALSF_RESOLVEDISM_IC_ELEMENTS_FROM_METALLICITY; the snapshot stop has none |
| test_guards_sinks_ketju.py | STL-467, 471 | SINK_PARTICLES_MAINTAIN_TREE_IN_REARRANGE; STL-471 start-up stop with MSTAR mergers on |
| test_ketju_sinks_merger_without_merge_flag.py | STL-471 | none (KETJU_SINKS merger without a merge flag: handled, no stop) |
| test_h_closure_slot0.py | STL-393 | none (test hook TEST_RAISE_METAL_SLOT0_AFTER_READ) |

GALSF_RESOLVEDISM_MERGE_KEEPS_SF_COOLDOWN, GALSF_RESOLVEDISM_IC_ELEMENTS_FROM_METALLICITY and SINK_PARTICLES_MAINTAIN_TREE_IN_REARRANGE are on
in the Stella configs (Uli 2026-11-29); the flag-off arms drop them from the config. OUTPUT_MERGE_SF_COOLDOWN_COUNTS (diagnostic) prints the number of gas merges with an SF cooldown or spawn block on either cell.

Binaries: `STELLA_AUDIT_BIN_<KIND>` as in test/stella_audit_round1 (kinds sf_off, sf_on, cfg_off, cfg_on, h393, ketju_nomerge, ketju_pntag); otherwise each
test builds its configuration. KETJU tests need `KETJU_PATH` and `KOKKOS_ROOT`.
