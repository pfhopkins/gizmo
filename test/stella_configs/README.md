# stella_configs

Static test of the Stella set in `scripts/stella`: `Config_stella_default.sh`, `Config_stella_{cloud,tallbox,wlm,zoom}.sh` and their `_nowinds_norp`
variants, `Template_Config_stella.sh` and `stella_{cloud,tallbox,wlm,zoom}.params`. No build, no run.

- `test_every_setting_is_read`: every flag appears in `src/` outside `Template_Config.sh`, every parameter is a tag in
  `begrun.cc`. GIZMO only warns about an unknown parameter and ignores an unknown flag, so nothing may be set that the code
  does not read. `MULTIPLEDOMAINS`, `NO_ISEND_IRECV_IN_DOMAIN`, `MaxMemSize` and `BufferSize` were taken out for this reason.
- `test_checker_reports_unread`: the checker names an unknown flag and an unknown parameter and exits 1.
- `test_setups`: the setups carry the `STELLA_DEFAULTS` line; each `_nowinds_norp` variant differs from its model only by the
  winds and radiation-pressure lines; only the zoom is comoving, with `TimeBetSnapshot` > 1; every config deposits the
  stellar feedback after the closing kick: it sets `RESOLVED_ISM_FB_AFTER_CLOSING_KICK` and neither
  `GALSF_FB_MECHANICAL_BEFORE_HYDRO_FORCES` nor `RESOLVED_ISM_RECOMPUTE_HYDRO_POST_FB`.

Limit: a flag read somewhere in `src/` can still be inert in this combination; the check is by name.
The zoom needs the SGChem UV background (comoving floor): SGChem stops on `ComovingIntegrationOn` without it.
- `test_gas_kernel_radius_floor_is_set`: every tracked params file of a Stella build (`STELLA_DEFAULTS` or `GALSF_RESOLVEDISM`;
  scripts/stella and the test problems) whose Config has adaptive gas softening sets
  `MinGasKernelRadiusFractional` explicitly to 1: the gas kernel radius is floored at the gas force softening, as the User Guide
  recommends with adaptive gas softening; that floor, 2.8 x `SofteningGas` (physical), is at most 1e-3 pc, since with
  adaptive softening `SofteningGas` is only a floor.
- `test_radiation_pressure_per_config`: each Config through the preprocessor with `precompiler_logic.h`: cloud, tall box and
  wlm set `GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS` themselves and push the gas; the zoom and the `_nowinds_norp` builds define
  no radiation-pressure macro (zoom reference, Uli 2026-11-18). `test_stella_defaults_without_radiation_pressure`:
  `STELLA_DEFAULTS` alone sets none.

`test_zoom_cr_rate_scales_with_g0`: the zoom build defines CR_SCALE_WITH_G0, as stella_dev's zoom configuration (GKS-26).
- `test_config_is_complete`: every Stella Config lists every switch of the model as an active line: `STELLA_DEFAULTS` adds nothing
  to the lines; the SGChem switches listed are exactly those `cooling/sgchem/sgchem_config.h` sets for the other flags; the
  derived-flags comment block at the end names exactly the options `precompiler_logic.h` derives. A new switch in
  `STELLA_DEFAULTS` fails this test until the Configs list it.
- `test_no_sink_machinery`: no Stella Config, nor `STELLA_DEFAULTS` alone, defines a `SINGLE_STAR_*`, `SINK_*`,
  `STARFORGE_*`, `STARS_APPROACH*` or `SPECIAL_POINT*` macro, except `SINGLE_STAR_SINK_FORMATION` (the upstream alias of
  `GALSF_SFR_CRITERION`), which a probe checks to be 64, as is the derived `GALSF_RESOLVEDISM_SF_CRITERION`; a Config that does
  not preprocess fails. `test_sink_guard_fails_when_it_should`: `GALSF_SFR_CRITERION=(80)` and an injected `SINK_CALC_DISTANCES`
  fail it. `test_sf_criterion_is_64_only`: another bit in `GALSF_SFR_CRITERION`, `GALSF_RESOLVEDISM_SF_CRITERION` set by hand, or
  `STELLA_DEFAULTS` without `GALSF_SFR_CRITERION` stop the build.
