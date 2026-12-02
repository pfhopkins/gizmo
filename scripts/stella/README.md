# Stella production configurations

`Config_stella_{default,cloud,galaxy,zoom,tallbox,wlm}.sh`, `stella_{cloud,galaxy,zoom,tallbox,wlm}.params`: the production
set in this tree's flag and parameter names. The Stella model ("stella") is `Config_stella_{cloud,tallbox,wlm}.sh`: the physics of
acceptance set 2 without the per-stage energy trace (`OUTPUT_ENERGY_STEP_TRACE`, off by default); `Config_stella_zoom.sh` is the
model with high-z chemistry (network 17, primordial helium, Pop III, no radiation pressure). Each has a `_nowinds_norp`
variant without stellar winds and radiation pressure (Type Ia stays). `stella_wlm.params` is `acceptance/wlm_m10.params` with
the tables from the cache, `InitCondFile` to set, uncapped gas smoothing lengths and the production `TimeLimitCPU`; `Template_Config_stella.sh` lists the options of the paper runs
(CR fluid, KETJU, nets 15 and 17, moment transport). The configs are complete: every switch of the model is an active line,
grouped (hydro and gravity, star formation, feedback, radiation, chemistry/cooling/metals, outputs). The flags `STELLA_DEFAULTS`
switches on (`[SD]`) are written out; the `STELLA_DEFAULTS` line stays because the code reads the name (begrun banner, a build
check). The SGChem module's own switches (`[SG]`, set in `src/cooling/sgchem/sgchem_config.h` from SGCHEM, METALS and the TreeCol
flags) are listed too; deleting such a line does not turn it off. The flags `precompiler_logic.h` derives from the lines are named
in a comment block at the end (setting them by hand can stop the build). `test/stella_configs` checks all three. Acceptance
configs and parameter files: `acceptance/`. The configs add these opt-ins to `STELLA_DEFAULTS` for the production runs: `GALSF_FB_PHOTOIONIZATION_PER_DIRECTION`, `GALSF_FB_MECHANICAL_BEFORE_HYDRO_FORCES` (the deposit before the forces; not in the zoom), and radiation pressure
(`GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS`, disjoint bands as stella_dev's `GALSF_RESOLVEDISM_RADIATION_BANDS_DISJOINT`) in cloud, default, galaxy and tall box; the zoom has no radiation pressure (zoom reference, Uli 2026-11-18).
Set `InitCondFile` (and `BoxSize` for the zoom) in the params. `StellarTablesFile` and `SGChemTablesPath` stay `SET_ME`:
GIZMO then reads the tables from the cache of `scripts/get_stella_deps.sh`.

New machine (in development): clone, then once `scripts/get_stella_deps.sh` (tables and SUNDIALS; with `--ketju`, or a `Config.sh` with
`KETJU_REGULARIZATION`, also MSTAR against the Kokkos of your `SYSTYPE`), then `make` and run. Run the setup in the build
environment; a rerun only checks. Cache: `~/.stella-deps`, or `$STELLA_DEPS_PREFIX` (export it for `make` and runs too).
Details: Stella section of `docs/gizmo_documentation.md`; test: `test/stella_deps`.

- cloud: periodic box with isolated gravity, `SGCHEM_KEEP_IC_ABUNDANCES`, attenuated CR rate (MakeCloud ICs).
- galaxy: open boundaries; dwarf-galaxy parameters (0.1 solar, 400 kpc box, 1 Gyr).
- zoom: comoving, periodic with a PM grid and nested PM grid; needs SGChem's UV background support. Softenings, `InitGasTemp`,
  the PM grid and the split and merge masses are placeholders to be set from the IC. The zoom sets neither
  `GALSF_FB_MECHANICAL_BEFORE_HYDRO_FORCES` nor `RESOLVED_ISM_FB_AFTER_CLOSING_KICK`: the mechanical feedback is deposited at its
  default place in the step; its feedback timing is not final yet. `RESOLVED_ISM_FB_AFTER_CLOSING_KICK` (in no Stella config): all
  feedback after the closing kick, and the hydro pass redone after SN/Ia deposits (gizmo2017 order; the repeat applies no second
  metal exchange); `RESOLVED_ISM_RECOMPUTE_HYDRO_POST_FB` adds wind, AGB and radiation-pressure deposits. The old names `FB_G17_BOUNDARY_INJECTION` and `GALSF_FB_HYDRO_RECOMPUTE_AFTER_FEEDBACK` stop the build.
- tall box: `GRAVITY_PERIODIC_XY` (2D Ewald) plus the Hu+21 potential; `STELLA_DEFAULTS` without band fluxes: a uniform FUV field and CR rate
  scaled with the recent SFR (`ISRF_AND_CR_RATE_SCALE_WITH_RECENT_SFR`), radiation pressure at the star.

`check_config_reads.py SRC_DIR FILES...` lists every flag and parameter the code does not read (test/stella_configs).
`MULTIPLEDOMAINS`, `NO_ISEND_IRECV_IN_DOMAIN`, `MaxMemSize` and `BufferSize` are not read in this tree and are not set. `TimeBetStatistics` is the cadence of ledger.txt rows (read with
`OUTPUT_MASS_METAL_ENERGY_LEDGER`; unset, one row at the start).
`TimeInstantSN` is read only with `GALSF_RESOLVEDISM_INSTANT_SN`, which no config sets. Absent from the params: `MaxMassForParticleSplit` (derived from the IC), `CritOverDensity` (fixed 1000).
`PhotoionMaxTimestep` is not set: the default of 10 kyr applies, so a source need not solve every step.
`MaxStellarTimestep` 1e4 yr (code default 50 kyr) is the whole single-star step rule: a star dies at its first step past its lifetime, at most one step late.
