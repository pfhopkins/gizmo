# Stella acceptance runs

Three problems, two physics sets each; the Configs are complete (every switch of the model an active line, see
`../README.md`).

| problem | Config (set 1 / set 2) | parameter file | initial conditions |
|---|---|---|---|
| molecular cloud | `Config_set{1,2}_cloud.sh` | `starforge_M2e4.params` | `starforge_M2e4_m1.0_mol10K` (MakeCloud, 2e4 Msun, 1 Msun cells) |
| WLM-like dwarf galaxy | `Config_set{1,2}_default.sh` | `wlm_m10.params` | `wlm_m10_mg10.dat` (Gadget binary) |
| tall box | `Config_set{1,2}_tallbox.sh` | `tallbox.params` | `tallbox` (Hu+21 patch, 1 Msun cells) |

- set 2: the complete Stella model, the switches of `../Config_stella_{cloud,wlm,tallbox}.sh` (and `../Config_stella_default.sh`)
  plus `OUTPUT_ENERGY_STEP_TRACE`.
- set 1: set 2 without stellar winds (`GALSF_RESOLVEDISM_WINDS`), radiation pressure (`GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS`, and
  what it derives) and Type Ia supernovae (`GALSF_RESOLVEDISM_TYPE_IA`, `GALSF_RESOLVEDISM_TYPE_IA_CHANDRASEKHAR_MATTER`). It has
  no `STELLA_DEFAULTS` line, since that always sets `GALSF_RESOLVEDISM_TYPE_IA`; its other flags are written out.

The parameter files are the same for both sets. `TimeLimitCPU` is machine-specific (set for the job limit of the machine the
runs were made on), as is `MaxMemSize`, which this tree does not read and the files do not set. Copy the tables
(`scripts/get_stella_deps.sh`) to `tables/` in the run directory, or point `StellarTablesFile` and `SGChemTablesPath` at them.
