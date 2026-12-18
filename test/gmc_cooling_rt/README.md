# GMC cooling test

This test initializes a $$2\times10^4 M_\odot$$ giant molecular cloud at $1M_\odot$ resolution, runs it for about a crossing time, and verifies that the temperature-density statistics are in agreement with a pre-run setup, within a reasonable tolerance. This is the version that runs with on-the-fly radiation transfer. The gas starts neutral and in thermal equilibrium (`INITIALIZE_EQM_COOLING`, the default for this setup): `InitGasTemp` = 100 K in the params is only the starting guess for that solve.

This is a benchmark test. Failing this test does not necessarily imply that there is a problem, but rather indicates that something has changed that should be noted.

The reference is `gmc_cooling_rt_exact_2026-12d.hdf5`, fetched from the test-file mirror: gas started in thermal equilibrium. Older checkouts use `gmc_cooling_rt_exact_2026-12c.hdf5` (gas started at 61 K, which is what `InitGasTemp` = 100 K used to give; T up to 6% lower below n_H ~ 50; regenerated in 2026-12 with the pre-2024 MFM face-weight limiter, which lets the ISRF penetrate the cloud: urad_FUV 2.2-3.5x, T 1.2-1.5x the reference before it across the n_H bins), `gmc_cooling_rt_exact_2026-12b.hdf5` (before the face-weight change; with the line-cooling bath at the IR field's energy-density temperature), `gmc_cooling_rt_exact_2026-12.hdf5` (before the bath change; after the conservative M1 exchange across timebins and the radiation and cooling fixes merged with it), `gmc_cooling_rt_exact_coldstart_facemean_wakekick.hdf5` (before those fixes; with the wake-up kick for woken MFM cells, PR #68), `gmc_cooling_rt_exact_coldstart_facemean.hdf5` (before the wake-up kick), `gmc_cooling_rt_exact_coldstart.hdf5` (before the face-normal change) or `gmc_cooling_rt_exact.hdf5` (before the RT/microphysics fixes).

`test_gmc_cooling_rt_initial_thermal_state` reads the snapshot written at the start time of two short runs: with `INITIALIZE_EQM_COOLING_OFF` every cell must be at `InitGasTemp`, and by default the net cooling rate must be a small fraction of what the same gas has at `InitGasTemp`, with the cloud on the cold branch and the diffuse gas on the warm one.

Compile-time flags used for this setup:
```
  SINGLE_STAR_STARFORGE_DEFAULTS
  MAGNETIC
  COOLING
  SINGLE_STAR_FB_RAD
  METALS
  COOL_METAL_LINES_BY_SPECIES
  BOX_PERIODIC
  GRAVITY_NOT_PERIODIC
  ADAPTIVE_TREEFORCE_UPDATE=0.0625
  RT_SPEEDOFLIGHT_REDUCTION=1e-4
```
