# GIZMO-ML N-Body Acceleration Modules — User Guide & Hardening Status

This document describes the three production-track, **0-byte** (`sizeof(particle_data)` unchanged) on-the-fly N-body acceleration modules on branch `gizmo-ml`, their compile-time `Config.sh` flags, exact physics contracts, known limitations, GPU execution status, and validation suites.

> **Status:** Experimental N-body acceleration modules. Keep individual flags explicit — do **not** treat them as a black-box universal speedup. Each module targets a distinct physical regime and has explicit eligibility and accuracy contracts documented below.

---

## 1. Quick-Reference Matrix

| `Config.sh` Flag | Target Regime | Eligible Types | Bytes Added to `particle_data` | Prerequisites | Host vs GPU Execution |
|---|---|---|---|---|---|
| `ML_NBODY_ACCELERATION` | Convenience wrapper enabling `ML_SHARED_FIELD_PATCHES` + `ML_SFP_SPARSE_POISSON` + `ML_DEEP_ORBIT` (all remain individually selectable; `GRAVITY_FEWBODY_MULTIPLES` stays opt-in) | Collisionless `1..4` | `0 B` | `COMPUTE_TIDAL_TENSOR_IN_GRAVTREE` | See individual modules below |
| `ML_SHARED_FIELD_PATCHES` | Dense softening-overlapping clusters (`d_nn << h_soft`, `>=24` active particles in a `0.20*h_soft` cube) | Collisionless `1..4` (type-blind gas+star extension in progress) | `0 B` | `COMPUTE_TIDAL_TENSOR_IN_GRAVTREE` (enabled by `OUTPUT_TIDAL_TENSOR`, `ADAPTIVE_TREEFORCE_UPDATE`, etc.) | Selection + 34-param quartic fit currently on host OpenMP (device Kokkos port in progress); anchor & fallback walks on GPU |
| `ML_SFP_SPARSE_POISSON` | Sparse smooth collisionless fields (`d_nn > h_soft`, octree clump veto, 19-coeff fit from 24 training + 8 holdout Huber anchors) | Collisionless `1..4` | `0 B` | `ML_SHARED_FIELD_PATCHES` | Currently host octree select + fit (device Kokkos port + FIRE-big tail trace in progress) |
| `ML_DEEP_ORBIT` | Deep-rung collisionless hierarchies (bulge/cusp/nucleus stars `>=2` bins below the gas/halo floor, `<=18%` of collisionless particles) | Collisionless `1..4` (excludes Type `0`, Type `5`, young `<50 Myr` stars under `GALSF`) | `0 B` | None | Rank-0 sample fit (`<=8,192` samples) + `Kokkos::parallel_for` KDK member sub-integration on `Kokkos::DefaultExecutionSpace` (migration to persistent device ML engine in progress) |
| `GRAVITY_FEWBODY_MULTIPLES` | **Classical deterministic** collisional hard binaries, hierarchical triples, quadruples, compact `N = 2..16` multiples (`src/gravity/fewbody_multiples.{h,cc}`) | Type `5` sinks under `HERMITE_INTEGRATION` (`ComovingIntegrationOn == 0`) | `0 B` | `HERMITE_INTEGRATION` with Type-5 bit (`32`); opt-in only | Distributed across MPI ranks (`grp_id % NTask == ThisTask`) + OpenMP per rank; device-readable Hermite exclusion table for exact CPU–GPU parity |

**Archived Prototypes:**
- `ML_SMOOTH_ORBIT` & `ML_LOCAL_ISLANDS`: Earlier prototypes archived on git tag `archive/ml-nbody-prototypes` (removed from `gizmo-ml`). Classical v1 baseline archived on git tag `archive/classical-nbody-optimizers-v1`.

---

## 2. Physics Contracts & Known Limitations

### 2.1 `ML_SHARED_FIELD_PATCHES`
- **What it does:** Partitions active eligible collisionless particles into rank-local cubes of width `0.20 * h_soft`. Cubes with `>=24` active particles walk `10` farthest-point exact anchors through the native gravity tree, fit a 34-parameter curl-free quartic potential (`Phi`, `a`, tidal tensor `T`, and Galilean-invariant `GravJerk` when enabled), validate on `2` exact holdout anchors, and synthesize forces for interior particles. Any failed patch falls back to the exact native walk.
- **Proven production regime:** Dense softening-overlapping star clusters (`FIRE-big` 291.8M particles on Horizon GB200: `1.48×` `tree+gravity`, `1.54×` `treeimbal`, `1.25×` total, `97.9%` acceptance, `PartType4` tails at `~1.3×` baseline GPU noise).
- **Where it does NOT fire:** Sparse collisionless systems (`d_nn >> h_soft`, e.g. `m13z0_adiab`, `fire2ics`) and gas (`PartType == 0`, excluded because adaptive gas softening has `~32` neighbors per `h`, so `24` cells cannot fit in a `0.20*h` cube, and gas walks carry side outputs such as sink approach/feedback clocks).

### 2.2 `ML_DEEP_ORBIT`
- **What it does:** Detects when a minority (`<=18%`) of collisionless particles sit `>=2` timebins below the minimum gas/sink/halo bin (`B_cut <= min_other`, jump `2..4` bins). Gathers up to `8,192` samples to rank 0, fits up to `16` multi-center 16-knot radial-spline + traceless-tide potentials `Phi_c(r - x_c(t))` (with fitted inner power-law slope `gamma in [0, 1]` to handle both `r^-1` Hernquist cusps and harmonic Plummer cores), pre-validates every candidate member's instantaneous acceleration residual **before** bin promotion (particles failing the residual bound stay on native KDK — zero frozen-acceleration stragglers), privately KDK-sub-integrates promoted members across `[ti_open, ti_close]`, publishes chord velocities + `P[i].dp`, and restores exact `(x_end, v_end)` at close and snapshots.
- **Proven production regime:** Deep-rung cosmological/galactic nuclei (`m13z0_adiab` 31.5M particles on Horizon GB200: `26.5×` on `bin<=42` gravity, `6.04×` fewer global sync-points, `2.63×` total gravity, `1.86×` total / `1.88×` ex-IO, `+0.073%` stellar `dKE/KE`).
- **Known limitations (empirically measured):**
  - **Bars / triaxial rotating potentials (DO NOT USE for secular bar studies):** Empirically verified on a live bar-unstable disk + compact bulge + halo (`2.71×` speedup, `1,002` windows): replacing inner-bulge/inner-bar orbits with an axisymmetric spline + lab-frame-fixed tide **damps the growing `m=2` bar instability** (`A_2` drops from `0.220` in `BASE` to `0.025` in `ML_DEEP_ORBIT`, suppressing the `-2.5%` secular disk-to-halo `L_z` transfer). Do **not** enable `ML_DEEP_ORBIT` for rotating bar or secular torque-exchange simulations.
  - **Private/native reciprocity during massive core flybys:** When a native perturber of `5%` of the cusp mass plunges directly through a promoted core (`r = 0.4 a`), non-reciprocal chord drift yields `|ΔP|/P ~ 3.7%`, `|ΔE/E| ~ 1.6%`, `|ΔL/L| ~ 1.2%` (vs `0.3% / 0.3% / 0.07%` in native KDK).
  - **Discrete 2-body relaxation / SMBH loss-cone refilling:** By design, smooth-potential sub-integration suppresses discrete N-body shot noise (in 3-seed `50 t_dyn` Hernquist tests at `4.82×` speedup, `r_10/r_50/r_90` and `gamma(t)` stay within the 3-seed `±1σ` band while `r_1` stays ~20% tighter due to suppressed 2-body core heating). Do **not** use `ML_DEEP_ORBIT` to measure collisional 2-body relaxation, core collapse, or SMBH binary loss-cone refilling.
  - **Narrow timestep distributions / gas-floor dominated runs:** Cleanly inert (`windows = 0`) when `min_other - min_coll < 2`.

### 2.3 `GRAVITY_FEWBODY_MULTIPLES` (Classical Deterministic Sub-Integrator in `src/gravity/`)
- **What it does:** Groups deep-rung Type-5 sinks (`native_bin < B_cut <= min_other`) via pairwise + hierarchical CoM-binding connected components of size `N = 2..16` (up to `1,024` simultaneous groups). Verifies exact planned-vs-committed key-set equality before solving, distributes group integrations across MPI ranks (`grp_id % NTask == ThisTask`, OpenMP parallel within each rank) with an adaptive 4th-order Hermite PECEC integrator (with 1-iteration time-symmetric substep refinement for `e -> 0.99` pericenters) using exact GIZMO softened pair forces + top-8 moving external sinks / other-group CoMs + mass-weighted COM smooth background. Replicates only compact `GroupEndpoint` (~2.1 KB/group) while keeping 17-knot trajectories on the owning rank, enforces an end-of-window internal-energy / external-work conservation gate (`|ΔE_int - W_ext| / |E_int| < 1e-3`), persists seamlessly across `domain_Decomposition` and periodic box-randomization frame shifts (`BOX_PERIODIC`), triggers an early close on mid-window sink mass mutations, keeps GPU and host Hermite source prediction consistent, and serves exact synchronized `(x(t), v(t))` to `IO_HERMITE_SYNC`.
- **Proven production regime:** Hard collisional binaries, hierarchical triples, quadruples, and compact multiples (`132×` on `test/fewbody/test_triple.py` with `|dE/E| = 7.9e-5` and `57×` tighter `|dL/L|`; `10^4`-orbit high-eccentricity Kepler test up to `e = 0.99` with `max |ΔE/E| = 1.43e-5` and `max |Δe| = 1.44e-7` in `5.9 s`; `48.6×` on a 500-star collisional Plummer cluster; `12.8×` sync-point collapse / `3.33×` steady-state rate on Horizon GB200 23.79M-gas + 721-binary STARFORGE GMC).
- **Known limitations (empirically measured):**
  - **Non-cosmological only:** Inert when `All.ComovingIntegrationOn != 0`.
  - **Components with `N > 16`:** Skipped cleanly (requires a dedicated regularized chain or GPU direct-summation cluster integrator).
  - **Close-flyby reciprocity:** During a close `25 a` hyperbolic flyby of a live external perturber (`111×` speedup), `|ΔE/E|` matches baseline (`1.66e-5` vs `1.58e-5`), while chord-drift/Taylor-extrapolated recoil introduces `|ΔP|/P = 6.4e-4` and `|ΔL/L| = 3.3e-3` (vs `5.0e-6` / `1.4e-4` in baseline).
  - **Gas-floor coupling in STARFORGE:** Does not modify gas timestep limiters (`SINGLE_STAR_FB_TIMESTEPLIMIT` / outflow Courant). Note that during a window, in-flight sinks drift on their chord velocity `v_chord`, so gas within a few binary separations sees chord-drifted sink positions/velocities until close.
  - **SMBH binary hardening in a live stellar cusp:** Type-4 stars are not admitted into Type-5 few-body groups, so discrete star–BBH slingshot encounters require a hybrid encounter-region solver.

---

## 3. Restart, Snapshot & Diagnostic Contracts
- **Restarts:** Periodic, stop-file, wall-limit, and final-time `restart(0)` calls are all gated or force-closed so no open `ML_DEEP_ORBIT` or `ML_FEWBODY_MULTIPLES` window is ever written into a restart file.
- **Snapshots:** Both `ML_DEEP_ORBIT` and `ML_FEWBODY_MULTIPLES` hook `io.cc` (`snapshot_begin` / `snapshot_end`) to write exact physical `(x(t), v(t))` (compatible with `IO_HERMITE_SYNC`) without adding permanent HDF5 fields.
- **End-of-run telemetry:** Each active module prints a single-line summary at finalize (`windows`, `promoted`, `stragglers`, `early_close`, `patches`, `walks_saved`, max-rank host seconds).

---

## 4. Validation & Regression Suites
Run locally with `pytest`:
- `pytest -v test/ml_deep_orbit/test_ml_deep_orbit.py` — `ML_DEEP_ORBIT` multi-peak cusp/core/S1/ID checks.
- `pytest -v test/ml_fewbody_multiples/test_ml_fewbody_multiples.py` — hierarchical triple (4 MPI ranks, Kozai-Lidov), multiphysics gas + triple, and 100-star collisional mini-cluster.
- `pytest -v test/ml_nbody_validation/test_ml_nbody_validation.py` — consolidated 5-regime validation with all three modules compiled together in a single union binary (dense softened clusters, Galilean-boosted core, major galaxy merger, STARFORGE cluster + gas, and gas-floor null control).
