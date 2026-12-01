# treecol_pixels

Per-direction (HEALPix) columns and stellar band fluxes from the gravity walk (`GALSF_RESOLVEDISM_TREECOL_PIXELS...`,
design: per-pixel columns and fluxes inside the existing TreeCol accumulation). Every run stops after the first gravity
computation: `TEST_DUMP_TREECOL_PIXELS_AND_EXIT` (test only) writes the tree radiation inputs and results as text to
`output/treecol_dump_*.txt`.

| test | checks |
|---|---|
| `test_pixel_columns_and_fluxes` | every cell's 12 pixel columns (dust-weighted, H2, CO; within `TreeColShieldingLength`) and stellar band energy densities against direct sums over all particles: columns median <= 1e-2, p99 <= 5e-2 (tree error); fluxes median <= 2e-3, p99 <= 3e-2; 1 and 2 ranks |
| `test_columns_softened` | softening of 1 pc (kernel radius 2.8 pc) on a 1.7 pc lattice: the columns follow the direct sum with 1/r^2 softened by the gravity kernel inside 2.8 pc (median <= 1e-2, p99 <= 5e-2) |
| `test_chemistry_inputs` | SGChem field per cell from the tree energy densities (6-13.6 eV pixels floored at 0.324e-2/12): G0, G0_LW, G0_dust (1e-6): band-resolved with `GALSF_FB_RADPRESSURE_SINGLE_STAR_BANDS` or `SGCHEM_NUV_OPTICAL_FROM_STELLAR_BANDS`, else = G0 |
| `test_radial_shells_attenuate_bands` | `GALSF_RESOLVEDISM_TREECOL_PIXELS_RADIAL_SHELLS`: stored stellar bands attenuated by dust per (pixel, shell) in the walk, against a direct sweep over all particles (tree-error bars; 1, 2 ranks) |
| `test_radial_shells_without_dust` | without dust the sweep returns the unattenuated pixels (3e-6, float storage) |
| `test_ionising_sources_and_absorbers` | ionising energy and photon rate as the tables in two tree source bins (1e-10), root sums, H-ionising absorber masses per cell and in the root (1e-12) |
| `test_ionising_sweep` | photon and energy flux of each cell against a direct sweep through the HI column at NSIDE 2 (median 20 %, tree error at tau ~ 1) |
| `test_radial_shells_photon_cap` | 500 Msun cells: implied absorption over all cells = 6-13.6 eV emission (2e-3) after the cap; 2 ranks |
| `test_radial_shells_photon_cap_comoving` | the same at a = 0.5 in a comoving run: the stored energy densities are physical, the cap must not rescale them by a^2 (absorption/emission 4.0 before the fix); 2 ranks |
| `test_radial_shells_host_equals_device` | shells: device walk repeats bitwise, equals the host walk to float sums (1e-5), 1 rank x 4 threads |
| `test_far_field_g0` | after five steps with chemistry, one star dying in between: tree 6-13.6 eV field = direct sum over current star luminosities (median 1e-2, p99 5e-2), dead star dark; 2 ranks |
| `test_cosmic_ray_rate` | SGChem cosmic-ray rate per cell: `CR_SCALE_WITH_G0` (G0/1.7) x rate clamped to [1e-21, 2e-16] (1e-12); `CR_BACKGROUND_IONRATE_ATTENUATED` rate x STARFORGE attenuation of the 12-pixel gas column, against the formula on direct-sum columns (median 1e-2, p99 5e-2), both sides of 1e21 cm^-2 |
| `test_cosmic_ray_fluid_rate` | with `COSMIC_RAY_FLUID`: SGChem rate per cell = his `Get_CosmicRayIonizationRate_cgs` (1e-5 e_CR + 1e-21 Z/Zsun + 1e-19 Fe/Fe_sun, 1e-12); the e_CR term is 0.9612 x the reference implementation's 3e-17 e_CR/1.8 eV cm^-3 |
| `test_slab_shielding` | n_H ~ 1e3 slab lit by one 40 Msun star 3 pc in front (G0 ~ 300 at the face), 20 steps of chemistry (0.15 Myr): on the star's axis the cells more than 2 pc deep (N_H >~ 5e21 toward it) reach x_H2 > 1e-2 and >= 30x the lit face (the chemistry uses the pixel columns for dust, H2 and CO shielding) |
| `test_slab_shielding_finer_pixels` | (narrow) the slab of `test_slab_shielding` with 48 and 192 pixels through the chemistry: same bars, deep x_H2 within a factor 1.5 of the 12-pixel run |
| `test_pixels_stored_as_16bit_log` | default storage: every stored pixel column and 6-13.6 eV energy density lies on the 16-bit log10 grid and equals the float build (`GALSF_RESOLVEDISM_TREECOL_PIXELS_STORED_AS_FLOAT`) to half a step (3.5e-4); zeros stay zero; species masses and band totals identical; G0, G0_LW, G0_dust to 3.5e-4 |
| `test_host_equals_device` | device walk = host walk cell outputs (float storage build, at most one float rounding step) and device repeat bitwise; 2 ranks x 2 threads and 1 rank x 4 threads (parameter `GravityHostWalkBelowActive` selects the walk) |
| `test_radiation_mass_cut` | `IMFSampleStellarMassCut` 0.5: main-sequence stars of 0.1-0.5 Msun are dark in every band (they would shine in NUV and optical), 0.6-8 Msun stars shine as the tables; root node = sum of the shining stars |
| `test_node_species_masses` | node dust-weighted gas, H2 and CO masses: cells as the chemistry inputs, root node = sum of the cells (1e-12) after the first tree build and after three steps of chemistry and drift; 1 and 2 ranks |
| `test_dust_to_gas_independent_of_metallicity` | build with `SGCHEM_DGR_INDEPENDENT_OF_METALLICITY`, `SGChemDustToGasRatio` 0.5, cell Z from 0.1 to 3 solar: every cell's dust-weighted mass is 0.5 x its mass (1e-12); the chemistry and radiation pressure read the same function. Before: scaled with Z (up to 3x off) |
| `test_dust_to_gas_from_live_dust` | build with `GALSF_ISMDUSTCHEM_MODEL=(1+2)`, live carbonaceous dust 0-2 % of the gas mass per cell: every cell's dust-weighted mass is its dust mass / 0.01 (1e-12), with the dust model. Before: from the cell metallicity |
| `test_star_band_luminosities` | single-star band luminosities (PE, LW, 6-8 eV, NUV 3.444-6 eV, OPT) equal the stella-tables interpolation at the current age (1e-10), disjoint sum identity (1e-12), LW <= PE, root node = sum of the stars; 1 and 2 ranks |

Parameter: `TreeColShieldingLength` [pc], pixel columns only from mass closer than this (0 = no limit).
`IMFSampleStellarMassCut` [Msun], default 0.5: single stars at or below this drawn mass emit no
radiation (saves their table lookups; their light is negligible).

Inputs: `SUNDIALS_DIR`; the stellar and chemistry tables from `GIZMO_STELLA_TABLES_DIR` (else installed by
`scripts/get_stella_tables.sh`); `SGCHEM_TABLES_DIR` overrides the chemistry-table directory.
