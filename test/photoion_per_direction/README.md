# photoion_per_direction

Per-direction photoionisation around single stars (`GALSF_FB_PHOTOIONIZATION_PER_DIRECTION`). Design note:
design_photoionisation_pixelised.md.

Problem: a 32^3 lattice of 1 Msun cells at n_H = 10 cm^-3, no gravity, no cooling (the gas stays static), with single
stars from the stellar-evolution tables.

Checks:
- `test_ionising_stars_in_the_photoionisation_bin`: the step of an ionising star is capped. With MaxSizeTimestep 20 kyr
  and PhotoionMaxTimestep 1 kyr, a 35 Msun star 1 Myr old steps at most 1 kyr, while the gas keeps its coarse step. A 35
  Msun star 1000 yr old steps onto its ionising onset (15 kyr) and then keeps to the same cap. Without the cap both stars
  step with the gas.
- `test_stromgren_sphere`: a 35 Msun star 1 Myr old near the centre (Q = 7.7e48 /s, Stromgren radius 12.7 pc, 9 cells).
  Per pixel the front is where the cells' recombination rates (case B, 2.6e-13 cm^3/s, at each cell's density), summed
  outward, use up Q/12. The smallest and largest of the 12 fronts (log columns 10, 11) lie within one cell of the
  Stromgren radius. Without the change there is no photoionisation log.
  With the stamp (cells inside the fronts ionised until the next multiple of the cap step, `PhotoionizedUntil`): the recombination rate of
  the ionised cells is Q to 2% (measured 0.9994-0.99999; log column 7), their volume radius lies within one cell of the
  Stromgren radius, and static gas keeps the same cells at every solve. Without the stamp column 7 is 0.
- `test_search_radius_beyond_the_box`: the same star with the gas above it removed, so the upward pixels never spend their
  budget and the search sphere grows to `PhotoionMaxSearchRadius`. With 0.02 kpc (below half the 45 pc box) log column 7 is at
  most 1.02; with 1 kpc and 50 kpc (beyond the periodic box) it equals that run's to 2 % at every solve. Found in
  energy_step_trace_sn (10 pc box, 50 kpc): the bins of R/64 were far wider than the box, so the interpolated front lay beyond
  every cell and all cells were claimed (column 7 up to 5.3; GKS-TI21).
- `test_ranks_and_order`: 1, 2 and 4 ranks and a permuted particle order give the same fronts, search passes and
  ionised cells (the histogram sums are integers).
- `test_overlapping_sources_share`: two identical stars 0.5 Stromgren radii apart. Every source first claims its own
  sphere; then, in rounds, a cell claimed by several sources bills each its share q_sc / A_c (integer weights from the
  photons each delivers to the cell), so fronts advance until the bills are paid once. The pair ionises 2.0 x the cells of
  one star (measured 6068 / 3035 = 1.999; 1.385 without sharing, where both stars bill the shared cells in full) and the
  union recombines at the summed photon rate (0.999); 1, 2 and 4 ranks give the same cells and rounds.
- `test_bright_and_faint_source`: a 35 and a 20 Msun star (Q ratio 7) 0.9 pc apart: the union recombines at the summed
  rate and its cells scale with it (1.146 vs 1.144; without sharing 1.002).
- `test_sgchem_reads_the_ionised_cells` (second build, SGChem network 5 as the cooling): inside the fronts the cells have
  ionised abundances (H+ 0.9998, molecules destroyed) and at least the energy of 1e4 K ionised gas, with no network solve
  Outside, the photons leave the cells untouched. The heating to 1e4 K is booked in the ledger row
  E_photoionisation_heating_erg, within 5% of the thermal energy the ionised cells gained; the chemistry rows hold the
  network only. Without the change the ionised cells stay neutral and cold.
- `test_quiet_steps`: a 35 Msun star 10 kyr old, onset at 15.3 kyr. Log column 12 counts the module's reductions and
  neighbour-loop calls since the previous row. The first solve comes within one step of the onset and every solve costs
  8 + 5 per search pass, nothing more: steps without an active ionising star count nothing. Whether a source is active
  rides the existing reduction of the highest active bin at the sync point.
- `test_each_source_solves_on_its_own_step` (1, 2 ranks; `TEST_PHOTOIONIZATION_ONE_STAR_ON_QUARTER_STEP`): two separate
  stars, one on a quarter of the other's step. Both solve on the long step, the short-step star alone on the three steps
  between. Each source's recombinations / Q (log columns 14, 15) stay within 2%. The snapshots' `PhotoionizedUntilTime`
  shows both regions ionised between the solves: another star's solve does not clear an inactive star's region.
- `test_overlapping_sources_on_different_steps` (1, 2 ranks, permuted order): the pair of the overlap test on different
  steps. The inactive star's last fronts count as claims in the solving star's bills. The pair holds 2.0 x the cells of
  one star, the star solving alone holds its half, each source pays its Q, and ranks and order give the same cells
  and rounds.
- `test_source_releases_cells_it_left`: a star moving at 1000 km/s drops the cells it left at its own next solve, not
  at the next long step; a star at rest keeps its region meanwhile.
- `test_restart_keeps_the_fronts`: the pair stopped halfway and continued with a larger TimeMax (the integer timeline
  halves): the fronts come back from the restart files (rounds > 0) and stamps and table follow the new timeline.
- `test_compact_exchange`: the histograms (12 pixels x 64 bins, 12 kB per source) do not travel in the neighbour-loop
  reply records. The rank holding the cells fills a pool by global source index; the non-empty bins go to the
  source's rank in one exchange per pass. Four separate stars on 4 ranks with a 0.02 MB communication chunk trigger no
  'cap ineffective' round (before the change: 2 records of 12.6 kB from one source already exceeded a round), and
  give the cells and fronts of 1 rank. All other photoion logs are bitwise unchanged by the change.
- `test_pool_slots_lost_to_claim_races` (`TEST_PHOTOIONIZATION_POOL_LOST_CLAIM_RACE`): a thread that loses the claim race
  for a source's histogram slot (routine on GPUs) leaves the slot it took unwritten. 24 stars of 20 Msun on 2 ranks, every
  first claim losing once, so the pool fills, grows and is allocated anew: at each pool clear every used slot holds -1 or
  the index of the source that owns it (`PI_POOL_CHECK ... bad=0`), and cells, sources and passes equal the plain build's.
  Before the fix a fresh pool held uninitialised indices, which the clear wrote through.
- `test_sgchem_outputs_of_ionised_cells` (SGChem build with `OUTPUT_INDIVIDUAL_COOLRATES`, `OUTPUT_CHEM_PHOTORATES`, G0 = 1.7):
  photoionised cells run no network, yet their snapshot rates are defined: cooling rates 0 (no cooling applied), photo
  rates those of the cell's field (uniform, no columns: equal to the neutral cells' to 1e-6), all finite. Gas and star
  mass constant to 1e-12; the gas energy change matches the ledger's photoionisation, chemistry and floor rows to 5%.
  Before the fix the ionised cells wrote an uninitialised output struct.

Performance (`run_performance.sh`, not part of pytest): one source, 10 steps with every cell
active; log column 13 is the wall time of each solve on the slowest rank.

The work of the solve itself does not grow with the cell count. What grows is the scan of the active particles for
sources, one particle read per active particle. Memory: +8 B per gas
cell in the cell struct (368 vs 360 B), +8 B per local gas cell in the claim buffer from the first solve, about 200 kB
per rank of histogram pool; nothing per particle; 4 B per single star (birth density); 160 B per live ionising source on
every rank (front table).

Variant: `Config_photoion_every_step.sh` is this Config with `GALSF_SINGLE_STARS_PHOTOION_EVERY_STEP` (the scheme `STELLA_DEFAULTS` sets): copy it to
`Config.sh` to run the test with every source solving at every step (the `PhotoionMaxTimestep` cap and the quarter-step star then do not apply).
