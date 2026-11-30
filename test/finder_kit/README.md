# Finder kit: SUBFIND_HBT + SUBCLUSTER + SUBCLOUD on snapshots of another simulation

Post-processing (GIZMO `RestartFlag 3`) of the three finders on the snapshots of a run made with another code or version: subhaloes and
their merger links (SUBFIND_HBT), star clusters (SUBCLUSTER), gas clouds (SUBCLOUD). Written for a dwarf-galaxy merger whose code,
version, resolution and H2 content are not known yet. Needs python3 with numpy and h5py, and a COPY of the GIZMO tree this kit sits in
(`git archive <commit> | tar -x -C <dir>`: the job builds inside it and overwrites its Config.sh; it refuses a git working tree).

## Files

| file | what |
|---|---|
| `preflight.py` | opens one snapshot, lists every field the finders need (present, under another name, missing), the header and its units, checks that the particle keys (ID, child number) are unique, prints the FOF linking length, ends with `VERDICT READ AS IS` / `CONVERT` / `NOT SUPPORTED` |
| `convert.py` | fixes the simple gaps: other field names (e.g. GADGET's `SmoothingLength` is GIZMO's `KernelMaxRadius`), masses from the MassTable, missing child numbers, missing kernel radii, multi-file snapshots, units, double precision, Arepo wind particles, Metallicity to one column, IDs at or above 2^32 (ID map); writes one single-precision GIZMO-readable file. It stops instead of guessing on duplicate keys (keys must persist between snapshots), on an unknown comoving flag and on missing cosmology |
| `Config_finder_kit.sh` | build options: FOF, SUBFIND_HBT (fixed softening), SUBCLUSTER, SUBCLOUD, GALSF (formation times), METALS (total Z), OPENMP; add `BOX_PERIODIC` for a periodic box; a zoom sets FOF_SECONDARY_LINK_TYPES=1+16 |
| `finder_kit.params` | parameter file, every finder parameter at the agreed default (H2 fraction >= 0.5: only useful in an SGCHEM build, OWN_CONFIG=1), one comment per line; lines marked SET belong to the run |
| `finder_kit_density_only.params` | the same with `SubcloudMinH2Fraction 0`: clouds = dense gas only; the job's default (the kit's build has no SGCHEM, so it sees no H2) |
| `finder_kit.sbatch` | job template: pre-flight, conversion, build, the snapshot runs in time order, every check below |
| `tools/` | check tools: `t3_tools.py links` (halo links), `subcluster_catalogue_check.py`, `subcluster_links_check.py`, `kit_summary.py` (conservation); the cloud check is `../subcloud_unit/subcloud_check.py` |

## Steps

1. `python3 preflight.py <first snapshot>` (and the last one). `NOT SUPPORTED`: the line `MISSING` says what is needed (a run without
   gas density cannot have clouds; without positions, velocities or IDs nothing works). Ask the author for units if the file has none.
2. H2: with `SGChemTracAbund` (GIZMO SGChem) or `ChemicalAbundances` (Arepo SGChem, column 0 = x_H2) the default H2 selection is possible
   only in a build with SGCHEM and the same network: build with the run's own configuration plus the finder options (`OWN_CONFIG=1` in the
   job template, `convert.py --keep-sgchem` if names differ). Any other H2 field (e.g. `MolecularMassFraction`) or none: use
   `finder_kit_density_only.params` (an input path for other H2 fields is not built).
3. Edit the SET lines of the parameter file: comoving or not, BoxSize, cosmology, h (GIZMO takes these from the parameter file, the check
   tools from the snapshot header: they must agree), the run's softening per type and, for comoving runs, its physical maxima (the binding
   energies use them), MaxMemSize. Non-cosmological run: keep Omega0 1, OmegaBaryon 0; FOF then links at LINKLENGTH (default 0.2) x (m_DM / rho_crit)^(1/3),
   `preflight.py --linking-kpc B` prints the LINKLENGTH for a chosen length B.
4. Merger ICs often hold old disk and bulge stars as types 2 and 3: they join the FOF groups (secondary link types) and the binding
   energies, but only type-4 stars can be cluster members (in a zoom, types 2 and 3 are low-resolution dark matter: link types 1+16).
   Old stars written with a negative formation time (GIZMO ICs) are kept; only Arepo's wind particles are dropped. Gas cells and stars must keep unique (ID, child) keys between snapshots: the
   links between catalogues follow these keys.
5. `sbatch finder_kit.sbatch` with `SRC`, `WORK`, `SNAPS` (time order), `NUMS`, `PARAMS`, `EXTRA`, `CONVERT` set (header of the script).

## Resources (measured on the fix2 zoom, 75 M particles, 22.7 M of them in groups)

- Reading and gas density: 60-85 s on 112 tasks. FOF: 5-6 s. SUBCLUSTER: 1-45 s, SUBCLOUD: 2-3 s on task 0.
- SUBFIND_HBT: almost all of the time is the unbinding of the largest group, done by one task: about 2e-4 s per member on one thread
  (7.2 M members: 1,250 s; 18.5 M members with 1,529 subhaloes: 4,514 s); OpenMP threads speed it up about 5x with 4 threads
  (zoom 011-013: 64 / 201 / 277 s on 112 x 1 against 18 / 40 / 54 s on 24 x 4). Use few tasks with 4 threads: 18 x 4 on a 72-core Raven node.
- Memory: task 0 gathers every group member (about 0.3 kB each: 22.7 M members = 7 GB) on top of its share; per task MaxMemSize of about
  1 GB per million particles per task for the kit's build (the full Stella build needs about 3.5 GB). Rule: node memory >= tasks x MaxMemSize
  + 0.5 GB per million group members. One node holds up to about 100 M particles; a larger run needs a larger-memory node.
- Time per snapshot for a run of N million particles whose largest group has M million members: about 1 + 0.2 N / tasks minutes plus
  M x 200 s / (threads speed-up). Chain snapshots in time order (each run reads the previous catalogue); several jobs if they do not fit 24 h.

## Checks and bars (what a pass looks like)

Every bar is printed `PASS` / `FAIL` or with an exit code by the job template. A failed or missing check is not a pass.

Per snapshot:
- **Clusters** (`subcluster_catalogue_check.py`): (a) counts and offsets consistent; (b) no member twice, every member a type-4 star of the
  snapshot; (c) host references resolve, the host subhalo holds the largest share of the cluster's mass; (d) ClusterMass = sum of member
  masses, metallicity and mean age recomputed; (e, f) with a previous catalogue: every link shares members and every previous cluster of
  >= 100 stars has a successor; (h) structure and kinematics recomputed from the members (radii, dispersion, energies, angular momentum,
  shape, ages, core) to 1e-4 (core 1e-3).
- **Clouds** (`subcloud_check.py snapshot`): every member a gas cell of the snapshot that passes the selection recomputed from the snapshot
  (density, H2 if used, the header's parameters), no member twice, masses and mean density recomputed (1e-6), every cloud above the
  minimum (32 cells and 100 Msun), host references resolve, link files consistent.

Per pair of consecutive snapshots:
- **Halo links** (`t3_tools.py links`, only where the earlier catalogue has subhaloes): link files well-formed (numbers, ranges, progenitor and descendant chains visit each object once);
  >= 98% of the subhaloes with >= 100 members have a descendant through their tracked members alone.
- **Cluster links** (`subcluster_links_check.py`, only where the earlier catalogue has clusters): files exist, numbers and ranges right, Dissolved = 1 exactly where there is no
  descendant, chains visit each previous cluster once, every link shares members.
- **Conservation** (`kit_summary.py`): M1 each key once per catalogue; M2 SubhaloMass = sum of the members' snapshot masses (1e-6);
  M3 every dark-matter particle of a previous subhalo with >= 100 members exists in the next snapshot; M4 a cloud's shared and surviving
  gas mass never exceeds its mass.

What a pass looks like in a merger: before the merger the two galaxies are two subhaloes (or two FOF groups) with >= 100 members each;
after it one subhalo has both as progenitors (`current_subhaloes_with_two_or_more_progenitors_ge100` >= 1 in the kit_summary report) and
the smaller one either survives as a satellite or ends as a progenitor; clusters formed in the merger appear as new entries (ClusterPrevNr
-1) and older clusters keep successors with most of their stars (`stars_of_previous_clusters_present_at_n` close to all); clouds have short
lives: links between snapshots far apart in time (more than a few Myr) are expected to be few or none. Both selection variants should
pass all checks; with the default H2 selection a run with little H2 finds no clouds (fix2 zoom: dense gas holds about 0.1% H2 by mass),
which is a result, not a failure, as long as the checks pass.

What is not checked here: agreement across task counts (not a correctness criterion for a run; the finders gather each group on one task
in key order, so their catalogues of one snapshot do not depend on the task count, which the GIZMO tests check separately), and the halo
catalogue against another finder (done for GIZMO's own snapshots against GADGET-4).

## Tested

End to end on Orion on the fix2 zoom snapshots 015-017 (record: `reports/subfind_hbt_study.md`, section 12.18): converted (Metallicity
28 -> 1 column) and run with the kit's build and the density-only variant on 24 x 4; and with the zoom's own Stella configuration and the
default H2 selection on the files as they are.
