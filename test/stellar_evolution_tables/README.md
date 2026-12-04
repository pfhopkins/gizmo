# stellar_evolution_tables

Start-up check and lookups of the single-star stellar-evolution tables (`GALSF_RESOLVEDISM_STELLAR_TABLES`).

The tables (stella-tables, https://github.com/Ulli1991/stella-tables: lifetimes, tracks, band luminosities, winds,
yields, remnants) are not in the repository and are never fetched by GIZMO. `scripts/get_stella_tables.sh` installs them
from the newest commit of stella-tables main (no pinned commit) and records the commit and the content hash of every file in
`stella_tables.stamp`; the harness helper `get_stellar_evolution_tables()` installs them through `scripts/get_stella_deps.sh`
and returns the `StellarTablesFile` value. At start-up rank 0 recomputes the content hash of the main table and of the wind
table next to it, prints the stella-tables commit, and stops if either differs from the hash its install recorded.

Problem: a uniform periodic box of 16^3 gas cells, run for a few steps (2 ranks).

Checks:
1. the installed tables: both files are reported ok and the run reaches `TimeMax`;
2. a path without tables: the run stops at start-up and names the file and the install script;
3. a file with the right name and other content than its install recorded: the run stops at start-up and names its hash.
3b. `StellarTablesFile` not set or `SET_ME`: the run reads the install of `scripts/get_stella_tables.sh` at
   `$STELLA_TABLES_PREFIX` (else `~/.stella-tables/main`); with no tables there it stops at start-up naming the install script.

Reference: the hashes the install recorded (`stella_tables.stamp`, from `scripts/stella_tables_hash.py`: HDF5 datasets sorted
by path, native byte order, attributes excluded), recomputed by `src/galaxy_sf/stella_tables_check.h`.

The loader (one copy of the age-resolved tables per node in MPI shared memory) and its lookups are checked by a
standalone build of `src/galaxy_sf/stellar_evolution_tables.cc` (`unit/`, like the helmholtz unit test), which evaluates
every lookup on a fixed grid of 64 masses x 8 metallicities x 7 ages (226,843 values) on 2 ranks:
4. at the grid nodes the 2D tables come back exactly (compared with the HDF5 datasets); the pre-SN mass (dataset) equals the
   remnant plus the SN element ejecta (exploding stars) or the AGB element ejecta (white dwarfs) to 1e-12; the lifetime
   falls with mass above 2 Msun; every value of a stored sample (`unit/lookup_reference.txt`, every 61st value)
   agrees with the reference implementation (built the same way) to 1e-12
   relative; both ranks give the same values. With `GALSF_RESOLVEDISM_TYPE_IA` the dead white-dwarf-progenitor fraction that
   normalises the Type Ia hazard (8 metallicities x 40 ages, past both ends of its table; `unit/lookup_reference_ia.txt`) agrees with
   the reference to 1e-12 relative, lies in [0, 1] and never falls with age.
The band luminosities of the gravity-tree sources are checked the same way (`.bands` output, `unit/lookup_reference_bands.txt`).
So is the bolometric luminosity of the radiation pressure (`.bol`, `unit/lookup_reference_bol.txt`).
The ionising photon rate and luminosity of the HII-region sources are checked the same way (`.ion` output, `unit/lookup_reference_ion.txt`).
The tables themselves are not monotone in lifetime below 2 Msun (around 0.09, 0.35 and 1.8-1.9 Msun); that is a
property of the stella-tables build, not of the lookups.
