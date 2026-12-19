# subcluster_catalogue_unit

Unit tests for the SUBCLUSTER catalogue file `subcluster_tab_NNN.hdf5` (`structure/subcluster/subcluster_io.h`), the
member statistics and the tracking of the previous output's clusters (`subcluster_track.h`), tests T-F1 to T-F6 of
`reports/subfind_hbt_study.md` section 12.9. Needs HDF5 (`HDF5_HOME`).

- T-F1: a random catalogue written and read back is identical in every field; an inconsistent one is refused; a
  catalogue without clusters is a valid file.
- T-F2: mass-weighted mean, standard deviation, minimum and maximum over the members.
- T-F3: fly-by: cluster B passes 0.6 pc from cluster A at 30 km/s and is linked to it by FOF. Without tracking only A
  is found; with tracking B is recovered from its previous members and flagged.
- T-F4: merger: B at rest inside A gives one cluster that is the descendant of both. T-F5: a dissolved cluster is
  tried and not recovered.
- T-CT3: stars are looked up by their own key only: a star whose key descends from a previous member's key (an earlier
  sibling spawned by the same gas cell) gives its cluster no progenitor and is not counted as a matched star.
- T-CT4: the catalogue's `ClusterPrevNr` is the progenitor of the link file (`ProgClusterNr`): a cluster whose 16 most
  bound members are new stars, and two previous clusters with equal scores.
- T-F6 (`subcluster_catalogue_driver.cc`, the standalone driver, used only for tests and comparisons): a subhalo host,
  a group-diffuse host (`ClusterHostSubhaloNr = -1`) and a host below the star threshold; a second output with the
  first file as previous catalogue.

Run in a batch job: `module load gcc openmpi hdf5-mpi; python3 -m pytest -s test/subcluster_catalogue_unit`.
