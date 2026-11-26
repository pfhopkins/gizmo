# hbt_onthefly

SUBFIND_HBT inside a run: at snapshots, between snapshots (`TimeBetOnTheFlySubfind`), across a restart from restart
files and from a snapshot, and as a snapshot run (RestartFlag 3) on 1, 2 and 4 ranks. A halo of 2000 particles and a
satellite of 300 falling into it; the continuous run is the reference whose catalogues the other runs must reproduce
(identical datasets, or for the snapshot restart the same subhaloes with the same previous numbers). See the docstring
of `test_hbt_onthefly.py` for the bars.

    pytest test/hbt_onthefly/test_hbt_onthefly.py
