# hbt_onthefly

SUBFIND_HBT and SUBCLUSTER inside a run: at snapshots, between snapshots (`TimeBetOnTheFlySubfind`), across a restart from
restart files and from a snapshot, and as a snapshot run (RestartFlag 3) on 1, 2 and 4 ranks. A halo of 2000 particles and a
satellite of 300 falling into it, each with a planted star cluster (60 and 40 stars); the continuous run is the reference whose
files the other runs must reproduce: halo and cluster catalogues and their link files identical after the restart from restart
files and in the snapshot runs (post-processing = on the fly at the same state); after the snapshot restart the same subhaloes
and clusters with the same previous numbers. See the docstring of `test_hbt_onthefly.py` for the bars.

    pytest test/hbt_onthefly/test_hbt_onthefly.py
