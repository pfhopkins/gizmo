# hbt_onthefly

SUBFIND_HBT and SUBCLUSTER inside a run: at snapshots, between snapshots (`TimeBetOnTheFlySubfind`), across a restart from
restart files and from a snapshot, and as a snapshot run (RestartFlag 3) on 1, 2 and 4 ranks. A halo of 2000 particles and a
satellite of 300 falling into it, each with a planted star cluster (60 and 40 stars); the continuous run is the reference.
The snapshot runs on its snapshots must reproduce its halo and cluster catalogues bitwise (post-processing = on the fly at the
same state). A restart, from restart files or from a snapshot, is another trajectory on gku (a resumed run builds a fresh tree;
bit-exact restarts are not a goal, pfhopkins/gizmo#197): after it the subhaloes must track as in the continuous run (same
groups, subhaloes and previous numbers), and a snapshot run of the restarted run's own output must reproduce its catalogues
bitwise; lengths and clusters against the continuous run are reported. See the docstring of `test_hbt_onthefly.py` for the bars.

    pytest test/hbt_onthefly/test_hbt_onthefly.py
