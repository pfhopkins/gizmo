# subcluster_ketju_pair

SUBCLUSTER inside a run with KETJU: stars of a KETJU chain enter the cluster search unsoftened (they carry their chain
number, `KetjuChainID`, into the finder), every other pair keeps the softened kernel.

Setup: 100 stars of 0.5 Msun in a Plummer sphere (scale 0.5 pc, softening 0.1 pc) and a circular 5 + 5 Msun binary of
200 AU at the centre; `KetjuMinStarMass` = 2 Msun makes the binary stars chain centres. FOF (stars, linking length
0.5 pc through `LINKLENGTH`), SUBFIND_HBT and SUBCLUSTER run on the fly at the snapshots (t = 0, 1e-6, 2e-6; the binary
period is 9.1e-7). 2 MPI ranks.

- default: the last cluster catalogue has one cluster, all stars FOF linked (71 of the 102), with both binary stars, and one multiple, the binary, with its
  semi-major axis within 5% of 200 AU and eccentricity below 0.05.
- control `SUBCLUSTER_SOFTEN_KETJU_CHAIN_STARS`: the cluster is the linked stars without the binary (69); the binary stars are not members and there is no multiple (softened,
  their orbital speed is above the cluster's escape speed).

Needs the KETJU install of `scripts/get_stella_deps.sh --ketju`.

    pytest test/subcluster_ketju_pair/test_subcluster_ketju_pair.py
