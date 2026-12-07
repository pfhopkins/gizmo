"""SUBCLUSTER with KETJU: stars of a KETJU chain are unsoftened in the cluster search.

A cluster of 100 softened 0.5 Msun stars (softening 0.1 pc) with a circular 5 + 5 Msun binary of 200 AU at its centre,
which KETJU integrates (make_subcluster_ketju_pair_ics.py). FOF, SUBFIND_HBT and SUBCLUSTER run on the fly at each
snapshot. Under the softened kernel the binary's orbital speed (3.3 km/s per star) is far above the escape speed of the
cluster (about 1 km/s), so both stars would be removed as unbound; KETJU integrates the pair unsoftened, and with the
chain number the cluster search does the same and finds the pair as a bound multiple.

- default: at the last snapshot one cluster holds both binary stars (IDs 1, 2), and the multiples table has exactly one
  row, of these two stars, with the semi-major axis within 5% of 200 AU and eccentricity below 0.05.
- control, SUBCLUSTER_SOFTEN_KETJU_CHAIN_STARS: one cluster, neither binary star a member, no multiple."""

import glob
import subprocess
import sys

import h5py
import numpy as np
import pytest

from gizmo.test import build_and_run_test, variant_output_dir

TEST_NAME = "subcluster_ketju_pair"
TEST_DIR = f"test/{TEST_NAME}"
AU = 1e-3 / 206264.806   # kpc


def _last_catalogue(outdir):
    cats = sorted(glob.glob(f"{outdir}/groups_*/subcluster_tab_*.hdf5"))
    assert len(cats) >= 2, f"no cluster catalogues after the start in {outdir}: {cats}"
    with h5py.File(cats[-1], "r") as f:
        ln = f["Cluster/ClusterLen"][...]; ids = f["IDs/ParticleIDs"][...]
        mult = {k: f[f"Multiples/{k}"][...] for k in ("MultipleMemberA", "MultipleMemberB", "MultipleSemiMajorAxis", "MultipleEccentricity")}
        time = float(f["Header"].attrs["Time"])
    with h5py.File(cats[-1].replace("subcluster_tab", "fof_subhalo_tab"), "r") as g:
        nfof = int(g["Group/GroupLenType"][0, 4])   # stars FOF linked into the (one) group: what the cluster search gets
    return ln, ids, mult, time, nfof


@pytest.mark.parametrize("flags,pair_found", [((), True), (("SUBCLUSTER_SOFTEN_KETJU_CHAIN_STARS",), False)])
def test_subcluster_ketju_pair(flags, pair_found):
    subprocess.run([sys.executable, "make_subcluster_ketju_pair_ics.py"], cwd=TEST_DIR, check=True)
    build_and_run_test(TEST_NAME, 2, 1, extra_config_flags=flags)
    ln, ids, mult, time, nfof = _last_catalogue(variant_output_dir(TEST_NAME, flags))
    print(f"flags {flags}: time {time:g}, stars in the FOF group {nfof}, clusters {ln.tolist()}, binary stars in the catalogue {sorted(set(ids.tolist()) & {1, 2})}, "
          f"multiples {len(mult['MultipleMemberA'])}, sma/AU {(mult['MultipleSemiMajorAxis'] / AU).tolist()}, ecc {mult['MultipleEccentricity'].tolist()}")
    assert time > 1.5e-6, "the last catalogue is not from the end of the run"
    # FOF with 0.5 pc links the inner part of the Plummer sphere; the cluster is all of it (cold enough that no single star is unbound),
    # without the binary in the control
    assert nfof >= 60 and len(ln) == 1 and ln[0] == nfof - (0 if pair_found else 2), f"expected one cluster of the {nfof} linked stars: {ln}"
    if pair_found:
        assert {1, 2} <= set(ids.tolist()), "the binary stars are not members"
        assert len(mult["MultipleMemberA"]) == 1, "expected exactly one multiple"
        assert {int(ids[mult["MultipleMemberA"][0]]), int(ids[mult["MultipleMemberB"][0]])} == {1, 2}
        assert abs(mult["MultipleSemiMajorAxis"][0] / (200 * AU) - 1) < 0.05 and mult["MultipleEccentricity"][0] < 0.05
    else:
        assert not ({1, 2} & set(ids.tolist())), "softened, the binary stars must drop out as unbound"
        assert len(mult["MultipleMemberA"]) == 0
