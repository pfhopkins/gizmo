"""The grey point source (rt_grey_source.py setup, 16^3, FREEZE_HYDRO) with the radiation transport subcycled
(TRANSPORT_SUBCYCLE): the sub-step loop must give the same answer on any number of MPI tasks, conserve the radiation energy
across timebins (the star's neighbours sit on a shorter timebin than the other cells), and inject the sources' photons where
the half-kick scheme does, so that the absorption next to the source matches the run without subcycling at the same step."""
import numpy as np

import test_rt_grey_source as G

SUB4 = ("TRANSPORT_SUBCYCLE=4",)
SUB2 = ("TRANSPORT_SUBCYCLE=2",)
DT_OWN = G.DT_OWN_16
TOL_RANKS = 1e-6       # 1 task against 4: the same arithmetic (6.7e-16 measured); 0.45 when an imported cell's step was MaxSizeTimestep
TOL_NEAR_SOURCE = 0.05  # energy absorbed inside box/8, subcycled at N = 1 against not subcycled: -2.6% measured; -16% when the
                        # photons were injected before the sub-steps that advance the step just ended


def test_rt_grey_source_subcycle_rank_invariance():
    """subcycled, 1 task against 4 tasks: the steady e per shell agrees (the flux limiters of a target imported from another
    task use that target's own step)"""
    one = G.steady(G.cached("sub_r1", G.flags_for() + SUB4, n_side=16, num_mpi_ranks=1))
    four = G.steady(G.cached("sub_r4", G.flags_for() + SUB4, n_side=16, num_mpi_ranks=4))
    de = np.max(np.abs(four["pe"]["e"] / one["pe"]["e"] - 1))
    print(f"\nsubcycled, 4 tasks against 1: max |e ratio - 1| {de:.3g}")
    assert de < TOL_RANKS, f"subcycled steady e depends on the number of MPI tasks: {de:.4g}"


def test_rt_grey_source_subcycle_own_step_ledger():
    """subcycled at the own step (two timebins near the star): 1 - (absorbed + field) / injected stays at round-off"""
    led = G.ledger_closure(G.cached("sub_r4", G.flags_for() + SUB4, n_side=16, num_mpi_ranks=4))
    print(f"\nsubcycled own step: ledger residual {led:+.3g}")
    assert abs(led) < G.TOL_LEDGER, f"subcycled energy ledger: 1 - (absorbed + field) / injected = {led:+.4g}"


def test_rt_grey_source_subcycle_near_source():
    """TRANSPORT_SUBCYCLE=2 with the step capped at the own step takes one sub-step per step: the energy absorbed inside
    box/8 must match the run without subcycling"""
    cap = {"MaxSizeTimestep": f"{DT_OWN * 1.0001:.6g}"}
    sub = G.steady(G.cached("sub_n1", G.flags_for() + SUB2, n_side=16, overrides=cap))
    ref = G.steady(G.cached("nosub_n1", G.flags_for(), n_side=16, overrides=cap))
    d = sub["absorbed"][0] / ref["absorbed"][0] - 1
    print(f"\nabsorbed inside R = {sub['radii'][0]:.2f} pc / exact: subcycled {sub['absorbed'][0]:.4f}, "
          f"not subcycled {ref['absorbed'][0]:.4f} ({d:+.4f})")
    assert abs(d) < TOL_NEAR_SOURCE, f"absorption next to the source differs from the run without subcycling by {d:+.4f}"
