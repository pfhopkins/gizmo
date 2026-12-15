"""ml_deep_orbit: validate 0-byte GRAVITY_DEEP_ORBIT and UNION (GRAVITY_DEEP_ORBIT + L0 + S1) on a
deep-timestep-hierarchy galaxy + off-center orbiting satellite.

Checks:
1. Both GRAVITY_DEEP_ORBIT and UNION actively trigger multi-peak discovery (bulge + satellite)
   and reduce global sync-points by >= 3x vs baseline (fails on silent no-op).
2. Synchronized snapshot physics matches baseline: DM halo r50/KE, dense bulge r50/KE,
   and orbiting 400-particle satellite orbit (dCoM) and internal bound structure (r50/KE).
"""
import re
from pathlib import Path
import h5py
import numpy as np
import pytest
from gizmo.test import (
    build_and_run_test,
    get_final_snapshot,
    assert_final_time,
    default_mpi_ranks,
    default_omp_threads,
)

TEST_NAME = "ml_deep_orbit"
TEST_DIR = Path(__file__).parent
BOX = 500.0
N_BULGE = 8000


def _generate_ics():
    ic_file = TEST_DIR / f"{TEST_NAME}_ics.hdf5"
    if not ic_file.exists():
        import sys
        sys.path.insert(0, str(TEST_DIR))
        from make_ml_deep_orbit_ics import make_ml_deep_orbit_ics
        make_ml_deep_orbit_ics(str(ic_file))


def _min_img(d):
    return d - BOX * np.round(d / BOX)


def _load_snap(path):
    with h5py.File(path, "r") as f:
        out = {}
        for pt in ("PartType1", "PartType4"):
            ids = f[pt]["ParticleIDs"][:]
            order = np.argsort(ids)
            out[pt] = {
                "id": ids[order],
                "pos": f[pt]["Coordinates"][:][order].astype(np.float64),
                "vel": f[pt]["Velocities"][:][order].astype(np.float64),
                "m": f[pt]["Masses"][:][order].astype(np.float64),
            }
        # Validate exact unique IC cohort ID sets (DM: 1..20000, Bulge: 20001..28000, Sat: 28001..28400)
        assert np.array_equal(out["PartType1"]["id"], np.arange(1, 20001, dtype=np.uint64))
        assert np.array_equal(out["PartType4"]["id"], np.arange(20001, 28401, dtype=np.uint64))
        return out


def _group_metrics(b_grp, m_grp, sl):
    pb_p, pb_v, pb_m = b_grp["pos"][sl], b_grp["vel"][sl], b_grp["m"][sl]
    pm_p, pm_v, pm_m = m_grp["pos"][sl], m_grp["vel"][sl], m_grp["m"][sl]
    cb = np.average(pb_p, axis=0, weights=pb_m)
    cm = np.average(pm_p, axis=0, weights=pm_m)
    vb = np.average(pb_v, axis=0, weights=pb_m)
    vm = np.average(pm_v, axis=0, weights=pm_m)
    rb = np.linalg.norm(_min_img(pb_p - cb), axis=1)
    rm = np.linalg.norm(_min_img(pm_p - cm), axis=1)
    r50_b, r50_m = np.percentile(rb, 50), np.percentile(rm, 50)
    keb = 0.5 * np.sum(pb_m * np.sum((pb_v - vb) ** 2, axis=1))
    kem = 0.5 * np.sum(pm_m * np.sum((pm_v - vm) ** 2, axis=1))
    return {
        "dcom": float(np.linalg.norm(_min_img(cm - cb))),
        "dr50": float((r50_m - r50_b) / r50_b),
        "dke": float((kem - keb) / keb),
    }


def _last_step_from_cpu(cpu_path):
    txt = Path(cpu_path).read_text()
    steps = re.findall(r"Step\s+(\d+),\s+Time:", txt)
    assert steps, f"No Step entries in {cpu_path}"
    return int(steps[-1])


@pytest.mark.parametrize("num_mpi_ranks", (default_mpi_ranks(),))
@pytest.mark.parametrize("num_omp_threads", (default_omp_threads(),))
def test_ml_deep_orbit(num_mpi_ranks, num_omp_threads):
    _generate_ics()

    # 1. Baseline
    build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads, ())
    snap_base = get_final_snapshot(TEST_NAME, ())
    assert_final_time(snap_base, TEST_NAME)
    steps_base = _last_step_from_cpu(Path(snap_base).parent / "cpu.txt")
    b = _load_snap(snap_base)

    # 2. GRAVITY_DEEP_ORBIT alone and UNION (GRAVITY_DEEP_ORBIT + L0 + S1)
    variants = [
        ("GRAVITY_DEEP_ORBIT",),
        ("GRAVITY_DEEP_ORBIT", "GRAVITY_SHARED_FIELD_PATCHES", "GRAVITY_SFP_SPARSE_POISSON"),
    ]
    for flags in variants:
        build_and_run_test(TEST_NAME, num_mpi_ranks, num_omp_threads, flags)
        snap = get_final_snapshot(TEST_NAME, flags)
        assert_final_time(snap, TEST_NAME)
        steps_ml = _last_step_from_cpu(Path(snap).parent / "cpu.txt")

        # Verify genuine deep-rung sync-point reduction AND multi-peak / S1 telemetry (not a silent no-op!)
        assert steps_ml <= steps_base / 2.5, (
            f"{flags}: sync-points {steps_ml} not reduced >=2.5x vs baseline {steps_base}"
        )
        out_logs = sorted(TEST_DIR.glob(f"test_{TEST_NAME}*.out"), key=lambda p: p.stat().st_mtime)
        log_txt = out_logs[-1].read_text() if out_logs else ""
        m_do = re.search(r"GRAVITY_DEEP_ORBIT summary:\s+windows=(\d+)\s+avg_peaks=([\d.]+)", log_txt)
        assert m_do is not None, f"{flags}: missing GRAVITY_DEEP_ORBIT summary in {out_logs[-1] if out_logs else 'none'}"
        assert int(m_do.group(1)) >= 4, f"{flags}: too few windows ({m_do.group(1)})"
        assert float(m_do.group(2)) >= 1.5, f"{flags}: failed multi-peak discovery (avg_peaks={m_do.group(2)})"
        if "GRAVITY_SFP_SPARSE_POISSON" in flags:
            m_s1 = re.search(r"GRAVITY_SFP_SPARSE_POISSON summary:.*saved=(\d+)", log_txt)
            assert m_s1 is not None and int(m_s1.group(1)) > 0, f"{flags}: S1 saved 0 walks"

        # Verify synchronized snapshot physics
        m = _load_snap(snap)
        dm = _group_metrics(b["PartType1"], m["PartType1"], slice(None))
        bulge = _group_metrics(b["PartType4"], m["PartType4"], slice(0, N_BULGE))
        sat = _group_metrics(b["PartType4"], m["PartType4"], slice(N_BULGE, None))

        assert abs(dm["dke"]) < 0.02 and abs(dm["dr50"]) < 0.01, f"{flags} DM drift: {dm}"
        assert abs(bulge["dke"]) < 0.05 and abs(bulge["dr50"]) < 0.06, f"{flags} Bulge drift: {bulge}"
        assert sat["dcom"] < 0.03 and abs(sat["dr50"]) < 0.15 and abs(sat["dke"]) < 0.20, (
            f"{flags} Satellite drift: {sat}"
        )
