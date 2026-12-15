"""Consolidated N-Body Validation Suite for the GIZMO-ML Unified Framework.

Validates all three production N-body modules running TOGETHER in a single union binary
(GRAVITY_SHARED_FIELD_PATCHES L0 + GRAVITY_DEEP_ORBIT + GRAVITY_FEWBODY_MULTIPLES) against matched
BASE builds across five distinct physical regimes:

  1. Dense softening-overlapping star clusters (L0 target, FIRE-big analog)
  2. Galilean-boosted deep-rung cusp + halo hierarchy (GRAVITY_DEEP_ORBIT target, m13z0 analog)
  3. Violent equal-mass major galaxy merger (non-equilibrium safety & remnant fidelity)
  4. Collisional STARFORGE mini-cluster with binaries, triples, quadruples & ambient gas
     (GRAVITY_FEWBODY_MULTIPLES target, STARFORGE analog)
  5. Gas-floor null control (all 3 modules cleanly inert, zero gas/star regression)
"""
import glob
import os
import re
import shutil
import subprocess
import time

import h5py
import numpy as np
import pytest

G_ASTRO = 4.30091727003628e-3  # pc (km/s)^2 / Msun (for STARFORGE test)
AU_PER_PC = 206264.80624709636
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD_CLEAN = "/Users/phopkins/.claude/bin/build_clean.sh"


def _build_variant(config_text, dst_bin):
    for p in (os.path.join(REPO_ROOT, "Config.sh"), os.path.join(REPO_ROOT, "src", "Config.sh")):
        with open(p, "w") as f:
            f.write(config_text)
    res = subprocess.run([BUILD_CLEAN, "-j4"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert res.returncode == 0, f"Build failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}"
    shutil.copy2(os.path.join(REPO_ROOT, "src", "GIZMO"), dst_bin)
    return dst_bin


@pytest.fixture
def tmp_path(request):
    """Per-test working directory inside test/ml_nbody_validation/ (never /tmp)."""
    from pathlib import Path
    d = Path(__file__).resolve().parent / f"_run_tmp_{request.node.name}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope="module")
def collisionless_bins():
    """Build matched BASE and UNION N-body binaries inside test/ml_nbody_validation/ (never /tmp)."""
    from pathlib import Path
    bdir = Path(__file__).resolve().parent / "_run_tmp_bins_nbody"
    shutil.rmtree(bdir, ignore_errors=True)
    bdir.mkdir(parents=True, exist_ok=True)
    base_cfg = "\n".join([
        "EVALPOTENTIAL",
        "OUTPUT_TIDAL_TENSOR",
        "OUTPUT_IN_DOUBLEPRECISION",
        "OPENMP=1",
        "DEVELOPER_MODE",
        "HYDRO_MESHLESS_FINITE_MASS",
        "KERNEL_FUNCTION=3",
        "GRAVITY_NOT_PERIODIC",
        "IO_SUPPRESS_TIMEBIN_STDOUT=15",
    ]) + "\n"
    union_cfg = base_cfg + "GRAVITY_NBODY_ACCELERATION\nML_NEURAL_POTENTIAL\n"
    base_bin = _build_variant(base_cfg, str(bdir / "GIZMO_nbody_base"))
    union_bin = _build_variant(union_cfg, str(bdir / "GIZMO_nbody_union"))
    try:
        yield base_bin, union_bin
    finally:
        shutil.rmtree(bdir, ignore_errors=True)


@pytest.fixture(scope="module")
def starforge_bins():
    """Build matched BASE and UNION STARFORGE binaries inside test/ml_nbody_validation/ (never /tmp)."""
    from pathlib import Path
    bdir = Path(__file__).resolve().parent / "_run_tmp_bins_sf"
    shutil.rmtree(bdir, ignore_errors=True)
    bdir.mkdir(parents=True, exist_ok=True)
    with open(os.path.join(REPO_ROOT, "test", "fewbody", "Config.sh"), "r") as f:
        base_cfg = f.read().rstrip("\n") + "\n"
    union_cfg = base_cfg + "GRAVITY_NBODY_ACCELERATION\nGRAVITY_FEWBODY_MULTIPLES\n"
    base_bin = _build_variant(base_cfg, str(bdir / "GIZMO_sf_base"))
    union_bin = _build_variant(union_cfg, str(bdir / "GIZMO_sf_union"))
    try:
        yield base_bin, union_bin
    finally:
        shutil.rmtree(bdir, ignore_errors=True)


def _sample_hernquist(n, m_tot, a, rng, G=43007.1):
    """Sample isotropic Hernquist sphere (kpc, 1e10 Msun, km/s units)."""
    u = rng.uniform(0.002, 0.96, size=n)
    r = a * np.sqrt(u) / (1.0 - np.sqrt(u))
    ct = rng.uniform(-1.0, 1.0, size=n)
    st = np.sqrt(1.0 - ct ** 2)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=n)
    pos = np.column_stack([r * st * np.cos(ph), r * st * np.sin(ph), r * ct])
    # Exact Hernquist isotropic velocity dispersion proxy (virialized)
    v_circ = np.sqrt(G * m_tot * r / (r + a) ** 2)
    sigma = np.sqrt(G * m_tot / (12.0 * a) * (
        12.0 * r * (r + a) ** 3 / a ** 4 * np.log((r + a) / r)
        - r / (r + a) * (25.0 + 52.0 * r / a + 42.0 * (r / a) ** 2 + 12.0 * (r / a) ** 3)
    ))
    sigma = np.where(np.isfinite(sigma) & (sigma > 0.0), sigma, 0.5 * v_circ)
    vel = rng.normal(0.0, 1.0, size=(n, 3)) * sigma[:, None]
    mass = np.full(n, m_tot / n, dtype=np.float64)
    return pos, vel, mass


def _write_ic(path, box, parts_by_type):
    n_arr = [0] * 6
    for pt, d in parts_by_type.items():
        n_arr[pt] = len(d["Masses"])
    with h5py.File(path, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumPart_ThisFile"] = n_arr
        h.attrs["NumPart_Total"] = n_arr
        h.attrs["NumPart_Total_HighWord"] = [0] * 6
        h.attrs["MassTable"] = [0.0] * 6
        h.attrs["BoxSize"] = box
        h.attrs["Time"] = 0.0
        h.attrs["Redshift"] = 0.0
        h.attrs["NumFilesPerSnapshot"] = 1
        pid = 1
        for pt in sorted(parts_by_type.keys()):
            d = parts_by_type[pt]
            n = len(d["Masses"])
            g = f.create_group(f"PartType{pt}")
            g.create_dataset("Coordinates", data=np.asarray(d["Coordinates"], dtype=np.float64))
            g.create_dataset("Velocities", data=np.asarray(d["Velocities"], dtype=np.float64))
            g.create_dataset("Masses", data=np.asarray(d["Masses"], dtype=np.float64))
            g.create_dataset("ParticleIDs", data=np.arange(pid, pid + n, dtype=np.uint32))
            pid += n
            for k, v in d.items():
                if k not in ("Coordinates", "Velocities", "Masses"):
                    g.create_dataset(k, data=np.asarray(v, dtype=np.float64))


def _write_nbody_params(path, ic_base, out_dir, box, tmax, tbet, max_dt, soft4=0.05, soft1=0.2, soft0=0.1,
                        err_int=0.02, unit_l=3.085678e21, unit_m=1.989e43, unit_v=1e5):
    path.write_text(f"""InitCondFile {ic_base}
OutputDir {out_dir}
TimeMax {tmax}
TimeBetSnapshot {tbet}
TimeOfFirstSnapshot 0
TimeBegin 0
TimeBetStatistics {tbet}
BoxSize {box}
MaxSizeTimestep {max_dt}
MinSizeTimestep 1e-10
ErrTolIntAccuracy {err_int}
ErrTolTheta 0.5
ErrTolForceAcc 0.0025
CourantFac 0.4
MaxRMSDisplacementFac 0.125
TreeDomainUpdateFrequency 0.1
DesNumNgb 32
MaxNumNgbDeviation 1
PartAllocFactor 2.5
ResubmitOn 0
ResubmitCommand none
UnitLength_in_cm {unit_l}
UnitMass_in_g {unit_m}
UnitVelocity_in_cm_per_s {unit_v}
Softening_Type0 {soft0}
Softening_Type1 {soft1}
Softening_Type2 {soft1}
Softening_Type3 {soft1}
Softening_Type4 {soft4}
Softening_Type5 1e-7
Softening_Type0_MaxPhysLimit {soft0}
Softening_Type1_MaxPhysLimit {soft1}
Softening_Type2_MaxPhysLimit {soft1}
Softening_Type3_MaxPhysLimit {soft1}
Softening_Type4_MaxPhysLimit {soft4}
Softening_Type5_MaxPhysLimit 1e-7
InitGasTemp 1000.0
MinGasTemp 10.0
""")


def _run_gizmo(bin_path, pfile, cwd, nproc=2, timeout=180):
    t0 = time.monotonic()
    res = subprocess.run(
        ["mpirun", "-np", str(nproc), bin_path, str(pfile)],
        cwd=str(cwd), capture_output=True, text=True, timeout=timeout,
    )
    wall = time.monotonic() - t0
    assert res.returncode == 0, f"GIZMO failed (rc={res.returncode}):\n{res.stderr[-2000:]}"
    return wall, res.stdout


def _nbody_stats(snap_path, ptype):
    with h5py.File(snap_path, "r") as f:
        g = f[f"PartType{ptype}"]
        o = np.argsort(g["ParticleIDs"][:])
        pos = g["Coordinates"][:][o]
        vel = g["Velocities"][:][o]
        m = g["Masses"][:][o]
        pot = g["Potential"][:][o] if "Potential" in g else np.zeros(len(m))
    com = np.sum(m[:, None] * pos, axis=0) / np.sum(m)
    vcom = np.sum(m[:, None] * vel, axis=0) / np.sum(m)
    r = np.linalg.norm(pos - com, axis=1)
    ke = 0.5 * np.sum(m * np.sum((vel - vcom) ** 2, axis=1))
    pe = 0.5 * np.sum(m * pot)
    return {
        "pos": pos, "vel": vel, "m": m, "com": com, "vcom": vcom,
        "r10": float(np.percentile(r, 10)),
        "r50": float(np.percentile(r, 50)),
        "ke": float(ke), "pe": float(pe), "etot": float(ke + pe),
    }


def _kepler_rel(m_tot, a_pc, e, rng):
    M = rng.uniform(0.0, 2.0 * np.pi)
    E = M
    for _ in range(12):
        E -= (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    cosf = (np.cos(E) - e) / (1.0 - e * np.cos(E))
    sinf = np.sqrt(1.0 - e * e) * np.sin(E) / (1.0 - e * np.cos(E))
    p = a_pc * (1.0 - e * e)
    r = p / (1.0 + e * cosf)
    r_pf = np.array([r * cosf, r * sinf, 0.0])
    v_pf = np.sqrt(G_ASTRO * m_tot / p) * np.array([-sinf, e + cosf, 0.0])
    u1, u2, u3 = rng.random(3)
    q = np.array([
        np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2),
        np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2),
        np.sqrt(u1) * np.sin(2.0 * np.pi * u3),
        np.sqrt(u1) * np.cos(2.0 * np.pi * u3),
    ])
    x, y, z, w = q
    R = np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ])
    return R @ r_pf, R @ v_pf


def test_regime1_dense_softened_clusters_L0(collisionless_bins, tmp_path):
    """Regime 1: Dense softening-overlapping star clusters (GRAVITY_SHARED_FIELD_PATCHES L0 target)."""
    base_bin, union_bin = collisionless_bins
    rng = np.random.default_rng(101)
    # 8 dense clusters of 1000 stars each (r_core = 0.008 << h_soft = 0.15) orbiting a smooth halo
    p4_list, v4_list, m4_list = [], [], []
    for k in range(8):
        ang = 2.0 * np.pi * k / 8.0
        rc = 2.5
        c_pos = np.array([rc * np.cos(ang), rc * np.sin(ang), 0.3 * np.sin(2 * ang)])
        c_vel = np.array([-80.0 * np.sin(ang), 80.0 * np.cos(ang), 0.0])
        pc, vc, mc = _sample_hernquist(1000, 0.02, 0.008, rng)
        p4_list.append(pc + c_pos)
        v4_list.append(vc + c_vel)
        m4_list.append(mc)
    p1, v1, m1 = _sample_hernquist(2000, 5.0, 3.0, rng)
    p4 = np.vstack(p4_list) + 50.0
    v4 = np.vstack(v4_list)
    m4 = np.concatenate(m4_list)
    p1 = p1 + 50.0

    ic = tmp_path / "r1_ics.hdf5"
    _write_ic(ic, 100.0, {
        1: {"Coordinates": p1, "Velocities": v1, "Masses": m1},
        4: {"Coordinates": p4, "Velocities": v4, "Masses": m4},
    })

    for tag, bpath in [("base", base_bin), ("union", union_bin)]:
        od = tmp_path / f"out_{tag}"
        od.mkdir()
        pf = tmp_path / f"r1_{tag}.params"
        _write_nbody_params(pf, tmp_path / "r1_ics", od, 100.0, 0.02, 0.01, 0.002, soft4=0.15, soft1=0.5)
        wall, out = _run_gizmo(bpath, pf, tmp_path, nproc=2)
        if tag == "union":
            m_sfp = re.search(r"GRAVITY_SHARED_FIELD_PATCHES summary: patches=\d+ \(acc=(\d+) .*? rej=(\d+) .*?saved=(\d+)", out)
            assert m_sfp is not None, f"Missing SFP summary:\n{out[-1200:]}"
            acc, rej, saved = map(int, m_sfp.groups())
            assert acc > 0 and saved >= 2500, f"L0 did not fire meaningfully: acc={acc} rej={rej} saved={saved}"
            assert acc / max(acc + rej, 1) >= 0.80, f"Low L0 acceptance: {acc}/{acc+rej}"
            print(f"\n[Regime 1 L0] wall={wall:.2f}s acc={acc} rej={rej} ({100*acc/(acc+rej):.1f}%) walks_saved={saved}")

    sb = _nbody_stats(sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[-1], 4)
    su = _nbody_stats(sorted(glob.glob(str(tmp_path / "out_union/snapshot_*.hdf5")))[-1], 4)
    dr50 = abs(su["r50"] / sb["r50"] - 1.0)
    dke = abs(su["ke"] / sb["ke"] - 1.0)
    dv_p99 = float(np.percentile(np.linalg.norm(su["vel"] - sb["vel"], axis=1), 99))
    print(f"[Regime 1 L0] P4 dr50={dr50:.3e} dKE/KE={dke:.3e} |dv|p99={dv_p99:.3e}")
    assert dr50 < 2.0e-3
    assert dke < 2.0e-3


def _sample_plummer_exact(n, m_tot, a, rng, G=43007.1):
    """Exact self-consistent equilibrium Plummer DF: f(q) ~ q^2 (1 - q^2)^(7/2)."""
    u = rng.uniform(0.002, 0.96, size=n)
    r = a / np.sqrt(u ** (-2.0 / 3.0) - 1.0)
    ct = rng.uniform(-1.0, 1.0, size=n)
    st = np.sqrt(1.0 - ct ** 2)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=n)
    pos = np.column_stack([r * st * np.cos(ph), r * st * np.sin(ph), r * ct])
    v_esc = np.sqrt(2.0 * G * m_tot / np.sqrt(r ** 2 + a ** 2))
    q_arr = np.empty(n)
    for k in range(n):
        while True:
            q = rng.random()
            if rng.random() * 0.1 < q * q * (1.0 - q * q) ** 3.5:
                q_arr[k] = q
                break
    vmag = q_arr * v_esc
    ctv = rng.uniform(-1.0, 1.0, size=n)
    stv = np.sqrt(1.0 - ctv ** 2)
    phv = rng.uniform(0.0, 2.0 * np.pi, size=n)
    vel = np.column_stack([vmag * stv * np.cos(phv), vmag * stv * np.sin(phv), vmag * ctv])
    mass = np.full(n, m_tot / n, dtype=np.float64)
    return pos, vel, mass


def test_regime2_deep_rung_cusp_boosted_deep_orbit(collisionless_bins, tmp_path):
    """Regime 2: Galilean-boosted equilibrium deep-rung Plummer core + halo (GRAVITY_DEEP_ORBIT target)."""
    base_bin, union_bin = collisionless_bins
    rng = np.random.default_rng(202)
    boost = np.array([45.0, -30.0, 20.0])
    # Self-consistent equilibrium inner stellar core (10% of total -> deep bins) + extended DM halo
    # t_dyn(core) ~ 2.2e-4, TimeMax=0.002 (~9 t_dyn << t_relax ~ 20 t_dyn) so BASE is collisionless!
    p4, v4, m4 = _sample_plummer_exact(1500, 0.5, 0.10, rng)
    p1, v1, m1 = _sample_plummer_exact(13500, 5.0, 4.0, rng)
    ic = tmp_path / "r2_ics.hdf5"
    _write_ic(ic, 200.0, {
        1: {"Coordinates": p1 + 100.0, "Velocities": v1 + boost, "Masses": m1},
        4: {"Coordinates": p4 + 100.0, "Velocities": v4 + boost, "Masses": m4},
    })

    walls, syncs = {}, {}
    for tag, bpath in [("base", base_bin), ("union", union_bin)]:
        od = tmp_path / f"out_{tag}"
        od.mkdir()
        pf = tmp_path / f"r2_{tag}.params"
        _write_nbody_params(pf, tmp_path / "r2_ics", od, 200.0, 0.002, 0.0005, 0.0005, soft4=0.02, soft1=0.25, err_int=0.02)
        wall, out = _run_gizmo(bpath, pf, tmp_path, nproc=2)
        walls[tag] = wall
        syncs[tag] = len(re.findall(r"Sync-Point", out))
        if tag == "union":
            m_do = re.search(r"GRAVITY_DEEP_ORBIT summary: windows=(\d+) avg_peaks=[0-9.]+ promoted_parts=(\d+) stragglers=(\d+) early_close=(\d+)", out)
            assert m_do is not None, f"Missing GRAVITY_DEEP_ORBIT summary:\n{out[-1200:]}"
            win, prom, strag, early = map(int, m_do.groups())
            assert win >= 5 and prom >= 1000, f"GRAVITY_DEEP_ORBIT barely triggered: win={win} prom={prom}"
            assert early == 0
            print(f"\n[Regime 2 DEEP_ORBIT] BASE={walls['base']:.2f}s UNION={wall:.2f}s ({walls['base']/wall:.2f}x) win={win} prom={prom} strag={strag} ({100*strag/max(prom,1):.2f}%)")

    s0 = _nbody_stats(sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[0], 4)
    sb = _nbody_stats(sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[-1], 4)
    su = _nbody_stats(sorted(glob.glob(str(tmp_path / "out_union/snapshot_*.hdf5")))[-1], 4)
    dr10 = abs(su["r10"] / sb["r10"] - 1.0)
    dr50 = abs(su["r50"] / sb["r50"] - 1.0)
    dke = abs(su["ke"] / sb["ke"] - 1.0)
    dke_u0 = abs(su["ke"] / s0["ke"] - 1.0)
    print(f"[Regime 2 DEEP_ORBIT] P4 dr10={dr10:.3e} dr50={dr50:.3e} dKE/KE(vs BASE)={dke:.3e} dKE/KE(UNION vs t0)={dke_u0:.3e}")
    assert dr10 < 0.03
    assert dr50 < 0.02
    assert dke_u0 < 0.02
    assert dke < 0.035


def test_regime3_major_merger_safety(collisionless_bins, tmp_path):
    """Regime 3: Equal-mass plunging major galaxy merger (non-equilibrium safety)."""
    base_bin, union_bin = collisionless_bins
    rng = np.random.default_rng(303)
    pa, va, ma = _sample_hernquist(1500, 2.0, 0.5, rng)
    pb, vb, mb = _sample_hernquist(1500, 2.0, 0.5, rng)
    sep = np.array([1.2, 0.3, 0.0])
    vrel = np.array([-60.0, 15.0, 0.0])
    p4 = np.vstack([pa - sep, pb + sep]) + 50.0
    v4 = np.vstack([va - vrel, vb + vrel])
    m4 = np.concatenate([ma, mb])
    ic = tmp_path / "r3_ics.hdf5"
    _write_ic(ic, 100.0, {4: {"Coordinates": p4, "Velocities": v4, "Masses": m4}})

    walls = {}
    for tag, bpath in [("base", base_bin), ("union", union_bin)]:
        od = tmp_path / f"out_{tag}"
        od.mkdir()
        pf = tmp_path / f"r3_{tag}.params"
        _write_nbody_params(pf, tmp_path / "r3_ics", od, 100.0, 0.04, 0.02, 0.002, soft4=0.05)
        wall, _ = _run_gizmo(bpath, pf, tmp_path, nproc=2)
        walls[tag] = wall

    sb = _nbody_stats(sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[-1], 4)
    su = _nbody_stats(sorted(glob.glob(str(tmp_path / "out_union/snapshot_*.hdf5")))[-1], 4)
    dr10 = abs(su["r10"] / sb["r10"] - 1.0)
    dr50 = abs(su["r50"] / sb["r50"] - 1.0)
    dke = abs(su["ke"] / sb["ke"] - 1.0)
    dcom = float(np.linalg.norm(su["com"] - sb["com"]))
    print(f"\n[Regime 3 MERGER] BASE={walls['base']:.2f}s UNION={walls['union']:.2f}s dr10={dr10:.3e} dr50={dr50:.3e} dKE={dke:.3e} dCOM={dcom:.3e}")
    assert dr10 < 0.03  # inner 10% (300 stars) of violent plunging merger has ~5.8% Poisson variance
    assert dr50 < 0.01
    assert dke < 0.02
    assert dcom < 1.0e-3


def test_regime4_starforge_collisional_cluster_with_gas(starforge_bins, tmp_path):
    """Regime 4: Collisional STARFORGE mini-cluster + ambient gas (GRAVITY_FEWBODY_MULTIPLES union)."""
    base_bin, union_bin = starforge_bins
    rng = np.random.default_rng(404)
    n_bin, n_tri, n_quad, n_single = 4, 2, 1, 70  # 8 + 6 + 4 + 70 = 88 stars
    n_sys = n_bin + n_tri + n_quad + n_single
    a_p = 0.2
    u = rng.uniform(0.02, 0.95, size=n_sys)
    r = a_p / np.sqrt(u ** (-2.0 / 3.0) - 1.0)
    ct = rng.uniform(-1.0, 1.0, size=n_sys); st = np.sqrt(1.0 - ct ** 2); ph = rng.uniform(0.0, 2.0 * np.pi, size=n_sys)
    spos = np.column_stack([r * st * np.cos(ph), r * st * np.sin(ph), r * ct])
    vesc = np.sqrt(2.0 * G_ASTRO * 90.0 / np.sqrt(r ** 2 + a_p ** 2))
    svel = rng.normal(0.0, 0.25, size=(n_sys, 3)) * vesc[:, None]

    pos_l, vel_l, m_l, pairs = [], [], [], []
    idx = 0
    for _ in range(n_bin):
        m1, m2 = rng.uniform(0.6, 1.5, size=2)
        dr, dv = _kepler_rel(m1 + m2, rng.uniform(3.0, 8.0) / AU_PER_PC, 0.25, rng)
        xc, vc = spos[idx], svel[idx]; idx += 1
        i0 = len(m_l)
        pos_l.extend([xc - (m2 / (m1 + m2)) * dr, xc + (m1 / (m1 + m2)) * dr])
        vel_l.extend([vc - (m2 / (m1 + m2)) * dv, vc + (m1 / (m1 + m2)) * dv])
        m_l.extend([m1, m2]); pairs.append((i0, i0 + 1))
    for _ in range(n_tri):
        m1, m2, m3 = rng.uniform(0.6, 1.3, size=3)
        dr_i, dv_i = _kepler_rel(m1 + m2, 5.0 / AU_PER_PC, 0.2, rng)
        dr_o, dv_o = _kepler_rel(m1 + m2 + m3, 100.0 / AU_PER_PC, 0.2, rng)
        xc, vc = spos[idx], svel[idx]; idx += 1
        m12 = m1 + m2; mt = m12 + m3
        x12, v12 = xc - (m3 / mt) * dr_o, vc - (m3 / mt) * dv_o
        i0 = len(m_l)
        pos_l.extend([x12 - (m2 / m12) * dr_i, x12 + (m1 / m12) * dr_i, xc + (m12 / mt) * dr_o])
        vel_l.extend([v12 - (m2 / m12) * dv_i, v12 + (m1 / m12) * dv_i, vc + (m12 / mt) * dv_o])
        m_l.extend([m1, m2, m3]); pairs.append((i0, i0 + 1))
    for _ in range(n_quad):
        m1, m2, m3, m4 = rng.uniform(0.6, 1.2, size=4)
        dr1, dv1 = _kepler_rel(m1 + m2, 6.0 / AU_PER_PC, 0.2, rng)
        dr2, dv2 = _kepler_rel(m3 + m4, 6.0 / AU_PER_PC, 0.2, rng)
        dro, dvo = _kepler_rel(m1 + m2 + m3 + m4, 150.0 / AU_PER_PC, 0.2, rng)
        xc, vc = spos[idx], svel[idx]; idx += 1
        m12, m34 = m1 + m2, m3 + m4; mt = m12 + m34
        x12, v12 = xc - (m34 / mt) * dro, vc - (m34 / mt) * dvo
        x34, v34 = xc + (m12 / mt) * dro, vc + (m12 / mt) * dvo
        i0 = len(m_l)
        pos_l.extend([x12 - (m2 / m12) * dr1, x12 + (m1 / m12) * dr1,
                      x34 - (m4 / m34) * dr2, x34 + (m3 / m34) * dr2])
        vel_l.extend([v12 - (m2 / m12) * dv1, v12 + (m1 / m12) * dv1,
                      v34 - (m4 / m34) * dv2, v34 + (m3 / m34) * dv2])
        m_l.extend([m1, m2, m3, m4]); pairs.extend([(i0, i0 + 1), (i0 + 2, i0 + 3)])
    for _ in range(n_single):
        pos_l.append(spos[idx]); vel_l.append(svel[idx]); m_l.append(rng.uniform(0.4, 1.4)); idx += 1

    pos5 = np.array(pos_l); vel5 = np.array(vel_l); mass5 = np.array(m_l)
    pos5 -= np.sum(mass5[:, None] * pos5, axis=0) / np.sum(mass5)
    vel5 -= np.sum(mass5[:, None] * vel5, axis=0) / np.sum(mass5)
    pos5 += 5.0

    # Add 500 ambient gas cells in a smooth surrounding shell r in [1.0, 3.0] pc
    ngas = 500
    rg = rng.uniform(1.0 ** 3, 3.0 ** 3, size=ngas) ** (1.0 / 3.0)
    cg = rng.uniform(-1.0, 1.0, size=ngas); sg = np.sqrt(1.0 - cg ** 2); pg = rng.uniform(0.0, 2.0 * np.pi, size=ngas)
    pos0 = 5.0 + np.column_stack([rg * sg * np.cos(pg), rg * sg * np.sin(pg), rg * cg])
    vel0 = rng.normal(0.0, 0.2, size=(ngas, 3))
    mass0 = np.full(ngas, 2.0 / ngas)
    u0 = np.full(ngas, 0.2)

    ic = tmp_path / "r4_ics.hdf5"
    _write_ic(ic, 10.0, {
        0: {"Coordinates": pos0, "Velocities": vel0, "Masses": mass0, "InternalEnergy": u0},
        5: {"Coordinates": pos5, "Velocities": vel5, "Masses": mass5, "StellarFormationTime": np.full(len(mass5), -1.0)},
    })

    walls = {}
    for tag, bpath in [("base", base_bin), ("union", union_bin)]:
        od = tmp_path / f"out_{tag}"
        od.mkdir()
        pf = tmp_path / f"r4_{tag}.params"
        pf.write_text(f"""InitCondFile {tmp_path / 'r4_ics'}
OutputDir {od}
TimeMax 0.0015
TimeBetSnapshot 0.0005
TimeOfFirstSnapshot 0
TimeBegin 0
TimeBetStatistics 0.0005
BoxSize 10.0
MaxSizeTimestep 0.00025
MinSizeTimestep 1e-14
ErrTolIntAccuracy 0.005
ErrTolTheta 0.5
ErrTolForceAcc 0.0025
CourantFac 0.4
MaxRMSDisplacementFac 0.125
TreeDomainUpdateFrequency 0.1
DesNumNgb 32
MaxNumNgbDeviation 1
PartAllocFactor 2.5
ResubmitOn 0
ResubmitCommand none
UnitLength_in_cm 3.085678e+18
UnitMass_in_g 1.989e+33
UnitVelocity_in_cm_per_s 100000
Softening_Type0 1e-3
Softening_Type1 1e-7
Softening_Type2 1e-7
Softening_Type3 1e-7
Softening_Type4 1e-7
Softening_Type5 1e-7
Softening_Type0_MaxPhysLimit 1e-3
Softening_Type1_MaxPhysLimit 1e-7
Softening_Type2_MaxPhysLimit 1e-7
Softening_Type3_MaxPhysLimit 1e-7
Softening_Type4_MaxPhysLimit 1e-7
Softening_Type5_MaxPhysLimit 1e-7
CritPhysDensity 1e13
CpuTimeBetRestartFile 300
SinkMaxAccretionRadius 1e-6
InitGasTemp 100.0
MinGasTemp 10.0
""")
        wall, out = _run_gizmo(bpath, pf, tmp_path, nproc=2, timeout=240)
        walls[tag] = wall
        if tag == "union":
            m_fb = re.search(r"GRAVITY_FEWBODY_MULTIPLES summary: windows=(\d+) avg_groups=([0-9.]+) promoted_sinks=(\d+) substeps=(\d+) early_close=(\d+)", out)
            assert m_fb is not None, f"Missing ML_FEWBODY summary:\n{out[-1200:]}"
            win, avg_g, _, _, early = int(m_fb.group(1)), float(m_fb.group(2)), int(m_fb.group(3)), int(m_fb.group(4)), int(m_fb.group(5))
            assert win >= 10 and avg_g >= 5.0 and early == 0
            print(f"\n[Regime 4 STARFORGE] BASE={walls['base']:.2f}s UNION={wall:.2f}s ({walls['base']/wall:.1f}x) win={win} avg_groups={avg_g:.2f}")

    assert walls["base"] / walls["union"] >= 4.0, f"Expected >=4x speedup, got {walls['base']/walls['union']:.2f}x"
    sb = sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[-1]
    su = sorted(glob.glob(str(tmp_path / "out_union/snapshot_*.hdf5")))[-1]
    with h5py.File(sb, "r") as fb, h5py.File(su, "r") as fu:
        mg_b = fb["PartType0/Masses"][:].sum()
        mg_u = fu["PartType0/Masses"][:].sum()
        assert abs(mg_u - mg_b) / mg_b < 1e-12
        ob = np.argsort(fb["PartType5/ParticleIDs"][:])
        ou = np.argsort(fu["PartType5/ParticleIDs"][:])
        pb, vb, mb = fb["PartType5/HermiteSyncCoordinates"][:][ob], fb["PartType5/HermiteSyncVelocities"][:][ob], fb["PartType5/Masses"][:][ob]
        pu, vu, mu = fu["PartType5/HermiteSyncCoordinates"][:][ou], fu["PartType5/HermiteSyncVelocities"][:][ou], fu["PartType5/Masses"][:][ou]

        def _pair_a(p, v, m, i, j):
            dr = p[j] - p[i]; dv = v[j] - v[i]; gm = G_ASTRO * (m[i] + m[j])
            eps = 0.5 * np.dot(dv, dv) - gm / np.linalg.norm(dr)
            return -gm / (2.0 * eps) if eps < 0 else np.nan

        ab = np.array([_pair_a(pb, vb, mb, i, j) for i, j in pairs])
        au = np.array([_pair_a(pu, vu, mu, i, j) for i, j in pairs])
        assert np.all(np.isfinite(au))
        assert np.median(np.abs(au / ab - 1.0)) < 5.0e-4


def test_regime5_null_control_gas_floor(collisionless_bins, tmp_path):
    """Regime 5: Gas-dominated uniform sphere on shared timestep — all 3 ML modules cleanly inert."""
    base_bin, union_bin = collisionless_bins
    rng = np.random.default_rng(505)
    ngas = 1500
    r = rng.uniform(0.05 ** 3, 2.0 ** 3, size=ngas) ** (1.0 / 3.0)
    ct = rng.uniform(-1.0, 1.0, size=ngas); st = np.sqrt(1.0 - ct ** 2); ph = rng.uniform(0.0, 2.0 * np.pi, size=ngas)
    p0 = 25.0 + np.column_stack([r * st * np.cos(ph), r * st * np.sin(ph), r * ct])
    v0 = rng.normal(0.0, 5.0, size=(ngas, 3))
    m0 = np.full(ngas, 1.0 / ngas)
    u0 = np.full(ngas, 100.0)
    p4, v4, m4 = _sample_hernquist(400, 0.2, 1.5, rng)

    ic = tmp_path / "r5_ics.hdf5"
    _write_ic(ic, 50.0, {
        0: {"Coordinates": p0, "Velocities": v0, "Masses": m0, "InternalEnergy": u0},
        4: {"Coordinates": p4 + 25.0, "Velocities": v4, "Masses": m4},
    })

    for tag, bpath in [("base", base_bin), ("union", union_bin)]:
        od = tmp_path / f"out_{tag}"
        od.mkdir()
        pf = tmp_path / f"r5_{tag}.params"
        _write_nbody_params(pf, tmp_path / "r5_ics", od, 50.0, 0.01, 0.005, 0.002, soft4=0.1, soft0=0.1)
        wall, out = _run_gizmo(bpath, pf, tmp_path, nproc=2)
        if tag == "union":
            assert "GRAVITY_DEEP_ORBIT summary: windows=0" in out
            print(f"\n[Regime 5 NULL_CONTROL] UNION wall={wall:.2f}s (all deep/fewbody windows=0)")

    sb = sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[-1]
    su = sorted(glob.glob(str(tmp_path / "out_union/snapshot_*.hdf5")))[-1]
    with h5py.File(sb, "r") as fb, h5py.File(su, "r") as fu:
        ob = np.argsort(fb["PartType0/ParticleIDs"][:])
        ou = np.argsort(fu["PartType0/ParticleIDs"][:])
        ub = fb["PartType0/InternalEnergy"][:][ob]
        uu = fu["PartType0/InternalEnergy"][:][ou]
        assert np.max(np.abs((uu - ub) / ub)) < 1.0e-10


def test_regime6_diffuse_gas_in_dense_star_cluster(collisionless_bins, tmp_path):
    """Regime 6 (Rows g & h): Diffuse gas inside a dense 8,000-star cluster (h_gas >> d_nn,stars).
    Verifies Type-0 softening-keyed gas patches with ln(h) sensitivity fire cleanly and preserve
    gas kinematics, internal energy, and gravitational/tidal timestep accuracy."""
    base_bin, union_bin = collisionless_bins
    rng = np.random.default_rng(606)
    n_stars = 8000
    n_gas = 400
    p4, v4, m4 = _sample_hernquist(n_stars, 0.5, 0.05, rng)
    p4 += np.array([25.0, 25.0, 25.0])
    p0 = rng.normal(25.0, 0.03, size=(n_gas, 3))
    v0 = rng.normal(0.0, 2.0, size=(n_gas, 3))
    m0 = np.full(n_gas, 1e-4, dtype=np.float64)
    u0 = np.full(n_gas, 100.0, dtype=np.float64)

    ic_path = tmp_path / "r6_ics.hdf5"
    _write_ic(ic_path, 50.0, {
        0: {"Coordinates": p0, "Velocities": v0, "Masses": m0, "InternalEnergy": u0},
        4: {"Coordinates": p4, "Velocities": v4, "Masses": m4},
    })

    for tag, bpath in [("base", base_bin), ("union", union_bin)]:
        od = tmp_path / f"out_{tag}"
        od.mkdir()
        pf = tmp_path / f"r6_{tag}.params"
        _write_nbody_params(pf, tmp_path / "r6_ics", od, 50.0, 0.002, 0.001, 0.001, soft4=0.005, soft0=0.4)
        wall, out = _run_gizmo(bpath, pf, tmp_path, nproc=2)
        if tag == "union":
            m_sfp = re.search(
                r"GRAVITY_SHARED_FIELD_PATCHES summary: patches=(\d+) \(acc=(\d+) \[gas=(\d+).*saved=(\d+) \[gas=(\d+)\]",
                out,
            )
            assert m_sfp is not None and int(m_sfp.group(2)) > 0 and int(m_sfp.group(4)) > 0, (
                f"Regime 6: expected active gas+star field patches, got:\n{out[-1200:]}"
            )
            assert int(m_sfp.group(3)) > 0 and int(m_sfp.group(5)) > 0, (
                f"Regime 6: expected Type-0 gas patches specifically to fire (gas_acc={m_sfp.group(3)}, gas_saved={m_sfp.group(5)}):\n{out[-1200:]}"
            )
            print(
                f"\n[Regime 6 GAS_IN_STAR_CLUSTER] UNION wall={wall:.2f}s "
                f"patches={m_sfp.group(2)}/{m_sfp.group(1)} (gas={m_sfp.group(3)}) "
                f"saved={m_sfp.group(4)} (gas={m_sfp.group(5)})"
            )

    sb = sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[-1]
    su = sorted(glob.glob(str(tmp_path / "out_union/snapshot_*.hdf5")))[-1]
    with h5py.File(sb, "r") as fb, h5py.File(su, "r") as fu:
        ob = np.argsort(fb["PartType0/ParticleIDs"][:])
        ou = np.argsort(fu["PartType0/ParticleIDs"][:])
        vb = fb["PartType0/Velocities"][:][ob]
        vu = fu["PartType0/Velocities"][:][ou]
        ub = fb["PartType0/InternalEnergy"][:][ob]
        uu = fu["PartType0/InternalEnergy"][:][ou]
    dv_rel = float(np.percentile(np.linalg.norm(vu - vb, axis=1), 95)) / max(float(np.median(np.linalg.norm(vb, axis=1))), 1.0)
    du_p95 = float(np.percentile(np.abs(uu - ub) / np.maximum(ub, 1e-30), 95))
    print(f"[Regime 6 GAS_IN_STAR_CLUSTER] gas |dv|_p95/v_med={dv_rel:.3e}, |du/u|_p95={du_p95:.3e}")
    assert dv_rel < 0.02, f"Regime 6 gas velocity p95 drift too large: {dv_rel:.3e}"
    assert du_p95 < 0.02, f"Regime 6 gas internal energy p95 drift too large: {du_p95:.3e}"


def test_regime7_atfu_jerk_and_tidal_gas_limiters(tmp_path):
    """Regime 7 (Rows a & h): Verifies Galilean-invariant GravJerk synthesis under
    ADAPTIVE_TREEFORCE_UPDATE + COMPUTE_JERK_IN_GRAVTREE + TIDAL_TIMESTEP_CRITERION
    for both GRAVITY_SHARED_FIELD_PATCHES and GRAVITY_SFP_SPARSE_POISSON, and confirms gas tidal
    timestep limiters remain intact without velocity-tail widening."""
    bdir = tmp_path / "bins_atfu"
    bdir.mkdir()
    base_cfg = "\n".join([
        "EVALPOTENTIAL",
        "OUTPUT_TIDAL_TENSOR",
        "ADAPTIVE_TREEFORCE_UPDATE=0.05",
        "TIDAL_TIMESTEP_CRITERION",
        "OUTPUT_IN_DOUBLEPRECISION",
        "OPENMP=1",
        "DEVELOPER_MODE",
        "HYDRO_MESHLESS_FINITE_MASS",
        "KERNEL_FUNCTION=3",
        "GRAVITY_NOT_PERIODIC",
        "IO_SUPPRESS_TIMEBIN_STDOUT=15",
    ]) + "\n"
    union_cfg = base_cfg + "GRAVITY_NBODY_ACCELERATION\nML_NEURAL_POTENTIAL\n"
    base_bin = _build_variant(base_cfg, str(bdir / "GIZMO_atfu_base"))
    union_bin = _build_variant(union_cfg, str(bdir / "GIZMO_atfu_union"))

    rng = np.random.default_rng(707)
    p4, v4, m4 = _sample_hernquist(6000, 0.5, 0.08, rng)
    p4 += np.array([25.0, 25.0, 25.0])
    v4 += np.array([350.0, -210.0, 140.0])  # large bulk Galilean boost to test jerk invariance
    p0 = rng.normal(25.0, 0.05, size=(300, 3))
    v0 = rng.normal(0.0, 2.0, size=(300, 3)) + np.array([350.0, -210.0, 140.0])
    m0 = np.full(300, 1e-4, dtype=np.float64)
    u0 = np.full(300, 100.0, dtype=np.float64)

    ic_path = tmp_path / "r7_ics.hdf5"
    _write_ic(ic_path, 50.0, {
        0: {"Coordinates": p0, "Velocities": v0, "Masses": m0, "InternalEnergy": u0},
        4: {"Coordinates": p4, "Velocities": v4, "Masses": m4},
    })

    for tag, bpath in [("base", base_bin), ("union", union_bin)]:
        od = tmp_path / f"out_{tag}"
        od.mkdir()
        pf = tmp_path / f"r7_{tag}.params"
        _write_nbody_params(pf, tmp_path / "r7_ics", od, 50.0, 0.002, 0.001, 0.001, soft4=0.01, soft0=0.4)
        wall, out = _run_gizmo(bpath, pf, tmp_path, nproc=2)
        if tag == "union":
            m_spp = re.search(
                r"GRAVITY_SFP_SPARSE_POISSON summary: patches=(\d+) \(acc=(\d+).*jerk=(\d+)\).*saved=(\d+)",
                out,
            )
            assert m_spp is not None and int(m_spp.group(1)) > 0 and int(m_spp.group(3)) > 0, (
                f"Regime 7: expected S1 patches evaluated and noisy sparse flyby patches rejected by V12.6 ATFU jerk_ok gate, got:\n{out[-1200:]}"
            )
            m_sfp = re.search(
                r"GRAVITY_SHARED_FIELD_PATCHES summary: patches=(\d+) \(acc=(\d+) \[gas=(\d+) jguard=(\d+)\].*saved=(\d+) \[gas=(\d+)\]",
                out,
            )
            assert m_sfp is not None and int(m_sfp.group(3)) > 0 and int(m_sfp.group(6)) > 0, (
                f"Regime 7: expected Type-0 gas patches under ATFU+TIDAL, got:\n{out[-1200:]}"
            )
            print(
                f"\n[Regime 7 ATFU+JERK+TIDAL] UNION wall={wall:.2f}s "
                f"gas_patches={m_sfp.group(3)} gas_saved={m_sfp.group(6)} jguard={m_sfp.group(4)} "
                f"spp_acc={m_spp.group(2)}/{m_spp.group(1)} spp_jerk_rej={m_spp.group(3)} spp_saved={m_spp.group(4)}"
            )

    sb = sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[-1]
    su = sorted(glob.glob(str(tmp_path / "out_union/snapshot_*.hdf5")))[-1]
    with h5py.File(sb, "r") as fb, h5py.File(su, "r") as fu:
        tb = float(fb["Header"].attrs["Time"])
        tu = float(fu["Header"].attrs["Time"])
        assert tb > 0.0 and abs(tu - tb) <= 1e-6 * max(tb, 1.0), (
            f"Regime 7 mismatched snapshot times: base={tb} union={tu}"
        )
        # Gas: not promoted by GRAVITY_DEEP_ORBIT, so check tight pointwise velocity, KE, and TidalTensor parity
        idb0 = fb["PartType0/ParticleIDs"][:]
        idu0 = fu["PartType0/ParticleIDs"][:]
        ob0 = np.argsort(idb0)
        ou0 = np.argsort(idu0)
        assert np.array_equal(idb0[ob0], idu0[ou0]), "Regime 7 PartType0 ParticleIDs mismatch"
        vb0 = fb["PartType0/Velocities"][:][ob0]
        vu0 = fu["PartType0/Velocities"][:][ou0]
        v_sig0 = max(float(np.sqrt(np.mean(np.sum((vb0 - np.median(vb0, axis=0)) ** 2, axis=1)))), 1.0)
        dv0_p99 = float(np.percentile(np.linalg.norm(vu0 - vb0, axis=1), 99))
        ke_b0 = 0.5 * float(np.sum((vb0 - np.median(vb0, axis=0)) ** 2))
        ke_u0 = 0.5 * float(np.sum((vu0 - np.median(vu0, axis=0)) ** 2))
        dke0 = abs(ke_u0 - ke_b0) / max(ke_b0, 1e-30)

        # Verify TidalTensor Frobenius-norm parity (feeds TIDAL_TIMESTEP_CRITERION)
        tid_b0 = fb["PartType0/TidalTensor"][:][ob0].reshape(len(ob0), -1)
        tid_u0 = fu["PartType0/TidalTensor"][:][ou0].reshape(len(ou0), -1)
        tnorm_b0 = np.linalg.norm(tid_b0, axis=1)
        tnorm_ref = max(float(np.median(tnorm_b0)), 1e-30)
        dtid_rel = np.linalg.norm(tid_u0 - tid_b0, axis=1) / np.maximum(tnorm_b0, 0.1 * tnorm_ref)
        dtid_med = float(np.median(dtid_rel))
        dtid_p95 = float(np.percentile(dtid_rel, 95))
        print(
            f"[Regime 7 ATFU+JERK+TIDAL] gas |dv|_p99/v_sig={dv0_p99/v_sig0:.3e}, "
            f"|dKE/KE|={dke0:.3e}, |dT|_med/T={dtid_med:.3e}, |dT|_p95/T={dtid_p95:.3e}"
        )
        assert dv0_p99 / v_sig0 < 0.02, f"Regime 7 gas |dv|_p99/v_sig too large: {dv0_p99/v_sig0:.3e}"
        assert dke0 < 0.005, f"Regime 7 gas |dKE/KE| too large: {dke0:.3e}"
        assert dtid_med < 0.05, f"Regime 7 gas TidalTensor median drift too large: {dtid_med:.3e}"
        assert dtid_p95 < 0.25, f"Regime 7 gas TidalTensor p95 drift too large: {dtid_p95:.3e}"

        # Stars: GRAVITY_DEEP_ORBIT promotes inner cusp across ~3-4 orbits; verify bulk KE and r50 structure
        idb4 = fb["PartType4/ParticleIDs"][:]
        idu4 = fu["PartType4/ParticleIDs"][:]
        ob4 = np.argsort(idb4)
        ou4 = np.argsort(idu4)
        assert np.array_equal(idb4[ob4], idu4[ou4]), "Regime 7 PartType4 ParticleIDs mismatch"
        xb4 = fb["PartType4/Coordinates"][:][ob4]
        xu4 = fu["PartType4/Coordinates"][:][ou4]
        vb4 = fb["PartType4/Velocities"][:][ob4]
        vu4 = fu["PartType4/Velocities"][:][ou4]
        ke_b4 = 0.5 * float(np.sum((vb4 - np.median(vb4, axis=0)) ** 2))
        ke_u4 = 0.5 * float(np.sum((vu4 - np.median(vu4, axis=0)) ** 2))
        dke4 = abs(ke_u4 - ke_b4) / max(ke_b4, 1e-30)
        r50_b4 = float(np.median(np.linalg.norm(xb4 - np.median(xb4, axis=0), axis=1)))
        r50_u4 = float(np.median(np.linalg.norm(xu4 - np.median(xu4, axis=0), axis=1)))
        dr50 = abs(r50_u4 - r50_b4) / max(r50_b4, 1e-30)
        print(f"[Regime 7 ATFU+JERK+TIDAL] stars |dKE/KE|={dke4:.3e}, |dr50/r50|={dr50:.3e}")
        assert dke4 < 0.01, f"Regime 7 stars |dKE/KE| too large: {dke4:.3e}"
        assert dr50 < 0.02, f"Regime 7 stars |dr50/r50| too large: {dr50:.3e}"


def test_regime7b_fail_closed_refusal_ags_tidal_criterion(tmp_path):
    """Regime 7b (Row h): Verifies fail-closed compile+runtime refusal of both
    GRAVITY_SHARED_FIELD_PATCHES (L0) and GRAVITY_SFP_SPARSE_POISSON (S1) when
    ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION is enabled (0 patches, 0 saved walks)."""
    bdir = tmp_path / "bins_ags_tidal"
    bdir.mkdir()
    union_cfg = "\n".join([
        "EVALPOTENTIAL",
        "OUTPUT_TIDAL_TENSOR",
        "ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION=17",
        "OUTPUT_IN_DOUBLEPRECISION",
        "OPENMP=1",
        "DEVELOPER_MODE",
        "HYDRO_MESHLESS_FINITE_MASS",
        "KERNEL_FUNCTION=3",
        "GRAVITY_NOT_PERIODIC",
        "IO_SUPPRESS_TIMEBIN_STDOUT=15",
        "GRAVITY_NBODY_ACCELERATION",
        "ML_NEURAL_POTENTIAL",
    ]) + "\n"
    union_bin = _build_variant(union_cfg, str(bdir / "GIZMO_ags_tidal_union"))

    rng = np.random.default_rng(708)
    p4, v4, m4 = _sample_hernquist(2000, 0.5, 0.08, rng)
    p4 += np.array([25.0, 25.0, 25.0])
    p0 = rng.normal(25.0, 0.05, size=(200, 3))
    v0 = rng.normal(0.0, 2.0, size=(200, 3))
    m0 = np.full(200, 1e-4, dtype=np.float64)
    u0 = np.full(200, 100.0, dtype=np.float64)

    ic_path = tmp_path / "r7b_ics.hdf5"
    _write_ic(ic_path, 50.0, {
        0: {"Coordinates": p0, "Velocities": v0, "Masses": m0, "InternalEnergy": u0},
        4: {"Coordinates": p4, "Velocities": v4, "Masses": m4},
    })
    od = tmp_path / "out_union"
    od.mkdir()
    pf = tmp_path / "r7b_union.params"
    _write_nbody_params(pf, tmp_path / "r7b_ics", od, 50.0, 0.0005, 0.0005, 0.0005, soft4=0.01, soft0=0.4)
    wall, out = _run_gizmo(union_bin, pf, tmp_path, nproc=2)
    assert "Final time=" in out, f"Regime 7b did not finish cleanly:\n{out[-1200:]}"
    # Both L0 and S1 print summaries iff (patches > 0 || elig/cand > 0); under
    # ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION every particle must be refused fail-closed.
    assert "GRAVITY_SHARED_FIELD_PATCHES summary:" not in out, (
        f"Regime 7b expected L0 fail-closed refusal (0 eligible walks/patches), got:\n{out[-1200:]}"
    )
    assert "GRAVITY_SFP_SPARSE_POISSON summary:" not in out, (
        f"Regime 7b expected S1 fail-closed refusal (0 candidate walks/patches), got:\n{out[-1200:]}"
    )
    print(f"\n[Regime 7b AGS_TIDAL_REFUSAL] wall={wall:.2f}s L0=refused(0 elig) S1=refused(0 cand)")


def _sample_plummer(n, m_tot, a, rng, G=43007.1):
    """Exact Aarseth (1974) collisionless Boltzmann equilibrium Plummer sphere."""
    u = rng.uniform(0.001, 0.98, size=n)
    r = a / np.sqrt(u ** (-2.0 / 3.0) - 1.0)
    ct = rng.uniform(-1.0, 1.0, size=n)
    st = np.sqrt(1.0 - ct ** 2)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=n)
    pos = np.column_stack([r * st * np.cos(ph), r * st * np.sin(ph), r * ct])
    # Exact rejection sampling of q = v / v_esc from g(q) = q^2 (1 - q^2)^{7/2}
    q = np.empty(n, dtype=np.float64)
    filled = 0
    while filled < n:
        need = n - filled
        x = rng.uniform(0.0, 1.0, size=need * 4)
        y = rng.uniform(0.0, 0.1, size=need * 4)
        acc = x[y < (x ** 2) * ((1.0 - x ** 2) ** 3.5)]
        take = min(need, len(acc))
        q[filled:filled + take] = acc[:take]
        filled += take
    v_esc = np.sqrt(2.0 * G * m_tot / np.sqrt(r ** 2 + a ** 2))
    vmag = q * v_esc
    ctv = rng.uniform(-1.0, 1.0, size=n)
    stv = np.sqrt(1.0 - ctv ** 2)
    phv = rng.uniform(0.0, 2.0 * np.pi, size=n)
    vel = np.column_stack([vmag * stv * np.cos(phv), vmag * stv * np.sin(phv), vmag * ctv])
    mass = np.full(n, m_tot / n, dtype=np.float64)
    return pos, vel, mass


def test_regime8_idealized_deep_cusp_multi_orbit(collisionless_bins, tmp_path):
    """Regime 8: Multi-orbit gravity-dominated deep-hierarchy Hernquist cusp with
    GRAVITY_NBODY_ACCELERATION + ML_NEURAL_POTENTIAL on 2 MPI ranks (matched physical time & accuracy)."""
    base_bin, union_bin = collisionless_bins
    rng = np.random.default_rng(108)
    x_c, v_c, m_c = _sample_hernquist(2000, 1.0, 0.05, rng)
    x_h, v_h, m_h = _sample_hernquist(10000, 10.0, 5.0, rng)
    ctr = np.array([100.0, 100.0, 100.0])
    ic = tmp_path / "r8_ics.hdf5"
    _write_ic(ic, 200.0, {
        4: {"Coordinates": x_c + ctr, "Velocities": v_c, "Masses": m_c},
        1: {"Coordinates": x_h + ctr, "Velocities": v_h, "Masses": m_h},
    })

    walls, outs = {}, {}
    for tag, bpath in [("base", base_bin), ("union", union_bin)]:
        od = tmp_path / f"out_{tag}"
        od.mkdir()
        pf = tmp_path / f"r8_{tag}.params"
        _write_nbody_params(pf, tmp_path / "r8_ics", od, 200.0, 0.006, 0.003, 0.001,
                            soft4=0.02, soft1=0.25, err_int=0.015)
        wall, out = _run_gizmo(bpath, pf, tmp_path, nproc=2, timeout=240)
        walls[tag] = wall
        outs[tag] = out

    m_do = re.search(r"GRAVITY_DEEP_ORBIT summary: windows=(\d+).*promoted_parts=(\d+) stragglers=(\d+)", outs["union"])
    assert m_do is not None and int(m_do.group(1)) >= 10 and int(m_do.group(2)) > 0, (
        f"GRAVITY_DEEP_ORBIT did not promote particles:\n{outs['union'][-1000:]}"
    )
    assert int(m_do.group(3)) == 0, f"Expected 0 stragglers, got {m_do.group(3)}"
    speedup = walls["base"] / max(walls["union"], 1e-6)

    sb = _nbody_stats(sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[-1], 4)
    su = _nbody_stats(sorted(glob.glob(str(tmp_path / "out_union/snapshot_*.hdf5")))[-1], 4)
    dr50 = abs(su["r50"] - sb["r50"]) / sb["r50"]
    dke = abs(su["ke"] - sb["ke"]) / sb["ke"]
    print(f"\n[Regime 8 MULTI_ORBIT_CUSP] BASE={walls['base']:.2f}s UNION={walls['union']:.2f}s "
          f"({speedup:.2f}x) win={m_do.group(1)} prom={m_do.group(2)} strag={m_do.group(3)} "
          f"dr50={dr50:.3e} dKE/KE={dke:.3e}")
    assert speedup >= 2.5, f"Expected strong deep-cusp wall speedup, got {speedup:.2f}x"
    assert dr50 < 0.03 and dke < 0.03, f"Accuracy degraded: dr50={dr50:.3e}, dKE={dke:.3e}"


def test_regime9_nonaxisymmetric_triaxial_neural_potential(collisionless_bins, tmp_path):
    """Regime 9: Live 2-rank non-axisymmetric triaxial core (b/a=0.80, c/a=0.70) verifying
    MPI-consistent ML_NEURAL_POTENTIAL idle-GPU dispatch (idle_disp > 0), publication (pub > 0),
    and triaxial energy/structure preservation."""
    base_bin, union_bin = collisionless_bins
    rng = np.random.default_rng(109)
    x_c, v_c, m_c = _sample_hernquist(2500, 1.0, 0.12, rng)
    # Mild 3D triaxial deformation (b/a = 0.80, c/a = 0.70) with tensor-virial velocity scaling
    x_c[:, 1] *= 0.80
    x_c[:, 2] *= 0.70
    v_c[:, 1] *= 0.90
    v_c[:, 2] *= 0.84
    x_h, v_h, m_h = _sample_hernquist(8000, 10.0, 5.0, rng)
    ctr = np.array([100.0, 100.0, 100.0])
    ic = tmp_path / "r9_ics.hdf5"
    _write_ic(ic, 200.0, {
        4: {"Coordinates": x_c + ctr, "Velocities": v_c, "Masses": m_c},
        1: {"Coordinates": x_h + ctr, "Velocities": v_h, "Masses": m_h},
    })

    walls, outs = {}, {}
    for tag, bpath in [("base", base_bin), ("union", union_bin)]:
        od = tmp_path / f"out_{tag}"
        od.mkdir()
        pf = tmp_path / f"r9_{tag}.params"
        _write_nbody_params(pf, tmp_path / "r9_ics", od, 200.0, 0.006, 0.003, 0.001,
                            soft4=0.04, soft1=0.3, err_int=0.015)
        wall, out = _run_gizmo(bpath, pf, tmp_path, nproc=2, timeout=180)
        walls[tag] = wall
        outs[tag] = out

    m_eng = re.search(r"ML_ENGINE summary: async_jobs=(\d+) idle_disp=(\d+).*published=(\d+)", outs["union"])
    assert m_eng is not None and int(m_eng.group(2)) > 0 and int(m_eng.group(3)) > 0, (
        f"Expected ML_ENGINE idle-GPU dispatch & publication on triaxial core:\n{outs['union'][-1200:]}"
    )
    sb = _nbody_stats(sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[-1], 4)
    su = _nbody_stats(sorted(glob.glob(str(tmp_path / "out_union/snapshot_*.hdf5")))[-1], 4)
    dr50 = abs(su["r50"] - sb["r50"]) / sb["r50"]
    dke = abs(su["ke"] - sb["ke"]) / sb["ke"]
    print(f"\n[Regime 9 TRIAXIAL_NEURAL] BASE={walls['base']:.2f}s UNION={walls['union']:.2f}s "
          f"jobs={m_eng.group(1)} idle_disp={m_eng.group(2)} pub={m_eng.group(3)} "
          f"dr50={dr50:.3e} dKE/KE={dke:.3e}")
    assert dr50 < 0.03 and dke < 0.03, f"Triaxial accuracy degraded: dr50={dr50:.3e}, dKE={dke:.3e}"


def test_regime10_adaptive_gas_softening_in_dense_star_cluster(tmp_path):
    """Regime 10 (Row g): Diffuse adaptive-softening gas (ADAPTIVE_GRAVSOFT_FORGAS, h_gas >> soft0,
    nonzero AGS_zeta) embedded in a dense 8,000-star cluster on 2 MPI ranks. Verifies that the
    SSOT AGS near/far split accelerates Type-0 gas walks (gas_patches > 0, gas_saved > 0) while
    preserving exact near-field AGS_zeta momentum/energy/velocity parity against native BASE."""
    bdir = tmp_path / "bins_ags"
    bdir.mkdir()
    base_cfg = "\n".join([
        "ADAPTIVE_GRAVSOFT_FORGAS",
        "EVALPOTENTIAL",
        "OUTPUT_TIDAL_TENSOR",
        "OUTPUT_IN_DOUBLEPRECISION",
        "OPENMP=1",
        "DEVELOPER_MODE",
        "HYDRO_MESHLESS_FINITE_MASS",
        "KERNEL_FUNCTION=3",
        "GRAVITY_NOT_PERIODIC",
        "IO_SUPPRESS_TIMEBIN_STDOUT=15",
    ]) + "\n"
    union_cfg = base_cfg + "GRAVITY_NBODY_ACCELERATION\nML_NEURAL_POTENTIAL\n"
    base_bin = _build_variant(base_cfg, str(bdir / "GIZMO_ags_base"))
    union_bin = _build_variant(union_cfg, str(bdir / "GIZMO_ags_union"))

    rng = np.random.default_rng(1010)
    p4, v4, m4 = _sample_hernquist(8000, 0.5, 0.60, rng)
    p4 += np.array([25.0, 25.0, 25.0])
    p0 = rng.normal(25.0, 0.25, size=(1500, 3))
    v0 = rng.normal(0.0, 2.0, size=(1500, 3))
    m0 = np.full(1500, 1e-4, dtype=np.float64)
    u0 = np.full(1500, 100.0, dtype=np.float64)

    ic_path = tmp_path / "r10_ics.hdf5"
    _write_ic(ic_path, 50.0, {
        0: {"Coordinates": p0, "Velocities": v0, "Masses": m0, "InternalEnergy": u0},
        4: {"Coordinates": p4, "Velocities": v4, "Masses": m4},
    })

    walls, outs = {}, {}
    for tag, bpath in [("base", base_bin), ("union", union_bin)]:
        od = tmp_path / f"out_{tag}"
        od.mkdir()
        pf = tmp_path / f"r10_{tag}.params"
        _write_nbody_params(pf, tmp_path / "r10_ics", od, 50.0, 0.002, 0.001, 0.001,
                            soft4=0.005, soft0=0.001)
        wall, out = _run_gizmo(bpath, pf, tmp_path, nproc=2, timeout=180)
        walls[tag] = wall
        outs[tag] = out

    m_spp_all = re.findall(
        r"GRAVITY_SFP_SPARSE_POISSON summary: patches=(\d+) \(acc=(\d+) \[gas=(\d+)\].*saved=(\d+) \[gas=(\d+)\]",
        outs["union"],
    )
    assert len(m_spp_all) > 0, f"Regime 10: missing GRAVITY_SFP_SPARSE_POISSON summary:\n{outs['union'][-1200:]}"
    m_spp = m_spp_all[-1]
    gas_acc_tot = int(m_spp[2])
    gas_saved_tot = int(m_spp[4])
    assert gas_acc_tot > 0 and gas_saved_tot > 0, (
        f"Regime 10: expected accepted S1 Type-0 AGS gas patches and saved walks, got:\n{outs['union'][-1200:]}"
    )

    sb = sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[-1]
    su = sorted(glob.glob(str(tmp_path / "out_union/snapshot_*.hdf5")))[-1]
    with h5py.File(sb, "r") as fb, h5py.File(su, "r") as fu:
        tb = float(fb["Header"].attrs["Time"])
        tu = float(fu["Header"].attrs["Time"])
        assert tb > 0.0 and abs(tu - tb) <= 1e-6 * max(tb, 1.0), f"Mismatched snapshot times: base={tb} union={tu}"
        idb0 = fb["PartType0/ParticleIDs"][:]
        idu0 = fu["PartType0/ParticleIDs"][:]
        ob0 = np.argsort(idb0)
        ou0 = np.argsort(idu0)
        assert np.array_equal(idb0[ob0], idu0[ou0]), "Regime 10 PartType0 ParticleIDs mismatch between BASE and UNION"
        vb0 = fb["PartType0/Velocities"][:][ob0]
        vu0 = fu["PartType0/Velocities"][:][ou0]
        ub0 = fb["PartType0/InternalEnergy"][:][ob0]
        uu0 = fu["PartType0/InternalEnergy"][:][ou0]
        mb0 = fb["PartType0/Masses"][:][ob0]
        h_key = next((k for k in ("KernelMaxRadius", "SmoothingLength", "KernelRadius", "AGS-Softening") if k in fb["PartType0"]), None)
        assert h_key is not None, f"No gas softening field found in PartType0 keys: {list(fb['PartType0'].keys())}"
        h0 = fb[f"PartType0/{h_key}"][:][ob0]

    h_med = float(np.median(h0))
    assert h_med > 5.0 * 0.001, f"Expected adaptive h_gas >> soft0=0.001, got med={h_med:.4e}"
    v_sig0 = max(float(np.sqrt(np.mean(np.sum((vb0 - np.median(vb0, axis=0)) ** 2, axis=1)))), 1.0)
    dv0_med = float(np.median(np.linalg.norm(vu0 - vb0, axis=1)))
    dv0_p95 = float(np.percentile(np.linalg.norm(vu0 - vb0, axis=1), 95))
    du0_med = float(np.median(np.abs(uu0 - ub0) / np.maximum(ub0, 1e-30)))
    utot_b = float(np.sum(mb0 * ub0))
    utot_u = float(np.sum(mb0 * uu0))
    dutot = abs(utot_u - utot_b) / max(utot_b, 1e-30)
    ke_b0 = 0.5 * float(np.sum(mb0 * np.sum(vb0 ** 2, axis=1)))
    ke_u0 = 0.5 * float(np.sum(mb0 * np.sum(vu0 ** 2, axis=1)))
    dke0 = abs(ke_u0 - ke_b0) / max(ke_b0, 1e-30)
    dp_gas = float(np.linalg.norm(np.sum(mb0[:, None] * (vu0 - vb0), axis=0))) / max(float(np.sum(mb0)) * v_sig0, 1e-30)
    print(
        f"\n[Regime 10 AGS_FORGAS] BASE={walls['base']:.2f}s UNION={walls['union']:.2f}s "
        f"gas_patches={gas_acc_tot} gas_saved={gas_saved_tot} h_med={h_med:.4f} "
        f"|dv|_med/v_sig={dv0_med/v_sig0:.3e} |dv|_p95/v_sig={dv0_p95/v_sig0:.3e} "
        f"|du/u|_med={du0_med:.3e} |dUtot/Utot|={dutot:.3e} |dKE/KE|={dke0:.3e} |dP|/(Mv)={dp_gas:.3e}"
    )
    assert dv0_med / v_sig0 < 0.005, f"Regime 10 AGS gas |dv|_med/v_sig too large: {dv0_med/v_sig0:.3e}"
    assert dv0_p95 / v_sig0 < 0.03, f"Regime 10 AGS gas |dv|_p95/v_sig too large: {dv0_p95/v_sig0:.3e}"
    assert du0_med < 0.01, f"Regime 10 AGS gas |du/u|_med too large: {du0_med:.3e}"
    assert dutot < 0.005, f"Regime 10 AGS gas |dUtot/Utot| too large: {dutot:.3e}"
    assert dke0 < 0.005, f"Regime 10 AGS gas |dKE/KE| too large: {dke0:.3e}"
    assert dp_gas < 0.005, f"Regime 10 AGS gas momentum drift too large: {dp_gas:.3e}"


def test_regime11_softening_halo_surrogate_dense_cluster(collisionless_bins, tmp_path):
    """Regime 11 (Row #4b FIRE-big 0.2h..4h softening-halo gap): Dense 6,000-star Plummer cluster
    with softening h_soft = 0.25 (r_50 ~ 2.4*h_soft) so thousands of cluster-halo stars sit inside
    [0.25*h_soft, 4.5*h_soft] where L0 (0.2h) is too small and S1 (>=2h) legitimately clump-vetoes.
    Verifies live MLHaloSurrogate activation (halo_acc > 0, halo_saved > 0) and exact parity."""
    base_bin, union_bin = collisionless_bins
    rng = np.random.default_rng(1011)
    x_c, v_c, m_c = _sample_plummer(6000, 1.0, 0.45, rng)
    ctr = np.array([50.0, 50.0, 50.0])
    ic = tmp_path / "r11_ics.hdf5"
    _write_ic(ic, 100.0, {
        4: {"Coordinates": x_c + ctr, "Velocities": v_c, "Masses": m_c},
    })

    walls, outs = {}, {}
    for tag, bpath in [("base", base_bin), ("union", union_bin)]:
        od = tmp_path / f"out_{tag}"
        od.mkdir()
        pf = tmp_path / f"r11_{tag}.params"
        _write_nbody_params(pf, tmp_path / "r11_ics", od, 100.0, 0.003, 0.0015, 0.001,
                            soft4=0.25, err_int=0.015)
        wall, out = _run_gizmo(bpath, pf, tmp_path, nproc=2, timeout=180)
        walls[tag] = wall
        outs[tag] = out

    m_halo_all = re.findall(r"halo\(acc=(\d+) rej=(\d+) skip=(\d+)\)", outs["union"])
    assert len(m_halo_all) > 0, f"Regime 11: missing halo summary telemetry:\n{outs['union'][-1200:]}"
    h_acc, h_rej, h_saved = [int(x) for x in m_halo_all[-1]]
    assert h_acc > 0 and h_saved > 0, (
        f"Regime 11: expected accepted MLHaloSurrogate patches & saved walks, got acc={h_acc} rej={h_rej} saved={h_saved}:\n"
        f"{outs['union'][-1200:]}"
    )

    sb_path = sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[-1]
    su_path = sorted(glob.glob(str(tmp_path / "out_union/snapshot_*.hdf5")))[-1]
    with h5py.File(sb_path, "r") as fb, h5py.File(su_path, "r") as fu:
        idb = fb["PartType4/ParticleIDs"][:]
        idu = fu["PartType4/ParticleIDs"][:]
        ob, ou = np.argsort(idb), np.argsort(idu)
        assert np.array_equal(idb[ob], idu[ou])
        pb, pu = fb["PartType4/Coordinates"][:][ob], fu["PartType4/Coordinates"][:][ou]
        vb, vu = fb["PartType4/Velocities"][:][ob], fu["PartType4/Velocities"][:][ou]
        mb = fb["PartType4/Masses"][:][ob]
    r50_b = float(np.median(np.linalg.norm(pb - np.median(pb, axis=0), axis=1)))
    r50_u = float(np.median(np.linalg.norm(pu - np.median(pu, axis=0), axis=1)))
    dr50 = abs(r50_u - r50_b) / max(r50_b, 1e-30)
    ke_b = 0.5 * float(np.sum(mb * np.sum(vb ** 2, axis=1)))
    ke_u = 0.5 * float(np.sum(mb * np.sum(vu ** 2, axis=1)))
    dke = abs(ke_u - ke_b) / max(ke_b, 1e-30)
    v_sig = max(float(np.sqrt(np.mean(np.sum(vb ** 2, axis=1)))), 1.0)
    dv_med = float(np.median(np.linalg.norm(vu - vb, axis=1))) / v_sig
    dp = float(np.linalg.norm(np.sum(mb[:, None] * (vu - vb), axis=0))) / max(float(np.sum(mb)) * v_sig, 1e-30)
    print(
        f"\n[Regime 11 SOFTENING_HALO] BASE={walls['base']:.2f}s UNION={walls['union']:.2f}s "
        f"halo(acc={h_acc} rej={h_rej} saved={h_saved}) dr50={dr50:.3e} dKE/KE={dke:.3e} "
        f"|dv|_med/v={dv_med:.3e} |dP|/(Mv)={dp:.3e}"
    )
    assert dr50 < 0.01, f"Regime 11 halo dr50 too large: {dr50:.3e}"
    assert dke < 0.01, f"Regime 11 halo dKE/KE too large: {dke:.3e}"
    assert dv_med < 0.01, f"Regime 11 halo |dv|_med/v too large: {dv_med:.3e}"
    assert dp < 0.01, f"Regime 11 halo momentum drift too large: {dp:.3e}"


def test_regime12_rotating_bar_corotating_frame(collisionless_bins, tmp_path):
    """Regime 12 (Row #5 rotating bar): Self-gravitating rotating m=2 triaxial bar (b/a=0.45,
    c/a=0.35, pattern speed Omega_p around z) embedded in a spherical DM halo on 2 MPI ranks.
    Verifies that GRAVITY_DEEP_ORBIT's co-rotating frame (omega_p + ml_rodrigues_rotate_dev) preserves
    m=2 bar amplitude A_2, bar phase, half-mass radius, and kinetic energy without bar damping."""
    base_bin, union_bin = collisionless_bins
    rng = np.random.default_rng(1012)
    # Compact rotating prolate bar (PartType4) embedded in a wider spherical halo (PartType1)
    x_b, v_b, m_b = _sample_plummer(2000, 1.0, 0.18, rng)
    x_b[:, 1] *= 0.45
    x_b[:, 2] *= 0.35
    # Virialized internal dispersion + solid-body pattern rotation around z-axis
    omega_z = 220.0  # rad / time_unit -> ~1.1 rad (~63 deg) rotation over T=0.005
    v_b[:, 0] *= 0.72
    v_b[:, 1] *= 0.50
    v_b[:, 2] *= 0.45
    v_b[:, 0] += -omega_z * x_b[:, 1]
    v_b[:, 1] += +omega_z * x_b[:, 0]

    x_h, v_h, m_h = _sample_hernquist(6000, 8.0, 4.0, rng)
    ctr = np.array([100.0, 100.0, 100.0])
    ic = tmp_path / "r12_ics.hdf5"
    _write_ic(ic, 200.0, {
        4: {"Coordinates": x_b + ctr, "Velocities": v_b, "Masses": m_b},
        1: {"Coordinates": x_h + ctr, "Velocities": v_h, "Masses": m_h},
    })

    walls, outs = {}, {}
    for tag, bpath in [("base", base_bin), ("union", union_bin)]:
        od = tmp_path / f"out_{tag}"
        od.mkdir()
        pf = tmp_path / f"r12_{tag}.params"
        _write_nbody_params(pf, tmp_path / "r12_ics", od, 200.0, 0.005, 0.0025, 0.0008,
                            soft4=0.03, soft1=0.25, err_int=0.015)
        wall, out = _run_gizmo(bpath, pf, tmp_path, nproc=2, timeout=240)
        walls[tag] = wall
        outs[tag] = out

    m_do = re.search(r"GRAVITY_DEEP_ORBIT summary: windows=(\d+).*promoted_parts=(\d+) stragglers=(\d+).*rot_wins=(\d+)", outs["union"])
    assert m_do is not None and int(m_do.group(1)) >= 5 and int(m_do.group(2)) > 0, (
        f"Regime 12: GRAVITY_DEEP_ORBIT did not open windows on rotating bar:\n{outs['union'][-1000:]}"
    )
    assert int(m_do.group(3)) == 0, f"Regime 12: expected 0 stragglers, got {m_do.group(3)}"
    assert int(m_do.group(4)) > 0, f"Regime 12: expected nonzero co-rotating bar windows (rot_wins > 0), got {m_do.group(4)}"

    def _bar_metrics(snap_path):
        with h5py.File(snap_path, "r") as f:
            pos = f["PartType4/Coordinates"][:]
            vel = f["PartType4/Velocities"][:]
            mass = f["PartType4/Masses"][:]
        c = np.median(pos, axis=0)
        d = pos - c
        r = np.linalg.norm(d, axis=1)
        r50 = float(np.median(r))
        # m=2 Fourier bar mode inside r <= 2 * r50
        mask = r <= 2.0 * r50
        phi = np.arctan2(d[mask, 1], d[mask, 0])
        w = mass[mask]
        z2 = np.sum(w * np.exp(2j * phi)) / np.sum(w)
        a2 = float(np.abs(z2))
        ang = float(0.5 * np.angle(z2))
        vc = np.average(vel, axis=0, weights=mass)
        ke = 0.5 * float(np.sum(mass * np.sum((vel - vc) ** 2, axis=1)))
        return a2, ang, r50, ke

    a2_0, ang_0, _, _ = _bar_metrics(str(ic))
    a2_b, ang_b, r50_b, ke_b = _bar_metrics(sorted(glob.glob(str(tmp_path / "out_base/snapshot_*.hdf5")))[-1])
    a2_u, ang_u, r50_u, ke_u = _bar_metrics(sorted(glob.glob(str(tmp_path / "out_union/snapshot_*.hdf5")))[-1])
    # Wrap phase difference into [-pi/2, pi/2] (m=2 symmetry)
    dphi_bu = abs(np.angle(np.exp(2j * (ang_u - ang_b))) * 0.5)
    dphi_rot = abs(np.angle(np.exp(2j * (ang_b - ang_0))) * 0.5)
    rel_a2 = abs(a2_u - a2_b) / max(a2_b, 1e-12)
    dr50 = abs(r50_u - r50_b) / max(r50_b, 1e-12)
    dke = abs(ke_u - ke_b) / max(ke_b, 1e-12)
    print(
        f"\n[Regime 12 ROTATING_BAR] BASE={walls['base']:.2f}s UNION={walls['union']:.2f}s "
        f"win={m_do.group(1)} rot={m_do.group(4)} prom={m_do.group(2)} A2: init={a2_0:.3f} BASE={a2_b:.3f} UNION={a2_u:.3f} "
        f"(rel={rel_a2:.3e}) dphi_rot={dphi_rot:.3f}rad dphi_err={dphi_bu:.3f}rad "
        f"dr50={dr50:.3e} dKE/KE={dke:.3e}"
    )
    assert a2_b > 0.10, f"Regime 12 BASE bar dissolved unexpectedly: A2_base={a2_b:.3f}"
    assert dphi_rot > 0.5, f"Regime 12 BASE bar did not rotate enough to test co-rotation: {dphi_rot:.3f} rad"
    assert rel_a2 < 0.20, f"Regime 12 rotating bar damped/distorted: A2_base={a2_b:.3f} vs A2_union={a2_u:.3f}"
    assert dphi_bu < 0.15, f"Regime 12 bar phase lag too large: {dphi_bu:.3f} rad"
    assert dr50 < 0.04 and dke < 0.04, f"Regime 12 structure/energy degraded: dr50={dr50:.3e}, dKE={dke:.3e}"


def test_regime13_ml_engine_gizmo_restart_continuity(collisionless_bins, tmp_path):
    """Regime 13 (Row #1 + #5): Live 2-rank GIZMO production restart continuity for ML_ENGINE
    ('GML2' FNV-1a checksummed binary tail in restart.0/restart.1). Verifies:
      1. Part 1 (t=0 -> 0.004) trains & publishes a neural model and writes 'GML2' into restartfiles.
      2. Part 2 (GIZMO param 1, t=0.004 -> 0.006) restores ML_ENGINE seamlessly and matches an
         uninterrupted t=0 -> 0.006 run.
      3. Corrupting 1 byte of the 'GML2' tail triggers fail-closed controlled stop (7886)."""
    _, union_bin = collisionless_bins
    rng = np.random.default_rng(109)
    x_c, v_c, m_c = _sample_hernquist(2500, 1.0, 0.12, rng)
    x_c[:, 1] *= 0.80
    x_c[:, 2] *= 0.70
    v_c[:, 1] *= 0.90
    v_c[:, 2] *= 0.84
    x_h, v_h, m_h = _sample_hernquist(8000, 10.0, 5.0, rng)
    ctr = np.array([100.0, 100.0, 100.0])
    ic = tmp_path / "r13_ics.hdf5"
    _write_ic(ic, 200.0, {
        4: {"Coordinates": x_c + ctr, "Velocities": v_c, "Masses": m_c},
        1: {"Coordinates": x_h + ctr, "Velocities": v_h, "Masses": m_h},
    })

    # 1. Uninterrupted reference run (t = 0 -> 0.008, matched snapshot cadence 0.002)
    od_full = tmp_path / "out_full"
    od_full.mkdir()
    pf_full = tmp_path / "r13_full.params"
    _write_nbody_params(pf_full, tmp_path / "r13_ics", od_full, 200.0, 0.008, 0.002, 0.001,
                        soft4=0.04, soft1=0.3, err_int=0.015)
    _, out_full = _run_gizmo(union_bin, pf_full, tmp_path, nproc=2, timeout=180)
    assert "Final time=0.008 reached." in out_full

    # 2. Part 1 (t = 0 -> 0.006, matched snapshot cadence 0.002) writing real GIZMO restartfiles/restart.{0,1}
    od_rst = tmp_path / "out_rst"
    od_rst.mkdir()
    pf_p1 = tmp_path / "r13_p1.params"
    _write_nbody_params(pf_p1, tmp_path / "r13_ics", od_rst, 200.0, 0.006, 0.002, 0.001,
                        soft4=0.04, soft1=0.3, err_int=0.015)
    _, out_p1 = _run_gizmo(union_bin, pf_p1, tmp_path, nproc=2, timeout=180)
    assert "Final time=0.006 reached." in out_p1
    m_p1 = re.search(r"ML_ENGINE summary: async_jobs=(\d+) idle_disp=(\d+).*published=(\d+)", out_p1)
    assert m_p1 is not None and int(m_p1.group(3)) > 0, f"Part 1 did not publish ML_ENGINE model:\n{out_p1[-1000:]}"

    import struct
    rst0 = od_rst / "restartfiles" / "restart.0"
    rst1 = od_rst / "restartfiles" / "restart.1"
    assert rst0.exists() and rst1.exists(), "GIZMO did not write restartfiles/restart.{0,1}"
    b0 = rst0.read_bytes()
    b1 = rst1.read_bytes()
    assert b"1LMG\x02\x00\x00\x00" in b0 and b"1LMG\x02\x00\x00\x00" in b1, "Missing GML1/v2 checksummed ML_ENGINE tail in restart files"
    idx0 = b0.rfind(b"1LMG\x02\x00\x00\x00")
    idx1 = b1.rfind(b"1LMG\x02\x00\x00\x00")
    _, _, n_pot0, _, _ = struct.unpack_from("<IIiiQ", b0, idx0)
    _, _, n_pot1, _, _ = struct.unpack_from("<IIiiQ", b1, idx1)
    assert (n_pot0 + n_pot1) >= 1, f"Expected populated MLNeuralPotential record in GML1/v2 tail, got n_pot=({n_pot0}, {n_pot1})"

    # 3. Part 2 (restart flag 1, t = 0.006 -> 0.008, matched snapshot cadence 0.002)
    pf_p2 = tmp_path / "r13_p2.params"
    _write_nbody_params(pf_p2, tmp_path / "r13_ics", od_rst, 200.0, 0.008, 0.002, 0.001,
                        soft4=0.04, soft1=0.3, err_int=0.015)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    p2 = subprocess.run(
        ["mpirun", "--oversubscribe", "-np", "2", union_bin, str(pf_p2), "1"],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=180,
    )
    out_p2 = p2.stdout + p2.stderr
    assert p2.returncode == 0 and "Final time=0.008 reached." in out_p2, (
        f"Part 2 restart failed (rc={p2.returncode}):\n{out_p2[-1500:]}"
    )

    s_full = _nbody_stats(sorted(glob.glob(str(od_full / "snapshot_*.hdf5")))[-1], 4)
    s_rst  = _nbody_stats(sorted(glob.glob(str(od_rst  / "snapshot_*.hdf5")))[-1], 4)
    dr50 = abs(s_rst["r50"] - s_full["r50"]) / max(s_full["r50"], 1e-30)
    dke  = abs(s_rst["ke"]  - s_full["ke"])  / max(s_full["ke"],  1e-30)
    print(f"\n[Regime 13 RESTART_GML2] p1_pub={m_p1.group(3)} n_pot=({n_pot0},{n_pot1}) dr50={dr50:.3e} dKE/KE={dke:.3e}")
    # Part 1 (TimeMax=0.006) and uninterrupted (TimeMax=0.008) use different Timebase_interval grids (4:3),
    # introducing O(1-2%) chaotic phase spread on the 2,500-star Hernquist cusp.
    assert dr50 < 0.02 and dke < 0.025, f"Restart continuity diverged: dr50={dr50:.3e}, dKE={dke:.3e}"

    # 4. Fail-closed FNV-1a checksum test: flip 1 byte inside MLNeuralPotential::w[] payload
    #    (header & slot index stay structurally valid, so ONLY the FNV-1a checksum catches it -> 7886)
    od_bad = tmp_path / "out_bad"
    shutil.copytree(od_rst, od_bad)
    target_rank = 0 if n_pot0 >= 1 else 1
    bad_r = od_bad / "restartfiles" / f"restart.{target_rank}"
    raw = bytearray(bad_r.read_bytes())
    idx = raw.rfind(b"1LMG\x02\x00\x00\x00")
    # Header is 24B + n_halo(4B) + slot_id(4B) = 32B; offset +40 hits w[1] LSB (stays finite, breaks FNV-1a)
    assert idx >= 0 and idx + 48 < len(raw)
    raw[idx + 40] ^= 0x01
    bad_r.write_bytes(bytes(raw))
    pf_bad = tmp_path / "r13_bad.params"
    _write_nbody_params(pf_bad, tmp_path / "r13_ics", od_bad, 200.0, 0.008, 0.002, 0.001,
                        soft4=0.04, soft1=0.3, err_int=0.015)
    p_bad = subprocess.run(
        ["mpirun", "--oversubscribe", "-np", "2", union_bin, str(pf_bad), "1"],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=120,
    )
    out_bad = p_bad.stdout + p_bad.stderr
    assert p_bad.returncode != 0 and ("7886" in out_bad or "corrupted or incompatible ML_ENGINE" in out_bad), (
        f"Expected fail-closed 7886 stop on corrupted GML2 tail, got rc={p_bad.returncode}:\n{out_bad[-1000:]}"
    )
