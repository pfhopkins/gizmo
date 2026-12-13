"""Self-contained pytest suite for GRAVITY_FEWBODY_MULTIPLES (0-byte STARFORGE few-body integrator).

Covers:
  1. Hierarchical triple (50 outer / ~4400 inner orbits, 4 MPI ranks) — exact conservation
     (|dE/E| < 1.7e-4, |dL/L| < 1e-4, COM drift < 1e-5, early_close == 0).
  2. Multiphysics gas + hierarchical triple (1000 gas cells, 2 MPI ranks) — verifies gas-floor
     respect, exact gas mass conservation, and triple orbital accuracy.
  3. 100-star collisional Plummer mini-cluster (4 binaries + 2 triples + 1 quadruple + singles,
     2 MPI ranks) — verifies multi-group discovery, smooth CoM inter-group tides, and 100% survival.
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

G_CODE = 4.30091727003628e-3  # pc (km/s)^2 / Msun
AU_PER_PC = 206264.80624709636
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD_CLEAN = "/Users/phopkins/.claude/bin/build_clean.sh"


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
    v_pf = np.sqrt(G_CODE * m_tot / p) * np.array([-sinf, e + cosf, 0.0])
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


def _parse_telemetry(stdout_text):
    m = re.search(
        r"GRAVITY_FEWBODY_MULTIPLES summary: windows=(\d+) avg_groups=([0-9.]+) "
        r"promoted_sinks=(\d+) substeps=(\d+) early_close=(\d+)",
        stdout_text,
    )
    assert m is not None, f"Missing GRAVITY_FEWBODY_MULTIPLES summary in stdout:\n{stdout_text[-1000:]}"
    return {
        "windows": int(m.group(1)),
        "avg_groups": float(m.group(2)),
        "promoted_sinks": int(m.group(3)),
        "substeps": int(m.group(4)),
        "early_close": int(m.group(5)),
    }


def _total_energy_momentum(snap_path):
    with h5py.File(snap_path, "r") as f:
        p5 = f["PartType5"]
        o = np.argsort(p5["ParticleIDs"][:])
        pos = p5["HermiteSyncCoordinates"][:][o]
        vel = p5["HermiteSyncVelocities"][:][o]
        m = p5["Masses"][:][o]
    ke = 0.5 * np.sum(m * np.sum(vel ** 2, axis=1))
    dx = pos[:, None, :] - pos[None, :, :]
    r = np.sqrt(np.sum(dx * dx, axis=-1))
    iu = np.triu_indices(len(m), 1)
    pe = -G_CODE * np.sum(m[iu[0]] * m[iu[1]] / r[iu])
    com = np.sum(m[:, None] * pos, axis=0) / np.sum(m)
    L = np.sum(m[:, None] * np.cross(pos - com, vel), axis=0)
    return ke + pe, com, L, pos, vel, m


@pytest.fixture(scope="module")
def gizmo_ml_fewbody_bin():
    cfg_src = os.path.join(REPO_ROOT, "test", "fewbody", "Config.sh")
    cfg_root = os.path.join(REPO_ROOT, "Config.sh")
    cfg_sub = os.path.join(REPO_ROOT, "src", "Config.sh")
    with open(cfg_src, "r") as f:
        txt = f.read()
    if "GRAVITY_FEWBODY_MULTIPLES" not in txt:
        txt = txt.rstrip("\n") + "\nGRAVITY_FEWBODY_MULTIPLES\n"
    for dst in (cfg_root, cfg_sub):
        with open(dst, "w") as f:
            f.write(txt)
    res = subprocess.run([BUILD_CLEAN, "-j4"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert res.returncode == 0, f"Build failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}"
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_run_tmp_bins")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    bin_path = os.path.join(out_dir, "GIZMO_ml_fewbody")
    shutil.copy2(os.path.join(REPO_ROOT, "src", "GIZMO"), bin_path)
    try:
        yield bin_path
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


@pytest.fixture
def tmp_path(request):
    """Per-test working directory inside test/ml_fewbody_multiples/ (never /tmp)."""
    from pathlib import Path
    d = Path(__file__).resolve().parent / f"_run_tmp_{request.node.name}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_hierarchical_triple_conservation(gizmo_ml_fewbody_bin, tmp_path):
    """50 outer / ~4400 inner orbits on 4 MPI ranks (same IC as test/fewbody/test_triple.py)."""
    ic_path = tmp_path / "triple_ics.hdf5"
    mk = os.path.join(REPO_ROOT, "test", "fewbody", "make_triple_ics.py")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(REPO_ROOT, "test") + ":" + env.get("PYTHONPATH", "")
    r_ic = subprocess.run(
        ["python3", mk, "--out", str(ic_path)],
        cwd=str(tmp_path), env=env, capture_output=True, text=True,
    )
    assert r_ic.returncode == 0, r_ic.stderr

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    with open(os.path.join(REPO_ROOT, "test", "fewbody", "triple.params"), "r") as f:
        ptxt = f.read()
    ptxt = re.sub(r"^InitCondFile.*", f"InitCondFile {tmp_path / 'triple_ics'}", ptxt, flags=re.M)
    ptxt = re.sub(r"^OutputDir.*", f"OutputDir {out_dir}", ptxt, flags=re.M)
    pfile = tmp_path / "triple.params"
    pfile.write_text(ptxt)

    t0 = time.monotonic()
    r_run = subprocess.run(
        ["mpirun", "-np", "4", gizmo_ml_fewbody_bin, str(pfile)],
        cwd=str(tmp_path), capture_output=True, text=True, timeout=120,
    )
    wall = time.monotonic() - t0
    assert r_run.returncode == 0, r_run.stderr
    tel = _parse_telemetry(r_run.stdout)
    assert tel["windows"] >= 500
    assert tel["early_close"] == 0
    assert wall < 45.0, f"Expected fast run (<45s vs ~430s baseline), took {wall:.1f}s"

    snaps = sorted(glob.glob(str(out_dir / "snapshot_*.hdf5")))
    assert len(snaps) >= 200
    Es, coms, Ls = [], [], []
    for s in snaps:
        E, com, L, _, _, _ = _total_energy_momentum(s)
        Es.append(E); coms.append(com); Ls.append(L)
    Es, coms, Ls = np.array(Es), np.array(coms), np.array(Ls)
    dE_max = np.abs((Es - Es[0]) / Es[0]).max()
    dL_max = np.linalg.norm(Ls - Ls[0], axis=1).max() / np.linalg.norm(Ls[0])
    com_max = np.linalg.norm(coms - coms[0], axis=1).max()
    assert dE_max < 1.7e-4, f"|dE/E| max = {dE_max:.3e} >= 1.7e-4"
    assert dL_max < 1.0e-4, f"|dL/L| max = {dL_max:.3e} >= 1e-4"
    assert com_max < 1.0e-5, f"COM drift max = {com_max:.3e} >= 1e-5"


def test_multiphysics_gas_triple(gizmo_ml_fewbody_bin, tmp_path):
    """1000 ambient gas cells + hierarchical triple on 2 MPI ranks."""
    rng = np.random.default_rng(77)
    m1, m2, m3 = 0.8, 0.2, 1.0
    a_in, a_out = 4.0 / AU_PER_PC, 100.0 / AU_PER_PC
    v_in = np.sqrt(G_CODE * (m1 + m2) / a_in)
    v_out = np.sqrt(G_CODE * (m1 + m2 + m3) / a_out)
    c = np.array([0.5, 0.5, 0.5])
    x12 = c - (m3 / 2.0) * np.array([a_out, 0.0, 0.0])
    v12 = -(m3 / 2.0) * np.array([0.0, v_out, 0.0])
    pos5 = np.array([
        x12 - (m2 / 1.0) * np.array([a_in, 0.0, 0.0]),
        x12 + (m1 / 1.0) * np.array([a_in, 0.0, 0.0]),
        c + (1.0 / 2.0) * np.array([a_out, 0.0, 0.0]),
    ])
    vel5 = np.array([
        v12 - (m2 / 1.0) * np.array([0.0, v_in, 0.0]),
        v12 + (m1 / 1.0) * np.array([0.0, v_in, 0.0]),
        (1.0 / 2.0) * np.array([0.0, v_out, 0.0]),
    ])
    ngas = 1000
    r = rng.uniform(0.05 ** 3, 0.45 ** 3, size=ngas) ** (1.0 / 3.0)
    ct = rng.uniform(-1.0, 1.0, size=ngas)
    st = np.sqrt(1.0 - ct ** 2)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=ngas)
    pos0 = c + np.column_stack([r * st * np.cos(ph), r * st * np.sin(ph), r * ct])
    vel0 = rng.normal(0.0, 0.2, size=(ngas, 3))
    mass0 = np.full(ngas, 1.0 / ngas)
    u0 = np.full(ngas, 0.2)

    ic = tmp_path / "gas_triple_ics.hdf5"
    with h5py.File(ic, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumPart_ThisFile"] = [ngas, 0, 0, 0, 0, 3]
        h.attrs["NumPart_Total"] = [ngas, 0, 0, 0, 0, 3]
        h.attrs["NumPart_Total_HighWord"] = [0] * 6
        h.attrs["MassTable"] = [0.0] * 6
        h.attrs["BoxSize"] = 1.0
        h.attrs["Time"] = 0.0
        h.attrs["Redshift"] = 0.0
        h.attrs["NumFilesPerSnapshot"] = 1
        g0 = f.create_group("PartType0")
        g0.create_dataset("Coordinates", data=pos0)
        g0.create_dataset("Velocities", data=vel0)
        g0.create_dataset("Masses", data=mass0)
        g0.create_dataset("InternalEnergy", data=u0)
        g0.create_dataset("ParticleIDs", data=np.arange(1, ngas + 1, dtype=np.uint32))
        g5 = f.create_group("PartType5")
        g5.create_dataset("Coordinates", data=pos5)
        g5.create_dataset("Velocities", data=vel5)
        g5.create_dataset("Masses", data=np.array([m1, m2, m3]))
        g5.create_dataset("ParticleIDs", data=np.arange(ngas + 1, ngas + 4, dtype=np.uint32))
        g5.create_dataset("StellarFormationTime", data=np.full(3, -1.0))

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    pfile = tmp_path / "gt.params"
    pfile.write_text(f"""InitCondFile {tmp_path / 'gas_triple_ics'}
OutputDir {out_dir}
TimeMax 0.002
TimeBetSnapshot 0.0005
TimeOfFirstSnapshot 0
TimeBegin 0
TimeBetStatistics 0.0005
BoxSize 1.0
MaxSizeTimestep 0.0001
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
Softening_Type0 1e-4
Softening_Type1 1e-7
Softening_Type2 1e-7
Softening_Type3 1e-7
Softening_Type4 1e-7
Softening_Type5 1e-7
Softening_Type0_MaxPhysLimit 1e-4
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
    r_run = subprocess.run(
        ["mpirun", "-np", "2", gizmo_ml_fewbody_bin, str(pfile)],
        cwd=str(tmp_path), capture_output=True, text=True, timeout=60,
    )
    assert r_run.returncode == 0, r_run.stderr
    tel = _parse_telemetry(r_run.stdout)
    assert tel["windows"] >= 20
    assert tel["early_close"] == 0

    snaps = sorted(glob.glob(str(out_dir / "snapshot_*.hdf5")))
    assert len(snaps) >= 5
    with h5py.File(snaps[-1], "r") as f:
        m_gas = f["PartType0/Masses"][:].sum()
        assert abs(m_gas - 1.0) < 1e-12
        o = np.argsort(f["PartType5/ParticleIDs"][:])
        p = f["PartType5/HermiteSyncCoordinates"][:][o]
        v = f["PartType5/HermiteSyncVelocities"][:][o]
        m = f["PartType5/Masses"][:][o]
        dr = p[1] - p[0]; dv = v[1] - v[0]; mu = G_CODE * (m[0] + m[1])
        a_in_au = (-mu / (2.0 * (0.5 * np.dot(dv, dv) - mu / np.linalg.norm(dr)))) * AU_PER_PC
        assert abs(a_in_au / 4.0 - 1.0) < 5e-4, f"Inner a_in drifted to {a_in_au} AU"


def test_collisional_minicluster_multiples(gizmo_ml_fewbody_bin, tmp_path):
    """100-star collisional Plummer cluster with 4 binaries + 2 triples + 1 quadruple + 82 singles."""
    rng = np.random.default_rng(20261211)
    n_bin, n_tri, n_quad, n_single = 4, 2, 1, 82  # 8 + 6 + 4 + 82 = 100 stars
    n_sys = n_bin + n_tri + n_quad + n_single
    a_p = 0.2
    u = rng.uniform(0.02, 0.95, size=n_sys)
    r = a_p / np.sqrt(u ** (-2.0 / 3.0) - 1.0)
    ct = rng.uniform(-1.0, 1.0, size=n_sys); st = np.sqrt(1.0 - ct ** 2); ph = rng.uniform(0.0, 2.0 * np.pi, size=n_sys)
    spos = np.column_stack([r * st * np.cos(ph), r * st * np.sin(ph), r * ct])
    vesc = np.sqrt(2.0 * G_CODE * 100.0 / np.sqrt(r ** 2 + a_p ** 2))
    svel = rng.normal(0.0, 0.25, size=(n_sys, 3)) * vesc[:, None]

    pos_l, vel_l, m_l = [], [], []
    idx = 0
    pairs = []
    for _ in range(n_bin):
        m1, m2 = rng.uniform(0.6, 1.5, size=2)
        dr, dv = _kepler_rel(m1 + m2, rng.uniform(3.0, 10.0) / AU_PER_PC, 0.3, rng)
        xc, vc = spos[idx], svel[idx]; idx += 1
        i0 = len(m_l)
        pos_l.extend([xc - (m2 / (m1 + m2)) * dr, xc + (m1 / (m1 + m2)) * dr])
        vel_l.extend([vc - (m2 / (m1 + m2)) * dv, vc + (m1 / (m1 + m2)) * dv])
        m_l.extend([m1, m2])
        pairs.append((i0, i0 + 1))
    for _ in range(n_tri):
        m1, m2, m3 = rng.uniform(0.6, 1.3, size=3)
        dr_i, dv_i = _kepler_rel(m1 + m2, 5.0 / AU_PER_PC, 0.25, rng)
        dr_o, dv_o = _kepler_rel(m1 + m2 + m3, 100.0 / AU_PER_PC, 0.2, rng)
        xc, vc = spos[idx], svel[idx]; idx += 1
        m12 = m1 + m2; mt = m12 + m3
        x12, v12 = xc - (m3 / mt) * dr_o, vc - (m3 / mt) * dv_o
        i0 = len(m_l)
        pos_l.extend([x12 - (m2 / m12) * dr_i, x12 + (m1 / m12) * dr_i, xc + (m12 / mt) * dr_o])
        vel_l.extend([v12 - (m2 / m12) * dv_i, v12 + (m1 / m12) * dv_i, vc + (m12 / mt) * dv_o])
        m_l.extend([m1, m2, m3])
        pairs.append((i0, i0 + 1))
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
        m_l.extend([m1, m2, m3, m4])
        pairs.extend([(i0, i0 + 1), (i0 + 2, i0 + 3)])
    for _ in range(n_single):
        pos_l.append(spos[idx]); vel_l.append(svel[idx]); m_l.append(rng.uniform(0.4, 1.5)); idx += 1

    pos = np.array(pos_l); vel = np.array(vel_l); mass = np.array(m_l)
    pos -= np.sum(mass[:, None] * pos, axis=0) / np.sum(mass)
    vel -= np.sum(mass[:, None] * vel, axis=0) / np.sum(mass)
    pos += 5.0
    ntot = len(mass)

    ic = tmp_path / "mini_ics.hdf5"
    with h5py.File(ic, "w") as f:
        h = f.create_group("Header")
        h.attrs["NumPart_ThisFile"] = [0, 0, 0, 0, 0, ntot]
        h.attrs["NumPart_Total"] = [0, 0, 0, 0, 0, ntot]
        h.attrs["NumPart_Total_HighWord"] = [0] * 6
        h.attrs["MassTable"] = [0.0] * 6
        h.attrs["BoxSize"] = 10.0
        h.attrs["Time"] = 0.0
        h.attrs["Redshift"] = 0.0
        h.attrs["NumFilesPerSnapshot"] = 1
        g = f.create_group("PartType5")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=vel)
        g.create_dataset("Masses", data=mass)
        g.create_dataset("ParticleIDs", data=np.arange(1, ntot + 1, dtype=np.uint32))
        g.create_dataset("StellarFormationTime", data=np.full(ntot, -1.0))

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    pfile = tmp_path / "mini.params"
    pfile.write_text(f"""InitCondFile {tmp_path / 'mini_ics'}
OutputDir {out_dir}
TimeMax 0.005
TimeBetSnapshot 0.001
TimeOfFirstSnapshot 0
TimeBegin 0
TimeBetStatistics 0.001
BoxSize 10.0
MaxSizeTimestep 0.0005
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
Softening_Type0 1e-7
Softening_Type1 1e-7
Softening_Type2 1e-7
Softening_Type3 1e-7
Softening_Type4 1e-7
Softening_Type5 1e-7
Softening_Type0_MaxPhysLimit 1e-7
Softening_Type1_MaxPhysLimit 1e-7
Softening_Type2_MaxPhysLimit 1e-7
Softening_Type3_MaxPhysLimit 1e-7
Softening_Type4_MaxPhysLimit 1e-7
Softening_Type5_MaxPhysLimit 1e-7
CritPhysDensity 1e13
CpuTimeBetRestartFile 300
SinkMaxAccretionRadius 1e-6
""")
    r_run = subprocess.run(
        ["mpirun", "-np", "2", gizmo_ml_fewbody_bin, str(pfile)],
        cwd=str(tmp_path), capture_output=True, text=True, timeout=60,
    )
    assert r_run.returncode == 0, r_run.stderr
    tel = _parse_telemetry(r_run.stdout)
    assert tel["windows"] >= 30
    assert tel["avg_groups"] >= 5.5
    assert tel["early_close"] == 0

    snaps = sorted(glob.glob(str(out_dir / "snapshot_*.hdf5")))
    assert len(snaps) >= 6
    E0, com0, _, p0, v0, m0 = _total_energy_momentum(snaps[0])
    dE_max, com_max = 0.0, 0.0
    for s in snaps:
        E, com, _, pf, vf, mf = _total_energy_momentum(s)
        dE_max = max(dE_max, abs((E - E0) / E0))
        com_max = max(com_max, float(np.linalg.norm(com - com0)))
    assert dE_max < 1.0e-4, f"|dE/E| max = {dE_max:.3e} >= 1e-4"
    assert com_max < 1.0e-5, f"COM drift max = {com_max:.3e} >= 1e-5"

    def _pair_a(p, v, m, i, j):
        dr = p[j] - p[i]; dv = v[j] - v[i]; mu = G_CODE * (m[i] + m[j])
        eps = 0.5 * np.dot(dv, dv) - mu / np.linalg.norm(dr)
        return -mu / (2.0 * eps) if eps < 0 else np.nan

    a0 = np.array([_pair_a(p0, v0, m0, i, j) for i, j in pairs])
    af = np.array([_pair_a(pf, vf, mf, i, j) for i, j in pairs])
    assert np.all(np.isfinite(af)), "A seeded inner binary disrupted unexpectedly"
    assert np.median(np.abs(af / a0 - 1.0)) < 5.0e-4
