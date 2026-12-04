"""Shared machinery for the RT_LTE_GREY tests: one binary per flag set (built once per session), one directory per run.

Environment: RT_LTE_OUT_ROOT puts the run directories elsewhere (default test/rt_lte/runs); RT_LTE_RANKS sets the MPI ranks
(default: cpu_count()). Runs are pure MPI. RT_LTE_KEEP=1 keeps the snapshots of passing runs (default: only the last
snapshot and the text outputs are kept). RT_LTE_REUSE_BINARIES=1 reuses test/rt_lte/bin binaries from an earlier session."""

import glob
import hashlib
import os
import shutil
from os import chdir, cpu_count, environ, getcwd
from pathlib import Path

import h5py
import numpy as np

from gizmo.test import build_gizmo_for_test, run_test

TEST_NAME = "rt_lte"
TEST_DIR = Path(__file__).resolve().parent
REPO = TEST_DIR.parent.parent
OUT_ROOT = Path(environ.get("RT_LTE_OUT_ROOT", TEST_DIR / "runs"))
GLASS_DIR = Path(environ.get("RT_LTE_GLASS_DIR", TEST_DIR))
SCHEMES = {"legacy": ()}  # extra config flags per M1 scheme; every test runs once per entry

_binaries = {}


def ranks():
    return int(environ.get("RT_LTE_RANKS", max(1, cpu_count())))


def binary(flags):
    """build (once per session) and return the path of the binary for test/rt_lte/Config.sh + flags"""
    flags = tuple(flags)
    if flags in _binaries and Path(_binaries[flags]).is_file():
        return _binaries[flags]
    tag = hashlib.md5(" ".join(flags).encode()).hexdigest()[:10]
    exe = TEST_DIR / "bin" / f"GIZMO_{tag}"
    if environ.get("RT_LTE_REUSE_BINARIES") and exe.is_file():  # development only: a binary from an earlier session
        _binaries[flags] = str(exe)
        return _binaries[flags]
    exe.parent.mkdir(exist_ok=True)
    cwd = getcwd()
    try:
        chdir(REPO)
        build_gizmo_for_test(TEST_NAME, 0, flags)
    finally:
        chdir(cwd)
    shutil.move(str(TEST_DIR / "GIZMO"), exe)
    with open(str(exe) + ".flags", "w") as f:
        f.write("\n".join(flags) + "\n")
    _binaries[flags] = str(exe)
    return _binaries[flags]


def write_params(path, overrides):
    """rt_lte.params with the given values replaced (or appended)"""
    lines, seen = [], set()
    for line in open(TEST_DIR / "rt_lte.params"):
        key = line.split()[0] if line.strip() and not line.lstrip().startswith("%") else None
        if key in overrides:
            lines.append(f"{key}  {overrides[key]}\n")
            seen.add(key)
        else:
            lines.append(line)
    lines += [f"{k}  {v}\n" for k, v in overrides.items() if k not in seen]
    open(path, "w").writelines(lines)


def run(name, flags, make_ics, overrides, output_times=None, n_ranks=None, timeout=None):
    """run in OUT_ROOT/name: make_ics(path) writes the ICs; output_times, if given, is the output list. Returns the run's
    output directory"""
    d = OUT_ROOT / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    exe = binary(flags)
    os.symlink(exe, d / "GIZMO")
    make_ics(str(d / "ics.hdf5"))
    ov = {"InitCondFile": "ics", "OutputDir": "output"}
    if output_times is not None:
        np.savetxt(d / "output_times.txt", np.asarray(output_times, float))
        ov.update({"OutputListOn": "1", "OutputListFilename": "output_times.txt"})
    ov.update({k: str(v) for k, v in overrides.items()})
    write_params(d / f"{TEST_NAME}.params", ov)
    cwd = getcwd()
    try:
        chdir(d)
        run_test(TEST_NAME, n_ranks or ranks(), 0, timeout=timeout)
    finally:
        chdir(cwd)
    return d / "output"


def snapshots(out):
    return sorted(glob.glob(f"{out}/snapshot_*.hdf5"))


def read_gas(fn, fields=("Coordinates", "Masses", "Density", "InternalEnergy", "PhotonEnergy", "Velocities")):
    with h5py.File(fn, "r") as f:
        g = f["PartType0"]
        d = {k: g[k][:].astype(np.float64) for k in fields if k in g}
        d["time"] = f["Header"].attrs["Time"]
        d["ids"] = g["ParticleIDs"][:]
    if "PhotonEnergy" in d:
        d["PhotonEnergy"] = d["PhotonEnergy"].reshape(len(d["Masses"]))
    o = np.argsort(d["ids"])
    return {k: (v[o] if isinstance(v, np.ndarray) and len(v) == len(o) else v) for k, v in d.items()}


def ledger(out):
    """rows of rt_lte_ledger.txt: time, E_thermal, E_kinetic, E_band, E_thermal + E_kinetic + (c/c_r) E_band"""
    return np.loadtxt(f"{out}/rt_lte_ledger.txt", ndmin=2)


def prune(out, keep_last=True):
    """remove the snapshots of a finished run (the last one is kept) unless RT_LTE_KEEP is set"""
    if environ.get("RT_LTE_KEEP"):
        return
    s = snapshots(out)
    for fn in (s[:-1] if keep_last else s):
        os.remove(fn)
    shutil.rmtree(f"{out}/restartfiles", ignore_errors=True)
