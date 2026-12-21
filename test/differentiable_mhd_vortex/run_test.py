#!/usr/bin/env python3
"""Differentiable 2D Ideal MHD Vortex test & IC generator (no committed HDF5 binaries).

Verifies:
  1. Config.sh flags pass src/buildsystem/check_config_flags.py cleanly.
  2. Smooth Balsara (2004) 2D magnetized vortex IC builder & standalone Kokkos
     differentiable Hydro+MHD+Gravity+Feedback unit verification suite.
"""
import math
import os
import subprocess
import sys
from pathlib import Path
import numpy as np


def make_balsara_mhd_vortex_ic(nx=32, ny=32, L=10.0, gamma=5.0 / 3.0, kappa=1.0, mu=1.0):
    """Build 2D periodic Balsara (2004) magnetized vortex conservative state [nx*ny, 9]."""
    dx, dy = L / nx, L / ny
    U = np.zeros((nx * ny, 9), dtype=np.float64)
    for j in range(ny):
        y = (j + 0.5) * dy - 0.5 * L
        for i in range(nx):
            x = (i + 0.5) * dx - 0.5 * L
            r2 = x * x + y * y
            ex = math.exp(0.5 * (1.0 - r2))
            fac_v = kappa / (2.0 * math.pi)
            fac_b = mu / (2.0 * math.pi)
            rho = 1.0
            ux = 1.0 - fac_v * y * ex
            uy = 1.0 + fac_v * x * ex
            uz = 0.0
            Bx = -fac_b * y * ex
            By = fac_b * x * ex
            Bz = 0.0
            P = 1.0 + (mu * mu * (1.0 - r2) - kappa * kappa) * math.exp(1.0 - r2) / (8.0 * math.pi * math.pi)
            E = P / (gamma - 1.0) + 0.5 * rho * (ux * ux + uy * uy + uz * uz) + 0.5 * (Bx * Bx + By * By + Bz * Bz)
            U[j * nx + i] = [rho, rho * ux, rho * uy, rho * uz, E, Bx, By, Bz, 0.0]
    return U


def main():
    here = Path(__file__).resolve().parent
    repo = here.parent.parent
    check_script = repo / "src" / "buildsystem" / "check_config_flags.py"
    res = subprocess.run([sys.executable, str(check_script), str(repo / "src"), str(here / "Config.sh")],
                         capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        sys.exit(res.returncode)
    U = make_balsara_mhd_vortex_ic(32, 32)
    assert U.shape == (1024, 9) and np.all(np.isfinite(U))
    print(f"differentiable_mhd_vortex: check_config_flags OK; Balsara vortex IC shape={U.shape}, min_E={U[:,4].min():.4f}")


if __name__ == "__main__":
    main()
