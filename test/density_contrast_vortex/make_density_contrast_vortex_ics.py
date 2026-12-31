#!/usr/bin/env python3
"""Generate self-contained 2D periodic equilibrated-glass ICs for the
density-contrast low-Mach vortex test (tg2dr).

Initial condition on [0, 1)^2, periodic, gamma = 1.4, v0 = 0.05 (Mach ~ 0.05):
    rho(x, y) = 1 + 0.7 * sin(2*pi*x) * sin(2*pi*y)    in [0.3, 1.7]
    vx(x, y)  =  v0 * sin(2*pi*x) * cos(2*pi*y)
    vy(x, y)  = -v0 * cos(2*pi*x) * sin(2*pi*y)
    P(x, y)   = 1/gamma + 0.25 * v0^2 * (cos(4*pi*x) + cos(4*pi*y))

The smooth density (entropy) contrast varies c_s by a factor of ~2.4 at
nearly uniform pressure, naturally splitting equal-volume glass cells across
3 discrete timestep bins (dt, 2*dt, 4*dt) with no forced timestep split.
"""

from pathlib import Path
import h5py
import numpy as np
from scipy.spatial import Voronoi, cKDTree

GAMMA = 1.4
V0 = 0.05
DRHO = 0.7


def vortex_fields(x, y, v0=V0, gamma=GAMMA, drho=DRHO):
    """Return (rho, vx, vy, P) at 2D coordinates (x, y) in [0, 1)^2."""
    tp = 2.0 * np.pi
    rho = 1.0 + drho * np.sin(tp * x) * np.sin(tp * y)
    vx = v0 * np.sin(tp * x) * np.cos(tp * y)
    vy = -v0 * np.cos(tp * x) * np.sin(tp * y)
    P = 1.0 / gamma + 0.25 * v0**2 * (np.cos(2.0 * tp * x) + np.cos(2.0 * tp * y))
    return rho, vx, vy, P


def _periodic_lloyd_glass_2d(nx, n_iter=20, seed=2026):
    """Build a deterministic amorphous 2D periodic glass via Lloyd relaxation."""
    rng = np.random.default_rng(seed)
    dx = 1.0 / nx
    g = (np.arange(nx) + 0.5) * dx
    X, Y = np.meshgrid(g, g, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel()])
    pts = (pts + rng.uniform(-0.45 * dx, 0.45 * dx, size=pts.shape)) % 1.0

    # Periodic tiling pad width (3 cell widths is plenty for 2D Voronoi)
    pad = max(4.0 * dx, 0.08)
    shifts = [(sx, sy) for sx in (-1, 0, 1) for sy in (-1, 0, 1) if (sx, sy) != (0, 0)]

    for _ in range(n_iter):
        extra = []
        for sx, sy in shifts:
            sel = np.ones(len(pts), dtype=bool)
            if sx == -1:
                sel &= pts[:, 0] > 1.0 - pad
            elif sx == 1:
                sel &= pts[:, 0] < pad
            if sy == -1:
                sel &= pts[:, 1] > 1.0 - pad
            elif sy == 1:
                sel &= pts[:, 1] < pad
            if np.any(sel):
                extra.append(pts[sel] + np.array([sx, sy], dtype=float))
        all_pts = np.vstack([pts] + extra)
        vor = Voronoi(all_pts)
        new_pts = pts.copy()
        for i in range(len(pts)):
            reg = vor.regions[vor.point_region[i]]
            if not reg or -1 in reg:
                continue
            v = vor.vertices[reg]
            # Polygon centroid via shoelace formula
            x0, y0 = v[:, 0], v[:, 1]
            x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
            cross = x0 * y1 - x1 * y0
            area2 = np.sum(cross)
            if abs(area2) > 1e-16:
                cx = np.sum((x0 + x1) * cross) / (3.0 * area2)
                cy = np.sum((y0 + y1) * cross) / (3.0 * area2)
                new_pts[i, 0] = cx % 1.0
                new_pts[i, 1] = cy % 1.0
        pts = new_pts
    return pts


def _cubic_spline_2d_volumes(pts, ngb=24):
    """Compute 2D cubic-spline kernel cell volumes V_i = 1 / n_i matching GIZMO's t=0 density."""
    n = len(pts)
    tree = cKDTree(pts, boxsize=1.0)
    # Initial guess for support radius H from mean density
    h = np.full(n, np.sqrt(ngb / (np.pi * n)))
    k_query = min(n, max(int(2.4 * ngb), ngb + 32))
    dists, _ = tree.query(pts, k=k_query)

    norm = 40.0 / (7.0 * np.pi)
    for _ in range(12):
        q = dists / h[:, None]
        w = np.zeros_like(q)
        m1 = q < 0.5
        m2 = (q >= 0.5) & (q < 1.0)
        q1 = q[m1]
        q2 = q[m2]
        w[m1] = 1.0 - 6.0 * q1**2 + 6.0 * q1**3
        w[m2] = 2.0 * (1.0 - q2) ** 3
        n_i = (norm / (h**2)) * np.sum(w, axis=1)
        # Update h so pi * h^2 * n_i = ngb (damped fixed-point step)
        ngb_cur = np.pi * (h**2) * n_i
        h *= (ngb / ngb_cur) ** 0.35

    q = dists / h[:, None]
    w = np.zeros_like(q)
    m1 = q < 0.5
    m2 = (q >= 0.5) & (q < 1.0)
    w[m1] = 1.0 - 6.0 * q[m1] ** 2 + 6.0 * q[m1] ** 3
    w[m2] = 2.0 * (1.0 - q[m2]) ** 3
    n_i = (norm / (h**2)) * np.sum(w, axis=1)
    vol = 1.0 / n_i
    vol *= 1.0 / np.sum(vol)
    return vol


def make_density_contrast_vortex_ics(filename, nx=64, ngb=24, seed=2026):
    """Create the double-precision HDF5 IC file for the 2D density-contrast vortex."""
    pts2d = _periodic_lloyd_glass_2d(nx, n_iter=20, seed=seed)
    vol = _cubic_spline_2d_volumes(pts2d, ngb=ngb)

    n = len(pts2d)
    pos = np.zeros((n, 3), dtype=np.float64)
    pos[:, :2] = pts2d

    rho, vx, vy, P = vortex_fields(pts2d[:, 0], pts2d[:, 1])
    vel = np.column_stack([vx, vy, np.zeros(n, dtype=np.float64)])
    mass = rho * vol
    u = P / ((GAMMA - 1.0) * rho)

    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(filename, "w") as h:
        hdr = h.create_group("Header")
        hdr.attrs["NumPart_ThisFile"] = np.array([n, 0, 0, 0, 0, 0], dtype=np.int32)
        hdr.attrs["NumPart_Total"] = np.array([n, 0, 0, 0, 0, 0], dtype=np.uint32)
        hdr.attrs["NumPart_Total_HighWord"] = np.zeros(6, dtype=np.uint32)
        hdr.attrs["MassTable"] = np.zeros(6, dtype=np.float64)
        hdr.attrs["Time"] = 0.0
        hdr.attrs["Redshift"] = 0.0
        hdr.attrs["BoxSize"] = 1.0
        hdr.attrs["NumFilesPerSnapshot"] = 1
        hdr.attrs["Omega0"] = 0.0
        hdr.attrs["OmegaLambda"] = 0.0
        hdr.attrs["HubbleParam"] = 1.0
        hdr.attrs["Flag_DoublePrecision"] = 1

        g = h.create_group("PartType0")
        g.create_dataset("Coordinates", data=pos)
        g.create_dataset("Velocities", data=vel)
        g.create_dataset("ParticleIDs", data=np.arange(1, n + 1, dtype=np.uint64))
        g.create_dataset("Masses", data=mass)
        g.create_dataset("InternalEnergy", data=u)


if __name__ == "__main__":
    out = Path(__file__).parent / "density_contrast_vortex_ics.hdf5"
    make_density_contrast_vortex_ics(out)
    print(f"wrote {out}")
