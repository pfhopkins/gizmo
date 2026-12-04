"""Exact solution and diagnostics for a point source in a uniform pure absorber (rt_grey_source).

Units: pc, Msun, km/s (time unit pc/(km/s) = 0.978 Myr). Code conventions under a reduced speed of light c_r:
  - the source injects (c_r/c) L dt per step, transport runs at c_r, so the stored energy density E/V is the physical one:
        e(r, t) = L(t - r/c_r) exp(-k r) / (4 pi r^2 c)        for r < c_r t, k = kappa rho
  - the stored flux density is c_r/c times the physical flux, so |F| = c_r e (radial) in free streaming;
  - the force per unit mass kappa F / c_r is physical: kappa L exp(-k r) / (4 pi r^2 c);
  - absorbed power inside r (code): (c_r/c) L (1 - exp(-k r)); momentum given to the gas inside r: (L/c)(1 - exp(-k r)).
A periodic box adds the images of the source; every function here sums them (images within N_IMAGE boxes)."""

import h5py
import numpy as np

C_KMS = 2.99792458e5
LSUN_CGS = 3.826e33  # GIZMO's SOLAR_LUM_CGS
UNIT_LUM_CGS = 1.989e33 * 1e10 / (3.085678e18 / 1e5)  # Msun (km/s)^2 per (pc/(km/s))
UNIT_SURFDEN_CGS = 1.989e33 / 3.085678e18**2  # kappa [cm^2/g] x this = kappa in code units
GREY = 4  # grey band index in a STARFORGE + RT_GREY_ABSORBER_TEST build: ionizing, PE, NUV, OPT, grey, IR
N_IMAGE = 2


def lum_code(l_lsun):
    return l_lsun * LSUN_CGS / UNIT_LUM_CGS


def image_offsets(box, n):
    g = np.arange(-n, n + 1)
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) * box


def exact_field(x, src, box, L, k, c_r, t=np.inf, lum_of_t=None, n_image=None):
    """energy density e and flux density F (code variables) at points x [N,3], summed over source images.
    lum_of_t: callable L(t_emit) for a time-dependent source (L ignored then); t: time since the source switched on."""
    n_image = N_IMAGE if n_image is None else n_image
    e = np.zeros(len(x))
    F = np.zeros((len(x), 3))
    for src1 in np.atleast_2d(src):
        d0 = x - src1
        d0 -= box * np.round(d0 / box)  # the nearest copy of the source is the central one (n_image = 0)
        for off in image_offsets(box, n_image):
            d = d0 - off
            r = np.sqrt((d * d).sum(1))
            on = r < c_r * t
            lr = lum_of_t(t - r / c_r) if lum_of_t is not None else L
            ei = np.where(on, lr * np.exp(-k * r) / (4 * np.pi * np.maximum(r, 1e-30) ** 2 * C_KMS), 0.0)
            e += ei
            F += (c_r * ei / np.maximum(r, 1e-30))[:, None] * d
    return e, F


def read_snapshot(fn, band=GREY):
    with h5py.File(fn, "r") as f:
        g = f["PartType0"]
        out = {"t": float(f["Header"].attrs["Time"]), "box": float(f["Header"].attrs["BoxSize"])}
        out["x"] = g["Coordinates"][:].astype(np.float64)
        out["v"] = g["Velocities"][:].astype(np.float64)
        out["m"] = g["Masses"][:].astype(np.float64)
        out["rho"] = g["Density"][:].astype(np.float64)
        out["u"] = g["InternalEnergy"][:].astype(np.float64)
        out["id"] = g["ParticleIDs"][:]
        out["E"] = g["PhotonEnergy"][:, band].astype(np.float64)
        nb = g["PhotonEnergy"].shape[1]
        if "PhotonFluxDensity" in g:
            fl = g["PhotonFluxDensity"][:].astype(np.float64)
            out["F"] = np.stack([fl[:, nb * kk + band] for kk in range(3)], -1)
        if "RadiativeAcceleration" in g:
            out["a"] = g["RadiativeAcceleration"][:].astype(np.float64)
        s = f["PartType5"]
        out["src"] = s["Coordinates"][0].astype(np.float64)
        out["srcs"] = s["Coordinates"][:].astype(np.float64)
        out["vsrc"] = s["Velocities"][0].astype(np.float64)
    out["V"] = out["m"] / out["rho"]
    out["e"] = out["E"] / out["V"]
    d = out["x"] - out["src"]
    d -= out["box"] * np.round(d / out["box"])
    out["d"] = d
    out["r"] = np.sqrt((d * d).sum(1))
    out["dx"] = out["V"].mean() ** (1 / 3)
    return out


def shell_profile(s, edges, q):
    """volume-weighted mean of q in radial shells"""
    idx = np.digitize(s["r"], edges) - 1
    nb = len(edges) - 1
    w = np.bincount(idx[(idx >= 0) & (idx < nb)], weights=s["V"][(idx >= 0) & (idx < nb)], minlength=nb)
    qq = np.bincount(idx[(idx >= 0) & (idx < nb)], weights=(s["V"] * q)[(idx >= 0) & (idx < nb)], minlength=nb)
    return qq / np.maximum(w, 1e-300)


def profile_errors(s, L, k, c_r, r_min, r_max, t_on=np.inf, lum_of_t=None, n_edges=9):
    """errors of the E and |F| profiles against the exact solution in shells between r_min and r_max:
    L1 norms of the shell means relative to the exact shell means, the shell-mean |F|/(c_r e), and the mass-free
    volume-weighted mean cosine between F and the radial direction"""
    e_ex, F_ex = exact_field(s["x"], s["src"], s["box"], L, k, c_r, t=t_on, lum_of_t=lum_of_t)
    edges = np.linspace(r_min, r_max, n_edges)
    sel = (s["r"] >= r_min) & (s["r"] < r_max)
    pe, pex = shell_profile(s, edges, s["e"]), shell_profile(s, edges, e_ex)
    out = {"edges": edges, "e": pe, "e_exact": pex, "L1_e": np.mean(np.abs(pe / pex - 1))}
    if "F" in s:
        Fr = (s["F"] * s["d"]).sum(1) / np.maximum(s["r"], 1e-30)
        Fr_ex = (F_ex * s["d"]).sum(1) / np.maximum(s["r"], 1e-30)
        Fm = np.sqrt((s["F"] ** 2).sum(1))
        pf, pfx = shell_profile(s, edges, Fr), shell_profile(s, edges, Fr_ex)
        out.update(Fr=pf, Fr_exact=pfx, L1_F=np.mean(np.abs(pf / pfx - 1)))
        out["f_ratio"] = shell_profile(s, edges, Fm / np.maximum(c_r * s["e"], 1e-300))
        cosv = Fr / np.maximum(Fm, 1e-300)
        out["cos_mean"] = np.sum((s["V"] * cosv)[sel]) / np.sum(s["V"][sel])
    out["e_rel_cells"] = s["e"][sel] / e_ex[sel] - 1
    return out


def absorbed_inside(s, k, c_r, radii):
    """absorption rate inside each radius, code units (c_r k e V summed), as the transport sees it for x per step << 1"""
    return np.array([np.sum((c_r * k * s["E"])[s["r"] < R]) for R in radii])


def exact_absorbed_inside(L, k, c_r, radii, s=None):
    """(c_r/c) L (1 - exp(-k R)) for the central source, plus the image sources' share absorbed by the cells inside R"""
    a = (c_r / C_KMS) * L * (1 - np.exp(-k * np.asarray(radii)))
    if s is not None:
        e_img = exact_field(s["x"], s["src"], s["box"], L, k, c_r)[0] - exact_field(s["x"], s["src"], s["box"], L, k, c_r, n_image=0)[0]
        a = a + np.array([np.sum((c_r * k * e_img * s["V"])[s["r"] < R]) for R in radii])
    return a


def radial_momentum(s, radii, vboost=None):
    """sum of m v.r_hat inside each radius (gas only), velocities relative to vboost"""
    v = s["v"] - (0 if vboost is None else np.asarray(vboost))
    pr = s["m"] * (v * s["d"]).sum(1) / np.maximum(s["r"], 1e-30)
    return np.array([np.sum(pr[s["r"] < R]) for R in radii])


def radial_force(s, radii):
    """sum of m a.r_hat inside each radius from RadiativeAcceleration (all bands; only the grey band has a source)"""
    fr = s["m"] * (s["a"] * s["d"]).sum(1) / np.maximum(s["r"], 1e-30)
    return np.array([np.sum(fr[s["r"] < R]) for R in radii])


def exact_momentum_rate(L, k, radii, s=None, c_r=None):
    """(L/c)(1 - exp(-k R)) for the central source, plus the (inward) momentum the image sources' light gives the cells
    inside R (a = k F_exact / (c_r rho) per unit mass)"""
    p = (L / C_KMS) * (1 - np.exp(-k * np.asarray(radii)))
    if s is not None:
        F_all = exact_field(s["x"], s["src"], s["box"], L, k, c_r)[1]
        F_c = exact_field(s["x"], s["src"], s["box"], L, k, c_r, n_image=0)[1]
        a = k * (F_all - F_c) / (c_r * s["rho"])[:, None]
        fr = s["m"] * (a * s["d"]).sum(1) / np.maximum(s["r"], 1e-30)
        p = p + np.array([np.sum(fr[s["r"] < R]) for R in radii])
    return p


def multipoles(s, L, k, c_r, r_min, r_max):
    """dipole and quadrupole amplitudes of e / e_exact over the cells with r_min <= r < r_max (volume weighted):
    D = |3 <w n>| / <w>, Q = sqrt(Q:Q) with Q = (15/2) <w (n n - I/3)> / <w>, w = e/e_exact"""
    sel = (s["r"] >= r_min) & (s["r"] < r_max)
    e_ex = exact_field(s["x"][sel], s["src"], s["box"], L, k, c_r)[0]
    w = s["e"][sel] / e_ex * s["V"][sel]
    n = s["d"][sel] / s["r"][sel][:, None]
    D = 3 * np.abs((w[:, None] * n).sum(0)) / w.sum()
    Q = 7.5 * (w[:, None, None] * (n[:, :, None] * n[:, None, :] - np.eye(3) / 3)).sum(0) / w.sum()
    return np.sqrt((D ** 2).sum()), np.sqrt((Q * Q).sum()), D


def exact_face_outflow(L, k, c_r, box, src_offset=(0.0, 0.0, 0.0), n=400):
    """energy per time (code units) that the source's steady field carries out through the six faces of the box,
    (c_r/c) L x the attenuated fraction of the solid angle: sum over faces of the integral of c_r e (r_hat . n) dA"""
    g = (np.arange(n) + 0.5) / n * box - box / 2
    yy, zz = np.meshgrid(g, g, indexing="ij")
    dA = (box / n) ** 2
    tot = 0.0
    o = np.asarray(src_offset)
    for ax in range(3):
        for sgn in (-1, 1):
            p = np.zeros((n * n, 3))
            p[:, ax] = sgn * box / 2
            oth = [a for a in range(3) if a != ax]
            p[:, oth[0]] = yy.ravel(); p[:, oth[1]] = zz.ravel()
            d = p - o
            r = np.sqrt((d * d).sum(1))
            e = L * np.exp(-k * r) / (4 * np.pi * r * r * C_KMS)
            tot += np.sum(c_r * e * sgn * d[:, ax] / r) * dA
    return tot


def pulse_response(snaps, L0, amp, period, k, c_r, edges, t_on=0.0):
    """for a source L0 (1 + amp sin(2 pi t / period)): fit e(t) = a (1 + A sin(w t - phi)) to the shell means of the
    code's e and of the exact (retarded) solution over the snapshots given (a whole number of periods); returns
    radii, A_code, A_exact, phi_code, phi_exact per shell"""
    w = 2 * np.pi / period
    lum = lambda te: np.where(te > 0, L0 * (1 + amp * np.sin(w * te)), 0.0)
    ts, ec, ex = [], [], []
    for fn in snaps:
        s = read_snapshot(fn)
        e_ex = exact_field(s["x"], s["src"], s["box"], L0, k, c_r, t=s["t"] - t_on, lum_of_t=lambda te: lum(te + t_on))[0]
        ts.append(s["t"]); ec.append(shell_profile(s, edges, s["e"])); ex.append(shell_profile(s, edges, e_ex))
    ts, ec, ex = np.array(ts), np.array(ec), np.array(ex)
    M = np.stack([np.ones_like(ts), np.sin(w * ts), np.cos(w * ts)], 1)
    out = []
    for y in (ec, ex):
        cf = np.linalg.lstsq(M, y, rcond=None)[0]
        a, b, c = cf
        out += [np.sqrt(b * b + c * c) / a, np.arctan2(-c, b)]
    return 0.5 * (edges[1:] + edges[:-1]), out[0], out[2], out[1], out[3]
