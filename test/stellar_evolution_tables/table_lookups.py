"""Independent Python evaluation of the stellar-evolution table lookups (galaxy_sf/stellar_evolution_tables.h, without
GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP) on the installed HDF5 files, in the layout unit/lookup_grid.cc writes.
Same rules as the code, written from them: grid search clamped to the grid, bilinear in (log M, log Z), the nearest corner when
the cell's remnant types differ, per-corner age clamp at the corner's lifetime, the late wind released linearly in log age between
the last grid age and death, dead luminosity corners (-99) left out. The tables are read at the precision the code keeps them
(single precision for the age-resolved arrays). Works with any tables version."""
import math
from pathlib import Path
import h5py
import numpy as np

BANDS = ["log_L_LW", "log_L_FUV_total", "log_L_FUV_M1", "log_L_NUV", "log_L_OPT_NIR"]
LOGZS = [-6.5, -4.0, -3.3, -2.7, -2.154, -1.85, -1.5, -1.2]
FAGE = [1e-4, 0.01, 0.3, 0.7, 0.95, 0.999, 1.2]


def bsearch(grid, val):
    n = len(grid)
    if val <= grid[0]:
        return 0, 0.0
    if val >= grid[n - 1]:
        return n - 2, 1.0
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if grid[mid] <= val:
            lo = mid
        else:
            hi = mid
    return lo, (val - grid[lo]) / (grid[hi] - grid[lo])


class Tables:
    def __init__(self, path):
        with h5py.File(path, "r") as F:
            self.logZ, self.logM, self.logA = (list(map(float, F[k][()])) for k in ("log_Z", "log_M_init", "log_age_yr"))
            self.NE = len(F["elements"])
            self.lt, self.rem, self.tpms = (F[k][()].astype(np.float64) for k in ("lifetime_yr", "remnant_mass", "t_PMS"))
            self.rt = F["remnant_type"][()].astype(np.int64)
            self.sn, self.agb, self.ia = (F[k][()].astype(np.float64) for k in ("elem_ej_SN_mass", "elem_ej_AGB_mass", "type_ia_yields"))
            self.f3 = {k: F[k][()].astype(np.float32).astype(np.float64) for k in ["v_wind", "log_L_bol", "log_Q_ion", "log_L_ion_tot"] + BANDS}
            self.surf = F["surface_abundances"][()].astype(np.float32).astype(np.float64)
        with h5py.File(Path(path).parent / "stellar_wind_cumulative.hdf5", "r") as W:
            self.cum = W["elem_ej_wind_cumulative"][()].astype(np.float32).astype(np.float64)
            self.wtot = W["elem_ej_wind_total"][()].astype(np.float64)

    def _zm(self, logM, logZ):
        iz, fz = bsearch(self.logZ, logZ)
        im, fm = bsearch(self.logM, logM)
        return iz, fz, im, fm

    def interp2d(self, a, logM, logZ):
        iz, fz, im, fm = self._zm(logM, logZ)
        return (1 - fz) * (1 - fm) * a[iz, im] + (1 - fz) * fm * a[iz, im + 1] + fz * (1 - fm) * a[iz + 1, im] + fz * fm * a[iz + 1, im + 1]

    def interp2d_rt(self, a, logM, logZ, e=None):
        iz, fz, im, fm = self._zm(logM, logZ)
        g = (lambda i, j: a[i, j]) if e is None else (lambda i, j: a[i, j, e])
        r = self.rt
        if r[iz, im] == r[iz, im + 1] == r[iz + 1, im] == r[iz + 1, im + 1]:
            return (1 - fz) * (1 - fm) * g(iz, im) + (1 - fz) * fm * g(iz, im + 1) + fz * (1 - fm) * g(iz + 1, im) + fz * fm * g(iz + 1, im + 1)
        return g(iz + 1 if fz > 0.5 else iz, im + 1 if fm > 0.5 else im)

    def remnant_type(self, logM, logZ):
        iz, fz, im, fm = self._zm(logM, logZ)
        izn, imn = min(iz + 1 if fz > 0.5 else iz, len(self.logZ) - 1), min(im + 1 if fm > 0.5 else im, len(self.logM) - 1)
        return float(self.rt[izn, imn])

    def interp3d(self, name, logM, logZ, la):
        a = self.f3[name]
        iz, fz, im, fm = self._zm(logM, logZ)
        ia, fa = bsearch(self.logA, la)
        v = [a[iz, im, ia], a[iz, im, ia + 1], a[iz, im + 1, ia], a[iz, im + 1, ia + 1],
             a[iz + 1, im, ia], a[iz + 1, im, ia + 1], a[iz + 1, im + 1, ia], a[iz + 1, im + 1, ia + 1]]
        w = [(1 - fz) * (1 - fm) * (1 - fa), (1 - fz) * (1 - fm) * fa, (1 - fz) * fm * (1 - fa), (1 - fz) * fm * fa,
             fz * (1 - fm) * (1 - fa), fz * (1 - fm) * fa, fz * fm * (1 - fa), fz * fm * fa]
        vs = ws = 0.0
        for k in range(8):
            if v[k] > -90.0:
                vs += w[k] * v[k]
                ws += w[k]
        return -99.0 if ws <= 0 else vs / ws

    def _corners(self, logM, logZ, f):
        iz, fz, im, fm = self._zm(logM, logZ)
        c = [f(iz, im), f(iz, im + 1), f(iz + 1, im), f(iz + 1, im + 1)]
        return (c[0] * (1 - fm) + c[1] * fm) * (1 - fz) + (c[2] * (1 - fm) + c[3] * fm) * fz

    def _llt(self, iz, im):
        lt = self.lt[iz, im]
        return math.log10(lt) if lt > 0 else self.logA[-1]

    def v_wind(self, logM, logZ, la):
        A = self.logA

        def star(iz, im):
            v, llt = self.f3["v_wind"][iz, im], self._llt(iz, im)
            ia, fa = bsearch(A, la)
            if A[ia + 1] > llt and llt > A[ia] and la <= llt:
                return v[ia]
            return v[ia] * (1 - fa) + v[ia + 1] * fa
        return self._corners(logM, logZ, star)

    def surface(self, logM, logZ, la, e):
        def star(iz, im):
            lt = self.lt[iz, im]
            lac = math.log10(lt) if (lt > 0 and math.pow(10.0, la) > lt) else la
            ia, fa = bsearch(self.logA, lac)
            return self.surf[iz, im, ia, e] * (1 - fa) + self.surf[iz, im, ia + 1, e] * fa
        return self._corners(logM, logZ, star)

    def wind_cum(self, logM, logZ, la, e):
        A = self.logA

        def star(iz, im):
            llt = self._llt(iz, im)
            q = llt if la > llt else la
            ia, fa = bsearch(A, q)
            c0 = self.cum[iz, im, ia, e]
            if A[ia + 1] > llt and llt > A[ia]:
                return c0 + (self.wtot[iz, im, e] - c0) * ((q - A[ia]) / (llt - A[ia]) if q > A[ia] else 0.0)
            return c0 * (1 - fa) + self.cum[iz, im, ia + 1, e] * fa
        return self._corners(logM, logZ, star)

    def ia_yield(self, logZ, e):
        iz, fz = bsearch(self.logZ, logZ)
        return (1 - fz) * self.ia[iz, e] + fz * self.ia[iz + 1, e]

    def _grid(self, lifetimes):
        dlm = (math.log10(400.) - math.log10(0.07)) / 63.0
        n = 0
        for logZ in LOGZS:
            for im in range(64):
                logM = math.log10(0.07) + im * dlm
                lt = self.interp2d(self.lt, logM, logZ)
                lt_age = lt if lifetimes is None else float(lifetimes[n])  # the ages of the grid: from the code's lifetime if given
                n += 1
                yield logM, logZ, lt, [math.log10(max(f * lt_age, 100.)) for f in FAGE]

    def lookup_grid(self, lifetimes=None):
        """the main file, the band, bolometric and ionising files of lookup_grid, as numpy arrays. lifetimes: the 512 lifetimes
        the code wrote; the ages of the grid (fractions of the lifetime) are then taken from them, so that each value is checked
        at the same age and a last-bit difference of the lifetime is not carried into the age-resolved lookups"""
        main, bands, bol, ion = [], [], [], []
        for logM, logZ, lt, las in self._grid(lifetimes):
            main += [lt, self.interp2d_rt(self.rem, logM, logZ), self.remnant_type(logM, logZ), self.interp2d(self.tpms, logM, logZ)]
            for la in las:
                main.append(self.v_wind(logM, logZ, la))
                for e in range(self.NE):
                    main += [self.surface(logM, logZ, la, e), self.wind_cum(logM, logZ, la, e)]
                bands += [self.interp3d(b, logM, logZ, la) for b in BANDS]
                bol.append(self.interp3d("log_L_bol", logM, logZ, la))
                ion += [self.interp3d("log_Q_ion", logM, logZ, la), self.interp3d("log_L_ion_tot", logM, logZ, la)]
            for e in range(self.NE):
                main += [self.interp2d_rt(self.sn, logM, logZ, e), self.interp2d_rt(self.agb, logM, logZ, e)]
        for logZ in LOGZS:
            main += [self.ia_yield(logZ, e) for e in range(self.NE)]
        return tuple(np.array(x) for x in (main, bands, bol, ion))
