"""Unit & physics verification suite for the SSOT device-resident curl-free softening-halo
field surrogate (src/ml/ml_halo_surrogate.{h,cc}):
  1. Exact analytic derivatives: a = -grad Phi, T = -hess Phi, curl(a) == 0, T == T^T vs FD.
  2. Spherical 16,700-star exact GIZMO cubic-spline cluster in [0.2h, 4h]: fit on 96 samples,
     device holdout gate PASS, device batch eval on 512 unseen points (a med < 1%, T med < 3.5%).
  3. Strongly triaxial (0.75, 0.60) 16,700-star cluster in [0.2h, 4h]: PASS (a med < 1.2%, T med < 4%).
  4. Known-failing control: close 3:1 binary (sep = 1.2h) -> cleanly REFUSED (valid == 0).
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

CPP_HARNESS = r"""
#include <stdio.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <Kokkos_Core.hpp>
#include "ml/ml_solvers.h"
#include "ml/ml_halo_surrogate.h"

/* Derivative & C^2 knot-continuity self-test (lives in test harness, not production object: Codex P2-3) */
static bool self_test_derivatives_and_rodrigues(double &max_a_err, double &max_T_err,
                                                double &max_curl_err, double &max_sym_err,
                                                double &max_rod_err)
{
    MLHaloSurrogate m{};
    uint64_t rng = 0xCAFEBABE12345678ULL;
    auto rand_u = [&rng]() -> double {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
    };
    for(int p = 0; p < ML_HALO_N_PARAM; p++) {m.c[p] = 0.5 * rand_u();}
    m.a0[0] = 0.13; m.a0[1] = -0.27; m.a0[2] = 0.09;
    m.r_min = 0.2;
    m.r_max = 4.0;
    m.inv_log_ratio = 1.0 / log(m.r_max / m.r_min);
    m.valid = 1;

    /* Test interior points AND both sides of an interior spline knot (s = 3/7 +/- 1e-4) */
    const double r_knot = m.r_min * exp((3.0 / 7.0) * log(m.r_max / m.r_min));
    const double pts[5][3] = {
        {0.42, -0.31, 0.28},
        {-1.15, 0.88, -0.53},
        {0.95, 1.72, 1.44},
        {(r_knot * 0.9997) * 0.6, (r_knot * 0.9997) * 0.8, 0.0},
        {(r_knot * 1.0003) * 0.6, (r_knot * 1.0003) * 0.8, 0.0}
    };
    const double eps = 1.0e-6;
    max_a_err = 0.0; max_T_err = 0.0; max_curl_err = 0.0; max_sym_err = 0.0;

    for(int ip = 0; ip < 5; ip++) {
        const double *x = pts[ip];
        double phi0 = 0.0, a0_v[3] = {0}, T0[3][3] = {{0}};
        if(!m.eval_phi_a_T_dev(x, phi0, a0_v, T0)) {return false;}

        for(int i = 0; i < 3; i++)
            for(int j = i + 1; j < 3; j++)
                max_sym_err = std::max(max_sym_err, fabs(T0[i][j] - T0[j][i]));

        double da[3][3] = {{0}};
        for(int d = 0; d < 3; d++) {
            double xp[3] = {x[0], x[1], x[2]}; xp[d] += eps;
            double xm[3] = {x[0], x[1], x[2]}; xm[d] -= eps;
            double pp = 0.0, pm = 0.0, ap[3] = {0}, am[3] = {0}, Tp[3][3], Tm[3][3];
            if(!m.eval_phi_a_T_dev(xp, pp, ap, Tp) || !m.eval_phi_a_T_dev(xm, pm, am, Tm)) {return false;}
            const double a_fd = -(pp - pm) / (2.0 * eps);
            max_a_err = std::max(max_a_err, fabs(a0_v[d] - a_fd));
            for(int c = 0; c < 3; c++) {
                const double T_fd = (ap[c] - am[c]) / (2.0 * eps);
                da[c][d] = T_fd;
                max_T_err = std::max(max_T_err, fabs(T0[c][d] - T_fd));
            }
        }
        const double cx = da[2][1] - da[1][2];
        const double cy = da[0][2] - da[2][0];
        const double cz = da[1][0] - da[0][1];
        max_curl_err = std::max(max_curl_err, sqrt(cx*cx + cy*cy + cz*cz));
    }

    /* Verify ml_rodrigues_rotate_dev: zero, small signed angle (in-place alias!), and 90-deg rotation */
    max_rod_err = 0.0;
    const double om_z[3] = {0.0, 0.0, 1.0};
    double v_zero[3] = {1.2, -0.7, 0.4};
    ml_rodrigues_rotate_dev(om_z, 0.0, v_zero, v_zero);
    max_rod_err = std::max(max_rod_err, fabs(v_zero[0] - 1.2) + fabs(v_zero[1] + 0.7) + fabs(v_zero[2] - 0.4));

    double v_sm[3] = {1.0, 0.5, -0.3};
    const double dt_sm = -1.0e-13;
    ml_rodrigues_rotate_dev(om_z, dt_sm, v_sm, v_sm); /* in-place aliasing test */
    max_rod_err = std::max(max_rod_err, fabs(v_sm[0] - (1.0 - dt_sm * 0.5)) + fabs(v_sm[1] - (0.5 + dt_sm * 1.0)));

    double v_90[3] = {1.0, 0.0, 0.25}, v_out[3] = {0};
    ml_rodrigues_rotate_dev(om_z, 0.5 * M_PI, v_90, v_out);
    max_rod_err = std::max(max_rod_err, fabs(v_out[0] - 0.0) + fabs(v_out[1] - 1.0) + fabs(v_out[2] - 0.25));
    return true;
}

/* Exact GIZMO cubic-spline gravity kernel (gravtree_force_kernel.h):
 *   u = r / h in [0, 1], returns (wp, fac, d_fac_dr) where:
 *   Phi = -m * wp, a = -m * fac * dx, T_ij = -m * (fac * delta_ij + (d_fac_dr / r) * dx_i dx_j). */
static void gizmo_cubic_spline_kernel(double r, double h, double &wp, double &fac, double &dfac_dr)
{
    const double h_inv = 1.0 / h;
    const double h3_inv = h_inv * h_inv * h_inv;
    const double u = r * h_inv;
    if(u >= 1.0) {
        const double inv_r = 1.0 / r;
        const double inv_r3 = inv_r * inv_r * inv_r;
        wp = -inv_r;
        fac = inv_r3;
        dfac_dr = -3.0 * inv_r3 * inv_r;
    } else if(u < 0.5) {
        const double u2 = u * u;
        wp = h_inv * (-2.8 + u2 * (5.333333333333333 + u2 * (6.4 * u - 9.6)));
        fac = h3_inv * (10.666666666666666 + u2 * (32.0 * u - 38.4));
        dfac_dr = h3_inv * h_inv * (96.0 * u2 - 76.8 * u);
    } else {
        const double u2 = u * u;
        const double inv_u = 1.0 / u;
        wp = h_inv * (-3.2 + 0.06666666666666667 * inv_u
                      + u2 * (10.666666666666666 + u * (-16.0 + u * (9.6 - 2.1333333333333333 * u))));
        fac = h3_inv * (21.333333333333332 - 48.0 * u + 38.4 * u2 - 10.666666666666666 * u2 * u
                        - 0.06666666666666667 * inv_u * inv_u * inv_u);
        dfac_dr = h3_inv * h_inv * (-48.0 + 76.8 * u - 32.0 * u2
                                    + 0.2 * inv_u * inv_u * inv_u * inv_u);
    }
}

struct Star { double x, y, z, m; };

static void eval_exact_cluster(const std::vector<Star> &stars, double h_soft,
                               const double dx[3], double &phi, double a[3], double T[3][3])
{
    phi = 0.0; a[0] = a[1] = a[2] = 0.0;
    for(int i = 0; i < 3; i++) for(int j = 0; j < 3; j++) T[i][j] = 0.0;
    for(const auto &s : stars) {
        const double rx = dx[0] - s.x, ry = dx[1] - s.y, rz = dx[2] - s.z;
        const double r = sqrt(rx*rx + ry*ry + rz*rz);
        if(r < 1e-12) {continue;}
        double wp, fac, dfac;
        gizmo_cubic_spline_kernel(r, h_soft, wp, fac, dfac);
        phi += s.m * wp;
        a[0] -= s.m * fac * rx;
        a[1] -= s.m * fac * ry;
        a[2] -= s.m * fac * rz;
        const double c = s.m * dfac / r;
        const double rr[3] = {rx, ry, rz};
        for(int i = 0; i < 3; i++) {
            for(int j = 0; j < 3; j++) {
                T[i][j] -= s.m * ((i == j) ? fac : 0.0) + c * rr[i] * rr[j];
            }
        }
    }
}

static std::vector<Star> make_plummer(int N, double a_plum, double qy, double qz, uint64_t seed)
{
    auto rand01 = [&seed]() -> double {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        return (double)(seed & 0xFFFFFFFFULL) / 4294967296.0;
    };
    std::vector<Star> out(N);
    const double m_each = 1.0 / (double)N;
    for(int i = 0; i < N; i++) {
        const double u = std::max(1e-6, std::min(0.999999, rand01()));
        const double r = a_plum / sqrt(pow(u, -2.0/3.0) - 1.0);
        const double ct = 2.0 * rand01() - 1.0;
        const double st = sqrt(std::max(0.0, 1.0 - ct * ct));
        const double ph = 2.0 * M_PI * rand01();
        out[i] = {r * st * cos(ph), qy * r * st * sin(ph), qz * r * ct, m_each};
    }
    return out;
}

static std::vector<MLHaloSample> sample_shell(const std::vector<Star> &stars, double h_soft,
                                              double r_min, double r_max, int n_samps, uint64_t seed)
{
    auto rand01 = [&seed]() -> double {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        return (double)(seed & 0xFFFFFFFFULL) / 4294967296.0;
    };
    std::vector<MLHaloSample> out(n_samps);
    const double lr0 = log(r_min), lr1 = log(r_max);
    for(int k = 0; k < n_samps; k++) {
        const double r = exp(lr0 + (lr1 - lr0) * rand01());
        const double ct = 2.0 * rand01() - 1.0;
        const double st = sqrt(std::max(0.0, 1.0 - ct * ct));
        const double ph = 2.0 * M_PI * rand01();
        out[k].dx[0] = r * st * cos(ph);
        out[k].dx[1] = r * st * sin(ph);
        out[k].dx[2] = r * ct;
        double T[3][3];
        eval_exact_cluster(stars, h_soft, out[k].dx, out[k].phi, out[k].a, T);
        out[k].weight = 1.0;
    }
    return out;
}

int main(int argc, char **argv)
{
    Kokkos::initialize(argc, argv);
    int rc = 0;

    /* 1. Exact analytic derivatives (incl. C^2 spline knot sides) + Rodrigues rotation */
    double max_a_err = 1.0, max_T_err = 1.0, max_curl_err = 1.0, max_sym_err = 1.0, max_rod_err = 1.0;
    bool deriv_ok = self_test_derivatives_and_rodrigues(max_a_err, max_T_err, max_curl_err, max_sym_err, max_rod_err);
    printf("DERIV ok=%d a_err=%.3e T_err=%.3e curl_err=%.3e sym_err=%.3e rod_err=%.3e\n",
           deriv_ok ? 1 : 0, max_a_err, max_T_err, max_curl_err, max_sym_err, max_rod_err);
    if(!deriv_ok || !(max_a_err < 1e-8) || !(max_T_err < 1e-7) || !(max_curl_err < 1e-7) ||
       !(max_sym_err < 1e-14) || !(max_rod_err < 1e-14)) {
        rc = 1;
    }

    const double h_soft = 1.0;
    const double r_min = 0.2 * h_soft, r_max = 4.0 * h_soft;
    const double ctr[3] = {0, 0, 0}, a0[3] = {0, 0, 0};

    auto run_cluster_case = [&](const char *tag, const std::vector<Star> &stars,
                                bool expect_pass, double max_a_med, double max_T_med, int err_code) {
        if(rc != 0) {return;}
        auto samps = sample_shell(stars, h_soft, r_min, r_max, 96 + 32, 0x1122334455667788ULL);
        MLHaloSurrogate model{};
        bool ok = ml_halo_surrogate_fit_and_validate(samps.data(), 96, 32, ctr, a0, r_min, r_max,
                                                     /*tol_a_med=*/0.03, /*tol_a_p95=*/0.08, model);
        if(!expect_pass) {
            printf("%s valid=%d hold_a_med=%.4f hold_a_p95=%.4f\n",
                   tag, ok ? 1 : 0, model.holdout_a_med, model.holdout_a_p95);
            /* Must actually reach holdout evaluation and fail the holdout thresholds (Codex P1-5) */
            if(ok || model.valid != 0 || !(model.holdout_a_med > 0.03) || !(model.holdout_a_p95 < 10.0)) {rc = err_code;}
            return;
        }
        if(!ok || model.valid != 1) {
            fprintf(stderr, "FAIL %s: expected pass, got valid=%d a_med=%.4f a_p95=%.4f\n",
                    tag, model.valid, model.holdout_a_med, model.holdout_a_p95);
            rc = err_code;
            return;
        }
        /* Evaluate 512 unseen test points on device */
        const int NT = 512;
        auto test_samps = sample_shell(stars, h_soft, r_min, r_max, NT, 0x99AABBCCDDEEFF01ULL);
        std::vector<double> dx_flat(3 * NT), phi_p(NT), a_p(3 * NT), T_p(9 * NT);
        std::vector<int> ok_p(NT);
        for(int i = 0; i < NT; i++) {
            dx_flat[3*i+0] = test_samps[i].dx[0];
            dx_flat[3*i+1] = test_samps[i].dx[1];
            dx_flat[3*i+2] = test_samps[i].dx[2];
        }
        ml_halo_surrogate_eval_batch_device(model, dx_flat.data(), NT, phi_p.data(), a_p.data(), T_p.data(), ok_p.data());
        for(int i = 0; i < NT; i++) {
            if(ok_p[i] != 1) {rc = err_code; return;}
        }
        std::vector<double> ea(NT), eT(NT), ep(NT);
        for(int i = 0; i < NT; i++) {
            double phi_ex, a_ex[3], T_ex[3][3];
            eval_exact_cluster(stars, h_soft, test_samps[i].dx, phi_ex, a_ex, T_ex);
            const double amag = sqrt(a_ex[0]*a_ex[0] + a_ex[1]*a_ex[1] + a_ex[2]*a_ex[2]);
            const double da = sqrt(pow(a_p[3*i+0]-a_ex[0],2) + pow(a_p[3*i+1]-a_ex[1],2) + pow(a_p[3*i+2]-a_ex[2],2));
            ea[i] = da / amag;
            double dT2 = 0.0, T2 = 0.0;
            for(int d1 = 0; d1 < 3; d1++)
                for(int d2 = 0; d2 < 3; d2++) {
                    const double diff = T_p[9*i + 3*d1 + d2] - T_ex[d1][d2];
                    dT2 += diff * diff;
                    T2 += T_ex[d1][d2] * T_ex[d1][d2];
                }
            eT[i] = sqrt(dT2 / T2);
            ep[i] = fabs(phi_p[i] - phi_ex) / fabs(phi_ex);
        }
        std::sort(ea.begin(), ea.end());
        std::sort(eT.begin(), eT.end());
        std::sort(ep.begin(), ep.end());
        printf("%s valid=1 test_a_med=%.4f test_a_p95=%.4f test_T_med=%.4f test_phi_med=%.5f\n",
               tag, ea[NT/2], ea[(int)(0.95*NT)], eT[NT/2], ep[NT/2]);
        if(!(ea[NT/2] <= max_a_med) || !(eT[NT/2] <= max_T_med) || !(ep[NT/2] <= 0.002)) {
            rc = err_code;
        }
    };

    /* 2. Spherical 16,700-star Plummer cluster (a_plum = 0.7 h_soft) */
    auto sph = make_plummer(16700, 0.7 * h_soft, 1.0, 1.0, 42ULL);
    run_cluster_case("SPHERICAL_16K", sph, true, 0.010, 0.035, 2);

    /* 3. Strongly triaxial (0.75, 0.60) 16,700-star cluster */
    auto tri = make_plummer(16700, 0.7 * h_soft, 0.75, 0.60, 137ULL);
    run_cluster_case("TRIAXIAL_16K", tri, true, 0.012, 0.040, 3);

    /* 4. Known-failing control: close 3:1 binary (sep = 1.2 h_soft) -> must REFUSE */
    std::vector<Star> bin;
    auto c1 = make_plummer(2000, 0.15 * h_soft, 1.0, 1.0, 7ULL);
    auto c2 = make_plummer(2000, 0.15 * h_soft, 1.0, 1.0, 9ULL);
    for(auto &s : c1) {s.x -= 0.3 * h_soft; s.m *= 0.75; bin.push_back(s);}
    for(auto &s : c2) {s.x += 0.9 * h_soft; s.m *= 0.25; bin.push_back(s);}
    run_cluster_case("BINARY_CONTROL", bin, false, 1.0, 1.0, 4);

    ml_halo_surrogate_release_device_pools();
    Kokkos::finalize();
    return rc;
}
"""


def _detect_kokkos_omp_flags():
    flags = []
    if sys.platform == "darwin":
        omp_prefix = os.environ.get("LIBOMP_ROOT", "/opt/homebrew/opt/libomp")
        flags += ["-Xpreprocessor", "-fopenmp"]
        if os.path.isdir(f"{omp_prefix}/include"):
            flags += [f"-I{omp_prefix}/include", f"-L{omp_prefix}/lib", "-lomp"]
        kokkos_prefix = os.environ.get("KOKKOS_ROOT", "/opt/homebrew/opt/kokkos")
        if os.path.isdir(f"{kokkos_prefix}/include"):
            flags += [f"-I{kokkos_prefix}/include", f"-L{kokkos_prefix}/lib"]
    else:
        flags += ["-fopenmp"]
        kokkos_prefix = os.environ.get("KOKKOS_ROOT", "")
        if kokkos_prefix and os.path.isdir(f"{kokkos_prefix}/include"):
            flags += [f"-I{kokkos_prefix}/include", f"-L{kokkos_prefix}/lib"]
    return flags


def test_ml_halo_surrogate_derivatives_and_cluster_fit():
    src_dir = REPO_ROOT / "src"
    run_dir = Path(tempfile.mkdtemp(prefix="_run_tmp_ml_halo_", dir=str(Path(__file__).resolve().parent)))
    try:
        driver = run_dir / "test_ml_halo_driver.cc"
        driver.write_text(CPP_HARNESS)
        exe = run_dir / "test_ml_halo_bin"

        cmd = (
            ["mpicxx", "-std=c++20", "-O3"]
            + _detect_kokkos_omp_flags()
            + [
                f"-I{src_dir}",
                str(driver),
                str(src_dir / "ml" / "ml_halo_surrogate.cc"),
                "-lkokkoscore", "-lkokkoscontainers", "-lm",
                "-o", str(exe),
            ]
        )
        r_build = subprocess.run(cmd, cwd=str(run_dir), capture_output=True, text=True)
        assert r_build.returncode == 0, f"Build failed:\n{r_build.stderr}"

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        r_run = subprocess.run([str(exe)], cwd=str(run_dir), env=env, capture_output=True, text=True, timeout=120)
        assert r_run.returncode == 0, f"Run failed:\n{r_run.stdout}\n{r_run.stderr}"
        print("\n" + r_run.stdout)
        assert "DERIV" in r_run.stdout
        assert "SPHERICAL_16K valid=1" in r_run.stdout
        assert "TRIAXIAL_16K valid=1" in r_run.stdout
        assert "BINARY_CONTROL valid=0" in r_run.stdout
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
