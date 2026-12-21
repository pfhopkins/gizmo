// Comprehensive C++20 + Kokkos unit & science convergence test suite for
// GIZMO's periodic pseudospectral Euler hydrodynamics engine
// (`src/hydro/pseudospectral_hydro.h`).

#include "test_harness.h"
#include "../../src/hydro/pseudospectral_hydro.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace ps = gizmo_pseudospectral;
using ExecSpace = Kokkos::DefaultExecutionSpace;
using Grid3D    = ps::BoxGrid3D<ExecSpace>;
using FFT3D     = ps::KokkosFFT3D<ExecSpace>;
using Solver3D  = ps::PseudospectralSolver3D<ExecSpace>;

namespace {

bool g_fast_mode = false;

double periodic_delta(double x, double center, double L)
{
    const double d = x - center;
    return d - L * std::round(d / L);
}

void init_yee_vortex_host(
    const Grid3D& g,
    double gamma,
    double beta,
    double cx,
    double cy,
    std::vector<double>& rho,
    std::vector<double>& ux,
    std::vector<double>& uy,
    std::vector<double>& uz,
    std::vector<double>& P)
{
    const long long np = g.n_phys;
    rho.resize(np); ux.resize(np); uy.resize(np); uz.resize(np); P.resize(np);
    for (int ix = 0; ix < g.Nx; ++ix) {
        const double x = g.coord_x(ix);
        const double dx = periodic_delta(x, cx, g.Lx);
        for (int iy = 0; iy < g.Ny; ++iy) {
            const double y = g.coord_y(iy);
            const double dy = periodic_delta(y, cy, g.Ly);
            const double r2 = dx * dx + dy * dy;
            const double T_val = 1.0 - ((gamma - 1.0) * beta * beta / (8.0 * gamma * M_PI * M_PI)) * std::exp(1.0 - r2);
            const double rho_v = std::pow(T_val, 1.0 / (gamma - 1.0));
            const double p_v   = std::pow(rho_v, gamma);
            const double fac   = (beta / (2.0 * M_PI)) * std::exp(0.5 * (1.0 - r2));
            for (int iz = 0; iz < g.Nz; ++iz) {
                const long long p = (1LL * ix * g.Ny + iy) * g.Nz + iz;
                rho[p] = rho_v;
                ux[p]  = -dy * fac;
                uy[p]  =  dx * fac;
                uz[p]  = 0.0;
                P[p]   = p_v;
            }
        }
    }
}

typename FFT3D::RealBatchView pack_conserved_to_device(
    const Grid3D& g,
    double gamma,
    const std::vector<double>& rho,
    const std::vector<double>& ux,
    const std::vector<double>& uy,
    const std::vector<double>& uz,
    const std::vector<double>& P)
{
    typename FFT3D::RealBatchView U_dev("U_dev", 5, static_cast<size_t>(g.n_phys));
    auto U_h = Kokkos::create_mirror_view(U_dev);
    for (long long p = 0; p < g.n_phys; ++p) {
        const double ke = 0.5 * rho[p] * (ux[p] * ux[p] + uy[p] * uy[p] + uz[p] * uz[p]);
        U_h(0, p) = rho[p];
        U_h(1, p) = rho[p] * ux[p];
        U_h(2, p) = rho[p] * uy[p];
        U_h(3, p) = rho[p] * uz[p];
        U_h(4, p) = P[p] / (gamma - 1.0) + ke;
    }
    Kokkos::deep_copy(U_dev, U_h);
    return U_dev;
}

} // namespace

// ============================================================================
// 1. Kokkos 1D/2D/3D FFT Roundtrip, Non-Power-of-2 Bluestein, & Derivatives
// ============================================================================
TEST_CASE("Kokkos 1D/2D/3D power-of-2 and non-power-of-2 FFT roundtrip and spectral derivatives")
{
    struct GridCase {
        std::array<int, 3> shape;
        std::array<double, 3> L;
        std::array<double, 3> origin;
    };

    const std::vector<GridCase> cases = {
        {{32, 16, 8},  {2.5, 1.5, 0.75}, {-1.0, 0.2, -0.3}},  // 3D power-of-2 rectangular
        {{24, 12, 1},  {1.3, 2.1, 1.0},  {-0.4, 0.5, 0.0}},   // 2D non-power-of-2 even Bluestein
        {{15, 12, 9},  {1.0, 1.4, 0.9},  {0.1, -0.2, 0.3}},   // 3D odd/mixed non-power-of-2 Bluestein
        {{18, 1, 1},   {2.0, 1.0, 1.0},  {-1.0, 0.0, 0.0}},   // 1D non-power-of-2
    };

    for (const auto& c : cases) {
        auto g = Grid3D::make(c.shape, c.L, c.origin, ps::FilterMode::None);
        FFT3D fft({g.Nx, g.Ny, g.Nz}, 3);

        FFT3D::RealBatchView f_dev("f_dev", 2, static_cast<size_t>(g.n_phys));
        FFT3D::CplxBatchView fh_dev("fh_dev", 2, static_cast<size_t>(g.n_hat));
        FFT3D::RealBatchView frt_dev("frt_dev", 2, static_cast<size_t>(g.n_phys));
        FFT3D::CplxBatchView dfh_dev("dfh_dev", 3, static_cast<size_t>(g.n_hat));
        FFT3D::RealBatchView df_dev("df_dev", 3, static_cast<size_t>(g.n_phys));

        auto f_h = Kokkos::create_mirror_view(f_dev);
        std::vector<double> dx_ex(g.n_phys), dy_ex(g.n_phys), dz_ex(g.n_phys);

        const double kx0 = (g.Nx > 1) ? (2.0 * M_PI / g.Lx) : 0.0;
        const double ky0 = (g.Ny > 1) ? (2.0 * M_PI / g.Ly) : 0.0;
        const double kz0 = (g.Nz > 1) ? (2.0 * M_PI / g.Lz) : 0.0;

        for (int ix = 0; ix < g.Nx; ++ix) {
            const double x = g.coord_x(ix);
            for (int iy = 0; iy < g.Ny; ++iy) {
                const double y = g.coord_y(iy);
                for (int iz = 0; iz < g.Nz; ++iz) {
                    const double z = g.coord_z(iz);
                    const long long p = (1LL * ix * g.Ny + iy) * g.Nz + iz;
                    const double ph1 = 2.0 * kx0 * x + ky0 * y - kz0 * z;
                    const double ph2 = kx0 * x - 2.0 * ky0 * y + 2.0 * kz0 * z;
                    f_h(0, p) = std::sin(ph1) + 0.35 * std::cos(ph2);
                    f_h(1, p) = 0.7 * std::cos(ph1) - 0.25 * std::sin(ph2);
                    dx_ex[p]  = 2.0 * kx0 * std::cos(ph1) - 0.35 * kx0 * std::sin(ph2);
                    dy_ex[p]  = ky0 * std::cos(ph1) + 0.70 * ky0 * std::sin(ph2);
                    dz_ex[p]  = -kz0 * std::cos(ph1) - 0.70 * kz0 * std::sin(ph2);
                }
            }
        }
        Kokkos::deep_copy(f_dev, f_h);

        fft.rfftn_batch(f_dev, fh_dev, 2);
        fft.irfftn_batch(fh_dev, frt_dev, 2);

        const int Ny = g.Ny, Kz = g.Kz;
        const auto kx = g.kx, ky = g.ky, kz = g.kz;
        const auto fx = g.spec_x, fy = g.spec_y, fz = g.spec_z;
        Kokkos::parallel_for(
            "test_derivs_hat",
            Kokkos::RangePolicy<ExecSpace>(0, g.n_hat),
            KOKKOS_LAMBDA(long long h) {
                const int ix = static_cast<int>(h / (1LL * Ny * Kz));
                const long long rem = h - 1LL * ix * Ny * Kz;
                const int iy = static_cast<int>(rem / Kz);
                const int iz = static_cast<int>(rem - 1LL * iy * Kz);
                const double mask = fx(ix) * fy(iy) * fz(iz);
                const auto val = fh_dev(0, h) * mask;
                dfh_dev(0, h) = ps::mul_i_k(kx(ix), val);
                dfh_dev(1, h) = ps::mul_i_k(ky(iy), val);
                dfh_dev(2, h) = ps::mul_i_k(kz(iz), val);
            });
        fft.irfftn_batch(dfh_dev, df_dev, 3);

        auto frt_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), frt_dev);
        auto df_h  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), df_dev);

        double max_rt0 = 0.0, max_rt1 = 0.0, max_dx = 0.0, max_dy = 0.0, max_dz = 0.0;
        for (long long p = 0; p < g.n_phys; ++p) {
            max_rt0 = std::max(max_rt0, std::abs(frt_h(0, p) - f_h(0, p)));
            max_rt1 = std::max(max_rt1, std::abs(frt_h(1, p) - f_h(1, p)));
            max_dx  = std::max(max_dx,  std::abs(df_h(0, p)  - dx_ex[p]));
            max_dy  = std::max(max_dy,  std::abs(df_h(1, p)  - dy_ex[p]));
            max_dz  = std::max(max_dz,  std::abs(df_h(2, p)  - dz_ex[p]));
        }
        CHECK(max_rt0 < 1.0e-13);
        CHECK(max_rt1 < 1.0e-13);
        CHECK(max_dx  < 1.0e-13);
        CHECK(max_dy  < 1.0e-13);
        CHECK(max_dz  < 1.0e-13);
    }

    // Verify spectral filter shapes (Hou-Li, 2/3-rule, Both, None) & Nyquist zeroing
    auto g_hl   = Grid3D::make({24, 16, 8}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, ps::FilterMode::HouLi);
    auto g_23   = Grid3D::make({24, 16, 8}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, ps::FilterMode::TwoThirds);
    auto g_both = Grid3D::make({24, 16, 8}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, ps::FilterMode::Both);
    auto hl_step_x   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_hl.step_x);
    auto hl_spec_x   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_hl.spec_x);
    auto d23_spec_x  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_23.spec_x);
    auto both_step_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), g_both.step_x);

    CHECK(hl_step_x(0) == 1.0);
    CHECK(hl_step_x(12) == 0.0); // Nyquist zeroed
    CHECK(hl_spec_x(11) == 1.0); // Hou-Li RHS mask keeps non-Nyquist modes unprojected
    CHECK(hl_step_x(11) < 0.25 && hl_step_x(11) > 0.0); // Hou-Li damps near-Nyquist mode m=11
    CHECK(d23_spec_x(7) == 1.0);
    CHECK(d23_spec_x(8) == 0.0); // 3 * 8 == 24 -> cut by 2/3 rule
    CHECK_CLOSE(both_step_x(7), hl_step_x(7), 1.0e-15);
    CHECK(both_step_x(8) == 0.0);
}

// ============================================================================
// 2. Exact Mass, Momentum, & Energy Conservation + Temporal 4th-Order Order
// ============================================================================
TEST_CASE("3D compressible Euler conservation (Kennedy-Gruber & Conservative) and 4th-order RK4/CK45")
{
    const double gamma = 1.4;
    auto make_smooth_3d = [&](const Grid3D& g) {
        std::vector<double> rho(g.n_phys), ux(g.n_phys), uy(g.n_phys), uz(g.n_phys), P(g.n_phys);
        for (int ix = 0; ix < g.Nx; ++ix) {
            const double x = g.coord_x(ix);
            for (int iy = 0; iy < g.Ny; ++iy) {
                const double y = g.coord_y(iy);
                for (int iz = 0; iz < g.Nz; ++iz) {
                    const double z = g.coord_z(iz);
                    const long long p = (1LL * ix * g.Ny + iy) * g.Nz + iz;
                    rho[p] = 1.0 + 0.15 * std::sin(2.0 * M_PI * x) * std::cos(2.0 * M_PI * y)
                                 + 0.08 * std::cos(2.0 * M_PI * z);
                    ux[p]  = 0.20 + 0.12 * std::sin(2.0 * M_PI * y) * std::cos(2.0 * M_PI * z);
                    uy[p]  = -0.10 + 0.11 * std::cos(2.0 * M_PI * x) * std::sin(2.0 * M_PI * z);
                    uz[p]  = 0.05 + 0.09 * std::sin(2.0 * M_PI * x) * std::cos(2.0 * M_PI * y);
                    P[p]   = (1.0 / gamma) + 0.14 * std::cos(2.0 * M_PI * x)
                                                  * std::sin(2.0 * M_PI * y)
                                                  * std::cos(2.0 * M_PI * z);
                }
            }
        }
        return pack_conserved_to_device(g, gamma, rho, ux, uy, uz, P);
    };

    FFT3D::RealBatchView U_kg_phys;
    bool have_kg = false;
    for (auto form : {ps::SplitForm::KennedyGruber, ps::SplitForm::Conservative}) {
        const int n_cons = g_fast_mode ? 12 : 24;
        auto g = Grid3D::make({n_cons, n_cons, n_cons}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, ps::FilterMode::HouLi);
        Solver3D solver(g, gamma, form, ps::Stepper::CarpenterKennedy45);
        auto U0 = make_smooth_3d(g);
        FFT3D::CplxBatchView U_hat("U_hat", 5, static_cast<size_t>(g.n_hat));
        solver.phys_to_hat(U0, U_hat, 5);

        const auto d0 = solver.compute_diagnostics(U_hat);
        const int nsteps = solver.advance_compressible(U_hat, 0.0, g_fast_mode ? 0.15 : 0.35, 0.20);
        const auto d1 = solver.compute_diagnostics(U_hat);

        FFT3D::RealBatchView U1_phys("U1_phys", 5, static_cast<size_t>(g.n_phys));
        solver.hat_to_phys(U_hat, U1_phys, 5);
        auto U0_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0);
        auto U1_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U1_phys);

        // Verify non-trivial evolution along all 5 conserved fields (prevents dU/dt = 0 false pass)
        for (int c = 0; c < 5; ++c) {
            double max_delta_c = 0.0;
            for (long long p = 0; p < g.n_phys; ++p) {
                max_delta_c = std::max(max_delta_c, std::abs(U1_h(c, p) - U0_h(c, p)));
            }
            CHECK(max_delta_c > 5.0e-3);
        }

        if (!have_kg) {
            U_kg_phys = U1_phys;
            have_kg = true;
        } else {
            // Kennedy-Gruber and direct Conservative forms discretize the same 3D Euler PDE
            // and must agree closely on smooth resolved 3D flow across all 5 components.
            auto U_kg_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U_kg_phys);
            for (int c = 0; c < 5; ++c) {
                double max_form_diff = 0.0;
                for (long long p = 0; p < g.n_phys; ++p) {
                    max_form_diff = std::max(max_form_diff, std::abs(U1_h(c, p) - U_kg_h(c, p)));
                }
                CHECK(max_form_diff < (g_fast_mode ? 2.0e-3 : 2.0e-4));
            }
        }

        CHECK(nsteps > 5);
        const double rel_mass = std::abs(d1.mass - d0.mass) / std::abs(d0.mass);
        const double max_dmom = std::max({std::abs(d1.momentum[0] - d0.momentum[0]),
                                          std::abs(d1.momentum[1] - d0.momentum[1]),
                                          std::abs(d1.momentum[2] - d0.momentum[2])});
        const double rel_etot = std::abs(d1.total_energy - d0.total_energy) / std::abs(d0.total_energy);
        const double rel_ent  = std::abs(d1.entropy - d0.entropy) / std::max(1.0, std::abs(d0.entropy));

        CHECK(rel_mass < 1.0e-13);
        CHECK(max_dmom < 1.0e-13);
        CHECK(rel_etot < 1.0e-13);
        if (!g_fast_mode) {
            CHECK(rel_ent < 1.0e-11);
        }
    }

    // Temporal 4th-order convergence of CK45 and classical RK4 agreement
    const int n_t = g_fast_mode ? 10 : 16;
    auto gt = Grid3D::make({n_t, n_t, 8}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, ps::FilterMode::TwoThirds);
    auto U0_t = make_smooth_3d(gt);
    Solver3D sol_ck(gt, gamma, ps::SplitForm::KennedyGruber, ps::Stepper::CarpenterKennedy45);
    Solver3D sol_rk(gt, gamma, ps::SplitForm::KennedyGruber, ps::Stepper::RK4);

    FFT3D::CplxBatchView U0_hat("U0_hat", 5, static_cast<size_t>(gt.n_hat));
    sol_ck.phys_to_hat(U0_t, U0_hat, 5);

    constexpr double T_rk = 0.08;
    auto run_fixed = [&](Solver3D& s, int n_s) {
        FFT3D::CplxBatchView Uh("Uh", 5, static_cast<size_t>(gt.n_hat));
        Kokkos::deep_copy(Uh, U0_hat);
        s.advance_compressible(Uh, 0.0, T_rk, 0.45, T_rk / static_cast<double>(n_s));
        return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Uh);
    };

    const int n_ref = g_fast_mode ? 80 : 160;
    const auto ref_fine = run_fixed(sol_ck, n_ref);
    const std::vector<int> step_counts = g_fast_mode ? std::vector<int>{10, 20, 40} : std::vector<int>{10, 20, 40};
    std::vector<double> errs;
    for (int ns : step_counts) {
        const auto uh_n = run_fixed(sol_ck, ns);
        double emax = 0.0;
        for (int c = 0; c < 5; ++c) {
            for (long long h = 0; h < gt.n_hat; ++h) {
                emax = std::max(emax, Kokkos::abs(uh_n(c, h) - ref_fine(c, h)));
            }
        }
        errs.push_back(emax);
    }
    const double ord1 = std::log2(errs[0] / errs[1]);
    const double ord2 = std::log2(errs[1] / errs[2]);
    CHECK(ord1 > 3.95);
    CHECK(ord2 > 3.95);

    const auto ck_40 = run_fixed(sol_ck, 40);
    const auto rk_40 = run_fixed(sol_rk, 40);
    double diff_rk = 0.0, norm_ck = 0.0;
    for (int c = 0; c < 5; ++c) {
        for (long long h = 0; h < gt.n_hat; ++h) {
            diff_rk = std::max(diff_rk, Kokkos::abs(ck_40(c, h) - rk_40(c, h)));
            norm_ck = std::max(norm_ck, Kokkos::abs(ck_40(c, h)));
        }
    }
    CHECK((diff_rk / norm_ck) < 1.0e-9);
}

// ============================================================================
// 3. Exponential Spectral Convergence + 2D/3D Yee Isentropic Vortex Benchmark
// ============================================================================
TEST_CASE("Exponential spectral spatial convergence (>8th-order to 1e-12) and 2D/3D Yee vortex at t=10")
{
    const double gamma = 1.4;

    // 3a. 3D diagonal smooth entropy wave: exponential convergence N = 8 -> 16 -> 32 to < 1e-12
    auto run_entropy_wave = [&](int N) {
        auto g = Grid3D::make({N, N, N}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, ps::FilterMode::None);
        Solver3D solver(g, gamma, ps::SplitForm::KennedyGruber, ps::Stepper::CarpenterKennedy45);
        const double vx = 0.7, vy = -0.4, vz = 0.3;
        std::vector<double> rho(g.n_phys), ux(g.n_phys, vx), uy(g.n_phys, vy), uz(g.n_phys, vz), P(g.n_phys, 1.0 / gamma);
        for (int ix = 0; ix < N; ++ix) {
            const double x = g.coord_x(ix);
            for (int iy = 0; iy < N; ++iy) {
                const double y = g.coord_y(iy);
                for (int iz = 0; iz < N; ++iz) {
                    const double z = g.coord_z(iz);
                    const double ph = 2.0 * M_PI * (x + y + z);
                    rho[(1LL * ix * N + iy) * N + iz] = 1.0 + 0.15 * std::exp(std::cos(ph) - 1.0);
                }
            }
        }
        auto U0 = pack_conserved_to_device(g, gamma, rho, ux, uy, uz, P);
        FFT3D::CplxBatchView U_hat("U_hat", 5, static_cast<size_t>(g.n_hat));
        solver.phys_to_hat(U0, U_hat, 5);
        solver.advance_compressible(U_hat, 0.0, 0.25, 0.45, 1.0e-3);
        FFT3D::RealBatchView U1("U1", 5, static_cast<size_t>(g.n_phys));
        solver.hat_to_phys(U_hat, U1, 5);
        auto U1_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U1);

        double max_err = 0.0;
        for (int ix = 0; ix < N; ++ix) {
            const double x = g.coord_x(ix);
            for (int iy = 0; iy < N; ++iy) {
                const double y = g.coord_y(iy);
                for (int iz = 0; iz < N; ++iz) {
                    const double z = g.coord_z(iz);
                    const double ph = 2.0 * M_PI * ((x - vx * 0.25) + (y - vy * 0.25) + (z - vz * 0.25));
                    const double rho_ex = 1.0 + 0.15 * std::exp(std::cos(ph) - 1.0);
                    max_err = std::max(max_err, std::abs(U1_h(0, (1LL * ix * N + iy) * N + iz) - rho_ex));
                }
            }
        }
        return max_err;
    };

    const double e8  = run_entropy_wave(8);
    const double e16 = run_entropy_wave(16);
    CHECK(e8 > 1.0e-5);
    CHECK(e16 < 1.0e-8);
    CHECK(std::log2(e8 / e16) > 8.0);
    if (!g_fast_mode) {
        const double e32 = run_entropy_wave(32);
        CHECK(e32 < 1.0e-12);
        CHECK(std::log2(e16 / e32) > 10.0);
    }

    if (!g_fast_mode) {
        // 3b. Smooth C^infinity Gaussian isentropic vortex on [-10, 10)^2 (beta = 2.5, t = 1.0):
        //     verify exponential spectral convergence across N = 16 -> 32 -> 64 -> 96 down to < 2e-12
        auto run_cinf_vortex = [&](int N) {
            auto g = Grid3D::make({N, N, 1}, {20.0, 20.0, 1.0}, {-10.0, -10.0, 0.0}, ps::FilterMode::None);
            Solver3D solver(g, gamma, ps::SplitForm::KennedyGruber, ps::Stepper::CarpenterKennedy45);
            std::vector<double> rho0, ux0, uy0, uz0, P0;
            init_yee_vortex_host(g, gamma, 2.5, 0.0, 0.0, rho0, ux0, uy0, uz0, P0);
            auto U0 = pack_conserved_to_device(g, gamma, rho0, ux0, uy0, uz0, P0);
            FFT3D::CplxBatchView U_hat("U_hat", 5, static_cast<size_t>(g.n_hat));
            solver.phys_to_hat(U0, U_hat, 5);
            solver.advance_compressible(U_hat, 0.0, 1.0, 0.45);
            FFT3D::RealBatchView U1("U1", 5, static_cast<size_t>(g.n_phys));
            solver.hat_to_phys(U_hat, U1, 5);
            auto U1_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U1);
            double l1 = 0.0;
            for (long long p = 0; p < g.n_phys; ++p) {
                l1 += std::abs(U1_h(0, p) - rho0[p]);
            }
            return l1 / static_cast<double>(g.n_phys);
        };

        const double v16 = run_cinf_vortex(16);
        const double v32 = run_cinf_vortex(32);
        const double v64 = run_cinf_vortex(64);
        const double v96 = run_cinf_vortex(96);
        std::printf("    [metric] C^inf Gaussian vortex [-10,10)^2 L1(rho): N=16:%.3e N=32:%.3e N=64:%.3e N=96:%.3e\n",
                    v16, v32, v64, v96);
        CHECK(std::log2(v16 / v32) > 4.5);
        CHECK(std::log2(v32 / v64) > 8.0);
        CHECK(std::log2(v64 / v96) / std::log2(96.0 / 64.0) > 15.0);
        CHECK(v64 < 2.0e-8);
        CHECK(v96 < 2.0e-12);

        // 3c. Yee Isentropic Vortex (beta = 5, gamma = 1.4, t = 10.0) on [-5, 5)^2 and [-5, 5)^2 x [0, 2.5):
        //     Reproduces `euler_3d` periodic boundary-cusp benchmark L1(rho) ~ 1.8388e-7 at N = 64
        //     and confirms 3D (64, 64, 16) matches 2D (64, 64, 1).
        auto run_yee = [&](std::array<int, 3> shape, double T_end) {
            auto g = Grid3D::make(shape, {10.0, 10.0, 2.5}, {-5.0, -5.0, 0.0}, ps::FilterMode::HouLi);
            Solver3D solver(g, gamma, ps::SplitForm::KennedyGruber, ps::Stepper::CarpenterKennedy45);
            std::vector<double> rho0, ux0, uy0, uz0, P0;
            init_yee_vortex_host(g, gamma, 5.0, 0.0, 0.0, rho0, ux0, uy0, uz0, P0);
            auto U0 = pack_conserved_to_device(g, gamma, rho0, ux0, uy0, uz0, P0);
            FFT3D::CplxBatchView U_hat("U_hat", 5, static_cast<size_t>(g.n_hat));
            solver.phys_to_hat(U0, U_hat, 5);
            solver.advance_compressible(U_hat, 0.0, T_end, 0.45);
            FFT3D::RealBatchView U1("U1", 5, static_cast<size_t>(g.n_phys));
            solver.hat_to_phys(U_hat, U1, 5);
            auto U1_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U1);
            std::vector<double> rho_out(g.n_phys);
            double l1 = 0.0;
            for (long long p = 0; p < g.n_phys; ++p) {
                rho_out[p] = U1_h(0, p);
                l1 += std::abs(rho_out[p] - rho0[p]);
            }
            return std::make_pair(l1 / static_cast<double>(g.n_phys), rho_out);
        };

        const auto [yee_l1_64_2d, rho_64_2d] = run_yee({64, 64, 1}, 10.0);
        const auto [yee_l1_64_3d, rho_64_3d] = run_yee({64, 64, 16}, 10.0);
        const auto [yee_l1_32_3d, rho_32_3d] = run_yee({32, 32, 8}, 10.0);
        std::printf("    [metric] Yee t=10 L1(rho): 64x64x1=%.6e, 64x64x16=%.6e, 32x32x8=%.6e\n",
                    yee_l1_64_2d, yee_l1_64_3d, yee_l1_32_3d);

        CHECK_CLOSE(yee_l1_64_2d, 1.838844356e-7, 1.0e-9);
        CHECK(yee_l1_32_3d > yee_l1_64_3d * 10.0);
        CHECK_CLOSE(yee_l1_64_3d, yee_l1_64_2d, 1.0e-9);
    }

    {
        const int n_xy = g_fast_mode ? 24 : 64;
        const int n_z  = g_fast_mode ? 8  : 16;
        auto g2 = Grid3D::make({n_xy, n_xy, 1},   {10.0, 10.0, 2.5}, {-5.0, -5.0, 0.0}, ps::FilterMode::HouLi);
        auto g3 = Grid3D::make({n_xy, n_xy, n_z}, {10.0, 10.0, 2.5}, {-5.0, -5.0, 0.0}, ps::FilterMode::HouLi);
        Solver3D s2(g2, gamma, ps::SplitForm::KennedyGruber, ps::Stepper::CarpenterKennedy45);
        Solver3D s3(g3, gamma, ps::SplitForm::KennedyGruber, ps::Stepper::CarpenterKennedy45);
        std::vector<double> r2, ux2, uy2, uz2, p2, r3, ux3, uy3, uz3, p3;
        init_yee_vortex_host(g2, gamma, 5.0, 0.0, 0.0, r2, ux2, uy2, uz2, p2);
        init_yee_vortex_host(g3, gamma, 5.0, 0.0, 0.0, r3, ux3, uy3, uz3, p3);
        FFT3D::CplxBatchView Uh2("Uh2", 5, static_cast<size_t>(g2.n_hat));
        FFT3D::CplxBatchView Uh3("Uh3", 5, static_cast<size_t>(g3.n_hat));
        s2.phys_to_hat(pack_conserved_to_device(g2, gamma, r2, ux2, uy2, uz2, p2), Uh2, 5);
        s3.phys_to_hat(pack_conserved_to_device(g3, gamma, r3, ux3, uy3, uz3, p3), Uh3, 5);
        s2.advance_compressible(Uh2, 0.0, g_fast_mode ? 0.1 : 0.5, 0.45, 0.025);
        s3.advance_compressible(Uh3, 0.0, g_fast_mode ? 0.1 : 0.5, 0.45, 0.025);
        FFT3D::RealBatchView Up2("Up2", 5, static_cast<size_t>(g2.n_phys));
        FFT3D::RealBatchView Up3("Up3", 5, static_cast<size_t>(g3.n_phys));
        s2.hat_to_phys(Uh2, Up2, 5);
        s3.hat_to_phys(Uh3, Up3, 5);
        auto h2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Up2);
        auto h3 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Up3);
        double max_z_diff = 0.0;
        for (int ix = 0; ix < n_xy; ++ix) {
            for (int iy = 0; iy < n_xy; ++iy) {
                const double ref2d = h2(0, ix * n_xy + iy);
                for (int iz = 0; iz < n_z; ++iz) {
                    max_z_diff = std::max(max_z_diff, std::abs(h3(0, (ix * n_xy + iy) * n_z + iz) - ref2d));
                }
            }
        }
        CHECK(max_z_diff < 1.0e-14);
    }
}

// ============================================================================
// 4. 3D Compressible vs. Incompressible ABC Beltrami Flow (N = 32^3, t = 0.5)
// ============================================================================
TEST_CASE("3D ABC Beltrami flow: incompressible exact eigenmode (<1e-14) & compressible parity with euler_3d")
{
    const int N = g_fast_mode ? 16 : 32;
    constexpr double gamma = 1.4;
    constexpr double v0 = 0.05;
    constexpr double rho0 = 1.0;
    constexpr double P0 = rho0 / gamma;
    const double A = v0 / std::sqrt(3.0);
    const double B = A, C = A;
    constexpr double k = 2.0 * M_PI;

    auto g_inc  = Grid3D::make({N, N, N}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, ps::FilterMode::TwoThirds);
    auto g_comp = Grid3D::make({N, N, N}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0}, ps::FilterMode::HouLi);

    Solver3D sol_inc(g_inc, gamma, ps::SplitForm::KennedyGruber, ps::Stepper::CarpenterKennedy45);
    Solver3D sol_comp(g_comp, gamma, ps::SplitForm::KennedyGruber, ps::Stepper::CarpenterKennedy45);

    std::vector<double> rho_ic(g_comp.n_phys, rho0), ux_ic(g_comp.n_phys), uy_ic(g_comp.n_phys), uz_ic(g_comp.n_phys), p_ic(g_comp.n_phys);
    FFT3D::RealBatchView u0_inc_dev("u0_inc_dev", 3, static_cast<size_t>(g_inc.n_phys));
    auto u0_inc_h = Kokkos::create_mirror_view(u0_inc_dev);

    for (int ix = 0; ix < N; ++ix) {
        const double x = g_comp.coord_x(ix);
        for (int iy = 0; iy < N; ++iy) {
            const double y = g_comp.coord_y(iy);
            for (int iz = 0; iz < N; ++iz) {
                const double z = g_comp.coord_z(iz);
                const long long p = (1LL * ix * N + iy) * N + iz;
                const double vx = A * std::sin(k * z) + C * std::cos(k * y);
                const double vy = B * std::sin(k * x) + A * std::cos(k * z);
                const double vz = C * std::sin(k * y) + B * std::cos(k * x);
                ux_ic[p] = vx;
                uy_ic[p] = vy;
                uz_ic[p] = vz;
                p_ic[p]  = P0 - 0.5 * rho0 * (vx * vx + vy * vy + vz * vz);
                u0_inc_h(0, p) = vx;
                u0_inc_h(1, p) = vy;
                u0_inc_h(2, p) = vz;
            }
        }
    }
    Kokkos::deep_copy(u0_inc_dev, u0_inc_h);

    // 4a. Incompressible solver holds Beltrami eigenmode (u x omega = grad(...)) to < 1e-14
    FFT3D::CplxBatchView u_hat_inc("u_hat_inc", 3, static_cast<size_t>(g_inc.n_hat));
    sol_inc.vel_phys_to_inc_hat(u0_inc_dev, u_hat_inc);
    sol_inc.advance_incompressible(u_hat_inc, 0.0, 0.5, 0.5);

    const double max_div = sol_inc.max_divergence_incompressible(u_hat_inc);
    CHECK(max_div < 1.0e-14);

    FFT3D::RealBatchView u_inc_fin("u_inc_fin", 3, static_cast<size_t>(g_inc.n_phys));
    sol_inc.hat_to_phys(u_hat_inc, u_inc_fin, 3);
    auto u_inc_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u_inc_fin);

    FFT3D::CplxBatchView p_hat_inc("p_hat_inc", 1, static_cast<size_t>(g_inc.n_hat));
    FFT3D::RealBatchView p_fluct_dev("p_fluct_dev", 1, static_cast<size_t>(g_inc.n_phys));
    FFT3D::RealBatchView p_phys_inc("p_phys_inc", 1, static_cast<size_t>(g_inc.n_phys));
    sol_inc.recover_pressure_incompressible(u_hat_inc, p_hat_inc, p_fluct_dev, rho0, 0.0);
    sol_inc.recover_pressure_incompressible(u_hat_inc, p_hat_inc, p_phys_inc, rho0, P0);
    auto p_fluct_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_fluct_dev);
    auto p_inc_h   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_phys_inc);

    double mean_neg_ke = 0.0;
    std::vector<double> neg_ke(g_inc.n_phys);
    for (long long p = 0; p < g_inc.n_phys; ++p) {
        neg_ke[p] = -0.5 * rho0 * (ux_ic[p] * ux_ic[p] + uy_ic[p] * uy_ic[p] + uz_ic[p] * uz_ic[p]);
        mean_neg_ke += neg_ke[p];
    }
    mean_neg_ke /= static_cast<double>(g_inc.n_phys);

    double max_beltrami_err = 0.0, max_pfluct_err = 0.0, max_p_err = 0.0;
    for (long long p = 0; p < g_inc.n_phys; ++p) {
        const double dv = std::sqrt(std::pow(u_inc_h(0, p) - ux_ic[p], 2) +
                                    std::pow(u_inc_h(1, p) - uy_ic[p], 2) +
                                    std::pow(u_inc_h(2, p) - uz_ic[p], 2));
        max_beltrami_err = std::max(max_beltrami_err, dv);
        const double pfluct_ex = neg_ke[p] - mean_neg_ke;
        max_pfluct_err = std::max(max_pfluct_err, std::abs(p_fluct_h(0, p) - pfluct_ex));
        max_p_err      = std::max(max_p_err,      std::abs(p_inc_h(0, p) - (P0 + pfluct_ex)));
    }
    if (!g_fast_mode) {
        std::printf("    [metric] ABC inc: max|div u|=%.3e, max|du|=%.3e, max|dp_fluct|=%.3e, max|dP|=%.3e\n",
                    max_div, max_beltrami_err, max_pfluct_err, max_p_err);
    }
    CHECK(max_beltrami_err < 1.0e-14);
    CHECK(max_pfluct_err   < 1.0e-14);
    CHECK(max_p_err        < 5.0e-14);

    // Also cross-check Taylor-Green analytic Poisson pressure recovery
    {
        FFT3D::RealBatchView utg_dev("utg_dev", 3, static_cast<size_t>(g_inc.n_phys));
        auto utg_h = Kokkos::create_mirror_view(utg_dev);
        std::vector<double> ptg_ex(g_inc.n_phys);
        double ptg_mean = 0.0;
        for (int ix = 0; ix < N; ++ix) {
            const double x = g_inc.coord_x(ix);
            for (int iy = 0; iy < N; ++iy) {
                const double y = g_inc.coord_y(iy);
                for (int iz = 0; iz < N; ++iz) {
                    const double z = g_inc.coord_z(iz);
                    const long long p = (1LL * ix * N + iy) * N + iz;
                    utg_h(0, p) =  v0 * std::sin(k * x) * std::cos(k * y) * std::cos(k * z);
                    utg_h(1, p) = -v0 * std::cos(k * x) * std::sin(k * y) * std::cos(k * z);
                    utg_h(2, p) = 0.0;
                    ptg_ex[p] = (v0 * v0 / 16.0) * (std::cos(2.0 * k * x) + std::cos(2.0 * k * y)) * (std::cos(2.0 * k * z) + 2.0);
                    ptg_mean += ptg_ex[p];
                }
            }
        }
        ptg_mean /= static_cast<double>(g_inc.n_phys);
        Kokkos::deep_copy(utg_dev, utg_h);
        FFT3D::CplxBatchView utg_hat("utg_hat", 3, static_cast<size_t>(g_inc.n_hat));
        sol_inc.vel_phys_to_inc_hat(utg_dev, utg_hat);
        sol_inc.recover_pressure_incompressible(utg_hat, p_hat_inc, p_phys_inc, 1.0, 0.0);
        auto ptg_num = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p_phys_inc);
        double max_tg_p = 0.0;
        double ke0_tg = 0.0;
        for (long long p = 0; p < g_inc.n_phys; ++p) {
            max_tg_p = std::max(max_tg_p, std::abs(ptg_num(0, p) - (ptg_ex[p] - ptg_mean)));
            ke0_tg += 0.5 * (utg_h(0, p) * utg_h(0, p) + utg_h(1, p) * utg_h(1, p) + utg_h(2, p) * utg_h(2, p));
        }
        CHECK(max_tg_p < 1.0e-14);

        // Evolve unsteady 3D Taylor-Green vortex in incompressible solver with both CK45 and RK4:
        // verifies adaptive CFL umax == v0, 3D Leray-projected vortex stretching generates uz != 0
        // from uz(0) = 0, preserves div(u) = 0 and kinetic energy, and CK45 vs RK4 4th-order accuracy.
        FFT3D::CplxBatchView du_tg_tmp("du_tg_tmp", 3, static_cast<size_t>(g_inc.n_hat));
        const double umax_tg = sol_inc.rhs_incompressible(utg_hat, du_tg_tmp);
        CHECK_CLOSE(umax_tg, v0, 1.0e-12);

        FFT3D::CplxBatchView utg_cfl("utg_cfl", 3, static_cast<size_t>(g_inc.n_hat));
        Kokkos::deep_copy(utg_cfl, utg_hat);
        const int nsteps_tg_cfl = sol_inc.advance_incompressible(utg_cfl, 0.0, 0.5, 0.10);
        CHECK(nsteps_tg_cfl >= 3);

        // Coarse-step accuracy check distinguishing 5-stage CK45 from 4-stage classical RK4
        FFT3D::CplxBatchView utg_ref("utg_ref", 3, static_cast<size_t>(g_inc.n_hat));
        FFT3D::CplxBatchView utg_ck_c("utg_ck_c", 3, static_cast<size_t>(g_inc.n_hat));
        FFT3D::CplxBatchView utg_rk_c("utg_rk_c", 3, static_cast<size_t>(g_inc.n_hat));
        Kokkos::deep_copy(utg_ref, utg_hat);
        Kokkos::deep_copy(utg_ck_c, utg_hat);
        Kokkos::deep_copy(utg_rk_c, utg_hat);

        Solver3D sol_inc_rk(g_inc, gamma, ps::SplitForm::KennedyGruber, ps::Stepper::RK4);
        sol_inc.advance_incompressible(utg_ref, 0.0, 1.6, 0.5, 0.10);
        sol_inc.advance_incompressible(utg_ck_c, 0.0, 1.6, 0.5, 0.80);
        sol_inc_rk.advance_incompressible(utg_rk_c, 0.0, 1.6, 0.5, 0.80);

        auto ref_h_inc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), utg_ref);
        auto ck_c_h    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), utg_ck_c);
        auto rk_c_h    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), utg_rk_c);
        double err_ck_inc = 0.0, err_rk_inc = 0.0;
        for (int d = 0; d < 3; ++d) {
            for (long long h = 0; h < g_inc.n_hat; ++h) {
                err_ck_inc = std::max(err_ck_inc, Kokkos::abs(ck_c_h(d, h) - ref_h_inc(d, h)));
                err_rk_inc = std::max(err_rk_inc, Kokkos::abs(rk_c_h(d, h) - ref_h_inc(d, h)));
            }
        }
        // 5-stage CK45 has strictly smaller error constant than 4-stage RK4 at large dt = 0.8
        CHECK(err_ck_inc < 0.85 * err_rk_inc);

        FFT3D::CplxBatchView utg_hat_rk("utg_hat_rk", 3, static_cast<size_t>(g_inc.n_hat));
        Kokkos::deep_copy(utg_hat_rk, utg_hat);
        sol_inc.advance_incompressible(utg_hat, 0.0, 0.4, 0.5, 0.02);
        sol_inc_rk.advance_incompressible(utg_hat_rk, 0.0, 0.4, 0.5, 0.02);

        CHECK(sol_inc.max_divergence_incompressible(utg_hat) < 1.0e-14);
        FFT3D::RealBatchView utg_fin_ck("utg_fin_ck", 3, static_cast<size_t>(g_inc.n_phys));
        FFT3D::RealBatchView utg_fin_rk("utg_fin_rk", 3, static_cast<size_t>(g_inc.n_phys));
        sol_inc.hat_to_phys(utg_hat, utg_fin_ck, 3);
        sol_inc_rk.hat_to_phys(utg_hat_rk, utg_fin_rk, 3);
        auto utg_ck_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), utg_fin_ck);
        auto utg_rk_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), utg_fin_rk);

        double ke1_tg = 0.0, max_uz_tg = 0.0, max_ck_rk_inc = 0.0;
        for (long long p = 0; p < g_inc.n_phys; ++p) {
            ke1_tg += 0.5 * (utg_ck_h(0, p) * utg_ck_h(0, p) +
                             utg_ck_h(1, p) * utg_ck_h(1, p) +
                             utg_ck_h(2, p) * utg_ck_h(2, p));
            max_uz_tg = std::max(max_uz_tg, std::abs(utg_ck_h(2, p)));
            for (int d = 0; d < 3; ++d) {
                max_ck_rk_inc = std::max(max_ck_rk_inc, std::abs(utg_ck_h(d, p) - utg_rk_h(d, p)));
            }
        }
        CHECK(std::abs(ke1_tg - ke0_tg) / ke0_tg < 1.0e-11);
        CHECK(max_uz_tg > 1.0e-6);
        CHECK(max_ck_rk_inc < 1.0e-9);
    }

    // 4b. Compressible ABC Beltrami flow (KennedyGruber + HouLi, cfl = 0.45, t = 0.5):
    //     Match Python/JAX `euler_3d` reference numbers:
    //       L1(|v_comp - v_inc|) = 7.683423e-6
    //       L1(|rho - 1|)        = 1.133416e-4
    auto U0_comp = pack_conserved_to_device(g_comp, gamma, rho_ic, ux_ic, uy_ic, uz_ic, p_ic);
    FFT3D::CplxBatchView U_hat_comp("U_hat_comp", 5, static_cast<size_t>(g_comp.n_hat));
    sol_comp.phys_to_hat(U0_comp, U_hat_comp, 5);
    sol_comp.advance_compressible(U_hat_comp, 0.0, g_fast_mode ? 0.15 : 0.5, 0.45);

    FFT3D::RealBatchView U_comp_fin("U_comp_fin", 5, static_cast<size_t>(g_comp.n_phys));
    sol_comp.hat_to_phys(U_hat_comp, U_comp_fin, 5);
    auto U_comp_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U_comp_fin);

    double sum_dv = 0.0, sum_drho = 0.0;
    for (long long p = 0; p < g_comp.n_phys; ++p) {
        const double r = U_comp_h(0, p);
        const double vx = U_comp_h(1, p) / r;
        const double vy = U_comp_h(2, p) / r;
        const double vz = U_comp_h(3, p) / r;
        const double dv = std::sqrt(std::pow(vx - u_inc_h(0, p), 2) +
                                    std::pow(vy - u_inc_h(1, p), 2) +
                                    std::pow(vz - u_inc_h(2, p), 2));
        sum_dv   += dv;
        sum_drho += std::abs(r - 1.0);
    }
    const double l1_dv   = sum_dv / static_cast<double>(g_comp.n_phys);
    const double l1_drho = sum_drho / static_cast<double>(g_comp.n_phys);
    if (!g_fast_mode) {
        std::printf("    [metric] ABC comp vs inc (N=32^3, t=0.5): L1(|v_c - v_i|)=%.6e, L1(|rho - 1|)=%.6e\n",
                    l1_dv, l1_drho);
        CHECK_CLOSE(l1_dv,   7.68342336e-6, 1.0e-9);
        CHECK_CLOSE(l1_drho, 1.13341579e-4, 1.0e-8);
    } else {
        CHECK(l1_dv < 5.0e-5 && l1_dv > 1.0e-7);
        CHECK(l1_drho < 5.0e-4 && l1_drho > 1.0e-6);
    }
}

// ============================================================================
// 5. Off-Grid Particle Evaluators (Exact Fourier & 6th-Order B-Spline)
// ============================================================================
TEST_CASE("Off-grid Fourier summation (<1e-14) and 6th-order B-spline interpolation (<1e-11)")
{
    const int n_og = g_fast_mode ? 16 : 32;
    auto g = Grid3D::make({n_og, n_og, n_og}, {1.0, 1.0, 1.0}, {-0.2, 0.1, -0.3}, ps::FilterMode::None);
    FFT3D fft({g.Nx, g.Ny, g.Nz}, 2);

    auto f_exact = [](double x, double y, double z) -> std::array<double, 2> {
        const double v0 = 1.0 + 0.25 * std::sin(2.0 * M_PI * x) * std::cos(4.0 * M_PI * y) * std::cos(2.0 * M_PI * z)
                              + 0.15 * std::cos(2.0 * M_PI * (x - 2.0 * y + z));
        const double v1 = -0.3 + 0.20 * std::cos(4.0 * M_PI * x + 2.0 * M_PI * z);
        return {v0, v1};
    };

    FFT3D::RealBatchView f_dev("f_dev", 2, static_cast<size_t>(g.n_phys));
    auto f_h = Kokkos::create_mirror_view(f_dev);
    for (int ix = 0; ix < g.Nx; ++ix) {
        for (int iy = 0; iy < g.Ny; ++iy) {
            for (int iz = 0; iz < g.Nz; ++iz) {
                const auto vals = f_exact(g.coord_x(ix), g.coord_y(iy), g.coord_z(iz));
                const long long p = (1LL * ix * g.Ny + iy) * g.Nz + iz;
                f_h(0, p) = vals[0];
                f_h(1, p) = vals[1];
            }
        }
    }
    Kokkos::deep_copy(f_dev, f_h);

    FFT3D::CplxBatchView fh_dev("fh_dev", 2, static_cast<size_t>(g.n_hat));
    fft.rfftn_batch(f_dev, fh_dev, 2);

    constexpr int N_Q = 96;
    Kokkos::View<double* [3], Kokkos::LayoutRight, ExecSpace> q_dev("q_dev", N_Q);
    auto q_h = Kokkos::create_mirror_view(q_dev);
    std::mt19937_64 rng(20261221ULL);
    std::uniform_real_distribution<double> dist(-0.5, 1.2); // intentionally tests periodic wrap outside [x0, x0+L)
    for (int q = 0; q < N_Q; ++q) {
        q_h(q, 0) = dist(rng);
        q_h(q, 1) = dist(rng);
        q_h(q, 2) = dist(rng);
    }
    Kokkos::deep_copy(q_dev, q_h);

    Kokkos::View<const double* [3], Kokkos::LayoutRight, ExecSpace> q_const = q_dev;
    Kokkos::View<double**, Kokkos::LayoutRight, ExecSpace> out_ft("out_ft", 2, N_Q);
    Kokkos::View<double**, Kokkos::LayoutRight, ExecSpace> out_bs2("out_bs2", 2, N_Q);
    Kokkos::View<double**, Kokkos::LayoutRight, ExecSpace> out_bs4("out_bs4", 2, N_Q);

    ps::evaluate_fourier_offgrid<ExecSpace>(fh_dev, g, q_const, out_ft, 2);

    ps::Bspline6OffGridInterpolator<ExecSpace> bs2(fh_dev, g, 2, 2);
    ps::Bspline6OffGridInterpolator<ExecSpace> bs4(fh_dev, g, 2, 4);
    bs2.evaluate(q_const, out_bs2);
    bs4.evaluate(q_const, out_bs4);

    auto ft_h  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_ft);
    auto bs2_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_bs2);
    auto bs4_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out_bs4);

    double err_ft = 0.0, err_bs2 = 0.0, err_bs4 = 0.0;
    for (int q = 0; q < N_Q; ++q) {
        const auto ex = f_exact(q_h(q, 0), q_h(q, 1), q_h(q, 2));
        for (int c = 0; c < 2; ++c) {
            err_ft  = std::max(err_ft,  std::abs(ft_h(c, q)  - ex[c]));
            err_bs2 = std::max(err_bs2, std::abs(bs2_h(c, q) - ex[c]));
            err_bs4 = std::max(err_bs4, std::abs(bs4_h(c, q) - ex[c]));
        }
    }
    CHECK(err_ft < 1.0e-14);
    if (!g_fast_mode) {
        CHECK(err_bs2 < 5.0e-9);
        CHECK(err_bs4 < 5.0e-11);
    } else {
        CHECK(err_bs2 < 5.0e-7);
        CHECK(err_bs4 < 1.0e-8);
    }
    CHECK(err_bs4 < err_bs2 * 0.03);
}

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--fast") {
            g_fast_mode = true;
        }
    }
    Kokkos::ScopeGuard kokkos_guard(argc, argv);
    const auto t0 = std::chrono::steady_clock::now();
    int total_failures = 0;
    for (auto& tc : test_registry()) {
        check_fail_count() = 0;
        check_pass_count() = 0;
        tc.func();
        const int f = check_fail_count(), p = check_pass_count();
        if (f > 0) {
            std::fprintf(stderr, "FAIL: %s (%d/%d checks passed)\n", tc.name, p, p + f);
            total_failures += f;
        } else {
            std::fprintf(stdout, "  ok: %s (%d checks)\n", tc.name, p);
        }
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (total_failures > 0) {
        std::fprintf(stderr, "\n%d check(s) FAILED (%.3f s)\n", total_failures, elapsed);
        return 1;
    }
    std::fprintf(stdout, "\nAll %zu test(s) passed in %.3f s.\n", test_registry().size(), elapsed);
    return 0;
}
