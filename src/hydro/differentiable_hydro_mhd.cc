#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h" /* MUST precede allvars.h for GPU_OBJS TUs */
#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef HYDRO_DIFFERENTIABLE
#include "differentiable_hydro_mhd.h"

namespace {

using gizmo_diff::CartesianDiffSolver;
using gizmo_diff::CartesianGridSpec;
using gizmo_diff::CartesianStepTape;
using gizmo_diff::DiffConfig;
using gizmo_diff::DtMode;
using gizmo_diff::FeedbackConfig;
using gizmo_diff::FeedbackParams;
using gizmo_diff::GravityConfig;

static bool g_diff_initialized = false;
static std::vector<double> g_diff_step_dts;

static DiffConfig make_diff_config_from_all(void)
{
    DiffConfig cfg;
    cfg.gamma = GAMMA_DEFAULT;
    cfg.dim = (NUMDIMS == 3) ? 3 : 2;
#ifdef MAGNETIC
    cfg.mhd = true;
    cfg.use_hlld = true;
    cfg.powell_source = true;
    cfg.dedner_damping = true;
#else
    cfg.mhd = false;
    cfg.use_hllc = true;
#endif
#ifdef HYDRO_MESHLESS_FINITE_MASS
    cfg.mfm_lagrangian = true;
#else
    cfg.mfm_lagrangian = false;
#endif
    cfg.limiter_mode = (All.DiffLimiterMode >= 0 && All.DiffLimiterMode <= 2) ? All.DiffLimiterMode : 1;
    cfg.smooth_riemann_eps = (All.DiffSmoothRiemannEps > 0.0) ? All.DiffSmoothRiemannEps : 0.0;
    cfg.smooth_cfl_beta = (All.DiffSmoothCflBeta > 0.0) ? All.DiffSmoothCflBeta : 0.0;
    cfg.cfl = (All.CourantFac > 0.0) ? All.CourantFac : 0.3;
    cfg.dt_mode = (All.DiffDtMode == 2) ? DtMode::AdaptiveDiff
                : ((All.DiffDtMode == 1) ? DtMode::AdaptiveStopGrad : DtMode::Fixed);
    return cfg;
}

static std::vector<double> read_raw_f64(const std::string& path, size_t count)
{
    std::vector<double> buf(count);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count * sizeof(double)));
    return buf;
}

static void write_raw_f64(const std::string& path, const std::vector<double>& buf)
{
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(double)));
}

static double wall_ms_now(void)
{
    Kokkos::fence();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

void gizmo_diff_init(void)
{
    if (g_diff_initialized) return;
    g_diff_initialized = true;
    g_diff_step_dts.clear();
    if (ThisTask == 0) {
        const DiffConfig cfg = make_diff_config_from_all();
        printf("HYDRO_DIFFERENTIABLE initialized: dim=%d mhd=%d limiter=%d dt_mode=%d smooth_riemann_eps=%.3g revolve_snaps=%d\n",
               cfg.dim, cfg.mhd ? 1 : 0, cfg.limiter_mode, static_cast<int>(cfg.dt_mode),
               cfg.smooth_riemann_eps, All.DiffRevolveSnapshots);
        fflush(stdout);
    }
}

void gizmo_diff_record_step_hook(double dt)
{
    if (!g_diff_initialized) gizmo_diff_init();
    g_diff_step_dts.push_back(dt);
}

void gizmo_diff_cooling_hook(int n_active, double dt)
{
    (void)n_active;
    (void)dt;
    /* Placeholder host hook ensuring operator-split differentiable cooling/feedback
     * synchronization stays outside device kernels (zero bare All.* in device code). */
}

void gizmo_diff_finalize(void)
{
    if (!g_diff_initialized) return;
    if (ThisTask == 0) {
        printf("HYDRO_DIFFERENTIABLE finalized after %zu recorded steps.\n", g_diff_step_dts.size());
        fflush(stdout);
    }
    g_diff_step_dts.clear();
    g_diff_initialized = false;
}

#ifdef HYDRO_DIFFERENTIABLE_SERVE
/* Interactive rollout server matching luna-cpp/src/examples/rollout.cpp's protocol:
 *   forward  <U0_in> <final_out>
 *   adjoint  <bars_in> <U0bar_out>
 *   tangent  <U0_in> <dU0_in> <dU_out>
 *   cfl      <U0_in>
 *   geometry <geom_out>
 *   memory
 *   quit
 */
void gizmo_diff_serve_loop(void)
{
    if (ThisTask != 0) return;

    const DiffConfig cfg = make_diff_config_from_all();
    CartesianGridSpec grid;
    grid.nx = (All.DiffGridNx > 0) ? All.DiffGridNx : 64;
    grid.ny = (All.DiffGridNy > 0) ? All.DiffGridNy : 64;
    grid.nz = (cfg.dim == 3 && All.DiffGridNz > 0) ? All.DiffGridNz : 1;
    grid.Lx = (All.BoxSize > 0.0) ? All.BoxSize : 1.0;
    grid.Ly = grid.Lx * ((double)grid.ny / (double)grid.nx);
    grid.Lz = (cfg.dim == 3) ? (grid.Lx * ((double)grid.nz / (double)grid.nx)) : 1.0;

    GravityConfig gcfg;
#ifndef SELFGRAVITY_OFF
    gcfg.enabled = (All.G > 0.0);
    gcfg.G = All.G;
#endif
    FeedbackConfig fcfg;
    FeedbackParams fparams;

    CartesianDiffSolver solver(grid, cfg, gcfg, fcfg, fparams);
    const int nc = grid.ncells();
    const int nv = solver.nvar();
    const int steps = (All.DiffRolloutSteps > 0) ? All.DiffRolloutSteps : 32;
    const double dt_fixed = (All.MaxSizeTimestep > 0.0) ? All.MaxSizeTimestep : 1e-3;
    const int max_snaps = (All.DiffRevolveSnapshots > 0) ? All.DiffRevolveSnapshots : 0;

    Kokkos::View<double**> U0("srv_U0", nc, nv), UK("srv_UK", nc, nv);
    std::vector<CartesianStepTape> last_tapes;

    std::string line;
    std::cout.precision(17);
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd, a, b, c_path;
        in >> cmd >> a >> b >> c_path;
        if (cmd.empty() || cmd == "quit") break;

        if (cmd == "forward") {
            const auto raw = read_raw_f64(a, static_cast<size_t>(nc) * nv);
            auto hU = Kokkos::create_mirror_view(U0);
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) hU(i, v) = raw[i * nv + v];
            Kokkos::deep_copy(U0, hU);
            const double t0 = wall_ms_now();
            solver.rollout_forward_with_tape(U0, steps, dt_fixed, UK, last_tapes);
            const double ms = wall_ms_now() - t0;
            auto hK = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), UK);
            std::vector<double> out(static_cast<size_t>(nc) * nv);
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) out[i * nv + v] = hK(i, v);
            write_raw_f64(b, out);
            std::cout << "ok " << ms << " 0 0" << std::endl;
        } else if (cmd == "adjoint") {
            const auto raw = read_raw_f64(a, static_cast<size_t>(nc) * nv);
            Kokkos::View<double**> UKb("srv_UKb", nc, nv), U0b("srv_U0b", nc, nv);
            auto hKb = Kokkos::create_mirror_view(UKb);
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) hKb(i, v) = raw[i * nv + v];
            Kokkos::deep_copy(UKb, hKb);
            const double t0 = wall_ms_now();
            if (max_snaps > 0) {
                solver.rollout_adjoint_revolve(U0, steps, dt_fixed, max_snaps, UK, UKb, U0b);
            } else {
                solver.rollout_adjoint_from_tape(last_tapes, UKb, U0b);
            }
            const double ms = wall_ms_now() - t0;
            auto h0b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), U0b);
            std::vector<double> out(static_cast<size_t>(nc) * nv);
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) out[i * nv + v] = h0b(i, v);
            write_raw_f64(b, out);
            std::cout << "ok " << ms << std::endl;
        } else if (cmd == "tangent") {
            const auto rawU = read_raw_f64(a, static_cast<size_t>(nc) * nv);
            const auto rawD = read_raw_f64(b, static_cast<size_t>(nc) * nv);
            Kokkos::View<double**> dU("srv_dU", nc, nv), dUn("srv_dUn", nc, nv);
            auto hU = Kokkos::create_mirror_view(U0), hd = Kokkos::create_mirror_view(dU);
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) { hU(i, v) = rawU[i * nv + v]; hd(i, v) = rawD[i * nv + v]; }
            Kokkos::deep_copy(U0, hU); Kokkos::deep_copy(dU, hd);
            const double t0 = wall_ms_now();
            solver.rollout_forward_with_tape(U0, steps, dt_fixed, UK, last_tapes);
            double dt_tan = 0.0;
            for (size_t s = 0; s < last_tapes.size(); ++s) {
                double dt_tan_next = 0.0;
                solver.step_tangent(last_tapes[s], dU, dUn, {}, dt_tan, &dt_tan_next);
                dt_tan = dt_tan_next;
                Kokkos::deep_copy(dU, dUn);
            }
            const double ms = wall_ms_now() - t0;
            auto hdK = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dU);
            std::vector<double> out(static_cast<size_t>(nc) * nv);
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) out[i * nv + v] = hdK(i, v);
            write_raw_f64(c_path, out);
            std::cout << "ok " << ms << std::endl;
        } else if (cmd == "cfl") {
            const auto raw = read_raw_f64(a, static_cast<size_t>(nc) * nv);
            auto hU = Kokkos::create_mirror_view(U0);
            for (int i = 0; i < nc; ++i)
                for (int v = 0; v < nv; ++v) hU(i, v) = raw[i * nv + v];
            Kokkos::deep_copy(U0, hU);
            int argm = 0; double mrate = 0.0; uint32_t cm = 0u;
            double dt_cfl = solver.compute_cfl_dt(U0, 0.0, argm, mrate, cm);
            std::cout << "ok " << dt_cfl << std::endl;
        } else if (cmd == "geometry") {
            const int D = (cfg.dim == 3 && grid.nz > 1) ? 3 : 2;
            std::vector<double> geom(static_cast<size_t>(nc) * (D + 1));
            const double vol = grid.cell_vol(cfg.dim);
            for (int idx = 0; idx < nc; ++idx) {
                int i, j, k; grid.coords(idx, i, j, k);
                geom[idx * (D + 1) + 0] = (i + 0.5) * grid.dx();
                geom[idx * (D + 1) + 1] = (j + 0.5) * grid.dy();
                if (D == 3) geom[idx * (D + 1) + 2] = (k + 0.5) * grid.dz();
                geom[idx * (D + 1) + D] = vol;
            }
            write_raw_f64(a, geom);
            std::cout << "ok" << std::endl;
        } else if (cmd == "memory") {
            std::cout << "ok " << gizmo_kokkos_mem_highwater_bytes() << " "
                      << gizmo_kokkos_mem_current_bytes() << std::endl;
        } else {
            std::cout << "err unknown_command " << cmd << std::endl;
        }
    }
}
#endif /* HYDRO_DIFFERENTIABLE_SERVE */

#endif /* HYDRO_DIFFERENTIABLE */
