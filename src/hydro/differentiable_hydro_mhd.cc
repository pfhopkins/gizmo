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
using gizmo_diff::MeshlessDiffSolver;
using gizmo_diff::MeshlessStepTape;

static bool DiffEngineInitialized = false;          /*!< tracks whether differentiable hydro runtime is initialized */
static std::vector<double> DiffRecordedStepDts;     /*!< recorded global timestep history for adjoint replay */

static DiffConfig build_diff_config_from_all(void)
{
    DiffConfig config;
    config.gamma = GAMMA_DEFAULT;
    config.dim = (NUMDIMS == 3) ? 3 : 2;
#ifdef MAGNETIC
    config.mhd = true;
    config.use_hlld = true;
    config.powell_source = true;
    config.dedner_damping = true;
#else
    config.mhd = false;
    config.use_hllc = true;
#endif
#ifdef HYDRO_MESHLESS_FINITE_MASS
    config.mfm_lagrangian = true;
#else
    config.mfm_lagrangian = false;
#endif
#if defined(KERNEL_FUNCTION) && (KERNEL_FUNCTION == 6)
    config.meshless_kernel = gizmo_diff::MeshlessKernel::WendlandC2;
#else
    config.meshless_kernel = gizmo_diff::MeshlessKernel::CubicSpline;
#endif
    config.limiter_mode = (All.DiffLimiterMode >= 0 && All.DiffLimiterMode <= 2) ? All.DiffLimiterMode : 1;
    config.smooth_riemann_eps = (All.DiffSmoothRiemannEps > 0.0) ? All.DiffSmoothRiemannEps : 0.0;
    config.smooth_cfl_beta = (All.DiffSmoothCflBeta > 0.0) ? All.DiffSmoothCflBeta : 0.0;
    config.cfl = (All.CourantFac > 0.0) ? All.CourantFac : 0.3;
    config.dt_mode = (All.DiffDtMode == 2) ? DtMode::AdaptiveDiff
                   : ((All.DiffDtMode == 1) ? DtMode::AdaptiveStopGrad : DtMode::Fixed);
    return config;
}

static std::vector<double> read_raw_f64(const std::string& path, size_t count)
{
    std::vector<double> buffer(count);
    std::ifstream input_stream(path, std::ios::binary);
    input_stream.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(count * sizeof(double)));
    return buffer;
}

static void write_raw_f64(const std::string& path, const std::vector<double>& buffer)
{
    std::ofstream output_stream(path, std::ios::binary);
    output_stream.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(buffer.size() * sizeof(double)));
}

static double wall_ms_now(void)
{
    Kokkos::fence();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

void gizmo_diff_init(void)
{
    if(DiffEngineInitialized) {return;}
    DiffEngineInitialized = true;
    DiffRecordedStepDts.clear();
    if(ThisTask == 0)
    {
        const DiffConfig config = build_diff_config_from_all();
        printf("HYDRO_DIFFERENTIABLE initialized: dim=%d mhd=%d limiter=%d dt_mode=%d smooth_riemann_eps=%.3g revolve_snaps=%d\n",
               config.dim, config.mhd ? 1 : 0, config.limiter_mode, static_cast<int>(config.dt_mode),
               config.smooth_riemann_eps, All.DiffRevolveSnapshots);
        fflush(stdout);
    }
}

void gizmo_diff_record_step_hook(double dt)
{
    if(!DiffEngineInitialized) {gizmo_diff_init();}
    DiffRecordedStepDts.push_back(dt);
}

void gizmo_diff_cooling_hook(int n_active, double dt)
{
    (void)n_active;
    (void)dt;
}

void gizmo_diff_finalize(void)
{
    if(!DiffEngineInitialized) {return;}
    if(ThisTask == 0)
    {
        printf("HYDRO_DIFFERENTIABLE finalized after %zu recorded steps.\n", DiffRecordedStepDts.size());
        fflush(stdout);
    }
    DiffRecordedStepDts.clear();
    DiffEngineInitialized = false;
}

#ifdef HYDRO_DIFFERENTIABLE_SERVE
/* Interactive binary rollout server protocol:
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
    if(ThisTask != 0) {return;}

    const DiffConfig config = build_diff_config_from_all();
    CartesianGridSpec grid;
    grid.nx = (All.DiffGridNx > 0) ? All.DiffGridNx : 64;
    grid.ny = (All.DiffGridNy > 0) ? All.DiffGridNy : 64;
    grid.nz = (config.dim == 3 && All.DiffGridNz > 0) ? All.DiffGridNz : 1;
    grid.Lx = (All.BoxSize > 0.0) ? All.BoxSize : 1.0;
    grid.Ly = grid.Lx * ((double)grid.ny / (double)grid.nx);
    grid.Lz = (config.dim == 3) ? (grid.Lx * ((double)grid.nz / (double)grid.nx)) : 1.0;

    GravityConfig grav_config;
#ifndef SELFGRAVITY_OFF
    grav_config.enabled = (All.G > 0.0);
    grav_config.G = All.G;
#endif
    FeedbackConfig fb_config;
    FeedbackParams fb_params;

    const int n_steps = (All.DiffRolloutSteps > 0) ? All.DiffRolloutSteps : 32;
    const double dt_fixed = (All.MaxSizeTimestep > 0.0) ? All.MaxSizeTimestep : 1e-3;
    const int max_snaps = (All.DiffRevolveSnapshots > 0) ? All.DiffRevolveSnapshots : 0;

#if defined(HYDRO_MESHLESS_FINITE_MASS) || defined(HYDRO_MESHLESS_FINITE_VOLUME)
    const int n_part = grid.ncells();
    const int n_vars = config.mhd ? 9 : 5;
    const int stride = 3 + n_vars;
    const double ngb_target = (All.DesNumNgb > 0.0) ? All.DesNumNgb : 32.0;
    const double mean_vol = (grid.Lx * grid.Ly * ((config.dim == 3) ? grid.Lz : 1.0)) / static_cast<double>(n_part);
    const double h_init = (config.dim == 3)
        ? std::cbrt(3.0 * ngb_target * mean_vol / (4.0 * M_PI))
        : std::sqrt(ngb_target * mean_vol / M_PI);
    MeshlessDiffSolver meshless_solver(n_part, grid.Lx, grid.Ly, grid.Lz, h_init, true, config,
                                       true, ngb_target, grav_config, fb_config, fb_params);
    std::vector<double> pos0(3 * n_part, 0.0), cons0(n_vars * n_part, 0.0);
    std::vector<double> pos_final(3 * n_part, 0.0), cons_final(n_vars * n_part, 0.0);
    std::vector<MeshlessStepTape> last_meshless_tapes;

    auto unpack_meshless = [&](const std::vector<double>& packed, std::vector<double>& pos_dst, std::vector<double>& cons_dst) {
        pos_dst.resize(3 * n_part);
        cons_dst.resize(n_vars * n_part);
        for(int idx = 0; idx < n_part; ++idx)
        {
            for(int d = 0; d < 3; ++d) {pos_dst[3 * idx + d] = packed[idx * stride + d];}
            for(int var = 0; var < n_vars; ++var) {cons_dst[n_vars * idx + var] = packed[idx * stride + 3 + var];}
        }
    };
    auto pack_meshless = [&](const std::vector<double>& pos_src, const std::vector<double>& cons_src) {
        std::vector<double> packed(static_cast<size_t>(n_part) * stride);
        for(int idx = 0; idx < n_part; ++idx)
        {
            for(int d = 0; d < 3; ++d) {packed[idx * stride + d] = pos_src[3 * idx + d];}
            for(int var = 0; var < n_vars; ++var) {packed[idx * stride + 3 + var] = cons_src[n_vars * idx + var];}
        }
        return packed;
    };

    std::string line;
    std::cout.precision(17);
    while(std::getline(std::cin, line))
    {
        std::istringstream parser(line);
        std::string cmd, arg_a, arg_b, arg_c;
        parser >> cmd >> arg_a >> arg_b >> arg_c;
        if(cmd.empty() || cmd == "quit") {break;}

        if(cmd == "forward")
        {
            unpack_meshless(read_raw_f64(arg_a, static_cast<size_t>(n_part) * stride), pos0, cons0);
            const double start_ms = wall_ms_now();
            meshless_solver.rollout_forward_with_tape(pos0.data(), cons0.data(), n_steps, dt_fixed,
                                                      pos_final.data(), cons_final.data(), last_meshless_tapes);
            const double elapsed_ms = wall_ms_now() - start_ms;
            write_raw_f64(arg_b, pack_meshless(pos_final, cons_final));
            std::cout << "ok " << elapsed_ms << " 0 0" << std::endl;
        }
        else if(cmd == "adjoint")
        {
            std::vector<double> pos_bar_in, cons_bar_in;
            unpack_meshless(read_raw_f64(arg_a, static_cast<size_t>(n_part) * stride), pos_bar_in, cons_bar_in);
            std::vector<double> pos0_bar(3 * n_part, 0.0), cons0_bar(n_vars * n_part, 0.0);
            const double start_ms = wall_ms_now();
            if(max_snaps > 0)
            {
                meshless_solver.rollout_adjoint_revolve(pos0.data(), cons0.data(), n_steps, dt_fixed, max_snaps,
                                                        pos_final.data(), cons_final.data(),
                                                        pos_bar_in.data(), cons_bar_in.data(),
                                                        pos0_bar.data(), cons0_bar.data());
            }
            else
            {
                meshless_solver.rollout_adjoint_from_tape(last_meshless_tapes, pos_bar_in.data(), cons_bar_in.data(),
                                                          pos0_bar.data(), cons0_bar.data());
            }
            const double elapsed_ms = wall_ms_now() - start_ms;
            write_raw_f64(arg_b, pack_meshless(pos0_bar, cons0_bar));
            std::cout << "ok " << elapsed_ms << std::endl;
        }
        else if(cmd == "tangent")
        {
            std::vector<double> dpos_cur, dcons_cur;
            unpack_meshless(read_raw_f64(arg_a, static_cast<size_t>(n_part) * stride), pos0, cons0);
            unpack_meshless(read_raw_f64(arg_b, static_cast<size_t>(n_part) * stride), dpos_cur, dcons_cur);
            std::vector<double> dpos_next(3 * n_part, 0.0), dcons_next(n_vars * n_part, 0.0);
            const double start_ms = wall_ms_now();
            meshless_solver.rollout_forward_with_tape(pos0.data(), cons0.data(), n_steps, dt_fixed,
                                                      pos_final.data(), cons_final.data(), last_meshless_tapes);
            for(size_t step = 0; step < last_meshless_tapes.size(); ++step)
            {
                meshless_solver.step_tangent(last_meshless_tapes[step], dpos_cur.data(), dcons_cur.data(),
                                             dpos_next.data(), dcons_next.data());
                dpos_cur.swap(dpos_next);
                dcons_cur.swap(dcons_next);
            }
            const double elapsed_ms = wall_ms_now() - start_ms;
            write_raw_f64(arg_c, pack_meshless(dpos_cur, dcons_cur));
            std::cout << "ok " << elapsed_ms << std::endl;
        }
        else if(cmd == "cfl")
        {
            std::cout << "ok " << dt_fixed << std::endl;
        }
        else if(cmd == "geometry")
        {
            const int ndims = (config.dim == 3 && grid.nz > 1) ? 3 : 2;
            std::vector<double> geom(static_cast<size_t>(n_part) * (ndims + 1));
            for(int idx = 0; idx < n_part; ++idx)
            {
                int ix, iy, iz; grid.coords(idx, ix, iy, iz);
                geom[idx * (ndims + 1) + 0] = (ix + 0.5) * grid.dx();
                geom[idx * (ndims + 1) + 1] = (iy + 0.5) * grid.dy();
                if(ndims == 3) {geom[idx * (ndims + 1) + 2] = (iz + 0.5) * grid.dz();}
                geom[idx * (ndims + 1) + ndims] = mean_vol;
            }
            write_raw_f64(arg_a, geom);
            std::cout << "ok" << std::endl;
        }
        else if(cmd == "memory")
        {
            std::cout << "ok " << gizmo_kokkos_mem_highwater_bytes() << " "
                      << gizmo_kokkos_mem_current_bytes() << std::endl;
        }
        else
        {
            std::cout << "err unknown_command " << cmd << std::endl;
        }
    }
#else
    CartesianDiffSolver solver(grid, config, grav_config, fb_config, fb_params);
    const int n_cells = grid.ncells();
    const int n_vars = solver.nvar();

    Kokkos::View<double**> state_initial("srv_U0", n_cells, n_vars), state_final("srv_UK", n_cells, n_vars);
    std::vector<CartesianStepTape> last_tapes;

    std::string line;
    std::cout.precision(17);
    while(std::getline(std::cin, line))
    {
        std::istringstream parser(line);
        std::string cmd, arg_a, arg_b, arg_c;
        parser >> cmd >> arg_a >> arg_b >> arg_c;
        if(cmd.empty() || cmd == "quit") {break;}

        if(cmd == "forward")
        {
            const auto raw_input = read_raw_f64(arg_a, static_cast<size_t>(n_cells) * n_vars);
            auto host_initial = Kokkos::create_mirror_view(state_initial);
            for(int idx = 0; idx < n_cells; ++idx)
                for(int var = 0; var < n_vars; ++var) {host_initial(idx, var) = raw_input[idx * n_vars + var];}
            Kokkos::deep_copy(state_initial, host_initial);
            const double start_ms = wall_ms_now();
            solver.rollout_forward_with_tape(state_initial, n_steps, dt_fixed, state_final, last_tapes);
            const double elapsed_ms = wall_ms_now() - start_ms;
            auto host_final = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), state_final);
            std::vector<double> raw_output(static_cast<size_t>(n_cells) * n_vars);
            for(int idx = 0; idx < n_cells; ++idx)
                for(int var = 0; var < n_vars; ++var) {raw_output[idx * n_vars + var] = host_final(idx, var);}
            write_raw_f64(arg_b, raw_output);
            std::cout << "ok " << elapsed_ms << " 0 0" << std::endl;
        }
        else if(cmd == "adjoint")
        {
            const auto raw_bars = read_raw_f64(arg_a, static_cast<size_t>(n_cells) * n_vars);
            Kokkos::View<double**> final_bar("srv_UKb", n_cells, n_vars), initial_bar("srv_U0b", n_cells, n_vars);
            auto host_final_bar = Kokkos::create_mirror_view(final_bar);
            for(int idx = 0; idx < n_cells; ++idx)
                for(int var = 0; var < n_vars; ++var) {host_final_bar(idx, var) = raw_bars[idx * n_vars + var];}
            Kokkos::deep_copy(final_bar, host_final_bar);
            const double start_ms = wall_ms_now();
            if(max_snaps > 0)
            {
                solver.rollout_adjoint_revolve(state_initial, n_steps, dt_fixed, max_snaps, state_final, final_bar, initial_bar);
            }
            else
            {
                solver.rollout_adjoint_from_tape(last_tapes, final_bar, initial_bar);
            }
            const double elapsed_ms = wall_ms_now() - start_ms;
            auto host_initial_bar = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), initial_bar);
            std::vector<double> raw_output(static_cast<size_t>(n_cells) * n_vars);
            for(int idx = 0; idx < n_cells; ++idx)
                for(int var = 0; var < n_vars; ++var) {raw_output[idx * n_vars + var] = host_initial_bar(idx, var);}
            write_raw_f64(arg_b, raw_output);
            std::cout << "ok " << elapsed_ms << std::endl;
        }
        else if(cmd == "tangent")
        {
            const auto raw_state = read_raw_f64(arg_a, static_cast<size_t>(n_cells) * n_vars);
            const auto raw_delta = read_raw_f64(arg_b, static_cast<size_t>(n_cells) * n_vars);
            Kokkos::View<double**> delta_cur("srv_dU", n_cells, n_vars), delta_next("srv_dUn", n_cells, n_vars);
            auto host_state = Kokkos::create_mirror_view(state_initial), host_delta = Kokkos::create_mirror_view(delta_cur);
            for(int idx = 0; idx < n_cells; ++idx)
                for(int var = 0; var < n_vars; ++var) {host_state(idx, var) = raw_state[idx * n_vars + var]; host_delta(idx, var) = raw_delta[idx * n_vars + var];}
            Kokkos::deep_copy(state_initial, host_state); Kokkos::deep_copy(delta_cur, host_delta);
            const double start_ms = wall_ms_now();
            solver.rollout_forward_with_tape(state_initial, n_steps, dt_fixed, state_final, last_tapes);
            double dt_tan = 0.0;
            for(size_t step = 0; step < last_tapes.size(); ++step)
            {
                double dt_tan_next = 0.0;
                solver.step_tangent(last_tapes[step], delta_cur, delta_next, {}, dt_tan, &dt_tan_next);
                dt_tan = dt_tan_next;
                Kokkos::deep_copy(delta_cur, delta_next);
            }
            const double elapsed_ms = wall_ms_now() - start_ms;
            auto host_delta_final = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), delta_cur);
            std::vector<double> raw_output(static_cast<size_t>(n_cells) * n_vars);
            for(int idx = 0; idx < n_cells; ++idx)
                for(int var = 0; var < n_vars; ++var) {raw_output[idx * n_vars + var] = host_delta_final(idx, var);}
            write_raw_f64(arg_c, raw_output);
            std::cout << "ok " << elapsed_ms << std::endl;
        }
        else if(cmd == "cfl")
        {
            const auto raw_state = read_raw_f64(arg_a, static_cast<size_t>(n_cells) * n_vars);
            auto host_state = Kokkos::create_mirror_view(state_initial);
            for(int idx = 0; idx < n_cells; ++idx)
                for(int var = 0; var < n_vars; ++var) {host_state(idx, var) = raw_state[idx * n_vars + var];}
            Kokkos::deep_copy(state_initial, host_state);
            int argmax_cell = 0; double max_rate = 0.0; uint32_t cfl_mask = 0u;
            double dt_cfl = solver.compute_cfl_dt(state_initial, 0.0, argmax_cell, max_rate, cfl_mask);
            std::cout << "ok " << dt_cfl << std::endl;
        }
        else if(cmd == "geometry")
        {
            const int ndims = (config.dim == 3 && grid.nz > 1) ? 3 : 2;
            std::vector<double> geom(static_cast<size_t>(n_cells) * (ndims + 1));
            const double cell_volume = grid.cell_vol(config.dim);
            for(int idx = 0; idx < n_cells; ++idx)
            {
                int ix, iy, iz; grid.coords(idx, ix, iy, iz);
                geom[idx * (ndims + 1) + 0] = (ix + 0.5) * grid.dx();
                geom[idx * (ndims + 1) + 1] = (iy + 0.5) * grid.dy();
                if(ndims == 3) {geom[idx * (ndims + 1) + 2] = (iz + 0.5) * grid.dz();}
                geom[idx * (ndims + 1) + ndims] = cell_volume;
            }
            write_raw_f64(arg_a, geom);
            std::cout << "ok" << std::endl;
        }
        else if(cmd == "memory")
        {
            std::cout << "ok " << gizmo_kokkos_mem_highwater_bytes() << " "
                      << gizmo_kokkos_mem_current_bytes() << std::endl;
        }
        else
        {
            std::cout << "err unknown_command " << cmd << std::endl;
        }
    }
#endif /* HYDRO_MESHLESS_FINITE_MASS || HYDRO_MESHLESS_FINITE_VOLUME */
}
#endif /* HYDRO_DIFFERENTIABLE_SERVE */

#endif /* HYDRO_DIFFERENTIABLE */
