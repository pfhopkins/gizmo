/*! \file pseudospectral_hydro.cc
 *  \brief GIZMO runtime integration for the replicated small-box periodic
 *         Cartesian pseudospectral Euler solver (HYDRO_PSEUDOSPECTRAL),
 *         bridging GIZMO's particle/cell arrays (P, CellP) across MPI ranks to
 *         the C++17 + Kokkos device pseudospectral solver (pseudospectral_hydro.h).
 *
 *  Every MPI rank gathers, stores, and advances the full global Nx x Ny x Nz
 *  grid in per-rank host/device memory; an explicit collective memory-budget
 *  check refuses grids that exceed MaxMemSize or free device memory before
 *  allocating.
 */

#include <mpi.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"  /* before allvars.h, as in the other GPU translation units */
#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef HYDRO_PSEUDOSPECTRAL

#include "../system/gpu_particles_arena.h"
#include "../system/mpi_allgatherv_chunked.h"
#include "pseudospectral_hydro.h"

namespace {

namespace ps = gizmo_pseudospectral;
using ExecSpace = Kokkos::DefaultExecutionSpace;
using Grid3D    = ps::BoxGrid3D<ExecSpace>;
using FFT3D     = ps::KokkosFFT3D<ExecSpace>;
using Solver3D  = ps::PseudospectralSolver3D<ExecSpace>;

constexpr bool kExecIsHostSpace =
    std::is_same<typename ExecSpace::memory_space, Kokkos::HostSpace>::value;

constexpr ps::SplitForm configured_split_form()
{
#if (HYDRO_PSEUDOSPECTRAL_SPLIT == 0)
    return ps::SplitForm::Conservative;
#else
    return ps::SplitForm::KennedyGruber;
#endif
}

constexpr ps::FilterMode configured_filter_mode()
{
#if (HYDRO_PSEUDOSPECTRAL_FILTER == 0)
    return ps::FilterMode::None;
#elif (HYDRO_PSEUDOSPECTRAL_FILTER == 2)
    return ps::FilterMode::TwoThirds;
#elif (HYDRO_PSEUDOSPECTRAL_FILTER == 3)
    return ps::FilterMode::Both;
#else
    return ps::FilterMode::HouLi;
#endif
}

inline double configured_gamma()
{
    return static_cast<double>(GAMMA_DEFAULT); /* EOS_GAMMA, or GIZMO's default */
}

inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a != 0 && b > (std::numeric_limits<uint64_t>::max() / a)) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool add_u64_checked(uint64_t a, uint64_t b, uint64_t& out)
{
    if (b > (std::numeric_limits<uint64_t>::max() - a)) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool collective_check_exception(
    int local_err,
    const std::string& local_msg,
    int err_code,
    const char* poll_site)
{
    int global_err = 0;
    MPI_Allreduce(&local_err, &global_err, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (global_err == 0) {
        return true;
    }
    if (local_err != 0) {
        std::printf("HYDRO_PSEUDOSPECTRAL error on task %d (%s): %s\n",
                    ThisTask, poll_site ? poll_site : "?",
                    local_msg.empty() ? "unknown C++ exception" : local_msg.c_str());
        std::fflush(stdout);
    }
    endrun(err_code);
    gizmo_exit_bad_stop_if_requested(poll_site);
    return false;
}

// Compute the per-rank host and device memory footprint for a replicated
// Nx x Ny x Nz pseudospectral grid (CK45 stepper + runtime views + FFT plans +
// host MPI gather staging buffers + pre-kick and mid-step snapshot backups).
// Returns false on 64-bit integer overflow.
bool estimate_pseudospectral_memory_bytes(
    int nx,
    int ny,
    int nz,
    uint64_t& host_bytes_out,
    uint64_t& dev_bytes_out)
{
    if (nx < 1 || ny < 1 || nz < 1) { return false; }
    const uint64_t kz = static_cast<uint64_t>((nz > 1) ? (nz / 2 + 1) : 1);
    uint64_t n_xy = 0, n_phys = 0, n_hat = 0;
    if (!mul_u64_checked(static_cast<uint64_t>(nx), static_cast<uint64_t>(ny), n_xy)) { return false; }
    if (!mul_u64_checked(n_xy, static_cast<uint64_t>(nz), n_phys)) { return false; }
    if (!mul_u64_checked(n_xy, kz, n_hat)) { return false; }

    // PseudospectralSolver3D (CK45):
    //   real views: u_phys(5) + prim_phys(5) + deriv_phys(17) + pack_phys(15) = 42
    //   cplx views: prim_hat(5) + deriv_hat(17) + pack_hat(15) + rk_du(5) + rk_f(5) + fft.work_hat(17) = 64
    // KokkosPseudospectralRuntime state views:
    //   compressible:   u_phys(5) + u_hat(5)
    //   incompressible: vel_phys(3) + p_phys(1) + vel_hat(3) + p_hat(1)
#ifdef HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE
    constexpr uint64_t kRealViews = 42ULL + 4ULL;
    constexpr uint64_t kCplxViews = 64ULL + 4ULL;
    constexpr uint64_t kGatherComp = 3ULL;
#else
    constexpr uint64_t kRealViews = 42ULL + 5ULL;
    constexpr uint64_t kCplxViews = 64ULL + 5ULL;
    constexpr uint64_t kGatherComp = 5ULL;
#endif

    uint64_t dev_real = 0, dev_cplx = 0, dev_total = 0;
    if (!mul_u64_checked(n_phys, kRealViews * sizeof(double), dev_real)) { return false; }
    if (!mul_u64_checked(n_hat,  kCplxViews * sizeof(Kokkos::complex<double>), dev_cplx)) { return false; }
    if (!add_u64_checked(dev_real, dev_cplx, dev_total)) { return false; }

    // FFT plans and grid wavenumber tables, per axis of length N (M = N, or the Bluestein
    // length, the next power of two >= 2N-1): bit reversal M ints, twiddles M/2 complex,
    // Bluestein chirp N and kernel M complex, and the k / spectral-derivative / filter
    // tables, three doubles per mode. Small next to the field views, counted for completeness.
    {
        const int n_axis[3] = {nx, ny, nz};
        for (int d = 0; d < 3; ++d) {
            const uint64_t N = static_cast<uint64_t>(n_axis[d]);
            const bool pow2 = ps::detail::is_power_of_two(n_axis[d]);
            const uint64_t M = pow2 ? N : static_cast<uint64_t>(ps::detail::next_power_of_two(2 * n_axis[d] - 1));
            uint64_t plan_bytes = M * sizeof(int) + std::max<uint64_t>(1ULL, M / 2) * sizeof(Kokkos::complex<double>) + 3ULL * N * sizeof(double);
            if (!pow2) { plan_bytes += (N + M) * sizeof(Kokkos::complex<double>); }
            if (!add_u64_checked(dev_total, plan_bytes, dev_total)) { return false; }
        }
    }

    // Host staging buffers in gather_global_fields_from_particles + host mirror views:
    //   glob_grid: kGatherComp * n_phys * sizeof(double)
    //   all_vals (NTask > 1): kGatherComp * n_phys * sizeof(double)
    //   all_gids (NTask > 1): n_phys * sizeof(long long)
    //   mirror views (!kExecIsHostSpace): (kGatherComp + 1) * n_phys * sizeof(double)
    uint64_t host_mult_bytes = kGatherComp * sizeof(double);
    if (NTask > 1) {
        host_mult_bytes += kGatherComp * sizeof(double) + sizeof(long long);
    }
    if (!kExecIsHostSpace) {
        host_mult_bytes += (kGatherComp + 1ULL) * sizeof(double);
    }
    uint64_t host_stage = 0;
    if (!mul_u64_checked(n_phys, host_mult_bytes, host_stage)) { return false; }

    uint64_t loc_stage = 0;
    const uint64_t ngas_u64 = (N_gas > 0) ? static_cast<uint64_t>(N_gas) : 0ULL;
    if (!mul_u64_checked(ngas_u64, kGatherComp * sizeof(double) + sizeof(long long), loc_stage)) { return false; }
    if (!add_u64_checked(host_stage, loc_stage, host_stage)) { return false; }

    // Per-cell host backups: the pre-kick velocities (3 doubles, kept through every step)
    // and the mid-step snapshot backup of mass, velocity and internal energy (5 doubles).
    uint64_t backup_stage = 0;
    if (!mul_u64_checked(ngas_u64, 8ULL * sizeof(double), backup_stage)) { return false; }
    if (!add_u64_checked(host_stage, backup_stage, host_stage)) { return false; }

    if (kExecIsHostSpace) {
        uint64_t host_total = 0;
        if (!add_u64_checked(dev_total, host_stage, host_total)) { return false; }
        host_bytes_out = host_total;
        dev_bytes_out  = 0;
    } else {
        host_bytes_out = host_stage;
        dev_bytes_out  = dev_total;
    }
    return true;
}

// Collective memory-budget check before allocating the replicated global grid.
bool check_pseudospectral_memory_budget(int nx, int ny, int nz, const char* caller)
{
    uint64_t host_bytes = 0, dev_bytes = 0;
    const bool est_ok = estimate_pseudospectral_memory_bytes(nx, ny, nz, host_bytes, dev_bytes);
    const long long n_grid = 1LL * nx * ny * nz;

    int local_ok = 1;
    uint64_t host_limit = 0;
    uint64_t dev_limit  = 0;
    int fail_reason = 0; // 1=overflow/count, 2=WorkingMemoryPoolSize/MaxMemSize, 3=node RAM, 4=device HBM

    if (!est_ok || n_grid <= 0 || n_grid > static_cast<long long>(INT_MAX)) {
        local_ok = 0;
        fail_reason = 1;
    }

    if (local_ok && All.WorkingMemoryPoolSize > 0) {
        host_limit = static_cast<uint64_t>(All.WorkingMemoryPoolSize) * 1024ULL * 1024ULL;
        if (host_bytes > host_limit) {
            local_ok = 0;
            fail_reason = 2;
        }
    }

    // Unconditional collective node-host-RAM sum so every rank on a node enters
    // MPI_Allreduce identically even if N_gas differs slightly across ranks.
    {
        long long rank_host_ll = (!est_ok || host_bytes > static_cast<uint64_t>(LLONG_MAX))
                                 ? LLONG_MAX
                                 : static_cast<long long>(host_bytes);
        long long node_host_ll = rank_host_ll;
        if (GizmoNodeComm != MPI_COMM_NULL) {
            MPI_Allreduce(&rank_host_ll, &node_host_ll, 1, MPI_LONG_LONG, MPI_SUM, GizmoNodeComm);
        }
        if (local_ok && host_bytes > 0) {
            long long mem_total_kb = 0, committed_kb = 0, swaptot_kb = 0, swapfree_kb = 0;
            (void) report_comittable_memory(&mem_total_kb, &committed_kb, &swaptot_kb, &swapfree_kb);
            if (mem_total_kb > 0) {
                const double node_limit = 0.80 * static_cast<double>(mem_total_kb) * 1024.0;
                if (static_cast<double>(node_host_ll) > node_limit) {
                    local_ok = 0;
                    fail_reason = 3;
                }
            }
        }
    }

    if (local_ok && !kExecIsHostSpace && dev_bytes > 0) {
        size_t free_dev = 0, total_dev = 0;
        if (gizmo_gpu_device_memory(&free_dev, &total_dev)) {
            dev_limit = static_cast<uint64_t>(0.80 * static_cast<double>(free_dev));
            if (dev_bytes > dev_limit) {
                local_ok = 0;
                fail_reason = 4;
            }
        }
    }

    int global_ok = 0;
    MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (global_ok) {
        return true;
    }

    const double host_mib = static_cast<double>(host_bytes) / (1024.0 * 1024.0);
    const double dev_mib  = static_cast<double>(dev_bytes) / (1024.0 * 1024.0);
    if (ThisTask == 0) {
        std::printf(
            "HYDRO_PSEUDOSPECTRAL error (%s): replicated small-box grid (%d x %d x %d = %lld cells) "
            "exceeds per-rank memory budget (estimated %.1f MiB host, %.1f MiB device per rank; "
            "WorkingMemoryPoolSize/MaxMemSize=%d MiB). Every MPI rank holds and solves the full global grid under "
            "HYDRO_PSEUDOSPECTRAL; reduce grid resolution or raise WorkingMemoryPoolSize/MaxMemSize.\n",
            caller ? caller : "memory_check",
            nx, ny, nz, n_grid, host_mib, dev_mib, All.WorkingMemoryPoolSize);
        std::fflush(stdout);
    }
    if (!local_ok && ThisTask != 0) {
        std::printf(
            "HYDRO_PSEUDOSPECTRAL memory budget refused on task %d (reason=%d, host=%.1f MiB, dev=%.1f MiB, "
            "host_limit=%.1f MiB, dev_limit=%.1f MiB).\n",
            ThisTask, fail_reason, host_mib, dev_mib,
            static_cast<double>(host_limit) / (1024.0 * 1024.0),
            static_cast<double>(dev_limit) / (1024.0 * 1024.0));
        std::fflush(stdout);
    }
    endrun(918206);
    gizmo_exit_bad_stop_if_requested("pseudospectral:memory_budget");
    return false;
}

inline long long particle_cartesian_gid(int i)
{
    const int Ny = All.PseudospectralN[1];
    const int Nz = All.PseudospectralN[2];
    int idx[3] = {0, 0, 0};
    for (int d = 0; d < NUMDIMS; ++d) {
        const int Nd = All.PseudospectralN[d];
        if (Nd > 1) {
            const double rel = static_cast<double>(P[i].Pos[d]) - All.PseudospectralOrigin[d];
            long long k = std::llround(rel / All.PseudospectralDx[d]);
            k %= Nd;
            if (k < 0) { k += Nd; }
            idx[d] = static_cast<int>(k);
        }
    }
    return (1LL * idx[0] * Ny + idx[1]) * Nz + idx[2];
}

struct KokkosPseudospectralRuntime {
    Grid3D   grid;
    Solver3D solver;
#ifdef HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE
    FFT3D::RealBatchView vel_phys;
    FFT3D::CplxBatchView vel_hat;
    FFT3D::CplxBatchView p_hat;
    FFT3D::RealBatchView p_phys;
#else
    FFT3D::RealBatchView u_phys;
    FFT3D::CplxBatchView u_hat;
#endif

    explicit KokkosPseudospectralRuntime(double gam)
        : grid(Grid3D::make(
              {All.PseudospectralN[0], All.PseudospectralN[1], All.PseudospectralN[2]},
              {All.PseudospectralBoxLen[0], All.PseudospectralBoxLen[1], All.PseudospectralBoxLen[2]},
              {All.PseudospectralOrigin[0], All.PseudospectralOrigin[1], All.PseudospectralOrigin[2]},
              configured_filter_mode())),
          solver(grid, gam, configured_split_form(), ps::Stepper::CarpenterKennedy45),
#ifdef HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE
          vel_phys("gizmo_ps_vel_phys", 3, static_cast<size_t>(grid.n_phys)),
          vel_hat("gizmo_ps_vel_hat", 3, static_cast<size_t>(grid.n_hat)),
          p_hat("gizmo_ps_p_hat", 1, static_cast<size_t>(grid.n_hat)),
          p_phys("gizmo_ps_p_phys", 1, static_cast<size_t>(grid.n_phys))
#else
          u_phys("gizmo_ps_u_phys", 5, static_cast<size_t>(grid.n_phys)),
          u_hat("gizmo_ps_u_hat", 5, static_cast<size_t>(grid.n_hat))
#endif
    {}
};

std::unique_ptr<KokkosPseudospectralRuntime> g_ps_runtime;

// Pre-kick velocity capture and mid-step snapshot save/restore state.
// Allows snapshots falling strictly inside a step [t_0, t_1) (or at t_0 after
// do_first_halfstep_kick) to evaluate at the exact sub-interval half-kick
// without perturbing the main Strang-split step [t_0, t_1].
bool                g_pre_kick_valid = false;
integertime         g_pre_kick_ti    = 0;
std::vector<double> g_pre_kick_vel;

struct MidstepSnapshotBackup {
    bool                active = false;
    std::vector<double> mass;
    std::vector<double> vel;
    std::vector<double> u_int;
    double              rho0 = 1.0;
    double              p0_mean = 1.0;
    int                 inc_init = 0;
};
MidstepSnapshotBackup g_midstep_backup;

KokkosPseudospectralRuntime* ensure_runtime_collective()
{
    const bool need_alloc =
        (!g_ps_runtime ||
         g_ps_runtime->grid.Nx != All.PseudospectralN[0] ||
         g_ps_runtime->grid.Ny != All.PseudospectralN[1] ||
         g_ps_runtime->grid.Nz != All.PseudospectralN[2]);
    if (!need_alloc) {
        return g_ps_runtime.get();
    }

    if (!check_pseudospectral_memory_budget(
            All.PseudospectralN[0], All.PseudospectralN[1], All.PseudospectralN[2],
            "ensure_runtime")) {
        return nullptr;
    }

    int local_err = 0;
    std::string err_msg;
    try {
        g_ps_runtime.reset();
        g_ps_runtime = std::make_unique<KokkosPseudospectralRuntime>(configured_gamma());
    } catch (const std::exception& e) {
        g_ps_runtime.reset();
        local_err = 1;
        err_msg = e.what();
    } catch (...) {
        g_ps_runtime.reset();
        local_err = 1;
        err_msg = "unknown exception allocating KokkosPseudospectralRuntime";
    }
    if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral:runtime_alloc")) {
        return nullptr;
    }
    return g_ps_runtime.get();
}

void refresh_local_cell_primitives_and_zero_rates()
{
    const double V_cell = All.PseudospectralCellVol;
    for (int i = 0; i < N_gas; ++i) {
        if (P[i].Type != 0 || P[i].Mass <= 0) { continue; }
        CellP[i].Mass     = P[i].Mass;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        CellP[i].MassTrue = P[i].Mass;
        CellP[i].DtMass   = 0;
        CellP[i].dMass    = 0;
        CellP[i].GravWorkTerm = {};
        CellP[i].ParticleVel  = {};
#endif
        CellP[i].Density            = P[i].Mass / V_cell;
        CellP[i].VelPred            = P[i].Vel;
        if (CellP[i].InternalEnergy < All.MinEgySpec) {
            CellP[i].InternalEnergy = All.MinEgySpec;
        }
        CellP[i].InternalEnergyPred = CellP[i].InternalEnergy;
        CellP[i].HydroAccel         = {};
        CellP[i].DtInternalEnergy   = 0;
        P[i].Particle_DivVel        = 0;
        set_eos_pressure(i, P, CellP);
        CellP[i].MaxSignalVel       = 2.0 * CellP[i].effective_soundspeed();
    }
    gpu_particles_arena_invalidate();
}

bool gather_global_fields_from_particles(
    int n_comp,
    const std::vector<double>& loc_vals,
    std::vector<double>& glob_grid)
{
    const long long n_tot = All.TotN_gas;
    int local_err = 0;
    std::string err_msg;

    std::vector<long long> loc_gids;
    try {
        glob_grid.assign(static_cast<size_t>(n_comp) * static_cast<size_t>(n_tot), 0.0);
        loc_gids.resize(static_cast<size_t>(N_gas));
        for (int i = 0; i < N_gas; ++i) {
            loc_gids[static_cast<size_t>(i)] = particle_cartesian_gid(i);
        }
    } catch (const std::exception& e) {
        local_err = 1;
        err_msg = e.what();
    } catch (...) {
        local_err = 1;
        err_msg = "unknown exception allocating local gather buffers";
    }
    if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral:gather_alloc_loc")) {
        return false;
    }

    if (NTask == 1) {
        for (int i = 0; i < N_gas; ++i) {
            const long long gid = loc_gids[static_cast<size_t>(i)];
            for (int c = 0; c < n_comp; ++c) {
                glob_grid[static_cast<size_t>(c) * static_cast<size_t>(n_tot) + static_cast<size_t>(gid)] =
                    loc_vals[static_cast<size_t>(i) * static_cast<size_t>(n_comp) + static_cast<size_t>(c)];
            }
        }
        return true;
    }

    int n_loc = N_gas;
    std::vector<int> counts;
    std::vector<int> displs;
    try {
        counts.assign(static_cast<size_t>(NTask), 0);
        displs.assign(static_cast<size_t>(NTask), 0);
    } catch (...) {
        local_err = 1;
        err_msg = "failed allocating gather count arrays";
    }
    if (!collective_check_exception(local_err, err_msg, 918204, "pseudospectral_gather:counts")) {
        return false;
    }
    MPI_Allgather(&n_loc, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

    int64_t tot_recv_64 = 0;
    for (int r = 0; r < NTask; ++r) {
        if (tot_recv_64 > static_cast<int64_t>(INT_MAX)) {
            local_err = 1;
            err_msg = "global gas count exceeds INT_MAX for replicated gather";
            break;
        }
        displs[static_cast<size_t>(r)] = static_cast<int>(tot_recv_64);
        tot_recv_64 += static_cast<int64_t>(counts[static_cast<size_t>(r)]);
    }
    if (!local_err && (tot_recv_64 != n_tot || tot_recv_64 > static_cast<int64_t>(INT_MAX))) {
        local_err = 1;
        err_msg = "global gas count mismatch or INT_MAX overflow during replicated gather";
    }

    std::vector<long long> all_gids;
    std::vector<double> all_vals;
    if (!local_err) {
        try {
            all_gids.resize(static_cast<size_t>(tot_recv_64));
            all_vals.resize(static_cast<size_t>(tot_recv_64) * static_cast<size_t>(n_comp));
        } catch (const std::exception& e) {
            local_err = 1;
            err_msg = e.what();
        } catch (...) {
            local_err = 1;
            err_msg = "unknown exception allocating global gather buffers";
        }
    }
    if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral:gather_alloc_glob")) {
        return false;
    }

    // Overflow-safe chunked MPI_Allgatherv: counts/displs are in particle units,
    // elem_size carries the per-particle byte width (chunks past INT_MAX bytes).
    gizmo_mpi_allgatherv_typed(loc_gids.data(), n_loc,
                               all_gids.data(), counts.data(), displs.data(),
                               sizeof(long long), MPI_COMM_WORLD);
    gizmo_mpi_allgatherv_typed(loc_vals.data(), n_loc,
                               all_vals.data(), counts.data(), displs.data(),
                               static_cast<size_t>(n_comp) * sizeof(double), MPI_COMM_WORLD);

    for (int64_t k = 0; k < tot_recv_64; ++k) {
        const long long gid = all_gids[static_cast<size_t>(k)];
        for (int c = 0; c < n_comp; ++c) {
            glob_grid[static_cast<size_t>(c) * static_cast<size_t>(n_tot) + static_cast<size_t>(gid)] =
                all_vals[static_cast<size_t>(k) * static_cast<size_t>(n_comp) + static_cast<size_t>(c)];
        }
    }
    return true;
}

#ifdef HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE
bool project_and_sync_incompressible_initial_state()
{
    KokkosPseudospectralRuntime* rt = ensure_runtime_collective();
    if (!rt) { return false; }

    const double V_cell = All.PseudospectralCellVol;
    const double gam = configured_gamma();
    const double inv_a = 1.0 / All.cf_atime;

    double loc_sums[2] = {0.0, 0.0};
    for (int i = 0; i < N_gas; ++i) {
        if (P[i].Type != 0 || P[i].Mass <= 0) { continue; }
        const double rho_i = P[i].Mass / V_cell;
        const double p_i   = (gam - 1.0) * rho_i * CellP[i].InternalEnergy;
        loc_sums[0] += P[i].Mass;
        loc_sums[1] += p_i * V_cell;
    }
    double glob_sums[2] = {0.0, 0.0};
    MPI_Allreduce(loc_sums, glob_sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    const double tot_vol = V_cell * static_cast<double>(All.TotN_gas);
    const double rho0    = std::max(glob_sums[0] / tot_vol, Solver3D::RHO_FLOOR);
    const double p0_mean = std::max(glob_sums[1] / tot_vol, Solver3D::P_FLOOR);
    All.PseudospectralRho0   = rho0;
    All.PseudospectralP0Mean = p0_mean;

    int local_err = 0;
    std::string err_msg;
    std::vector<double> loc_vel;
    try {
        loc_vel.assign(static_cast<size_t>(N_gas) * 3, 0.0);
        for (int i = 0; i < N_gas; ++i) {
            loc_vel[3 * static_cast<size_t>(i) + 0] = P[i].Vel[0] * inv_a;
            loc_vel[3 * static_cast<size_t>(i) + 1] = P[i].Vel[1] * inv_a;
            loc_vel[3 * static_cast<size_t>(i) + 2] = P[i].Vel[2] * inv_a;
        }
    } catch (const std::exception& e) {
        local_err = 1;
        err_msg = e.what();
    } catch (...) {
        local_err = 1;
        err_msg = "unknown exception packing incompressible initial velocity";
    }
    if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral:inc_init_pack")) {
        return false;
    }

    std::vector<double> glob_vel;
    if (!gather_global_fields_from_particles(3, loc_vel, glob_vel)) {
        return false;
    }

    try {
        auto vel_h = Kokkos::create_mirror_view(rt->vel_phys);
        const long long n_tot = All.TotN_gas;
        for (int c = 0; c < 3; ++c) {
            for (long long g = 0; g < n_tot; ++g) {
                vel_h(c, g) = glob_vel[static_cast<size_t>(c) * static_cast<size_t>(n_tot) + static_cast<size_t>(g)];
            }
        }
        Kokkos::deep_copy(rt->vel_phys, vel_h);

        rt->solver.vel_phys_to_inc_hat(rt->vel_phys, rt->vel_hat);
        rt->solver.hat_to_phys(rt->vel_hat, rt->vel_phys, 3);
        rt->solver.recover_pressure_incompressible(rt->vel_hat, rt->p_hat, rt->p_phys, rho0, p0_mean);

        Kokkos::deep_copy(vel_h, rt->vel_phys);
        auto p_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rt->p_phys);

        for (int i = 0; i < N_gas; ++i) {
            const long long gid = particle_cartesian_gid(i);
            P[i].Mass = rho0 * V_cell;
            P[i].Vel[0] = vel_h(0, gid) * All.cf_atime;
            P[i].Vel[1] = vel_h(1, gid) * All.cf_atime;
            P[i].Vel[2] = vel_h(2, gid) * All.cf_atime;
            const double p_val = std::max(p_h(0, gid), Solver3D::P_FLOOR);
            CellP[i].InternalEnergy = std::max(All.MinEgySpec, p_val / ((gam - 1.0) * rho0));
            CellP[i].InternalEnergyPred = CellP[i].InternalEnergy;
        }
    } catch (const std::exception& e) {
        local_err = 1;
        err_msg = e.what();
    } catch (...) {
        local_err = 1;
        err_msg = "unknown exception during incompressible Leray projection";
    }
    if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral:inc_init_solve")) {
        return false;
    }

    All.PseudospectralIncompressibleInitialized = 1;
    gpu_particles_arena_invalidate();
    gizmo_gpu_sync_all();
    return true;
}
#endif

// Advance the current particle state (P, CellP) forward by physical interval dt_phys
// using the Kokkos pseudospectral Euler solver. Does NOT modify Pseudospectral_Ti_Current.
bool advance_euler_by_dt(double dt_phys)
{
    if (!(dt_phys > 0.0)) {
        return true;
    }

    KokkosPseudospectralRuntime* rt = ensure_runtime_collective();
    if (!rt) { return false; }

    const double V_cell = All.PseudospectralCellVol;
    const double gam = configured_gamma();
    const double inv_a = 1.0 / All.cf_atime;
    const long long n_tot = All.TotN_gas;

    int local_err = 0;
    std::string err_msg;

#ifdef HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE
    const double rho0    = All.PseudospectralRho0;
    const double p0_mean = All.PseudospectralP0Mean;

    std::vector<double> loc_vel;
    try {
        loc_vel.assign(static_cast<size_t>(N_gas) * 3, 0.0);
        for (int i = 0; i < N_gas; ++i) {
            loc_vel[3 * static_cast<size_t>(i) + 0] = P[i].Vel[0] * inv_a;
            loc_vel[3 * static_cast<size_t>(i) + 1] = P[i].Vel[1] * inv_a;
            loc_vel[3 * static_cast<size_t>(i) + 2] = P[i].Vel[2] * inv_a;
        }
    } catch (const std::exception& e) {
        local_err = 1;
        err_msg = e.what();
    } catch (...) {
        local_err = 1;
        err_msg = "unknown exception packing incompressible velocity";
    }
    if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral:inc_pack")) {
        return false;
    }

    std::vector<double> glob_vel;
    if (!gather_global_fields_from_particles(3, loc_vel, glob_vel)) {
        return false;
    }

    try {
        auto vel_h = Kokkos::create_mirror_view(rt->vel_phys);
        for (int c = 0; c < 3; ++c) {
            for (long long g = 0; g < n_tot; ++g) {
                vel_h(c, g) = glob_vel[static_cast<size_t>(c) * static_cast<size_t>(n_tot) + static_cast<size_t>(g)];
            }
        }
        Kokkos::deep_copy(rt->vel_phys, vel_h);

        rt->solver.vel_phys_to_inc_hat(rt->vel_phys, rt->vel_hat);
        const double cfl_sub = std::min(std::max(All.CourantFac, 0.05), 0.50);
        rt->solver.advance_incompressible(rt->vel_hat, 0.0, dt_phys, cfl_sub);
        rt->solver.hat_to_phys(rt->vel_hat, rt->vel_phys, 3);
        rt->solver.recover_pressure_incompressible(rt->vel_hat, rt->p_hat, rt->p_phys, rho0, p0_mean);

        Kokkos::deep_copy(vel_h, rt->vel_phys);
        auto p_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rt->p_phys);

        for (int i = 0; i < N_gas; ++i) {
            const long long gid = particle_cartesian_gid(i);
            P[i].Mass = rho0 * V_cell;
            P[i].Vel[0] = vel_h(0, gid) * All.cf_atime;
            P[i].Vel[1] = vel_h(1, gid) * All.cf_atime;
            P[i].Vel[2] = vel_h(2, gid) * All.cf_atime;
            const double p_val = std::max(p_h(0, gid), Solver3D::P_FLOOR);
            CellP[i].InternalEnergy = std::max(All.MinEgySpec, p_val / ((gam - 1.0) * rho0));
            CellP[i].InternalEnergyPred = CellP[i].InternalEnergy;
        }
    } catch (const std::exception& e) {
        local_err = 1;
        err_msg = e.what();
    } catch (...) {
        local_err = 1;
        err_msg = "unknown exception during incompressible advance";
    }
    if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral:inc_solve")) {
        return false;
    }
#else
    // Gather conserved state (rho, rho*ux, rho*uy, rho*uz, E) across MPI ranks.
    // All 3 velocity components are preserved consistently in 1D, 2D, and 3D so
    // transverse velocities are advected accurately rather than zeroed or leaked into u_int.
    std::vector<double> loc_cons;
    try {
        loc_cons.assign(static_cast<size_t>(N_gas) * 5, 0.0);
        for (int i = 0; i < N_gas; ++i) {
            const double rho = std::max(static_cast<double>(P[i].Mass) / V_cell, Solver3D::RHO_FLOOR);
            const double ux  = static_cast<double>(P[i].Vel[0]) * inv_a;
            const double uy  = static_cast<double>(P[i].Vel[1]) * inv_a;
            const double uz  = static_cast<double>(P[i].Vel[2]) * inv_a;
            const double u_int = std::max(static_cast<double>(CellP[i].InternalEnergy), All.MinEgySpec);
            const double E_tot = rho * u_int + 0.5 * rho * (ux * ux + uy * uy + uz * uz);

            const size_t base = 5 * static_cast<size_t>(i);
            loc_cons[base + 0] = rho;
            loc_cons[base + 1] = rho * ux;
            loc_cons[base + 2] = rho * uy;
            loc_cons[base + 3] = rho * uz;
            loc_cons[base + 4] = E_tot;
        }
    } catch (const std::exception& e) {
        local_err = 1;
        err_msg = e.what();
    } catch (...) {
        local_err = 1;
        err_msg = "unknown exception packing compressible conserved state";
    }
    if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral:comp_pack")) {
        return false;
    }

    std::vector<double> glob_cons;
    if (!gather_global_fields_from_particles(5, loc_cons, glob_cons)) {
        return false;
    }

    try {
        auto u_h = Kokkos::create_mirror_view(rt->u_phys);
        for (int c = 0; c < 5; ++c) {
            for (long long g = 0; g < n_tot; ++g) {
                u_h(c, g) = glob_cons[static_cast<size_t>(c) * static_cast<size_t>(n_tot) + static_cast<size_t>(g)];
            }
        }
        Kokkos::deep_copy(rt->u_phys, u_h);

        rt->solver.phys_to_hat(rt->u_phys, rt->u_hat, 5);

        // Internal RK4 sub-cycling cap guarantees 4th-order RK stability even if CourantFac > 0.45.
        const double cfl_sub = std::min(std::max(All.CourantFac, 0.05), 0.45);
        rt->solver.advance_compressible(rt->u_hat, 0.0, dt_phys, cfl_sub);
        rt->solver.hat_to_phys(rt->u_hat, rt->u_phys, 5);

        Kokkos::deep_copy(u_h, rt->u_phys);

        for (int i = 0; i < N_gas; ++i) {
            const long long gid = particle_cartesian_gid(i);
            const double rho = std::max(u_h(0, gid), Solver3D::RHO_FLOOR);
            const double inv_rho = 1.0 / rho;
            const double ux = u_h(1, gid) * inv_rho;
            const double uy = u_h(2, gid) * inv_rho;
            const double uz = u_h(3, gid) * inv_rho;
            const double ke = 0.5 * rho * (ux * ux + uy * uy + uz * uz);
            const double u_int_raw = (u_h(4, gid) - ke) * inv_rho;
            const double u_int = std::max({u_int_raw, All.MinEgySpec, Solver3D::P_FLOOR / ((gam - 1.0) * rho)});

            P[i].Mass   = rho * V_cell;
            P[i].Vel[0] = ux * All.cf_atime;
            P[i].Vel[1] = uy * All.cf_atime;
            P[i].Vel[2] = uz * All.cf_atime;
            CellP[i].InternalEnergy     = u_int;
            CellP[i].InternalEnergyPred = u_int;
        }
    } catch (const std::exception& e) {
        local_err = 1;
        err_msg = e.what();
    } catch (...) {
        local_err = 1;
        err_msg = "unknown exception during compressible advance";
    }
    if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral:comp_solve")) {
        return false;
    }
#endif
    return true;
}

} // namespace

void gizmo_pseudospectral_init(void)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();

    for (int d = 0; d < 3; ++d) {
        All.PseudospectralN[d]      = 1;
        All.PseudospectralOrigin[d] = 0.0;
        All.PseudospectralBoxLen[d] = 1.0;
        All.PseudospectralDx[d]     = 0.0;
    }
    All.PseudospectralCellVol = 0.0;
    All.PseudospectralRho0    = 1.0;
    All.PseudospectralP0Mean  = 1.0;
    All.Pseudospectral_Ti_Current = All.Ti_Current;
    All.PseudospectralIncompressibleInitialized = 0;
    g_pre_kick_valid = false;
    g_pre_kick_vel.clear();
    g_midstep_backup = MidstepSnapshotBackup{};

    if (All.ComovingIntegrationOn) {
        if (ThisTask == 0) {
            std::printf("HYDRO_PSEUDOSPECTRAL error: ComovingIntegrationOn=1 is not supported (requires Newtonian periodic box).\n");
            std::fflush(stdout);
        }
        endrun(918200);
        gizmo_exit_bad_stop_if_requested("pseudospectral_init:comoving");
        return;
    }

#if defined(HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE) && defined(TURB_DRIVING)
    // The driving half-kicks around the projected spectral advance add TurbAccel unprojected
    // (precompiler_logic.h): only a purely solenoidal driving field keeps the velocity
    // divergence-free at the sync points written to snapshots and restart files.
    if (All.TurbDriving_Global_SolenoidalFraction != 1.0) {
        if (ThisTask == 0) {
            std::printf("HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE error: TURB_DRIVING must be purely solenoidal "
                        "(ST_SolWeight = 1, got %g); a compressive driving component is not projected and would "
                        "leave a divergent velocity.\n", All.TurbDriving_Global_SolenoidalFraction);
            std::fflush(stdout);
        }
        endrun(918209);
        gizmo_exit_bad_stop_if_requested("pseudospectral_init:incompressible_driving");
        return;
    }
#endif

    if (!(configured_gamma() > 1.0)) {
        if (ThisTask == 0) {
            std::printf("HYDRO_PSEUDOSPECTRAL error: ideal-gas adiabatic index EOS_GAMMA=%g must be > 1.\n",
                        configured_gamma());
            std::fflush(stdout);
        }
        endrun(918208);
        gizmo_exit_bad_stop_if_requested("pseudospectral_init:gamma");
        return;
    }

    if (All.TotN_gas <= 0) {
        gizmo_gpu_sync_all();
        return;
    }

    const double box_len[3] = {boxSize_X, boxSize_Y, boxSize_Z};

    for (int d = 0; d < NUMDIMS; ++d) {
        if (!(box_len[d] > 0.0)) {
            if (ThisTask == 0) {
                std::printf("HYDRO_PSEUDOSPECTRAL error: BoxSize along axis %d must be > 0 (got %g).\n", d, box_len[d]);
                std::fflush(stdout);
            }
            endrun(918201);
            gizmo_exit_bad_stop_if_requested("pseudospectral_init:boxsize");
            return;
        }

        int local_err = 0;
        std::string err_msg;
        std::vector<double> uniq_loc;
        const double approx_dx = box_len[d] / std::pow(static_cast<double>(All.TotN_gas), 1.0 / static_cast<double>(NUMDIMS));
        const double tol = 1.0e-5 * approx_dx;

        try {
            std::vector<double> coords;
            coords.reserve(static_cast<size_t>(N_gas));
            for (int i = 0; i < N_gas; ++i) {
                if (P[i].Type == 0 && P[i].Mass > 0) {
                    coords.push_back(static_cast<double>(P[i].Pos[d]));
                }
            }
            std::sort(coords.begin(), coords.end());
            for (double x : coords) {
                if (uniq_loc.empty() || std::abs(x - uniq_loc.back()) > tol) {
                    uniq_loc.push_back(x);
                }
            }
        } catch (const std::exception& e) {
            local_err = 1;
            err_msg = e.what();
        } catch (...) {
            local_err = 1;
            err_msg = "unknown exception scanning unique coordinate planes";
        }
        if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral_init:axis_scan")) {
            return;
        }

        int n_loc = static_cast<int>(uniq_loc.size());
        std::vector<int> counts;
        std::vector<int> displs;
        try {
            counts.assign(static_cast<size_t>(NTask), 0);
            displs.assign(static_cast<size_t>(NTask), 0);
        } catch (...) {
            local_err = 1;
            err_msg = "failed allocating axis-scan count arrays";
        }
        if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral_init:axis_counts")) {
            return;
        }
        MPI_Allgather(&n_loc, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

        int64_t tot_gather_64 = 0;
        for (int r = 0; r < NTask; ++r) {
            if (tot_gather_64 > static_cast<int64_t>(INT_MAX)) {
                local_err = 1;
                err_msg = "unique coordinate plane gather exceeds INT_MAX";
                break;
            }
            displs[static_cast<size_t>(r)] = static_cast<int>(tot_gather_64);
            tot_gather_64 += static_cast<int64_t>(counts[static_cast<size_t>(r)]);
        }
        if (!local_err && tot_gather_64 > static_cast<int64_t>(INT_MAX)) {
            local_err = 1;
            err_msg = "unique coordinate plane gather exceeds INT_MAX";
        }

        std::vector<double> all_c;
        if (!local_err) {
            try {
                all_c.resize(static_cast<size_t>(tot_gather_64));
            } catch (const std::exception& e) {
                local_err = 1;
                err_msg = e.what();
            } catch (...) {
                local_err = 1;
                err_msg = "unknown exception allocating coordinate plane buffer";
            }
        }
        if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral_init:axis_gather")) {
            return;
        }

        gizmo_mpi_allgatherv_typed(uniq_loc.data(), n_loc,
                                   all_c.data(), counts.data(), displs.data(),
                                   sizeof(double), MPI_COMM_WORLD);

        std::vector<double> uniq_glob;
        try {
            std::sort(all_c.begin(), all_c.end());
            for (double x : all_c) {
                if (uniq_glob.empty() || std::abs(x - uniq_glob.back()) > tol) {
                    uniq_glob.push_back(x);
                }
            }
        } catch (const std::exception& e) {
            local_err = 1;
            err_msg = e.what();
        } catch (...) {
            local_err = 1;
            err_msg = "unknown exception deduplicating coordinate planes";
        }
        if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral_init:axis_dedup")) {
            return;
        }

        const int Nd = static_cast<int>(uniq_glob.size());
        if (Nd < 2) {
            if (ThisTask == 0) {
                std::printf("HYDRO_PSEUDOSPECTRAL error: detected only %d unique coordinate plane(s) along active axis %d.\n", Nd, d);
                std::fflush(stdout);
            }
            endrun(918202);
            gizmo_exit_bad_stop_if_requested("pseudospectral_init:planes");
            return;
        }

        const double dx_d = box_len[d] / static_cast<double>(Nd);
        const double x0_d = uniq_glob.front();

        bool uniform_ok = true;
        for (int k = 0; k < Nd; ++k) {
            if (std::abs(uniq_glob[static_cast<size_t>(k)] - (x0_d + static_cast<double>(k) * dx_d)) > 1.0e-4 * dx_d) {
                uniform_ok = false;
                break;
            }
        }
        if (!uniform_ok) {
            if (ThisTask == 0) {
                std::printf("HYDRO_PSEUDOSPECTRAL error: IC coordinates along axis %d are not uniformly spaced on [0, %g).\n",
                            d, box_len[d]);
                std::fflush(stdout);
            }
            endrun(918203);
            gizmo_exit_bad_stop_if_requested("pseudospectral_init:nonuniform");
            return;
        }

        All.PseudospectralN[d]      = Nd;
        All.PseudospectralOrigin[d] = x0_d;
        All.PseudospectralBoxLen[d] = box_len[d];
        All.PseudospectralDx[d]     = dx_d;
    }

    const long long n_grid = 1LL * All.PseudospectralN[0] * All.PseudospectralN[1] * All.PseudospectralN[2];
    if (n_grid != All.TotN_gas) {
        if (ThisTask == 0) {
            std::printf("HYDRO_PSEUDOSPECTRAL error: TotN_gas=%lld does not equal Cartesian grid size Nx*Ny*Nz=%d*%d*%d=%lld.\n",
                        static_cast<long long>(All.TotN_gas),
                        All.PseudospectralN[0], All.PseudospectralN[1], All.PseudospectralN[2], n_grid);
            std::fflush(stdout);
        }
        endrun(918204);
        gizmo_exit_bad_stop_if_requested("pseudospectral_init:count_mismatch");
        return;
    }

    // Refuse oversized grids cleanly before doing any further global allocations.
    if (!check_pseudospectral_memory_budget(
            All.PseudospectralN[0], All.PseudospectralN[1], All.PseudospectralN[2],
            "gizmo_pseudospectral_init")) {
        return;
    }

    // Verify exact 1-to-1 particle -> lattice bijection across all MPI ranks
    // using a bounded-memory chunked exact occupancy count (zero collisions for
    // any grid size; <= 16 MiB peak scratch per rank).
    int local_err = 0;
    std::string err_msg;
    long long loc_bad = 0;
    long long loc_cnt = 0;
    std::vector<long long> loc_gids;
    try {
        loc_gids.reserve(static_cast<size_t>(N_gas));
        for (int i = 0; i < N_gas; ++i) {
            if (P[i].Type != 0 || P[i].Mass <= 0) {
                ++loc_bad;
                continue;
            }
            for (int d = 0; d < NUMDIMS; ++d) {
                const double rel = static_cast<double>(P[i].Pos[d]) - All.PseudospectralOrigin[d];
                const double kf  = rel / All.PseudospectralDx[d];
                if (std::abs(kf - std::round(kf)) > 1.0e-4) {
                    ++loc_bad;
                }
            }
            const long long gid = particle_cartesian_gid(i);
            if (gid < 0 || gid >= n_grid) {
                ++loc_bad;
            } else {
                ++loc_cnt;
                loc_gids.push_back(gid);
            }
        }
        std::sort(loc_gids.begin(), loc_gids.end());
        for (size_t k = 1; k < loc_gids.size(); ++k) {
            if (loc_gids[k] == loc_gids[k - 1]) {
                ++loc_bad;
            }
        }
    } catch (const std::exception& e) {
        local_err = 1;
        err_msg = e.what();
    } catch (...) {
        local_err = 1;
        err_msg = "unknown exception preparing bijection check";
    }
    if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral_init:bijection_prep")) {
        return;
    }

    long long loc_pair[2] = {loc_bad, loc_cnt};
    long long glob_pair[2] = {0, 0};
    MPI_Allreduce(loc_pair, glob_pair, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    bool bijection_ok = (glob_pair[0] == 0) && (glob_pair[1] == n_grid);

    if (bijection_ok) {
        constexpr long long kOccChunkMax = 4194304LL; // 4M ints = 16 MiB max scratch
        const long long init_chunk = std::min<long long>(n_grid, kOccChunkMax);
        std::vector<int> occ_chunk;
        try {
            occ_chunk.resize(static_cast<size_t>(init_chunk), 0);
        } catch (const std::exception& e) {
            local_err = 1;
            err_msg = e.what();
        } catch (...) {
            local_err = 1;
            err_msg = "unknown exception allocating occupancy check buffer";
        }
        if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral_init:bijection_alloc")) {
            return;
        }

        size_t pos = 0;
        for (long long c0 = 0; c0 < n_grid && bijection_ok; c0 += kOccChunkMax) {
            const long long c1 = std::min<long long>(n_grid, c0 + kOccChunkMax);
            const int clen = static_cast<int>(c1 - c0);
            std::fill(occ_chunk.begin(), occ_chunk.begin() + clen, 0);
            while (pos < loc_gids.size() && loc_gids[pos] < c0) { ++pos; }
            while (pos < loc_gids.size() && loc_gids[pos] < c1) {
                occ_chunk[static_cast<size_t>(loc_gids[pos] - c0)] += 1;
                ++pos;
            }
            if (NTask > 1) {
                MPI_Allreduce(MPI_IN_PLACE, occ_chunk.data(), clen, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            }
            for (int k = 0; k < clen; ++k) {
                if (occ_chunk[static_cast<size_t>(k)] != 1) {
                    bijection_ok = false;
                    break;
                }
            }
        }
    }

    if (!bijection_ok) {
        if (ThisTask == 0) {
            std::printf("HYDRO_PSEUDOSPECTRAL error: gas particles do not form a 1-to-1 periodic Cartesian grid (%d x %d x %d).\n",
                        All.PseudospectralN[0], All.PseudospectralN[1], All.PseudospectralN[2]);
            std::fflush(stdout);
        }
        endrun(918205);
        gizmo_exit_bad_stop_if_requested("pseudospectral_init:bijection");
        return;
    }

    double v_cell = 1.0;
    double h_grid = 0.0;
    for (int d = 0; d < NUMDIMS; ++d) {
        v_cell *= All.PseudospectralDx[d];
        h_grid = std::max(h_grid, 1.5 * All.PseudospectralDx[d]);
    }
    All.PseudospectralCellVol = v_cell;
    All.Pseudospectral_Ti_Current = All.Ti_Current;

    for (int i = 0; i < N_gas; ++i) {
        if (P[i].Type == 0) {
            P[i].KernelRadius = h_grid;
        }
    }
    refresh_local_cell_primitives_and_zero_rates();
    gizmo_gpu_sync_all();

    if (ThisTask == 0) {
        uint64_t est_host = 0, est_dev = 0;
        estimate_pseudospectral_memory_bytes(
            All.PseudospectralN[0], All.PseudospectralN[1], All.PseudospectralN[2],
            est_host, est_dev);
        std::printf(
            "HYDRO_PSEUDOSPECTRAL initialized (replicated small-box solver): grid=(%d, %d, %d), "
            "origin=(%g, %g, %g), L=(%g, %g, %g), dx=(%g, %g, %g), V_cell=%g, split=%d, filter=%d, "
            "incompressible=%d, est_mem_per_rank=(%.1f MiB host, %.1f MiB device)\n",
            All.PseudospectralN[0], All.PseudospectralN[1], All.PseudospectralN[2],
            All.PseudospectralOrigin[0], All.PseudospectralOrigin[1], All.PseudospectralOrigin[2],
            All.PseudospectralBoxLen[0], All.PseudospectralBoxLen[1], All.PseudospectralBoxLen[2],
            All.PseudospectralDx[0], All.PseudospectralDx[1], All.PseudospectralDx[2],
            All.PseudospectralCellVol,
            static_cast<int>(HYDRO_PSEUDOSPECTRAL_SPLIT),
            static_cast<int>(HYDRO_PSEUDOSPECTRAL_FILTER),
#ifdef HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE
            1,
#else
            0,
#endif
            static_cast<double>(est_host) / (1024.0 * 1024.0),
            static_cast<double>(est_dev) / (1024.0 * 1024.0)
        );
        std::fflush(stdout);
    }
}

void gizmo_pseudospectral_before_first_kick(void)
{
    if (All.TotN_gas <= 0 || !(All.PseudospectralCellVol > 0.0)) {
        g_pre_kick_valid = false;
        g_pre_kick_vel.clear();
        return;
    }
    int local_err = 0;
    std::string err_msg;
    try {
        g_pre_kick_vel.resize(static_cast<size_t>(N_gas) * 3);
        for (int i = 0; i < N_gas; ++i) {
            const size_t base = 3 * static_cast<size_t>(i);
            g_pre_kick_vel[base + 0] = static_cast<double>(P[i].Vel[0]);
            g_pre_kick_vel[base + 1] = static_cast<double>(P[i].Vel[1]);
            g_pre_kick_vel[base + 2] = static_cast<double>(P[i].Vel[2]);
        }
        g_pre_kick_ti = All.Ti_Current;
        g_pre_kick_valid = true;
    } catch (const std::exception& e) {
        g_pre_kick_valid = false;
        g_pre_kick_vel.clear();
        local_err = 1;
        err_msg = e.what();
    } catch (...) {
        g_pre_kick_valid = false;
        g_pre_kick_vel.clear();
        local_err = 1;
        err_msg = "unknown exception saving pre-kick velocity";
    }
    collective_check_exception(local_err, err_msg, 918207, "pseudospectral:before_first_kick");
}

void gizmo_pseudospectral_prepare_midstep_snapshot(integertime snap_ti, integertime step_end_ti)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    g_midstep_backup = MidstepSnapshotBackup{};
    if (All.TotN_gas <= 0 || !(All.PseudospectralCellVol > 0.0)) { return; }

#ifdef HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE
    if (!All.PseudospectralIncompressibleInitialized) {
        if (!project_and_sync_incompressible_initial_state()) { return; }
        refresh_local_cell_primitives_and_zero_rates();
    }
#endif

    const integertime t0 = All.Pseudospectral_Ti_Current;
    if (snap_ti < t0 || step_end_ti <= t0) {
        refresh_local_cell_primitives_and_zero_rates();
        return;
    }

    const bool have_pre_kick =
        g_pre_kick_valid &&
        (g_pre_kick_ti == t0) &&
        (g_pre_kick_vel.size() == static_cast<size_t>(N_gas) * 3);

    int local_err = 0;
    std::string err_msg;
    try {
        g_midstep_backup.mass.resize(static_cast<size_t>(N_gas));
        g_midstep_backup.vel.resize(static_cast<size_t>(N_gas) * 3);
        g_midstep_backup.u_int.resize(static_cast<size_t>(N_gas));
        g_midstep_backup.rho0     = All.PseudospectralRho0;
        g_midstep_backup.p0_mean  = All.PseudospectralP0Mean;
        g_midstep_backup.inc_init = All.PseudospectralIncompressibleInitialized;
        for (int i = 0; i < N_gas; ++i) {
            g_midstep_backup.mass[static_cast<size_t>(i)]  = static_cast<double>(P[i].Mass);
            g_midstep_backup.u_int[static_cast<size_t>(i)] = static_cast<double>(CellP[i].InternalEnergy);
            const size_t base = 3 * static_cast<size_t>(i);
            g_midstep_backup.vel[base + 0] = static_cast<double>(P[i].Vel[0]);
            g_midstep_backup.vel[base + 1] = static_cast<double>(P[i].Vel[1]);
            g_midstep_backup.vel[base + 2] = static_cast<double>(P[i].Vel[2]);
        }
        g_midstep_backup.active = true;
    } catch (const std::exception& e) {
        g_midstep_backup = MidstepSnapshotBackup{};
        local_err = 1;
        err_msg = e.what();
    } catch (...) {
        g_midstep_backup = MidstepSnapshotBackup{};
        local_err = 1;
        err_msg = "unknown exception backing up state for mid-step snapshot";
    }
    if (!collective_check_exception(local_err, err_msg, 918207, "pseudospectral:midstep_backup")) {
        return;
    }

    // Scale the full-step first half-kick (dv_kick1 = v_kicked - v0) down to the
    // snapshot sub-interval [t0, snap_ti]: alpha = (snap_ti - t0) / (step_end_ti - t0).
    // Both partial kicks use the force from the start of the step (no force is evaluated
    // at snap_ti); this is for output only, the main step is restored afterwards.
    // At snap_ti == t0 (e.g. snapshot 0 at t=0), alpha = 0 so snapshot gets exact v0.
    const double alpha = static_cast<double>(snap_ti - t0) / static_cast<double>(step_end_ti - t0);
    if (have_pre_kick) {
        for (int i = 0; i < N_gas; ++i) {
            const size_t base = 3 * static_cast<size_t>(i);
            for (int k = 0; k < 3; ++k) {
                const double v0 = g_pre_kick_vel[base + k];
                const double dv_half = g_midstep_backup.vel[base + k] - v0;
                P[i].Vel[k] = v0 + alpha * dv_half;
            }
        }
    }

    if (snap_ti > t0) {
        const double dt_snap = static_cast<double>(snap_ti - t0) * All.Timebase_interval;
        if (!advance_euler_by_dt(dt_snap)) { return; }
        // Complete the sub-interval Strang kick so the snapshot velocity matches snap_ti.
        if (have_pre_kick) {
            for (int i = 0; i < N_gas; ++i) {
                const size_t base = 3 * static_cast<size_t>(i);
                for (int k = 0; k < 3; ++k) {
                    const double dv_half = g_midstep_backup.vel[base + k] - g_pre_kick_vel[base + k];
                    P[i].Vel[k] += alpha * dv_half;
                }
            }
        }
    }

    refresh_local_cell_primitives_and_zero_rates();
    gizmo_gpu_sync_all();
}

void gizmo_pseudospectral_restore_after_midstep_snapshot(void)
{
    if (!g_midstep_backup.active) { return; }
    for (int i = 0; i < N_gas; ++i) {
        P[i].Mass = g_midstep_backup.mass[static_cast<size_t>(i)];
        CellP[i].InternalEnergy = g_midstep_backup.u_int[static_cast<size_t>(i)];
        const size_t base = 3 * static_cast<size_t>(i);
        P[i].Vel[0] = g_midstep_backup.vel[base + 0];
        P[i].Vel[1] = g_midstep_backup.vel[base + 1];
        P[i].Vel[2] = g_midstep_backup.vel[base + 2];
    }
    All.PseudospectralRho0 = g_midstep_backup.rho0;
    All.PseudospectralP0Mean = g_midstep_backup.p0_mean;
    All.PseudospectralIncompressibleInitialized = g_midstep_backup.inc_init;
    g_midstep_backup = MidstepSnapshotBackup{};
    refresh_local_cell_primitives_and_zero_rates();
    gizmo_gpu_sync_all();
}

void gizmo_pseudospectral_advance_to_ti(integertime target_ti)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    if (All.TotN_gas <= 0 || !(All.PseudospectralCellVol > 0.0)) { return; }

#ifdef HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE
    if (!All.PseudospectralIncompressibleInitialized) {
        if (!project_and_sync_incompressible_initial_state()) { return; }
        refresh_local_cell_primitives_and_zero_rates();
    }
#endif

    const integertime prev_ti = All.Pseudospectral_Ti_Current;
    if (target_ti <= prev_ti) {
        refresh_local_cell_primitives_and_zero_rates();
        return;
    }

    const double dt_phys = static_cast<double>(target_ti - prev_ti) * All.Timebase_interval;
    if (!(dt_phys > 0.0)) {
        All.Pseudospectral_Ti_Current = target_ti;
        g_pre_kick_valid = false;
        refresh_local_cell_primitives_and_zero_rates();
        gizmo_gpu_sync_all();
        return;
    }

    if (!advance_euler_by_dt(dt_phys)) {
        return;
    }

    All.Pseudospectral_Ti_Current = target_ti;
    g_pre_kick_valid = false;
    refresh_local_cell_primitives_and_zero_rates();
    gizmo_gpu_sync_all();
}

void gizmo_pseudospectral_hydro_forces(void)
{
    gizmo_pseudospectral_advance_to_ti(All.Ti_Current);
}

namespace {
struct PsRollbackState {
    bool valid = false;
    bool pre_kick_valid = false;
    integertime pre_kick_ti = 0;
    std::vector<double> pre_kick_vel;
};
static PsRollbackState g_ps_rb;
} /* anonymous namespace */

void gizmo_pseudospectral_save_rollback_state(void)
{
    g_ps_rb.pre_kick_valid = g_pre_kick_valid;
    g_ps_rb.pre_kick_ti    = g_pre_kick_ti;
    g_ps_rb.pre_kick_vel   = g_pre_kick_vel;
    g_ps_rb.valid          = true;
}

void gizmo_pseudospectral_restore_rollback_state(void)
{
    if(!g_ps_rb.valid) {return;}
    g_pre_kick_valid = g_ps_rb.pre_kick_valid;
    g_pre_kick_ti    = g_ps_rb.pre_kick_ti;
    g_pre_kick_vel   = g_ps_rb.pre_kick_vel;
    g_midstep_backup = MidstepSnapshotBackup{};
    refresh_local_cell_primitives_and_zero_rates();
    gizmo_gpu_sync_all();
    g_ps_rb.valid = false;
}

void gizmo_pseudospectral_release(void)
{
    g_pre_kick_valid = false;
    g_pre_kick_vel.clear();
    g_midstep_backup = MidstepSnapshotBackup{};
    g_ps_rb = PsRollbackState{};
    g_ps_runtime.reset();
}

#endif // HYDRO_PSEUDOSPECTRAL
