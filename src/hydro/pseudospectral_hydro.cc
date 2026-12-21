/*! \file pseudospectral_hydro.cc
 *  \brief GIZMO runtime integration for periodic Cartesian pseudospectral Euler
 *         hydrodynamics (HYDRO_PSEUDOSPECTRAL), bridging GIZMO's particle/cell
 *         arrays (P, CellP) across MPI ranks to the C++20 + Kokkos device
 *         pseudospectral solver (pseudospectral_hydro.h) and optional FFTW3-MPI
 *         distributed slab backend (HYDRO_PSEUDOSPECTRAL_FFTW_MPI).
 */

#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"  /* before allvars.h, as in the other GPU translation units */
#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef HYDRO_PSEUDOSPECTRAL

#include "pseudospectral_hydro.h"

#ifdef HYDRO_PSEUDOSPECTRAL_FFTW_MPI
#include "../gravity/myfftw3.h"
#endif

namespace {

namespace ps = gizmo_pseudospectral;
using ExecSpace = Kokkos::DefaultExecutionSpace;
using Grid3D    = ps::BoxGrid3D<ExecSpace>;
using FFT3D     = ps::KokkosFFT3D<ExecSpace>;
using Solver3D  = ps::PseudospectralSolver3D<ExecSpace>;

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

inline long long xor_0_to_n_minus_1(long long n)
{
    if (n <= 0) { return 0; }
    const long long m = n - 1;
    switch (m & 3LL) {
        case 0: return m;
        case 1: return 1;
        case 2: return m + 1;
        default: return 0;
    }
}

struct KokkosPseudospectralRuntime {
    Grid3D   grid;
    Solver3D solver;
    FFT3D::RealBatchView u_phys;
    FFT3D::CplxBatchView u_hat;
    FFT3D::RealBatchView vel_phys;
    FFT3D::CplxBatchView vel_hat;
    FFT3D::CplxBatchView p_hat;
    FFT3D::RealBatchView p_phys;

    explicit KokkosPseudospectralRuntime(double gam)
        : grid(Grid3D::make(
              {All.PseudospectralN[0], All.PseudospectralN[1], All.PseudospectralN[2]},
              {All.PseudospectralBoxLen[0], All.PseudospectralBoxLen[1], All.PseudospectralBoxLen[2]},
              {All.PseudospectralOrigin[0], All.PseudospectralOrigin[1], All.PseudospectralOrigin[2]},
              configured_filter_mode())),
          solver(grid, gam, configured_split_form(), ps::Stepper::CarpenterKennedy45),
          u_phys("gizmo_ps_u_phys", 5, static_cast<size_t>(grid.n_phys)),
          u_hat("gizmo_ps_u_hat", 5, static_cast<size_t>(grid.n_hat)),
          vel_phys("gizmo_ps_vel_phys", 3, static_cast<size_t>(grid.n_phys)),
          vel_hat("gizmo_ps_vel_hat", 3, static_cast<size_t>(grid.n_hat)),
          p_hat("gizmo_ps_p_hat", 1, static_cast<size_t>(grid.n_hat)),
          p_phys("gizmo_ps_p_phys", 1, static_cast<size_t>(grid.n_phys))
    {}
};

std::unique_ptr<KokkosPseudospectralRuntime> g_ps_runtime;

KokkosPseudospectralRuntime& ensure_runtime()
{
    const double gam = configured_gamma();
    if (!g_ps_runtime ||
        g_ps_runtime->grid.Nx != All.PseudospectralN[0] ||
        g_ps_runtime->grid.Ny != All.PseudospectralN[1] ||
        g_ps_runtime->grid.Nz != All.PseudospectralN[2]) {
        g_ps_runtime = std::make_unique<KokkosPseudospectralRuntime>(gam);
    }
    return *g_ps_runtime;
}

#ifdef HYDRO_PSEUDOSPECTRAL_FFTW_MPI
// Distributed FFTW3-MPI 3D r2c/c2r slab transform helper for multi-node CPU runs
// when 3D (Nx, Ny, Nz > 1) slabs are requested via HYDRO_PSEUDOSPECTRAL_FFTW_MPI.
struct FftwMpiSlabPlans {
    int Nx = 0, Ny = 0, Nz = 0, Kz = 0;
    ptrdiff_t alloc_local = 0;
    ptrdiff_t local_n0 = 0;
    ptrdiff_t local_0_start = 0;
    std::vector<int> slab_owner;
    std::vector<ptrdiff_t> rank_n0;
    std::vector<ptrdiff_t> rank_start0;
    fftw_real*    r_buf = nullptr;
    fftw_complex* c_buf = nullptr;
    fftw_plan     fwd_plan = nullptr;
    fftw_plan     inv_plan = nullptr;

    FftwMpiSlabPlans(int nx, int ny, int nz)
        : Nx(nx), Ny(ny), Nz(nz), Kz(nz / 2 + 1)
    {
        static bool fftw_inited = false;
        if (!fftw_inited) {
            fftw_mpi_init();
            fftw_inited = true;
        }
        alloc_local = fftw_mpi_local_size_3d(Nx, Ny, Kz, MPI_COMM_WORLD, &local_n0, &local_0_start);
        const ptrdiff_t safe_alloc = std::max<ptrdiff_t>(1, alloc_local);
        r_buf = fftw_alloc_real(static_cast<size_t>(2 * safe_alloc));
        c_buf = fftw_alloc_complex(static_cast<size_t>(safe_alloc));
        fwd_plan = fftw_mpi_plan_dft_r2c_3d(Nx, Ny, Nz, r_buf, c_buf, MPI_COMM_WORLD, FFTW_ESTIMATE);
        inv_plan = fftw_mpi_plan_dft_c2r_3d(Nx, Ny, Nz, c_buf, r_buf, MPI_COMM_WORLD, FFTW_ESTIMATE);

        rank_n0.resize(NTask, 0);
        rank_start0.resize(NTask, 0);
        long long loc_pair[2] = {static_cast<long long>(local_n0), static_cast<long long>(local_0_start)};
        std::vector<long long> all_pairs(2 * NTask, 0);
        MPI_Allgather(loc_pair, 2, MPI_LONG_LONG, all_pairs.data(), 2, MPI_LONG_LONG, MPI_COMM_WORLD);
        slab_owner.assign(Nx, 0);
        for (int r = 0; r < NTask; ++r) {
            rank_n0[r]     = static_cast<ptrdiff_t>(all_pairs[2 * r]);
            rank_start0[r] = static_cast<ptrdiff_t>(all_pairs[2 * r + 1]);
            for (ptrdiff_t ix = 0; ix < rank_n0[r]; ++ix) {
                slab_owner[static_cast<size_t>(rank_start0[r] + ix)] = r;
            }
        }
    }

    ~FftwMpiSlabPlans()
    {
        if (fwd_plan) { fftw_destroy_plan(fwd_plan); }
        if (inv_plan) { fftw_destroy_plan(inv_plan); }
        if (r_buf) { fftw_free(r_buf); }
        if (c_buf) { fftw_free(c_buf); }
    }

    void r2c_global_to_global(const double* phys_glob, Kokkos::complex<double>* hat_glob)
    {
        const int pad_z = 2 * Kz;
        for (ptrdiff_t lx = 0; lx < local_n0; ++lx) {
            const ptrdiff_t gx = local_0_start + lx;
            for (int iy = 0; iy < Ny; ++iy) {
                const double* src = phys_glob + ((gx * Ny + iy) * Nz);
                fftw_real* dst = r_buf + ((lx * Ny + iy) * pad_z);
                for (int iz = 0; iz < Nz; ++iz) { dst[iz] = static_cast<fftw_real>(src[iz]); }
                for (int iz = Nz; iz < pad_z; ++iz) { dst[iz] = 0; }
            }
        }
        fftw_execute(fwd_plan);

        const int loc_cplx_doubles = static_cast<int>(2 * local_n0 * Ny * Kz);
        std::vector<int> counts(NTask, 0), displs(NTask, 0);
        int disp = 0;
        for (int r = 0; r < NTask; ++r) {
            counts[r] = static_cast<int>(2 * rank_n0[r] * Ny * Kz);
            displs[r] = disp;
            disp += counts[r];
        }
        MPI_Allgatherv(reinterpret_cast<const double*>(c_buf), loc_cplx_doubles, MPI_DOUBLE,
                       reinterpret_cast<double*>(hat_glob), counts.data(), displs.data(),
                       MPI_DOUBLE, MPI_COMM_WORLD);
    }
};
std::unique_ptr<FftwMpiSlabPlans> g_fftw_mpi_plans;
#endif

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
}

void gather_global_fields_from_particles(int n_comp, const std::vector<double>& loc_vals, std::vector<double>& glob_grid)
{
    const long long n_tot = All.TotN_gas;
    glob_grid.assign(static_cast<size_t>(n_comp) * static_cast<size_t>(n_tot), 0.0);

    std::vector<long long> loc_gids(static_cast<size_t>(N_gas));
    for (int i = 0; i < N_gas; ++i) {
        loc_gids[static_cast<size_t>(i)] = particle_cartesian_gid(i);
    }

    if (NTask == 1) {
        for (int i = 0; i < N_gas; ++i) {
            const long long gid = loc_gids[static_cast<size_t>(i)];
            for (int c = 0; c < n_comp; ++c) {
                glob_grid[static_cast<size_t>(c) * static_cast<size_t>(n_tot) + static_cast<size_t>(gid)] =
                    loc_vals[static_cast<size_t>(i) * static_cast<size_t>(n_comp) + static_cast<size_t>(c)];
            }
        }
        return;
    }

    int n_loc = N_gas;
    std::vector<int> counts(NTask, 0), displs(NTask, 0);
    MPI_Allgather(&n_loc, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int tot_recv = 0;
    for (int r = 0; r < NTask; ++r) {
        displs[r] = tot_recv;
        tot_recv += counts[r];
    }

    std::vector<long long> all_gids(static_cast<size_t>(tot_recv));
    MPI_Allgatherv(loc_gids.data(), n_loc, MPI_LONG_LONG,
                   all_gids.data(), counts.data(), displs.data(), MPI_LONG_LONG, MPI_COMM_WORLD);

    std::vector<int> vcounts(NTask, 0), vdispls(NTask, 0);
    for (int r = 0; r < NTask; ++r) {
        vcounts[r] = counts[r] * n_comp;
        vdispls[r] = displs[r] * n_comp;
    }
    std::vector<double> all_vals(static_cast<size_t>(tot_recv) * static_cast<size_t>(n_comp));
    MPI_Allgatherv(loc_vals.data(), n_loc * n_comp, MPI_DOUBLE,
                   all_vals.data(), vcounts.data(), vdispls.data(), MPI_DOUBLE, MPI_COMM_WORLD);

    for (int k = 0; k < tot_recv; ++k) {
        const long long gid = all_gids[static_cast<size_t>(k)];
        for (int c = 0; c < n_comp; ++c) {
            glob_grid[static_cast<size_t>(c) * static_cast<size_t>(n_tot) + static_cast<size_t>(gid)] =
                all_vals[static_cast<size_t>(k) * static_cast<size_t>(n_comp) + static_cast<size_t>(c)];
        }
    }
}

#ifdef HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE
void project_and_sync_incompressible_initial_state()
{
    auto& rt = ensure_runtime();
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

    std::vector<double> loc_vel(static_cast<size_t>(N_gas) * 3, 0.0);
    for (int i = 0; i < N_gas; ++i) {
        loc_vel[3 * i + 0] = P[i].Vel[0] * inv_a;
        loc_vel[3 * i + 1] = P[i].Vel[1] * inv_a;
        loc_vel[3 * i + 2] = P[i].Vel[2] * inv_a;
    }
    std::vector<double> glob_vel;
    gather_global_fields_from_particles(3, loc_vel, glob_vel);

    auto vel_h = Kokkos::create_mirror_view(rt.vel_phys);
    const long long n_tot = All.TotN_gas;
    for (int c = 0; c < 3; ++c) {
        for (long long g = 0; g < n_tot; ++g) {
            vel_h(c, g) = glob_vel[static_cast<size_t>(c) * static_cast<size_t>(n_tot) + static_cast<size_t>(g)];
        }
    }
    Kokkos::deep_copy(rt.vel_phys, vel_h);

    rt.solver.vel_phys_to_inc_hat(rt.vel_phys, rt.vel_hat);
    rt.solver.hat_to_phys(rt.vel_hat, rt.vel_phys, 3);
    rt.solver.recover_pressure_incompressible(rt.vel_hat, rt.p_hat, rt.p_phys, rho0, p0_mean);

    Kokkos::deep_copy(vel_h, rt.vel_phys);
    auto p_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rt.p_phys);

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
    All.PseudospectralIncompressibleInitialized = 1;
    gizmo_gpu_sync_all();
}
#endif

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

    if (All.ComovingIntegrationOn) {
        if (ThisTask == 0) {
            std::printf("HYDRO_PSEUDOSPECTRAL error: ComovingIntegrationOn=1 is not supported (requires Newtonian periodic box).\n");
            std::fflush(stdout);
        }
        endrun(918200);
        gizmo_exit_bad_stop_if_requested("pseudospectral_init:comoving");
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

        std::vector<double> coords;
        coords.reserve(static_cast<size_t>(N_gas));
        for (int i = 0; i < N_gas; ++i) {
            if (P[i].Type == 0 && P[i].Mass > 0) {
                coords.push_back(static_cast<double>(P[i].Pos[d]));
            }
        }
        const double approx_dx = box_len[d] / std::pow(static_cast<double>(All.TotN_gas), 1.0 / static_cast<double>(NUMDIMS));
        const double tol = 1.0e-5 * approx_dx;

        std::sort(coords.begin(), coords.end());
        std::vector<double> uniq_loc;
        for (double x : coords) {
            if (uniq_loc.empty() || std::abs(x - uniq_loc.back()) > tol) {
                uniq_loc.push_back(x);
            }
        }

        int n_loc = static_cast<int>(uniq_loc.size());
        std::vector<int> counts(NTask, 0), displs(NTask, 0);
        MPI_Allgather(&n_loc, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        int tot_gather = 0;
        for (int r = 0; r < NTask; ++r) {
            displs[r] = tot_gather;
            tot_gather += counts[r];
        }

        std::vector<double> all_c(static_cast<size_t>(tot_gather));
        MPI_Allgatherv(uniq_loc.data(), n_loc, MPI_DOUBLE,
                       all_c.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        std::sort(all_c.begin(), all_c.end());

        std::vector<double> uniq_glob;
        for (double x : all_c) {
            if (uniq_glob.empty() || std::abs(x - uniq_glob.back()) > tol) {
                uniq_glob.push_back(x);
            }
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

    // Verify exact particle -> lattice bijection across all MPI ranks.
    long long loc_bad = 0;
    long long loc_cnt = 0;
    long long loc_xor = 0;
    double loc_sum = 0.0;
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
            loc_xor ^= gid;
            loc_sum += static_cast<double>(gid);
        }
    }

    long long glob_bad = 0, glob_cnt = 0, glob_xor = 0;
    double glob_sum = 0.0;
    MPI_Allreduce(&loc_bad, &glob_bad, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_cnt, &glob_cnt, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_xor, &glob_xor, 1, MPI_LONG_LONG, MPI_BXOR, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_sum, &glob_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    const double expected_sum = 0.5 * static_cast<double>(n_grid) * static_cast<double>(n_grid - 1);
    bool bijection_ok = (glob_bad == 0) &&
                        (glob_cnt == n_grid) &&
                        (glob_xor == xor_0_to_n_minus_1(n_grid)) &&
                        (std::abs(glob_sum - expected_sum) <= 1.0e-3 * std::max(1.0, expected_sum));

    if (bijection_ok && n_grid <= 4194304LL) {
        std::vector<int> occ_loc(static_cast<size_t>(n_grid), 0);
        for (int i = 0; i < N_gas; ++i) {
            occ_loc[static_cast<size_t>(particle_cartesian_gid(i))] += 1;
        }
        if (NTask > 1) {
            MPI_Allreduce(MPI_IN_PLACE, occ_loc.data(), static_cast<int>(n_grid), MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        }
        for (long long g = 0; g < n_grid; ++g) {
            if (occ_loc[static_cast<size_t>(g)] != 1) {
                bijection_ok = false;
                break;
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
        std::printf(
            "HYDRO_PSEUDOSPECTRAL initialized: grid=(%d, %d, %d), origin=(%g, %g, %g), L=(%g, %g, %g), "
            "dx=(%g, %g, %g), V_cell=%g, split=%d, filter=%d, incompressible=%d\n",
            All.PseudospectralN[0], All.PseudospectralN[1], All.PseudospectralN[2],
            All.PseudospectralOrigin[0], All.PseudospectralOrigin[1], All.PseudospectralOrigin[2],
            All.PseudospectralBoxLen[0], All.PseudospectralBoxLen[1], All.PseudospectralBoxLen[2],
            All.PseudospectralDx[0], All.PseudospectralDx[1], All.PseudospectralDx[2],
            All.PseudospectralCellVol,
            static_cast<int>(HYDRO_PSEUDOSPECTRAL_SPLIT),
            static_cast<int>(HYDRO_PSEUDOSPECTRAL_FILTER),
#ifdef HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE
            1
#else
            0
#endif
        );
        std::fflush(stdout);
    }
}

void gizmo_pseudospectral_advance_to_ti(integertime target_ti)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    if (All.TotN_gas <= 0 || !(All.PseudospectralCellVol > 0.0)) { return; }

#ifdef HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE
    if (!All.PseudospectralIncompressibleInitialized) {
        project_and_sync_incompressible_initial_state();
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
        refresh_local_cell_primitives_and_zero_rates();
        gizmo_gpu_sync_all();
        return;
    }

    auto& rt = ensure_runtime();
    const double V_cell = All.PseudospectralCellVol;
    const double gam = configured_gamma();
    const double inv_a = 1.0 / All.cf_atime;
    const long long n_tot = All.TotN_gas;

#ifdef HYDRO_PSEUDOSPECTRAL_INCOMPRESSIBLE
    const double rho0    = All.PseudospectralRho0;
    const double p0_mean = All.PseudospectralP0Mean;

    std::vector<double> loc_vel(static_cast<size_t>(N_gas) * 3, 0.0);
    for (int i = 0; i < N_gas; ++i) {
        loc_vel[3 * i + 0] = P[i].Vel[0] * inv_a;
        loc_vel[3 * i + 1] = P[i].Vel[1] * inv_a;
        loc_vel[3 * i + 2] = P[i].Vel[2] * inv_a;
    }
    std::vector<double> glob_vel;
    gather_global_fields_from_particles(3, loc_vel, glob_vel);

    auto vel_h = Kokkos::create_mirror_view(rt.vel_phys);
    for (int c = 0; c < 3; ++c) {
        for (long long g = 0; g < n_tot; ++g) {
            vel_h(c, g) = glob_vel[static_cast<size_t>(c) * static_cast<size_t>(n_tot) + static_cast<size_t>(g)];
        }
    }
    Kokkos::deep_copy(rt.vel_phys, vel_h);

    rt.solver.vel_phys_to_inc_hat(rt.vel_phys, rt.vel_hat);
    const double cfl_sub = std::min(std::max(All.CourantFac, 0.05), 0.50);
    rt.solver.advance_incompressible(rt.vel_hat, 0.0, dt_phys, cfl_sub);
    rt.solver.hat_to_phys(rt.vel_hat, rt.vel_phys, 3);
    rt.solver.recover_pressure_incompressible(rt.vel_hat, rt.p_hat, rt.p_phys, rho0, p0_mean);

    Kokkos::deep_copy(vel_h, rt.vel_phys);
    auto p_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rt.p_phys);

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
#else
    // Gather conserved state (rho, rho*ux, rho*uy, rho*uz, E) across MPI ranks.
    std::vector<double> loc_cons(static_cast<size_t>(N_gas) * 5, 0.0);
    for (int i = 0; i < N_gas; ++i) {
        const double rho = std::max(static_cast<double>(P[i].Mass) / V_cell, Solver3D::RHO_FLOOR);
        const double ux  = static_cast<double>(P[i].Vel[0]) * inv_a;
        const double uy  = static_cast<double>(P[i].Vel[1]) * inv_a;
        const double uz  = (NUMDIMS == 3) ? (static_cast<double>(P[i].Vel[2]) * inv_a) : 0.0;
        const double u_int = std::max(static_cast<double>(CellP[i].InternalEnergy), All.MinEgySpec);
        const double E_tot = rho * u_int + 0.5 * rho * (ux * ux + uy * uy + uz * uz);

        loc_cons[5 * i + 0] = rho;
        loc_cons[5 * i + 1] = rho * ux;
        loc_cons[5 * i + 2] = (NUMDIMS >= 2) ? (rho * uy) : 0.0;
        loc_cons[5 * i + 3] = (NUMDIMS == 3) ? (rho * uz) : 0.0;
        loc_cons[5 * i + 4] = E_tot;
    }

    std::vector<double> glob_cons;
    gather_global_fields_from_particles(5, loc_cons, glob_cons);

    auto u_h = Kokkos::create_mirror_view(rt.u_phys);
    for (int c = 0; c < 5; ++c) {
        for (long long g = 0; g < n_tot; ++g) {
            u_h(c, g) = glob_cons[static_cast<size_t>(c) * static_cast<size_t>(n_tot) + static_cast<size_t>(g)];
        }
    }
    Kokkos::deep_copy(rt.u_phys, u_h);

#ifdef HYDRO_PSEUDOSPECTRAL_FFTW_MPI
    if (rt.grid.Nz > 1 && NTask > 1) {
        if (!g_fftw_mpi_plans ||
            g_fftw_mpi_plans->Nx != rt.grid.Nx ||
            g_fftw_mpi_plans->Ny != rt.grid.Ny ||
            g_fftw_mpi_plans->Nz != rt.grid.Nz) {
            g_fftw_mpi_plans = std::make_unique<FftwMpiSlabPlans>(rt.grid.Nx, rt.grid.Ny, rt.grid.Nz);
        }
        auto uhat_h = Kokkos::create_mirror_view(rt.u_hat);
        for (int c = 0; c < 5; ++c) {
            g_fftw_mpi_plans->r2c_global_to_global(
                glob_cons.data() + static_cast<size_t>(c) * static_cast<size_t>(n_tot),
                uhat_h.data() + static_cast<size_t>(c) * static_cast<size_t>(rt.grid.n_hat));
        }
        Kokkos::deep_copy(rt.u_hat, uhat_h);
        rt.solver.apply_spectral_filter_inplace(rt.u_hat, 5, false);
    } else
#endif
    {
        rt.solver.phys_to_hat(rt.u_phys, rt.u_hat, 5);
    }

    // Internal RK4 sub-cycling cap guarantees 4th-order RK stability even if CourantFac > 0.45.
    const double cfl_sub = std::min(std::max(All.CourantFac, 0.05), 0.45);
    rt.solver.advance_compressible(rt.u_hat, 0.0, dt_phys, cfl_sub);
    rt.solver.hat_to_phys(rt.u_hat, rt.u_phys, 5);

    Kokkos::deep_copy(u_h, rt.u_phys);

    for (int i = 0; i < N_gas; ++i) {
        const long long gid = particle_cartesian_gid(i);
        const double rho = std::max(u_h(0, gid), Solver3D::RHO_FLOOR);
        const double inv_rho = 1.0 / rho;
        const double ux = u_h(1, gid) * inv_rho;
        const double uy = (NUMDIMS >= 2) ? (u_h(2, gid) * inv_rho) : 0.0;
        const double uz = (NUMDIMS == 3) ? (u_h(3, gid) * inv_rho) : 0.0;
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
#endif

    All.Pseudospectral_Ti_Current = target_ti;
    refresh_local_cell_primitives_and_zero_rates();
    gizmo_gpu_sync_all();
}

void gizmo_pseudospectral_hydro_forces(void)
{
    gizmo_pseudospectral_advance_to_ti(All.Ti_Current);
}

void gizmo_pseudospectral_release(void)
{
#ifdef HYDRO_PSEUDOSPECTRAL_FFTW_MPI
    g_fftw_mpi_plans.reset();
#endif
    g_ps_runtime.reset();
}

#endif // HYDRO_PSEUDOSPECTRAL
