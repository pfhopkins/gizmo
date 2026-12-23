/* differentiable_hydro_mhd.cc -- Reverse-mode adjoint engine wired directly
 * into GIZMO's MFM/MFV hydro corridor (P[], CellP[], corridor_csr) and KDK
 * timestep loop with Griewank-Walther Revolve binomial checkpointing.
 *
 * Forward pass executes GIZMO's own do_first_halfstep_kick -> move_particles ->
 * density -> hydro_gradient_calc -> hydro_force -> do_second_halfstep_kick
 * unchanged. During the reverse sweep, each step is replayed from the nearest
 * Revolve checkpoint and differentiated directly on GIZMO's live P[], CellP[],
 * corridor CSR, and MPI ghost pool via Kokkos parallel_for kernels.
 */

#include <mpi.h>
#include <hdf5.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <climits>
#include <unordered_map>
#include <vector>

#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h" /* MUST precede allvars.h for GPU_OBJS TUs */
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../mesh/kernel.h"
#include "../mesh/neighbor_loop_runner.h"
#include "../core/timestep_functions.h"
#include "../core/predict_functions.h"
#include "../system/gpu_particles_arena.h"
#include "hydro_corridor.h"
#include "gradient_functions.h"
#include "reconstruct_face_states.h"
#include "compute_finitevol_faces_functions.h"
#include "hydro_structs.h"
#include "reimann.h"

#ifdef HYDRO_DIFFERENTIABLE
#include "differentiable_hydro_mhd.h"

/* Ghost provenance accessors from mesh/ghost_exchange.cc */
extern int  ghost_get_num_local(void);
extern int  ghost_get_num_ghosts(void);
extern int *ghost_get_home_rank(void);
extern int *ghost_get_home_index(void);

namespace {

/* Compact canonical gas-particle state for bounded Revolve checkpoints */
struct DiffGasRecord {
    MyIDType id;
    double pos[3];
    double vel[3];
    double mass;
    double kernel_radius;
    double internal_energy;
    double internal_energy_pred;
    double vel_pred[3];
    double density;
    double pressure;
    double hydro_accel[3];
    double dt_internal_energy;
    double max_signal_vel;
    double drkern_ngb_factor;
    double particle_div_vel;
    double condition_number;
    double face_closure_error;
    double num_ngb;
    short int timebin;
    integertime ti_current;
    integertime ti_begstep;
    integertime dt_step;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    double mass_true;
    double dt_mass;
    double dmass;
    double particle_vel[3];
#endif
#ifdef MAGNETIC
    double b[3];
    double b_pred[3];
    double dt_b[3];
    double div_b;
    double face_area[3];
#ifdef DIVBCLEANING_DEDNER
    double phi;
    double phi_pred;
    double dt_phi;
#endif
#endif
};

struct DiffCheckpoint {
    int step_index = -1;
    integertime ti_current = 0;
    integertime prev_ti_current = 0;
    long long num_current_ti_step = 0;
    double time_val = 0.0;
    double timestep = 0.0;
    int highest_active_timebin = 0;
    int highest_occupied_timebin = 0;
#ifdef DIVBCLEANING_DEDNER
    double fastest_wave_speed = 0.0;
    double fastest_wave_decay = 0.0;
#endif
    std::vector<DiffGasRecord> gas;
};

/* Per-particle adjoint vector carried backward across KDK steps */
struct DiffAdjointParticle {
    MyIDType id = 0;
    double pos_bar[3] = {0.0, 0.0, 0.0};
    double vel_bar[3] = {0.0, 0.0, 0.0};
    double mass_bar = 0.0;
    double u_bar = 0.0;
    double acc_bar[3] = {0.0, 0.0, 0.0};
    double du_bar = 0.0;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    double mass_true_bar = 0.0;
    double dmass_rate_bar = 0.0;
    double d_dmass_bar = 0.0;
    double pvel_bar[3] = {0.0, 0.0, 0.0};
#endif
#ifdef MAGNETIC
    double b_bar[3] = {0.0, 0.0, 0.0};
    double dt_b_bar[3] = {0.0, 0.0, 0.0};
    double div_b_bar = 0.0;
    double max_sigvel_bar = 0.0;
    double rho_ext_bar = 0.0;
    double h_ext_bar = 0.0;
#ifdef DIVBCLEANING_DEDNER
    double phi_bar = 0.0;
    double dt_phi_bar = 0.0;
#endif
#endif
};

/* Pre-final raw hydro force accumulators captured right before hydro_final_operations_and_cleanup() */
struct DiffRawHydroPreFinal {
    double acc_raw[3];
    double dt_u_raw;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    double dt_mass_raw;
    double dmass_raw;
#endif
#ifdef MAGNETIC
    double dt_b_raw[3];
    double div_b_raw;
    double face_area_raw[3];
#ifdef DIVBCLEANING_DEDNER
    double dt_b_phicorr_raw[3];
    double dt_phi_raw;
#endif
#endif
};

/* The adjoint loops run on the host: their work arrays are std::vector, and they read P[], CellP[] and the host copy of the corridor list,
 * which hydro_final_operations_and_cleanup has just updated there. */
using DiffHostRange = Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>;

/* File-static runtime state for HYDRO_DIFFERENTIABLE (UpperCamelCase globals per GIZMO style) */
static bool DiffInitialized = false;                /*!< tracks whether differentiable runtime is initialized */
static bool DiffReplaying = false;                  /*!< true during Revolve replay in the reverse sweep */
static int  DiffCorridorAdjointMode = 0;            /*!< 0=off, 1=full step adjoint, 2=initial t0 corridor-only adjoint */
static int  DiffTotalSteps = 0;                     /*!< total forward steps completed in this run */
static double DiffCurrentReplayDt = 0.0;            /*!< physical timestep dt of the step currently being differentiated */
static DiffCheckpoint DiffIcCheckpoint;             /*!< checkpoint at t=t0 before initial compute_hydro_densities_and_forces */
static DiffCheckpoint DiffPreStepSnapshot;          /*!< state immediately before the target step n during reverse replay */
static std::vector<DiffCheckpoint> DiffRevolveStack;/*!< bounded Revolve binomial checkpoint stack */
static std::vector<DiffAdjointParticle> DiffAdjointState; /*!< live per-local-particle adjoint vector during reverse sweep */
static std::vector<DiffRawHydroPreFinal> DiffRawPreFinal; /*!< raw pre-cleanup hydro accumulators on armed reverse step */

/* Pack current local P[] / CellP[] into a compact checkpoint */
static void capture_checkpoint(int step_idx, DiffCheckpoint &ckpt)
{
    ckpt.step_index = step_idx;
    ckpt.ti_current = All.Ti_Current;
    ckpt.prev_ti_current = All.Previous_Ti_Current;
    ckpt.num_current_ti_step = All.NumCurrentTiStep;
    ckpt.time_val = All.Time;
    ckpt.timestep = All.TimeStep;
    ckpt.highest_active_timebin = All.HighestActiveTimeBin;
    ckpt.highest_occupied_timebin = All.HighestOccupiedTimeBin;
#ifdef DIVBCLEANING_DEDNER
    ckpt.fastest_wave_speed = All.FastestWaveSpeed;
    ckpt.fastest_wave_decay = All.FastestWaveDecay;
#endif
    ckpt.gas.resize(N_gas);
    for(int i = 0; i < N_gas; ++i)
    {
        DiffGasRecord &r = ckpt.gas[i];
        r.id = P[i].ID;
        for(int d = 0; d < 3; ++d)
        {
            r.pos[d] = P[i].Pos[d];
            r.vel[d] = P[i].Vel[d];
            r.vel_pred[d] = CellP[i].VelPred[d];
            r.hydro_accel[d] = CellP[i].HydroAccel[d];
        }
        r.mass = P[i].Mass;
        r.kernel_radius = P[i].KernelRadius;
        r.internal_energy = CellP[i].InternalEnergy;
        r.internal_energy_pred = CellP[i].InternalEnergyPred;
        r.density = CellP[i].Density;
        r.pressure = CellP[i].Pressure;
        r.dt_internal_energy = CellP[i].DtInternalEnergy;
        r.max_signal_vel = CellP[i].MaxSignalVel;
        r.drkern_ngb_factor = P[i].DrkernNgbFactor;
        r.particle_div_vel = P[i].Particle_DivVel;
        r.condition_number = CellP[i].ConditionNumber;
        r.face_closure_error = CellP[i].FaceClosureError;
        r.num_ngb = P[i].NumNgb;
        r.timebin = P[i].TimeBin;
        r.ti_current = P[i].Ti_current;
        r.ti_begstep = P[i].Ti_begstep;
        r.dt_step = P[i].dt_step;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        r.mass_true = CellP[i].MassTrue;
        r.dt_mass = CellP[i].DtMass;
        r.dmass = CellP[i].dMass;
        for(int d = 0; d < 3; ++d) {r.particle_vel[d] = CellP[i].ParticleVel[d];}
#endif
#ifdef MAGNETIC
        for(int d = 0; d < 3; ++d)
        {
            r.b[d] = CellP[i].B[d];
            r.b_pred[d] = CellP[i].BPred[d];
            r.dt_b[d] = CellP[i].DtB[d];
            r.face_area[d] = CellP[i].Face_Area[d];
        }
        r.div_b = CellP[i].divB;
#ifdef DIVBCLEANING_DEDNER
        r.phi = CellP[i].Phi;
        r.phi_pred = CellP[i].PhiPred;
        r.dt_phi = CellP[i].DtPhi;
#endif
#endif
    }
}

/* Restore local P[] / CellP[] and time counters from a saved checkpoint.
 * Set rebuild_tree=true only when compute_hydro_densities_and_forces() will be called
 * directly before any replay step drifts/rebuilds the tree (e.g. initial t=t0 pass). */
static void restore_checkpoint(const DiffCheckpoint &ckpt, bool rebuild_tree)
{
    All.Ti_Current = ckpt.ti_current;
    All.Previous_Ti_Current = ckpt.prev_ti_current;
    All.NumCurrentTiStep = ckpt.num_current_ti_step;
    All.Time = ckpt.time_val;
    All.TimeStep = ckpt.timestep;
    All.HighestActiveTimeBin = ckpt.highest_active_timebin;
    All.HighestOccupiedTimeBin = ckpt.highest_occupied_timebin;
#ifdef DIVBCLEANING_DEDNER
    All.FastestWaveSpeed = ckpt.fastest_wave_speed;
    All.FastestWaveDecay = ckpt.fastest_wave_decay;
#endif
    All.Ti_nextoutput = -1; /* suppress intermediate snapshot writes during replay */
    set_cosmo_factors_for_current_time();

    const int n_ckpt = static_cast<int>(ckpt.gas.size());
    if(n_ckpt > All.MaxPart || n_ckpt > All.MaxPartGas)
    {
        printf("HYDRO_DIFFERENTIABLE: task %d has room for %d gas cells, a checkpoint holds %d (raise PartAllocFactor)\n", ThisTask, DMIN(All.MaxPart, All.MaxPartGas), n_ckpt); fflush(stdout);
        endrun(88407);
    }
    gizmo_exit_bad_stop_if_requested("diffhydro:restore_checkpoint"); /* on all tasks, before any particle is written */
    if(n_ckpt != N_gas)
    {
        /* Restore exact per-rank particle count if domain decomposition changed local N_gas */
        N_gas = n_ckpt;
        NumPart = n_ckpt;
    }
    for(int i = 0; i < N_gas; ++i)
    {
        const DiffGasRecord &r = ckpt.gas[i];
        P[i].ID = r.id;
        P[i].Type = 0;
        for(int d = 0; d < 3; ++d)
        {
            P[i].Pos[d] = r.pos[d];
            P[i].Vel[d] = r.vel[d];
            CellP[i].VelPred[d] = r.vel_pred[d];
            CellP[i].HydroAccel[d] = r.hydro_accel[d];
            P[i].GravAccel[d] = 0.0;
        }
        P[i].Mass = r.mass;
        P[i].KernelRadius = r.kernel_radius;
        CellP[i].InternalEnergy = r.internal_energy;
        CellP[i].InternalEnergyPred = r.internal_energy_pred;
        CellP[i].Density = r.density;
        CellP[i].Pressure = r.pressure;
        CellP[i].DtInternalEnergy = r.dt_internal_energy;
        CellP[i].MaxSignalVel = r.max_signal_vel;
        P[i].DrkernNgbFactor = r.drkern_ngb_factor;
        P[i].Particle_DivVel = r.particle_div_vel;
        CellP[i].ConditionNumber = r.condition_number;
        CellP[i].FaceClosureError = r.face_closure_error;
        P[i].NumNgb = r.num_ngb;
        P[i].TimeBin = r.timebin;
        P[i].Ti_current = r.ti_current;
        P[i].Ti_begstep = r.ti_begstep;
        P[i].dt_step = r.dt_step;
        P[i].wakeup = 0;
        CellP[i].Mass = r.mass;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        CellP[i].MassTrue = r.mass_true;
        CellP[i].DtMass = r.dt_mass;
        CellP[i].dMass = r.dmass;
        for(int d = 0; d < 3; ++d) {CellP[i].ParticleVel[d] = r.particle_vel[d];}
#endif
#ifdef MAGNETIC
        for(int d = 0; d < 3; ++d)
        {
            CellP[i].B[d] = r.b[d];
            CellP[i].BPred[d] = r.b_pred[d];
            CellP[i].DtB[d] = r.dt_b[d];
            CellP[i].Face_Area[d] = r.face_area[d];
        }
        CellP[i].divB = r.div_b;
#ifdef DIVBCLEANING_DEDNER
        CellP[i].Phi = r.phi;
        CellP[i].PhiPred = r.phi_pred;
        CellP[i].DtPhi = r.dt_phi;
#endif
#endif
    }
    for(int b = 0; b < TIMEBINS; ++b) {TimeBinActive[b] = 1;}
    reconstruct_timebins();
    make_list_of_active_particles();
    TreeReconstructFlag = 1;
    DomainReconstructFlag = 0;
    gizmo_full_drift_invalidate();
    gpu_particles_arena_invalidate();
    gpu_step_sidx_invalidate_full();
    if(rebuild_tree)
    {
        if(NTask > 1) {domain_Decomposition(0, 0, 0, 0);}
        TreeReconstructFlag = 1;
        compute_grav_accelerations();
    }
}

/* Remap adjoint state by invariant particle ID across local reorderings or MPI domain migrations */
static void remap_adjoints_to_current_particles(std::vector<DiffAdjointParticle> &adj)
{
    if(NTask == 1)
    {
        std::unordered_map<MyIDType, size_t> id_to_old;
        id_to_old.reserve(adj.size() * 2 + 1);
        for(size_t k = 0; k < adj.size(); ++k) {id_to_old[adj[k].id] = k;}
        std::vector<DiffAdjointParticle> mapped(N_gas);
        for(int i = 0; i < N_gas; ++i)
        {
            auto it = id_to_old.find(P[i].ID);
            if(it != id_to_old.end()) {mapped[i] = adj[it->second];}
            else                      {mapped[i].id = P[i].ID;}
        }
        adj.swap(mapped);
        return;
    }

    /* Multi-rank MPI: allgather global adjoint table (bounded by N_tot) and look up by ID.
     * Exact under arbitrary domain_Decomposition migrations across ranks. */
    const int n_loc_bytes = static_cast<int>(adj.size() * sizeof(DiffAdjointParticle));
    std::vector<int> recv_bytes(NTask, 0), displs(NTask, 0);
    MPI_Allgather(&n_loc_bytes, 1, MPI_INT, recv_bytes.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int total_bytes = 0;
    for(int r = 0; r < NTask; ++r) {displs[r] = total_bytes; total_bytes += recv_bytes[r];}
    const size_t n_tot = static_cast<size_t>(total_bytes) / sizeof(DiffAdjointParticle);
    std::vector<DiffAdjointParticle> global_adj(n_tot);
    MPI_Allgatherv(adj.data(), n_loc_bytes, MPI_BYTE,
                   global_adj.data(), recv_bytes.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD);

    std::unordered_map<MyIDType, size_t> id_to_glob;
    id_to_glob.reserve(n_tot * 2 + 1);
    for(size_t k = 0; k < n_tot; ++k) {id_to_glob[global_adj[k].id] = k;}

    std::vector<DiffAdjointParticle> mapped(N_gas);
    for(int i = 0; i < N_gas; ++i)
    {
        auto it = id_to_glob.find(P[i].ID);
        if(it != id_to_glob.end()) {mapped[i] = global_adj[it->second];}
        else                       {mapped[i].id = P[i].ID;}
    }
    adj.swap(mapped);
}

/* Reverse-add ghost adjoint slots [num_local .. num_local + num_ghosts) back to their home MPI ranks */
static void ghost_reverse_add_buffer(double *buf, int stride)
{
    if(NTask <= 1) {return;}
    const int n_local = ghost_get_num_local();
    const int n_ghosts = ghost_get_num_ghosts();
    const int *home_rank = ghost_get_home_rank();
    const int *home_index = ghost_get_home_index();

    std::vector<int> send_counts(NTask, 0), recv_counts(NTask, 0);
    for(int g = 0; g < n_ghosts; ++g)
    {
        const int r = home_rank[g];
        if(r >= 0 && r < NTask) {send_counts[r]++;}
    }
    MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

    std::vector<int> send_disp(NTask, 0), recv_disp(NTask, 0);
    int total_send = 0, total_recv = 0;
    for(int r = 0; r < NTask; ++r)
    {
        send_disp[r] = total_send; total_send += send_counts[r];
        recv_disp[r] = total_recv; total_recv += recv_counts[r];
    }

    std::vector<int> send_idx(total_send), recv_idx(total_recv);
    std::vector<double> send_vals(static_cast<size_t>(total_send) * stride);
    std::vector<double> recv_vals(static_cast<size_t>(total_recv) * stride);
    std::vector<int> cursor = send_disp;

    for(int g = 0; g < n_ghosts; ++g)
    {
        const int r = home_rank[g];
        if(r < 0 || r >= NTask) {continue;}
        const int slot = cursor[r]++;
        send_idx[slot] = home_index[g];
        const double *src = buf + static_cast<size_t>(n_local + g) * stride;
        double *dst = send_vals.data() + static_cast<size_t>(slot) * stride;
        for(int k = 0; k < stride; ++k) {dst[k] = src[k];}
    }

    MPI_Alltoallv(send_idx.data(), send_counts.data(), send_disp.data(), MPI_INT,
                  recv_idx.data(), recv_counts.data(), recv_disp.data(), MPI_INT, MPI_COMM_WORLD);

    std::vector<int> sc_v(NTask), sd_v(NTask), rc_v(NTask), rd_v(NTask);
    for(int r = 0; r < NTask; ++r)
    {
        sc_v[r] = send_counts[r] * stride;
        sd_v[r] = send_disp[r] * stride;
        rc_v[r] = recv_counts[r] * stride;
        rd_v[r] = recv_disp[r] * stride;
    }
    MPI_Alltoallv(send_vals.data(), sc_v.data(), sd_v.data(), MPI_DOUBLE,
                  recv_vals.data(), rc_v.data(), rd_v.data(), MPI_DOUBLE, MPI_COMM_WORLD);

    for(int m = 0; m < total_recv; ++m)
    {
        const int local_i = recv_idx[m];
        if(local_i >= 0 && local_i < n_local)
        {
            double *dst = buf + static_cast<size_t>(local_i) * stride;
            const double *src = recv_vals.data() + static_cast<size_t>(m) * stride;
            for(int k = 0; k < stride; ++k) {dst[k] += src[k];}
        }
    }
    /* Clear ghost suffix after reverse-add */
    for(int g = 0; g < n_ghosts; ++g)
    {
        double *dst = buf + static_cast<size_t>(n_local + g) * stride;
        for(int k = 0; k < stride; ++k) {dst[k] = 0.0;}
    }
}

#ifdef HYDRO_MESHLESS_FINITE_VOLUME
/* Forward-sync a single scalar array from home ranks to imported ghost slots (for MFV j-side dMass bar) */
static void ghost_forward_sync_scalar(double *buf)
{
    if(NTask <= 1) {return;}
    const int n_local = ghost_get_num_local();
    const int n_ghosts = ghost_get_num_ghosts();
    const int *home_rank = ghost_get_home_rank();
    const int *home_index = ghost_get_home_index();

    std::vector<int> req_counts(NTask, 0), srv_counts(NTask, 0);
    for(int g = 0; g < n_ghosts; ++g)
    {
        const int r = home_rank[g];
        if(r >= 0 && r < NTask) {req_counts[r]++;}
    }
    MPI_Alltoall(req_counts.data(), 1, MPI_INT, srv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

    std::vector<int> req_disp(NTask, 0), srv_disp(NTask, 0);
    int tot_req = 0, tot_srv = 0;
    for(int r = 0; r < NTask; ++r)
    {
        req_disp[r] = tot_req; tot_req += req_counts[r];
        srv_disp[r] = tot_srv; tot_srv += srv_counts[r];
    }

    std::vector<int> req_idx(tot_req), req_ghost_slot(tot_req), srv_idx(tot_srv);
    std::vector<int> cursor = req_disp;
    for(int g = 0; g < n_ghosts; ++g)
    {
        const int r = home_rank[g];
        if(r < 0 || r >= NTask) {continue;}
        const int slot = cursor[r]++;
        req_idx[slot] = home_index[g];
        req_ghost_slot[slot] = g;
    }
    MPI_Alltoallv(req_idx.data(), req_counts.data(), req_disp.data(), MPI_INT,
                  srv_idx.data(), srv_counts.data(), srv_disp.data(), MPI_INT, MPI_COMM_WORLD);

    std::vector<double> srv_vals(tot_srv, 0.0), req_vals(tot_req, 0.0);
    for(int m = 0; m < tot_srv; ++m)
    {
        const int li = srv_idx[m];
        srv_vals[m] = (li >= 0 && li < n_local) ? buf[li] : 0.0;
    }
    MPI_Alltoallv(srv_vals.data(), srv_counts.data(), srv_disp.data(), MPI_DOUBLE,
                  req_vals.data(), req_counts.data(), req_disp.data(), MPI_DOUBLE, MPI_COMM_WORLD);

    for(int m = 0; m < tot_req; ++m)
    {
        buf[n_local + req_ghost_slot[m]] = req_vals[m];
    }
}
#endif

/* ============================================================================
 * HDF5 Adjoint Seed Reader & Gradient Snapshot Writer (ordered by ParticleIDs)
 * ============================================================================ */
static hssize_t h5_dataset_size(hid_t dset)
{
    hid_t sp = H5Dget_space(dset);
    const hssize_t n = (sp < 0) ? -1 : H5Sget_simple_extent_npoints(sp);
    if(sp >= 0) {H5Sclose(sp);}
    return n;
}

/* a seed field the file does not have is zero; returns false for one of the wrong size or that cannot be read */
static bool read_h5_seed(hid_t grp, const char *name, std::vector<double> &out, size_t expected_elems)
{
    out.assign(expected_elems, 0.0);
    if(H5Lexists(grp, name, H5P_DEFAULT) <= 0) {return true;}
    hid_t dset = H5Dopen2(grp, name, H5P_DEFAULT);
    if(dset < 0) {return false;}
    const bool fits = (h5_dataset_size(dset) == static_cast<hssize_t>(expected_elems));
    if(!fits) {printf("HYDRO_DIFFERENTIABLE: %s in the seed file does not have %zu values\n", name, expected_elems);}
    const herr_t status = fits ? H5Dread(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()) : -1;
    H5Dclose(dset);
    return (status >= 0);
}

static bool seed_final_adjoints(std::vector<DiffAdjointParticle> &adj)
{
    adj.assign(N_gas, DiffAdjointParticle{});
    for(int i = 0; i < N_gas; ++i) {adj[i].id = P[i].ID;}

    if(All.DiffObjectiveMode == 1)
    {
        /* Built-in smooth weighted L2 test objective on final state:
         * L = 0.5 * sum_i [ |Pos_i|^2 + |Vel_i|^2 + Mass_i^2 + InternalEnergy_i^2 (+ |B_i|^2 + Phi_i^2) ] */
        for(int i = 0; i < N_gas; ++i)
        {
            for(int d = 0; d < NUMDIMS; ++d) {adj[i].pos_bar[d] = P[i].Pos[d];}
            for(int d = 0; d < 3; ++d)       {adj[i].vel_bar[d] = P[i].Vel[d];}
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            adj[i].mass_true_bar = CellP[i].MassTrue; /* the same mass as P.Mass here: seeded once */
#else
            adj[i].mass_bar = P[i].Mass;
#endif
            adj[i].u_bar    = CellP[i].InternalEnergy;
#ifdef MAGNETIC
            for(int d = 0; d < 3; ++d) {adj[i].b_bar[d] = CellP[i].B[d];}
#ifdef DIVBCLEANING_DEDNER
            adj[i].phi_bar = CellP[i].Phi;
#endif
#endif
        }
        return true;
    }

    if(All.DiffAdjointSeedFile[0] == '\0') {return false;}

    /* Rank 0 reads HDF5 seed file and broadcasts compact seed table by ID */
    long long n_seed_ll = 0;
    std::vector<unsigned long long> ids;
    std::vector<double> dpos, dvel, dmass, du, db, dphi;
    int ok = 1;
    if(ThisTask == 0)
    {
        hid_t f = H5Fopen(All.DiffAdjointSeedFile, H5F_ACC_RDONLY, H5P_DEFAULT);
        if(f < 0)
        {
            printf("HYDRO_DIFFERENTIABLE: failed to open DiffAdjointSeedFile '%s'\n", All.DiffAdjointSeedFile);
            ok = 0;
        }
        else
        {
            hid_t grp = H5Gopen2(f, "/PartType0", H5P_DEFAULT);
            if(grp < 0)
            {
                ok = 0;
            }
            else
            {
                hid_t ds_id = H5Dopen2(grp, "ParticleIDs", H5P_DEFAULT);
                if(ds_id < 0)
                {
                    ok = 0;
                }
                else
                {
                    n_seed_ll = static_cast<long long>(h5_dataset_size(ds_id));
                    if(n_seed_ll < 0 || n_seed_ll > (long long)All.TotN_gas) {n_seed_ll = 0; ok = 0;} /* one row per gas cell at most */
                    if(ok)
                    {
                        ids.resize(static_cast<size_t>(n_seed_ll));
                        if(H5Dread(ds_id, H5T_NATIVE_ULLONG, H5S_ALL, H5S_ALL, H5P_DEFAULT, ids.data()) < 0) {ok = 0;}
                        const size_t n = static_cast<size_t>(n_seed_ll);
                        if(!read_h5_seed(grp, "dL_dCoordinates", dpos, 3 * n)) {ok = 0;}
                        if(!read_h5_seed(grp, "dL_dVelocities", dvel, 3 * n)) {ok = 0;}
                        if(!read_h5_seed(grp, "dL_dMasses", dmass, n)) {ok = 0;}
                        if(!read_h5_seed(grp, "dL_dInternalEnergy", du, n)) {ok = 0;}
#ifdef MAGNETIC
                        if(!read_h5_seed(grp, "dL_dMagneticField", db, 3 * n)) {ok = 0;}
#ifdef DIVBCLEANING_DEDNER
                        if(!read_h5_seed(grp, "dL_dPhi", dphi, n)) {ok = 0;}
#endif
#endif
                    }
                    H5Dclose(ds_id);
                }
                H5Gclose(grp);
            }
            H5Fclose(f);
        }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(!ok)
    {
        if(ThisTask == 0) {printf("HYDRO_DIFFERENTIABLE: the seed file '%s' could not be used; no gradients are written.\n", All.DiffAdjointSeedFile); fflush(stdout);}
        endrun(88405);
        return false;
    }
    MPI_Bcast(&n_seed_ll, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    const size_t n = static_cast<size_t>(n_seed_ll);
    if(ThisTask != 0)
    {
        ids.resize(n);
        dpos.resize(3 * n);
        dvel.resize(3 * n);
        dmass.resize(n);
        du.resize(n);
#ifdef MAGNETIC
        db.resize(3 * n);
#ifdef DIVBCLEANING_DEDNER
        dphi.resize(n);
#endif
#endif
    }
    if(n > 0)
    {
        MPI_Bcast(ids.data(), static_cast<int>(n), MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
        MPI_Bcast(dpos.data(), static_cast<int>(3 * n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(dvel.data(), static_cast<int>(3 * n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(dmass.data(), static_cast<int>(n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(du.data(), static_cast<int>(n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
#ifdef MAGNETIC
        MPI_Bcast(db.data(), static_cast<int>(3 * n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
#ifdef DIVBCLEANING_DEDNER
        MPI_Bcast(dphi.data(), static_cast<int>(n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
#endif
    }

    std::unordered_map<unsigned long long, size_t> id_map;
    id_map.reserve(n * 2 + 1);
    for(size_t k = 0; k < n; ++k) {id_map[ids[k]] = k;}
    for(int i = 0; i < N_gas; ++i)
    {
        auto it = id_map.find(static_cast<unsigned long long>(P[i].ID));
        if(it == id_map.end()) {continue;}
        const size_t k = it->second;
        for(int d = 0; d < 3; ++d)
        {
            adj[i].pos_bar[d] = dpos[3 * k + d];
            adj[i].vel_bar[d] = dvel[3 * k + d];
        }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        adj[i].mass_true_bar = dmass[k];
#else
        adj[i].mass_bar = dmass[k];
#endif
        adj[i].u_bar = du[k];
#ifdef MAGNETIC
        /* Snapshot MagneticField = CellP[i].Bfield() * gizmo2gauss = B * (Density / Mass) * gizmo2gauss */
        const double gizmo2gauss = UNIT_B_IN_GAUSS / All.UnitMagneticField_in_gauss;
        const double inv_m = (P[i].Mass > 0.0) ? (1.0 / P[i].Mass) : 0.0;
        const double b_fac = gizmo2gauss * CellP[i].Density * inv_m;
        double b_dot_db = 0.0;
        for(int d = 0; d < 3; ++d)
        {
            adj[i].b_bar[d] = db[3 * k + d] * b_fac;
            b_dot_db += CellP[i].B[d] * db[3 * k + d] * gizmo2gauss;
        }
        adj[i].rho_ext_bar += b_dot_db * inv_m;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        adj[i].mass_true_bar -= b_dot_db * CellP[i].Density * inv_m * inv_m;
#else
        adj[i].mass_bar -= b_dot_db * CellP[i].Density * inv_m * inv_m;
#endif
#ifdef DIVBCLEANING_DEDNER
        adj[i].phi_bar = dphi[k];
#endif
#endif
    }
    return true;
}

static void write_h5_dataset_1d(hid_t grp, const char *name, const std::vector<double> &data)
{
    hsize_t dims[1] = {static_cast<hsize_t>(data.size())};
    hid_t sp = H5Screate_simple(1, dims, nullptr);
    hid_t ds = H5Dcreate2(grp, name, H5T_NATIVE_DOUBLE, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
    H5Dclose(ds);
    H5Sclose(sp);
}

static void write_h5_dataset_2d(hid_t grp, const char *name, const std::vector<double> &data, size_t n_rows)
{
    hsize_t dims[2] = {static_cast<hsize_t>(n_rows), 3};
    hid_t sp = H5Screate_simple(2, dims, nullptr);
    hid_t ds = H5Dcreate2(grp, name, H5T_NATIVE_DOUBLE, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
    H5Dclose(ds);
    H5Sclose(sp);
}

static void write_adjoint_gradients_hdf5(const std::vector<DiffAdjointParticle> &adj)
{
    const int n_loc_bytes = static_cast<int>(adj.size() * sizeof(DiffAdjointParticle));
    std::vector<int> recv_bytes(NTask, 0), displs(NTask, 0);
    MPI_Gather(&n_loc_bytes, 1, MPI_INT, recv_bytes.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<DiffAdjointParticle> all_adj;
    if(ThisTask == 0)
    {
        int total_bytes = 0;
        for(int r = 0; r < NTask; ++r) {displs[r] = total_bytes; total_bytes += recv_bytes[r];}
        all_adj.resize(static_cast<size_t>(total_bytes) / sizeof(DiffAdjointParticle));
    }
    MPI_Gatherv(adj.data(), n_loc_bytes, MPI_BYTE,
                all_adj.data(), recv_bytes.data(), displs.data(), MPI_BYTE, 0, MPI_COMM_WORLD);

    if(ThisTask != 0) {return;}

    std::sort(all_adj.begin(), all_adj.end(),
              [](const DiffAdjointParticle &a, const DiffAdjointParticle &b) {return a.id < b.id;});

    const size_t n = all_adj.size();
    std::vector<unsigned long long> ids(n);
    std::vector<double> dpos(3 * n), dvel(3 * n), dmass(n), du(n);
#ifdef MAGNETIC
    std::vector<double> db(3 * n);
#ifdef DIVBCLEANING_DEDNER
    std::vector<double> dphi(n);
#endif
#endif
    for(size_t k = 0; k < n; ++k)
    {
        ids[k] = static_cast<unsigned long long>(all_adj[k].id);
        for(int d = 0; d < 3; ++d)
        {
            dpos[3 * k + d] = all_adj[k].pos_bar[d];
            dvel[3 * k + d] = all_adj[k].vel_bar[d];
        }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        dmass[k] = all_adj[k].mass_bar + all_adj[k].mass_true_bar;
#else
        dmass[k] = all_adj[k].mass_bar;
#endif
        du[k] = all_adj[k].u_bar;
#ifdef MAGNETIC
        for(int d = 0; d < 3; ++d) {db[3 * k + d] = all_adj[k].b_bar[d];}
#ifdef DIVBCLEANING_DEDNER
        dphi[k] = all_adj[k].phi_bar;
#endif
#endif
    }

    char out_path[DEFAULT_PATH_BUFFERSIZE_TOUSE + 64];
    if(All.DiffAdjointGradFile[0] != '\0')
    {
        snprintf(out_path, sizeof(out_path), "%s", All.DiffAdjointGradFile);
    }
    else
    {
        snprintf(out_path, sizeof(out_path), "%s/adjoint_grad.hdf5", All.OutputDir);
    }

    hid_t f = H5Fcreate(out_path, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if(f < 0)
    {
        printf("HYDRO_DIFFERENTIABLE: failed to create DiffAdjointGradFile '%s'\n", out_path);
        endrun(88408);
        return;
    }
    hid_t grp = H5Gcreate2(f, "/PartType0", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    hsize_t dims1[1] = {static_cast<hsize_t>(n)};
    hid_t sp_id = H5Screate_simple(1, dims1, nullptr);
    hid_t ds_id = H5Dcreate2(grp, "ParticleIDs", H5T_NATIVE_ULLONG, sp_id, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(ds_id, H5T_NATIVE_ULLONG, H5S_ALL, H5S_ALL, H5P_DEFAULT, ids.data());
    H5Dclose(ds_id);
    H5Sclose(sp_id);

    write_h5_dataset_2d(grp, "dL_dCoordinates", dpos, n);
    write_h5_dataset_2d(grp, "dL_dVelocities", dvel, n);
    write_h5_dataset_1d(grp, "dL_dMasses", dmass);
    write_h5_dataset_1d(grp, "dL_dInternalEnergy", du);
#ifdef MAGNETIC
    write_h5_dataset_2d(grp, "dL_dMagneticField", db, n);
#ifdef DIVBCLEANING_DEDNER
    write_h5_dataset_1d(grp, "dL_dPhi", dphi);
#endif
#endif
    H5Gclose(grp);
    H5Fclose(f);
    printf("HYDRO_DIFFERENTIABLE: wrote initial-condition gradients (%zu gas cells, %d steps) to %s\n",
           n, DiffTotalSteps, out_path);
    fflush(stdout);
}

/* ============================================================================
 * Reverse Pass Core: Exact Kokkos Adjoints on GIZMO's Live P[], CellP[], and
 * gizmo_hydro_corridor_external_csr()
 * ============================================================================ */

#if defined(MAGNETIC) && defined(DIVBCLEANING_DEDNER)
/* The Phi kick where |Phi| is far above the wave speed times |B| (kick_functions.h): DtPhi may only reduce |Phi|, and
   Phi1 = Phi0 exp(-|tau DtPhi| / |Phi0|). Returns Phi1 with its derivatives; clamped: DtPhi was set to zero. */
struct DiffPhiDampedKick {double phi1, d_phi0, d_dtphi; bool clamped;};
static DiffPhiDampedKick diff_phi_damped_kick(double phi0, double dtphi, double tau)
{
    const double dt_eff = (phi0 > 0.0) ? DMIN(dtphi, 0.0) : DMAX(dtphi, 0.0);
    if(phi0 == 0.0 || dt_eff == 0.0) {return {phi0, 1.0, 0.0, dt_eff != dtphi};}
    const double q = fabs(tau * dt_eff) / fabs(phi0), e = exp(-q);
    return {phi0 * e, (1.0 + q) * e, tau * e, false};
}
#endif

/* Argument bundle for execute_corridor_adjoint_kernels (avoids #ifdef inside parameter lists) */
struct DiffCorridorAdjointArgs {
    const std::vector<double> *acc_bar_in = nullptr;
    const std::vector<double> *du_bar_in = nullptr;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    const std::vector<double> *dmass_rate_bar_in = nullptr;
    const std::vector<double> *d_dmass_bar_in = nullptr;
    const std::vector<double> *pvel_bar_in = nullptr;
#endif
#ifdef MAGNETIC
    const std::vector<double> *dt_b_bar_in = nullptr;
    const std::vector<double> *div_b_next_bar_in = nullptr;
    const std::vector<double> *max_sigvel_bar_in = nullptr;
    const std::vector<double> *rho_ext_bar_in = nullptr;
    const std::vector<double> *h_ext_bar_in = nullptr;
#ifdef DIVBCLEANING_DEDNER
    const std::vector<double> *dt_phi_bar_in = nullptr;
#endif
#endif
    std::vector<double> *pos_bar_out = nullptr;
    std::vector<double> *vpred_bar_out = nullptr;
    std::vector<double> *upred_bar_out = nullptr;
    std::vector<double> *mass_bar_out = nullptr;
#ifdef MAGNETIC
    std::vector<double> *bpred_bar_out = nullptr;
    std::vector<double> *div_b_prev_bar_out = nullptr;
#ifdef DIVBCLEANING_DEDNER
    std::vector<double> *phipred_bar_out = nullptr;
#endif
    bool apply_init_b_conversion = false;
#endif
};

/* Helper: execute corridor adjoint (hydro_final -> hydro_force -> gradients -> density)
 * on GIZMO's live P[], CellP[], and corridor_csr. */
static void execute_corridor_adjoint_kernels(const nlr_external_csr *csr, DiffCorridorAdjointArgs &args)
{
    const std::vector<double> &acc_bar_in = *args.acc_bar_in;
    const std::vector<double> &du_bar_in  = *args.du_bar_in;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    const std::vector<double> &dmass_rate_bar_in = *args.dmass_rate_bar_in;
    const std::vector<double> &d_dmass_bar_in    = *args.d_dmass_bar_in;
    const std::vector<double> &pvel_bar_in       = *args.pvel_bar_in;
#endif
#ifdef MAGNETIC
    const std::vector<double> &dt_b_bar_in       = *args.dt_b_bar_in;
    const std::vector<double> &div_b_next_bar_in = *args.div_b_next_bar_in;
    const std::vector<double> &max_sigvel_bar_in = *args.max_sigvel_bar_in;
    const std::vector<double> &rho_ext_bar_in    = *args.rho_ext_bar_in;
    const std::vector<double> &h_ext_bar_in      = *args.h_ext_bar_in;
#ifdef DIVBCLEANING_DEDNER
    const std::vector<double> &dt_phi_bar_in     = *args.dt_phi_bar_in;
#endif
#endif
    std::vector<double> &pos_bar_out   = *args.pos_bar_out;
    std::vector<double> &vpred_bar_out = *args.vpred_bar_out;
    std::vector<double> &upred_bar_out = *args.upred_bar_out;
    std::vector<double> &mass_bar_out  = *args.mass_bar_out;
#ifdef MAGNETIC
    std::vector<double> &bpred_bar_out      = *args.bpred_bar_out;
    std::vector<double> &div_b_prev_bar_out = *args.div_b_prev_bar_out;
#ifdef DIVBCLEANING_DEDNER
    std::vector<double> &phipred_bar_out    = *args.phipred_bar_out;
#endif
    const bool apply_init_b_conversion      = args.apply_init_b_conversion;
#endif
    const int n_local = ghost_get_num_local();
    const int n_ghosts = (NTask > 1) ? ghost_get_num_ghosts() : 0;
    const int n_tot = n_local + n_ghosts;
    const int n_act = csr->num_active;
    const int *act_idx = csr->active_indices;
    const int64_t *offsets = csr->offsets;
    const int *neighbors = csr->neighbors;

    /* ---- Pass 2: Adjoint of hydro_final_operations_and_cleanup() ---- */
    std::vector<double> acc_raw_bar(3 * n_local, 0.0);
    std::vector<double> du_raw_bar(n_local, 0.0);
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    std::vector<double> dmass_raw_bar(n_local, 0.0);
    std::vector<double> d_dmass_bar_full(n_tot, 0.0);
    for(int i = 0; i < n_local; ++i) {d_dmass_bar_full[i] = d_dmass_bar_in[i];}
    ghost_forward_sync_scalar(d_dmass_bar_full.data());
#endif
#ifdef MAGNETIC
    std::vector<double> dt_b_raw_bar(3 * n_local, 0.0);
    std::vector<double> div_b_raw_bar(n_local, 0.0);
    std::vector<double> face_area_raw_bar(3 * n_local, 0.0);
    std::vector<double> max_sigvel_raw_bar(n_local, 0.0);
    std::vector<double> bpred_bar(3 * n_tot, 0.0);
    std::vector<double> grad_b_bar(9 * n_tot, 0.0); /* [i][k_comp][k_dir] */
#ifdef DIVBCLEANING_DEDNER
    std::vector<double> dt_b_phicorr_raw_bar(3 * n_local, 0.0);
    std::vector<double> dt_phi_raw_bar(n_local, 0.0);
    std::vector<double> phipred_bar(n_tot, 0.0);
    std::vector<double> grad_phi_bar(3 * n_tot, 0.0);
#endif
#endif

    std::vector<double> pos_bar(3 * n_tot, 0.0);
    std::vector<double> vpred_bar(3 * n_tot, 0.0);
    std::vector<double> upred_bar(n_tot, 0.0);
    std::vector<double> mass_bar(n_tot, 0.0);
    std::vector<double> rho_bar(n_tot, 0.0);
    std::vector<double> p_bar(n_tot, 0.0);
    std::vector<double> h_bar(n_tot, 0.0);
    std::vector<double> drk_bar(n_tot, 0.0);
    std::vector<double> nvt_bar(6 * n_tot, 0.0);
    std::vector<double> grad_rho_bar(3 * n_tot, 0.0);
    std::vector<double> grad_p_bar(3 * n_tot, 0.0);
    std::vector<double> grad_v_bar(9 * n_tot, 0.0); /* [i][k_vel][k_dir] */

#ifdef MAGNETIC
    for(int i = 0; i < n_local; ++i)
    {
        rho_bar[i] += rho_ext_bar_in[i];
        h_bar[i]   += h_ext_bar_in[i];
    }
#endif

    /* hydro_final_operations_and_cleanup() forward (non-comoving):
     *   [MHD Powell -> Get_DtB_FaceArea_Limiter -> Dedner PhiCorr & DtPhi]
     *   du_out  = (du_post - dot(VelPred, acc_post) [+ 0.5*|VelPred|^2*dtM - uPred*dtM] [- dot(Bfield, dtB_post)]) / Mass
     *   acc_out = (acc_post [- VelPred*dtM]) / Mass
     *   dtB_out = dtB_post * magnorm_closure */
    const double *p_acc_in = acc_bar_in.data();
    const double *p_du_in = du_bar_in.data();
    const DiffRawHydroPreFinal *p_raw_pre = DiffRawPreFinal.data();
    double *p_acc_raw_b = acc_raw_bar.data();
    double *p_du_raw_b = du_raw_bar.data();
    double *p_mass_b_fin = mass_bar.data();
    double *p_vpred_b_fin = vpred_bar.data();
    double *p_rho_b_fin = rho_bar.data();
    double *p_p_b_fin = p_bar.data();
    double *p_h_b_fin = h_bar.data();
    (void)p_rho_b_fin; (void)p_p_b_fin; (void)p_h_b_fin;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    const double *p_dmass_rate_in = dmass_rate_bar_in.data();
    double *p_dmass_raw_b = dmass_raw_bar.data();
    double *p_upred_b_fin = upred_bar.data();
    std::vector<double> pvel_bar_local(3 * n_tot, 0.0);
    for(int i = 0; i < n_local; ++i)
        for(int d = 0; d < 3; ++d) {pvel_bar_local[3 * i + d] = pvel_bar_in[3 * i + d];}
    double *p_pvel_b_fin = pvel_bar_local.data();
#endif
#ifdef MAGNETIC
    const double *p_dtb_in = dt_b_bar_in.data();
    const double *p_divb_next_in = div_b_next_bar_in.data();
    const double *p_msv_in = max_sigvel_bar_in.data();
    double *p_dtb_rb = dt_b_raw_bar.data();
    double *p_divb_rb = div_b_raw_bar.data();
    double *p_fa_rb = face_area_raw_bar.data();
    double *p_msv_rb = max_sigvel_raw_bar.data();
    double *p_bp_b_fin = bpred_bar.data();
#ifdef DIVBCLEANING_DEDNER
    const double *p_dtphi_in = dt_phi_bar_in.data();
    double *p_dtb_pc_rb = dt_b_phicorr_raw_bar.data();
    double *p_dtphi_rb = dt_phi_raw_bar.data();
#endif
#endif

    const double max_kern_rad = All.MaxKernelRadius;
    const double min_kern_rad = All.MinKernelRadius;
    const double courant_fac  = All.CourantFac;
    (void)min_kern_rad; (void)courant_fac;
#ifdef DIVBCLEANING_DEDNER
    const double divb_hyp_sig = All.DivBcleanHyperbolicSigma;
#endif

    Kokkos::parallel_for("diff_hydro_final_adj", DiffHostRange(0, n_act), [=](int slot) {
        const int i = act_idx[slot];
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {return;}
        const double m_i = P[i].Mass;
        const double inv_m = 1.0 / m_i;
        const bool max_h_zero = (P[i].KernelRadius >= 0.99 * max_kern_rad);
        const double du_b = max_h_zero ? 0.0 : p_du_in[i];
        const double ab[3] = {p_acc_in[3 * i + 0], p_acc_in[3 * i + 1], p_acc_in[3 * i + 2]};
        const double vp[3] = {CellP[i].VelPred[0], CellP[i].VelPred[1], CellP[i].VelPred[2]};

#ifndef MAGNETIC
        const double ar[3] = {p_raw_pre[i].acc_raw[0], p_raw_pre[i].acc_raw[1], p_raw_pre[i].acc_raw[2]};
        const double du_scaled = du_b * inv_m;
        p_du_raw_b[i] = du_scaled;
        p_mass_b_fin[i] -= du_b * CellP[i].DtInternalEnergy * inv_m;
        for(int d = 0; d < 3; ++d)
        {
            p_acc_raw_b[3 * i + d] = ab[d] * inv_m - du_scaled * vp[d];
            p_vpred_b_fin[3 * i + d] -= du_scaled * ar[d];
            p_mass_b_fin[i] -= ab[d] * CellP[i].HydroAccel[d] * inv_m;
        }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        const double dtm = p_raw_pre[i].dt_mass_raw;
        const double v2 = vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2];
        p_dmass_raw_b[i] = p_dmass_rate_in[i] + du_scaled * (0.5 * v2 - CellP[i].InternalEnergyPred);
        p_upred_b_fin[i] -= du_scaled * dtm;
        for(int d = 0; d < 3; ++d)
        {
            p_vpred_b_fin[3 * i + d] += du_scaled * dtm * vp[d] - ab[d] * inv_m * dtm;
            p_dmass_raw_b[i]         -= ab[d] * inv_m * vp[d];
        }
#endif
#else
        /* ---- Forward replay of hydro_final_operations_and_cleanup (MHD + Dedner) ---- */
        const double rho_i = CellP[i].Density;
        const double p_i = CellP[i].Pressure;
        const double h_i = P[i].KernelRadius;
        const double psize_i = P[i].Get_Particle_Size();
        const double dt_lim = get_particle_timestep_in_physical(i, P);
        const double bp[3] = {CellP[i].BPred[0], CellP[i].BPred[1], CellP[i].BPred[2]};
        const double bi[3] = {bp[0] * rho_i * inv_m, bp[1] * rho_i * inv_m, bp[2] * rho_i * inv_m};
        const double divb_raw = p_raw_pre[i].div_b_raw;
        const double fa[3] = {p_raw_pre[i].face_area_raw[0], p_raw_pre[i].face_area_raw[1], p_raw_pre[i].face_area_raw[2]};

        double msv = CellP[i].MaxSignalVel; /* post-MFV-update */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        const double dv_mp[3] = {vp[0] - CellP[i].ParticleVel[0],
                                 vp[1] - CellP[i].ParticleVel[1],
                                 vp[2] - CellP[i].ParticleVel[2]};
        const double msv_raw_sq = DMAX(0.0, msv * msv - (dv_mp[0]*dv_mp[0] + dv_mp[1]*dv_mp[1] + dv_mp[2]*dv_mp[2]));
        const double msv_raw = sqrt(msv_raw_sq);
#endif

        /* Stage 1: Powell divB subtraction */
        double dtb1[3], acc1[3];
        for(int d = 0; d < 3; ++d)
        {
            dtb1[d] = p_raw_pre[i].dt_b_raw[d] - divb_raw * vp[d];
            acc1[d] = p_raw_pre[i].acc_raw[d]  - divb_raw * bi[d];
        }
        /* Stage 2: Get_DtB_FaceArea_Limiter (computed on dtb1) */
        const double dB_vec[3] = {dtb1[0] * dt_lim, dtb1[1] * dt_lim, dtb1[2] * dt_lim};
        const double dBmag = sqrt(dB_vec[0]*dB_vec[0] + dB_vec[1]*dB_vec[1] + dB_vec[2]*dB_vec[2]);
        const double Bmag = sqrt(bp[0]*bp[0] + bp[1]*bp[1] + bp[2]*bp[2]);
        const double P_BV = sqrt(2.0 * p_i) * m_i / rho_i;
        const double min_pbv_10b = (P_BV < 10.0 * Bmag) ? P_BV : (10.0 * Bmag);
        const bool pbv_lt_10b = (P_BV < 10.0 * Bmag);
        const bool bmag_wins_max = (Bmag >= min_pbv_10b);
        const double Bmag_max = bmag_wins_max ? Bmag : min_pbv_10b;
        const double area_sum = fabs(fa[0]) + fabs(fa[1]) + fabs(fa[2]);
        const double area_norm = Get_Particle_Expected_Area(h_i);
        double magnorm_closure = 1.0;
        bool lim_active = false;
        bool area_ratio_wins = false;
        double tol_lim = 0.0;
        if(area_norm > 0.0 && area_sum / area_norm > 0.001)
        {
            const double ar = area_norm / (200.0 * area_sum);
            area_ratio_wins = (ar > 0.01);
            tol_lim = (courant_fac / 0.2) * (area_ratio_wins ? ar : 0.01) * Bmag_max;
            if(dBmag > tol_lim && dBmag > 0.0)
            {
                magnorm_closure = tol_lim / dBmag;
                lim_active = true;
            }
        }

        /* Stage 3: Dedner DtB_PhiCorr limiter + DtPhi growth */
        double dtb2[3] = {dtb1[0], dtb1[1], dtb1[2]};
#ifdef DIVBCLEANING_DEDNER
        const double pc_raw[3] = {p_raw_pre[i].dt_b_phicorr_raw[0],
                                  p_raw_pre[i].dt_b_phicorr_raw[1],
                                  p_raw_pre[i].dt_b_phicorr_raw[2]};
        const double tol_c2 = 100.0; /* 10.0^2 */
        const double db_vh_fac = 0.1 * (0.5 * msv) / psize_i;
        double s_un = 0.0, s_pc = 0.0;
        for(int d = 0; d < 3; ++d)
        {
            const double db_vh = db_vh_fac * bp[d];
            s_un += dtb1[d] * dtb1[d] + db_vh * db_vh;
            s_pc += pc_raw[d] * pc_raw[d];
        }
        const double u_sq = s_un * s_un;
        const double p_sq = s_pc * s_pc;
        const bool pc_valid = (p_sq > 0.0 && u_sq > 0.0);
        const bool pc_clamped = pc_valid && (p_sq > tol_c2 * u_sq);
        const double phi_corr_norm = pc_clamped ? (tol_c2 * u_sq / p_sq) : 1.0;
        if(pc_valid)
        {
            for(int d = 0; d < 3; ++d) {dtb2[d] += phi_corr_norm * pc_raw[d];}
        }

        const double bi_mag = sqrt(bi[0]*bi[0] + bi[1]*bi[1] + bi[2]*bi[2]);
        const double b2_max = 100.0 * fabs(bi_mag * (m_i / rho_i) / h_i);
        const bool divb_clamped = (divb_raw != 0.0) && (fabs(divb_raw) > b2_max);
        const double divb_eff = divb_clamped ? (divb_raw * b2_max / fabs(divb_raw)) : divb_raw;
#else
        const double divb_eff = divb_raw;
#endif

        /* ---- Reverse Pass of hydro_final_operations_and_cleanup ---- */
        const double du_scaled = du_b * inv_m;
        p_du_raw_b[i] = du_scaled;
        p_mass_b_fin[i] -= du_b * CellP[i].DtInternalEnergy * inv_m;

        double acc1_b[3] = {0.0, 0.0, 0.0};
        double dtb2_b[3] = {0.0, 0.0, 0.0};
        double bi_b[3]   = {0.0, 0.0, 0.0};
        double magnorm_b = 0.0;
        double msv_b = p_msv_in[i];
        double divb_eff_b = p_divb_next_in[i];

        for(int d = 0; d < 3; ++d)
        {
            acc1_b[d] = ab[d] * inv_m - du_scaled * vp[d];
            p_vpred_b_fin[3 * i + d] -= du_scaled * acc1[d];
            p_mass_b_fin[i]          -= ab[d] * CellP[i].HydroAccel[d] * inv_m;

            /* DtB_out = dtb2 * magnorm_closure; du -= dot(bi, dtb2) / Mass */
            dtb2_b[d] = p_dtb_in[3 * i + d] * magnorm_closure - du_scaled * bi[d];
            magnorm_b += p_dtb_in[3 * i + d] * dtb2[d];
            bi_b[d]   -= du_scaled * dtb2[d];
        }

#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        const double dtm = p_raw_pre[i].dt_mass_raw;
        const double v2 = vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2];
        p_dmass_raw_b[i] = p_dmass_rate_in[i] + du_scaled * (0.5 * v2 - CellP[i].InternalEnergyPred);
        p_upred_b_fin[i] -= du_scaled * dtm;
        for(int d = 0; d < 3; ++d)
        {
            p_vpred_b_fin[3 * i + d] += du_scaled * dtm * vp[d] - ab[d] * inv_m * dtm;
            p_dmass_raw_b[i]         -= ab[d] * inv_m * vp[d];
        }
#endif

        /* Reverse Stage 3: Dedner DtPhi growth & DtB_PhiCorr */
        double dtb1_b[3] = {dtb2_b[0], dtb2_b[1], dtb2_b[2]};
        double divb_raw_b = 0.0;
#ifdef DIVBCLEANING_DEDNER
        {
            const double dph_b = p_dtphi_in[i];
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            p_dtphi_rb[i] = dph_b * magnorm_closure;
            magnorm_b += dph_b * p_raw_pre[i].dt_phi_raw;
#else
            p_dtphi_rb[i] = 0.0;
#endif
            if(divb_raw != 0.0 && h_i > 0.0 && rho_i > 0.0)
            {
                const double tmp_ded = 0.5 * msv;
                const double sig_h = divb_hyp_sig;
                /* DtPhi -= tmp_ded^2 * sig_h * divb_eff * rho_i */
                msv_b        -= dph_b * (0.5 * msv) * sig_h * divb_eff * rho_i;
                divb_eff_b   -= dph_b * tmp_ded * tmp_ded * sig_h * rho_i;
                p_rho_b_fin[i] -= dph_b * tmp_ded * tmp_ded * sig_h * divb_eff;
            }
            if(divb_clamped)
            {
                const double sgn = (divb_raw >= 0.0) ? 1.0 : -1.0;
                const double b2m_b = sgn * divb_eff_b;
                if(bi_mag > 0.0)
                {
                    const double c_b2m = 100.0 * b2m_b * (m_i / (rho_i * h_i));
                    for(int d = 0; d < 3; ++d) {bi_b[d] += c_b2m * (bi[d] / bi_mag);}
                }
                p_mass_b_fin[i] += b2m_b * b2_max * inv_m;
                p_rho_b_fin[i]  -= b2m_b * b2_max / rho_i;
                p_h_b_fin[i]    -= b2m_b * b2_max / h_i;
            }
            else
            {
                divb_raw_b += divb_eff_b;
            }

            if(pc_valid)
            {
                double pcn_b = 0.0;
                for(int d = 0; d < 3; ++d)
                {
                    p_dtb_pc_rb[3 * i + d] = phi_corr_norm * (dtb2_b[d] + du_scaled * bi[d]);
                    pcn_b   += dtb2_b[d] * pc_raw[d] + du_scaled * pc_raw[d] * bi[d];
                    bi_b[d] += du_scaled * phi_corr_norm * pc_raw[d];
                }
                if(pc_clamped)
                {
                    /* phi_corr_norm = tol_c2 * (s_un^2 / s_pc^2) */
                    const double s_un_b = pcn_b * 2.0 * phi_corr_norm / s_un;
                    const double s_pc_b = -pcn_b * 2.0 * phi_corr_norm / s_pc;
                    double db_vh_fac_b = 0.0;
                    for(int d = 0; d < 3; ++d)
                    {
                        dtb1_b[d]              += s_un_b * 2.0 * dtb1[d];
                        const double db_vh_b    = s_un_b * 2.0 * (db_vh_fac * bp[d]);
                        db_vh_fac_b            += db_vh_b * bp[d];
                        p_bp_b_fin[3 * i + d]  += db_vh_b * db_vh_fac;
                        p_dtb_pc_rb[3 * i + d] += s_pc_b * 2.0 * pc_raw[d];
                    }
                    /* db_vh_fac = 0.05 * msv / psize_i */
                    msv_b        += db_vh_fac_b * (0.05 / psize_i);
                    p_h_b_fin[i] -= db_vh_fac_b * db_vh_fac / h_i;
                }
            }
        }
#else
        divb_raw_b += divb_eff_b;
#endif

        /* Reverse Stage 2: Get_DtB_FaceArea_Limiter */
        if(lim_active && magnorm_b != 0.0)
        {
            const double tol_b = magnorm_b / dBmag;
            const double dBmag_b = -magnorm_b * magnorm_closure / dBmag;
            for(int d = 0; d < 3; ++d) {dtb1_b[d] += dBmag_b * (dB_vec[d] / dBmag) * dt_lim;}
            const double bmm_b = tol_b * (tol_lim / Bmag_max);
            if(bmag_wins_max)
            {
                if(Bmag > 0.0) {for(int d = 0; d < 3; ++d) {p_bp_b_fin[3 * i + d] += bmm_b * (bp[d] / Bmag);}}
            }
            else if(pbv_lt_10b)
            {
                if(P_BV > 0.0)
                {
                    p_p_b_fin[i]    += bmm_b * 0.5 * P_BV / p_i;
                    p_mass_b_fin[i] += bmm_b * P_BV * inv_m;
                    p_rho_b_fin[i]  -= bmm_b * P_BV / rho_i;
                }
            }
            else
            {
                if(Bmag > 0.0) {for(int d = 0; d < 3; ++d) {p_bp_b_fin[3 * i + d] += 10.0 * bmm_b * (bp[d] / Bmag);}}
            }
            if(area_ratio_wins)
            {
                const double ar_b = tol_b * (courant_fac / 0.2) * Bmag_max;
                const double ar = area_norm / (200.0 * area_sum);
                /* area_norm ~ h^(NUMDIMS - 1) */
                p_h_b_fin[i] += ar_b * ar * static_cast<double>(NUMDIMS - 1) / h_i;
                const double asum_b = -ar_b * ar / area_sum;
                for(int d = 0; d < 3; ++d) {p_fa_rb[3 * i + d] += asum_b * ((fa[d] >= 0.0) ? 1.0 : -1.0);}
            }
        }

        /* Reverse Stage 1: Powell divB subtraction */
        for(int d = 0; d < 3; ++d)
        {
            p_dtb_rb[3 * i + d] = dtb1_b[d];
            p_acc_raw_b[3 * i + d] = acc1_b[d];
            divb_raw_b -= dtb1_b[d] * vp[d] + acc1_b[d] * bi[d] + du_scaled * vp[d] * bi[d];
            p_vpred_b_fin[3 * i + d] -= dtb1_b[d] * divb_raw + du_scaled * divb_raw * bi[d];
            bi_b[d] -= acc1_b[d] * divb_raw + du_scaled * divb_raw * vp[d];
        }
        p_divb_rb[i] = divb_raw_b;

        /* Convert bi_b -> BPred_b, rho_b, mass_b (bi = bp * rho_i / m_i) */
        for(int d = 0; d < 3; ++d)
        {
            p_bp_b_fin[3 * i + d] += bi_b[d] * rho_i * inv_m;
            p_rho_b_fin[i]        += bi_b[d] * bp[d] * inv_m;
            p_mass_b_fin[i]       -= bi_b[d] * bi[d] * inv_m;
        }

        /* Reverse MFV MaxSignalVel update: msv = sqrt(msv_raw^2 + |vp - pvel|^2) */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        if(msv > 0.0 && msv_b != 0.0)
        {
            p_msv_rb[i] = msv_b * (msv_raw / msv);
            const double c_dv = msv_b / msv;
            for(int d = 0; d < 3; ++d)
            {
                p_vpred_b_fin[3 * i + d] += c_dv * dv_mp[d];
                p_pvel_b_fin[3 * i + d]  -= c_dv * dv_mp[d];
            }
        }
#else
        p_msv_rb[i] = msv_b;
#endif
#endif /* MAGNETIC */
    });
    Kokkos::fence();

    /* ---- Pass 3: Adjoint of hydro_force() over live corridor_csr ---- */
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && !defined(MAGNETIC)
    std::vector<double> pvel_bar_local(3 * n_tot, 0.0);
    for(int i = 0; i < n_local; ++i)
        for(int d = 0; d < 3; ++d) {pvel_bar_local[3 * i + d] = pvel_bar_in[3 * i + d];}
#endif

    double *p_pos_b = pos_bar.data();
    double *p_vp_b = vpred_bar.data();
    double *p_up_b = upred_bar.data();
    double *p_m_b = mass_bar.data();
    double *p_rho_b = rho_bar.data();
    double *p_p_b = p_bar.data();
    double *p_h_b = h_bar.data();
    double *p_drk_b = drk_bar.data();
    double *p_nvt_b = nvt_bar.data();
    double *p_grho_b = grad_rho_bar.data();
    double *p_gp_b = grad_p_bar.data();
    double *p_gv_b = grad_v_bar.data();
    const double *p_acc_rb = acc_raw_bar.data();
    const double *p_du_rb = du_raw_bar.data();
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    const double *p_dm_rb = dmass_raw_bar.data();
    const double *p_ddm_b = d_dmass_bar_full.data();
    double *p_pvel_b = pvel_bar_local.data();
    const double dt_step_phys = DiffCurrentReplayDt;
#endif
#ifdef MAGNETIC
    const double *p_dtb_rb_hf = dt_b_raw_bar.data();
    const double *p_divb_rb_hf = div_b_raw_bar.data();
    const double *p_fa_rb_hf = face_area_raw_bar.data();
    const double *p_msv_rb_hf = max_sigvel_raw_bar.data();
    double *p_bp_b = bpred_bar.data();
    double *p_gb_b = grad_b_bar.data();
#ifdef DIVBCLEANING_DEDNER
    const double *p_dtb_pc_rb_hf = dt_b_phicorr_raw_bar.data();
    const double *p_dtphi_rb_hf = dt_phi_raw_bar.data();
    double *p_phip_b = phipred_bar.data();
    double *p_gphi_b = grad_phi_bar.data();
#endif
#endif
    const double eps_ent_big = 0.5;
    const double eps_ent_small = 1.0e-3;
    (void)eps_ent_big; (void)eps_ent_small;
    const double gamma = GAMMA_DEFAULT;

    Kokkos::parallel_for("diff_hydro_force_adj", DiffHostRange(0, n_act), [=](int slot) {
        const int i = act_idx[slot];
        if(P[i].Type != 0 || P[i].Mass <= 0.0 || CellP[i].Density <= 0.0) {return;}

        const double m_i = P[i].Mass;
        const double rho_i = CellP[i].Density;
        const double v_i = m_i / rho_i;
        const double h_i = P[i].KernelRadius;
        const double p_i = CellP[i].Pressure;
        const double cs_i = sqrt(gamma * p_i / rho_i);
        const double vel_i[3] = {CellP[i].VelPred[0], CellP[i].VelPred[1], CellP[i].VelPred[2]};
        const double cnum_i = CellP[i].ConditionNumber;
        const double cnumcrit2 = (double)CONDITION_NUMBER_DANGER * (double)CONDITION_NUMBER_DANGER - cnum_i * cnum_i;
        const double psize_i = P[i].Get_Particle_Size();
        const double drk_i = P[i].DrkernNgbFactor;
        (void)drk_i;
        const double fce_i = CellP[i].FaceClosureError;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        const double pvel_i[3] = {CellP[i].ParticleVel[0], CellP[i].ParticleVel[1], CellP[i].ParticleVel[2]};
#endif
#ifdef MAGNETIC
        const double inv_m_i = 1.0 / m_i;
        const double bf_i[3] = {CellP[i].BPred[0] * rho_i * inv_m_i,
                                CellP[i].BPred[1] * rho_i * inv_m_i,
                                CellP[i].BPred[2] * rho_i * inv_m_i};
        const double b2_i = bf_i[0]*bf_i[0] + bf_i[1]*bf_i[1] + bf_i[2]*bf_i[2];
        const double alfven2_i_raw = b2_i / rho_i;
        const bool alf_i_capped = (alfven2_i_raw > 1000.0 * cs_i * cs_i);
        const double alfven2_i = alf_i_capped ? (1000.0 * cs_i * cs_i) : alfven2_i_raw;
        const double dtbb_i[3] = {p_dtb_rb_hf[3 * i + 0], p_dtb_rb_hf[3 * i + 1], p_dtb_rb_hf[3 * i + 2]};
        const double divbb_i = p_divb_rb_hf[i];
        const double fab_i[3] = {p_fa_rb_hf[3 * i + 0], p_fa_rb_hf[3 * i + 1], p_fa_rb_hf[3 * i + 2]};
        const double msvb_i = p_msv_rb_hf[i];
        double loc_bf_b[3] = {0.0, 0.0, 0.0};
        double loc_gb_b[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double best_vsig = cs_i;
        int best_vsig_j = -1;
#ifdef DIVBCLEANING_DEDNER
        const double phif_i = CellP[i].PhiPred * inv_m_i;
        const double dtbpcb_i[3] = {p_dtb_pc_rb_hf[3 * i + 0], p_dtb_pc_rb_hf[3 * i + 1], p_dtb_pc_rb_hf[3 * i + 2]};
        const double dtphib_i = p_dtphi_rb_hf[i];
        (void)dtphib_i;
        double loc_phif_b = 0.0;
        double loc_gphi_b[3] = {0.0, 0.0, 0.0};
#endif
#endif

        const double ab_i[3] = {p_acc_rb[3 * i + 0], p_acc_rb[3 * i + 1], p_acc_rb[3 * i + 2]};
        const double dub_i = p_du_rb[i];
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        const double dmb_i = p_dm_rb[i];
#endif

        double loc_pos_b[3] = {0.0, 0.0, 0.0};
        double loc_vp_b[3] = {0.0, 0.0, 0.0};
        double loc_m_b = 0.0, loc_rho_b = 0.0, loc_p_b = 0.0, loc_h_b = 0.0, loc_drk_b = 0.0;
        double loc_nvt_b[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double loc_grho_b[3] = {0.0, 0.0, 0.0};
        double loc_gp_b[3] = {0.0, 0.0, 0.0};
        double loc_gv_b[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        double loc_pvel_b[3] = {0.0, 0.0, 0.0};
#endif

        const int64_t beg = offsets[slot];
        const int64_t end = offsets[slot + 1];
        for(int64_t edge = beg; edge < end; ++edge)
        {
            const int j = neighbors[edge];
            if(j == i || P[j].Type != 0 || P[j].Mass <= 0.0 || CellP[j].Density <= 0.0) {continue;}

            Vec3<double> dp_vec = P[i].Pos - P[j].Pos;
            nearest_xyz(dp_vec);
            const double r2 = dp_vec.norm_sq();
            const double h_j = P[j].KernelRadius;
            if(!(r2 > 0.0) || (r2 >= h_i * h_i && r2 >= h_j * h_j)) {continue;}

            const double r = sqrt(r2);
            const double rinv = 1.0 / r;
            const double dp[3] = {dp_vec[0], dp_vec[1], dp_vec[2]};
            double wk_i = 0.0, dwk_i = 0.0, dwk_i_dh = 0.0, d2wk_i = 0.0, d2wk_i_dh = 0.0;
            double wk_j = 0.0, dwk_j = 0.0, dwk_j_dh = 0.0, d2wk_j = 0.0, d2wk_j_dh = 0.0;
            gizmo_diff::kernel_derivs_with_d2w(r, h_i, wk_i, dwk_i, dwk_i_dh, d2wk_i, d2wk_i_dh);
            gizmo_diff::kernel_derivs_with_d2w(r, h_j, wk_j, dwk_j, dwk_j_dh, d2wk_j, d2wk_j_dh);

            const double m_j = P[j].Mass;
            const double rho_j = CellP[j].Density;
            const double v_j = m_j / rho_j;
            const double p_j = CellP[j].Pressure;
            const double cs_j = sqrt(gamma * p_j / rho_j);
            const double vel_j[3] = {CellP[j].VelPred[0], CellP[j].VelPred[1], CellP[j].VelPred[2]};
            const double psize_j = P[j].Get_Particle_Size();
            const double drk_j = P[j].DrkernNgbFactor;
            (void)drk_j;
            const double cnum_j = CellP[j].ConditionNumber;
            const double leak_vs_tol = 0.5 * (fce_i + CellP[j].FaceClosureError);
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            const double pvel_j[3] = {CellP[j].ParticleVel[0], CellP[j].ParticleVel[1], CellP[j].ParticleVel[2]};
#endif

            /* Recompute forward face area matching compute_finitevol_faces_functions.h */
            struct {
                SymmetricTensor2<MyDouble> NV_T;
            } loc_face{CellP[i].NV_T};
            struct {
                Vec3<double> dp; double r, wk_i, wk_j, dwk_i, dwk_j;
            } kern_face{dp_vec, r, wk_i, wk_j, dwk_i, dwk_j};
            Vec3<double> face_area_vec;
            double face_area_norm = 0.0, vi_corr = 1.0, vj_corr = 1.0;
            compute_finitevol_faces(loc_face, CellP[j], kern_face, rinv, r2, v_i, v_j,
                                    psize_i, psize_j, cnumcrit2,
                                    face_area_vec, face_area_norm, vi_corr, vj_corr);
            if(!(face_area_norm > 0.0) || isnan(face_area_norm)) {continue;}

            const Vec3<double> n_unit_v = face_area_vec / face_area_norm;
            const double n_unit[3] = {n_unit_v[0], n_unit_v[1], n_unit_v[2]};

            /* Midpoint distances: dist_i = -0.5*dp, dist_j = +0.5*dp */
            const double dist_i[3] = {-0.5 * dp[0], -0.5 * dp[1], -0.5 * dp[2]};
            const double dist_j[3] = { 0.5 * dp[0],  0.5 * dp[1],  0.5 * dp[2]};
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            const double v_frame[3] = {0.5 * (pvel_i[0] + pvel_j[0]),
                                       0.5 * (pvel_i[1] + pvel_j[1]),
                                       0.5 * (pvel_i[2] + pvel_j[2])};
#else
            const double v_frame[3] = {0.5 * (vel_i[0] + vel_j[0]),
                                       0.5 * (vel_i[1] + vel_j[1]),
                                       0.5 * (vel_i[2] + vel_j[2])};
#endif

            const double face_vel_i = vel_i[0] * n_unit[0] + vel_i[1] * n_unit[1] + vel_i[2] * n_unit[2];
            const double face_vel_j = vel_j[0] * n_unit[0] + vel_j[1] * n_unit[1] + vel_j[2] * n_unit[2];
            const double face_area_dot_vel = 0.5 * (face_vel_i + face_vel_j);
            (void)face_area_dot_vel;
            const double dv_ij[3] = {vel_i[0] - vel_j[0], vel_i[1] - vel_j[1], vel_i[2] - vel_j[2]};
            const double vdotr2 = dv_ij[0] * dp[0] + dv_ij[1] * dp[1] + dv_ij[2] * dp[2];
            const double vdotr2_phys = vdotr2 * rinv;
            double v2_approach = (vdotr2_phys < 0.0) ? (vdotr2_phys * vdotr2_phys) : 0.0;
            const double vdotf = face_vel_i - face_vel_j;
            if(vdotf < 0.0 && vdotf * vdotf > v2_approach) {v2_approach = vdotf * vdotf;}

            int recon_mode = (leak_vs_tol > 1.0) ? 0 : 1;

            /* Recompute forward face states + Riemann solution (to know exact active branch) */
            struct Input_vec_Riemann r_vec;
            memset(&r_vec, 0, sizeof(r_vec));
            double grho_i[3] = {CellP[i].Gradients.Density[0], CellP[i].Gradients.Density[1], CellP[i].Gradients.Density[2]};
            double grho_j[3] = {CellP[j].Gradients.Density[0], CellP[j].Gradients.Density[1], CellP[j].Gradients.Density[2]};
            double gp_i[3]   = {CellP[i].Gradients.Pressure[0], CellP[i].Gradients.Pressure[1], CellP[i].Gradients.Pressure[2]};
            double gp_j[3]   = {CellP[j].Gradients.Pressure[0], CellP[j].Gradients.Pressure[1], CellP[j].Gradients.Pressure[2]};
            double gv_i[3][3], gv_j[3][3];
            for(int kv = 0; kv < 3; ++kv)
                for(int kd = 0; kd < 3; ++kd)
                {
                    gv_i[kv][kd] = CellP[i].Gradients.Velocity[kv][kd];
                    gv_j[kv][kd] = CellP[j].Gradients.Velocity[kv][kd];
                }

            reconstruct_face_states(rho_i, CellP[i].Gradients.Density, rho_j, CellP[j].Gradients.Density,
                                    const_cast<double*>(dist_i), const_cast<double*>(dist_j),
                                    &r_vec.L.rho, &r_vec.R.rho, recon_mode);
            reconstruct_face_states(p_i, CellP[i].Gradients.Pressure, p_j, CellP[j].Gradients.Pressure,
                                    const_cast<double*>(dist_i), const_cast<double*>(dist_j),
                                    &r_vec.L.p, &r_vec.R.p, recon_mode);
            for(int kv = 0; kv < 3; ++kv)
            {
                reconstruct_face_states(vel_i[kv] - v_frame[kv], CellP[i].Gradients.Velocity[kv],
                                        vel_j[kv] - v_frame[kv], CellP[j].Gradients.Velocity[kv],
                                        const_cast<double*>(dist_i), const_cast<double*>(dist_j),
                                        &r_vec.L.v[kv], &r_vec.R.v[kv], recon_mode);
            }
#ifdef MAGNETIC
            const double inv_m_j = 1.0 / m_j;
            const double bf_j[3] = {CellP[j].BPred[0] * rho_j * inv_m_j,
                                    CellP[j].BPred[1] * rho_j * inv_m_j,
                                    CellP[j].BPred[2] * rho_j * inv_m_j};
            const double b2_j = bf_j[0]*bf_j[0] + bf_j[1]*bf_j[1] + bf_j[2]*bf_j[2];
            double gb_i[3][3], gb_j[3][3];
            for(int kb = 0; kb < 3; ++kb)
                for(int kd = 0; kd < 3; ++kd)
                {
                    gb_i[kb][kd] = CellP[i].Gradients.B[kb][kd];
                    gb_j[kb][kd] = CellP[j].Gradients.B[kb][kd];
                }
            const int slim_mode_b = 1; /* standard meshless slope limiter (CG/MG disabled) */
            for(int kb = 0; kb < 3; ++kb)
            {
                reconstruct_face_states(bf_i[kb], CellP[i].Gradients.B[kb], bf_j[kb], CellP[j].Gradients.B[kb],
                                        const_cast<double*>(dist_i), const_cast<double*>(dist_j),
                                        &r_vec.L.B[kb], &r_vec.R.B[kb], slim_mode_b);
            }
#ifdef DIVBCLEANING_DEDNER
            const double phif_j = CellP[j].PhiPred * inv_m_j;
            double gphi_i[3] = {CellP[i].Gradients.Phi[0], CellP[i].Gradients.Phi[1], CellP[i].Gradients.Phi[2]};
            double gphi_j[3] = {CellP[j].Gradients.Phi[0], CellP[j].Gradients.Phi[1], CellP[j].Gradients.Phi[2]};
            reconstruct_face_states(phif_i, CellP[i].Gradients.Phi, phif_j, CellP[j].Gradients.Phi,
                                    const_cast<double*>(dist_i), const_cast<double*>(dist_j),
                                    &r_vec.L.phi, &r_vec.R.phi, 2);
#endif
            /* Track winning MaxSignalVel pair for this active cell i */
            if(msvb_i != 0.0)
            {
                const double alfven2_j_raw = b2_j / rho_j;
                const double alfven2_j = DMIN(alfven2_j_raw, 1000.0 * cs_j * cs_j);
                const double vcsa2_i = cs_i * cs_i + alfven2_i;
                const double vcsa2_j = cs_j * cs_j + alfven2_j;
                const double bpro_i = (bf_i[0]*dp[0] + bf_i[1]*dp[1] + bf_i[2]*dp[2]) * rinv;
                const double bpro_j = (bf_j[0]*dp[0] + bf_j[1]*dp[1] + bf_j[2]*dp[2]) * rinv;
                const double ms_i = sqrt(0.5 * (vcsa2_i + sqrt(DMAX(0.0, vcsa2_i*vcsa2_i - 4.0*cs_i*cs_i*bpro_i*bpro_i/rho_i))));
                const double ms_j = sqrt(0.5 * (vcsa2_j + sqrt(DMAX(0.0, vcsa2_j*vcsa2_j - 4.0*cs_j*cs_j*bpro_j*bpro_j/rho_j))));
                double vsig_t = ms_i + ms_j + fabs(ms_i - ms_j);
                if(vdotr2 < 0.0)
                {
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                    vsig_t -= 3.0 * vdotr2_phys;
#else
                    vsig_t -= vdotr2_phys;
#endif
                }
                if(vsig_t > best_vsig) {best_vsig = vsig_t; best_vsig_j = j;}
            }
#endif

            double p_i_tot = p_i + rho_i * v2_approach;
            double p_j_tot = p_j + rho_j * v2_approach;
#ifdef MAGNETIC
            p_i_tot += 0.5 * b2_i;
            p_j_tot += 0.5 * b2_j;
            double p_tot_lim = 2.0 * 1.1 * (p_i_tot + p_j_tot);
#else
            double p_tot_lim = 1.1 * DMAX(p_i_tot, p_j_tot);
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            p_tot_lim *= 2.0;
#endif
#if (SLOPE_LIMITER_TOLERANCE == 2)
            p_tot_lim *= 100.0;
#endif
            if(recon_mode == 0) {p_tot_lim = DMAX(p_tot_lim, DMAX(DMAX(p_i, p_j), 2.0 * DMAX(rho_i, rho_j) * v2_approach));}

            struct Riemann_outputs r_out;
            memset(&r_out, 0, sizeof(r_out));
            Riemann_solver<false>(r_vec, &r_out, n_unit_v, p_tot_lim);
            int fallback_level = 0; /* 0=reconstructed, 1=constant, 2=zero-vel */
            if((r_out.P_M < 0.0) || isnan(r_out.P_M) || (r_out.P_M > 1.4 * p_tot_lim))
            {
                fallback_level = 1;
                r_vec.R.p = p_i; r_vec.L.p = p_j;
                r_vec.R.rho = rho_i; r_vec.L.rho = rho_j;
                for(int kv = 0; kv < 3; ++kv) {r_vec.R.v[kv] = vel_i[kv] - v_frame[kv]; r_vec.L.v[kv] = vel_j[kv] - v_frame[kv];}
#ifdef MAGNETIC
                for(int kb = 0; kb < 3; ++kb) {r_vec.R.B[kb] = bf_i[kb]; r_vec.L.B[kb] = bf_j[kb];}
#ifdef DIVBCLEANING_DEDNER
                r_vec.R.phi = phif_i; r_vec.L.phi = phif_j;
#endif
#endif
                p_tot_lim *= 1.4;
                Riemann_solver<false>(r_vec, &r_out, n_unit_v, p_tot_lim);
                if((r_out.P_M < 0.0) || isnan(r_out.P_M))
                {
                    fallback_level = 2;
                    r_vec.R.v = {}; r_vec.L.v = {};
                    p_tot_lim *= (2.0 / 1.4);
                    Riemann_solver<false>(r_vec, &r_out, n_unit_v, p_tot_lim);
                }
            }
            if(!(r_out.P_M > 0.0) || isnan(r_out.P_M)) {continue;}

            /* Save pre-deboost Riemann fluxes */
            const double rf_rho = r_out.Fluxes.rho;
            (void)rf_rho;
            const double rf_v[3] = {r_out.Fluxes.v[0], r_out.Fluxes.v[1], r_out.Fluxes.v[2]};
            const double rf_p = r_out.Fluxes.p;
            const double p_m = r_out.P_M;
            const double s_m = r_out.S_M;
            (void)p_m; (void)s_m;
#ifdef MAGNETIC
            const double rf_b[3] = {r_out.Fluxes.B[0], r_out.Fluxes.B[1], r_out.Fluxes.B[2]};
            const double b_nc = r_out.B_normal_corrected;
            const double lab_b[3] = {rf_b[0] - v_frame[0] * b_nc,
                                     rf_b[1] - v_frame[1] * b_nc,
                                     rf_b[2] - v_frame[2] * b_nc};
#ifdef DIVBCLEANING_DEDNER
            const double phi_nm = r_out.phi_normal_mean;
            const double phi_ndb = r_out.phi_normal_db;
#endif
#endif

            /* De-boosted fluxes */
            const double vf2 = v_frame[0] * v_frame[0] + v_frame[1] * v_frame[1] + v_frame[2] * v_frame[2];
            double lab_v[3] = {rf_v[0], rf_v[1], rf_v[2]};
            double lab_p = rf_p + v_frame[0] * rf_v[0] + v_frame[1] * rf_v[1] + v_frame[2] * rf_v[2];
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            lab_p += 0.5 * vf2 * rf_rho;
            for(int d = 0; d < 3; ++d) {lab_v[d] += v_frame[d] * rf_rho;}
            const double flux_rho = face_area_norm * rf_rho;
#else
            (void)vf2;
#endif

            /* ---- Start Reverse Pass for pair (i, j) ---- */
            double flux_rho_b = 0.0;
            (void)flux_rho_b;
            double flux_v_b[3] = {ab_i[0], ab_i[1], ab_i[2]};
            double flux_p_b = dub_i;
            double face_area_b[3] = {0.0, 0.0, 0.0};
            double face_norm_b = 0.0;
            double n_unit_b[3] = {0.0, 0.0, 0.0};
            double pm_bar = 0.0, s_m_b = 0.0;
            double v_i_b = 0.0, v_j_b = 0.0;
            double wk_i_b = 0.0, wk_j_b = 0.0, dwk_i_b = 0.0, dwk_j_b = 0.0;
            double dp_b[3] = {0.0, 0.0, 0.0};
            double vp_j_b[3] = {0.0, 0.0, 0.0};
#ifdef MAGNETIC
            double flux_b_b[3] = {dtbb_i[0], dtbb_i[1], dtbb_i[2]};
            double b_nc_b = -divbb_i * face_area_norm;
            face_norm_b -= divbb_i * b_nc;
            for(int d = 0; d < 3; ++d) {face_area_b[d] += fab_i[d];}
            double face_pmag_b = 0.0;
            double phi_nm_b = 0.0, phi_ndb_b = 0.0;
            double phi_l_b = 0.0, phi_r_b = 0.0;

            /* out.DtInternalEnergy += 0.5 * b2_i * Face_Area_Norm * (-face_area_dot_vel + face_vel_i)
             * Note: -face_area_dot_vel + face_vel_i = 0.5 * (face_vel_i - face_vel_j) = 0.5 * dot(vel_i - vel_j, n_unit) */
            const double fvel_diff = face_vel_i - face_vel_j;
            const double wt_fs = 0.5 * face_area_norm * fvel_diff;
            const double b2_wt_b = dub_i;
            for(int d = 0; d < 3; ++d) {loc_bf_b[d] += b2_wt_b * wt_fs * bf_i[d];}
            face_norm_b += b2_wt_b * 0.5 * b2_i * 0.5 * fvel_diff;
            const double fvd_b = b2_wt_b * 0.25 * b2_i * face_area_norm;
            for(int d = 0; d < 3; ++d)
            {
                loc_vp_b[d] += fvd_b * n_unit[d];
                vp_j_b[d]   -= fvd_b * n_unit[d];
                n_unit_b[d] += fvd_b * (vel_i[d] - vel_j[d]);
            }

#ifdef DIVBCLEANING_DEDNER
            /* Dedner face-area couplings:
             *   DtB_PhiCorr += phi_ndb * Face_Area_Vec
             *   DtB         += phi_nm * Face_Area_Vec
             *   DtU         += phi_nm * dot(Face_Area_Vec, bf_i) */
            for(int d = 0; d < 3; ++d)
            {
                phi_ndb_b      += dtbpcb_i[d] * face_area_vec[d];
                face_area_b[d] += dtbpcb_i[d] * phi_ndb;

                phi_nm_b       += dtbb_i[d] * face_area_vec[d] + dub_i * face_area_vec[d] * bf_i[d];
                face_area_b[d] += dtbb_i[d] * phi_nm + dub_i * phi_nm * bf_i[d];
                loc_bf_b[d]    += dub_i * phi_nm * face_area_vec[d];
            }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            /* Fluxes.phi = Fluxes.rho * (Fluxes.rho < 0 ? R.phi : L.phi) */
            if(flux_rho < 0.0)
            {
                flux_rho_b += dtphib_i * r_vec.R.phi;
                phi_r_b    += dtphib_i * flux_rho;
            }
            else
            {
                flux_rho_b += dtphib_i * r_vec.L.phi;
                phi_l_b    += dtphib_i * flux_rho;
            }
#endif
#endif
#endif

#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            flux_rho_b += dmb_i;
            /* Backprop MFV dmass_holder = clamp(flux_rho * dt_step_phys, +/- 0.1 * m_lim) */
            const double dmass_raw = flux_rho * dt_step_phys;
            const bool from_j = (dmass_raw > 0.0);
            const double dmass_lim = 0.1 * (from_j ? m_j : m_i);
            const double dmh_b = 0.5 * (p_ddm_b[i] - p_ddm_b[j]);
            if(fabs(dmass_raw) > dmass_lim)
            {
                const double sgn = (dmass_raw > 0.0) ? 1.0 : -1.0;
                if(from_j) {Kokkos::atomic_add(&p_m_b[j], 0.1 * sgn * dmh_b);}
                else       {loc_m_b += 0.1 * sgn * dmh_b;}
            }
            else
            {
                flux_rho_b += dmh_b * dt_step_phys;
            }
#endif

#if defined(HYDRO_MESHLESS_FINITE_MASS) && (SLOPE_LIMITER_TOLERANCE < 2)
            /* Exact adjoint of MFM face entropic switch (hydro_core_meshless_functions.h:681-728) */
            const double sm_over_c = fabs(s_m) / DMIN(cs_i, cs_j);
            if((sm_over_c < eps_ent_big) || (leak_vs_tol > 1.0))
            {
                int use_ent = 1;
#ifdef MAGNETIC
                const double p_m_ent = p_m - r_out.Face_MagneticPressure;
#else
                const double p_m_ent = p_m;
#endif
                const double facenorm_pm = p_m_ent * face_area_norm;
                const double pdv_fac = p_m_ent * vdotr2_phys;
                const double pdv_i = dwk_i * v_i * v_i * drk_i * pdv_fac;
                const double pdv_j = dwk_j * v_j * v_j * drk_j * pdv_fac;
                const double du_old = facenorm_pm * (s_m + face_area_dot_vel);
                const double du_new = 0.5 * (pdv_i - pdv_j + facenorm_pm * (face_vel_i + face_vel_j));
                const double cnum2 = cnum_j * cnum_j;
                const double th_i = p_i / rho_i, th_j = p_j / rho_j;
                if(sm_over_c > eps_ent_small && cnum2 < cnumcrit2)
                {
                    if(th_i > 1.001 * th_j)
                    {
                        const double dtoj = -du_old + facenorm_pm * face_vel_j;
                        if(dtoj > 0.0 || (dtoj < 0.0 && dtoj > -du_new + facenorm_pm * face_vel_j)) {use_ent = 0;}
                    }
                    else if(1.001 * th_i < th_j)
                    {
                        const double dtoi = du_old - facenorm_pm * face_vel_i;
                        if(dtoi > 0.0 || (dtoi < 0.0 && dtoi > du_new - facenorm_pm * face_vel_i)) {use_ent = 0;}
                    }
                    else
                    {
                        const double dtoj = -du_old + facenorm_pm * face_vel_j;
                        const double dtoi =  du_old - facenorm_pm * face_vel_i;
                        if((dtoj < 0.0 && dtoj > -du_new + facenorm_pm * face_vel_j) ||
                           (dtoi < 0.0 && dtoi >  du_new - facenorm_pm * face_vel_i)) {use_ent = 0;}
                    }
                }
                if(cnum2 >= cnumcrit2) {use_ent = 1;}
                if(use_ent)
                {
                    /* Fluxes.p += du_new - du_old = 0.5*(pdv_i - pdv_j) - facenorm_pm * s_m */
                    const double b_ent = flux_p_b;
                    double pm_ent_b = -b_ent * face_area_norm * s_m;
                    face_norm_b -= b_ent * p_m_ent * s_m;
                    s_m_b       -= b_ent * facenorm_pm;

                    /* Backprop 0.5 * (pdv_i - pdv_j) */
                    const double bi =  0.5 * b_ent;
                    const double bj = -0.5 * b_ent;
                    dwk_i_b   += bi * v_i * v_i * drk_i * pdv_fac;
                    v_i_b     += bi * 2.0 * dwk_i * v_i * drk_i * pdv_fac;
                    loc_drk_b += bi * dwk_i * v_i * v_i * pdv_fac;
                    dwk_j_b   += bj * v_j * v_j * drk_j * pdv_fac;
                    v_j_b     += bj * 2.0 * dwk_j * v_j * drk_j * pdv_fac;
                    Kokkos::atomic_add(&p_drk_b[j], bj * dwk_j * v_j * v_j * pdv_fac);

                    const double pdv_fac_b = bi * dwk_i * v_i * v_i * drk_i + bj * dwk_j * v_j * v_j * drk_j;
                    pm_ent_b += pdv_fac_b * vdotr2_phys;
                    const double vdotr2_phys_b = pdv_fac_b * p_m_ent;
                    /* vdotr2_phys = dot(vel_i - vel_j, dp) / r */
                    const double c_vr = vdotr2_phys_b * rinv;
                    const double r_b_ent = -vdotr2_phys_b * vdotr2_phys * rinv;
                    for(int d = 0; d < 3; ++d)
                    {
                        loc_vp_b[d] += c_vr * dp[d];
                        vp_j_b[d]   -= c_vr * dp[d];
                        dp_b[d]     += c_vr * dv_ij[d] + r_b_ent * dp[d] * rinv;
                    }
                    pm_bar += pm_ent_b;
#ifdef MAGNETIC
                    face_pmag_b -= pm_ent_b;
#endif
                }
            }
#endif

            /* Backprop Fluxes = face_area_norm * lab_fluxes */
            double lab_v_b[3] = {flux_v_b[0] * face_area_norm, flux_v_b[1] * face_area_norm, flux_v_b[2] * face_area_norm};
            double lab_p_b = flux_p_b * face_area_norm;
            face_norm_b += flux_p_b * lab_p
                         + flux_v_b[0] * lab_v[0] + flux_v_b[1] * lab_v[1] + flux_v_b[2] * lab_v[2];
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            double rf_rho_b = flux_rho_b * face_area_norm;
            face_norm_b += flux_rho_b * rf_rho;
#else
            double rf_rho_b = 0.0;
#endif
#ifdef MAGNETIC
            double lab_b_b[3] = {flux_b_b[0] * face_area_norm, flux_b_b[1] * face_area_norm, flux_b_b[2] * face_area_norm};
            face_norm_b += flux_b_b[0] * lab_b[0] + flux_b_b[1] * lab_b[1] + flux_b_b[2] * lab_b[2];
#endif

            /* Backprop de-boost to simulation frame */
            double rf_p_b = lab_p_b;
            double rf_v_b[3] = {lab_v_b[0] + lab_p_b * v_frame[0],
                                lab_v_b[1] + lab_p_b * v_frame[1],
                                lab_v_b[2] + lab_p_b * v_frame[2]};
            double vf_b[3] = {lab_p_b * rf_v[0], lab_p_b * rf_v[1], lab_p_b * rf_v[2]};
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            rf_rho_b += 0.5 * vf2 * lab_p_b
                      + v_frame[0] * lab_v_b[0] + v_frame[1] * lab_v_b[1] + v_frame[2] * lab_v_b[2];
            for(int d = 0; d < 3; ++d) {vf_b[d] += lab_p_b * rf_rho * v_frame[d] + lab_v_b[d] * rf_rho;}
#endif
#ifdef MAGNETIC
            double rf_b_b[3] = {lab_b_b[0], lab_b_b[1], lab_b_b[2]};
            for(int d = 0; d < 3; ++d)
            {
                vf_b[d] -= lab_b_b[d] * b_nc;
                b_nc_b  -= lab_b_b[d] * v_frame[d];
            }
#endif

            /* Backprop Riemann solver (HLLC or HLLD+Dedner) */
            double r_l_b = 0.0, p_l_b = 0.0, vl_b[3] = {0.0, 0.0, 0.0};
            double r_r_b = 0.0, p_r_b = 0.0, vr_b[3] = {0.0, 0.0, 0.0};
            const double vl_in[3] = {r_vec.L.v[0], r_vec.L.v[1], r_vec.L.v[2]};
            const double vr_in[3] = {r_vec.R.v[0], r_vec.R.v[1], r_vec.R.v[2]};
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            const bool is_mfv = true;
#else
            const bool is_mfv = false;
#endif
#ifdef MAGNETIC
            double bl_b[3] = {0.0, 0.0, 0.0}, br_b[3] = {0.0, 0.0, 0.0};
            const double bl_in[3] = {r_vec.L.B[0], r_vec.L.B[1], r_vec.L.B[2]};
            const double br_in[3] = {r_vec.R.B[0], r_vec.R.B[1], r_vec.R.B[2]};
#ifdef DIVBCLEANING_DEDNER
            const double phi_l_in = r_vec.L.phi, phi_r_in = r_vec.R.phi;
#else
            const double phi_l_in = 0.0, phi_r_in = 0.0;
#endif
            gizmo_diff::hlld_gizmo_adjoint(
                r_vec.L.rho, r_vec.L.p, vl_in, bl_in, phi_l_in,
                r_vec.R.rho, r_vec.R.p, vr_in, br_in, phi_r_in,
                n_unit, p_tot_lim, is_mfv,
                rf_rho_b, rf_v_b, rf_p_b, rf_b_b,
                b_nc_b, phi_nm_b, phi_ndb_b, face_pmag_b, pm_bar, s_m_b,
                r_l_b, p_l_b, vl_b, bl_b, phi_l_b,
                r_r_b, p_r_b, vr_b, br_b, phi_r_b,
                n_unit_b);
#else
            gizmo_diff::hllc_gizmo_adjoint(
                r_vec.L.rho, r_vec.L.p, vl_in,
                r_vec.R.rho, r_vec.R.p, vr_in,
                n_unit, p_tot_lim, is_mfv,
                rf_rho_b, rf_v_b, rf_p_b, pm_bar, s_m_b,
                r_l_b, p_l_b, vl_b, r_r_b, p_r_b, vr_b, n_unit_b);
#endif

            /* Backprop face reconstruction -> (rho, P, VelPred, B, Phi, v_frame, Gradients, dp) */
            double rho_j_b = 0.0, p_j_b = 0.0;
            double grho_j_b[3] = {0.0, 0.0, 0.0}, gp_j_b[3] = {0.0, 0.0, 0.0};
            double gv_j_b[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            double dist_i_b[3] = {0.0, 0.0, 0.0}, dist_j_b[3] = {0.0, 0.0, 0.0};
#ifdef MAGNETIC
            double bf_j_b[3] = {0.0, 0.0, 0.0};
            double gb_j_b[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
#ifdef DIVBCLEANING_DEDNER
            double phif_j_b = 0.0;
            double gphi_j_b[3] = {0.0, 0.0, 0.0};
#endif
#endif

            if(fallback_level == 0)
            {
                gizmo_diff::reconstruct_face_states_adjoint(
                    rho_i, grho_i, rho_j, grho_j, dist_i, dist_j, recon_mode,
                    r_l_b, r_r_b, loc_rho_b, loc_grho_b, rho_j_b, grho_j_b, dist_i_b, dist_j_b);
                gizmo_diff::reconstruct_face_states_adjoint(
                    p_i, gp_i, p_j, gp_j, dist_i, dist_j, recon_mode,
                    p_l_b, p_r_b, loc_p_b, loc_gp_b, p_j_b, gp_j_b, dist_i_b, dist_j_b);
                for(int kv = 0; kv < 3; ++kv)
                {
                    double vi_rel_b = 0.0, vj_rel_b = 0.0;
                    gizmo_diff::reconstruct_face_states_adjoint(
                        vel_i[kv] - v_frame[kv], gv_i[kv], vel_j[kv] - v_frame[kv], gv_j[kv],
                        dist_i, dist_j, recon_mode,
                        vl_b[kv], vr_b[kv], vi_rel_b, &loc_gv_b[3 * kv], vj_rel_b, &gv_j_b[3 * kv],
                        dist_i_b, dist_j_b);
                    loc_vp_b[kv] += vi_rel_b;
                    vp_j_b[kv]   += vj_rel_b;
                    vf_b[kv]     -= (vi_rel_b + vj_rel_b);
                }
#ifdef MAGNETIC
                for(int kb = 0; kb < 3; ++kb)
                {
                    gizmo_diff::reconstruct_face_states_adjoint(
                        bf_i[kb], gb_i[kb], bf_j[kb], gb_j[kb], dist_i, dist_j, slim_mode_b,
                        bl_b[kb], br_b[kb], loc_bf_b[kb], &loc_gb_b[3 * kb], bf_j_b[kb], &gb_j_b[3 * kb],
                        dist_i_b, dist_j_b);
                }
#ifdef DIVBCLEANING_DEDNER
                gizmo_diff::reconstruct_face_states_adjoint(
                    phif_i, gphi_i, phif_j, gphi_j, dist_i, dist_j, 2,
                    phi_l_b, phi_r_b, loc_phif_b, loc_gphi_b, phif_j_b, gphi_j_b, dist_i_b, dist_j_b);
#endif
#endif
                for(int d = 0; d < 3; ++d) {dp_b[d] += 0.5 * (dist_j_b[d] - dist_i_b[d]);}
            }
            else if(fallback_level == 1)
            {
                loc_rho_b += r_r_b; rho_j_b += r_l_b;
                loc_p_b   += p_r_b; p_j_b   += p_l_b;
                for(int kv = 0; kv < 3; ++kv)
                {
                    loc_vp_b[kv] += vr_b[kv];
                    vp_j_b[kv]   += vl_b[kv];
                    vf_b[kv]     -= (vr_b[kv] + vl_b[kv]);
                }
#ifdef MAGNETIC
                for(int kb = 0; kb < 3; ++kb) {loc_bf_b[kb] += br_b[kb]; bf_j_b[kb] += bl_b[kb];}
#ifdef DIVBCLEANING_DEDNER
                loc_phif_b += phi_r_b; phif_j_b += phi_l_b;
#endif
#endif
            }
            else
            {
                loc_rho_b += r_r_b; rho_j_b += r_l_b;
                loc_p_b   += p_r_b; p_j_b   += p_l_b;
#ifdef MAGNETIC
                for(int kb = 0; kb < 3; ++kb) {loc_bf_b[kb] += br_b[kb]; bf_j_b[kb] += bl_b[kb];}
#ifdef DIVBCLEANING_DEDNER
                loc_phif_b += phi_r_b; phif_j_b += phi_l_b;
#endif
#endif
            }

            /* Backprop v_frame */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            for(int d = 0; d < 3; ++d)
            {
                loc_pvel_b[d] += 0.5 * vf_b[d];
                Kokkos::atomic_add(&p_pvel_b[3 * j + d], 0.5 * vf_b[d]);
            }
#else
            for(int d = 0; d < 3; ++d)
            {
                loc_vp_b[d] += 0.5 * vf_b[d];
                vp_j_b[d]   += 0.5 * vf_b[d];
            }
#endif

            /* Backprop compute_finitevol_faces */
            double nvt_j_b[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            gizmo_diff::compute_finitevol_faces_adjoint(
                dp, r, v_i, v_j, wk_i, wk_j, dwk_i, dwk_j,
                CellP[i].NV_T, CellP[j].NV_T, cnum_j, cnumcrit2, psize_i, psize_j,
                face_area_b, face_norm_b, n_unit_b,
                dp_b, v_i_b, v_j_b, wk_i_b, wk_j_b, dwk_i_b, dwk_j_b, loc_nvt_b, nvt_j_b);

            /* Backprop V_i = m_i / rho_i, V_j = m_j / rho_j */
            loc_m_b   += v_i_b / rho_i;
            loc_rho_b -= v_i_b * v_i / rho_i;
            double m_j_b_pair = v_j_b / rho_j;
            rho_j_b -= v_j_b * v_j / rho_j;

#ifdef MAGNETIC
            /* Convert j-side bf_j_b -> BPred_j_b, rho_j_b, m_j_b (bf_j = BPred_j * rho_j / m_j) */
            for(int d = 0; d < 3; ++d)
            {
                if(bf_j_b[d] != 0.0)
                {
                    Kokkos::atomic_add(&p_bp_b[3 * j + d], bf_j_b[d] * rho_j * inv_m_j);
                    rho_j_b    += bf_j_b[d] * CellP[j].BPred[d] * inv_m_j;
                    m_j_b_pair -= bf_j_b[d] * bf_j[d] * inv_m_j;
                }
            }
            for(int k = 0; k < 9; ++k) {if(gb_j_b[k] != 0.0) {Kokkos::atomic_add(&p_gb_b[9 * j + k], gb_j_b[k]);}}
#ifdef DIVBCLEANING_DEDNER
            if(phif_j_b != 0.0)
            {
                Kokkos::atomic_add(&p_phip_b[j], phif_j_b * inv_m_j);
                m_j_b_pair -= phif_j_b * phif_j * inv_m_j;
            }
            for(int d = 0; d < 3; ++d) {if(gphi_j_b[d] != 0.0) {Kokkos::atomic_add(&p_gphi_b[3 * j + d], gphi_j_b[d]);}}
#endif
#endif

            /* Backprop wk_i, dwk_i, wk_j, dwk_j -> r (dp) and h_i, h_j */
            const double r_b_kern = wk_i_b * dwk_i + dwk_i_b * d2wk_i
                                  + wk_j_b * dwk_j + dwk_j_b * d2wk_j;
            loc_h_b += wk_i_b * dwk_i_dh + dwk_i_b * d2wk_i_dh;
            const double h_j_b = wk_j_b * dwk_j_dh + dwk_j_b * d2wk_j_dh;
            for(int d = 0; d < 3; ++d) {dp_b[d] += r_b_kern * dp[d] * rinv;}

            /* dp = Pos_i - Pos_j -> scatter to i and j */
            for(int d = 0; d < 3; ++d)
            {
                loc_pos_b[d] += dp_b[d];
                Kokkos::atomic_add(&p_pos_b[3 * j + d], -dp_b[d]);
                if(vp_j_b[d] != 0.0)   {Kokkos::atomic_add(&p_vp_b[3 * j + d], vp_j_b[d]);}
                if(grho_j_b[d] != 0.0) {Kokkos::atomic_add(&p_grho_b[3 * j + d], grho_j_b[d]);}
                if(gp_j_b[d] != 0.0)   {Kokkos::atomic_add(&p_gp_b[3 * j + d], gp_j_b[d]);}
            }
            for(int k = 0; k < 9; ++k) {if(gv_j_b[k] != 0.0)  {Kokkos::atomic_add(&p_gv_b[9 * j + k], gv_j_b[k]);}}
            for(int k = 0; k < 6; ++k) {if(nvt_j_b[k] != 0.0) {Kokkos::atomic_add(&p_nvt_b[6 * j + k], nvt_j_b[k]);}}
            if(m_j_b_pair != 0.0) {Kokkos::atomic_add(&p_m_b[j], m_j_b_pair);}
            if(rho_j_b != 0.0)    {Kokkos::atomic_add(&p_rho_b[j], rho_j_b);}
            if(p_j_b != 0.0)      {Kokkos::atomic_add(&p_p_b[j], p_j_b);}
            if(h_j_b != 0.0)      {Kokkos::atomic_add(&p_h_b[j], h_j_b);}
        }

#ifdef MAGNETIC
        /* Backprop winning MaxSignalVel pair (if msvb_i != 0) */
        if(msvb_i != 0.0)
        {
            if(best_vsig_j < 0)
            {
                /* cs_i won */
                loc_p_b   += msvb_i * 0.5 * gamma / (rho_i * cs_i);
                loc_rho_b -= msvb_i * 0.5 * cs_i / rho_i;
            }
            else
            {
                const int j = best_vsig_j;
                Vec3<double> dp_v = P[i].Pos - P[j].Pos;
                nearest_xyz(dp_v);
                const double r2 = dp_v.norm_sq();
                const double r = sqrt(r2);
                const double rinv = 1.0 / r;
                const double dp_a[3] = {dp_v[0], dp_v[1], dp_v[2]};
                const double m_j = P[j].Mass;
                const double inv_m_j = 1.0 / m_j;
                const double rho_j = CellP[j].Density;
                const double p_j = CellP[j].Pressure;
                const double cs_j = sqrt(gamma * p_j / rho_j);
                const double bf_j[3] = {CellP[j].BPred[0] * rho_j * inv_m_j,
                                        CellP[j].BPred[1] * rho_j * inv_m_j,
                                        CellP[j].BPred[2] * rho_j * inv_m_j};
                const double b2_j = bf_j[0]*bf_j[0] + bf_j[1]*bf_j[1] + bf_j[2]*bf_j[2];
                const double alfven2_j_raw = b2_j / rho_j;
                const bool alf_j_capped = (alfven2_j_raw > 1000.0 * cs_j * cs_j);
                const double alfven2_j = alf_j_capped ? (1000.0 * cs_j * cs_j) : alfven2_j_raw;
                const double vcsa2_i = cs_i * cs_i + alfven2_i;
                const double vcsa2_j = cs_j * cs_j + alfven2_j;
                const double bpro_i = (bf_i[0]*dp_a[0] + bf_i[1]*dp_a[1] + bf_i[2]*dp_a[2]) * rinv;
                const double bpro_j = (bf_j[0]*dp_a[0] + bf_j[1]*dp_a[1] + bf_j[2]*dp_a[2]) * rinv;
                const double ms_i = sqrt(0.5 * (vcsa2_i + sqrt(DMAX(0.0, vcsa2_i*vcsa2_i - 4.0*cs_i*cs_i*bpro_i*bpro_i/rho_i))));
                const double ms_j = sqrt(0.5 * (vcsa2_j + sqrt(DMAX(0.0, vcsa2_j*vcsa2_j - 4.0*cs_j*cs_j*bpro_j*bpro_j/rho_j))));
                const double dv_a[3] = {vel_i[0] - CellP[j].VelPred[0],
                                        vel_i[1] - CellP[j].VelPred[1],
                                        vel_i[2] - CellP[j].VelPred[2]};
                const double vdr = dv_a[0]*dp_a[0] + dv_a[1]*dp_a[1] + dv_a[2]*dp_a[2];

                double dp_mb[3] = {0.0, 0.0, 0.0};
                if(vdr < 0.0)
                {
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                    const double c_app = -3.0 * msvb_i;
#else
                    const double c_app = -msvb_i;
#endif
                    const double c_vr = c_app * rinv;
                    const double r_mb = -c_app * (vdr * rinv) * rinv;
                    for(int d = 0; d < 3; ++d)
                    {
                        loc_vp_b[d] += c_vr * dp_a[d];
                        Kokkos::atomic_add(&p_vp_b[3 * j + d], -c_vr * dp_a[d]);
                        dp_mb[d] += c_vr * dv_a[d] + r_mb * dp_a[d] * rinv;
                    }
                }
                const double ms_i_b = (ms_i >= ms_j) ? (2.0 * msvb_i) : 0.0;
                const double ms_j_b = (ms_i >= ms_j) ? 0.0 : (2.0 * msvb_i);
                auto adj_magspeed = [&](double ms_val, double ms_b, double rho_s, double p_s, double cs_s,
                                        const double bf_s[3], double vcsa2_s, double bpro_s, bool alf_cap,
                                        double &rho_sb, double &p_sb, double bf_sb[3]) {
                    if(ms_b == 0.0 || ms_val <= 0.0) {return;}
                    const double disc_r = vcsa2_s * vcsa2_s - 4.0 * cs_s * cs_s * bpro_s * bpro_s / rho_s;
                    const double sqd = (disc_r > 0.0) ? sqrt(disc_r) : 0.0;
                    const double num_b = ms_b * 0.25 / ms_val;
                    double vcsa2_b = num_b;
                    double cs2_b = 0.0, bpro_b = 0.0;
                    if(disc_r > 0.0 && sqd > 0.0)
                    {
                        const double d_b = num_b / (2.0 * sqd);
                        vcsa2_b += d_b * 2.0 * vcsa2_s;
                        const double k_t = -4.0 * d_b;
                        cs2_b   += k_t * bpro_s * bpro_s / rho_s;
                        bpro_b  += k_t * cs_s * cs_s * 2.0 * bpro_s / rho_s;
                        rho_sb  -= k_t * cs_s * cs_s * bpro_s * bpro_s / (rho_s * rho_s);
                    }
                    if(alf_cap)
                    {
                        cs2_b += 1001.0 * vcsa2_b;
                    }
                    else
                    {
                        cs2_b += vcsa2_b;
                        const double b2_s = bf_s[0]*bf_s[0] + bf_s[1]*bf_s[1] + bf_s[2]*bf_s[2];
                        rho_sb -= vcsa2_b * b2_s / (rho_s * rho_s);
                        for(int d = 0; d < 3; ++d) {bf_sb[d] += vcsa2_b * 2.0 * bf_s[d] / rho_s;}
                    }
                    p_sb   += cs2_b * gamma / rho_s;
                    rho_sb -= cs2_b * gamma * p_s / (rho_s * rho_s);
                    if(bpro_b != 0.0)
                    {
                        const double r_bb = -bpro_b * bpro_s * rinv;
                        for(int d = 0; d < 3; ++d)
                        {
                            bf_sb[d] += bpro_b * dp_a[d] * rinv;
                            dp_mb[d] += bpro_b * bf_s[d] * rinv + r_bb * dp_a[d] * rinv;
                        }
                    }
                };
                adj_magspeed(ms_i, ms_i_b, rho_i, p_i, cs_i, bf_i, vcsa2_i, bpro_i, alf_i_capped,
                             loc_rho_b, loc_p_b, loc_bf_b);
                if(ms_j_b != 0.0)
                {
                    double rjb = 0.0, pjb = 0.0, bfjb[3] = {0.0, 0.0, 0.0};
                    adj_magspeed(ms_j, ms_j_b, rho_j, p_j, cs_j, bf_j, vcsa2_j, bpro_j, alf_j_capped,
                                 rjb, pjb, bfjb);
                    double mjb = 0.0;
                    for(int d = 0; d < 3; ++d)
                    {
                        if(bfjb[d] != 0.0)
                        {
                            Kokkos::atomic_add(&p_bp_b[3 * j + d], bfjb[d] * rho_j * inv_m_j);
                            rjb += bfjb[d] * CellP[j].BPred[d] * inv_m_j;
                            mjb -= bfjb[d] * bf_j[d] * inv_m_j;
                        }
                    }
                    if(rjb != 0.0) {Kokkos::atomic_add(&p_rho_b[j], rjb);}
                    if(pjb != 0.0) {Kokkos::atomic_add(&p_p_b[j], pjb);}
                    if(mjb != 0.0) {Kokkos::atomic_add(&p_m_b[j], mjb);}
                }
                for(int d = 0; d < 3; ++d)
                {
                    if(dp_mb[d] != 0.0)
                    {
                        loc_pos_b[d] += dp_mb[d];
                        Kokkos::atomic_add(&p_pos_b[3 * j + d], -dp_mb[d]);
                    }
                }
            }
        }

        /* Convert i-side loc_bf_b -> BPred_i, rho_i, m_i; loc_phif_b -> PhiPred_i, m_i */
        for(int d = 0; d < 3; ++d)
        {
            if(loc_bf_b[d] != 0.0)
            {
                Kokkos::atomic_add(&p_bp_b[3 * i + d], loc_bf_b[d] * rho_i * inv_m_i);
                loc_rho_b += loc_bf_b[d] * CellP[i].BPred[d] * inv_m_i;
                loc_m_b   -= loc_bf_b[d] * bf_i[d] * inv_m_i;
            }
        }
        for(int k = 0; k < 9; ++k) {Kokkos::atomic_add(&p_gb_b[9 * i + k], loc_gb_b[k]);}
#ifdef DIVBCLEANING_DEDNER
        if(loc_phif_b != 0.0)
        {
            Kokkos::atomic_add(&p_phip_b[i], loc_phif_b * inv_m_i);
            loc_m_b -= loc_phif_b * phif_i * inv_m_i;
        }
        for(int d = 0; d < 3; ++d) {Kokkos::atomic_add(&p_gphi_b[3 * i + d], loc_gphi_b[d]);}
#endif
#endif /* MAGNETIC */

        /* Accumulate thread-local i-side bars */
        for(int d = 0; d < 3; ++d)
        {
            Kokkos::atomic_add(&p_pos_b[3 * i + d], loc_pos_b[d]);
            Kokkos::atomic_add(&p_vp_b[3 * i + d], loc_vp_b[d]);
            Kokkos::atomic_add(&p_grho_b[3 * i + d], loc_grho_b[d]);
            Kokkos::atomic_add(&p_gp_b[3 * i + d], loc_gp_b[d]);
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            Kokkos::atomic_add(&p_pvel_b[3 * i + d], loc_pvel_b[d]);
#endif
        }
        for(int k = 0; k < 9; ++k) {Kokkos::atomic_add(&p_gv_b[9 * i + k], loc_gv_b[k]);}
        for(int k = 0; k < 6; ++k) {Kokkos::atomic_add(&p_nvt_b[6 * i + k], loc_nvt_b[k]);}
        Kokkos::atomic_add(&p_m_b[i], loc_m_b);
        Kokkos::atomic_add(&p_rho_b[i], loc_rho_b);
        Kokkos::atomic_add(&p_p_b[i], loc_p_b);
        Kokkos::atomic_add(&p_h_b[i], loc_h_b);
        Kokkos::atomic_add(&p_drk_b[i], loc_drk_b);
    });
    Kokkos::fence();

    /* Reverse-comm ghost gradient bars back to home ranks before gradients adjoint */
    ghost_reverse_add_buffer(grad_rho_bar.data(), 3);
    ghost_reverse_add_buffer(grad_p_bar.data(), 3);
    ghost_reverse_add_buffer(grad_v_bar.data(), 9);
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    ghost_reverse_add_buffer(pvel_bar_local.data(), 3);
#endif
#ifdef MAGNETIC
    ghost_reverse_add_buffer(grad_b_bar.data(), 9);
#ifdef DIVBCLEANING_DEDNER
    ghost_reverse_add_buffer(grad_phi_bar.data(), 3);
#endif
    /* Build pre-hydro_force divB values for current local particles (needed by gradients' alim2) */
    std::vector<double> div_b_prev_vals(n_local, 0.0);
    if(!apply_init_b_conversion) /* the same on all tasks: the gather below is collective, also for a task without gas */
    {
        if(NTask == 1)
        {
            std::unordered_map<MyIDType, double> id_to_divb;
            id_to_divb.reserve(DiffPreStepSnapshot.gas.size() * 2 + 1);
            for(const auto &g : DiffPreStepSnapshot.gas) {id_to_divb[g.id] = g.div_b;}
            for(int i = 0; i < n_local; ++i)
            {
                auto it = id_to_divb.find(P[i].ID);
                if(it != id_to_divb.end()) {div_b_prev_vals[i] = it->second;}
            }
        }
        else
        {
            struct IdDivB { MyIDType id; double div_b; };
            const int n_pre_loc = static_cast<int>(DiffPreStepSnapshot.gas.size());
            std::vector<IdDivB> loc_pairs(n_pre_loc);
            for(int k = 0; k < n_pre_loc; ++k) {loc_pairs[k] = {DiffPreStepSnapshot.gas[k].id, DiffPreStepSnapshot.gas[k].div_b};}
            const int nb = static_cast<int>(loc_pairs.size() * sizeof(IdDivB));
            std::vector<int> rb(NTask, 0), dp_arr(NTask, 0);
            MPI_Allgather(&nb, 1, MPI_INT, rb.data(), 1, MPI_INT, MPI_COMM_WORLD);
            int tb = 0;
            for(int r = 0; r < NTask; ++r) {dp_arr[r] = tb; tb += rb[r];}
            const size_t nt = static_cast<size_t>(tb) / sizeof(IdDivB);
            std::vector<IdDivB> gall(nt);
            MPI_Allgatherv(loc_pairs.data(), nb, MPI_BYTE, gall.data(), rb.data(), dp_arr.data(), MPI_BYTE, MPI_COMM_WORLD);
            std::unordered_map<MyIDType, double> id_to_divb;
            id_to_divb.reserve(nt * 2 + 1);
            for(const auto &p : gall) {id_to_divb[p.id] = p.div_b;}
            for(int i = 0; i < n_local; ++i)
            {
                auto it = id_to_divb.find(P[i].ID);
                if(it != id_to_divb.end()) {div_b_prev_vals[i] = it->second;}
            }
        }
    }
    const double *p_divb_prev = div_b_prev_vals.data();
    double *p_divb_prev_b = div_b_prev_bar_out.data();
#endif

    /* ---- Pass 4: Adjoint of hydro_gradient_calc() over live corridor_csr ---- */
#if defined(MAGNETIC) && defined(DIVBCLEANING_DEDNER)
    constexpr int kNumGradFields = 9; /* rho, P, vx, vy, vz, Bx, By, Bz, Phi */
#elif defined(MAGNETIC)
    constexpr int kNumGradFields = 8; /* rho, P, vx, vy, vz, Bx, By, Bz */
#else
    constexpr int kNumGradFields = 5; /* rho, P, vx, vy, vz */
#endif
    Kokkos::parallel_for("diff_gradients_adj", DiffHostRange(0, n_act), [=](int slot) {
        const int i = act_idx[slot];
        if(P[i].Type != 0 || P[i].Mass <= 0.0 || CellP[i].Density <= 0.0) {return;}

        const double h_i = P[i].KernelRadius;
        const double m_i = P[i].Mass;
        const double inv_m_i = 1.0 / m_i;
        const double rho_i = CellP[i].Density;
        const double p_i = CellP[i].Pressure;
        const double vel_i[3] = {CellP[i].VelPred[0], CellP[i].VelPred[1], CellP[i].VelPred[2]};
        const double cnum_i = CellP[i].ConditionNumber;
        (void)inv_m_i;

        double q_i[kNumGradFields];
        q_i[0] = rho_i; q_i[1] = p_i;
        q_i[2] = vel_i[0]; q_i[3] = vel_i[1]; q_i[4] = vel_i[2];
#ifdef MAGNETIC
        q_i[5] = CellP[i].BPred[0] * rho_i * inv_m_i;
        q_i[6] = CellP[i].BPred[1] * rho_i * inv_m_i;
        q_i[7] = CellP[i].BPred[2] * rho_i * inv_m_i;
#ifdef DIVBCLEANING_DEDNER
        q_i[8] = CellP[i].PhiPred * inv_m_i;
#endif
#endif

        double g_out_bar[kNumGradFields][3];
        for(int d = 0; d < 3; ++d)
        {
            g_out_bar[0][d] = p_grho_b[3 * i + d];
            g_out_bar[1][d] = p_gp_b[3 * i + d];
            for(int kv = 0; kv < 3; ++kv) {g_out_bar[2 + kv][d] = p_gv_b[9 * i + 3 * kv + d];}
#ifdef MAGNETIC
            for(int kb = 0; kb < 3; ++kb) {g_out_bar[5 + kb][d] = p_gb_b[9 * i + 3 * kb + d];}
#ifdef DIVBCLEANING_DEDNER
            g_out_bar[8][d] = p_gphi_b[3 * i + d];
#endif
#endif
        }

        /* Recompute raw gradient sums + min/max extrema + winning neighbor indices on corridor_csr */
        double raw_sum[kNumGradFields][3] = {};
        double vmax[kNumGradFields];
        double vmin[kNumGradFields];
        int j_max[kNumGradFields];
        int j_min[kNumGradFields];
        for(int v = 0; v < kNumGradFields; ++v) {vmax[v] = 0.0; vmin[v] = 0.0; j_max[v] = -1; j_min[v] = -1;}
        double max_dist = 0.0;
        int j_dmax = -1;

        const int64_t beg = offsets[slot];
        const int64_t end = offsets[slot + 1];
        for(int64_t edge = beg; edge < end; ++edge)
        {
            const int j = neighbors[edge];
            if(j == i || P[j].Type != 0 || P[j].Mass <= 0.0 || CellP[j].Density <= 0.0) {continue;}
            Vec3<double> dp_vec = P[i].Pos - P[j].Pos;
            nearest_xyz(dp_vec);
            const double r2 = dp_vec.norm_sq();
            const double h_j = P[j].KernelRadius;
            if(!(r2 > 0.0) || (r2 >= h_i * h_i && r2 >= h_j * h_j)) {continue;}
            const double r = sqrt(r2);
            if(r > max_dist) {max_dist = r; j_dmax = j;}

            double dq[kNumGradFields];
            dq[0] = CellP[j].Density - rho_i;
            dq[1] = CellP[j].Pressure - p_i;
            dq[2] = CellP[j].VelPred[0] - vel_i[0];
            dq[3] = CellP[j].VelPred[1] - vel_i[1];
            dq[4] = CellP[j].VelPred[2] - vel_i[2];
#ifdef MAGNETIC
            const double inv_mj = 1.0 / P[j].Mass;
            const double fac_bj = CellP[j].Density * inv_mj;
            dq[5] = CellP[j].BPred[0] * fac_bj - q_i[5];
            dq[6] = CellP[j].BPred[1] * fac_bj - q_i[6];
            dq[7] = CellP[j].BPred[2] * fac_bj - q_i[7];
#ifdef DIVBCLEANING_DEDNER
            dq[8] = CellP[j].PhiPred * inv_mj - q_i[8];
#endif
#endif
            for(int v = 0; v < kNumGradFields; ++v)
            {
                if(dq[v] > vmax[v]) {vmax[v] = dq[v]; j_max[v] = j;}
                if(dq[v] < vmin[v]) {vmin[v] = dq[v]; j_min[v] = j;}
            }
            if(r < h_i)
            {
                double hinv, hinv3, hinv4, wk, dwk;
                kernel_hinv(h_i, &hinv, &hinv3, &hinv4);
                kernel_main(r * hinv, hinv3, hinv4, &wk, &dwk, 0);
                for(int d = 0; d < 3; ++d)
                {
                    const double w_dp = -wk * dp_vec[d];
                    for(int v = 0; v < kNumGradFields; ++v) {raw_sum[v][d] += w_dp * dq[v];}
                }
            }
        }

        const struct gradient_slope_limiter_settings lim =
            gradient_slope_limiter_settings_for_vals(h_i, cnum_i, max_dist);
        const bool dmax_is_h = (h_i >= max_dist);
        const bool hlim_is_h = (lim.h_lim == h_i) && (dmax_is_h || (lim.h_lim != lim.d_max));

#ifdef MAGNETIC
        const double v_tmp_b = m_i / rho_i;
        const double bp2_i = CellP[i].BPred[0]*CellP[i].BPred[0]
                           + CellP[i].BPred[1]*CellP[i].BPred[1]
                           + CellP[i].BPred[2]*CellP[i].BPred[2];
        const double tmp_d_sq = 1.0e-37 + 2.0 * p_i * v_tmp_b * v_tmp_b + bp2_i;
        const double tmp_d = sqrt(tmp_d_sq);
        const double divb_prev_i = p_divb_prev[i];
        const double q_divb = fabs(divb_prev_i) * h_i / tmp_d;
        const double alim2_raw = lim.a_limiter * (1.0 + q_divb * q_divb);
        const bool alim2_clamped = (alim2_raw > 0.5);
        const double alim2 = alim2_clamped ? 0.5 : alim2_raw;
        double alim2_b_tot = 0.0;
#endif

        double raw_bar[kNumGradFields][3] = {};
        double loc_nvt_b[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double loc_h_b = 0.0;
        double loc_m_b = 0.0;
        double d_max_b_tot = 0.0;
        double q_i_b[kNumGradFields];
        for(int v = 0; v < kNumGradFields; ++v) {q_i_b[v] = 0.0;}

        auto scatter_neighbor_q = [&](int j_idx, int v, double qb) {
            if(v == 0)      {Kokkos::atomic_add(&p_rho_b[j_idx], qb);}
            else if(v == 1) {Kokkos::atomic_add(&p_p_b[j_idx], qb);}
            else if(v < 5)  {Kokkos::atomic_add(&p_vp_b[3 * j_idx + (v - 2)], qb);}
#ifdef MAGNETIC
            else if(v < 8)
            {
                const int kb = v - 5;
                const double inv_mj = 1.0 / P[j_idx].Mass;
                const double rj = CellP[j_idx].Density;
                const double bp_jk = CellP[j_idx].BPred[kb];
                Kokkos::atomic_add(&p_bp_b[3 * j_idx + kb], qb * rj * inv_mj);
                Kokkos::atomic_add(&p_rho_b[j_idx], qb * bp_jk * inv_mj);
                Kokkos::atomic_add(&p_m_b[j_idx], -qb * (bp_jk * rj * inv_mj) * inv_mj);
            }
#ifdef DIVBCLEANING_DEDNER
            else /* v == 8: Phi */
            {
                const double inv_mj = 1.0 / P[j_idx].Mass;
                Kokkos::atomic_add(&p_phip_b[j_idx], qb * inv_mj);
                Kokkos::atomic_add(&p_m_b[j_idx], -qb * (CellP[j_idx].PhiPred * inv_mj) * inv_mj);
            }
#endif
#endif
        };

        for(int v = 0; v < kNumGradFields; ++v)
        {
            /* Un-limited gradient: g_unlim = NV_T * raw_sum */
            double g_unlim[3];
            for(int a = 0; a < 3; ++a)
            {
                g_unlim[a] = CellP[i].NV_T[a][0] * raw_sum[v][0]
                           + CellP[i].NV_T[a][1] * raw_sum[v][1]
                           + CellP[i].NV_T[a][2] * raw_sum[v][2];
            }
            const double shoot_tol = (v == 0) ? 0.0 : lim.stol;
            const int pos_pres = (v == 0 || v == 1) ? 1 : 0;
            const double d_max_arg = pos_pres ? lim.d_max : 0.0;
            const double val_cen_arg = pos_pres ? q_i[v] : 0.0;
#ifdef MAGNETIC
            const double alim_use = (v >= 5 && v < 8) ? alim2 : lim.a_limiter;
#else
            const double alim_use = lim.a_limiter;
#endif

            double g_unlim_b[3] = {0.0, 0.0, 0.0};
            double vmax_b = 0.0, vmin_b = 0.0, alim_b = 0.0, hlim_b = 0.0, dmax_b = 0.0, vcen_b = 0.0;
            gizmo_diff::local_slopelimiter_adjoint(
                g_unlim, vmax[v], vmin[v], alim_use, lim.h_lim,
                shoot_tol, pos_pres, d_max_arg, val_cen_arg,
                g_out_bar[v], g_unlim_b, vmax_b, vmin_b, alim_b, hlim_b, dmax_b, vcen_b);
#ifdef MAGNETIC
            if(v >= 5 && v < 8) {alim2_b_tot += alim_b;}
#else
            (void)alim_b;
#endif

            q_i_b[v] += vcen_b;
            if(hlim_is_h) {loc_h_b += hlim_b;}
            else          {d_max_b_tot += hlim_b;}
            if(pos_pres)  {d_max_b_tot += dmax_b;}

            /* Route vmax_b and vmin_b to winning neighbor j_max[v] / j_min[v] and -i */
            if(j_max[v] >= 0 && vmax_b != 0.0)
            {
                q_i_b[v] -= vmax_b;
                scatter_neighbor_q(j_max[v], v, vmax_b);
            }
            if(j_min[v] >= 0 && vmin_b != 0.0)
            {
                q_i_b[v] -= vmin_b;
                scatter_neighbor_q(j_min[v], v, vmin_b);
            }

            /* Backprop g_unlim = NV_T * raw_sum */
            for(int a = 0; a < 3; ++a)
            {
                for(int b = 0; b < 3; ++b)
                {
                    raw_bar[v][b] += CellP[i].NV_T[a][b] * g_unlim_b[a];
                    const int r_idx = (a <= b) ? a : b;
                    const int c_idx = (a <= b) ? b : a;
                    const int flat = (r_idx == 0) ? c_idx : ((r_idx == 1) ? (2 + c_idx) : 5);
                    loc_nvt_b[flat] += g_unlim_b[a] * raw_sum[v][b];
                }
            }
        }

#ifdef MAGNETIC
        /* Backprop alim2 = min(0.5, a_limiter * (1 + q_divb^2)) */
        if(!alim2_clamped && alim2_b_tot != 0.0 && divb_prev_i != 0.0)
        {
            const double q_b = alim2_b_tot * lim.a_limiter * 2.0 * q_divb;
            const double sgn_d = (divb_prev_i >= 0.0) ? 1.0 : -1.0;
            p_divb_prev_b[i] += q_b * sgn_d * h_i / tmp_d;
            loc_h_b          += q_b * fabs(divb_prev_i) / tmp_d;
            const double td_sq_b = -0.5 * q_b * q_divb / tmp_d_sq;
            q_i_b[1] += td_sq_b * 2.0 * v_tmp_b * v_tmp_b;
            loc_m_b  += td_sq_b * 4.0 * p_i * v_tmp_b / rho_i;
            q_i_b[0] -= td_sq_b * 4.0 * p_i * v_tmp_b * v_tmp_b / rho_i;
            for(int kb = 0; kb < 3; ++kb) {Kokkos::atomic_add(&p_bp_b[3 * i + kb], td_sq_b * 2.0 * CellP[i].BPred[kb]);}
        }
#endif

        /* Route d_max_b_tot to h_i or winning farthest neighbor j_dmax */
        if(d_max_b_tot != 0.0)
        {
            if(dmax_is_h || j_dmax < 0)
            {
                loc_h_b += d_max_b_tot;
            }
            else
            {
                Vec3<double> dp_m = P[i].Pos - P[j_dmax].Pos;
                nearest_xyz(dp_m);
                const double rm = sqrt(dp_m.norm_sq());
                if(rm > 0.0)
                {
                    for(int d = 0; d < 3; ++d)
                    {
                        const double g_pos = d_max_b_tot * dp_m[d] / rm;
                        Kokkos::atomic_add(&p_pos_b[3 * i + d], g_pos);
                        Kokkos::atomic_add(&p_pos_b[3 * j_dmax + d], -g_pos);
                    }
                }
            }
        }

        /* Backprop raw_sum[v][d] = sum_{j: r<h_i} (-wk * dp[d]) * (q_j[v] - q_i[v]) */
        double loc_pos_b[3] = {0.0, 0.0, 0.0};
        for(int64_t edge = beg; edge < end; ++edge)
        {
            const int j = neighbors[edge];
            if(j == i || P[j].Type != 0 || P[j].Mass <= 0.0 || CellP[j].Density <= 0.0) {continue;}
            Vec3<double> dp_vec = P[i].Pos - P[j].Pos;
            nearest_xyz(dp_vec);
            const double r2 = dp_vec.norm_sq();
            if(!(r2 > 0.0) || !(r2 < h_i * h_i)) {continue;}
            const double r = sqrt(r2);
            const double rinv = 1.0 / r;
            double wk = 0.0, dwk = 0.0, dwk_dh = 0.0, d2wk = 0.0, d2wk_dh = 0.0;
            gizmo_diff::kernel_derivs_with_d2w(r, h_i, wk, dwk, dwk_dh, d2wk, d2wk_dh);

            double dq[kNumGradFields];
            dq[0] = CellP[j].Density - rho_i;
            dq[1] = CellP[j].Pressure - p_i;
            dq[2] = CellP[j].VelPred[0] - vel_i[0];
            dq[3] = CellP[j].VelPred[1] - vel_i[1];
            dq[4] = CellP[j].VelPred[2] - vel_i[2];
#ifdef MAGNETIC
            const double inv_mj = 1.0 / P[j].Mass;
            const double fac_bj = CellP[j].Density * inv_mj;
            dq[5] = CellP[j].BPred[0] * fac_bj - q_i[5];
            dq[6] = CellP[j].BPred[1] * fac_bj - q_i[6];
            dq[7] = CellP[j].BPred[2] * fac_bj - q_i[7];
#ifdef DIVBCLEANING_DEDNER
            dq[8] = CellP[j].PhiPred * inv_mj - q_i[8];
#endif
#endif

            double wk_b = 0.0;
            double dp_b[3] = {0.0, 0.0, 0.0};
            for(int v = 0; v < kNumGradFields; ++v)
            {
                const double rdot = raw_bar[v][0] * dp_vec[0] + raw_bar[v][1] * dp_vec[1] + raw_bar[v][2] * dp_vec[2];
                wk_b -= rdot * dq[v];
                const double dq_b = -wk * rdot;
                q_i_b[v] -= dq_b;
                if(dq_b != 0.0) {scatter_neighbor_q(j, v, dq_b);}
                for(int d = 0; d < 3; ++d) {dp_b[d] -= wk * dq[v] * raw_bar[v][d];}
            }
            loc_h_b += wk_b * dwk_dh;
            const double rad_fac = wk_b * dwk * rinv;
            for(int d = 0; d < 3; ++d)
            {
                const double tot_d = dp_b[d] + rad_fac * dp_vec[d];
                loc_pos_b[d] += tot_d;
                Kokkos::atomic_add(&p_pos_b[3 * j + d], -tot_d);
            }
        }

        for(int d = 0; d < 3; ++d)
        {
            Kokkos::atomic_add(&p_pos_b[3 * i + d], loc_pos_b[d]);
            Kokkos::atomic_add(&p_vp_b[3 * i + d], q_i_b[2 + d]);
        }
#ifdef MAGNETIC
        for(int kb = 0; kb < 3; ++kb)
        {
            if(q_i_b[5 + kb] != 0.0)
            {
                Kokkos::atomic_add(&p_bp_b[3 * i + kb], q_i_b[5 + kb] * rho_i * inv_m_i);
                q_i_b[0] += q_i_b[5 + kb] * CellP[i].BPred[kb] * inv_m_i;
                loc_m_b  -= q_i_b[5 + kb] * q_i[5 + kb] * inv_m_i;
            }
        }
#ifdef DIVBCLEANING_DEDNER
        if(q_i_b[8] != 0.0)
        {
            Kokkos::atomic_add(&p_phip_b[i], q_i_b[8] * inv_m_i);
            loc_m_b -= q_i_b[8] * q_i[8] * inv_m_i;
        }
#endif
#endif
        for(int k = 0; k < 6; ++k) {Kokkos::atomic_add(&p_nvt_b[6 * i + k], loc_nvt_b[k]);}
        Kokkos::atomic_add(&p_rho_b[i], q_i_b[0]);
        Kokkos::atomic_add(&p_p_b[i], q_i_b[1]);
        Kokkos::atomic_add(&p_h_b[i], loc_h_b);
        if(loc_m_b != 0.0) {Kokkos::atomic_add(&p_m_b[i], loc_m_b);}
    });
    Kokkos::fence();

    /* Reverse-comm ghost Density, Pressure, KernelRadius, NV_T, DrkernNgbFactor (+ BPred, PhiPred) bars */
    ghost_reverse_add_buffer(rho_bar.data(), 1);
    ghost_reverse_add_buffer(p_bar.data(), 1);
    ghost_reverse_add_buffer(h_bar.data(), 1);
    ghost_reverse_add_buffer(drk_bar.data(), 1);
    ghost_reverse_add_buffer(nvt_bar.data(), 6);
#ifdef MAGNETIC
    ghost_reverse_add_buffer(bpred_bar.data(), 3);
#ifdef DIVBCLEANING_DEDNER
    ghost_reverse_add_buffer(phipred_bar.data(), 1);
#endif
    /* At t=t0 (init.cc:1262): CellP[i].B = CellP[i].BPred = (B_ic * gauss2gizmo) * (Mass_0 / Density_0).
     * Fold total b_bar (= bpred_bar_out + bpred_bar) through (Mass_0 / Density_0) BEFORE diff_density_adj
     * so d(Density_0)/d(Pos_0, Mass_0) propagates cleanly! */
    if(apply_init_b_conversion)
    {
        const double gauss2gizmo = All.UnitMagneticField_in_gauss / UNIT_B_IN_GAUSS;
        for(int i = 0; i < n_local; ++i)
        {
            if(P[i].Type != 0 || P[i].Mass <= 0.0 || CellP[i].Density <= 0.0) {continue;}
            const double inv_m = 1.0 / P[i].Mass;
            const double inv_r = 1.0 / CellP[i].Density;
            double b_dot = 0.0;
            for(int d = 0; d < 3; ++d)
            {
                const double b_vb_bar = bpred_bar_out[3 * i + d] + bpred_bar[3 * i + d];
                b_dot += b_vb_bar * CellP[i].BPred[d];
                bpred_bar_out[3 * i + d] = b_vb_bar * (P[i].Mass * inv_r) * gauss2gizmo;
                bpred_bar[3 * i + d] = 0.0;
            }
            mass_bar[i] += b_dot * inv_m;
            rho_bar[i]  -= b_dot * inv_r;
        }
    }
#endif

    /* EOS adjoint: Pressure_i = (gamma - 1) * Density_i * InternalEnergyPred_i */
    const double gm1 = gamma - 1.0;
    Kokkos::parallel_for("diff_eos_adj", DiffHostRange(0, n_act), [=](int slot) {
        const int i = act_idx[slot];
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {return;}
        const double pb = p_p_b[i];
        p_rho_b[i] += pb * gm1 * CellP[i].InternalEnergyPred;
        p_up_b[i]  += pb * gm1 * CellP[i].Density;
    });
    Kokkos::fence();

    /* ---- Pass 5: Adjoint of density() over live corridor_csr ----
     * Covers:
     *   (a) MFV ParticleVel smoothing (HYDRO_FIX_MESH_MOTION == 5)
     *   (b) Density_i = Mass_i * sum_{j: r < h_i} W(r_ij, h_i)
     *   (c) NV_T_i = E_i^{-1}, E_i = sum_{j: 0 < r < h_i} W(r_ij, h_i) dp dp^T
     *   (d) DrkernNgbFactor_i = 1 / (1 + (h_i / (d * N_sum)) * sum dW/dh)
     *   (e) Implicit Function Theorem (IFT) adjoint of KernelRadius h_i */
    Kokkos::parallel_for("diff_density_adj", DiffHostRange(0, n_act), [=](int slot) {
        const int i = act_idx[slot];
        if(P[i].Type != 0 || P[i].Mass <= 0.0 || CellP[i].Density <= 0.0) {return;}

        const double h_i = P[i].KernelRadius;
        const double m_i = P[i].Mass;
        double hinv_i = 0.0, hinv3_i = 0.0, hinv4_i = 0.0;
        kernel_hinv(h_i, &hinv_i, &hinv3_i, &hinv4_i);
        double w0_i = 0.0, dw0_i = 0.0;
        kernel_main(0.0, hinv3_i, hinv4_i, &w0_i, &dw0_i, 0);

        double local_rho_b = p_rho_b[i];
        double local_h_b = p_h_b[i];
        double local_m_b = 0.0;
        double local_pos_b[3] = {0.0, 0.0, 0.0};

        const int64_t beg = offsets[slot];
        const int64_t end = offsets[slot + 1];

#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION == 5)
        /* ParticleVel_i = (1 - eps) * VelPred_i + eps * (sum_j m_j W_ij VelPred_j) / (sum_j m_j W_ij) */
        const double eps_pvel = 0.3;
        const double pv_b[3] = {p_pvel_b[3 * i + 0], p_pvel_b[3 * i + 1], p_pvel_b[3 * i + 2]};
        if(pv_b[0] != 0.0 || pv_b[1] != 0.0 || pv_b[2] != 0.0)
        {
            double rho_sph = m_i * w0_i;
            double num_pv[3] = {m_i * w0_i * CellP[i].VelPred[0],
                                m_i * w0_i * CellP[i].VelPred[1],
                                m_i * w0_i * CellP[i].VelPred[2]};
            for(int64_t edge = beg; edge < end; ++edge)
            {
                const int j = neighbors[edge];
                if(j == i || P[j].Type != 0 || P[j].Mass <= 0.0) {continue;}
                Vec3<double> dp_vec = P[i].Pos - P[j].Pos;
                nearest_xyz(dp_vec);
                const double r2 = dp_vec.norm_sq();
                if(!(r2 > 0.0) || !(r2 < h_i * h_i)) {continue;}
                const double r = sqrt(r2);
                double wk, dwk;
                kernel_main(r * hinv_i, hinv3_i, hinv4_i, &wk, &dwk, 0);
                const double mw = P[j].Mass * wk;
                rho_sph += mw;
                for(int d = 0; d < 3; ++d) {num_pv[d] += mw * CellP[j].VelPred[d];}
            }
            const double inv_rs = 1.0 / rho_sph;
            const double vbar_s[3] = {num_pv[0] * inv_rs, num_pv[1] * inv_rs, num_pv[2] * inv_rs};
            for(int d = 0; d < 3; ++d) {Kokkos::atomic_add(&p_vp_b[3 * i + d], (1.0 - eps_pvel) * pv_b[d]);}
            const double c_self = eps_pvel * inv_rs;
            double dot_self = 0.0;
            for(int d = 0; d < 3; ++d)
            {
                const double dv = CellP[i].VelPred[d] - vbar_s[d];
                dot_self += pv_b[d] * dv;
                Kokkos::atomic_add(&p_vp_b[3 * i + d], c_self * m_i * w0_i * pv_b[d]);
            }
            local_m_b += c_self * w0_i * dot_self;
            local_h_b += c_self * m_i * (-NUMDIMS * hinv_i * w0_i) * dot_self;

            for(int64_t edge = beg; edge < end; ++edge)
            {
                const int j = neighbors[edge];
                if(j == i || P[j].Type != 0 || P[j].Mass <= 0.0) {continue;}
                Vec3<double> dp_vec = P[i].Pos - P[j].Pos;
                nearest_xyz(dp_vec);
                const double r2 = dp_vec.norm_sq();
                if(!(r2 > 0.0) || !(r2 < h_i * h_i)) {continue;}
                const double r = sqrt(r2);
                double wk = 0.0, dwk = 0.0, dwk_dh = 0.0, d2wk = 0.0, d2wk_dh = 0.0;
                gizmo_diff::kernel_derivs_with_d2w(r, h_i, wk, dwk, dwk_dh, d2wk, d2wk_dh);
                double dot_j = 0.0;
                for(int d = 0; d < 3; ++d)
                {
                    dot_j += pv_b[d] * (CellP[j].VelPred[d] - vbar_s[d]);
                    Kokkos::atomic_add(&p_vp_b[3 * j + d], c_self * P[j].Mass * wk * pv_b[d]);
                }
                const double mj_b = c_self * wk * dot_j;
                const double wk_b = c_self * P[j].Mass * dot_j;
                Kokkos::atomic_add(&p_m_b[j], mj_b);
                local_h_b += wk_b * dwk_dh;
                const double rf = wk_b * dwk / r;
                for(int d = 0; d < 3; ++d)
                {
                    local_pos_b[d] += rf * dp_vec[d];
                    Kokkos::atomic_add(&p_pos_b[3 * j + d], -rf * dp_vec[d]);
                }
            }
        }
#elif defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION == 7)
        for(int d = 0; d < 3; ++d) {Kokkos::atomic_add(&p_vp_b[3 * i + d], p_pvel_b[3 * i + d]);}
#endif

        /* Build symmetric matrix bar E_bar = -NV_T * NV_T_bar * NV_T */
        double nvt_b_full[3][3] = {};
        const double *nb6 = &p_nvt_b[6 * i];
        nvt_b_full[0][0] = nb6[0];
        nvt_b_full[0][1] = nvt_b_full[1][0] = 0.5 * nb6[1];
        nvt_b_full[0][2] = nvt_b_full[2][0] = 0.5 * nb6[2];
        nvt_b_full[1][1] = nb6[3];
        nvt_b_full[1][2] = nvt_b_full[2][1] = 0.5 * nb6[4];
        nvt_b_full[2][2] = nb6[5];

        double e_bar[3][3] = {};
        double tmp_m[3][3] = {};
        for(int a = 0; a < NUMDIMS; ++a)
            for(int b = 0; b < NUMDIMS; ++b)
                for(int c = 0; c < NUMDIMS; ++c)
                    tmp_m[a][b] += CellP[i].NV_T[a][c] * nvt_b_full[c][b];
        for(int a = 0; a < NUMDIMS; ++a)
            for(int b = 0; b < NUMDIMS; ++b)
                for(int c = 0; c < NUMDIMS; ++c)
                    e_bar[a][b] -= tmp_m[a][c] * CellP[i].NV_T[c][b];

        /* Precompute sum_w = sum_j W_ij and sum_dwh = sum_j dW/dh_ij for Density & DrkernNgbFactor */
        double sum_w = w0_i;
        double sum_dwh = -NUMDIMS * hinv_i * w0_i;
        double ift_den = 0.0; /* sum_{j: 0<r<h_i} u_ij * dwk_ij */
        for(int64_t edge = beg; edge < end; ++edge)
        {
            const int j = neighbors[edge];
            if(j == i || P[j].Type != 0 || P[j].Mass <= 0.0) {continue;}
            Vec3<double> dp_vec = P[i].Pos - P[j].Pos;
            nearest_xyz(dp_vec);
            const double r2 = dp_vec.norm_sq();
            if(!(r2 > 0.0) || !(r2 < h_i * h_i)) {continue;}
            const double r = sqrt(r2);
            const double u = r * hinv_i;
            double wk, dwk;
            kernel_main(u, hinv3_i, hinv4_i, &wk, &dwk, 0);
            sum_w   += wk;
            sum_dwh += -(NUMDIMS * hinv_i * wk + u * dwk);
            ift_den += u * dwk;
        }

        /* (b) Density_i = m_i * sum_w */
        local_m_b += local_rho_b * sum_w;
        double sum_w_b = local_rho_b * m_i;
        double sum_dwh_b = 0.0;

        /* (d) DrkernNgbFactor_i = 1 / (1 + omega), omega = h_i * sum_dwh / (NUMDIMS * sum_w) */
        const double drkb = p_drk_b[i];
        if(drkb != 0.0 && sum_w > 0.0)
        {
            const double omega = h_i * sum_dwh / (NUMDIMS * sum_w);
            if(omega > -0.9)
            {
                const double drk = 1.0 / (1.0 + omega);
                const double omega_b = -drkb * drk * drk;
                local_h_b += omega_b * sum_dwh / (NUMDIMS * sum_w);
                sum_dwh_b += omega_b * h_i / (NUMDIMS * sum_w);
                sum_w_b   -= omega_b * omega / sum_w;
            }
        }

        /* Self term (r = 0) of sum_w and sum_dwh:
         * d(w0)/dh = -d/h * w0,  d(dwh0)/dh = d(d+1)/h^2 * w0 */
        local_h_b += sum_w_b * (-NUMDIMS * hinv_i * w0_i)
                   + sum_dwh_b * (NUMDIMS * (NUMDIMS + 1) * hinv_i * hinv_i * w0_i);

        /* Neighbor terms of sum_w, sum_dwh, and E_i = sum_j wk * dp * dp^T */
        for(int64_t edge = beg; edge < end; ++edge)
        {
            const int j = neighbors[edge];
            if(j == i || P[j].Type != 0 || P[j].Mass <= 0.0) {continue;}
            Vec3<double> dp_vec = P[i].Pos - P[j].Pos;
            nearest_xyz(dp_vec);
            const double r2 = dp_vec.norm_sq();
            if(!(r2 > 0.0) || !(r2 < h_i * h_i)) {continue;}
            const double r = sqrt(r2);
            const double rinv = 1.0 / r;
            const double u = r * hinv_i;
            double wk = 0.0, dwk = 0.0, dwk_dh = 0.0, d2wk = 0.0, d2wk_dh = 0.0;
            gizmo_diff::kernel_derivs_with_d2w(r, h_i, wk, dwk, dwk_dh, d2wk, d2wk_dh);

            double dp_b[3] = {0.0, 0.0, 0.0};
            double quad_eb = 0.0;
            for(int a = 0; a < NUMDIMS; ++a)
            {
                for(int b = 0; b < NUMDIMS; ++b)
                {
                    quad_eb += e_bar[a][b] * dp_vec[a] * dp_vec[b];
                    dp_b[a] += wk * (e_bar[a][b] + e_bar[b][a]) * dp_vec[b];
                }
            }
            const double wk_b = sum_w_b + quad_eb;
            /* d(dwh)/dr = -(d/h * dwk + (1/h)*dwk + u*d2wk) = -((d+1)*hinv*dwk + u*d2wk) = d2wk_drdh!
             * d(dwh)/dh = d/dh [ -(d/h*wk + (r/h)*dwk) ]
             *           = (d/h^2)*wk - (d/h)*dwk_dh + (r/h^2)*dwk - u*d2wk_drdh */
            const double d_dwh_dr = d2wk_dh;
            const double d_dwh_dh = NUMDIMS * hinv_i * hinv_i * wk - NUMDIMS * hinv_i * dwk_dh
                                  + u * hinv_i * dwk - u * d2wk_dh;

            local_h_b += wk_b * dwk_dh + sum_dwh_b * d_dwh_dh;
            const double r_b = wk_b * dwk + sum_dwh_b * d_dwh_dr;
            for(int d = 0; d < 3; ++d)
            {
                const double tot_d = dp_b[d] + r_b * dp_vec[d] * rinv;
                local_pos_b[d] += tot_d;
                Kokkos::atomic_add(&p_pos_b[3 * j + d], -tot_d);
            }
        }

        /* (e) Implicit Function Theorem (IFT) adjoint for KernelRadius h_i:
         *     h_i^d * sum_j W(r_ij, h_i) = const  =>  dh_i = (sum_j dwk_ij dr_ij) / (sum_j u_ij dwk_ij) */
        if(local_h_b != 0.0 && ift_den != 0.0 &&
           h_i > 1.001 * min_kern_rad && h_i < 0.999 * max_kern_rad)
        {
            const double scale = local_h_b / ift_den;
            for(int64_t edge = beg; edge < end; ++edge)
            {
                const int j = neighbors[edge];
                if(j == i || P[j].Type != 0 || P[j].Mass <= 0.0) {continue;}
                Vec3<double> dp_vec = P[i].Pos - P[j].Pos;
                nearest_xyz(dp_vec);
                const double r2 = dp_vec.norm_sq();
                if(!(r2 > 0.0) || !(r2 < h_i * h_i)) {continue;}
                const double r = sqrt(r2);
                double wk, dwk;
                kernel_main(r * hinv_i, hinv3_i, hinv4_i, &wk, &dwk, 0);
                const double fac = scale * dwk / r;
                for(int d = 0; d < 3; ++d)
                {
                    local_pos_b[d] += fac * dp_vec[d];
                    Kokkos::atomic_add(&p_pos_b[3 * j + d], -fac * dp_vec[d]);
                }
            }
        }

        for(int d = 0; d < 3; ++d) {Kokkos::atomic_add(&p_pos_b[3 * i + d], local_pos_b[d]);}
        Kokkos::atomic_add(&p_m_b[i], local_m_b);
    });
    Kokkos::fence();

    /* Final reverse-comm of all ghost primary-variable bars back to home ranks */
    ghost_reverse_add_buffer(pos_bar.data(), 3);
    ghost_reverse_add_buffer(vpred_bar.data(), 3);
    ghost_reverse_add_buffer(upred_bar.data(), 1);
    ghost_reverse_add_buffer(mass_bar.data(), 1);

    for(int i = 0; i < n_local; ++i)
    {
        for(int d = 0; d < 3; ++d)
        {
            pos_bar_out[3 * i + d]   += pos_bar[3 * i + d];
            vpred_bar_out[3 * i + d] += vpred_bar[3 * i + d];
        }
        upred_bar_out[i] += upred_bar[i];
        mass_bar_out[i]  += mass_bar[i];
#ifdef MAGNETIC
        if(!apply_init_b_conversion)
        {
            for(int d = 0; d < 3; ++d) {bpred_bar_out[3 * i + d] += bpred_bar[3 * i + d];}
        }
#ifdef DIVBCLEANING_DEDNER
        phipred_bar_out[i] += phipred_bar[i];
#endif
#endif
    }
}

/* Execute the full reverse step n while P[], CellP[], and corridor_csr are live right after
 * hydro_final_operations_and_cleanup() and right before do_second_halfstep_kick(). */
static void execute_full_step_adjoint(const nlr_external_csr *csr)
{
    const int n_local = ghost_get_num_local();
    const double dt = DiffCurrentReplayDt;
    const double tau = 0.5 * dt;

    /* Align DiffAdjointState (post-step n+1 layout) to current P[] layout by invariant ID */
    remap_adjoints_to_current_particles(DiffAdjointState);

    /* ---- Pass 1: Closing half-kick adjoint (reverse of do_the_kick_impl, mode = 1) ---- */
    std::vector<double> acc_n1_b(3 * n_local, 0.0);
    std::vector<double> du_n1_b(n_local, 0.0);
    std::vector<double> vel_mid_b(3 * n_local, 0.0);
    std::vector<double> u_mid_b(n_local, 0.0);
    std::vector<double> pos_drifted_b(3 * n_local, 0.0);
    std::vector<double> vpred_b(3 * n_local, 0.0);
    std::vector<double> upred_b(n_local, 0.0);
    std::vector<double> mass_drifted_b(n_local, 0.0);
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    std::vector<double> dmass_rate_n1_b(n_local, 0.0);
    std::vector<double> d_dmass_n1_b(n_local, 0.0);
    std::vector<double> pvel_n1_b(3 * n_local, 0.0);
    std::vector<double> mass_true_mid_b(n_local, 0.0);
#endif
#ifdef MAGNETIC
    std::vector<double> dt_b_n1_b(3 * n_local, 0.0);
    std::vector<double> div_b_n1_b(n_local, 0.0);
    std::vector<double> max_sigvel_n1_b(n_local, 0.0);
    std::vector<double> rho_ext_b(n_local, 0.0);
    std::vector<double> h_ext_b(n_local, 0.0);
    std::vector<double> b_mid_b(3 * n_local, 0.0);
    std::vector<double> bpred_b(3 * n_local, 0.0);
    std::vector<double> div_b_prev_b(n_local, 0.0);
#ifdef DIVBCLEANING_DEDNER
    std::vector<double> dt_phi_n1_b(n_local, 0.0);
    std::vector<double> phi_mid_b(n_local, 0.0);
    std::vector<double> phipred_b(n_local, 0.0);
    double fws_bar_loc = 0.0;
#endif
#endif

    for(int i = 0; i < n_local; ++i)
    {
        const DiffAdjointParticle &a = DiffAdjointState[i];
        for(int d = 0; d < 3; ++d) {pos_drifted_b[3 * i + d] = a.pos_bar[d];}

#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        /* Closing kick (mode=1, regular_closing_kick=true) in kick_functions.h:270-480:
         *   dMass_k = clamp(tau * DtMass, same-sign & <= |dMass|), >= -0.99 * MassTrue_mid
         *   mass_new = MassTrue_mid + dMass_k,  dMass_after = dMass - dMass_k
         *   Vel_new = Vel_mid + (mass_pred / mass_new) * HydroAccel * tau
         *   ParticleVel_new = Vel_new + (ParticleVel_dens - VelPred) [mode 5] or Vel_new [mode 7] */
        const double m_old = CellP[i].MassTrue;
        const double m_pred = P[i].Mass;
        const double dm_raw = tau * CellP[i].DtMass;
        const double dm_tot = CellP[i].dMass;
        double dm_k = dm_raw;
        int dm_branch = 0; /* 0=tau*DtMass, 1=0, 2=dMass, 3=-0.99*m_old */
        if(dm_tot == 0.0) {dm_k = 0.0; dm_branch = 1;}
        else
        {
            if(dm_k * dm_tot < 0.0) {dm_k = 0.0; dm_branch = 1;}
            else if(fabs(dm_k) > fabs(dm_tot)) {dm_k = dm_tot; dm_branch = 2;}
            if(dm_k < -0.99 * m_old) {dm_k = -0.99 * m_old; dm_branch = 3;}
        }
        const double m_new = m_old + dm_k;

        double vb[3] = {a.vel_bar[0], a.vel_bar[1], a.vel_bar[2]};
#if (HYDRO_FIX_MESH_MOTION == 5)
        for(int d = 0; d < 3; ++d)
        {
            vb[d] += a.pvel_bar[d];
            pvel_n1_b[3 * i + d] += a.pvel_bar[d];
            vpred_b[3 * i + d]   -= a.pvel_bar[d];
        }
#elif (HYDRO_FIX_MESH_MOTION == 7)
        for(int d = 0; d < 3; ++d) {vb[d] += a.pvel_bar[d];}
#endif
        const double ratio = m_pred / m_new;
        double m_new_b = a.mass_true_bar + a.mass_bar; /* kick_functions.h:629 sets P[i].Mass = CellP[i].MassTrue = m_new */
        for(int d = 0; d < 3; ++d)
        {
            vel_mid_b[3 * i + d] = vb[d];
            acc_n1_b[3 * i + d]  = a.acc_bar[d] + vb[d] * ratio * tau;
            const double dv_d = CellP[i].HydroAccel[d] * tau;
            mass_drifted_b[i] += vb[d] * dv_d / m_new;
            m_new_b           -= vb[d] * dv_d * ratio / m_new;
        }

        double dm_k_b = m_new_b - a.d_dmass_bar;
        mass_true_mid_b[i] = m_new_b;
        d_dmass_n1_b[i] = a.d_dmass_bar;
        dmass_rate_n1_b[i] = a.dmass_rate_bar;
        if(dm_branch == 0)      {dmass_rate_n1_b[i] += tau * dm_k_b;}
        else if(dm_branch == 2) {d_dmass_n1_b[i]    += dm_k_b;}
        else if(dm_branch == 3) {mass_true_mid_b[i] -= 0.99 * dm_k_b;}
#else
        for(int d = 0; d < 3; ++d)
        {
            vel_mid_b[3 * i + d] = a.vel_bar[d];
            acc_n1_b[3 * i + d]  = a.acc_bar[d] + tau * a.vel_bar[d];
        }
        mass_drifted_b[i] = a.mass_bar;
#endif

        /* Closing internal energy kick: u_new = u_mid + tau * DtInternalEnergy (away from floor) */
        const double u_cand = CellP[i].InternalEnergy + tau * CellP[i].DtInternalEnergy;
        if(u_cand > 0.5 * CellP[i].InternalEnergy && u_cand >= All.MinEgySpec)
        {
            u_mid_b[i] = a.u_bar;
            du_n1_b[i] = a.du_bar + tau * a.u_bar;
        }
        else if(u_cand < All.MinEgySpec)
        {
            u_mid_b[i] = 0.0;
            du_n1_b[i] = a.du_bar;
        }
        else
        {
            /* positivity catch: u_new = 0.5 * u_mid */
            u_mid_b[i] = 0.5 * a.u_bar;
            du_n1_b[i] = a.du_bar;
        }

#ifdef MAGNETIC
        /* Closing B kick: B_new = B_mid + tau * DtB; BPred = B_new (kick_functions.h:53,157) */
        for(int d = 0; d < 3; ++d)
        {
            b_mid_b[3 * i + d]   = a.b_bar[d];
            dt_b_n1_b[3 * i + d] = a.dt_b_bar[d] + tau * a.b_bar[d];
        }
        div_b_n1_b[i]      = a.div_b_bar;
        max_sigvel_n1_b[i] = a.max_sigvel_bar;
        rho_ext_b[i]       = a.rho_ext_bar;
        h_ext_b[i]         = a.h_ext_bar;

#ifdef DIVBCLEANING_DEDNER
        /* Closing Phi kick + Dedner damping (kick_functions.h:55-100):
         *   if(phi_phys_abs > 0 && vb_phy_abs > 0) Phi1 = Phi_mid + tau * DtPhi (away from 10*vb limit)
         *   Phi_new = Phi1 * exp(-tau * t_damp) */
        dt_phi_n1_b[i] = a.dt_phi_bar;
        double phi_after_add = CellP[i].Phi;
        const DiffPhiDampedKick damped = diff_phi_damped_kick(CellP[i].Phi, CellP[i].DtPhi, tau);
        int phi_k_branch = 0; /* 0=skip, 1=linear add, 2=exp damp, 3=zero */
        if(CellP[i].Density > 0.0)
        {
            const double cs_p = CellP[i].effective_soundspeed();
            const double b_p = sqrt(CellP[i].Bfield().norm_sq());
            const double vsig1 = sqrt(cs_p * cs_p + b_p * b_p / CellP[i].Density);
            const double vsig2 = 0.5 * fabs(CellP[i].MaxSignalVel);
            const double vsig_max = DMAX(DMAX(vsig1, vsig2), All.FastestWaveSpeed);
            const double phi_abs = fabs(CellP[i].PhiPred / P[i].Mass);
            const double vb_abs = vsig_max * b_p;
            if(!isnan(CellP[i].DtPhi) && phi_abs > 0.0 && vb_abs > 0.0)
            {
                if(phi_abs > 10000.0 * vb_abs) {phi_after_add = 0.0; phi_k_branch = 3;}
                else if(phi_abs > 10.0 * vb_abs) {phi_after_add = damped.phi1; phi_k_branch = 2;}
                else {phi_after_add = CellP[i].Phi + tau * CellP[i].DtPhi; phi_k_branch = 1;}
            }
        }
        else {phi_after_add = 0.0; phi_k_branch = 3;}

        const double t_damp = Get_Gas_PhiField_DampingTimeInv_P(i, P, CellP);
        double phi1_b = a.phi_bar;
        if(t_damp > 0.0 && !isnan(t_damp) && tau > 0.0)
        {
            const double ef = exp(-tau * t_damp);
            phi1_b = a.phi_bar * ef;
            const double td_b = -a.phi_bar * phi_after_add * ef * tau;
            /* Under SELFGRAVITY_OFF: t_damp = DivBcleanParabolicSigma * FastestWaveSpeed / Get_Particle_Size */
            if(All.FastestWaveSpeed > 0.0) {fws_bar_loc += td_b * t_damp / All.FastestWaveSpeed;}
            if(P[i].KernelRadius > 0.0)    {h_ext_b[i]  -= td_b * t_damp / P[i].KernelRadius;}
        }
        if(phi_k_branch == 1)
        {
            phi_mid_b[i]   += phi1_b;
            dt_phi_n1_b[i] += tau * phi1_b;
        }
        else if(phi_k_branch == 2)
        {
            phi_mid_b[i] += damped.d_phi0 * phi1_b;
            if(damped.clamped) {dt_phi_n1_b[i] = 0.0;} else {dt_phi_n1_b[i] += damped.d_dtphi * phi1_b;}
        }
        else if(phi_k_branch == 0)
        {
            phi_mid_b[i] += phi1_b;
        }
        else {dt_phi_n1_b[i] = 0.0;}
#endif
#endif
    }

    /* ---- Passes 2-5: Hydro corridor adjoint on live P[], CellP[], corridor_csr ---- */
    DiffCorridorAdjointArgs corr_args;
    corr_args.acc_bar_in    = &acc_n1_b;
    corr_args.du_bar_in     = &du_n1_b;
    corr_args.pos_bar_out   = &pos_drifted_b;
    corr_args.vpred_bar_out = &vpred_b;
    corr_args.upred_bar_out = &upred_b;
    corr_args.mass_bar_out  = &mass_drifted_b;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    corr_args.dmass_rate_bar_in = &dmass_rate_n1_b;
    corr_args.d_dmass_bar_in    = &d_dmass_n1_b;
    corr_args.pvel_bar_in       = &pvel_n1_b;
#endif
#ifdef MAGNETIC
    corr_args.dt_b_bar_in             = &dt_b_n1_b;
    corr_args.div_b_next_bar_in       = &div_b_n1_b;
    corr_args.max_sigvel_bar_in       = &max_sigvel_n1_b;
    corr_args.rho_ext_bar_in          = &rho_ext_b;
    corr_args.h_ext_bar_in            = &h_ext_b;
    corr_args.bpred_bar_out           = &bpred_b;
    corr_args.div_b_prev_bar_out      = &div_b_prev_b;
    corr_args.apply_init_b_conversion = false;
#ifdef DIVBCLEANING_DEDNER
    corr_args.dt_phi_bar_in   = &dt_phi_n1_b;
    corr_args.phipred_bar_out = &phipred_b;
#endif
#endif
    execute_corridor_adjoint_kernels(csr, corr_args);

    /* Pack post-corridor / pre-drift adjoints keyed by current P[i].ID, then remap to pre-step layout
     * (in case domain_Decomposition moved particles between step n's drift and hydro_force!) */
    std::vector<DiffAdjointParticle> pre_drift_adj(n_local);
    for(int i = 0; i < n_local; ++i)
    {
        DiffAdjointParticle &t = pre_drift_adj[i];
        t.id = P[i].ID;
        for(int d = 0; d < 3; ++d)
        {
            t.pos_bar[d] = pos_drifted_b[3 * i + d];
            t.vel_bar[d] = vel_mid_b[3 * i + d];
            t.acc_bar[d] = vpred_b[3 * i + d]; /* temporarily carry vpred_b in acc_bar */
        }
        t.mass_bar = mass_drifted_b[i];
        t.u_bar = u_mid_b[i];
        t.du_bar = upred_b[i]; /* temporarily carry upred_b in du_bar */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        t.mass_true_bar = mass_true_mid_b[i];
#endif
#ifdef MAGNETIC
        for(int d = 0; d < 3; ++d)
        {
            t.b_bar[d]    = b_mid_b[3 * i + d];
            t.dt_b_bar[d] = bpred_b[3 * i + d]; /* temporarily carry bpred_b in dt_b_bar */
        }
        t.div_b_bar = div_b_prev_b[i];
#ifdef DIVBCLEANING_DEDNER
        t.phi_bar    = phi_mid_b[i];
        t.dt_phi_bar = phipred_b[i]; /* temporarily carry phipred_b in dt_phi_bar */
#endif
#endif
    }

    /* Map back onto DiffPreStepSnapshot's particle ordering (possibly across MPI ranks!) */
    const int n_pre = static_cast<int>(DiffPreStepSnapshot.gas.size());
    std::vector<DiffAdjointParticle> mapped_pre(n_pre);
    if(NTask == 1)
    {
        std::unordered_map<MyIDType, size_t> id_to_cur;
        id_to_cur.reserve(pre_drift_adj.size() * 2 + 1);
        for(size_t k = 0; k < pre_drift_adj.size(); ++k) {id_to_cur[pre_drift_adj[k].id] = k;}
        for(int i = 0; i < n_pre; ++i)
        {
            auto it = id_to_cur.find(DiffPreStepSnapshot.gas[i].id);
            if(it != id_to_cur.end()) {mapped_pre[i] = pre_drift_adj[it->second];}
            else                      {mapped_pre[i].id = DiffPreStepSnapshot.gas[i].id;}
        }
    }
    else
    {
        const int nb = static_cast<int>(pre_drift_adj.size() * sizeof(DiffAdjointParticle));
        std::vector<int> rb(NTask, 0), dp(NTask, 0);
        MPI_Allgather(&nb, 1, MPI_INT, rb.data(), 1, MPI_INT, MPI_COMM_WORLD);
        int tb = 0;
        for(int r = 0; r < NTask; ++r) {dp[r] = tb; tb += rb[r];}
        const size_t nt = static_cast<size_t>(tb) / sizeof(DiffAdjointParticle);
        std::vector<DiffAdjointParticle> gall(nt);
        MPI_Allgatherv(pre_drift_adj.data(), nb, MPI_BYTE,
                       gall.data(), rb.data(), dp.data(), MPI_BYTE, MPI_COMM_WORLD);
        std::unordered_map<MyIDType, size_t> id_to_g;
        id_to_g.reserve(nt * 2 + 1);
        for(size_t k = 0; k < nt; ++k) {id_to_g[gall[k].id] = k;}
        for(int i = 0; i < n_pre; ++i)
        {
            auto it = id_to_g.find(DiffPreStepSnapshot.gas[i].id);
            if(it != id_to_g.end()) {mapped_pre[i] = gall[it->second];}
            else                    {mapped_pre[i].id = DiffPreStepSnapshot.gas[i].id;}
        }
    }

    /* ---- Pass 6: Drift + Opening half-kick adjoint (reverse of drift_particle_impl + mode=0 kick) ---- */
    std::vector<DiffAdjointParticle> next_adj(n_pre);
#ifdef DIVBCLEANING_DEDNER
    const double fws_step = All.FastestWaveSpeed; /* set at start of step n by find_timesteps() */
#endif
    for(int i = 0; i < n_pre; ++i)
    {
        const DiffGasRecord &r = DiffPreStepSnapshot.gas[i];
        const DiffAdjointParticle &m = mapped_pre[i];
        DiffAdjointParticle &out = next_adj[i];
        out.id = r.id;

        const double pos_b[3] = {m.pos_bar[0], m.pos_bar[1], m.pos_bar[2]};
        const double vpred_b_i[3] = {m.acc_bar[0], m.acc_bar[1], m.acc_bar[2]};
        const double upred_b_i = m.du_bar;
        double vmid_b[3] = {m.vel_bar[0], m.vel_bar[1], m.vel_bar[2]};
        double umid_b = m.u_bar;

        /* Drift:
         *   Pos_new = Pos_n + dt * Vel_mid  (MFM) or Pos_n + dt * ParticleVel_mid (MFV)
         *   VelPred_new = Vel_n + dt * HydroAccel_n
         *   InternalEnergyPred_new = u_n + dt * DtInternalEnergy_n
         *   [MFV: Mass_new = max(Mass_n + dt * DtMass_n, 0.5 * MassTrue_mid)] */
        for(int d = 0; d < 3; ++d) {out.pos_bar[d] = pos_b[d];}
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        double pvel_mid_b[3] = {dt * pos_b[0], dt * pos_b[1], dt * pos_b[2]};
        const double dm0_clamped = (r.dmass < -0.99 * r.mass_true);
        const double dm0 = dm0_clamped ? (-0.99 * r.mass_true) : r.dmass;
        const double m_mid = r.mass_true + dm0;
        const double m_drift_cand = r.mass + dt * r.dt_mass;
        double m_mid_b = m.mass_true_bar;
        if(m_drift_cand >= 0.5 * m_mid)
        {
            out.mass_bar += m.mass_bar;
            out.dmass_rate_bar += dt * m.mass_bar;
        }
        else
        {
            m_mid_b += 0.5 * m.mass_bar;
        }
        const double ratio0 = r.mass / m_mid;
        for(int d = 0; d < 3; ++d)
        {
            out.vel_bar[d] = vpred_b_i[d] + vmid_b[d];
            out.pvel_bar[d] = pvel_mid_b[d];
            const double kick_b = vmid_b[d] + pvel_mid_b[d];
            out.acc_bar[d] = dt * vpred_b_i[d] + tau * ratio0 * kick_b;
            const double dv0 = r.hydro_accel[d] * tau;
            out.mass_bar += kick_b * dv0 / m_mid;
            m_mid_b      -= kick_b * dv0 * ratio0 / m_mid;
        }
        if(dm0_clamped) {out.mass_true_bar = 0.01 * m_mid_b;}
        else            {out.mass_true_bar = m_mid_b; out.d_dmass_bar = m_mid_b;}
#else
        for(int d = 0; d < 3; ++d)
        {
            vmid_b[d]     += dt * pos_b[d];
            out.vel_bar[d] = vpred_b_i[d] + vmid_b[d];
            out.acc_bar[d] = dt * vpred_b_i[d] + tau * vmid_b[d];
        }
        out.mass_bar = m.mass_bar;
#endif

        /* Internal energy drift + opening kick */
        const double u_drift_cand = r.internal_energy_pred + dt * r.dt_internal_energy;
        if(u_drift_cand > 0.5 * r.internal_energy_pred && u_drift_cand >= All.MinEgySpec)
        {
            out.u_bar  += upred_b_i;
            out.du_bar += dt * upred_b_i;
        }
        else if(u_drift_cand >= All.MinEgySpec)
        {
            out.u_bar += 0.5 * upred_b_i;
        }

        const double u_open_cand = r.internal_energy + tau * r.dt_internal_energy;
        if(u_open_cand > 0.5 * r.internal_energy && u_open_cand >= All.MinEgySpec)
        {
            out.u_bar  += umid_b;
            out.du_bar += tau * umid_b;
        }
        else if(u_open_cand >= All.MinEgySpec)
        {
            out.u_bar += 0.5 * umid_b;
        }

#ifdef MAGNETIC
        /* B drift (BPred_new = B_n + dt * DtB_n) + opening kick (B_mid = B_n + tau * DtB_n) */
        for(int d = 0; d < 3; ++d)
        {
            const double bpred_b_i = m.dt_b_bar[d];
            const double bmid_b_i  = m.b_bar[d];
            out.b_bar[d]    = bpred_b_i + bmid_b_i;
            out.dt_b_bar[d] = dt * bpred_b_i + tau * bmid_b_i;
        }
        out.div_b_bar = m.div_b_bar;

#ifdef DIVBCLEANING_DEDNER
        /* Helper: Get_Particle_Size from saved record (const_dim * kernel_radius / num_ngb) */
#if (NUMDIMS == 1)
        const double psize_r = 2.00000 * r.kernel_radius / r.num_ngb;
#elif (NUMDIMS == 2)
        const double psize_r = 1.77245 * r.kernel_radius / r.num_ngb;
#else
        const double psize_r = 1.61199 * r.kernel_radius / r.num_ngb;
#endif
        const double t_damp_r = (psize_r > 0.0) ? (All.DivBcleanParabolicSigma * fws_step / psize_r) : 0.0;

        /* what the opening kick did to Phi, PhiPred and DtPhi, which the drift then uses */
        double phi1_open = r.phi;
        const DiffPhiDampedKick damped = diff_phi_damped_kick(r.phi, r.dt_phi, tau);
        int open_branch = 0; /* 0=skip add, 1=linear add, 2=exp damp, 3=zero */
        if(r.density > 0.0)
        {
            const double cs_r = sqrt(GAMMA_DEFAULT * (GAMMA_DEFAULT - 1.0) * r.internal_energy_pred);
            const double fac_br = r.density / r.mass;
            const double b2_r = (r.b_pred[0]*r.b_pred[0] + r.b_pred[1]*r.b_pred[1] + r.b_pred[2]*r.b_pred[2]) * fac_br * fac_br;
            const double b_r = sqrt(b2_r);
            const double vs1 = sqrt(cs_r * cs_r + b2_r / r.density);
            const double vs2 = 0.5 * fabs(r.max_signal_vel);
            const double vsmax = DMAX(DMAX(vs1, vs2), fws_step);
            const double phi_abs = fabs(r.phi_pred / r.mass);
            const double vb_abs = vsmax * b_r;
            if(!isnan(r.dt_phi) && phi_abs > 0.0 && vb_abs > 0.0)
            {
                if(phi_abs > 10000.0 * vb_abs) {phi1_open = 0.0; open_branch = 3;}
                else if(phi_abs > 10.0 * vb_abs) {phi1_open = damped.phi1; open_branch = 2;}
                else {phi1_open = r.phi + tau * r.dt_phi; open_branch = 1;}
            }
        }
        else {phi1_open = 0.0; open_branch = 3;}
        const bool dt_phi_zeroed = (open_branch == 3) || (open_branch == 2 && damped.clamped);
        const double dt_phi_mid = dt_phi_zeroed ? 0.0 : r.dt_phi, phi_pred_mid = (open_branch == 3) ? 0.0 : r.phi_pred;

        /* PhiPred drift: PhiPred_new = (PhiPred_n + dt * DtPhi_n) * exp(-dt * t_damp_r) */
        const double phip_b_i = m.dt_phi_bar;
        if(phip_b_i != 0.0)
        {
            const double phi_pre_damp = phi_pred_mid + dt * dt_phi_mid;
            double ef = 1.0;
            if(t_damp_r > 0.0 && !isnan(t_damp_r))
            {
                ef = exp(-dt * t_damp_r);
                const double td_b = -phip_b_i * phi_pre_damp * ef * dt;
                if(fws_step > 0.0)        {fws_bar_loc   += td_b * t_damp_r / fws_step;}
                if(r.kernel_radius > 0.0) {out.h_ext_bar -= td_b * t_damp_r / r.kernel_radius;}
            }
            if(open_branch != 3) {out.phi_bar += phip_b_i * ef;}
            if(!dt_phi_zeroed) {out.dt_phi_bar += dt * phip_b_i * ef;}
        }

        /* Phi opening kick (mode=0, kick_functions.h:55-97):
         *   if(phi_phys_abs > 0 && vb_phy_abs > 0) Phi1 = Phi_n + tau * DtPhi_n
         *   Phi_mid = Phi1 * exp(-tau * t_damp_r) */
        const double phim_b_i = m.phi_bar;
        if(phim_b_i != 0.0)
        {
            double ef = 1.0;
            if(t_damp_r > 0.0 && !isnan(t_damp_r) && tau > 0.0)
            {
                ef = exp(-tau * t_damp_r);
                const double td_b = -phim_b_i * phi1_open * ef * tau;
                if(fws_step > 0.0)        {fws_bar_loc   += td_b * t_damp_r / fws_step;}
                if(r.kernel_radius > 0.0) {out.h_ext_bar -= td_b * t_damp_r / r.kernel_radius;}
            }
            if(open_branch == 1)
            {
                out.phi_bar    += phim_b_i * ef;
                out.dt_phi_bar += tau * phim_b_i * ef;
            }
            else if(open_branch == 2)
            {
                out.phi_bar += damped.d_phi0 * phim_b_i * ef;
                out.dt_phi_bar += damped.d_dtphi * phim_b_i * ef; /* 0 if clamped */
            }
            else if(open_branch == 0)
            {
                out.phi_bar += phim_b_i * ef;
            }
        }
#endif
#endif
    }

#if defined(MAGNETIC) && defined(DIVBCLEANING_DEDNER)
    /* Backprop All.FastestWaveSpeed (computed in find_timesteps() from DiffPreStepSnapshot) */
    double fws_bar_glob = fws_bar_loc;
    if(NTask > 1) {MPI_Allreduce(&fws_bar_loc, &fws_bar_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);}
    if(fws_bar_glob != 0.0)
    {
        double loc_best = -1.0;
        int loc_best_i = -1;
        bool loc_best_is_vs2 = false;
        for(int i = 0; i < n_pre; ++i)
        {
            const DiffGasRecord &r = DiffPreStepSnapshot.gas[i];
            const double vs2 = 0.5 * fabs(r.max_signal_vel);
            const double cs2 = GAMMA_DEFAULT * (GAMMA_DEFAULT - 1.0) * r.internal_energy_pred;
            double va2 = 0.0;
            if(r.density > 0.0)
            {
                const double fac = r.density / r.mass;
                va2 = (r.b_pred[0]*r.b_pred[0] + r.b_pred[1]*r.b_pred[1] + r.b_pred[2]*r.b_pred[2]) * fac * fac / r.density;
            }
            const double vs1 = sqrt(cs2 + va2);
            const bool is_vs2 = (vs2 > vs1);
            const double v0 = is_vs2 ? vs2 : vs1;
            if(v0 > loc_best) {loc_best = v0; loc_best_i = i; loc_best_is_vs2 = is_vs2;}
        }
        struct { double val; int rank; } loc_in{loc_best, ThisTask}, glob_out{loc_best, ThisTask};
        if(NTask > 1) {MPI_Allreduce(&loc_in, &glob_out, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);}
        if(ThisTask == glob_out.rank && loc_best_i >= 0 && loc_best > 0.0)
        {
            const int iw = loc_best_i;
            const DiffGasRecord &r = DiffPreStepSnapshot.gas[iw];
            DiffAdjointParticle &ow = next_adj[iw];
            if(loc_best_is_vs2)
            {
                const double sgn = (r.max_signal_vel >= 0.0) ? 1.0 : -1.0;
                ow.max_sigvel_bar += 0.5 * sgn * fws_bar_glob;
            }
            else
            {
                /* vs1 = sqrt(gamma*(gamma-1)*u_pred + |BPred|^2 * rho / m^2) */
                const double c_sq = 0.5 * fws_bar_glob / loc_best;
                ow.u_bar += c_sq * GAMMA_DEFAULT * (GAMMA_DEFAULT - 1.0);
                if(r.density > 0.0)
                {
                    const double inv_m = 1.0 / r.mass;
                    const double b2_vb = r.b_pred[0]*r.b_pred[0] + r.b_pred[1]*r.b_pred[1] + r.b_pred[2]*r.b_pred[2];
                    for(int d = 0; d < 3; ++d) {ow.b_bar[d] += c_sq * 2.0 * r.b_pred[d] * r.density * inv_m * inv_m;}
                    ow.rho_ext_bar += c_sq * b2_vb * inv_m * inv_m;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                    ow.mass_bar    -= c_sq * 2.0 * b2_vb * r.density * inv_m * inv_m * inv_m;
#else
                    ow.mass_bar    -= c_sq * 2.0 * b2_vb * r.density * inv_m * inv_m * inv_m;
#endif
                }
            }
        }
    }
#endif

    DiffAdjointState.swap(next_adj);
}

/* Execute initial t=t0 corridor-only adjoint (maps initial acc_0_bar, du_0_bar, dt_b_0_bar -> IC bars) */
static void execute_initial_t0_corridor_adjoint(const nlr_external_csr *csr)
{
    const int n_local = ghost_get_num_local();
    remap_adjoints_to_current_particles(DiffAdjointState);

    std::vector<double> acc_b(3 * n_local, 0.0), du_b(n_local, 0.0);
    std::vector<double> pos_b(3 * n_local, 0.0), vp_b(3 * n_local, 0.0), up_b(n_local, 0.0), m_b(n_local, 0.0);
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    std::vector<double> dmr_b(n_local, 0.0), ddm_b(n_local, 0.0), pvel_b(3 * n_local, 0.0);
#endif
#ifdef MAGNETIC
    std::vector<double> dtb_b(3 * n_local, 0.0), divb_next_b(n_local, 0.0), msv_b(n_local, 0.0);
    std::vector<double> rho_ext_b(n_local, 0.0), h_ext_b(n_local, 0.0);
    std::vector<double> bp_b(3 * n_local, 0.0), divb_prev_b(n_local, 0.0);
#ifdef DIVBCLEANING_DEDNER
    std::vector<double> dtphi_b(n_local, 0.0), phip_b(n_local, 0.0);
#endif
#endif
    for(int i = 0; i < n_local; ++i)
    {
        for(int d = 0; d < 3; ++d) {acc_b[3 * i + d] = DiffAdjointState[i].acc_bar[d];}
        du_b[i] = DiffAdjointState[i].du_bar;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        dmr_b[i] = DiffAdjointState[i].dmass_rate_bar;
        ddm_b[i] = DiffAdjointState[i].d_dmass_bar;
        for(int d = 0; d < 3; ++d) {pvel_b[3 * i + d] = DiffAdjointState[i].pvel_bar[d];}
#endif
#ifdef MAGNETIC
        for(int d = 0; d < 3; ++d)
        {
            dtb_b[3 * i + d] = DiffAdjointState[i].dt_b_bar[d];
            bp_b[3 * i + d]  = DiffAdjointState[i].b_bar[d]; /* seeded into init.cc B=B_ic*M/rho conversion */
        }
        divb_next_b[i] = DiffAdjointState[i].div_b_bar;
        msv_b[i]       = DiffAdjointState[i].max_sigvel_bar;
        rho_ext_b[i]   = DiffAdjointState[i].rho_ext_bar;
        h_ext_b[i]     = DiffAdjointState[i].h_ext_bar;
#ifdef DIVBCLEANING_DEDNER
        dtphi_b[i] = DiffAdjointState[i].dt_phi_bar;
#endif
#endif
    }

    DiffCorridorAdjointArgs init_args;
    init_args.acc_bar_in    = &acc_b;
    init_args.du_bar_in     = &du_b;
    init_args.pos_bar_out   = &pos_b;
    init_args.vpred_bar_out = &vp_b;
    init_args.upred_bar_out = &up_b;
    init_args.mass_bar_out  = &m_b;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    init_args.dmass_rate_bar_in = &dmr_b;
    init_args.d_dmass_bar_in    = &ddm_b;
    init_args.pvel_bar_in       = &pvel_b;
#endif
#ifdef MAGNETIC
    init_args.dt_b_bar_in             = &dtb_b;
    init_args.div_b_next_bar_in       = &divb_next_b;
    init_args.max_sigvel_bar_in       = &msv_b;
    init_args.rho_ext_bar_in          = &rho_ext_b;
    init_args.h_ext_bar_in            = &h_ext_b;
    init_args.bpred_bar_out           = &bp_b;
    init_args.div_b_prev_bar_out      = &divb_prev_b;
    init_args.apply_init_b_conversion = true; /* init.cc:1262 B_VB_0 = B_ic * gauss2gizmo * Mass_0 / Density_0 */
#ifdef DIVBCLEANING_DEDNER
    init_args.dt_phi_bar_in   = &dtphi_b;
    init_args.phipred_bar_out = &phip_b;
#endif
#endif
    execute_corridor_adjoint_kernels(csr, init_args);

    for(int i = 0; i < n_local; ++i)
    {
        for(int d = 0; d < 3; ++d)
        {
            DiffAdjointState[i].pos_bar[d] += pos_b[3 * i + d];
            DiffAdjointState[i].vel_bar[d] += vp_b[3 * i + d];
            DiffAdjointState[i].acc_bar[d] = 0.0;
        }
        DiffAdjointState[i].u_bar += up_b[i];
        DiffAdjointState[i].mass_bar += m_b[i];
        DiffAdjointState[i].du_bar = 0.0;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        DiffAdjointState[i].dmass_rate_bar = 0.0;
        DiffAdjointState[i].d_dmass_bar = 0.0;
        for(int d = 0; d < 3; ++d) {DiffAdjointState[i].pvel_bar[d] = 0.0;}
#endif
#ifdef MAGNETIC
        for(int d = 0; d < 3; ++d)
        {
            DiffAdjointState[i].b_bar[d] = bp_b[3 * i + d]; /* already converted to dL / dB_ic! */
            DiffAdjointState[i].dt_b_bar[d] = 0.0;
        }
        DiffAdjointState[i].div_b_bar = 0.0;
        DiffAdjointState[i].max_sigvel_bar = 0.0;
        DiffAdjointState[i].rho_ext_bar = 0.0;
        DiffAdjointState[i].h_ext_bar = 0.0;
#ifdef DIVBCLEANING_DEDNER
        DiffAdjointState[i].phi_bar += phip_b[i];
        DiffAdjointState[i].dt_phi_bar = 0.0;
#endif
#endif
    }
}

} // namespace

/* ============================================================================
 * Public GIZMO Hooks (declared in core/proto.h)
 * ============================================================================ */

void gizmo_diff_init_and_capture_ic(void)
{
    if(All.ComovingIntegrationOn != 0)
    {
        if(ThisTask == 0) {printf("HYDRO_DIFFERENTIABLE: ComovingIntegrationOn != 0 is unsupported.\n");}
        endrun(88401);
        return;
    }
    long long not_gas = NumPart - N_gas;
    MPI_Allreduce(MPI_IN_PLACE, &not_gas, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(not_gas != 0)
    {
        if(ThisTask == 0) {printf("HYDRO_DIFFERENTIABLE: the run has %lld particles that are not gas; the checkpoints hold gas only.\n", not_gas);}
        endrun(88404);
        return;
    }
    if(static_cast<double>(All.TotN_gas) * sizeof(DiffAdjointParticle) > static_cast<double>(INT_MAX))
    {
        if(ThisTask == 0) {printf("HYDRO_DIFFERENTIABLE: %lld gas cells; at most %lld are possible (every task holds the adjoints of all cells).\n", (long long)All.TotN_gas, (long long)(INT_MAX / sizeof(DiffAdjointParticle)));}
        endrun(88406);
        return;
    }
    DiffInitialized = true;
    DiffReplaying = false;
    DiffCorridorAdjointMode = 0;
    DiffTotalSteps = 0;
    DiffRevolveStack.clear();
    DiffAdjointState.clear();
    DiffRawPreFinal.clear();
    capture_checkpoint(-1, DiffIcCheckpoint);
    if(ThisTask == 0)
    {
        printf("HYDRO_DIFFERENTIABLE initialized: revolve_snaps=%d objective_mode=%d seed='%s' grad='%s'\n",
               All.DiffRevolveSnapshots, All.DiffObjectiveMode, All.DiffAdjointSeedFile, All.DiffAdjointGradFile);
        fflush(stdout);
    }
}

void gizmo_diff_after_initial_forces(void)
{
    if(!DiffInitialized) {return;}
    DiffRevolveStack.clear();
    DiffCheckpoint ckpt0;
    capture_checkpoint(0, ckpt0);
    DiffRevolveStack.push_back(std::move(ckpt0));
}

void gizmo_diff_before_forward_step(int step_idx)
{
    if(!DiffInitialized || DiffReplaying) {return;}
    const int max_snaps = (All.DiffRevolveSnapshots > 0) ? All.DiffRevolveSnapshots : 16;
    if(step_idx == 0) {return;} /* step 0 already captured in gizmo_diff_after_initial_forces() */

    /* Maintain bounded checkpoint stack during unknown-length forward run:
     * store directly while slots remain; if full, thin evenly (keeping step 0) so memory stays O(max_snaps). */
    if(static_cast<int>(DiffRevolveStack.size()) < max_snaps)
    {
        DiffCheckpoint ckpt;
        capture_checkpoint(step_idx, ckpt);
        DiffRevolveStack.push_back(std::move(ckpt));
    }
    else if(max_snaps >= 3)
    {
        /* Thinning: drop the interior checkpoint with smallest gap to its neighbors */
        int drop_idx = 1;
        int min_gap = DiffRevolveStack[2].step_index - DiffRevolveStack[0].step_index;
        for(size_t k = 2; k + 1 < DiffRevolveStack.size(); ++k)
        {
            const int gap = DiffRevolveStack[k + 1].step_index - DiffRevolveStack[k - 1].step_index;
            if(gap < min_gap) {min_gap = gap; drop_idx = static_cast<int>(k);}
        }
        const int last_gap = step_idx - DiffRevolveStack[DiffRevolveStack.size() - 2].step_index;
        if(last_gap >= min_gap)
        {
            DiffRevolveStack.erase(DiffRevolveStack.begin() + drop_idx);
            DiffCheckpoint ckpt;
            capture_checkpoint(step_idx, ckpt);
            DiffRevolveStack.push_back(std::move(ckpt));
        }
    }
}

void gizmo_diff_after_forward_step(int step_idx)
{
    if(!DiffInitialized || DiffReplaying) {return;}
    DiffTotalSteps = step_idx + 1;
}

void gizmo_diff_before_hydro_final_hook(void)
{
    if(DiffCorridorAdjointMode == 0) {return;}
    const int n_local = ghost_get_num_local();
    DiffRawPreFinal.resize(n_local);
    for(int i = 0; i < n_local; ++i)
    {
        for(int d = 0; d < 3; ++d) {DiffRawPreFinal[i].acc_raw[d] = CellP[i].HydroAccel[d];}
        DiffRawPreFinal[i].dt_u_raw = CellP[i].DtInternalEnergy;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        DiffRawPreFinal[i].dt_mass_raw = CellP[i].DtMass;
        DiffRawPreFinal[i].dmass_raw = CellP[i].dMass;
#endif
#ifdef MAGNETIC
        for(int d = 0; d < 3; ++d)
        {
            DiffRawPreFinal[i].dt_b_raw[d] = CellP[i].DtB[d];
            DiffRawPreFinal[i].face_area_raw[d] = CellP[i].Face_Area[d];
        }
        DiffRawPreFinal[i].div_b_raw = CellP[i].divB;
#ifdef DIVBCLEANING_DEDNER
        for(int d = 0; d < 3; ++d) {DiffRawPreFinal[i].dt_b_phicorr_raw[d] = CellP[i].DtB_PhiCorr[d];}
        DiffRawPreFinal[i].dt_phi_raw = CellP[i].DtPhi;
#endif
#endif
    }
}

void gizmo_diff_corridor_adjoint_hook(void)
{
    if(DiffCorridorAdjointMode == 0) {return;}
    const nlr_external_csr *csr = gizmo_hydro_corridor_external_csr();
    if(csr == nullptr)
    {
        if(ThisTask == 0) {printf("FATAL: HYDRO_DIFFERENTIABLE corridor adjoint requires published corridor_csr.\n");}
        endrun(88402);
        DiffCorridorAdjointMode = 0;
        return;
    }
    if(DiffCorridorAdjointMode == 1)
    {
        DiffCurrentReplayDt = static_cast<double>(All.Ti_Current - DiffPreStepSnapshot.ti_current) * All.Timebase_interval;
        execute_full_step_adjoint(csr);
    }
    else if(DiffCorridorAdjointMode == 2)
    {
        execute_initial_t0_corridor_adjoint(csr);
    }
    DiffCorridorAdjointMode = 0;
}

void gizmo_diff_run_adjoint_sweep(void (*run_one_step_fn)(void))
{
    if(!DiffInitialized) {return;}
    if(!seed_final_adjoints(DiffAdjointState))
    {
        if(ThisTask == 0 && All.DiffAdjointSeedFile[0] == '\0')
        {
            printf("HYDRO_DIFFERENTIABLE: no adjoint seed configured (DiffObjectiveMode=0, DiffAdjointSeedFile empty); skipping reverse sweep.\n");
            fflush(stdout);
        }
        return;
    }

    const int n_steps = DiffTotalSteps;
    const int n_slots = (All.DiffRevolveSnapshots > 0) ? All.DiffRevolveSnapshots : 16;
    if(ThisTask == 0)
    {
        printf("HYDRO_DIFFERENTIABLE: starting Revolve reverse sweep (%d steps, %d checkpoint slots, %zu stored)...\n",
               n_steps, n_slots, DiffRevolveStack.size());
        fflush(stdout);
    }

    DiffReplaying = true;
    int replay_evals = 0;

    for(int target = n_steps - 1; target >= 0; --target)
    {
        while(DiffRevolveStack.size() > 1 && DiffRevolveStack.back().step_index > target)
        {
            DiffRevolveStack.pop_back();
        }
        int cur_step = DiffRevolveStack.back().step_index;
        restore_checkpoint(DiffRevolveStack.back(), false);

        /* Advance from nearest Revolve checkpoint to `target` using optimal binomial jumps */
        while(cur_step < target)
        {
            const int slots_left = n_slots - static_cast<int>(DiffRevolveStack.size());
            const int rem = target - cur_step;
            int jump = (slots_left > 0 && rem > 1) ? gizmo_diff::RevolveSchedule::choose_jump(rem, slots_left + 1) : rem;
            if(jump < 1) {jump = 1;}
            if(cur_step + jump > target) {jump = target - cur_step;}
            for(int m = 0; m < jump; ++m)
            {
                DiffCorridorAdjointMode = 0;
                run_one_step_fn();
                ++cur_step;
                ++replay_evals;
            }
            if(cur_step < target && static_cast<int>(DiffRevolveStack.size()) < n_slots)
            {
                DiffCheckpoint mid_ckpt;
                capture_checkpoint(cur_step, mid_ckpt);
                DiffRevolveStack.push_back(std::move(mid_ckpt));
            }
        }

        /* Capture exact pre-step-`target` state for drift & opening-kick adjoints,
         * then run target step with corridor adjoint armed! */
        capture_checkpoint(target, DiffPreStepSnapshot);
        const integertime ti_before = All.Ti_Current;
        /* Arm corridor adjoint: fires inside hydro_force() after hydro_final_operations_and_cleanup() */
        DiffCorridorAdjointMode = 1;
        /* Pre-compute exact step dt via find_timesteps? We capture it from Ti_Current delta inside hook:
         * run_one_step_fn calls find_timesteps() -> All.TimeStep is set to exact dt_n before hydro_force! */
        DiffCurrentReplayDt = 0.0;
        /* Note: run_one_step_fn sets All.TimeStep = (All.Ti_Current - All.Previous_Ti_Current) * All.Timebase_interval
         * inside find_next_sync_point_and_drift() BEFORE compute_hydro_densities_and_forces()! */
        (void)ti_before;
        run_one_step_fn();
        ++replay_evals;

        if(DiffRevolveStack.size() > 1 && DiffRevolveStack.back().step_index == target)
        {
            DiffRevolveStack.pop_back();
        }
    }

    /* Final reverse pass at t = t0: backpropagate (acc_0_bar, du_0_bar, ...) through
     * the initial compute_hydro_densities_and_forces() call in run()! */
    restore_checkpoint(DiffIcCheckpoint, true);
    DiffCurrentReplayDt = 0.0;
    DiffCorridorAdjointMode = 2;
    compute_hydro_densities_and_forces();

    DiffReplaying = false;
    DiffCorridorAdjointMode = 0;

    if(ThisTask == 0)
    {
        printf("HYDRO_DIFFERENTIABLE: reverse sweep complete (%d replay steps).\n", replay_evals);
        fflush(stdout);
    }
    write_adjoint_gradients_hdf5(DiffAdjointState);
}

void gizmo_diff_finalize(void)
{
    DiffRevolveStack.clear();
    DiffRevolveStack.shrink_to_fit();
    DiffAdjointState.clear();
    DiffAdjointState.shrink_to_fit();
    DiffRawPreFinal.clear();
    DiffRawPreFinal.shrink_to_fit();
    DiffIcCheckpoint.gas.clear();
    DiffPreStepSnapshot.gas.clear();
    DiffInitialized = false;
    DiffReplaying = false;
    DiffCorridorAdjointMode = 0;
    DiffTotalSteps = 0;
}

int gizmo_diff_is_replaying(void)
{
    return DiffReplaying ? 1 : 0;
}

#endif /* HYDRO_DIFFERENTIABLE */
