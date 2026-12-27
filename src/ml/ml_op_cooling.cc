/* ============================================================================
 * GIZMO-ML General On-The-Fly Thermochemistry / Cooling Operator Implementation
 * (`src/ml/ml_op_cooling.cc`)
 *
 * Compiled as a GPU_OBJ (`nvcc_wrapper` / HIP / OpenMP) so standalone inference
 * runs natively on the GPU via Kokkos::parallel_for + parallel_scan with zero
 * host-device bounce for in-distribution gas cells.
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef ML_NEURAL_POTENTIAL

#include "ml_op_cooling.h"
#include "ml_engine.h"
#include "../core/timestep_functions.h"
#include "../eos/eos_functions.h"
#ifdef COOLING
#include "../cooling/cooling.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int g_ml_cooling_op_mode_param = 0;

namespace {

constexpr int    ML_COOL_IN_DIM = 6;
constexpr int    ML_COOL_H_DIM  = 24;
constexpr int    ML_COOL_OUT_DIM = 2;

#ifdef COOLING
constexpr double ML_COOL_XI_EPS = 1.0e-3;
KOKKOS_INLINE_FUNCTION
double cool_u_to_xi(double u, double u_min)
{
    const double u_fl = (u_min > 1.0e-30 && isfinite(u_min)) ? u_min : 1.0e-30;
    const double u_c  = (isfinite(u) && u > u_fl) ? u : u_fl;
    return log((u_c - u_fl + ML_COOL_XI_EPS * u_fl) / u_fl);
}

KOKKOS_INLINE_FUNCTION
double cool_xi_to_u(double xi, double u_min)
{
    const double u_fl = (u_min > 1.0e-30 && isfinite(u_min)) ? u_min : 1.0e-30;
    if(!isfinite(xi)) {return u_fl;}
    const double xi_c = (xi < -20.0) ? -20.0 : ((xi > 40.0) ? 40.0 : xi);
    const double u    = u_fl * (exp(xi_c) + 1.0 - ML_COOL_XI_EPS);
    return (isfinite(u) && u > u_fl) ? u : u_fl;
}

/* Inline register-only 6->24->24->2 tanh-tanh-linear forward evaluation matching ml_eval_forward() */
KOKKOS_INLINE_FUNCTION
void cool_mlp_eval_dev(const double *par, const double xin[6], double yout[2])
{
    /* Layer 0: W0 [24 x 6] + b0 [24] = 168 params */
    double h0[ML_COOL_H_DIM];
    const double *w0 = par;
    const double *b0 = w0 + ML_COOL_H_DIM * ML_COOL_IN_DIM;
    for(int o = 0; o < ML_COOL_H_DIM; o++) {
        double s = b0[o];
        const double *row = w0 + o * ML_COOL_IN_DIM;
        for(int k = 0; k < ML_COOL_IN_DIM; k++) {s += row[k] * xin[k];}
        h0[o] = tanh(s);
    }
    /* Layer 1: W1 [24 x 24] + b1 [24] = 600 params */
    double h1[ML_COOL_H_DIM];
    const double *w1 = b0 + ML_COOL_H_DIM;
    const double *b1 = w1 + ML_COOL_H_DIM * ML_COOL_H_DIM;
    for(int o = 0; o < ML_COOL_H_DIM; o++) {
        double s = b1[o];
        const double *row = w1 + o * ML_COOL_H_DIM;
        for(int k = 0; k < ML_COOL_H_DIM; k++) {s += row[k] * h0[k];}
        h1[o] = tanh(s);
    }
    /* Layer 2: W2 [2 x 24] + b2 [2] = 50 params */
    const double *w2 = b1 + ML_COOL_H_DIM;
    const double *b2 = w2 + ML_COOL_OUT_DIM * ML_COOL_H_DIM;
    for(int o = 0; o < ML_COOL_OUT_DIM; o++) {
        double s = b2[o];
        const double *row = w2 + o * ML_COOL_H_DIM;
        for(int k = 0; k < ML_COOL_H_DIM; k++) {s += row[k] * h1[k];}
        yout[o] = s;
    }
}
#endif /* COOLING */

struct MlCoolNormBox {
    double ref_rho;
    double ref_dt;
    double u_min;
    double mid[ML_COOL_IN_DIM];
    double half[ML_COOL_IN_DIM];
    double ood_box;
};

struct MlOpCoolingCtx {
    int       op_id          = -1;
    int       mode           = 0;
    /* Separate slot 0 (standalone with unsplit du_hydro) vs slot 1 (composable super-step Strang) */
    int       published_sa   = 0;
    int       published_ss   = 0;
    int       train_attempts = 0;
    int       retrains       = 0;
    int       cooldown_steps = 0;
    int       steps_since_audit = 0;
    int       finalized      = 0;
    uint64_t  next_pub_tok   = 700000ULL;
    double    last_rmse      = 1.0;
    double    last_rmse_ne   = 1.0;
    MlCoolNormBox norm_sa{};
    MlCoolNormBox norm_ss{};

    /* Non-blocking Engine 1 DAG state for composable super-step slot 1 */
    int                 async_ss_pending  = 0;
    uint64_t            async_ss_tgen     = 0ULL;
    uint64_t            async_ss_dag_tok  = 0ULL;
    int64_t             async_ss_req_tok  = 0LL;
    double              async_ss_rmse_tol = 0.05;
    MlCoolNormBox       async_ss_box{};
    std::vector<double> async_ss_val_recs; /* Rank 0 only: 9 doubles per held-out sample */

    /* Persistent device scratch buffers for GPU standalone compaction (0 bytes in P/CellP) */
    uint8_t  *d_ood_flag     = nullptr;
    int      *d_ood_map      = nullptr;
    int       d_buf_cap      = 0;

    /* Telemetry & deferred collective OOD drift counters (rank-local apply -> collective next prepare) */
    uint64_t  stat_calls     = 0ULL;
    uint64_t  stat_cells_tot = 0ULL;
    uint64_t  stat_cells_ml  = 0ULL;
    uint64_t  stat_cells_ood = 0ULL;
    long long prev_loc_tot   = 0LL;
    long long prev_loc_ood   = 0LL;
    double    stat_train_ms  = 0.0;
    double    stat_eval_ms   = 0.0;
};

static MlOpCoolingCtx g_cool_ctx{};

#ifdef COOLING
static uint64_t cool_prev_gen(int op_id, int slot_id)
{
    MlModelIdentity id{};
    if(op_id >= 0 && ml_engine_get_published_identity(op_id, slot_id, id)) {
        return id.generation;
    }
    return 0ULL;
}

/* Compute limited unsplit hydro work du_hydro [code units] matching cooling.cc:2270-2295 */
KOKKOS_INLINE_FUNCTION
double cool_compute_unsplit_du_hydro(int i, const struct particle_data *kp,
                                     const struct gas_cell_data *kc, double dtime)
{
#ifdef COOLING_OPERATOR_SPLIT
    (void)i; (void)kp; (void)kc; (void)dtime;
    return 0.0;
#else
    if(kc[i].CoolingIsOperatorSplitThisTimestep != 0 || !(dtime > 0.0)) {return 0.0;}
    double dt_u = (double)kc[i].DtInternalEnergy;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    Vec3<MyDouble> grav_acc = All.cf_a2inv * kp[i].GravAccel;
#ifdef PMGRID
    grav_acc += All.cf_a2inv * kp[i].GravPM;
#endif
    dt_u += All.cf_atime * dot(kc[i].GravWorkTerm, grav_acc);
#endif
    const double u_i = (double)kc[i].InternalEnergy;
    if(dt_u < 0.0 && u_i > 0.0) {
        const double qfac = DMIN(0.0, DMAX(DMAX(-0.9, exp(dt_u * dtime / u_i) - 1.0),
                                           (double)All.MinEgySpec / u_i - 1.0));
        dt_u = DMAX(dt_u, qfac * u_i / dtime);
    }
    dt_u = DMIN(dt_u, 1.0e4 * DMAX((double)All.MinEgySpec, u_i) / dtime);
    return dt_u * dtime;
#endif
}

static bool cool_build_samples_collective(MPI_Comm comm,
                                          const int *cell_indices, int n_cells,
                                          double dt_ref_hint, bool include_unsplit_hydro,
                                          MlCoolNormBox &box_out,
                                          std::vector<double> &all_s_out,
                                          int &tot_d_out)
{
    tot_d_out = 0;
    all_s_out.clear();

    /* Pass 0: gather global reference density and timestep across active/selected gas cells */
    double loc_ref[3] = {0.0, 0.0, 0.0}, glob_ref[3] = {0.0, 0.0, 0.0};
    std::vector<int> valid_cells;
    int p0_loc = 1;
    try {
        valid_cells.reserve((size_t)std::max(1, n_cells));
        for(int k = 0; k < n_cells; k++) {
            const int i = cell_indices[k];
            if(i < 0 || i >= N_gas || P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
            const double rho_p = (double)CellP[i].Density * All.cf_a3inv;
            const double dt_i  = (dt_ref_hint > 0.0) ? dt_ref_hint : get_particle_timestep_in_physical(i, P);
            if(!(rho_p > 0.0) || !(dt_i > 0.0) || !std::isfinite(rho_p) || !std::isfinite(dt_i)) {continue;}
            valid_cells.push_back(i);
            loc_ref[0] += log(rho_p);
            loc_ref[1] += log(dt_i);
            loc_ref[2] += 1.0;
        }
    } catch(...) {
        p0_loc = 0;
    }
    int p0_all = 0;
    MPI_Allreduce(&p0_loc, &p0_all, 1, MPI_INT, MPI_LAND, comm);
    if(!p0_all) {return false;}
    MPI_Allreduce(loc_ref, glob_ref, 3, MPI_DOUBLE, MPI_SUM, comm);
    if(!(glob_ref[2] >= 16.0)) {return false;}

    const double ref_rho = std::max(1.0e-30, exp(glob_ref[0] / glob_ref[2]));
    const double ref_dt  = std::max(1.0e-12, (dt_ref_hint > 0.0) ? dt_ref_hint : exp(glob_ref[1] / glob_ref[2]));
    const double u_min   = std::max(1.0e-30, (double)All.MinEgySpec);

    /* Density-stratified subsample scaled by MPI rank count so 1-rank and multi-rank runs
     * cover the exact same full density/temperature/metallicity manifold (~3,600 total samples). */
    int n_tasks_tr = 1;
    MPI_Comm_size(comm, &n_tasks_tr);
    std::vector<int> base_idx;
    std::vector<double> base_u0, base_rho_code, base_ne0, base_z, base_dt, base_duh;
    std::vector<double> base_dt_mid, base_dt_eq;
    std::vector<double> mid_u, mid_ne, eq_u, eq_ne;
    int pre_ok = 1;
    try {
        std::sort(valid_cells.begin(), valid_cells.end(), [](int a, int b) {
            return (double)CellP[a].Density < (double)CellP[b].Density;
        });
        const int max_loc = std::max(48, 224 / std::max(1, n_tasks_tr));
        const int n_vc    = (int)valid_cells.size();
        const int stride  = (n_vc > max_loc) ? (n_vc / max_loc) : 1;
        for(int k = 0; k < n_vc; k += stride) {
            const int i = valid_cells[(size_t)k];
            const double u0 = std::max(u_min, (double)CellP[i].InternalEnergy);
            const double rho_c = std::max(1.0e-30, (double)CellP[i].Density);
            const double ne0 = std::max(0.0, std::min(2.0, (double)CellP[i].Ne));
#ifdef METALS
            const double z0 = std::max(0.0, (double)P[i].Metallicity[0]);
#else
            const double z0 = 0.02;
#endif
            const double dt_i = (dt_ref_hint > 0.0) ? dt_ref_hint : std::max(1.0e-12, get_particle_timestep_in_physical(i, P));
            const double duh  = include_unsplit_hydro ? cool_compute_unsplit_du_hydro(i, P, CellP, dt_i) : 0.0;
            base_idx.push_back(i);
            base_u0.push_back(u0);
            base_rho_code.push_back(rho_c);
            base_ne0.push_back(ne0);
            base_z.push_back(z0);
            base_dt.push_back(dt_i);
            base_duh.push_back(duh);
            base_dt_mid.push_back(0.5 * dt_i);
            base_dt_eq.push_back(2.0 * dt_i);
        }

        const int nb_loc = (int)base_idx.size();
        mid_u.assign((size_t)nb_loc, 0.0);
        mid_ne.assign((size_t)nb_loc, 0.0);
        eq_u.assign((size_t)nb_loc, 0.0);
        eq_ne.assign((size_t)nb_loc, 0.0);
        if(nb_loc > 0) {
            if(!ml_cooling_eval_exact_batch(nb_loc, base_idx.data(), base_u0.data(), base_rho_code.data(),
                                            base_dt_mid.data(), base_ne0.data(), mid_u.data(), mid_ne.data(),
                                            nullptr, nullptr, nullptr) ||
               !ml_cooling_eval_exact_batch(nb_loc, base_idx.data(), mid_u.data(), base_rho_code.data(),
                                            base_dt_eq.data(), mid_ne.data(), eq_u.data(), eq_ne.data(),
                                            nullptr, nullptr, nullptr)) {
                pre_ok = 0;
            }
        }
    } catch(...) {
        pre_ok = 0;
    }
    int pre_all = 0;
    MPI_Allreduce(&pre_ok, &pre_all, 1, MPI_INT, MPI_LAND, comm);
    if(!pre_all) {return false;}

    /* Purely local thermodynamic perturbations:
     * {0.5x, 1x, 6x} density x {0.25x, 1.5x} (standalone) or {0.25x, 0.5x} (Strang) dt x 3 cooling stages.
     * In standalone mode, also cover symmetric adiabatic/shock du_hydro perturbations on inactive/quiet cells
     * so a single training pass spans the full multi-bin thermodynamic manifold without retrain thrashing. */
    std::vector<int> s_idx;
    std::vector<double> s_u0, s_rho_code, s_dt, s_ne0, s_z, s_duh;
    std::vector<double> s_u1, s_ne1;
    int eval_ok = 1;
    try {
        const int nb_loc = (int)base_idx.size();
        const double h_mult[2]   = {0.25, include_unsplit_hydro ? 1.5 : 0.5};
        const double rho_mult[3] = {0.5, 1.0, 6.0};
        const double duh_pert[3] = {-0.10, 0.0, 0.10};
        for(int q = 0; q < nb_loc; q++) {
            for(int stage = 0; stage < 3; stage++) {
                const double u_st  = (stage == 0) ? base_u0[(size_t)q] : ((stage == 1) ? mid_u[(size_t)q] : eq_u[(size_t)q]);
                const double ne_st = (stage == 0) ? base_ne0[(size_t)q] : ((stage == 1) ? mid_ne[(size_t)q] : eq_ne[(size_t)q]);
                for(int rm = 0; rm < 3; rm++) {
                    for(int h = 0; h < 2; h++) {
                        const double dt_s  = h_mult[h] * base_dt[(size_t)q];
                        double duh_s = 0.0;
                        if(include_unsplit_hydro) {
                            const double raw_d = h_mult[h] * base_duh[(size_t)q];
                            if(fabs(raw_d) > 1.0e-3 * u_st) {duh_s = raw_d;}
                            else if(u_st > 2.0 * u_min)     {duh_s = duh_pert[rm] * u_st;}
                        }
                        s_idx.push_back(base_idx[(size_t)q]);
                        s_u0.push_back(u_st);
                        s_rho_code.push_back(base_rho_code[(size_t)q] * rho_mult[rm]);
                        s_dt.push_back(dt_s);
                        s_ne0.push_back(ne_st);
                        s_z.push_back(base_z[(size_t)q]);
                        s_duh.push_back(duh_s);
                    }
                }
            }
        }

        const int ns_loc = (int)s_idx.size();
        s_u1.assign((size_t)ns_loc, 0.0);
        s_ne1.assign((size_t)ns_loc, 0.0);
        if(ns_loc > 0) {
            if(!ml_cooling_eval_exact_batch(ns_loc, s_idx.data(), s_u0.data(), s_rho_code.data(),
                                            s_dt.data(), s_ne0.data(), s_u1.data(), s_ne1.data(),
                                            nullptr, nullptr,
                                            include_unsplit_hydro ? s_duh.data() : nullptr)) {
                eval_ok = 0;
            }
        }
    } catch(...) {
        eval_ok = 0;
    }
    int eval_all = 0;
    MPI_Allreduce(&eval_ok, &eval_all, 1, MPI_INT, MPI_LAND, comm);
    if(!eval_all) {return false;}

    /* Compute global [-1, +1] normalization box across all ranks */
    struct RawRec { double x[ML_COOL_IN_DIM]; double y0; double ne1; };
    std::vector<RawRec> raw_s;
    double loc_min[ML_COOL_IN_DIM], loc_max[ML_COOL_IN_DIM];
    double glob_min[ML_COOL_IN_DIM], glob_max[ML_COOL_IN_DIM];
    for(int d = 0; d < ML_COOL_IN_DIM; d++) {loc_min[d] = 1.0e30; loc_max[d] = -1.0e30;}
    int raw_ok = 1;
    try {
        const int ns_loc = (int)s_idx.size();
        raw_s.reserve((size_t)ns_loc);
        for(int k = 0; k < ns_loc; k++) {
            const double xi0 = cool_u_to_xi(s_u0[(size_t)k], u_min);
            const double xi1 = cool_u_to_xi(s_u1[(size_t)k], u_min);
            const double u_post = std::max(u_min, s_u0[(size_t)k] + (include_unsplit_hydro ? s_duh[(size_t)k] : 0.0));
            const double xi_post = cool_u_to_xi(u_post, u_min);
            const double rho_p = s_rho_code[(size_t)k] * All.cf_a3inv;
            RawRec r{};
            r.x[0]  = log(rho_p / ref_rho);
            r.x[1]  = xi0;
            r.x[2]  = log((s_z[(size_t)k] + 1.0e-4) / 0.02);
            r.x[3]  = log((s_dt[(size_t)k] + 1.0e-12) / ref_dt);
            r.x[4]  = s_ne0[(size_t)k];
            r.x[5]  = include_unsplit_hydro ? asinh(s_duh[(size_t)k] / std::max(u_min, s_u0[(size_t)k])) : 0.0;
            r.y0    = xi1 - xi_post; /* pure radiative residual dxi (== 0 in slow-cooling limit) */
            r.ne1   = std::max(0.0, std::min(1.5, s_ne1[(size_t)k]));
            bool fin = std::isfinite(r.y0) && std::isfinite(r.ne1) && fabs(r.y0) < 20.0;
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {if(!std::isfinite(r.x[d])) {fin = false;}}
            if(!fin) {continue;}
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                if(r.x[d] < loc_min[d]) {loc_min[d] = r.x[d];}
                if(r.x[d] > loc_max[d]) {loc_max[d] = r.x[d];}
            }
            raw_s.push_back(r);
        }
    } catch(...) {
        raw_ok = 0;
    }
    int raw_all = 0;
    MPI_Allreduce(&raw_ok, &raw_all, 1, MPI_INT, MPI_LAND, comm);
    if(!raw_all) {return false;}

    MPI_Allreduce(loc_min, glob_min, ML_COOL_IN_DIM, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(loc_max, glob_max, ML_COOL_IN_DIM, MPI_DOUBLE, MPI_MAX, comm);

    MlCoolNormBox box{};
    box.ref_rho = ref_rho;
    box.ref_dt  = ref_dt;
    box.u_min   = u_min;
    box.ood_box = include_unsplit_hydro ? 1.05 : 1.20;
    for(int d = 0; d < ML_COOL_IN_DIM; d++) {
        if(!(glob_min[d] <= glob_max[d])) {glob_min[d] = -1.0; glob_max[d] = 1.0;}
        box.mid[d]  = 0.5 * (glob_min[d] + glob_max[d]);
        box.half[d] = std::max(0.25, 0.5 * (glob_max[d] - glob_min[d]));
    }
    box_out = box;

    /* Pack 9 doubles per record: [x0..x5, dxi, ne1, weight=1.0] */
    int n_tasks = 1;
    MPI_Comm_size(comm, &n_tasks);
    std::vector<double> loc_s;
    std::vector<int> rcounts, rdispls;
    int pack_ok = 1;
    try {
        loc_s.reserve(raw_s.size() * 9u);
        for(const RawRec &r : raw_s) {
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                loc_s.push_back((r.x[d] - box.mid[d]) / box.half[d]);
            }
            loc_s.push_back(r.y0);
            loc_s.push_back(r.ne1);
            loc_s.push_back(1.0);
        }
        rcounts.assign((size_t)n_tasks, 0);
        rdispls.assign((size_t)n_tasks, 0);
        if(loc_s.size() > (size_t)std::numeric_limits<int>::max()) {pack_ok = 0;}
    } catch(...) {
        pack_ok = 0;
    }
    int pack_all = 0;
    MPI_Allreduce(&pack_ok, &pack_all, 1, MPI_INT, MPI_LAND, comm);
    if(!pack_all) {return false;}

    const int n_loc_d = (int)loc_s.size();
    MPI_Gather(&n_loc_d, 1, MPI_INT, rcounts.data(), 1, MPI_INT, 0, comm);
    int tot_d = 0;
    int rcv_ok = 1;
    try {
        if(ThisTask == 0) {
            int64_t tot_d64 = 0;
            for(int r = 0; r < n_tasks; r++) {
                if(rcounts[(size_t)r] < 0 ||
                   tot_d64 > (int64_t)std::numeric_limits<int>::max() - (int64_t)rcounts[(size_t)r]) {
                    rcv_ok = 0;
                    break;
                }
                rdispls[(size_t)r] = (int)tot_d64;
                tot_d64 += (int64_t)rcounts[(size_t)r];
            }
            if(rcv_ok) {tot_d = (int)tot_d64;}
        }
        if(rcv_ok) {all_s_out.assign((size_t)(ThisTask == 0 ? std::max(1, tot_d) : 1), 0.0);}
    } catch(...) {
        rcv_ok = 0;
    }
    int rcv_all = 0;
    MPI_Allreduce(&rcv_ok, &rcv_all, 1, MPI_INT, MPI_LAND, comm);
    if(!rcv_all) {all_s_out.clear(); return false;}

    MPI_Gatherv(loc_s.empty() ? nullptr : loc_s.data(), n_loc_d, MPI_DOUBLE,
                all_s_out.data(), rcounts.data(), rdispls.data(), MPI_DOUBLE, 0, comm);
    tot_d_out = tot_d;
    return true;
}

static bool cool_train_impl(MPI_Comm comm, uint64_t topo_epoch,
                            Kokkos::DefaultExecutionSpace *fg_exec,
                            int slot_id,
                            const int *cell_indices, int n_cells,
                            double dt_ref_hint, bool include_unsplit_hydro,
                            double rmse_tol)
{
    if(g_cool_ctx.op_id < 0) {
        if(!ml_op_cooling_init()) {return false;}
    }
    const auto t0 = std::chrono::steady_clock::now();

    MlCoolNormBox box{};
    std::vector<double> all_s;
    int tot_d = 0;
    if(!cool_build_samples_collective(comm, cell_indices, n_cells, dt_ref_hint,
                                      include_unsplit_hydro, box, all_s, tot_d)) {
        return false;
    }

    int st_ok = ml_engine_set_slot_owner(g_cool_ctx.op_id, slot_id, 0) ? 1 : 0;
    uint64_t sync_tok = 0ULL;
    uint64_t target_gen = 0ULL;
    int64_t  sync_tag   = 0LL;
    if(st_ok && ThisTask == 0) {
        bool frozen_held = false;
        try {
            const int n_sam = tot_d / 9;
            const uint64_t pgen = cool_prev_gen(g_cool_ctx.op_id, slot_id);
            sync_tok = ml_engine_alloc_request_token();
            const uint64_t tok = sync_tok;
            sync_tag = (int64_t)(sync_tok & 0x7fffffffffffffffULL);
            if(sync_tag == 0LL) {sync_tag = 1LL;}
            MlModelMeta mm{};
            mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 5.0;
            mm.topology_epoch = topo_epoch; mm.ti_ref = sync_tag;
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {mm.in_min[d] = -1.25; mm.in_max[d] = 1.25;}
            if(n_sam < 48) {
                st_ok = 0;
            } else {
                /* Deterministic Fisher-Yates shuffle before 85%/15% train/val split so density-sorted
                 * samples are uniformly mixed across all mini-batches and MPI rank counts. */
                std::vector<int> perm((size_t)n_sam);
                for(int k = 0; k < n_sam; k++) {perm[(size_t)k] = k;}
                uint64_t rng_s = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n_sam ^ (tok << 1);
                for(int k = n_sam - 1; k > 0; k--) {
                    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
                    const int j = (int)((rng_s * 0x2545F4914F6CDD1DULL) % (uint64_t)(k + 1));
                    std::swap(perm[(size_t)k], perm[(size_t)j]);
                }
                /* Split 85% train / 15% held-out validation by deterministic modulo stride */
                const int stride_g = (n_sam > 2400) ? (n_sam / 2400) : 1;
                std::vector<double> recs;
                std::vector<uint64_t> keys;
                int idx_seen = 0;
                for(int p = 0; p < n_sam; p += stride_g) {
                    const int k = perm[(size_t)p];
                    if((idx_seen++ % 7) == 0) {continue;} /* held-out validation */
                    for(int j = 0; j < 9; j++) {recs.push_back(all_s[(size_t)(9 * k + j)]);}
                    keys.push_back((uint64_t)(k + 1));
                }
                if(keys.size() < 32u ||
                   !ml_engine_stage_samples_host(g_cool_ctx.op_id, slot_id, recs.data(), keys.data(), nullptr, (int)keys.size(), false) ||
                   !ml_engine_freeze_samples_raw(g_cool_ctx.op_id, slot_id, fg_exec, topo_epoch, tok)) {
                    st_ok = 0;
                } else {
                    frozen_held = true;
                    const bool tr_ok = ml_engine_train_generic_quantum_device(g_cool_ctx.op_id, slot_id, 2000, true, false, nullptr, true);
                    const bool rel_ok = ml_engine_release_frozen_samples_raw(g_cool_ctx.op_id, slot_id, nullptr);
                    frozen_held = false;
                    if(!tr_ok || !rel_ok ||
                       !ml_engine_stage_trained_candidate(g_cool_ctx.op_id, slot_id, tok, pgen, topo_epoch, mm, nullptr, 2000u)) {
                        st_ok = 0;
                    } else {
                        target_gen = pgen + 1ULL;
                    }
                }
            }
        } catch(...) {
            if(frozen_held) {(void)ml_engine_release_frozen_samples_raw(g_cool_ctx.op_id, slot_id, nullptr);}
            st_ok = 0;
        }
    }
    int st_all = 0;
    MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
    MPI_Bcast(&target_gen, 1, MPI_UINT64_T, 0, comm);
    MPI_Bcast(&sync_tag, 1, MPI_INT64_T, 0, comm);
    if(!st_all || target_gen == 0ULL || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}

    /* Verify collectively that THIS cooling candidate (matching expected generation & sync_tag)
     * actually published on every rank before certifying or installing the new normalization box! */
    int pub_loc = 0;
    {
        MlModelIdentity id_v{};
        MlModelLease l_v{};
        if(ml_engine_get_published_identity(g_cool_ctx.op_id, slot_id, id_v) &&
           id_v.generation >= target_gen &&
           ml_engine_acquire_lease_pinned_raw(g_cool_ctx.op_id, slot_id, nullptr, id_v, l_v, true)) {
            if(l_v.meta.ti_ref == sync_tag) {pub_loc = 1;}
            (void)ml_engine_release_lease_raw(l_v, nullptr);
        }
    }
    int pub_all = 0;
    MPI_Allreduce(&pub_loc, &pub_all, 1, MPI_INT, MPI_LAND, comm);
    if(!pub_all) {return false;}

    /* Fail-closed held-out physical xi1 AND ne1 RMSE certification on rank 0 */
    int acc_ok = 1;
    double rmse_val = 1.0, rmse_ne = 1.0;
    if(ThisTask == 0 && tot_d >= 9) {
        MlModelIdentity id_chk{};
        MlModelLease l_chk{};
        MlOperatorSpec sp_chk{};
        try {
            if(ml_engine_get_operator_spec(g_cool_ctx.op_id, sp_chk) &&
               ml_engine_get_published_identity(g_cool_ctx.op_id, slot_id, id_chk) &&
               id_chk.generation >= target_gen &&
               ml_engine_acquire_lease_pinned_raw(g_cool_ctx.op_id, slot_id, nullptr, id_chk, l_chk, true) &&
               l_chk.meta.ti_ref == sync_tag) {
                std::vector<double> cpar(l_chk.arch.n_params, 0.0);
                if(ml_engine_copy_leased_params_host(l_chk, cpar.data(), l_chk.arch.n_params)) {
                    const int n_sam = tot_d / 9;
                    std::vector<int> perm((size_t)n_sam);
                    for(int k = 0; k < n_sam; k++) {perm[(size_t)k] = k;}
                    uint64_t rng_s = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n_sam ^ (sync_tok << 1);
                    for(int k = n_sam - 1; k > 0; k--) {
                        rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
                        const int j = (int)((rng_s * 0x2545F4914F6CDD1DULL) % (uint64_t)(k + 1));
                        std::swap(perm[(size_t)k], perm[(size_t)j]);
                    }
                    const int stride_g = (n_sam > 2400) ? (n_sam / 2400) : 1;
                    double sq_err = 0.0, sq_ne = 0.0;
                    int n_v = 0, idx_seen = 0;
                    for(int p = 0; p < n_sam; p += stride_g) {
                        const int k = perm[(size_t)p];
                        if((idx_seen++ % 7) != 0) {continue;} /* evaluate ONLY on held-out 15%! */
                        const double *r9 = &all_s[(size_t)(9 * k)];
                        double yo[2] = {0.0, 0.0}, aa[ML_MAX_WIDTH], ab[ML_MAX_WIDTH];
                        ml_eval_forward(sp_chk.arch, cpar.data(), nullptr, r9, yo, aa, ab);
                        const double e  = yo[0] - r9[6]; /* physical xi1 error */
                        const double en = yo[1] - r9[7]; /* electron abundance ne1 error */
                        if(std::isfinite(e) && std::isfinite(en)) {sq_err += e * e; sq_ne += en * en; n_v++;}
                        else {acc_ok = 0; break;}
                    }
                    rmse_val = (n_v > 0) ? sqrt(sq_err / (double)n_v) : 1.0;
                    rmse_ne  = (n_v > 0) ? sqrt(sq_ne  / (double)n_v) : 1.0;
                    if(!(rmse_val <= rmse_tol) || !(rmse_ne <= 0.05)) {acc_ok = 0;}
                    printf("ML_OP_COOLING trained slot=%d n_sam=%d val_n=%d rmse_xi1=%.4f rmse_ne1=%.4f tol=%.3f ok=%d\n",
                           slot_id, n_sam, n_v, rmse_val, rmse_ne, rmse_tol, acc_ok);
                    fflush(stdout);
                } else {acc_ok = 0;}
            } else {acc_ok = 0;}
        } catch(...) {
            acc_ok = 0;
        }
        if(l_chk.active) {(void)ml_engine_release_lease_raw(l_chk, nullptr);}
    }
    MPI_Bcast(&acc_ok, 1, MPI_INT, 0, comm);
    MPI_Bcast(&rmse_val, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&rmse_ne, 1, MPI_DOUBLE, 0, comm);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_cool_ctx.stat_train_ms += ms;
    g_cool_ctx.train_attempts++;
    g_cool_ctx.last_rmse    = rmse_val;
    g_cool_ctx.last_rmse_ne = rmse_ne;
    if(!acc_ok) {return false;}

    if(slot_id == 0) {
        g_cool_ctx.norm_sa      = box;
        g_cool_ctx.published_sa = 1;
    } else {
        g_cool_ctx.norm_ss      = box;
        g_cool_ctx.published_ss = 1;
    }
    return true;
}

/* Periodic exact in-place spot-check audit: evaluates exact native DoCooling on a stratified
 * sample of live gas cells and retires the standalone model if unmodeled drift occurs.
 * Strictly collective: EVERY rank reaches MPI_Allreduce (zero rank-local early-return deadlock)
 * and fails closed on any lease/param/exact-eval error or insufficient sample count. */
static bool cool_spotcheck_standalone_ok(MPI_Comm comm, double rmse_tol)
{
    double loc_err[4] = {0.0, 0.0, 0.0, 0.0}; /* [sum_e_xi2, sum_e_ne2, count, fail_flag] */
    double glob_err[4] = {0.0, 0.0, 0.0, 0.0};

    std::vector<double> cpar;
    bool ready = (g_cool_ctx.published_sa != 0 && g_cool_ctx.op_id >= 0);
    if(ready) {
        MlModelIdentity id_cl{};
        MlModelLease l_cl{};
        if(ml_engine_get_published_identity(g_cool_ctx.op_id, 0, id_cl) &&
           ml_engine_acquire_lease_pinned_raw(g_cool_ctx.op_id, 0, nullptr, id_cl, l_cl, true)) {
            cpar.assign(l_cl.arch.n_params, 0.0);
            ready = ml_engine_copy_leased_params_host(l_cl, cpar.data(), l_cl.arch.n_params);
            (void)ml_engine_release_lease_raw(l_cl, nullptr);
        } else {
            ready = false;
        }
    }
    if(!ready) {
        loc_err[3] = 1.0;
    } else {
        const MlCoolNormBox norm = g_cool_ctx.norm_sa;
        std::vector<int> idx;
        std::vector<double> u0v, rhov, dtv, ne0v, duhv, u1_ml, ne1_ml;
        const int step = std::max(1, N_gas / 32);
        for(int i = 0; i < N_gas && (int)idx.size() < 32; i += step) {
            if(P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
            const double dtime = get_particle_timestep_in_physical(i, P);
            if(!(dtime > 0.0)) {continue;}
            const double uold  = DMAX(norm.u_min, (double)CellP[i].InternalEnergy);
            const double rho_p = (double)CellP[i].Density * All.cf_a3inv;
            const double duh   = cool_compute_unsplit_du_hydro(i, P, CellP, dtime);
            if(!(rho_p > 0.0) || !std::isfinite(duh) || fabs(duh) > 2.0 * uold) {continue;}
#ifdef METALS
            const double z0 = DMAX(0.0, (double)P[i].Metallicity[0]);
#else
            const double z0 = 0.02;
#endif
            const double ne0 = DMAX(0.0, DMIN(2.0, (double)CellP[i].Ne));
            const double xraw[ML_COOL_IN_DIM] = {
                log(rho_p / norm.ref_rho),
                cool_u_to_xi(uold, norm.u_min),
                log((z0 + 1.0e-4) / 0.02),
                log((dtime + 1.0e-12) / norm.ref_dt),
                ne0,
                asinh(duh / uold)
            };
            double xin[ML_COOL_IN_DIM];
            bool in_box = true;
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
                if(!std::isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {in_box = false; break;}
            }
            if(!in_box) {continue;}
            double yout[2] = {0.0, 0.0};
            cool_mlp_eval_dev(cpar.data(), xin, yout);
            const double u_post = DMAX(norm.u_min, uold + duh);
            const double xi1    = cool_u_to_xi(u_post, norm.u_min) + yout[0];
            if(!std::isfinite(xi1) || !std::isfinite(yout[1])) {continue;}
            idx.push_back(i);
            u0v.push_back(uold);
            rhov.push_back((double)CellP[i].Density);
            dtv.push_back(dtime);
            ne0v.push_back(ne0);
            duhv.push_back(duh);
            u1_ml.push_back(cool_xi_to_u(xi1, norm.u_min));
            ne1_ml.push_back(DMAX(0.0, DMIN(1.5, yout[1])));
        }
        const int n_chk = (int)idx.size();
        if(n_chk > 0) {
            std::vector<double> u1_ex((size_t)n_chk, 0.0), ne1_ex((size_t)n_chk, 0.0);
            if(ml_cooling_eval_exact_batch(n_chk, idx.data(), u0v.data(), rhov.data(),
                                           dtv.data(), ne0v.data(), u1_ex.data(), ne1_ex.data(),
                                           nullptr, nullptr, duhv.data())) {
                for(int q = 0; q < n_chk; q++) {
                    const double e_xi = cool_u_to_xi(u1_ml[(size_t)q], norm.u_min) -
                                        cool_u_to_xi(u1_ex[(size_t)q], norm.u_min);
                    const double e_ne = ne1_ml[(size_t)q] - ne1_ex[(size_t)q];
                    if(std::isfinite(e_xi) && std::isfinite(e_ne)) {
                        loc_err[0] += e_xi * e_xi;
                        loc_err[1] += e_ne * e_ne;
                        loc_err[2] += 1.0;
                    }
                }
            } else {
                loc_err[3] = 1.0;
            }
        }
    }
    MPI_Allreduce(loc_err, glob_err, 4, MPI_DOUBLE, MPI_SUM, comm);
    if(glob_err[3] > 0.0 || !(glob_err[2] >= 4.0)) {return false;}
    const double rmse_x = sqrt(glob_err[0] / glob_err[2]);
    const double rmse_n = sqrt(glob_err[1] / glob_err[2]);
    return (rmse_x <= 1.5 * rmse_tol) && (rmse_n <= 0.08);
}
#endif /* COOLING */

} /* anonymous namespace */

void ml_op_cooling_set_mode(int mode)
{
    g_ml_cooling_op_mode_param = (mode == 1) ? 1 : 0;
    g_cool_ctx.mode            = g_ml_cooling_op_mode_param;
}

int ml_op_cooling_get_mode(void)
{
    return g_ml_cooling_op_mode_param;
}

bool ml_op_cooling_init(void)
{
    if(g_cool_ctx.op_id >= 0) {return true;}
    MlOperatorSpec op{};
    snprintf(op.name, sizeof(op.name), "ml_op_cooling_6d");
    op.n_slots            = 2;
    op.topology_invariant = 1;
    op.arch.in_dim        = ML_COOL_IN_DIM;
    op.arch.raw_out_dim   = ML_COOL_OUT_DIM;
    op.arch.val_target_dim  = ML_COOL_OUT_DIM;
    op.arch.grad_target_dim = 0;
    op.arch.head_kind     = ML_HEAD_VECTOR;
    op.arch.n_layers      = 3;
    op.arch.layers[0]     = {ML_LAYER_DENSE, ML_COOL_IN_DIM, ML_COOL_H_DIM, ML_ACT_TANH,   0, 0, 0, 0};
    op.arch.layers[1]     = {ML_LAYER_DENSE, ML_COOL_H_DIM,  ML_COOL_H_DIM, ML_ACT_TANH,   0, 0, 0, 0};
    op.arch.layers[2]     = {ML_LAYER_DENSE, ML_COOL_H_DIM,  ML_COOL_OUT_DIM, ML_ACT_LINEAR, 0, 0, 0, 0};
    op.loss               = {ML_LOSS_HUBER_ABS, 0.05, 0.0, 1.0, 0.0};
    op.opt                = {ML_OPT_ADAM, 0.005, 0.0, 10.0};
    op.gate               = {0.15, 0.30, 0.80, 2.0, 0.05};
    g_cool_ctx.op_id      = ml_engine_register_operator(op, false);
    g_cool_ctx.mode       = g_ml_cooling_op_mode_param;
    return (g_cool_ctx.op_id >= 0);
}

void ml_op_cooling_reset_published(void)
{
    g_cool_ctx.published_sa   = 0;
    g_cool_ctx.published_ss   = 0;
    g_cool_ctx.cooldown_steps = 0;
#ifdef COOLING
    ml_op_cooling_cancel_async();
#endif
}

void ml_op_cooling_finalize(void)
{
    if(g_cool_ctx.finalized) {return;}
    g_cool_ctx.finalized = 1;
    if(g_cool_ctx.d_ood_flag) {gizmo_gpu_free_device(g_cool_ctx.d_ood_flag); g_cool_ctx.d_ood_flag = nullptr;}
    if(g_cool_ctx.d_ood_map)  {gizmo_gpu_free_device(g_cool_ctx.d_ood_map);  g_cool_ctx.d_ood_map  = nullptr;}
    g_cool_ctx.d_buf_cap = 0;

    if(g_cool_ctx.mode != 0 || g_cool_ctx.stat_calls > 0ULL) {
        unsigned long long loc_s[4] = {
            (unsigned long long)g_cool_ctx.stat_calls,
            (unsigned long long)g_cool_ctx.stat_cells_tot,
            (unsigned long long)g_cool_ctx.stat_cells_ml,
            (unsigned long long)g_cool_ctx.stat_cells_ood
        };
        unsigned long long glob_s[4] = {0, 0, 0, 0};
        MPI_Allreduce(loc_s, glob_s, 4, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        double max_tr = 0.0, max_ev = 0.0;
        MPI_Allreduce(&g_cool_ctx.stat_train_ms, &max_tr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&g_cool_ctx.stat_eval_ms,  &max_ev, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(ThisTask == 0) {
            const double hit_pct = (glob_s[1] > 0ULL) ? (100.0 * (double)glob_s[2] / (double)glob_s[1]) : 0.0;
            printf("ML_OP_COOLING summary: mode=%d calls=%llu cells_tot=%llu cells_ml=%llu cells_ood=%llu "
                   "ml_hit=%.1f%% retrains=%d rmse=%.4f train_ms=%.2f eval_ms=%.2f\n",
                   g_cool_ctx.mode, glob_s[0], glob_s[1], glob_s[2], glob_s[3],
                   hit_pct, g_cool_ctx.retrains, g_cool_ctx.last_rmse, max_tr, max_ev);
            fflush(stdout);
        }
    }
}

#ifdef COOLING
bool ml_op_cooling_standalone_compile_supported(void)
{
    /* Exclude hidden-state, radiative-feedback, MHD Alfvén-limiter, and detailed diagnostic
     * output flags not yet represented in the 6D local input vector. */
#if defined(COOLING_SOLVE_IN_HOST_LIBRARY) || defined(COOL_MOLECFRAC_NONEQM) || \
    defined(RADTRANSFER) || defined(TWO_TEMPERATURE_PLASMA) || defined(GALSF_ISMDUSTCHEM_MODEL) || \
    (defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)) || \
    defined(SINK_THERMALFEEDBACK) || defined(GALSF_FB_FIRE_RT_HIIHEATING) || \
    defined(GALSF_FB_FIRE_RT_LOCALRAD) || defined(COOL_UVB_SELFSHIELD_LOCAL) || \
    defined(COSMIC_RAY_FLUID) || defined(GALSF_EFFECTIVE_EQS) || defined(GALSF_FB_TURNOFF_COOLING) || \
    defined(HYDRO_MULTIFLUID_DM) || defined(TRANSPORT_SUBCYCLE_COOLING) || defined(EOS_GENERAL) || \
    defined(ELASTIC_STATE_DEPENDENT_STRENGTH) || defined(MAGNETIC) || \
    defined(OUTPUT_COOLRATE_DETAIL) || defined(OUTPUT_MOLECULAR_FRACTION)
    return false;
#else
    return true;
#endif
}

bool ml_op_cooling_standalone_enabled(void)
{
    return (g_ml_cooling_op_mode_param == 1) && (All.ComovingIntegrationOn == 0) &&
           ml_op_cooling_standalone_compile_supported();
}

void ml_op_cooling_prepare_standalone_step(const int *d_map, const int *h_indices, int n_active)
{
    (void)d_map; (void)h_indices;
    if(!ml_op_cooling_standalone_enabled()) {return;}
    /* Collectively check previous step's global OOD rate to decide if online retrain is needed */
    long long loc_io[3] = {g_cool_ctx.prev_loc_tot, g_cool_ctx.prev_loc_ood, (long long)std::max(0, n_active)};
    long long glob_io[3] = {0, 0, 0};
    g_cool_ctx.prev_loc_tot = 0;
    g_cool_ctx.prev_loc_ood = 0;
    MPI_Allreduce(loc_io, glob_io, 3, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    if(g_cool_ctx.cooldown_steps > 0) {g_cool_ctx.cooldown_steps--;}

    /* Periodic exact in-place spot-check audit every 16 steps: retires drifted model even after retrain cap */
    if(g_cool_ctx.published_sa) {
        g_cool_ctx.steps_since_audit++;
        if(g_cool_ctx.steps_since_audit >= 16) {
            g_cool_ctx.steps_since_audit = 0;
            if(!cool_spotcheck_standalone_ok(MPI_COMM_WORLD, 0.040)) {
                g_cool_ctx.published_sa = 0;
                if(g_cool_ctx.retrains < 4) {g_cool_ctx.retrains++;}
            }
        }
    }

    if(g_cool_ctx.published_sa && g_cool_ctx.cooldown_steps == 0 &&
       glob_io[0] >= 512 && glob_io[1] * 5 > glob_io[0]) {
        g_cool_ctx.published_sa = 0;
        if(g_cool_ctx.retrains < 4) {g_cool_ctx.retrains++;}
    }
    /* Skip step 0 (before first hydro step populates DtInternalEnergy) so initial train spans real du_hydro */
    if(g_cool_ctx.published_sa || All.NumCurrentTiStep < 1 || glob_io[2] < 64 || g_cool_ctx.train_attempts >= 6) {return;}
    if(g_cool_ctx.cooldown_steps > 0) {return;}

    /* Sample across ALL local gas cells (0..N_gas-1) so one training pass covers every phase and
     * every adaptive timestep bin in the entire simulation (bounded to <= 6 training attempts total). */
    std::vector<int> all_gas;
    all_gas.reserve((size_t)std::max(1, N_gas));
    for(int i = 0; i < N_gas; i++) {
        if(P[i].Type == 0 && P[i].Mass > 0.0) {all_gas.push_back(i);}
    }
    long long dc = 0, rr = 0;
    ghost_exchange_topology_stamp(&dc, &rr);
    const uint64_t topo_ep = ml_engine_pack_topology_epoch(dc, rr);
    Kokkos::DefaultExecutionSpace ex_tr{};
    if(cool_train_impl(MPI_COMM_WORLD, topo_ep, &ex_tr, /*slot_id=*/0,
                       all_gas.empty() ? nullptr : all_gas.data(), (int)all_gas.size(),
                       /*dt_ref_hint=*/0.0, /*include_unsplit_hydro=*/true, /*rmse_tol=*/0.040)) {
        g_cool_ctx.cooldown_steps    = 10;
        g_cool_ctx.steps_since_audit = 0;
    } else {
        g_cool_ctx.cooldown_steps = 8;
    }
}

bool ml_op_cooling_apply_standalone_device(int *d_map, int n_active, int *n_ood_out)
{
    if(!ml_op_cooling_standalone_enabled() || !d_map || n_active <= 0 || !n_ood_out) {return false;}
    if(!gizmo_particle_storage_device_reads_in_place()) {return false;}
    *n_ood_out = n_active;
    if(!g_cool_ctx.published_sa || g_cool_ctx.op_id < 0) {return false;}

    const Kokkos::DefaultExecutionSpace exec{};

    const auto t0 = std::chrono::steady_clock::now();
    MlModelIdentity id_cl{};
    MlModelLease l_cl{};
    if(!ml_engine_get_published_identity(g_cool_ctx.op_id, 0, id_cl) ||
       !ml_engine_acquire_lease_pinned_raw(g_cool_ctx.op_id, 0, &exec, id_cl, l_cl, false) ||
       !l_cl.dev_params) {
        if(l_cl.active) {(void)ml_engine_release_lease_raw(l_cl, &exec);}
        return false;
    }

    if(n_active > g_cool_ctx.d_buf_cap) {
        if(g_cool_ctx.d_ood_flag) {gizmo_gpu_free_device(g_cool_ctx.d_ood_flag); g_cool_ctx.d_ood_flag = nullptr;}
        if(g_cool_ctx.d_ood_map)  {gizmo_gpu_free_device(g_cool_ctx.d_ood_map);  g_cool_ctx.d_ood_map  = nullptr;}
        g_cool_ctx.d_ood_flag = (uint8_t *)gizmo_gpu_alloc_device((size_t)n_active * sizeof(uint8_t), "ml_cool_ood_flag");
        g_cool_ctx.d_ood_map  = (int *)    gizmo_gpu_alloc_device((size_t)n_active * sizeof(int),     "ml_cool_ood_map");
        if(!g_cool_ctx.d_ood_flag || !g_cool_ctx.d_ood_map) {
            g_cool_ctx.d_buf_cap = 0;
            (void)ml_engine_release_lease_raw(l_cl, &exec);
            return false;
        }
        g_cool_ctx.d_buf_cap = n_active;
    }

    GIZMO_GPU_ENSURE_ALL_FRESH();
    const double *d_par = l_cl.dev_params;
    const MlCoolNormBox norm = g_cool_ctx.norm_sa;
    const struct EosTableView eos_tab = eos_tables_view();
    struct particle_data *kp = P;
    struct gas_cell_data *kc = CellP;
    uint8_t *d_ood = g_cool_ctx.d_ood_flag;
    int     *d_om  = g_cool_ctx.d_ood_map;

    Kokkos::parallel_for("ml_op_cooling_eval_gpu", Kokkos::RangePolicy<>(exec, 0, n_active),
        KOKKOS_LAMBDA(const int k) {
            const int i = d_map[k];
            const double dtime = get_particle_timestep_in_physical(i, kp);
            if(!(dtime > 0.0) || !(kc[i].Mass > 0.0) || kp[i].Type != 0) {
                d_ood[k] = 0u; /* native cooling is a no-op when dtime <= 0 */
                return;
            }
            const double uold = DMAX(norm.u_min, (double)kc[i].InternalEnergy);
            const double rho_p = (double)kc[i].Density * All.cf_a3inv;
            if(!(rho_p > 0.0) || !isfinite(uold) || !isfinite(rho_p)) {
                d_ood[k] = 1u; return;
            }
            const double duh = cool_compute_unsplit_du_hydro(i, kp, kc, dtime);
            if(!isfinite(duh) || fabs(duh) > 2.0 * uold) {
                d_ood[k] = 1u; return; /* strong shock heating/expansion -> exact native DoCooling() */
            }
#ifdef METALS
            const double z0 = DMAX(0.0, (double)kp[i].Metallicity[0]);
#else
            const double z0 = 0.02;
#endif
            const double ne0 = DMAX(0.0, DMIN(2.0, (double)kc[i].Ne));
            const double xraw[ML_COOL_IN_DIM] = {
                log(rho_p / norm.ref_rho),
                cool_u_to_xi(uold, norm.u_min),
                log((z0 + 1.0e-4) / 0.02),
                log((dtime + 1.0e-12) / norm.ref_dt),
                ne0,
                asinh(duh / uold)
            };
            double xin[ML_COOL_IN_DIM];
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
                if(!isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {
                    d_ood[k] = 1u; return;
                }
            }
            double yout[2] = {0.0, 0.0};
            cool_mlp_eval_dev(d_par, xin, yout);
            const double dxi     = yout[0];
            const double u_post  = DMAX(norm.u_min, uold + duh);
            const double xi_post = cool_u_to_xi(u_post, norm.u_min);
            const double xi1     = xi_post + dxi;
            if(!isfinite(yout[0]) || !isfinite(yout[1]) || fabs(dxi) > 12.0 || xi1 < -10.0 || xi1 > 25.0) {
                d_ood[k] = 1u; return;
            }
            const double unew = cool_xi_to_u(xi1, norm.u_min);
            const double ne1  = DMAX(0.0, DMIN(1.5, yout[1]));
            if(!isfinite(unew) || !(unew >= norm.u_min)) {
                d_ood[k] = 1u; return;
            }
            kc[i].InternalEnergy     = (MyFloat)unew;
            kc[i].InternalEnergyPred = (MyFloat)unew;
            /* Consistent ionization, neutral fraction, mean molecular weight, and temperature from predicted ne1 */
            const double yh_n  = yhelium(i, kp);
            const double mu_n  = (1.0 + 4.0 * yh_n) / (1.0 + yh_n + ne1);
            const double nH0_n = DMAX(0.0, DMIN(1.0, 1.0 - ne1));
            kc[i].Ne                  = (MyFloat)ne1;
            kc[i].MeanMolecularWeight = (MyFloat)mu_n;
            kc[i].HI                  = (MyFloat)nH0_n;
            kc[i].Temperature         = (MyFloat)kc[i].gas_temperature_from_u(unew);
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
            kc[i].u_anchor = (MyFloat)unew;
#endif
#ifndef COOLING_OPERATOR_SPLIT
            if(kc[i].CoolingIsOperatorSplitThisTimestep == 0) {kc[i].DtInternalEnergy = 0;}
#endif
            set_eos_pressure_impl(i, kp, kc, &eos_tab);
            d_ood[k] = 0u;
        });

    int n_ood = 0;
    Kokkos::parallel_scan("ml_op_cooling_compact_ood", Kokkos::RangePolicy<>(exec, 0, n_active),
        KOKKOS_LAMBDA(const int k, int &update, const bool final_pass) {
            const int is_o = (d_ood[k] != 0u) ? 1 : 0;
            if(final_pass && is_o) {d_om[update] = d_map[k];}
            update += is_o;
        }, n_ood);
    if(n_ood > 0) {
        Kokkos::parallel_for("ml_op_cooling_copy_ood", Kokkos::RangePolicy<>(exec, 0, n_ood),
            KOKKOS_LAMBDA(const int k) {d_map[k] = d_om[k];});
    }
    exec.fence("ml_op_cooling_eval_done");
    (void)ml_engine_release_lease_raw(l_cl, &exec);

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_cool_ctx.stat_calls++;
    g_cool_ctx.stat_cells_tot += (uint64_t)n_active;
    g_cool_ctx.stat_cells_ood += (uint64_t)n_ood;
    g_cool_ctx.stat_cells_ml  += (uint64_t)(n_active - n_ood);
    g_cool_ctx.stat_eval_ms   += ms;
    g_cool_ctx.prev_loc_tot   += (long long)n_active;
    g_cool_ctx.prev_loc_ood   += (long long)n_ood;
    *n_ood_out = n_ood;
    return true;
}

bool ml_op_cooling_apply_standalone_host(int *h_indices, int n_active, int *n_ood_out)
{
    if(!ml_op_cooling_standalone_enabled() || !h_indices || n_active <= 0 || !n_ood_out) {return false;}
    *n_ood_out = n_active;
    if(!g_cool_ctx.published_sa || g_cool_ctx.op_id < 0) {return false;}

    const auto t0 = std::chrono::steady_clock::now();
    MlModelIdentity id_cl{};
    MlModelLease l_cl{};
    if(!ml_engine_get_published_identity(g_cool_ctx.op_id, 0, id_cl) ||
       !ml_engine_acquire_lease_pinned_raw(g_cool_ctx.op_id, 0, nullptr, id_cl, l_cl, true)) {
        return false;
    }
    std::vector<double> cpar(l_cl.arch.n_params, 0.0);
    const bool got_p = ml_engine_copy_leased_params_host(l_cl, cpar.data(), l_cl.arch.n_params);
    (void)ml_engine_release_lease_raw(l_cl, nullptr);
    if(!got_p) {return false;}

    const MlCoolNormBox norm = g_cool_ctx.norm_sa;
    const struct EosTableView eos_tab = eos_tables_view();
    std::vector<uint8_t> is_ood((size_t)n_active, 0u);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_active >= 64)
#endif
    for(int k = 0; k < n_active; k++) {
        const int i = h_indices[k];
        const double dtime = get_particle_timestep_in_physical(i, P);
        if(!(dtime > 0.0) || !(CellP[i].Mass > 0.0) || P[i].Type != 0) {
            is_ood[(size_t)k] = 0u; continue;
        }
        const double uold = DMAX(norm.u_min, (double)CellP[i].InternalEnergy);
        const double rho_p = (double)CellP[i].Density * All.cf_a3inv;
        if(!(rho_p > 0.0) || !std::isfinite(uold) || !std::isfinite(rho_p)) {
            is_ood[(size_t)k] = 1u; continue;
        }
        const double duh = cool_compute_unsplit_du_hydro(i, P, CellP, dtime);
        if(!std::isfinite(duh) || fabs(duh) > 2.0 * uold) {
            is_ood[(size_t)k] = 1u; continue;
        }
#ifdef METALS
        const double z0 = DMAX(0.0, (double)P[i].Metallicity[0]);
#else
        const double z0 = 0.02;
#endif
        const double ne0 = DMAX(0.0, DMIN(2.0, (double)CellP[i].Ne));
        const double xraw[ML_COOL_IN_DIM] = {
            log(rho_p / norm.ref_rho),
            cool_u_to_xi(uold, norm.u_min),
            log((z0 + 1.0e-4) / 0.02),
            log((dtime + 1.0e-12) / norm.ref_dt),
            ne0,
            asinh(duh / uold)
        };
        double xin[ML_COOL_IN_DIM];
        bool in_box = true;
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {
            xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
            if(!std::isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {in_box = false; break;}
        }
        if(!in_box) {is_ood[(size_t)k] = 1u; continue;}
        double yout[2] = {0.0, 0.0};
        cool_mlp_eval_dev(cpar.data(), xin, yout);
        const double dxi     = yout[0];
        const double u_post  = DMAX(norm.u_min, uold + duh);
        const double xi_post = cool_u_to_xi(u_post, norm.u_min);
        const double xi1     = xi_post + dxi;
        if(!std::isfinite(yout[0]) || !std::isfinite(yout[1]) || fabs(dxi) > 12.0 || xi1 < -10.0 || xi1 > 25.0) {
            is_ood[(size_t)k] = 1u; continue;
        }
        const double unew = cool_xi_to_u(xi1, norm.u_min);
        const double ne1  = DMAX(0.0, DMIN(1.5, yout[1]));
        if(!std::isfinite(unew) || !(unew >= norm.u_min)) {
            is_ood[(size_t)k] = 1u; continue;
        }
        CellP[i].InternalEnergy     = (MyFloat)unew;
        CellP[i].InternalEnergyPred = (MyFloat)unew;
        const double yh_n  = yhelium(i, P);
        const double mu_n  = (1.0 + 4.0 * yh_n) / (1.0 + yh_n + ne1);
        const double nH0_n = DMAX(0.0, DMIN(1.0, 1.0 - ne1));
        CellP[i].Ne                  = (MyFloat)ne1;
        CellP[i].MeanMolecularWeight = (MyFloat)mu_n;
        CellP[i].HI                  = (MyFloat)nH0_n;
        CellP[i].Temperature         = (MyFloat)CellP[i].gas_temperature_from_u(unew);
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
        CellP[i].u_anchor = (MyFloat)unew;
#endif
#ifndef COOLING_OPERATOR_SPLIT
        if(CellP[i].CoolingIsOperatorSplitThisTimestep == 0) {CellP[i].DtInternalEnergy = 0;}
#endif
        set_eos_pressure_impl(i, P, CellP, &eos_tab);
#ifdef OUTPUT_ENERGY_STEP_TRACE
        ledger_add(LEDGER_E_COOL, P[i].Mass * (unew - uold - duh), P[i].ID);
#endif
        is_ood[(size_t)k] = 0u;
    }

    int n_ood = 0;
    for(int k = 0; k < n_active; k++) {
        if(is_ood[(size_t)k]) {h_indices[n_ood++] = h_indices[k];}
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_cool_ctx.stat_calls++;
    g_cool_ctx.stat_cells_tot += (uint64_t)n_active;
    g_cool_ctx.stat_cells_ood += (uint64_t)n_ood;
    g_cool_ctx.stat_cells_ml  += (uint64_t)(n_active - n_ood);
    g_cool_ctx.stat_eval_ms   += ms;
    g_cool_ctx.prev_loc_tot   += (long long)n_active;
    g_cool_ctx.prev_loc_ood   += (long long)n_ood;
    *n_ood_out = n_ood;
    return true;
}

bool ml_op_cooling_train_on_cells(MPI_Comm comm, uint64_t topo_epoch,
                                  void *fg_exec_opaque,
                                  const int *cell_indices, int n_cells,
                                  double dt_ref)
{
    Kokkos::DefaultExecutionSpace *fg_exec = static_cast<Kokkos::DefaultExecutionSpace *>(fg_exec_opaque);
    return cool_train_impl(comm, topo_epoch, fg_exec, /*slot_id=*/1, cell_indices, n_cells,
                           std::max(1.0e-6, dt_ref), /*include_unsplit_hydro=*/false,
                           /*rmse_tol=*/0.05);
}

void ml_op_cooling_cancel_async(void)
{
    if(ThisTask == 0 && g_cool_ctx.op_id >= 0) {
        (void)ml_engine_dag_cancel(g_cool_ctx.op_id, 1, 0ULL);
    }
    g_cool_ctx.async_ss_pending  = 0;
    g_cool_ctx.async_ss_tgen     = 0ULL;
    g_cool_ctx.async_ss_dag_tok  = 0ULL;
    g_cool_ctx.async_ss_req_tok  = 0LL;
    g_cool_ctx.async_ss_val_recs.clear();
}

bool ml_op_cooling_slot1_busy_collective(MPI_Comm comm)
{
    int busy = 0;
    if(ThisTask == 0 && g_cool_ctx.op_id >= 0) {
        (void)ml_engine_dag_cancel(g_cool_ctx.op_id, 1, 0ULL);
        MlDagSlotStatus st{};
        if(ml_engine_dag_get_slot_status(g_cool_ctx.op_id, 1, st) &&
           ml_dag_slot_has_pending_work(st)) {
            busy = 1;
        }
    }
    MPI_Bcast(&busy, 1, MPI_INT, 0, comm);
    return busy != 0;
}

bool ml_op_cooling_is_ss_published(void)
{
    return g_cool_ctx.published_ss != 0;
}

bool ml_op_cooling_submit_async_on_cells(MPI_Comm comm, uint64_t topo_epoch,
                                         const int *cell_indices, int n_cells,
                                         double dt_ref, int64_t req_tok)
{
    if(g_cool_ctx.op_id < 0) {
        if(!ml_op_cooling_init()) {return false;}
    }
    const auto t0 = std::chrono::steady_clock::now();
    ml_op_cooling_cancel_async();

    MlCoolNormBox box{};
    std::vector<double> all_s;
    int tot_d = 0;
    if(!cool_build_samples_collective(comm, cell_indices, n_cells, std::max(1.0e-6, dt_ref),
                                      /*include_unsplit_hydro=*/false, box, all_s, tot_d)) {
        return false;
    }

    int st_ok = ml_engine_set_slot_owner(g_cool_ctx.op_id, 1, 0) ? 1 : 0;
    uint64_t tgen = 0ULL;
    uint64_t dag_tok = 0ULL;
    std::vector<double> val_recs;
    if(st_ok && ThisTask == 0) {
        try {
            const int n_sam = tot_d / 9;
            const uint64_t pgen = cool_prev_gen(g_cool_ctx.op_id, 1);
            const uint64_t seed_tok = (uint64_t)req_tok ^ (pgen << 1);
            MlModelMeta mm{};
            mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 5.0;
            mm.topology_epoch = topo_epoch; mm.ti_ref = req_tok;
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {mm.in_min[d] = -1.25; mm.in_max[d] = 1.25;}
            if(n_sam < 48) {
                st_ok = 0;
            } else {
                std::vector<int> perm((size_t)n_sam);
                for(int k = 0; k < n_sam; k++) {perm[(size_t)k] = k;}
                uint64_t rng_s = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n_sam ^ (seed_tok << 1);
                for(int k = n_sam - 1; k > 0; k--) {
                    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
                    const int j = (int)((rng_s * 0x2545F4914F6CDD1DULL) % (uint64_t)(k + 1));
                    std::swap(perm[(size_t)k], perm[(size_t)j]);
                }
                const int stride_g = (n_sam > 2400) ? (n_sam / 2400) : 1;
                std::vector<double> recs;
                std::vector<uint64_t> keys;
                int idx_seen = 0;
                for(int p = 0; p < n_sam; p += stride_g) {
                    const int k = perm[(size_t)p];
                    if((idx_seen++ % 7) == 0) {
                        for(int j = 0; j < 9; j++) {val_recs.push_back(all_s[(size_t)(9 * k + j)]);}
                        continue;
                    }
                    for(int j = 0; j < 9; j++) {recs.push_back(all_s[(size_t)(9 * k + j)]);}
                    keys.push_back((uint64_t)(k + 1));
                }
                MlDagRequest dreq{};
                dreq.topology_epoch = topo_epoch;
                dreq.split_seed     = 0x6a09e667f3bcc908ULL ^ (pgen << 3) ^ seed_tok;
                dreq.total_steps    = 2000;
                dreq.quantum_steps  = 50;
                dreq.priority       = 3.0;
                dreq.warm_start     = 0;
                dreq.local_only     = 0;
                dreq.n_aux          = 0u;
                dreq.meta           = mm;
                if(keys.size() < 32u || val_recs.size() < 9u ||
                   !ml_engine_stage_samples_host(g_cool_ctx.op_id, 1, recs.data(), keys.data(), nullptr, (int)keys.size(), false)) {
                    st_ok = 0;
                } else {
                    dag_tok = ml_engine_dag_submit(g_cool_ctx.op_id, 1, dreq);
                    if(dag_tok == 0ULL) {st_ok = 0;}
                    else {tgen = pgen + 1ULL;}
                }
            }
        } catch(...) {
            st_ok = 0;
        }
    }
    int st_all = 0;
    MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
    MPI_Bcast(&tgen, 1, MPI_UINT64_T, 0, comm);
    MPI_Bcast(&dag_tok, 1, MPI_UINT64_T, 0, comm);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_cool_ctx.stat_train_ms += ms;
    if(!st_all || tgen == 0ULL) {
        ml_op_cooling_cancel_async();
        return false;
    }
    g_cool_ctx.async_ss_pending  = 1;
    g_cool_ctx.async_ss_tgen     = tgen;
    g_cool_ctx.async_ss_dag_tok  = dag_tok;
    g_cool_ctx.async_ss_req_tok  = req_tok;
    g_cool_ctx.async_ss_rmse_tol = 0.05;
    g_cool_ctx.async_ss_box      = box;
    if(ThisTask == 0) {g_cool_ctx.async_ss_val_recs.swap(val_recs);}
    return true;
}

int ml_op_cooling_poll_certify_async(MPI_Comm comm)
{
    if(!g_cool_ctx.async_ss_pending) {
        return g_cool_ctx.published_ss ? 1 : -1;
    }
    if(g_cool_ctx.op_id < 0) {
        ml_op_cooling_cancel_async();
        return -1;
    }

    int pub_loc = 0;
    MlModelIdentity id_chk{};
    MlModelLease l_chk{};
    if(ml_engine_get_published_identity(g_cool_ctx.op_id, 1, id_chk) &&
       id_chk.generation >= g_cool_ctx.async_ss_tgen &&
       ml_engine_acquire_lease_pinned_raw(g_cool_ctx.op_id, 1, nullptr, id_chk, l_chk, true)) {
        if(l_chk.meta.ti_ref == g_cool_ctx.async_ss_req_tok) {pub_loc = 1;}
        (void)ml_engine_release_lease_raw(l_chk, nullptr);
    }
    int pub_all = 0;
    MPI_Allreduce(&pub_loc, &pub_all, 1, MPI_INT, MPI_LAND, comm);
    if(!pub_all) {
        int inflight = 0;
        if(ThisTask == 0) {
            MlDagSlotStatus st{};
            const bool have_st = ml_engine_dag_get_slot_status(g_cool_ctx.op_id, 1, st);
            if((have_st && ml_dag_slot_has_pending_work(st, g_cool_ctx.async_ss_dag_tok)) ||
               ml_engine_has_staged_publish()) {
                inflight = 1;
            }
        }
        MPI_Bcast(&inflight, 1, MPI_INT, 0, comm);
        if(inflight) {return 0;}
        ml_op_cooling_cancel_async();
        g_cool_ctx.published_ss = 0;
        return -1;
    }

    /* Published with exact matching req_tok: run held-out physical xi1 & ne1 certification on Rank 0 */
    const auto t0 = std::chrono::steady_clock::now();
    int acc_ok = 1;
    double rmse_val = 1.0, rmse_ne = 1.0;
    if(ThisTask == 0) {
        MlModelLease l_val{};
        try {
            MlOperatorSpec sp_chk{};
            if(!g_cool_ctx.async_ss_val_recs.empty() &&
               ml_engine_get_operator_spec(g_cool_ctx.op_id, sp_chk) &&
               ml_engine_get_published_identity(g_cool_ctx.op_id, 1, id_chk) &&
               ml_engine_acquire_lease_pinned_raw(g_cool_ctx.op_id, 1, nullptr, id_chk, l_val, true) &&
               l_val.meta.ti_ref == g_cool_ctx.async_ss_req_tok) {
                std::vector<double> cpar(l_val.arch.n_params, 0.0);
                if(ml_engine_copy_leased_params_host(l_val, cpar.data(), l_val.arch.n_params)) {
                    const int n_v_tot = (int)(g_cool_ctx.async_ss_val_recs.size() / 9u);
                    double sq_err = 0.0, sq_ne = 0.0;
                    int n_v = 0;
                    for(int q = 0; q < n_v_tot; q++) {
                        const double *r9 = &g_cool_ctx.async_ss_val_recs[(size_t)(9 * q)];
                        double yo[2] = {0.0, 0.0}, aa[ML_MAX_WIDTH], ab[ML_MAX_WIDTH];
                        ml_eval_forward(sp_chk.arch, cpar.data(), nullptr, r9, yo, aa, ab);
                        const double e  = yo[0] - r9[6];
                        const double en = yo[1] - r9[7];
                        if(std::isfinite(e) && std::isfinite(en)) {sq_err += e * e; sq_ne += en * en; n_v++;}
                        else {acc_ok = 0; break;}
                    }
                    rmse_val = (n_v > 0) ? sqrt(sq_err / (double)n_v) : 1.0;
                    rmse_ne  = (n_v > 0) ? sqrt(sq_ne  / (double)n_v) : 1.0;
                    if(!(n_v > 0) || !(rmse_val <= g_cool_ctx.async_ss_rmse_tol) || !(rmse_ne <= 0.05)) {acc_ok = 0;}
                    printf("ML_OP_COOLING async trained slot=1 val_n=%d rmse_xi1=%.4f rmse_ne1=%.4f tol=%.3f ok=%d\n",
                           n_v, rmse_val, rmse_ne, g_cool_ctx.async_ss_rmse_tol, acc_ok);
                    fflush(stdout);
                } else {acc_ok = 0;}
            } else {acc_ok = 0;}
        } catch(...) {
            acc_ok = 0;
        }
        if(l_val.active) {(void)ml_engine_release_lease_raw(l_val, nullptr);}
    }
    MPI_Bcast(&acc_ok, 1, MPI_INT, 0, comm);
    MPI_Bcast(&rmse_val, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&rmse_ne, 1, MPI_DOUBLE, 0, comm);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_cool_ctx.stat_train_ms += ms;
    g_cool_ctx.train_attempts++;
    g_cool_ctx.last_rmse    = rmse_val;
    g_cool_ctx.last_rmse_ne = rmse_ne;
    g_cool_ctx.async_ss_pending = 0;
    g_cool_ctx.async_ss_tgen    = 0ULL;
    g_cool_ctx.async_ss_dag_tok = 0ULL;
    g_cool_ctx.async_ss_req_tok = 0LL;
    g_cool_ctx.async_ss_val_recs.clear();
    if(!acc_ok) {
        g_cool_ctx.published_ss = 0;
        return -1;
    }
    g_cool_ctx.norm_ss      = g_cool_ctx.async_ss_box;
    g_cool_ctx.published_ss = 1;
    return 1;
}

bool ml_op_cooling_eval_strang_batch(bool use_neural,
                                     const int *p_idx, int ng,
                                     const double *u0_g, const double *u_adiab_g,
                                     double dt_w, double gamma_gas,
                                     double *u1_out, double *duc_out, double *ne1_out,
                                     const double *rho0_override_opt,
                                     const double *ne0_override_opt)
{
    if(ng <= 0) {return true;}
    const double u_min = std::max(1.0e-30, (double)All.MinEgySpec);
    const double inv_gam1 = 1.0 / (gamma_gas - 1.0);
    std::vector<double> rho0((size_t)ng, 1.0), ne0((size_t)ng, 0.0);
    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        rho0[(size_t)g] = std::max(1.0e-30, rho0_override_opt ? rho0_override_opt[g] : (double)CellP[i].Density);
        ne0[(size_t)g]  = std::max(0.0,     ne0_override_opt  ? ne0_override_opt[g]  : (double)CellP[i].Ne);
    }

    if(!use_neural) {
        /* Classical M2: 8-substep multiplicative Strang-split exact native DoCooling() + adiabatic PdV */
        const int n_csub = 8;
        const double dt_sub = dt_w / (double)n_csub;
        std::vector<double> u_cur((size_t)ng), ne_cur = ne0, rho_mid((size_t)ng), dt_v((size_t)ng, dt_sub);
        std::vector<double> u_nxt((size_t)ng), ne_nxt((size_t)ng), f_pdv_half((size_t)ng), ratio_v((size_t)ng);
        std::vector<double> dq_cool((size_t)ng, 0.0);
        for(int g = 0; g < ng; g++) {
            const double u0s = std::max(u_min, u0_g[g]);
            const double uas = std::max(u_min, u_adiab_g[g]);
            const double ratio = std::max(0.1, std::min(10.0, uas / u0s));
            u_cur[(size_t)g]      = u0s;
            ratio_v[(size_t)g]    = ratio;
            f_pdv_half[(size_t)g] = pow(ratio, 0.5 / (double)n_csub);
        }
        for(int s = 0; s < n_csub; s++) {
            const double frac = ((double)s + 0.5) / (double)n_csub;
            for(int g = 0; g < ng; g++) {
                u_cur[(size_t)g]   = std::max(u_min, u_cur[(size_t)g] * f_pdv_half[(size_t)g]);
                rho_mid[(size_t)g] = rho0[(size_t)g] * pow(ratio_v[(size_t)g], frac * inv_gam1);
            }
            if(!ml_cooling_eval_exact_batch(ng, p_idx, u_cur.data(), rho_mid.data(),
                                            dt_v.data(), ne_cur.data(), u_nxt.data(), ne_nxt.data(),
                                            nullptr, nullptr, nullptr)) {
                return false;
            }
            for(int g = 0; g < ng; g++) {
                dq_cool[(size_t)g] += (u_nxt[(size_t)g] - u_cur[(size_t)g]);
                u_cur[(size_t)g]    = std::max(u_min, u_nxt[(size_t)g] * f_pdv_half[(size_t)g]);
                ne_cur[(size_t)g]   = ne_nxt[(size_t)g];
            }
        }
        for(int g = 0; g < ng; g++) {
            u1_out[g]  = u_cur[(size_t)g];
            duc_out[g] = dq_cool[(size_t)g];
            ne1_out[g] = ne_cur[(size_t)g];
        }
        return true;
    }

    /* Neural M1: 4-substep multiplicative Strang-split O(1) Engine 1 `ml_op_cooling_6d` (slot 1) + per-cell OOD fallback */
    MlModelIdentity id_cl{};
    MlModelLease l_cl{};
    bool has_cl = (g_cool_ctx.op_id >= 0 && g_cool_ctx.published_ss &&
                   ml_engine_get_published_identity(g_cool_ctx.op_id, 1, id_cl) &&
                   ml_engine_acquire_lease_pinned_raw(g_cool_ctx.op_id, 1, nullptr, id_cl, l_cl, true));
    std::vector<double> cl_par;
    if(has_cl) {
        cl_par.assign(l_cl.arch.n_params, 0.0);
        if(!ml_engine_copy_leased_params_host(l_cl, cl_par.data(), l_cl.arch.n_params)) {has_cl = false;}
    }
    if(l_cl.active) {(void)ml_engine_release_lease_raw(l_cl, nullptr);}

    const MlCoolNormBox norm = g_cool_ctx.norm_ss;
    const int n_nsub = 4;
    const double dt_sub = dt_w / (double)n_nsub;
    const double l_dt = log((dt_sub + 1.0e-12) / std::max(1.0e-12, norm.ref_dt));
    std::vector<double> u_cur((size_t)ng), ne_cur((size_t)ng), f_pdv_half((size_t)ng), ratio_v((size_t)ng);
    std::vector<double> dq_cool((size_t)ng, 0.0);
    for(int g = 0; g < ng; g++) {
        const double u0s = std::max(u_min, u0_g[g]);
        const double uas = std::max(u_min, u_adiab_g[g]);
        const double ratio = std::max(0.1, std::min(10.0, uas / u0s));
        u_cur[(size_t)g]      = u0s;
        ne_cur[(size_t)g]     = ne0[(size_t)g];
        ratio_v[(size_t)g]    = ratio;
        f_pdv_half[(size_t)g] = pow(ratio, 0.5 / (double)n_nsub);
    }

    for(int sub = 0; sub < n_nsub; sub++) {
        const double frac = ((double)sub + 0.5) / (double)n_nsub;
        std::vector<uint8_t> is_ood((size_t)ng, 0u);
        std::vector<double> u_half((size_t)ng), rho_m((size_t)ng);
        for(int g = 0; g < ng; g++) {
            u_half[(size_t)g] = std::max(u_min, u_cur[(size_t)g] * f_pdv_half[(size_t)g]);
            rho_m[(size_t)g]  = rho0[(size_t)g] * pow(ratio_v[(size_t)g], frac * inv_gam1);
        }
        if(has_cl && !cl_par.empty()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(ng >= 64)
#endif
            for(int g = 0; g < ng; g++) {
                const int i = p_idx[g];
                const double xi_in = cool_u_to_xi(u_half[(size_t)g], u_min);
                const double rho_p = rho_m[(size_t)g] * All.cf_a3inv;
#ifdef METALS
                const double z0 = std::max(0.0, (double)P[i].Metallicity[0]);
#else
                const double z0 = 0.02;
#endif
                const double xraw[ML_COOL_IN_DIM] = {
                    log(rho_p / std::max(1.0e-30, norm.ref_rho)),
                    xi_in,
                    log((z0 + 1.0e-4) / 0.02),
                    l_dt,
                    ne_cur[(size_t)g],
                    0.0
                };
                double xin[ML_COOL_IN_DIM];
                bool in_box = true;
                for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                    xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
                    if(!std::isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {in_box = false; break;}
                }
                if(!in_box) {is_ood[(size_t)g] = 1u; continue;}
                double yout[2] = {0.0, 0.0};
                cool_mlp_eval_dev(cl_par.data(), xin, yout);
                const double dxi   = yout[0];
                const double xi1   = xi_in + dxi;
                if(!std::isfinite(yout[0]) || !std::isfinite(yout[1]) || fabs(dxi) > 12.0 || xi1 < -10.0 || xi1 > 25.0) {
                    is_ood[(size_t)g] = 1u; continue;
                }
                const double u_cooled = cool_xi_to_u(xi1, u_min);
                dq_cool[(size_t)g] += (u_cooled - u_half[(size_t)g]);
                u_cur[(size_t)g]    = std::max(u_min, u_cooled * f_pdv_half[(size_t)g]);
                ne_cur[(size_t)g]   = std::max(0.0, std::min(1.5, yout[1]));
            }
        } else {
            std::fill(is_ood.begin(), is_ood.end(), 1u);
        }

        std::vector<int> ood_g;
        for(int g = 0; g < ng; g++) {if(is_ood[(size_t)g]) {ood_g.push_back(g);}}
        if(!ood_g.empty()) {
            const int no = (int)ood_g.size();
            std::vector<int> oi((size_t)no);
            std::vector<double> ou((size_t)no), orho((size_t)no), odt((size_t)no, dt_sub), one((size_t)no);
            std::vector<double> ou1((size_t)no), one1((size_t)no);
            for(int q = 0; q < no; q++) {
                const int g = ood_g[(size_t)q];
                oi[(size_t)q]   = p_idx[g];
                ou[(size_t)q]   = u_half[(size_t)g];
                orho[(size_t)q] = rho_m[(size_t)g];
                one[(size_t)q]  = ne_cur[(size_t)g];
            }
            if(!ml_cooling_eval_exact_batch(no, oi.data(), ou.data(), orho.data(), odt.data(), one.data(),
                                            ou1.data(), one1.data(), nullptr, nullptr, nullptr)) {
                return false;
            }
            for(int q = 0; q < no; q++) {
                const int g = ood_g[(size_t)q];
                dq_cool[(size_t)g] += (ou1[(size_t)q] - u_half[(size_t)g]);
                u_cur[(size_t)g]    = std::max(u_min, ou1[(size_t)q] * f_pdv_half[(size_t)g]);
                ne_cur[(size_t)g]   = one1[(size_t)q];
            }
        }
    }
    for(int g = 0; g < ng; g++) {
        u1_out[g]  = u_cur[(size_t)g];
        duc_out[g] = dq_cool[(size_t)g];
        ne1_out[g] = ne_cur[(size_t)g];
    }
    return true;
}
#endif /* COOLING */

#endif /* ML_NEURAL_POTENTIAL */
