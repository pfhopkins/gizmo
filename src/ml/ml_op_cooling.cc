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

constexpr int    ML_COOL_IN_DIM     = 9;
constexpr int    ML_COOL_H_DIM      = 26; /* 9->26->26->3 = 1,043 params -> fits 24 KB Engine 1 L1 smem coop-warp fast path */
constexpr int    ML_COOL_OUT_DIM    = 3;
constexpr int    ML_COOL_REC_STRIDE = ML_COOL_IN_DIM + ML_COOL_OUT_DIM + 1; /* 13 <= ML_MAX_ONLINE_SAMPLE_STRIDE (16) */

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

/* Inline register-only 9->26->26->3 (1,043 params) tanh-tanh-linear forward evaluation matching ml_eval_forward() */
KOKKOS_INLINE_FUNCTION
void cool_mlp_eval_dev(const double *par, const double xin[ML_COOL_IN_DIM], double yout[ML_COOL_OUT_DIM])
{
    /* Layer 0: W0 [26 x 9] + b0 [26] = 260 params */
    double h0[ML_COOL_H_DIM];
    const double *w0 = par;
    const double *b0 = w0 + ML_COOL_H_DIM * ML_COOL_IN_DIM;
    for(int o = 0; o < ML_COOL_H_DIM; o++) {
        double s = b0[o];
        const double *row = w0 + o * ML_COOL_IN_DIM;
        for(int k = 0; k < ML_COOL_IN_DIM; k++) {s += row[k] * xin[k];}
        h0[o] = tanh(s);
    }
    /* Layer 1: W1 [26 x 26] + b1 [26] = 702 params */
    double h1[ML_COOL_H_DIM];
    const double *w1 = b0 + ML_COOL_H_DIM;
    const double *b1 = w1 + ML_COOL_H_DIM * ML_COOL_H_DIM;
    for(int o = 0; o < ML_COOL_H_DIM; o++) {
        double s = b1[o];
        const double *row = w1 + o * ML_COOL_H_DIM;
        for(int k = 0; k < ML_COOL_H_DIM; k++) {s += row[k] * h0[k];}
        h1[o] = tanh(s);
    }
    /* Layer 2: W2 [3 x 26] + b2 [3] = 81 params (total = 1,043 <= ML_MAX_ONLINE_PARAMS) */
    const double *w2 = b1 + ML_COOL_H_DIM;
    const double *b2 = w2 + ML_COOL_OUT_DIM * ML_COOL_H_DIM;
    for(int o = 0; o < ML_COOL_OUT_DIM; o++) {
        double s = b2[o];
        const double *row = w2 + o * ML_COOL_H_DIM;
        for(int k = 0; k < ML_COOL_H_DIM; k++) {s += row[k] * h1[k];}
        yout[o] = s;
    }
}

/* Magnetic synchrotron energy density feature: log(U_mag_ev + 1e-20), matching cooling.cc:4864.
 * When ml_cooling_eval_exact_batch() perturbs c_tmp.Density by rho_scale at fixed c_tmp.BPred,
 * Bfield_microGauss() = BPred * Density / Mass scales linearly with rho_scale; passing rho_scale
 * keeps the training feature exact with respect to what DoCooling() evaluates. */
KOKKOS_INLINE_FUNCTION
double cool_feat_log_umag(int i, const struct gas_cell_data *kc, double rho_scale = 1.0)
{
#ifdef MAGNETIC
    const double b_muG = (double)kc[i].Bfield_microGauss() * rho_scale;
    const double u_ev  = 0.0248342 * b_muG * b_muG;
    return (isfinite(u_ev) && u_ev >= 0.0) ? log(u_ev + 1.0e-20) : log(1.0e-20);
#else
    (void)i; (void)kc; (void)rho_scale;
    return 0.0;
#endif
}

/* Long-range FIRE-3 stellar FUV (photoelectric) and EUV (photoionization) flux features kept separate */
KOKKOS_INLINE_FUNCTION
double cool_feat_log_radflux_uv(int i, const struct gas_cell_data *kc)
{
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    const double fuv = DMAX(0.0, (double)kc[i].Rad_Flux_UV);
    return isfinite(fuv) ? log(fuv + 1.0e-20) : log(1.0e-20);
#else
    (void)i; (void)kc;
    return 0.0;
#endif
}

KOKKOS_INLINE_FUNCTION
double cool_feat_log_radflux_euv(int i, const struct gas_cell_data *kc)
{
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    const double feuv = DMAX(0.0, (double)kc[i].Rad_Flux_EUV);
    return isfinite(feuv) ? log(feuv + 1.0e-20) : log(1.0e-20);
#else
    (void)i; (void)kc;
    return 0.0;
#endif
}
#endif /* COOLING */

struct MlCoolNormBox {
    double ref_rho;
    double ref_dt;
    double u_min;
    double ref_gJH0;
    double ref_atime;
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
    double    last_rmse_hi   = 1.0;
    MlCoolNormBox norm_sa{};
    MlCoolNormBox norm_ss{};

    /* Persistent device scratch buffers for GPU standalone compaction (0 bytes in P/CellP) */
    uint8_t  *d_ood_flag     = nullptr;
    int      *d_ood_map      = nullptr;
    double   *d_pre_tnh      = nullptr; /* 3 doubles/cell [T_pre, ne_pre, hi_pre] for 2-half-step H2 update */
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

/* Single-source-of-truth per-cell OOD trigger for discrete feedback, shock-debit, and cold/molecular H2 states */
KOKKOS_INLINE_FUNCTION
bool cool_cell_has_discrete_fb_ood(int i, const struct gas_cell_data *kc)
{
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
    if(kc[i].DelayTimeHII != 0) {return true;}
#endif
#ifdef SINK_THERMALFEEDBACK
    if(kc[i].Injected_Sink_Energy != 0) {return true;}
#endif
#ifdef GALSF_FB_TURNOFF_COOLING
    if(kc[i].DelayTimeCoolingSNe > 0) {return true;}
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
    if(kc[i].CRShock.available(All.Ti_Current) > 0.) {return true;}
#endif
#if defined(COOL_MOLECFRAC_NONEQM) || defined(OUTPUT_MOLECULAR_FRACTION)
    /* Route cold/molecular cells (<2500 K or f_mol > 1e-3) to exact native DoCooling + 2-half-step H2 network */
    if((double)kc[i].MolecularMassFraction > 1.0e-3 ||
       (double)kc[i].gas_temperature_from_u((double)kc[i].InternalEnergy) < 2500.0) {return true;}
#endif
    (void)i; (void)kc;
    return false;
}

/* Compute limited unsplit hydro work du_hydro [code units] matching cooling.cc:2306-2327 */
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
        const double u_gm1 = ((double)kc[i].gamma_eos_value() - 1.0) * u_i;
        const double rho_p = (double)kc[i].Density * All.cf_a3inv;
        const double p_th  = u_gm1 * rho_p;
        const double vA    = (double)kc[i].Alfven_speed();
        const double p_tot = 0.5 * vA * vA * rho_p + (double)kc[i].Pressure * All.cf_a3inv;
        if(p_th < 0.05 * p_tot) {
            const double dt_pdv = -u_gm1 * ((double)kp[i].Particle_DivVel * All.cf_a2inv);
            dt_u = DMAX(dt_u, DMIN(dt_pdv, 0.0));
        }
    }
    dt_u = DMIN(dt_u, 1.0e4 * DMAX((double)All.MinEgySpec, u_i) / dtime);
    return dt_u * dtime;
#endif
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

    /* Pass 0: gather global reference density and timestep across active/selected gas cells */
    double loc_ref[3] = {0.0, 0.0, 0.0}, glob_ref[3] = {0.0, 0.0, 0.0};
    std::vector<int> valid_cells;
    valid_cells.reserve((size_t)std::max(1, n_cells));
    for(int k = 0; k < n_cells; k++) {
        const int i = cell_indices[k];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        if(include_unsplit_hydro && cool_cell_has_discrete_fb_ood(i, CellP)) {continue;}
        const double rho_p = (double)CellP[i].Density * All.cf_a3inv;
        const double dt_i  = (dt_ref_hint > 0.0) ? dt_ref_hint : get_particle_timestep_in_physical(i, P);
        if(!(rho_p > 0.0) || !(dt_i > 0.0) || !std::isfinite(rho_p) || !std::isfinite(dt_i)) {continue;}
        valid_cells.push_back(i);
        loc_ref[0] += log(rho_p);
        loc_ref[1] += log(dt_i);
        loc_ref[2] += 1.0;
    }
    MPI_Allreduce(loc_ref, glob_ref, 3, MPI_DOUBLE, MPI_SUM, comm);
    if(!(glob_ref[2] >= 16.0)) {return false;}

    const double ref_rho = std::max(1.0e-30, exp(glob_ref[0] / glob_ref[2]));
    const double ref_dt  = std::max(1.0e-12, (dt_ref_hint > 0.0) ? dt_ref_hint : exp(glob_ref[1] / glob_ref[2]));
    const double u_min   = std::max(1.0e-30, (double)All.MinEgySpec);

    /* Log-temperature-stratified (5 bins across log(u/u_min)) + density-sorted subsample scaled by
     * MPI rank count so all thermal phases (cold ISM, 1e3-1e4 K H/He cliff, 1e4-1e5 K warm CGM,
     * 1e5-1e6 K metal-line peak, >1e6 K hot halo) are evenly represented rather than starved by IGM. */
    int n_tasks_tr = 1;
    MPI_Comm_size(comm, &n_tasks_tr);
    std::vector<int> t_bins[5];
    for(int i : valid_cells) {
        const double lr = log10(std::max(1.0, (double)CellP[i].InternalEnergy / u_min));
        int b = (lr < 1.0) ? 0 : ((lr < 2.0) ? 1 : ((lr < 3.0) ? 2 : ((lr < 4.0) ? 3 : 4)));
        t_bins[b].push_back(i);
    }
    int n_pop_bins = 0;
    for(int b = 0; b < 5; b++) {if(!t_bins[b].empty()) {n_pop_bins++;}}
    const int max_loc = std::max(60, 280 / std::max(1, n_tasks_tr));
    const int per_bin = std::max(8, max_loc / std::max(1, n_pop_bins));
    std::vector<int> chosen_cells;
    chosen_cells.reserve((size_t)max_loc + 16u);
    for(int b = 0; b < 5; b++) {
        if(t_bins[b].empty()) {continue;}
        std::sort(t_bins[b].begin(), t_bins[b].end(), [](int a, int c) {
            return (double)CellP[a].Density < (double)CellP[c].Density;
        });
        const int nb = (int)t_bins[b].size();
        const int st = (nb > per_bin) ? (nb / per_bin) : 1;
        for(int k = 0; k < nb; k += st) {chosen_cells.push_back(t_bins[b][(size_t)k]);}
    }
    std::vector<int> base_idx;
    std::vector<double> base_u0, base_rho_code, base_ne0, base_z, base_dt, base_duh;
    std::vector<double> base_dt_mid, base_dt_eq;
    for(int i : chosen_cells) {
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
    std::vector<double> mid_u((size_t)nb_loc, 0.0), mid_ne((size_t)nb_loc, 0.0);
    std::vector<double> eq_u((size_t)nb_loc, 0.0), eq_ne((size_t)nb_loc, 0.0);
    int pre_ok = 1;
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
    int pre_all = 0;
    MPI_Allreduce(&pre_ok, &pre_all, 1, MPI_INT, MPI_LAND, comm);
    if(!pre_all) {return false;}

    /* Purely local thermodynamic perturbations:
     * Standalone mode samples ALL live gas cells across 5 log-T bins, so use realistic local
     * {0.75x, 1x, 1.5x} density x {0.5x, 1.25x} dt perturbations; Strang super-step mode (slot 1)
     * keeps wider {0.5x, 1x, 6x} compression x {0.25x, 0.5x} dt coverage. */
    std::vector<int> s_idx;
    std::vector<double> s_u0, s_rho_code, s_dt, s_ne0, s_z, s_duh;
    const double h_mult[2]   = {include_unsplit_hydro ? 0.50 : 0.25, include_unsplit_hydro ? 1.25 : 0.50};
    const double rho_mult[3] = {include_unsplit_hydro ? 0.75 : 0.50, 1.0, include_unsplit_hydro ? 1.50 : 6.0};
    const double duh_pert[3] = {-0.08, 0.0, 0.08};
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
    std::vector<double> s_u1((size_t)ns_loc, 0.0), s_ne1((size_t)ns_loc, 0.0), s_hi1((size_t)ns_loc, 0.0);
    int eval_ok = 1;
    if(ns_loc > 0) {
        if(!ml_cooling_eval_exact_batch(ns_loc, s_idx.data(), s_u0.data(), s_rho_code.data(),
                                        s_dt.data(), s_ne0.data(), s_u1.data(), s_ne1.data(),
                                        nullptr, nullptr,
                                        include_unsplit_hydro ? s_duh.data() : nullptr,
                                        s_hi1.data())) {
            eval_ok = 0;
        }
    }
    int eval_all = 0;
    MPI_Allreduce(&eval_ok, &eval_all, 1, MPI_INT, MPI_LAND, comm);
    if(!eval_all) {return false;}

    /* Compute global [-1, +1] normalization box across all ranks */
    struct RawRec { double x[ML_COOL_IN_DIM]; double y0; double ne1; double hi1; };
    std::vector<RawRec> raw_s;
    raw_s.reserve((size_t)ns_loc);
    double loc_min[ML_COOL_IN_DIM], loc_max[ML_COOL_IN_DIM];
    double glob_min[ML_COOL_IN_DIM], glob_max[ML_COOL_IN_DIM];
    for(int d = 0; d < ML_COOL_IN_DIM; d++) {loc_min[d] = 1.0e30; loc_max[d] = -1.0e30;}

    for(int k = 0; k < ns_loc; k++) {
        const int i_cell = s_idx[(size_t)k];
#if defined(COOL_MOLECFRAC_NONEQM) || defined(OUTPUT_MOLECULAR_FRACTION)
        if(include_unsplit_hydro) {
            /* Standalone mode routes T < 2500 K to exact native DoCooling + H2 network; keep
             * training & validation focused on the active >= 2200 K warm/hot manifold. */
            const double gm1 = (double)CellP[i_cell].Gamma - 1.0;
            const double yh  = yhelium(i_cell, P);
            const double mu0 = (1.0 + 4.0 * yh) / (1.0 + yh + std::max(0.0, s_ne0[(size_t)k]));
            const double mu1 = (1.0 + 4.0 * yh) / (1.0 + yh + std::max(0.0, s_ne1[(size_t)k]));
            const double T0_est = gm1 * mu0 * U_TO_TEMP_UNITS * s_u0[(size_t)k];
            const double T1_est = gm1 * mu1 * U_TO_TEMP_UNITS * s_u1[(size_t)k];
            if(!(T0_est >= 2200.0) || !(T1_est >= 2200.0)) {continue;}
        }
#endif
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
        const double rho_sc = s_rho_code[(size_t)k] / std::max(1.0e-30, (double)CellP[i_cell].Density);
        r.x[6]  = cool_feat_log_umag(i_cell, CellP, rho_sc);
        r.x[7]  = cool_feat_log_radflux_uv(i_cell, CellP);
        r.x[8]  = cool_feat_log_radflux_euv(i_cell, CellP);
        r.y0    = xi1 - xi_post; /* pure radiative residual dxi (== 0 in slow-cooling limit) */
        r.ne1   = std::max(0.0, std::min(1.5, s_ne1[(size_t)k]));
        r.hi1   = std::max(0.0, std::min(1.0, s_hi1[(size_t)k]));
        bool fin = std::isfinite(r.y0) && std::isfinite(r.ne1) && std::isfinite(r.hi1) && fabs(r.y0) < 20.0;
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {if(!std::isfinite(r.x[d])) {fin = false;}}
        if(!fin) {continue;}
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {
            if(r.x[d] < loc_min[d]) {loc_min[d] = r.x[d];}
            if(r.x[d] > loc_max[d]) {loc_max[d] = r.x[d];}
        }
        raw_s.push_back(r);
    }

    MPI_Allreduce(loc_min, glob_min, ML_COOL_IN_DIM, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(loc_max, glob_max, ML_COOL_IN_DIM, MPI_DOUBLE, MPI_MAX, comm);

    MlCoolNormBox box{};
    box.ref_rho   = ref_rho;
    box.ref_dt    = ref_dt;
    box.u_min     = u_min;
    box.ref_gJH0  = ml_cooling_uvb_gJH0();
    box.ref_atime = (double)All.cf_atime;
    box.ood_box   = include_unsplit_hydro ? 1.05 : 1.20;
    for(int d = 0; d < ML_COOL_IN_DIM; d++) {
        if(!(glob_min[d] <= glob_max[d])) {glob_min[d] = -1.0; glob_max[d] = 1.0;}
        box.mid[d]  = 0.5 * (glob_min[d] + glob_max[d]);
        box.half[d] = std::max(0.25, 0.5 * (glob_max[d] - glob_min[d]));
    }

    /* Pack ML_COOL_REC_STRIDE (12) doubles per record: [x0..x7, dxi, ne1, hi1, weight=1.0] */
    std::vector<double> loc_s;
    loc_s.reserve(raw_s.size() * (size_t)ML_COOL_REC_STRIDE);
    for(const RawRec &r : raw_s) {
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {
            loc_s.push_back((r.x[d] - box.mid[d]) / box.half[d]);
        }
        loc_s.push_back(r.y0);
        loc_s.push_back(r.ne1);
        loc_s.push_back(r.hi1);
        loc_s.push_back(1.0);
    }

    int n_tasks = 1;
    MPI_Comm_size(comm, &n_tasks);
    const int n_loc_d = (int)loc_s.size();
    std::vector<int> rcounts((size_t)n_tasks, 0), rdispls((size_t)n_tasks, 0);
    MPI_Gather(&n_loc_d, 1, MPI_INT, rcounts.data(), 1, MPI_INT, 0, comm);
    int tot_d = 0;
    if(ThisTask == 0) {
        for(int r = 0; r < n_tasks; r++) {rdispls[(size_t)r] = tot_d; tot_d += rcounts[(size_t)r];}
    }
    std::vector<double> all_s((size_t)(ThisTask == 0 ? std::max(1, tot_d) : 1), 0.0);
    MPI_Gatherv(loc_s.empty() ? nullptr : loc_s.data(), n_loc_d, MPI_DOUBLE,
                all_s.data(), rcounts.data(), rdispls.data(), MPI_DOUBLE, 0, comm);

    int st_ok = ml_engine_set_slot_owner(g_cool_ctx.op_id, slot_id, 0) ? 1 : 0;
    if(st_ok && ThisTask == 0) {
        const int n_sam = tot_d / ML_COOL_REC_STRIDE;
        const uint64_t pgen = cool_prev_gen(g_cool_ctx.op_id, slot_id);
        const uint64_t tok  = ++g_cool_ctx.next_pub_tok;
        MlModelMeta mm{};
        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 5.0; mm.topology_epoch = topo_epoch;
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
                for(int j = 0; j < ML_COOL_REC_STRIDE; j++) {recs.push_back(all_s[(size_t)(ML_COOL_REC_STRIDE * k + j)]);}
                keys.push_back((uint64_t)(k + 1));
            }
            if(keys.size() < 32u ||
               !ml_engine_stage_samples_host(g_cool_ctx.op_id, slot_id, recs.data(), keys.data(), nullptr, (int)keys.size(), false) ||
               !ml_engine_freeze_samples_raw(g_cool_ctx.op_id, slot_id, fg_exec, topo_epoch, tok) ||
               !ml_engine_train_generic_quantum_device(g_cool_ctx.op_id, slot_id, 2200, true, false, nullptr, true) ||
               !ml_engine_release_frozen_samples_raw(g_cool_ctx.op_id, slot_id, nullptr) ||
               !ml_engine_stage_trained_candidate(g_cool_ctx.op_id, slot_id, tok, pgen, topo_epoch, mm, nullptr, 2200u)) {
                st_ok = 0;
            }
        }
    }
    int st_all = 0;
    MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
    if(!st_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}

    /* Fail-closed held-out physical xi1, ne1, AND hi1 RMSE certification on rank 0 */
    int acc_ok = 1;
    double rmse_val = 1.0, rmse_ne = 1.0, rmse_hi = 1.0;
    if(ThisTask == 0 && tot_d >= ML_COOL_REC_STRIDE) {
        MlModelIdentity id_chk{};
        MlModelLease l_chk{};
        MlOperatorSpec sp_chk{};
        if(ml_engine_get_operator_spec(g_cool_ctx.op_id, sp_chk) &&
           ml_engine_get_published_identity(g_cool_ctx.op_id, slot_id, id_chk) &&
           ml_engine_acquire_lease_pinned_raw(g_cool_ctx.op_id, slot_id, nullptr, id_chk, l_chk, true)) {
            std::vector<double> cpar(l_chk.arch.n_params, 0.0);
            if(ml_engine_copy_leased_params_host(l_chk, cpar.data(), l_chk.arch.n_params)) {
                const int n_sam = tot_d / ML_COOL_REC_STRIDE;
                std::vector<int> perm((size_t)n_sam);
                for(int k = 0; k < n_sam; k++) {perm[(size_t)k] = k;}
                uint64_t rng_s = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n_sam ^ (g_cool_ctx.next_pub_tok << 1);
                for(int k = n_sam - 1; k > 0; k--) {
                    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
                    const int j = (int)((rng_s * 0x2545F4914F6CDD1DULL) % (uint64_t)(k + 1));
                    std::swap(perm[(size_t)k], perm[(size_t)j]);
                }
                const int stride_g = (n_sam > 2400) ? (n_sam / 2400) : 1;
                double sq_err = 0.0, sq_ne = 0.0, sq_hi = 0.0;
                double bin_sq[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
                int    bin_nv[5] = {0, 0, 0, 0, 0};
                int n_v = 0, idx_seen = 0;
                for(int p = 0; p < n_sam; p += stride_g) {
                    const int k = perm[(size_t)p];
                    if((idx_seen++ % 7) != 0) {continue;} /* evaluate ONLY on held-out 15%! */
                    const double *rec = &all_s[(size_t)(ML_COOL_REC_STRIDE * k)];
                    double yo[ML_COOL_OUT_DIM] = {0.0, 0.0, 0.0}, aa[ML_MAX_WIDTH], ab[ML_MAX_WIDTH];
                    ml_eval_forward(sp_chk.arch, cpar.data(), nullptr, rec, yo, aa, ab);
                    const double e  = yo[0] - rec[ML_COOL_IN_DIM + 0]; /* physical xi1 error */
                    const double en = yo[1] - rec[ML_COOL_IN_DIM + 1]; /* electron abundance ne1 error */
                    const double eh = yo[2] - rec[ML_COOL_IN_DIM + 2]; /* neutral H fraction hi1 error */
                    if(std::isfinite(e) && std::isfinite(en) && std::isfinite(eh)) {
                        sq_err += e * e; sq_ne += en * en; sq_hi += eh * eh; n_v++;
                        const double xi_raw = rec[1] * box.half[1] + box.mid[1];
                        const double lr = xi_raw / 2.302585092994046;
                        const int tb = (lr < 1.0) ? 0 : ((lr < 2.0) ? 1 : ((lr < 3.0) ? 2 : ((lr < 4.0) ? 3 : 4)));
                        bin_sq[tb] += e * e;
                        bin_nv[tb]++;
                    } else {acc_ok = 0; break;}
                }
                rmse_val = (n_v > 0) ? sqrt(sq_err / (double)n_v) : 1.0;
                rmse_ne  = (n_v > 0) ? sqrt(sq_ne  / (double)n_v) : 1.0;
                rmse_hi  = (n_v > 0) ? sqrt(sq_hi  / (double)n_v) : 1.0;
                if(!(rmse_val <= rmse_tol) || !(rmse_ne <= 0.05) || !(rmse_hi <= 0.035)) {acc_ok = 0;}
                double max_bin_rmse = 0.0;
                for(int tb = 0; tb < 5; tb++) {
                    if(bin_nv[tb] >= 8) {
                        const double br = sqrt(bin_sq[tb] / (double)bin_nv[tb]);
                        if(br > max_bin_rmse) {max_bin_rmse = br;}
                        if(!(br <= 1.75 * rmse_tol)) {acc_ok = 0;}
                    }
                }
                printf("ML_OP_COOLING trained slot=%d n_sam=%d val_n=%d rmse_xi1=%.4f max_tbin_rmse=%.4f rmse_ne1=%.4f rmse_hi1=%.4f tol=%.3f ok=%d\n",
                       slot_id, n_sam, n_v, rmse_val, max_bin_rmse, rmse_ne, rmse_hi, rmse_tol, acc_ok);
                fflush(stdout);
            } else {acc_ok = 0;}
            (void)ml_engine_release_lease_raw(l_chk, nullptr);
        } else {acc_ok = 0;}
    }
    MPI_Bcast(&acc_ok, 1, MPI_INT, 0, comm);
    MPI_Bcast(&rmse_val, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&rmse_ne, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&rmse_hi, 1, MPI_DOUBLE, 0, comm);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_cool_ctx.stat_train_ms += ms;
    g_cool_ctx.train_attempts++;
    g_cool_ctx.last_rmse    = rmse_val;
    g_cool_ctx.last_rmse_ne = rmse_ne;
    g_cool_ctx.last_rmse_hi = rmse_hi;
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
    double loc_err[5] = {0.0, 0.0, 0.0, 0.0, 0.0}; /* [sum_e_xi2, sum_e_ne2, sum_e_hi2, count, fail_flag] */
    double glob_err[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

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
        loc_err[4] = 1.0;
    } else {
        const MlCoolNormBox norm = g_cool_ctx.norm_sa;
        std::vector<int> idx;
        std::vector<double> u0v, rhov, dtv, ne0v, duhv, u1_ml, ne1_ml, hi1_ml;
        const int step = std::max(1, N_gas / 32);
        for(int i = 0; i < N_gas && (int)idx.size() < 32; i += step) {
            if(P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
            if(cool_cell_has_discrete_fb_ood(i, CellP)) {continue;}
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
                asinh(duh / uold),
                cool_feat_log_umag(i, CellP),
                cool_feat_log_radflux_uv(i, CellP),
                cool_feat_log_radflux_euv(i, CellP)
            };
            double xin[ML_COOL_IN_DIM];
            bool in_box = true;
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
                if(!std::isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {in_box = false; break;}
            }
            if(!in_box) {continue;}
            double yout[ML_COOL_OUT_DIM] = {0.0, 0.0, 0.0};
            cool_mlp_eval_dev(cpar.data(), xin, yout);
            const double u_post = DMAX(norm.u_min, uold + duh);
            const double xi1    = cool_u_to_xi(u_post, norm.u_min) + yout[0];
            if(!std::isfinite(xi1) || !std::isfinite(yout[1]) || !std::isfinite(yout[2])) {continue;}
            idx.push_back(i);
            u0v.push_back(uold);
            rhov.push_back((double)CellP[i].Density);
            dtv.push_back(dtime);
            ne0v.push_back(ne0);
            duhv.push_back(duh);
            u1_ml.push_back(cool_xi_to_u(xi1, norm.u_min));
            ne1_ml.push_back(DMAX(0.0, DMIN(1.5, yout[1])));
            hi1_ml.push_back(DMAX(0.0, DMIN(1.0, yout[2])));
        }
        const int n_chk = (int)idx.size();
        if(n_chk > 0) {
            std::vector<double> u1_ex((size_t)n_chk, 0.0), ne1_ex((size_t)n_chk, 0.0), hi1_ex((size_t)n_chk, 0.0);
            if(ml_cooling_eval_exact_batch(n_chk, idx.data(), u0v.data(), rhov.data(),
                                           dtv.data(), ne0v.data(), u1_ex.data(), ne1_ex.data(),
                                           nullptr, nullptr, duhv.data(), hi1_ex.data())) {
                for(int q = 0; q < n_chk; q++) {
                    const double e_xi = cool_u_to_xi(u1_ml[(size_t)q], norm.u_min) -
                                        cool_u_to_xi(u1_ex[(size_t)q], norm.u_min);
                    const double e_ne = ne1_ml[(size_t)q] - ne1_ex[(size_t)q];
                    const double e_hi = hi1_ml[(size_t)q] - hi1_ex[(size_t)q];
                    if(std::isfinite(e_xi) && std::isfinite(e_ne) && std::isfinite(e_hi)) {
                        loc_err[0] += e_xi * e_xi;
                        loc_err[1] += e_ne * e_ne;
                        loc_err[2] += e_hi * e_hi;
                        loc_err[3] += 1.0;
                    }
                }
            } else {
                loc_err[4] = 1.0;
            }
        }
    }
    MPI_Allreduce(loc_err, glob_err, 5, MPI_DOUBLE, MPI_SUM, comm);
    if(glob_err[4] > 0.0 || !(glob_err[3] >= 4.0)) {return false;}
    const double rmse_x = sqrt(glob_err[0] / glob_err[3]);
    const double rmse_n = sqrt(glob_err[1] / glob_err[3]);
    const double rmse_h = sqrt(glob_err[2] / glob_err[3]);
    return (rmse_x <= 1.5 * rmse_tol) && (rmse_n <= 0.08) && (rmse_h <= 0.055);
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
    snprintf(op.name, sizeof(op.name), "ml_op_cooling_9d");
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
    op.loss               = {ML_LOSS_HUBER_ABS, 0.02, 0.0, 1.0, 0.0};
    op.opt                = {ML_OPT_ADAM, 0.003, 0.0, 10.0};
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
}

void ml_op_cooling_finalize(void)
{
    if(g_cool_ctx.finalized) {return;}
    g_cool_ctx.finalized = 1;
    if(g_cool_ctx.d_ood_flag) {gizmo_gpu_free_device(g_cool_ctx.d_ood_flag); g_cool_ctx.d_ood_flag = nullptr;}
    if(g_cool_ctx.d_ood_map)  {gizmo_gpu_free_device(g_cool_ctx.d_ood_map);  g_cool_ctx.d_ood_map  = nullptr;}
    if(g_cool_ctx.d_pre_tnh)  {gizmo_gpu_free_device(g_cool_ctx.d_pre_tnh);  g_cool_ctx.d_pre_tnh  = nullptr;}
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
                   "ml_hit=%.1f%% retrains=%d rmse=%.4f rmse_ne=%.4f rmse_hi=%.4f train_ms=%.2f eval_ms=%.2f\n",
                   g_cool_ctx.mode, glob_s[0], glob_s[1], glob_s[2], glob_s[3],
                   hit_pct, g_cool_ctx.retrains, g_cool_ctx.last_rmse, g_cool_ctx.last_rmse_ne, g_cool_ctx.last_rmse_hi, max_tr, max_ev);
            fflush(stdout);
        }
    }
}

#ifdef COOLING
bool ml_op_cooling_standalone_compile_supported(void)
{
    /* Exclude host-library / unmodeled-reservoir flags not yet represented in the 8D local
     * input vector (rho, xi, Z, dt, ne, du_hydro, U_mag_ev, Rad_Flux_UV+EUV).
     * MAGNETIC, COOL_MOLECFRAC_NONEQM, OUTPUT_MOLECULAR_FRACTION, GALSF_FB_FIRE_RT_LONGRANGE,
     * and ComovingIntegrationOn==1 are supported cleanly with per-cell OOD fallback for
     * discrete feedback and cold/molecular gas (<2500 K or f_mol > 1e-3). */
#if defined(COOLING_SOLVE_IN_HOST_LIBRARY) || \
    defined(RADTRANSFER) || defined(TWO_TEMPERATURE_PLASMA) || defined(GALSF_ISMDUSTCHEM_MODEL) || \
    defined(GALSF_FB_FIRE_RT_LOCALRAD) || \
    defined(COOL_UVB_SELFSHIELD_LOCAL) || defined(COSMIC_RAY_FLUID) || \
    defined(COSMIC_RAY_SUBGRID_LEBRON) || defined(GALSF_EFFECTIVE_EQS) || \
    defined(HYDRO_MULTIFLUID) || defined(HYDRO_MULTIFLUID_DM) || \
    defined(TRANSPORT_SUBCYCLE_COOLING) || \
    defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_HELMHOLTZ) || \
    defined(EOS_ANEOS) || defined(RT_RADPRESSURE_IN_HYDRO) || \
    defined(EOS_TRUELOVE_PRESSURE) || defined(TRUELOVE_CRITERION_PRESSURE) || \
    defined(EOS_GMC_BAROTROPIC) || defined(EOS_SUBSTELLAR_ISM) || \
    defined(EOS_CHEMISTRY_PROVIDES_GAMMA) || \
    (defined(EOS_GENERAL) && !defined(COOL_MOLECFRAC_NONEQM)) || \
    defined(ELASTIC_STATE_DEPENDENT_STRENGTH) || \
    defined(OUTPUT_COOLRATE_DETAIL)
    return false;
#else
    return true;
#endif
}

bool ml_op_cooling_standalone_enabled(void)
{
    return (g_ml_cooling_op_mode_param == 1) &&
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

    /* Comoving UVB / scale-factor drift guard: retire model whenever UVB gJH0 drifts >2%
     * or scale factor drifts >5% so comoving runs automatically retrain across redshift.
     * Scheduled drift retirements reset the local failure counter so long z=100->0 runs
     * do not prematurely disable cooling acceleration, while still bounding consecutive failures. */
    if(g_cool_ctx.published_sa && All.ComovingIntegrationOn != 0) {
        const double g_now = ml_cooling_uvb_gJH0();
        const double g_ref = g_cool_ctx.norm_sa.ref_gJH0;
        const double a_now = (double)All.cf_atime;
        const double a_ref = g_cool_ctx.norm_sa.ref_atime;
        const bool uvb_drifted = (fabs(g_now - g_ref) > 0.02 * std::max(fabs(g_ref), 1.0e-20)) &&
                                 ((fabs(g_now) > 1.0e-20) || (fabs(g_ref) > 1.0e-20));
        const bool a_drifted   = fabs(a_now - a_ref) > 0.05 * std::max(fabs(a_ref), 1.0e-6);
        if(uvb_drifted || a_drifted) {
            g_cool_ctx.published_sa   = 0;
            g_cool_ctx.cooldown_steps = 0;
            g_cool_ctx.train_attempts = 0;
            g_cool_ctx.retrains++;
        }
    }

    /* Periodic exact in-place spot-check audit every 16 steps: retires drifted model even after retrain cap */
    if(g_cool_ctx.published_sa) {
        g_cool_ctx.steps_since_audit++;
        if(g_cool_ctx.steps_since_audit >= 16) {
            g_cool_ctx.steps_since_audit = 0;
            if(!cool_spotcheck_standalone_ok(MPI_COMM_WORLD, 0.040)) {
                g_cool_ctx.published_sa = 0;
                g_cool_ctx.retrains++;
            }
        }
    }

    if(g_cool_ctx.published_sa && g_cool_ctx.cooldown_steps == 0 &&
       glob_io[0] >= 512 && glob_io[1] * 5 > glob_io[0]) {
        g_cool_ctx.published_sa = 0;
        g_cool_ctx.retrains++;
    }
    /* Skip steps 0-1 (until hydro populates steady DtInternalEnergy and multi-bin timesteps) */
    if(g_cool_ctx.published_sa || All.NumCurrentTiStep < 2 || glob_io[2] < 64 ||
       g_cool_ctx.train_attempts >= 6) {return;}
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
    /* Interleave 1 exact native step every 12th step to prevent secular drift across long runs */
    if((All.NumCurrentTiStep % 12) == 0) {return false;}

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
        if(g_cool_ctx.d_pre_tnh)  {gizmo_gpu_free_device(g_cool_ctx.d_pre_tnh);  g_cool_ctx.d_pre_tnh  = nullptr;}
        g_cool_ctx.d_ood_flag = (uint8_t *)gizmo_gpu_alloc_device((size_t)n_active * sizeof(uint8_t), "ml_cool_ood_flag");
        g_cool_ctx.d_ood_map  = (int *)    gizmo_gpu_alloc_device((size_t)n_active * sizeof(int),     "ml_cool_ood_map");
#if defined(COOL_MOLECFRAC_NONEQM)
        g_cool_ctx.d_pre_tnh  = (double *) gizmo_gpu_alloc_device((size_t)n_active * 3u * sizeof(double), "ml_cool_pre_tnh");
#endif
        if(!g_cool_ctx.d_ood_flag || !g_cool_ctx.d_ood_map
#if defined(COOL_MOLECFRAC_NONEQM)
           || !g_cool_ctx.d_pre_tnh
#endif
          ) {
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
    double  *d_pre = g_cool_ctx.d_pre_tnh;

    Kokkos::parallel_for("ml_op_cooling_eval_gpu", Kokkos::RangePolicy<>(exec, 0, n_active),
        KOKKOS_LAMBDA(const int k) {
            const int i = d_map[k];
            const double dtime = get_particle_timestep_in_physical(i, kp);
            if(!(dtime > 0.0) || !(kc[i].Mass > 0.0) || kp[i].Type != 0) {
                d_ood[k] = 0u; /* native cooling is a no-op when dtime <= 0 */
                return;
            }
            if(cool_cell_has_discrete_fb_ood(i, kc)) {d_ood[k] = 1u; return;}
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
                asinh(duh / uold),
                cool_feat_log_umag(i, kc),
                cool_feat_log_radflux_uv(i, kc),
                cool_feat_log_radflux_euv(i, kc)
            };
            double xin[ML_COOL_IN_DIM];
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
                if(!isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {
                    d_ood[k] = 1u; return;
                }
            }
            double yout[ML_COOL_OUT_DIM] = {0.0, 0.0, 0.0};
            cool_mlp_eval_dev(d_par, xin, yout);
            const double dxi     = yout[0];
            const double u_post  = DMAX(norm.u_min, uold + duh);
            const double xi_post = cool_u_to_xi(u_post, norm.u_min);
            const double xi1     = xi_post + dxi;
            if(!isfinite(yout[0]) || !isfinite(yout[1]) || !isfinite(yout[2]) ||
               fabs(dxi) > 12.0 || xi1 < -10.0 || xi1 > 25.0) {
                d_ood[k] = 1u; return;
            }
            const double unew  = cool_xi_to_u(xi1, norm.u_min);
            const double ne1   = DMAX(0.0, DMIN(1.5, yout[1]));
            const double nH0_n = DMAX(0.0, DMIN(1.0, yout[2]));
            const double yh_n  = yhelium(i, kp);
            /* Physical species closure check: 1 <= ne + nHI <= 1 + 2*yHe (+-0.08 tolerance) */
            const double sum_sp = ne1 + nH0_n;
            if(!isfinite(unew) || !(unew >= norm.u_min) ||
               sum_sp < 0.92 || sum_sp > (1.08 + 2.0 * yh_n)) {
                d_ood[k] = 1u; return;
            }
            const double mu_n   = (1.0 + 4.0 * yh_n) / (1.0 + yh_n + ne1);
            /* Check temperature floor prior to mutating kc[i] so OOD cells remain untouched */
            const double T_chk  = ((double)kc[i].Gamma - 1.0) * mu_n * U_TO_TEMP_UNITS * unew;
#if defined(COOL_MOLECFRAC_NONEQM) || defined(OUTPUT_MOLECULAR_FRACTION)
            if(!isfinite(T_chk) || T_chk < 2500.0) {
                d_ood[k] = 1u; return;
            }
#endif
            if(d_pre) {
                d_pre[3 * k + 0] = (double)kc[i].gas_temperature_from_u(uold);
                d_pre[3 * k + 1] = ne0;
                d_pre[3 * k + 2] = DMAX(0.0, DMIN(1.0, (double)kc[i].HI));
            }
            kc[i].InternalEnergy      = (MyFloat)unew;
            kc[i].InternalEnergyPred  = (MyFloat)unew;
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

    /* Evolve MolecularMassFraction on accepted non-OOD cells (2-half-step Strang) before d_map compaction */
    ml_cooling_update_fmol_accepted_dev(&exec, n_active, d_map, d_ood, d_pre);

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
    /* Interleave 1 exact native step every 12th step to prevent secular drift across long runs */
    if((All.NumCurrentTiStep % 12) == 0) {return false;}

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
#if defined(COOL_MOLECFRAC_NONEQM)
    std::vector<double> h_pre_tnh((size_t)n_active * 3u, 0.0);
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_active >= 64)
#endif
    for(int k = 0; k < n_active; k++) {
        const int i = h_indices[k];
        const double dtime = get_particle_timestep_in_physical(i, P);
        if(!(dtime > 0.0) || !(CellP[i].Mass > 0.0) || P[i].Type != 0) {
            is_ood[(size_t)k] = 0u; continue;
        }
        if(cool_cell_has_discrete_fb_ood(i, CellP)) {is_ood[(size_t)k] = 1u; continue;}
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
            asinh(duh / uold),
            cool_feat_log_umag(i, CellP),
            cool_feat_log_radflux_uv(i, CellP),
            cool_feat_log_radflux_euv(i, CellP)
        };
        double xin[ML_COOL_IN_DIM];
        bool in_box = true;
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {
            xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
            if(!std::isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {in_box = false; break;}
        }
        if(!in_box) {is_ood[(size_t)k] = 1u; continue;}
        double yout[ML_COOL_OUT_DIM] = {0.0, 0.0, 0.0};
        cool_mlp_eval_dev(cpar.data(), xin, yout);
        const double dxi     = yout[0];
        const double u_post  = DMAX(norm.u_min, uold + duh);
        const double xi_post = cool_u_to_xi(u_post, norm.u_min);
        const double xi1     = xi_post + dxi;
        if(!std::isfinite(yout[0]) || !std::isfinite(yout[1]) || !std::isfinite(yout[2]) ||
           fabs(dxi) > 12.0 || xi1 < -10.0 || xi1 > 25.0) {
            is_ood[(size_t)k] = 1u; continue;
        }
        const double unew  = cool_xi_to_u(xi1, norm.u_min);
        const double ne1   = DMAX(0.0, DMIN(1.5, yout[1]));
        const double nH0_n = DMAX(0.0, DMIN(1.0, yout[2]));
        const double yh_n  = yhelium(i, P);
        const double sum_sp = ne1 + nH0_n;
        if(!std::isfinite(unew) || !(unew >= norm.u_min) ||
           sum_sp < 0.92 || sum_sp > (1.08 + 2.0 * yh_n)) {
            is_ood[(size_t)k] = 1u; continue;
        }
        const double mu_n  = (1.0 + 4.0 * yh_n) / (1.0 + yh_n + ne1);
        const double T_chk = ((double)CellP[i].Gamma - 1.0) * mu_n * U_TO_TEMP_UNITS * unew;
#if defined(COOL_MOLECFRAC_NONEQM) || defined(OUTPUT_MOLECULAR_FRACTION)
        if(!std::isfinite(T_chk) || T_chk < 2500.0) {
            is_ood[(size_t)k] = 1u; continue;
        }
#endif
#if defined(COOL_MOLECFRAC_NONEQM)
        h_pre_tnh[(size_t)(3 * k + 0)] = (double)CellP[i].gas_temperature_from_u(uold);
        h_pre_tnh[(size_t)(3 * k + 1)] = ne0;
        h_pre_tnh[(size_t)(3 * k + 2)] = DMAX(0.0, DMIN(1.0, (double)CellP[i].HI));
#endif
        CellP[i].InternalEnergy      = (MyFloat)unew;
        CellP[i].InternalEnergyPred  = (MyFloat)unew;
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

#if defined(COOL_MOLECFRAC_NONEQM)
    ml_cooling_update_fmol_accepted_host(n_active, h_indices, is_ood.data(), h_pre_tnh.data());
#else
    ml_cooling_update_fmol_accepted_host(n_active, h_indices, is_ood.data(), nullptr);
#endif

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
                    0.0,
                    cool_feat_log_umag(i, CellP, rho_m[(size_t)g] / std::max(1.0e-30, rho0[(size_t)g])),
                    cool_feat_log_radflux_uv(i, CellP),
                    cool_feat_log_radflux_euv(i, CellP)
                };
                double xin[ML_COOL_IN_DIM];
                bool in_box = true;
                for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                    xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
                    if(!std::isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {in_box = false; break;}
                }
                if(!in_box) {is_ood[(size_t)g] = 1u; continue;}
                double yout[ML_COOL_OUT_DIM] = {0.0, 0.0, 0.0};
                cool_mlp_eval_dev(cl_par.data(), xin, yout);
                const double dxi   = yout[0];
                const double xi1   = xi_in + dxi;
                if(!std::isfinite(yout[0]) || !std::isfinite(yout[1]) || !std::isfinite(yout[2]) ||
                   fabs(dxi) > 12.0 || xi1 < -10.0 || xi1 > 25.0) {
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
