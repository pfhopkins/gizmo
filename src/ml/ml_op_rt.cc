/* ============================================================================
 * GIZMO-ML General On-The-Fly Radiation-Matter & Photoionization Operator
 * (`src/ml/ml_op_rt.cc`)
 *
 * Compiled as a GPU_OBJ (`nvcc_wrapper` / HIP / OpenMP). Strictly IC-agnostic:
 * zero spatial, orbital, or disk assumptions; 0 bytes added to P[]/CellP[].
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef ML_NEURAL_POTENTIAL

#include "ml_op_rt.h"
#include "ml_engine.h"
#include "../core/timestep_functions.h"
#include "../eos/eos_functions.h"
#ifdef RADTRANSFER
#include "../radiation/rt_functions.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int g_ml_rt_op_mode_param = 0;

namespace {

constexpr int ML_RT_IN_DIM  = 6;
constexpr int ML_RT_H_DIM   = 24;
constexpr int ML_RT_OUT_DIM = 2;

#ifdef RADTRANSFER
/* Inline register-only 6->24->24->2 tanh-tanh-linear forward evaluation matching ml_eval_forward() */
KOKKOS_INLINE_FUNCTION
void rt_mlp_eval_dev(const double *par, const double xin[6], double yout[2])
{
    double h0[ML_RT_H_DIM];
    const double *w0 = par;
    const double *b0 = w0 + ML_RT_H_DIM * ML_RT_IN_DIM;
    for(int o = 0; o < ML_RT_H_DIM; o++) {
        double s = b0[o];
        const double *row = w0 + o * ML_RT_IN_DIM;
        for(int k = 0; k < ML_RT_IN_DIM; k++) {s += row[k] * xin[k];}
        h0[o] = tanh(s);
    }
    double h1[ML_RT_H_DIM];
    const double *w1 = b0 + ML_RT_H_DIM;
    const double *b1 = w1 + ML_RT_H_DIM * ML_RT_H_DIM;
    for(int o = 0; o < ML_RT_H_DIM; o++) {
        double s = b1[o];
        const double *row = w1 + o * ML_RT_H_DIM;
        for(int k = 0; k < ML_RT_H_DIM; k++) {s += row[k] * h0[k];}
        h1[o] = tanh(s);
    }
    const double *w2 = b1 + ML_RT_H_DIM;
    const double *b2 = w2 + ML_RT_OUT_DIM * ML_RT_H_DIM;
    for(int o = 0; o < ML_RT_OUT_DIM; o++) {
        double s = b2[o];
        const double *row = w2 + o * ML_RT_H_DIM;
        for(int k = 0; k < ML_RT_H_DIM; k++) {s += row[k] * h1[k];}
        yout[o] = s;
    }
}
#endif /* RADTRANSFER */

struct MlRtNormBox {
    double ref_rho;
    double ref_nphot;
    double ref_dt;
    double mid[ML_RT_IN_DIM];
    double half[ML_RT_IN_DIM];
    double ood_box;
};

struct MlOpRtCtx {
    int       op_id          = -1;
    int       mode           = 0;
    int       published      = 0;
    int       train_attempts = 0;
    int       retrains       = 0;
    int       cooldown_steps = 0;
    int       finalized      = 0;
    uint64_t  next_pub_tok   = 800000ULL;
    double    last_rmse      = 1.0;
    MlRtNormBox norm{};

    /* Persistent device scratch buffers for GPU standalone OOD compaction */
    uint8_t  *d_ood_flag     = nullptr;
    int      *d_ood_map      = nullptr;
    int       d_buf_cap      = 0;

    /* Telemetry & deferred collective OOD drift counters */
    uint64_t  stat_calls     = 0ULL;
    uint64_t  stat_cells_tot = 0ULL;
    uint64_t  stat_cells_ml  = 0ULL;
    uint64_t  stat_cells_ood = 0ULL;
    long long prev_loc_tot   = 0LL;
    long long prev_loc_ood   = 0LL;
    double    stat_train_ms  = 0.0;
    double    stat_eval_ms   = 0.0;
};

static MlOpRtCtx g_rt_ctx{};

#if defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION) && !defined(RT_CHEM_PHOTOION_HE)
static uint64_t rt_prev_gen(int op_id)
{
    MlModelIdentity id{};
    if(op_id >= 0 && ml_engine_get_published_identity(op_id, 0, id)) {
        return id.generation;
    }
    return 0ULL;
}

/* Compute exact local ionizing photon rate proxy [code units] and single-step exact HII update
 * matching rt_chem.cc:rt_update_chemistry_for_particle() (purely local, zero side effects). */
KOKKOS_INLINE_FUNCTION
double rt_ionizing_nphot_dev(int i, const struct gas_cell_data *kc)
{
#ifndef RT_PHOTOION_MULTIFREQUENCY
    const double nph = kc[i].rt_photon_number_density(RT_FREQ_BIN_H0);
    return (nph > 0.0 && isfinite(nph)) ? nph : 0.0;
#else
    double sum_k = 0.0;
    for(int j = 0; j < N_RT_FREQ_BINS; j++) {
        if(All.rt_ion_nu_min[j] >= 13.6) {
            const double nph = kc[i].rt_photon_number_density(j);
            if(nph > 0.0 && isfinite(nph)) {sum_k += All.rt_ion_sigma_HI[j] * nph;}
        }
    }
    const double s0 = DMAX(1.0e-60, (double)All.rt_ion_sigma_HI[RT_FREQ_BIN_H0]);
    return sum_k / s0;
#endif
}

static bool rt_exact_photoion_step_host(int i, double rho_p, double temp, double nphot_eff,
                                        double dtime, double ne0, double hii0,
                                        double &hii1_out, double &ne1_out)
{
    (void)i;
    if(!(rho_p > 0.0) || !(temp > 0.0) || !(dtime > 0.0) || !std::isfinite(nphot_eff) || nphot_eff < 0.0) {
        return false;
    }
    const double fac = UNIT_TIME_IN_CGS / (UNIT_LENGTH_IN_CGS * UNIT_LENGTH_IN_CGS * UNIT_LENGTH_IN_CGS);
    const double c_light_code = C_LIGHT_CODE;
    const double nH = HYDROGEN_MASSFRAC * rho_p / PROTONMASS_CGS * UNIT_MASS_IN_CGS;
    const double gamma_HI  = 5.85e-11 * sqrt(temp) * exp(-157809.1 / temp) / (1.0 + sqrt(temp / 1.0e5)) * fac;
    const double alpha_HII = 2.59e-13 * pow(temp / 1.0e4, -0.7) * fac;
    const double A  = dtime * gamma_HI * nH * ne0;
    const double B  = dtime * c_light_code * nphot_eff * All.rt_ion_sigma_HI[RT_FREQ_BIN_H0];
    const double CC = dtime * alpha_HII * nH * ne0;
    const double nHII = (hii0 + B + A) / (1.0 + B + CC + A);
    if(!std::isfinite(nHII) || nHII < 0.0 || nHII > 1.0) {return false;}
    hii1_out = nHII;
    ne1_out  = nHII;
    return true;
}

static bool rt_train_impl(MPI_Comm comm, uint64_t topo_epoch,
                          Kokkos::DefaultExecutionSpace *fg_exec,
                          double rmse_tol)
{
    if(g_rt_ctx.op_id < 0) {
        if(!ml_op_rt_init()) {return false;}
    }
    const auto t0 = std::chrono::steady_clock::now();

    /* Collect all valid local gas cells and global reference scales */
    double loc_ref[4] = {0.0, 0.0, 0.0, 0.0}, glob_ref[4] = {0.0, 0.0, 0.0, 0.0};
    std::vector<int> valid_cells;
    valid_cells.reserve((size_t)std::max(1, N_gas));
    for(int i = 0; i < N_gas; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double rho_p = (double)CellP[i].Density * All.cf_a3inv;
        double dt_i = get_particle_timestep_in_physical(i, P);
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
        dt_i *= All.Transport_Subcycle_dt_fraction;
#endif
        if(!(rho_p > 0.0) || !(dt_i > 0.0) || !std::isfinite(rho_p) || !std::isfinite(dt_i)) {continue;}
        const double nph = rt_ionizing_nphot_dev(i, CellP);
        valid_cells.push_back(i);
        loc_ref[0] += log(rho_p);
        loc_ref[1] += log(dt_i);
        loc_ref[2] += log(nph + 1.0e-30);
        loc_ref[3] += 1.0;
    }
    MPI_Allreduce(loc_ref, glob_ref, 4, MPI_DOUBLE, MPI_SUM, comm);
    if(!(glob_ref[3] >= 16.0)) {return false;}

    const double ref_rho   = std::max(1.0e-30, exp(glob_ref[0] / glob_ref[3]));
    const double ref_dt    = std::max(1.0e-12, exp(glob_ref[1] / glob_ref[3]));
    const double ref_nphot = std::max(1.0e-30, exp(glob_ref[2] / glob_ref[3]));

    /* Density-stratified rank-invariant subsample (~3,600 total samples across all ranks) */
    int n_tasks = 1;
    MPI_Comm_size(comm, &n_tasks);
    std::sort(valid_cells.begin(), valid_cells.end(), [](int a, int b) {
        return (double)CellP[a].Density < (double)CellP[b].Density;
    });
    const int max_loc = std::max(48, 224 / std::max(1, n_tasks));
    const int n_vc    = (int)valid_cells.size();
    const int stride  = (n_vc > max_loc) ? (n_vc / max_loc) : 1;

    struct RawRec { double x[ML_RT_IN_DIM]; double dhii; double dne; };
    std::vector<RawRec> raw_s;
    raw_s.reserve((size_t)(max_loc * 18));
    double loc_min[ML_RT_IN_DIM], loc_max[ML_RT_IN_DIM];
    double glob_min[ML_RT_IN_DIM], glob_max[ML_RT_IN_DIM];
    for(int d = 0; d < ML_RT_IN_DIM; d++) {loc_min[d] = 1.0e30; loc_max[d] = -1.0e30;}

    const double nph_mult[3] = {0.25, 1.0, 4.0};
    const double dt_mult[2]  = {0.25, 1.5};
    const double hi_pert[3]  = {0.0, 0.25, 0.75};

    for(int k = 0; k < n_vc; k += stride) {
        const int i = valid_cells[(size_t)k];
        const double rho_p = (double)CellP[i].Density * All.cf_a3inv;
        double dt_i = get_particle_timestep_in_physical(i, P);
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
        dt_i *= All.Transport_Subcycle_dt_fraction;
#endif
        const double temp_i = std::max(10.0, (double)CellP[i].gas_temperature_at_u(CellP[i].InternalEnergyPred));
        const double nph0   = rt_ionizing_nphot_dev(i, CellP);
        const double hii_live = std::max(0.0, std::min(1.0, (double)CellP[i].HII));
        const double ne_live  = std::max(0.0, std::min(1.5, (double)CellP[i].Ne));

        for(int s = 0; s < 3; s++) {
            const double hii_s = (s == 0) ? hii_live : hi_pert[s];
            const double ne_s  = (s == 0) ? ne_live  : hii_s;
            for(int pm = 0; pm < 3; pm++) {
                const double nph_s = nph0 * nph_mult[pm];
                for(int dm = 0; dm < 2; dm++) {
                    const double dt_s = dt_i * dt_mult[dm];
                    double hii1 = 0.0, ne1 = 0.0;
                    if(!rt_exact_photoion_step_host(i, rho_p, temp_i, nph_s, dt_s, ne_s, hii_s, hii1, ne1)) {continue;}
                    RawRec r{};
                    r.x[0] = log(rho_p / ref_rho);
                    r.x[1] = log(temp_i / 1.0e4);
                    r.x[2] = log((nph_s + 1.0e-30) / ref_nphot);
                    r.x[3] = log((dt_s + 1.0e-12) / ref_dt);
                    r.x[4] = ne_s;
                    r.x[5] = 1.0 - hii_s;
                    r.dhii = hii1 - hii_s; /* pure ionization residual */
                    r.dne  = ne1  - ne_s;
                    bool fin = std::isfinite(r.dhii) && std::isfinite(r.dne);
                    for(int d = 0; d < ML_RT_IN_DIM; d++) {if(!std::isfinite(r.x[d])) {fin = false;}}
                    if(!fin) {continue;}
                    for(int d = 0; d < ML_RT_IN_DIM; d++) {
                        if(r.x[d] < loc_min[d]) {loc_min[d] = r.x[d];}
                        if(r.x[d] > loc_max[d]) {loc_max[d] = r.x[d];}
                    }
                    raw_s.push_back(r);
                }
            }
        }
    }

    MPI_Allreduce(loc_min, glob_min, ML_RT_IN_DIM, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(loc_max, glob_max, ML_RT_IN_DIM, MPI_DOUBLE, MPI_MAX, comm);

    MlRtNormBox box{};
    box.ref_rho   = ref_rho;
    box.ref_nphot = ref_nphot;
    box.ref_dt    = ref_dt;
    box.ood_box   = 1.05;
    for(int d = 0; d < ML_RT_IN_DIM; d++) {
        if(!(glob_min[d] <= glob_max[d])) {glob_min[d] = -1.0; glob_max[d] = 1.0;}
        box.mid[d]  = 0.5 * (glob_min[d] + glob_max[d]);
        box.half[d] = std::max(0.25, 0.5 * (glob_max[d] - glob_min[d]));
    }

    std::vector<double> loc_s;
    loc_s.reserve(raw_s.size() * 9u);
    for(const RawRec &r : raw_s) {
        for(int d = 0; d < ML_RT_IN_DIM; d++) {
            loc_s.push_back((r.x[d] - box.mid[d]) / box.half[d]);
        }
        loc_s.push_back(r.dhii);
        loc_s.push_back(r.dne);
        loc_s.push_back(1.0);
    }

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

    int st_ok = ml_engine_set_slot_owner(g_rt_ctx.op_id, 0, 0) ? 1 : 0;
    if(st_ok && ThisTask == 0) {
        const int n_sam = tot_d / 9;
        const uint64_t pgen = rt_prev_gen(g_rt_ctx.op_id);
        const uint64_t tok  = ++g_rt_ctx.next_pub_tok;
        MlModelMeta mm{};
        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 5.0; mm.topology_epoch = topo_epoch;
        for(int d = 0; d < ML_RT_IN_DIM; d++) {mm.in_min[d] = -1.25; mm.in_max[d] = 1.25;}
        if(n_sam < 48) {
            st_ok = 0;
        } else {
            std::vector<int> perm((size_t)n_sam);
            for(int k = 0; k < n_sam; k++) {perm[(size_t)k] = k;}
            uint64_t rng_s = 0x517cc1b727220a95ULL ^ (uint64_t)n_sam ^ (tok << 1);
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
                if((idx_seen++ % 7) == 0) {continue;}
                for(int j = 0; j < 9; j++) {recs.push_back(all_s[(size_t)(9 * k + j)]);}
                keys.push_back((uint64_t)(k + 1));
            }
            if(keys.size() < 32u ||
               !ml_engine_stage_samples_host(g_rt_ctx.op_id, 0, recs.data(), keys.data(), nullptr, (int)keys.size(), false) ||
               !ml_engine_freeze_samples_raw(g_rt_ctx.op_id, 0, fg_exec, topo_epoch, tok) ||
               !ml_engine_train_generic_quantum_device(g_rt_ctx.op_id, 0, 2000, true, false, nullptr, true) ||
               !ml_engine_release_frozen_samples_raw(g_rt_ctx.op_id, 0, nullptr) ||
               !ml_engine_stage_trained_candidate(g_rt_ctx.op_id, 0, tok, pgen, topo_epoch, mm, nullptr, 2000u)) {
                st_ok = 0;
            }
        }
    }
    int st_all = 0;
    MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
    if(!st_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}

    /* Fail-closed held-out RMSE certification on rank 0 */
    int acc_ok = 1;
    double rmse_val = 1.0;
    if(ThisTask == 0 && tot_d >= 9) {
        MlModelIdentity id_chk{};
        MlModelLease l_chk{};
        MlOperatorSpec sp_chk{};
        if(ml_engine_get_operator_spec(g_rt_ctx.op_id, sp_chk) &&
           ml_engine_get_published_identity(g_rt_ctx.op_id, 0, id_chk) &&
           ml_engine_acquire_lease_pinned_raw(g_rt_ctx.op_id, 0, nullptr, id_chk, l_chk, true)) {
            std::vector<double> cpar(l_chk.arch.n_params, 0.0);
            if(ml_engine_copy_leased_params_host(l_chk, cpar.data(), l_chk.arch.n_params)) {
                const int n_sam = tot_d / 9;
                std::vector<int> perm((size_t)n_sam);
                for(int k = 0; k < n_sam; k++) {perm[(size_t)k] = k;}
                uint64_t rng_s = 0x517cc1b727220a95ULL ^ (uint64_t)n_sam ^ (g_rt_ctx.next_pub_tok << 1);
                for(int k = n_sam - 1; k > 0; k--) {
                    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
                    const int j = (int)((rng_s * 0x2545F4914F6CDD1DULL) % (uint64_t)(k + 1));
                    std::swap(perm[(size_t)k], perm[(size_t)j]);
                }
                const int stride_g = (n_sam > 2400) ? (n_sam / 2400) : 1;
                double sq_err = 0.0;
                int n_v = 0, idx_seen = 0;
                for(int p = 0; p < n_sam; p += stride_g) {
                    const int k = perm[(size_t)p];
                    if((idx_seen++ % 7) != 0) {continue;}
                    const double *r9 = &all_s[(size_t)(9 * k)];
                    double yo[2] = {0.0, 0.0}, aa[ML_MAX_WIDTH], ab[ML_MAX_WIDTH];
                    ml_eval_forward(sp_chk.arch, cpar.data(), nullptr, r9, yo, aa, ab);
                    const double e = yo[0] - r9[6];
                    if(std::isfinite(e)) {sq_err += e * e; n_v++;}
                    else {acc_ok = 0; break;}
                }
                rmse_val = (n_v > 0) ? sqrt(sq_err / (double)n_v) : 1.0;
                if(!(rmse_val <= rmse_tol)) {acc_ok = 0;}
                printf("ML_OP_RT trained n_sam=%d val_n=%d rmse_hii=%.4f tol=%.3f ok=%d\n",
                       n_sam, n_v, rmse_val, rmse_tol, acc_ok);
                fflush(stdout);
            } else {acc_ok = 0;}
            (void)ml_engine_release_lease_raw(l_chk, nullptr);
        } else {acc_ok = 0;}
    }
    MPI_Bcast(&acc_ok, 1, MPI_INT, 0, comm);
    MPI_Bcast(&rmse_val, 1, MPI_DOUBLE, 0, comm);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_rt_ctx.stat_train_ms += ms;
    g_rt_ctx.train_attempts++;
    g_rt_ctx.last_rmse = rmse_val;
    if(!acc_ok) {return false;}

    g_rt_ctx.norm      = box;
    g_rt_ctx.published = 1;
    return true;
}
#endif /* RADTRANSFER && RT_CHEM_PHOTOION && !RT_CHEM_PHOTOION_HE */

} /* anonymous namespace */

void ml_op_rt_set_mode(int mode)
{
    g_ml_rt_op_mode_param = (mode == 1) ? 1 : 0;
    g_rt_ctx.mode         = g_ml_rt_op_mode_param;
}

int ml_op_rt_get_mode(void)
{
    return g_ml_rt_op_mode_param;
}

bool ml_op_rt_init(void)
{
    if(g_rt_ctx.op_id >= 0) {return true;}
    MlOperatorSpec op{};
    snprintf(op.name, sizeof(op.name), "ml_op_rt_6d");
    op.n_slots            = 2;
    op.topology_invariant = 1;
    op.arch.in_dim        = ML_RT_IN_DIM;
    op.arch.raw_out_dim   = ML_RT_OUT_DIM;
    op.arch.val_target_dim  = ML_RT_OUT_DIM;
    op.arch.grad_target_dim = 0;
    op.arch.head_kind     = ML_HEAD_VECTOR;
    op.arch.n_layers      = 3;
    op.arch.layers[0]     = {ML_LAYER_DENSE, ML_RT_IN_DIM, ML_RT_H_DIM,   ML_ACT_TANH,   0, 0, 0, 0};
    op.arch.layers[1]     = {ML_LAYER_DENSE, ML_RT_H_DIM,  ML_RT_H_DIM,   ML_ACT_TANH,   0, 0, 0, 0};
    op.arch.layers[2]     = {ML_LAYER_DENSE, ML_RT_H_DIM,  ML_RT_OUT_DIM, ML_ACT_LINEAR, 0, 0, 0, 0};
    op.loss               = {ML_LOSS_HUBER_ABS, 0.05, 0.0, 1.0, 0.0};
    op.opt                = {ML_OPT_ADAM, 0.005, 0.0, 10.0};
    op.gate               = {0.15, 0.30, 0.80, 2.0, 0.05};
    g_rt_ctx.op_id        = ml_engine_register_operator(op, false);
    g_rt_ctx.mode         = g_ml_rt_op_mode_param;
    return (g_rt_ctx.op_id >= 0);
}

void ml_op_rt_reset_published(void)
{
    g_rt_ctx.published      = 0;
    g_rt_ctx.cooldown_steps = 0;
}

void ml_op_rt_finalize(void)
{
    if(g_rt_ctx.finalized) {return;}
    g_rt_ctx.finalized = 1;
    if(g_rt_ctx.d_ood_flag) {gizmo_gpu_free_device(g_rt_ctx.d_ood_flag); g_rt_ctx.d_ood_flag = nullptr;}
    if(g_rt_ctx.d_ood_map)  {gizmo_gpu_free_device(g_rt_ctx.d_ood_map);  g_rt_ctx.d_ood_map  = nullptr;}
    g_rt_ctx.d_buf_cap = 0;

    if(g_rt_ctx.mode != 0 || g_rt_ctx.stat_calls > 0ULL) {
        unsigned long long loc_s[4] = {
            (unsigned long long)g_rt_ctx.stat_calls,
            (unsigned long long)g_rt_ctx.stat_cells_tot,
            (unsigned long long)g_rt_ctx.stat_cells_ml,
            (unsigned long long)g_rt_ctx.stat_cells_ood
        };
        unsigned long long glob_s[4] = {0, 0, 0, 0};
        MPI_Allreduce(loc_s, glob_s, 4, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        double max_tr = 0.0, max_ev = 0.0;
        MPI_Allreduce(&g_rt_ctx.stat_train_ms, &max_tr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&g_rt_ctx.stat_eval_ms,  &max_ev, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(ThisTask == 0) {
            const double hit_pct = (glob_s[1] > 0ULL) ? (100.0 * (double)glob_s[2] / (double)glob_s[1]) : 0.0;
            printf("ML_OP_RT summary: mode=%d calls=%llu cells_tot=%llu cells_ml=%llu cells_ood=%llu "
                   "ml_hit=%.1f%% retrains=%d rmse=%.4f train_ms=%.2f eval_ms=%.2f\n",
                   g_rt_ctx.mode, glob_s[0], glob_s[1], glob_s[2], glob_s[3],
                   hit_pct, g_rt_ctx.retrains, g_rt_ctx.last_rmse, max_tr, max_ev);
            fflush(stdout);
        }
    }
}

#ifdef RADTRANSFER
bool ml_op_rt_standalone_compile_supported(void)
{
#if defined(RT_CHEM_PHOTOION) && !defined(RT_CHEM_PHOTOION_HE)
    return true;
#else
    return false;
#endif
}

bool ml_op_rt_standalone_enabled(void)
{
    return (g_ml_rt_op_mode_param == 1) && ml_op_rt_standalone_compile_supported();
}

void ml_op_rt_prepare_standalone_step(const int *h_indices, int n_active)
{
    (void)h_indices;
#if defined(RT_CHEM_PHOTOION) && !defined(RT_CHEM_PHOTOION_HE)
    if(!ml_op_rt_standalone_enabled()) {return;}
    long long loc_io[3] = {g_rt_ctx.prev_loc_tot, g_rt_ctx.prev_loc_ood, (long long)std::max(0, n_active)};
    long long glob_io[3] = {0, 0, 0};
    g_rt_ctx.prev_loc_tot = 0;
    g_rt_ctx.prev_loc_ood = 0;
    MPI_Allreduce(loc_io, glob_io, 3, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    if(g_rt_ctx.cooldown_steps > 0) {g_rt_ctx.cooldown_steps--;}
    if(g_rt_ctx.published && g_rt_ctx.cooldown_steps == 0 &&
       glob_io[0] >= 512 && glob_io[1] * 5 > glob_io[0] && g_rt_ctx.retrains < 4) {
        g_rt_ctx.published = 0;
        g_rt_ctx.retrains++;
    }
    if(g_rt_ctx.published || glob_io[2] < 64 || g_rt_ctx.train_attempts >= 6) {return;}
    if(g_rt_ctx.cooldown_steps > 0) {return;}

    long long dc = 0, rr = 0;
    ghost_exchange_topology_stamp(&dc, &rr);
    const uint64_t topo_ep = ml_engine_pack_topology_epoch(dc, rr);
    Kokkos::DefaultExecutionSpace ex_tr{};
    if(rt_train_impl(MPI_COMM_WORLD, topo_ep, &ex_tr, /*rmse_tol=*/0.025)) {
        g_rt_ctx.cooldown_steps = 10;
    } else {
        g_rt_ctx.cooldown_steps = 8;
    }
#else
    (void)n_active;
#endif
}

bool ml_op_rt_apply_standalone_device(int *d_map, int n_active, int *n_ood_out)
{
#if defined(RT_CHEM_PHOTOION) && !defined(RT_CHEM_PHOTOION_HE)
    if(!ml_op_rt_standalone_enabled() || !d_map || n_active <= 0 || !n_ood_out) {return false;}
    if(!gizmo_particle_storage_device_reads_in_place()) {return false;}
    *n_ood_out = n_active;
    if(!g_rt_ctx.published || g_rt_ctx.op_id < 0) {return false;}

    const Kokkos::DefaultExecutionSpace exec{};
    const auto t0 = std::chrono::steady_clock::now();
    MlModelIdentity id_rt{};
    MlModelLease l_rt{};
    if(!ml_engine_get_published_identity(g_rt_ctx.op_id, 0, id_rt) ||
       !ml_engine_acquire_lease_pinned_raw(g_rt_ctx.op_id, 0, &exec, id_rt, l_rt, false) ||
       !l_rt.dev_params) {
        if(l_rt.active) {(void)ml_engine_release_lease_raw(l_rt, &exec);}
        return false;
    }

    if(n_active > g_rt_ctx.d_buf_cap) {
        if(g_rt_ctx.d_ood_flag) {gizmo_gpu_free_device(g_rt_ctx.d_ood_flag); g_rt_ctx.d_ood_flag = nullptr;}
        if(g_rt_ctx.d_ood_map)  {gizmo_gpu_free_device(g_rt_ctx.d_ood_map);  g_rt_ctx.d_ood_map  = nullptr;}
        g_rt_ctx.d_ood_flag = (uint8_t *)gizmo_gpu_alloc_device((size_t)n_active * sizeof(uint8_t), "ml_rt_ood_flag");
        g_rt_ctx.d_ood_map  = (int *)    gizmo_gpu_alloc_device((size_t)n_active * sizeof(int),     "ml_rt_ood_map");
        if(!g_rt_ctx.d_ood_flag || !g_rt_ctx.d_ood_map) {
            g_rt_ctx.d_buf_cap = 0;
            (void)ml_engine_release_lease_raw(l_rt, &exec);
            return false;
        }
        g_rt_ctx.d_buf_cap = n_active;
    }

    GIZMO_GPU_ENSURE_ALL_FRESH();
    const double *d_par = l_rt.dev_params;
    const MlRtNormBox norm = g_rt_ctx.norm;
    struct particle_data *kp = P;
    struct gas_cell_data *kc = CellP;
    uint8_t *d_ood = g_rt_ctx.d_ood_flag;
    int     *d_om  = g_rt_ctx.d_ood_map;

    Kokkos::parallel_for("ml_op_rt_eval_gpu", Kokkos::RangePolicy<>(exec, 0, n_active),
        KOKKOS_LAMBDA(const int k) {
            const int i = d_map[k];
            if(kp[i].Type != 0 || !(kc[i].Mass > 0.0)) {d_ood[k] = 0u; return;}
            double dtime = get_particle_timestep_in_physical(i, kp);
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
            dtime *= All.Transport_Subcycle_dt_fraction;
#endif
            if(!(dtime > 0.0)) {d_ood[k] = 0u; return;}
            const double rho_p = (double)kc[i].Density * All.cf_a3inv;
            const double temp  = (double)kc[i].gas_temperature_at_u(kc[i].InternalEnergyPred);
            const double nph   = rt_ionizing_nphot_dev(i, kc);
            if(!(rho_p > 0.0) || !(temp > 0.0) || !isfinite(rho_p) || !isfinite(temp) || !isfinite(nph)) {
                d_ood[k] = 1u; return;
            }
            const double hii0 = DMAX(0.0, DMIN(1.0, (double)kc[i].HII));
            const double ne0  = DMAX(0.0, DMIN(1.5, (double)kc[i].Ne));
            const double xraw[ML_RT_IN_DIM] = {
                log(rho_p / norm.ref_rho),
                log(DMAX(10.0, temp) / 1.0e4),
                log((nph + 1.0e-30) / norm.ref_nphot),
                log((dtime + 1.0e-12) / norm.ref_dt),
                ne0,
                1.0 - hii0
            };
            double xin[ML_RT_IN_DIM];
            for(int d = 0; d < ML_RT_IN_DIM; d++) {
                xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
                if(!isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {d_ood[k] = 1u; return;}
            }
            double yout[2] = {0.0, 0.0};
            rt_mlp_eval_dev(d_par, xin, yout);
            if(!isfinite(yout[0]) || !isfinite(yout[1])) {d_ood[k] = 1u; return;}
            const double hii1 = DMAX(0.0, DMIN(1.0, hii0 + yout[0]));
            kc[i].HII = (MyFloat)hii1;
            kc[i].HI  = (MyFloat)(1.0 - hii1);
            kc[i].Ne  = (MyFloat)hii1;
            d_ood[k] = 0u;
        });

    int n_ood = 0;
    Kokkos::parallel_scan("ml_op_rt_compact_ood", Kokkos::RangePolicy<>(exec, 0, n_active),
        KOKKOS_LAMBDA(const int k, int &update, const bool final_pass) {
            const int is_o = (d_ood[k] != 0u) ? 1 : 0;
            if(final_pass && is_o) {d_om[update] = d_map[k];}
            update += is_o;
        }, n_ood);
    if(n_ood > 0) {
        Kokkos::parallel_for("ml_op_rt_copy_ood", Kokkos::RangePolicy<>(exec, 0, n_ood),
            KOKKOS_LAMBDA(const int k) {d_map[k] = d_om[k];});
    }
    exec.fence("ml_op_rt_eval_done");
    (void)ml_engine_release_lease_raw(l_rt, &exec);

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_rt_ctx.stat_calls++;
    g_rt_ctx.stat_cells_tot += (uint64_t)n_active;
    g_rt_ctx.stat_cells_ood += (uint64_t)n_ood;
    g_rt_ctx.stat_cells_ml  += (uint64_t)(n_active - n_ood);
    g_rt_ctx.stat_eval_ms   += ms;
    g_rt_ctx.prev_loc_tot   += (long long)n_active;
    g_rt_ctx.prev_loc_ood   += (long long)n_ood;
    *n_ood_out = n_ood;
    return true;
#else
    (void)d_map; (void)n_active; (void)n_ood_out;
    return false;
#endif
}

bool ml_op_rt_apply_standalone_host(int *h_indices, int n_active, int *n_ood_out)
{
#if defined(RT_CHEM_PHOTOION) && !defined(RT_CHEM_PHOTOION_HE)
    if(!ml_op_rt_standalone_enabled() || !h_indices || n_active <= 0 || !n_ood_out) {return false;}
    *n_ood_out = n_active;
    if(!g_rt_ctx.published || g_rt_ctx.op_id < 0) {return false;}

    const auto t0 = std::chrono::steady_clock::now();
    MlModelIdentity id_rt{};
    MlModelLease l_rt{};
    if(!ml_engine_get_published_identity(g_rt_ctx.op_id, 0, id_rt) ||
       !ml_engine_acquire_lease_pinned_raw(g_rt_ctx.op_id, 0, nullptr, id_rt, l_rt, true)) {
        return false;
    }
    std::vector<double> rpar(l_rt.arch.n_params, 0.0);
    const bool got_p = ml_engine_copy_leased_params_host(l_rt, rpar.data(), l_rt.arch.n_params);
    (void)ml_engine_release_lease_raw(l_rt, nullptr);
    if(!got_p) {return false;}

    const MlRtNormBox norm = g_rt_ctx.norm;
    std::vector<uint8_t> is_ood((size_t)n_active, 0u);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_active >= 64)
#endif
    for(int k = 0; k < n_active; k++) {
        const int i = h_indices[k];
        if(P[i].Type != 0 || !(CellP[i].Mass > 0.0)) {is_ood[(size_t)k] = 0u; continue;}
        double dtime = get_particle_timestep_in_physical(i, P);
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
        dtime *= All.Transport_Subcycle_dt_fraction;
#endif
        if(!(dtime > 0.0)) {is_ood[(size_t)k] = 0u; continue;}
        const double rho_p = (double)CellP[i].Density * All.cf_a3inv;
        const double temp  = (double)CellP[i].gas_temperature_at_u(CellP[i].InternalEnergyPred);
        const double nph   = rt_ionizing_nphot_dev(i, CellP);
        if(!(rho_p > 0.0) || !(temp > 0.0) || !std::isfinite(rho_p) || !std::isfinite(temp) || !std::isfinite(nph)) {
            is_ood[(size_t)k] = 1u; continue;
        }
        const double hii0 = std::max(0.0, std::min(1.0, (double)CellP[i].HII));
        const double ne0  = std::max(0.0, std::min(1.5, (double)CellP[i].Ne));
        const double xraw[ML_RT_IN_DIM] = {
            log(rho_p / norm.ref_rho),
            log(std::max(10.0, temp) / 1.0e4),
            log((nph + 1.0e-30) / norm.ref_nphot),
            log((dtime + 1.0e-12) / norm.ref_dt),
            ne0,
            1.0 - hii0
        };
        double xin[ML_RT_IN_DIM];
        bool in_box = true;
        for(int d = 0; d < ML_RT_IN_DIM; d++) {
            xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
            if(!std::isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {in_box = false; break;}
        }
        if(!in_box) {is_ood[(size_t)k] = 1u; continue;}
        double yout[2] = {0.0, 0.0};
        rt_mlp_eval_dev(rpar.data(), xin, yout);
        if(!std::isfinite(yout[0]) || !std::isfinite(yout[1])) {is_ood[(size_t)k] = 1u; continue;}
        const double hii1 = std::max(0.0, std::min(1.0, hii0 + yout[0]));
        CellP[i].HII = (MyFloat)hii1;
        CellP[i].HI  = (MyFloat)(1.0 - hii1);
        CellP[i].Ne  = (MyFloat)hii1;
        is_ood[(size_t)k] = 0u;
    }

    int n_ood = 0;
    for(int k = 0; k < n_active; k++) {
        if(is_ood[(size_t)k]) {h_indices[n_ood++] = h_indices[k];}
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_rt_ctx.stat_calls++;
    g_rt_ctx.stat_cells_tot += (uint64_t)n_active;
    g_rt_ctx.stat_cells_ood += (uint64_t)n_ood;
    g_rt_ctx.stat_cells_ml  += (uint64_t)(n_active - n_ood);
    g_rt_ctx.stat_eval_ms   += ms;
    g_rt_ctx.prev_loc_tot   += (long long)n_active;
    g_rt_ctx.prev_loc_ood   += (long long)n_ood;
    *n_ood_out = n_ood;
    return true;
#else
    (void)h_indices; (void)n_active; (void)n_ood_out;
    return false;
#endif
}

bool ml_op_rt_eval_superstep_batch(const int *p_idx, int ng, double dt_w,
                                   const double *rad_e_cross_band,
                                   double *du_rad_out)
{
    if(ng <= 0) {return true;}
    if(!(dt_w > 0.0) || !std::isfinite(dt_w)) {return false;}

    /* 1. Distribute any cross-cut per-band photon energy ledger credits conservatively
     *    across interior gas cells weighted by cell mass (preserving global per-band energy). */
#if defined(RT_EVOLVE_ENERGY)
    if(rad_e_cross_band != nullptr) {
        double m_loc = 0.0, m_glob = 0.0;
        for(int g = 0; g < ng; g++) {
            const int i = p_idx[g];
            if(i >= 0 && i < N_gas && P[i].Type == 0 && P[i].Mass > 0.0) {m_loc += (double)P[i].Mass;}
        }
        MPI_Allreduce(&m_loc, &m_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(m_glob > 1.0e-30) {
            for(int g = 0; g < ng; g++) {
                const int i = p_idx[g];
                if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
                const double w = (double)P[i].Mass / m_glob;
                for(int b = 0; b < N_RT_FREQ_BINS; b++) {
                    const double e_new = std::max(0.0, (double)CellP[i].Rad_E_gamma[b] + w * rad_e_cross_band[b]);
                    CellP[i].Rad_E_gamma[b]      = (MyFloat)e_new;
                    CellP[i].Rad_E_gamma_Pred[b] = (MyFloat)e_new;
                }
            }
        }
    }
#else
    (void)rad_e_cross_band;
#endif

    /* 2. Advance local multi-band radiation absorption/re-emission & Eddington tensor over dt_w
     *    via 4 substeps of exact device/host-portable rt_update_driftkick() + rt_eddington_update_calculation(). */
    constexpr int N_SUB = 4;
    const double dt_sub = dt_w / (double)N_SUB;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(ng >= 64)
#endif
    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        if(du_rad_out) {du_rad_out[g] = 0.0;}
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
        const double u_before = (double)CellP[i].InternalEnergy;
        for(int s = 0; s < N_SUB; s++) {
            rt_update_driftkick(i, dt_sub, 0, P, CellP);
            rt_eddington_update_calculation(i, P, CellP);
        }
        if(du_rad_out) {du_rad_out[g] = (double)CellP[i].InternalEnergy - u_before;}
    }
    return true;
}
#endif /* RADTRANSFER */

#endif /* ML_NEURAL_POTENTIAL */
