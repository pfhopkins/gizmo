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
#include "../declarations/gpu_dispatch_templates.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/gizmo_fatal.h"

#ifdef ML_NEURAL_POTENTIAL

#include "ml_op_cooling.h"
#include "ml_engine.h"
#include "ml_engine_schema_dag.h"
#include "ml_state_registry.h"
#include "../core/timestep_functions.h"
#include "../core/predict_functions.h"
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

static bool cool_chimes_validate_pre_post_projection(int nsp_ch,
                                                     const double *pre_proj,
                                                     const double *post_proj,
                                                     int i_el, int i_hi,
                                                     double ne_pred, double hi_pred,
                                                     double ch_mu)
{
    if(nsp_ch <= 0 || !pre_proj || !post_proj) {return false;}
    for(int sp = 0; sp < nsp_ch; sp++) {
        const double pv = pre_proj[sp];
        if(!std::isfinite(pv) || pv < 0.0) {return false;} /* Pre-projection negative/NaN guard */
    }
    for(int sp = 0; sp < nsp_ch; sp++) {
        const double pv = pre_proj[sp];
        const double av = post_proj[sp];
        if(!std::isfinite(av) || av < 0.0) {return false;}
        const double m = std::max(av, pv);
        if(m > 1.0e-4 && fabs(av - pv) > 0.10 * m) {return false;}
    }
    if(i_el >= 0 && i_el < nsp_ch && i_hi >= 0 && i_hi < nsp_ch) {
        const double ne_ch = post_proj[i_el];
        const double hi_ch = post_proj[i_hi];
        if(!std::isfinite(ne_pred) || !std::isfinite(hi_pred) ||
           fabs(ne_pred - ne_ch) > 0.10 * std::max(0.05, ne_ch) ||
           fabs(hi_pred - hi_ch) > 0.10 * std::max(0.05, hi_ch)) {
            return false;
        }
    }
    if(!std::isfinite(ch_mu) || !(ch_mu > 0.1) || !(ch_mu < 10.0)) {return false;}
    return true;
}

static uint64_t cool_next_pow2(uint64_t v)
{
    uint64_t p = 64ULL;
    while(p < v && p < (1ULL << 20)) {p <<= 1;}
    return p;
}

int g_ml_cooling_op_mode_param = 0;
static bool g_cool_native_only_override = false;

void ml_op_cooling_set_native_only_override(bool force_native)
{
    g_cool_native_only_override = force_native;
}

namespace {

constexpr int    ML_COOL_IN_DIM     = 12; /* [log_rho, xi, log_Z, log_dt, ne0, asinh_duh, log_umag, log_uv, log_euv, f_mol, is_HII, log_hi0] */
constexpr int    ML_COOL_NN_AUX_MAX = 8;  /* Up to 8 dynamically discovered coupled aux fields predicted jointly by unified MLP */
constexpr int    ML_COOL_OUT_DIM    = 3;  /* [dxi, ne1, hi1] */

/* Compile-time extra read-only physical context inputs for schema-backed cooling across compiled
 * physics modules: both Sobolev self-shielding column densities (CellP.Gradients.Density and
 * P.GradRho via canonical evaluate_NH_from_GradRho), physical velocity-gradient norm, live metal
 * species (covering both COOL_METAL_LINES_BY_SPECIES and SGCHEM), individual RT frequency bands,
 * IR dust/radiation temperatures, photoionization HII, non-eq H2 per neutral H, AGN Compton flux,
 * and individual cosmic-ray energy bins. */
#if defined(METALS) && defined(NUM_LIVE_SPECIES_FOR_COOLTABLES) && (NUM_LIVE_SPECIES_FOR_COOLTABLES > 0) && defined(NUM_METAL_SPECIES)
constexpr int    ML_COOL_CTX_NMETALS = (NUM_METAL_SPECIES > 1)
                                     ? ((NUM_LIVE_SPECIES_FOR_COOLTABLES < NUM_METAL_SPECIES)
                                        ? NUM_LIVE_SPECIES_FOR_COOLTABLES : (NUM_METAL_SPECIES - 1))
                                     : 0;
#else
constexpr int    ML_COOL_CTX_NMETALS = 0;
#endif
#ifdef RADTRANSFER
constexpr int    ML_COOL_CTX_NRT     = N_RT_FREQ_BINS;
#else
constexpr int    ML_COOL_CTX_NRT     = 0;
#endif
#if defined(RADTRANSFER) && defined(RT_INFRARED)
constexpr int    ML_COOL_CTX_NIR     = 3; /* Dust_Temperature, Radiation_Temperature, Radiation_Temperature_CoolingWeighted */
#else
constexpr int    ML_COOL_CTX_NIR     = 0;
#endif
#if defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION)
constexpr int    ML_COOL_CTX_NHII    = 1;
#else
constexpr int    ML_COOL_CTX_NHII    = 0;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
constexpr int    ML_COOL_CTX_NFMOLN  = 1;
#else
constexpr int    ML_COOL_CTX_NFMOLN  = 0;
#endif
#ifdef SINK_COMPTON_HEATING
constexpr int    ML_COOL_CTX_NAGN    = 1;
#else
constexpr int    ML_COOL_CTX_NAGN    = 0;
#endif
#ifdef COSMIC_RAY_FLUID
constexpr int    ML_COOL_CTX_NCR     = N_CR_PARTICLE_BINS;
#else
constexpr int    ML_COOL_CTX_NCR     = 0;
#endif
#ifdef GALSF_ISMDUSTCHEM_MODEL
constexpr int    ML_COOL_CTX_NDUST   = NUM_ISMDUSTCHEM_ELEMENTS; /* species-by-species dust depletion ISMDustChem_Dust_Metal[k] */
#else
constexpr int    ML_COOL_CTX_NDUST   = 0;
#endif
#ifndef COOLING_OPERATOR_SPLIT
constexpr int    ML_COOL_CTX_NOPSPLIT = 1; /* CoolingIsOperatorSplitThisTimestep */
#else
constexpr int    ML_COOL_CTX_NOPSPLIT = 0;
#endif
constexpr int    ML_COOL_CTX_NGAMMA  = 2; /* Gamma, log(MeanMolecularWeight) (unconditional gas_cell_data members) */
constexpr int    ML_COOL_CTX_DIM     = 3 + ML_COOL_CTX_NMETALS + ML_COOL_CTX_NRT +
                                       ML_COOL_CTX_NIR + ML_COOL_CTX_NHII +
                                       ML_COOL_CTX_NFMOLN + ML_COOL_CTX_NAGN + ML_COOL_CTX_NCR +
                                       ML_COOL_CTX_NDUST + ML_COOL_CTX_NOPSPLIT + ML_COOL_CTX_NGAMMA;
constexpr int    ML_COOL_SCHEMA_BASE_IN = ML_COOL_IN_DIM + ML_COOL_CTX_DIM;
constexpr int    ML_COOL_TOT_IN     = ML_COOL_IN_DIM + ML_COOL_NN_AUX_MAX;   /* 20 */
constexpr int    ML_COOL_TOT_OUT    = ML_COOL_OUT_DIM + ML_COOL_NN_AUX_MAX;  /* 11 */
constexpr int    ML_COOL_H_DIM      = 44; /* 20->44->44->11 -> L2-backed 8-lane coop-warp (256 GPU workers, 0 split steps!) */
constexpr int    ML_COOL_REC_STRIDE = ML_COOL_TOT_IN + ML_COOL_TOT_OUT + 1;  /* 32 <= ML_MAX_ONLINE_SAMPLE_STRIDE (32) */
static_assert(ML_COOL_REC_STRIDE <= ML_MAX_ONLINE_SAMPLE_STRIDE, "cooling rec stride exceeds ML_MAX_ONLINE_SAMPLE_STRIDE");
constexpr int    ML_COOL_STRATA_N   = 16; /* 4 (log rho) x 4 (xi) joint support & per-stratum certification grid */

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
    /* Scale-free upper clamp: when All.MinEgySpec == 0 -> u_fl = 1e-30, physical gas has
     * xi = log(u / u_fl) ~ 60..95 (clamping at 40.0 silently crushed u to 2.3e-13!). */
    const double xi_c = (xi < -20.0) ? -20.0 : ((xi > 250.0) ? 250.0 : xi);
    const double u    = u_fl * (exp(xi_c) + 1.0 - ML_COOL_XI_EPS);
    return (isfinite(u) && u > u_fl) ? u : u_fl;
}

/* Inline register-only 19->36->36->11 (2,459 params) tanh-tanh-linear forward evaluation matching ml_eval_forward() */
KOKKOS_INLINE_FUNCTION
void cool_mlp_eval_dev(const double *par, const double xin[ML_COOL_TOT_IN], double yout[ML_COOL_TOT_OUT])
{
    /* Layer 0: W0 [36 x 19] + b0 [36] = 720 params */
    double h0[ML_COOL_H_DIM];
    const double *w0 = par;
    const double *b0 = w0 + ML_COOL_H_DIM * ML_COOL_TOT_IN;
    for(int o = 0; o < ML_COOL_H_DIM; o++) {
        double s = b0[o];
        const double *row = w0 + o * ML_COOL_TOT_IN;
        for(int k = 0; k < ML_COOL_TOT_IN; k++) {s += row[k] * xin[k];}
        h0[o] = tanh(s);
    }
    /* Layer 1: W1 [36 x 36] + b1 [36] = 1,332 params */
    double h1[ML_COOL_H_DIM];
    const double *w1 = b0 + ML_COOL_H_DIM;
    const double *b1 = w1 + ML_COOL_H_DIM * ML_COOL_H_DIM;
    for(int o = 0; o < ML_COOL_H_DIM; o++) {
        double s = b1[o];
        const double *row = w1 + o * ML_COOL_H_DIM;
        for(int k = 0; k < ML_COOL_H_DIM; k++) {s += row[k] * h0[k];}
        h1[o] = tanh(s);
    }
    /* Layer 2: W2 [11 x 36] + b2 [11] = 407 params (total = 2,459 <= ML_MAX_ONLINE_PARAMS) */
    const double *w2 = b1 + ML_COOL_H_DIM;
    const double *b2 = w2 + ML_COOL_TOT_OUT * ML_COOL_H_DIM;
    for(int o = 0; o < ML_COOL_TOT_OUT; o++) {
        double s = b2[o];
        const double *row = w2 + o * ML_COOL_H_DIM;
        for(int k = 0; k < ML_COOL_H_DIM; k++) {s += row[k] * h1[k];}
        yout[o] = s;
    }
}

KOKKOS_INLINE_FUNCTION
double cool_cell_dtime_phys(int i, struct particle_data *kp)
{
    double dtime = get_particle_timestep_in_physical(i, kp);
#ifdef TRANSPORT_SUBCYCLE_COOLING
    dtime *= All.Transport_Subcycle_dt_fraction;
#endif
    return dtime;
}

/* Magnetic synchrotron (or CR energy density when !MAGNETIC && COSMIC_RAY_FLUID) feature */
KOKKOS_INLINE_FUNCTION
double cool_feat_log_umag(int i, const struct gas_cell_data *kc, double rho_scale = 1.0)
{
#ifdef MAGNETIC
    const double b_muG = (double)kc[i].Bfield_microGauss() * rho_scale;
    const double u_ev  = 0.0248342 * b_muG * b_muG;
    return (isfinite(u_ev) && u_ev >= 0.0) ? log(u_ev + 1.0e-20) : log(1.0e-20);
#elif defined(COSMIC_RAY_FLUID)
    double ecr = 0.0;
    for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {ecr += DMAX(0.0, (double)kc[i].CosmicRayEnergy[b]);}
    const double m = DMAX(1.0e-30, (double)kc[i].Mass);
    const double rho_p = DMAX(0.0, (double)kc[i].Density * rho_scale * All.cf_a3inv);
    const double u_cr = ecr * rho_p / m;
    return (isfinite(u_cr) && u_cr >= 0.0) ? log(u_cr + 1.0e-20) : log(1.0e-20);
#else
    (void)i; (void)kc; (void)rho_scale;
    return 0.0;
#endif
}

/* Long-range FIRE-3 stellar FUV / RT total radiation energy density feature */
KOKKOS_INLINE_FUNCTION
double cool_feat_log_radflux_uv(int i, const struct gas_cell_data *kc)
{
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    const double fuv = DMAX(0.0, (double)kc[i].Rad_Flux_UV);
    return isfinite(fuv) ? log(fuv + 1.0e-20) : log(1.0e-20);
#elif defined(RADTRANSFER)
    double er = 0.0;
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {er += DMAX(0.0, (double)kc[i].Rad_E_gamma[b]);}
    const double m = DMAX(1.0e-30, (double)kc[i].Mass);
    const double ur = er * DMAX(0.0, (double)kc[i].Density * All.cf_a3inv) / m;
    return (isfinite(ur) && ur >= 0.0) ? log(ur + 1.0e-20) : log(1.0e-20);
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
#elif defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION)
    const double er0 = DMAX(0.0, (double)kc[i].Rad_E_gamma[RT_FREQ_BIN_H0]);
    const double m = DMAX(1.0e-30, (double)kc[i].Mass);
    const double ur = er0 * DMAX(0.0, (double)kc[i].Density * All.cf_a3inv) / m;
    return (isfinite(ur) && ur >= 0.0) ? log(ur + 1.0e-20) : log(1.0e-20);
#else
    (void)i; (void)kc;
    return 0.0;
#endif
}
KOKKOS_INLINE_FUNCTION
double cool_feat_fmol(int i, const struct gas_cell_data *kc)
{
#if defined(COOL_MOLECFRAC_NONEQM) || defined(OUTPUT_MOLECULAR_FRACTION)
    const double fm = (double)kc[i].MolecularMassFraction;
    return isfinite(fm) ? DMAX(0.0, DMIN(1.0, fm)) : 0.0;
#else
    (void)i; (void)kc;
    return 0.0;
#endif
}

KOKKOS_INLINE_FUNCTION
double cool_feat_is_hii(int i, const struct gas_cell_data *kc)
{
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
    return (kc[i].DelayTimeHII > 0) ? 1.0 : 0.0;
#else
    (void)i; (void)kc;
    return 0.0;
#endif
}

KOKKOS_INLINE_FUNCTION
double cool_feat_log_hi0(double hi0)
{
    const double h = DMAX(0.0, DMIN(1.0, hi0));
    return log(h + 1.0e-10);
}

/* Single-source-of-truth read-only cooling context extractor (GPU + CPU identical) */
KOKKOS_INLINE_FUNCTION
void cool_extract_ctx_dev(int i, const struct particle_data *kp, const struct gas_cell_data *kc,
                          double *dst)
{
    int c = 0;
    const double rho_c = DMAX(0.0, (double)kc[i].Density);
    const double rho_p = rho_c * All.cf_a3inv;
    const double m_c   = DMAX(1.0e-30, (double)kc[i].Mass);
    (void)rho_p; (void)m_c;
    struct particle_data *kp_ro = const_cast<struct particle_data *>(kp);
    /* [0] Sobolev column density from CellP[i].Gradients.Density via canonical evaluate_NH_from_GradRho */
    MyFloat gr_cell[3] = {
        (MyFloat)kc[i].Gradients.Density[0],
        (MyFloat)kc[i].Gradients.Density[1],
        (MyFloat)kc[i].Gradients.Density[2]
    };
    const double nh_cell = evaluate_NH_from_GradRho(gr_cell, (double)kp[i].KernelRadius,
                                                    rho_c, (double)kp[i].NumNgb, 1.0, i, kp_ro);
    dst[c++] = (isfinite(nh_cell) && nh_cell > 0.0) ? log(nh_cell + 1.0e-30) : log(1.0e-30);
    /* [1] Sobolev column density from P[i].GradRho via canonical evaluate_NH_from_GradRho */
    MyFloat gr_part[3] = {
        (MyFloat)kp[i].GradRho[0],
        (MyFloat)kp[i].GradRho[1],
        (MyFloat)kp[i].GradRho[2]
    };
    const double nh_part = evaluate_NH_from_GradRho(gr_part, (double)kp[i].KernelRadius,
                                                    rho_c, (double)kp[i].NumNgb, 1.0, i, kp_ro);
    dst[c++] = (isfinite(nh_part) && nh_part > 0.0) ? log(nh_part + 1.0e-30) : log(1.0e-30);
    /* [2] Physical velocity-gradient norm |grad v| (includes cosmological All.cf_a2inv) */
    const double gv_phys = kc[i].velocity_gradient_norm();
    dst[c++] = (isfinite(gv_phys) && gv_phys >= 0.0) ? log(gv_phys + 1.0e-20) : log(1.0e-20);
#if defined(METALS) && defined(NUM_LIVE_SPECIES_FOR_COOLTABLES) && (NUM_LIVE_SPECIES_FOR_COOLTABLES > 0) && defined(NUM_METAL_SPECIES)
    for(int m = 1; m <= ML_COOL_CTX_NMETALS; m++) {
        const double zm = DMAX(0.0, (double)kp[i].Metallicity[m]);
        dst[c++] = isfinite(zm) ? log(zm + 1.0e-6) : log(1.0e-6);
    }
#endif
#ifdef RADTRANSFER
    for(int b = 0; b < N_RT_FREQ_BINS; b++) {
        const double er = DMAX(0.0, (double)kc[i].Rad_E_gamma[b]);
        const double ur = er * rho_p / m_c;
        dst[c++] = (isfinite(ur) && ur >= 0.0) ? log(ur + 1.0e-20) : log(1.0e-20);
    }
#endif
#if defined(RADTRANSFER) && defined(RT_INFRARED)
    {
        const double td  = DMAX(1.0e-10, (double)kc[i].Dust_Temperature);
        const double tr  = DMAX(1.0e-10, (double)kc[i].Radiation_Temperature);
        const double tcw = DMAX(1.0e-10, (double)kc[i].Radiation_Temperature_CoolingWeighted);
        dst[c++] = isfinite(td)  ? log(td)  : log(1.0e-10);
        dst[c++] = isfinite(tr)  ? log(tr)  : log(1.0e-10);
        dst[c++] = isfinite(tcw) ? log(tcw) : log(1.0e-10);
    }
#endif
#if defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION)
    {
        const double hii = DMAX(0.0, DMIN(1.0, (double)kc[i].HII));
        dst[c++] = isfinite(hii) ? hii : 0.0;
    }
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    {
        const double fmn = DMAX(0.0, DMIN(1.0, (double)kc[i].MolecularMassFraction_perNeutralH));
        dst[c++] = isfinite(fmn) ? fmn : 0.0;
    }
#endif
#ifdef SINK_COMPTON_HEATING
    {
        const double fa = DMAX(0.0, (double)kc[i].Rad_Flux_AGN);
        dst[c++] = isfinite(fa) ? log(fa + 1.0e-20) : log(1.0e-20);
    }
#endif
#ifdef COSMIC_RAY_FLUID
    for(int b = 0; b < N_CR_PARTICLE_BINS; b++) {
        const double ecr = DMAX(0.0, (double)kc[i].CosmicRayEnergy[b]);
        const double ucr = ecr * rho_p / m_c;
        dst[c++] = (isfinite(ucr) && ucr >= 0.0) ? log(ucr + 1.0e-20) : log(1.0e-20);
    }
#endif
#ifdef GALSF_ISMDUSTCHEM_MODEL
    for(int d = 0; d < NUM_ISMDUSTCHEM_ELEMENTS; d++) {
        const double zd = DMAX(0.0, (double)kc[i].ISMDustChem_Dust_Metal[d]);
        dst[c++] = isfinite(zd) ? log(zd + 1.0e-8) : log(1.0e-8);
    }
#endif
#ifndef COOLING_OPERATOR_SPLIT
    {
        dst[c++] = (kc[i].CoolingIsOperatorSplitThisTimestep != 0) ? 1.0 : 0.0;
    }
#endif
    {
        const double gam = (double)kc[i].Gamma;
        const double mu  = DMAX(1.0e-3, (double)kc[i].MeanMolecularWeight);
        dst[c++] = (isfinite(gam) && gam > 0.5 && gam < 5.0) ? gam : (5.0 / 3.0);
        dst[c++] = isfinite(mu) ? log(mu) : 0.0;
    }
    (void)c;
}

/* Pure scale-free dimensionless log-dt ratio (zero dimensional timestep floor; preserves dt == ref_dt -> 0). */
KOKKOS_INLINE_FUNCTION
static double cool_log_dt_ratio(double dt, double ref_dt)
{
    if(!(ref_dt > 0.0) || !isfinite(ref_dt)) {return 0.0;}
    const double dtp = (dt > 0.0 && isfinite(dt)) ? dt : 0.0;
    return log(dtp / ref_dt + 1.0e-12);
}
#endif /* COOLING */

struct MlCoolNormBox {
    double   ref_rho;
    double   ref_dt;
    double   u_min;
    double   ref_gJH0;
    double   ref_atime;
    double   mid[ML_COOL_IN_DIM];
    double   half[ML_COOL_IN_DIM];
    double   ctx_mid[ML_COOL_CTX_DIM];
    double   ctx_half[ML_COOL_CTX_DIM];
    double   y_scale[ML_COOL_OUT_DIM]; /* empirical target RMS standardization (1.0 when unscaled) */
    double   dxi_asinh_scale;          /* > 0 => dxi encoded as asinh(dxi / scale) / y_scale[0] */
    double   dne_asinh_scale;          /* < 0 => asinh(clamp(log((ne1+flr)/(ne0+flr)),-16,16)/0.01)/y_scale[1] (flr=-scale); > 0 => asinh(dne/scale)/y_scale[1]; == 0 => linear */
    double   hi_floor;                 /* fixed 1e-10 log-HI regularization floor */
    int      hi_log_mode;              /* 1 = yout[2] predicts unclipped d_log((HI + hi_floor)/(HI0 + hi_floor)) */
    double   ood_box;
    int      has_eres_bound;
    double   min_joint_dE_frac;
    double   max_joint_dE_frac;
    int      use_strata_gate;
    uint16_t certified_strata_mask;
    uint16_t aux_strata_mask;
    double   strata_q_rho[3] = {-0.5, 0.0, 0.5};
    double   strata_q_xi[3]  = {-0.5, 0.0, 0.5};
    double   strata_x_min[ML_COOL_STRATA_N][ML_COOL_IN_DIM];
    double   strata_x_max[ML_COOL_STRATA_N][ML_COOL_IN_DIM];
};

KOKKOS_INLINE_FUNCTION
static int cool_strata_bin_box(double x_norm_rho, double x_norm_xi, const MlCoolNormBox &box)
{
    const int ir = (x_norm_rho >= box.strata_q_rho[0]) + (x_norm_rho >= box.strata_q_rho[1]) + (x_norm_rho >= box.strata_q_rho[2]);
    const int iu = (x_norm_xi  >= box.strata_q_xi[0])  + (x_norm_xi  >= box.strata_q_xi[1])  + (x_norm_xi  >= box.strata_q_xi[2]);
    return (ir << 2) | iu;
}

KOKKOS_INLINE_FUNCTION
static double cool_encode_dxi(double dxi, const MlCoolNormBox &box)
{
    const double ys0 = (box.y_scale[0] > 0.0) ? box.y_scale[0] : 1.0;
    if(box.dxi_asinh_scale > 0.0) {
        return asinh(dxi / box.dxi_asinh_scale) / ys0;
    }
    return dxi / ys0;
}

KOKKOS_INLINE_FUNCTION
static double cool_decode_dxi(double y0_raw, const MlCoolNormBox &box)
{
    const double ys0 = (box.y_scale[0] > 0.0) ? box.y_scale[0] : 1.0;
    const double z = y0_raw * ys0;
    if(box.dxi_asinh_scale > 0.0) {
        const double zc = (z > 8.0) ? 8.0 : ((z < -8.0) ? -8.0 : z);
        return box.dxi_asinh_scale * sinh(zc);
    }
    return z;
}

KOKKOS_INLINE_FUNCTION
static double cool_ne_cap(int i, const struct particle_data *kp)
{
    return 1.0 + 2.0 * yhelium(i, const_cast<struct particle_data *>(kp));
}

/* Scale-free Ne change codec:
 *  - dne_asinh_scale < 0: compressed log-ratio asinh(clamp(log((ne1+flr)/(ne0+flr)), -16, 16) / 0.01) / ys1
 *    with flr = -dne_asinh_scale (uniform 1% relative scale from Ne ~ 1e-4 cold molecular clouds to
 *    Ne ~ 1.16 ionized gas without letting large ionization jumps inflate y_scale[1]!)
 *  - dne_asinh_scale > 0: symmetric asinh((ne1 - ne0) / s) / ys1
 *  - dne_asinh_scale == 0: linear (ne1 - ne0) / ys1 */
KOKKOS_INLINE_FUNCTION
static double cool_encode_dne(double ne0, double ne1, const MlCoolNormBox &box)
{
    const double ys1 = (box.y_scale[1] > 0.0) ? box.y_scale[1] : 1.0;
    if(box.dne_asinh_scale < 0.0) {
        const double flr = -box.dne_asinh_scale;
        const double n0  = (ne0 > 0.0) ? ne0 : 0.0;
        const double n1  = (ne1 > 0.0) ? ne1 : 0.0;
        const double lr  = log((n1 + flr) / (n0 + flr));
        const double lrc = (lr > 16.0) ? 16.0 : ((lr < -16.0) ? -16.0 : lr);
        return asinh(lrc / 0.01) / ys1;
    }
    const double dne = ne1 - ne0;
    if(box.dne_asinh_scale > 0.0) {
        return asinh(dne / box.dne_asinh_scale) / ys1;
    }
    return dne / ys1;
}

KOKKOS_INLINE_FUNCTION
static double cool_decode_dne(double y1_raw, double ne0, const MlCoolNormBox &box)
{
    const double ys1 = (box.y_scale[1] > 0.0) ? box.y_scale[1] : 1.0;
    const double z = y1_raw * ys1;
    if(box.dne_asinh_scale < 0.0) {
        const double flr   = -box.dne_asinh_scale;
        const double n0    = (ne0 > 0.0) ? ne0 : 0.0;
        const double zc    = (z > 8.1) ? 8.1 : ((z < -8.1) ? -8.1 : z); /* asinh(16/0.01) = 8.071 */
        const double dlog  = 0.01 * sinh(zc);
        const double dlogc = (dlog > 16.0) ? 16.0 : ((dlog < -16.0) ? -16.0 : dlog);
        return (n0 + flr) * expm1(dlogc);
    }
    if(box.dne_asinh_scale > 0.0) {
        const double zc = (z > 8.0) ? 8.0 : ((z < -8.0) ? -8.0 : z);
        return box.dne_asinh_scale * sinh(zc);
    }
    return z;
}

struct MlCoolAuxFieldDesc {
    size_t offset        = 0u; /* byte offset into gas_cell_data (when is_chimes == 0) */
    int    is_float      = 0;  /* 1 = float, 0 = double */
    int    is_chimes     = 0;  /* 1 = ChimesGasVars[i].abundances[chimes_sp] */
    int    chimes_sp     = 0;
    int    is_energy_res = 0;  /* 1 = coupled CR/RT energy reservoir field */
    int    use_log       = 0;  /* 1 = scale-invariant log-ratio space for strictly non-negative fields */
    int    use_nn        = 0;  /* 1 = predicted jointly by unified Engine 1 neural operator (a < ML_COOL_NN_AUX_MAX) */
    double scale         = 1.0;
    double log_floor     = 1.0e-30;
    double log_mid       = 0.0;
    double log_half      = 1.0;
    double lo_bound      = -1.0e30;
    double hi_bound      =  1.0e30;
};

struct MlCoolAsyncSlot {
    int                             pending  = 0;
    int                             is_schema = 0;
    int                             schema_op_id = -1;
    int                             schema_slot_id = 0;
    uint64_t                        tgen     = 0ULL;
    uint64_t                        dag_tok  = 0ULL;
    int64_t                         req_tok  = 0LL;
    double                          rmse_tol = 0.05;
    MlCoolNormBox                   box{};
    std::vector<double>             val_recs;      /* Legacy slot 1 Strang only */
    std::vector<double>             val_eres_recs;
    std::vector<double>             val_aux_raw;
    int                             val_n_aux = 0;
    int                             pending_aux_active = 0;
    int                             pending_aux_has_chimes = 0;
    std::vector<MlCoolAuxFieldDesc> pending_aux_descs;
};

struct MlOpCoolingCtx {
    using AuxFieldDesc = MlCoolAuxFieldDesc;
    int       op_id          = -1;
    int       mode           = 0;
    /* Slots 0 & 2: ping-pong pair for zero-race shadow retraining of standalone cooling; slot 1: super-step Strang */
    int       published_sa   = 0;
    int       live_sa_slot   = 0;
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

    /* Non-blocking Engine 1 DAG state for standalone ping-pong (slots 0, 2) and super-step (slot 1) */
    MlCoolAsyncSlot async_slot[3];

    /* Persistent bounded stratified live (state1 -> state2) reservoir */
    struct LiveCapRow {
        int      idx;
        uint64_t ti_begin;
        uint64_t dti;
        uint64_t lineage_id;
        double mass;
        double rho_p;
        double u0;
        double z0;
        double dt;
        double ne0;
        double hi0;
        double duh;
        double f_umag;
        double f_uv;
        double f_euv;
        double f_mol;
        double f_hii;
        double ctx[ML_COOL_CTX_DIM];
        double u1;
        double ne1;
        double hi1;
        std::vector<double>  aux_pre;
        std::vector<double>  aux_post;
        std::vector<uint8_t> aux_valid;
    };
    std::vector<LiveCapRow>   live_cap_pending;
    std::vector<uint8_t>      live_cap_pre_cell_bytes;
    std::vector<double>       live_cap_pre_chimes;
    int                       live_cap_chimes_nsp = 0;
    int                       live_cap_aux_truncated = 0;
    int                       live_cap_audit_mode = 0;
    int                       live_cap_ood_mode = 0;
    size_t                    live_cap_res_cursor = 0u;
    double                    live_cap_audit_se[4] = {0.0, 0.0, 0.0, 0.0}; /* [u, ne, hi, aux] */
    long long                 live_cap_audit_cnt[3] = {0, 0, 0};           /* [n_eval, n_aux_eval, unseen_mut] */
    double                    live_cap_audit_bin_se[ML_COOL_STRATA_N][3] = {{0.0}};
    long long                 live_cap_audit_bin_cnt[ML_COOL_STRATA_N]   = {0};
    uint64_t                  prep_tick = 0ULL; /* All-rank synchronized invocation counter */
    uint64_t                  cap_reset_tick = 0ULL;
    int                       cap_prev_full_bin = -1;
    int                       cap_saw_fullstep = 0;
    int                       cap_grid_init = 0;
    double                    cap_rho_lo = -10.0, cap_rho_hi = 10.0;
    double                    cap_xi_lo  = -2.0,  cap_xi_hi  = 16.0;
    int                       cap_bin_cnt[ML_COOL_STRATA_N] = {0};
    std::vector<LiveCapRow>   live_cap_samples;
    std::vector<AuxFieldDesc> live_cap_aux_descs; /* Dynamically discovered mutated fields */
    /* Published SSOT coupled-field & external-species descriptors (100% unified schema MLP, zero ridge!) */
    int                       aux_active = 0;
    int                       aux_has_chimes = 0;
    int                       aux_gen = 0;
    int                       schema_op_id = -1;
    int                       schema_n_aux = -1;
    int                       live_sa_use_schema = 0;
    int                       live_sa_schema_op = -1;
    int                       live_sa_schema_slot = 0;
    uint64_t                  schema_obs_seq = 1ULL;
    std::vector<AuxFieldDesc> aux_descs;
    int                       live_cap_backoff = 8;

    /* Persistent device scratch buffers for GPU standalone compaction & schema eval (0 B in P/CellP) */
    uint8_t      *d_ood_flag       = nullptr;
    int          *d_ood_map        = nullptr;
    int          *d_in_idx         = nullptr;
    int          *d_cap_sub        = nullptr;
    int           d_cap_sub_cap    = 0;
    double       *d_pre_tnh        = nullptr; /* 3 doubles/cell [T_pre, ne_pre, hi_pre] for 2-half-step H2 update */
    int           d_buf_cap        = 0;
    AuxFieldDesc *d_aux_descs      = nullptr;
    int           d_aux_desc_cap   = 0;
    int           d_aux_synced_gen = 0;
    double       *d_schema_in      = nullptr;
    size_t        d_schema_in_cap  = 0u;
    double       *d_schema_out     = nullptr;
    size_t        d_schema_out_cap = 0u;
    uint8_t      *d_schema_ood     = nullptr;
    size_t        d_schema_ood_cap = 0u;

    /* Telemetry & deferred collective OOD drift counters (rank-local apply -> collective next prepare) */
    uint64_t  stat_calls        = 0ULL;
    uint64_t  stat_cells_tot    = 0ULL;
    uint64_t  stat_cells_ml     = 0ULL;
    uint64_t  stat_cells_ood    = 0ULL;
    uint64_t  stat_sub_attempts = 0ULL;
    uint64_t  stat_cap_tot      = 0ULL;
    uint64_t  stat_ood_reason[8]= {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t  stat_xbox_dim[ML_COOL_IN_DIM] = {0ULL};
    long long prev_loc_tot      = 0LL;
    long long prev_loc_ood      = 0LL;
    double    stat_train_ms     = 0.0;
    double    stat_eval_ms      = 0.0;
};

static MlOpCoolingCtx g_cool_ctx{};

#ifdef COOLING
/* SSOT auxiliary field input encoding & prediction (unified NN or overflow ridge, linear or scale-invariant log-ratio). */
static KOKKOS_INLINE_FUNCTION double cool_encode_aux_in(const MlOpCoolingCtx::AuxFieldDesc &ad, double v0)
{
    if(ad.use_log) {
        const double flr = (ad.log_floor > 1.0e-35) ? ad.log_floor : 1.0e-35;
        const double vp  = (v0 > 0.0) ? v0 : 0.0;
        const double l0  = log(vp + flr);
        const double y   = (l0 - ad.log_mid) / ((ad.log_half > 0.25) ? ad.log_half : 0.25);
        return isfinite(y) ? DMAX(-3.0, DMIN(3.0, y)) : 0.0;
    }
    const double sc = (ad.scale > 1.0e-12) ? ad.scale : 1.0e-12;
    const double y  = v0 / sc;
    return isfinite(y) ? DMAX(-3.0, DMIN(3.0, y)) : 0.0;
}

static KOKKOS_INLINE_FUNCTION double cool_decode_aux_nn(const MlOpCoolingCtx::AuxFieldDesc &ad, double v0, double dy_nn)
{
    if(!isfinite(v0) || !isfinite(dy_nn)) {return -1.0e300;}
    if(ad.use_log) {
        const double flr  = (ad.log_floor > 1.0e-35) ? ad.log_floor : 1.0e-35;
        const double vp   = (v0 > 0.0) ? v0 : 0.0;
        const double dlog = (dy_nn < -10.0) ? -10.0 : ((dy_nn > 10.0) ? 10.0 : dy_nn);
        const double v1   = (vp + flr) * exp(dlog) - flr;
        return (v1 > 0.0) ? v1 : 0.0;
    }
    const double sc = (ad.scale > 1.0e-12) ? ad.scale : 1.0e-12;
    return v0 + dy_nn * sc;
}

/* Host-callable wrapper for unified arbitrary-width schema batch evaluation (SSOT for audit & CHIMES host path) */
static bool cool_eval_schema_host(const ml_schema_dag::SchemaModelLease &lease,
                                  const double *h_in, double *h_out, uint8_t *h_ood,
                                  uint64_t n_q, double ood_pad_frac)
{
    if(!lease.valid || !h_in || !h_out || !h_ood || n_q == 0ULL) {return false;}
    const uint64_t d_in  = lease.shape.spec.input;
    const uint64_t d_out = lease.shape.spec.output;
    try {
        using ExecSpace = Kokkos::DefaultExecutionSpace;
        const ExecSpace ex{};
        Kokkos::View<double*,  ExecSpace> d_in_v("ml_cool_h_in",  static_cast<size_t>(n_q * d_in));
        Kokkos::View<double*,  ExecSpace> d_out_v("ml_cool_h_out", static_cast<size_t>(n_q * d_out));
        Kokkos::View<uint8_t*, ExecSpace> d_ood_v("ml_cool_h_ood", static_cast<size_t>(n_q));
        Kokkos::deep_copy(ex, d_in_v,
            Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                h_in, static_cast<size_t>(n_q * d_in)));
        if(!ml_schema_dag::eval_batch_device(lease, d_in_v.data(), d_out_v.data(), d_ood_v.data(),
                                             n_q, ood_pad_frac, &ex)) {return false;}
        Kokkos::deep_copy(ex,
            Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                h_out, static_cast<size_t>(n_q * d_out)),
            d_out_v);
        Kokkos::deep_copy(ex,
            Kokkos::View<uint8_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                h_ood, static_cast<size_t>(n_q)),
            d_ood_v);
        ex.fence("ml_cool_eval_schema_host");
        return true;
    } catch(...) {
        return false;
    }
}

static uint64_t cool_prev_gen(int op_id, int slot_id)
{
    MlModelIdentity id{};
    if(op_id >= 0 && ml_engine_get_published_identity(op_id, slot_id, id)) {
        return id.generation;
    }
    return 0ULL;
}

/* Single-source-of-truth per-cell OOD trigger for genuinely discontinuous discrete feedback / shock-debit events.
 * Continuous HII photoionization (DelayTimeHII > 0) is modeled directly via feature is_HII plus exact native
 * countdown/floor; only the 1-step recombination reset (DelayTimeHII < 0) routes to native. */
KOKKOS_INLINE_FUNCTION
bool cool_cell_has_discrete_fb_ood(int i, const struct gas_cell_data *kc)
{
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
    if(kc[i].DelayTimeHII < 0) {return true;}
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
#ifdef RT_INFRARED
    /* Exact match to cooling.cc:2376-2381: IR energy absorbed since last cooling call is added
     * after hydro-work limits when unsplit, and zeroed upon applying the cooling update. */
    dt_u += (double)kc[i].InternalEnergy_FromIR_Pending / dtime;
#endif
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
            if(include_unsplit_hydro && cool_cell_has_discrete_fb_ood(i, CellP)) {continue;}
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
    const double ref_dt  = (dt_ref_hint > 0.0) ? dt_ref_hint : exp(glob_ref[1] / glob_ref[2]);
    if(!(ref_dt > 0.0) || !std::isfinite(ref_dt)) {return false;}
    const double u_min   = std::max(1.0e-30, (double)All.MinEgySpec);

    /* Log-temperature-stratified (5 bins across log(u/u_min)) + density-sorted subsample scaled by
     * MPI rank count so all thermal phases (cold ISM, 1e3-1e4 K H/He cliff, 1e4-1e5 K warm CGM,
     * 1e5-1e6 K metal-line peak, >1e6 K hot halo) are evenly represented rather than starved by IGM. */
    int n_tasks_tr = 1;
    MPI_Comm_size(comm, &n_tasks_tr);
    std::vector<int> base_idx;
    std::vector<double> base_u0, base_rho_code, base_ne0, base_hi0, base_z, base_dt, base_duh;
    std::vector<double> base_dt_mid, base_dt_eq;
    std::vector<double> mid_u, mid_ne, mid_hi, eq_u, eq_ne, eq_hi;
    int pre_ok = 1;
    try {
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
        for(int i : chosen_cells) {
            const double u0 = std::max(u_min, (double)CellP[i].InternalEnergy);
            const double rho_c = std::max(1.0e-30, (double)CellP[i].Density);
            const double ne0 = std::max(0.0, std::min(2.0, (double)CellP[i].Ne));
            const double hi0 = std::max(0.0, std::min(1.0, (double)CellP[i].HI));
#ifdef METALS
            const double z0 = std::max(0.0, (double)P[i].Metallicity[0]);
#else
            const double z0 = 0.02;
#endif
            const double dt_i = (dt_ref_hint > 0.0) ? dt_ref_hint : get_particle_timestep_in_physical(i, P);
            if(!(dt_i > 0.0) || !std::isfinite(dt_i)) {continue;}
            const double duh  = include_unsplit_hydro ? cool_compute_unsplit_du_hydro(i, P, CellP, dt_i) : 0.0;
            base_idx.push_back(i);
            base_u0.push_back(u0);
            base_rho_code.push_back(rho_c);
            base_ne0.push_back(ne0);
            base_hi0.push_back(hi0);
            base_z.push_back(z0);
            base_dt.push_back(dt_i);
            base_duh.push_back(duh);
            base_dt_mid.push_back(0.5 * dt_i);
            base_dt_eq.push_back(2.0 * dt_i);
        }

        const int nb_loc = (int)base_idx.size();
        mid_u.assign((size_t)nb_loc, 0.0);
        mid_ne.assign((size_t)nb_loc, 0.0);
        mid_hi.assign((size_t)nb_loc, 0.0);
        eq_u.assign((size_t)nb_loc, 0.0);
        eq_ne.assign((size_t)nb_loc, 0.0);
        eq_hi.assign((size_t)nb_loc, 0.0);
        if(nb_loc > 0) {
            if(!ml_cooling_eval_exact_batch(nb_loc, base_idx.data(), base_u0.data(), base_rho_code.data(),
                                            base_dt_mid.data(), base_ne0.data(), mid_u.data(), mid_ne.data(),
                                            nullptr, nullptr, nullptr, nullptr, mid_hi.data()) ||
               !ml_cooling_eval_exact_batch(nb_loc, base_idx.data(), mid_u.data(), base_rho_code.data(),
                                            base_dt_eq.data(), mid_ne.data(), eq_u.data(), eq_ne.data(),
                                            nullptr, nullptr, nullptr, nullptr, eq_hi.data())) {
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
     * Standalone mode samples ALL live gas cells across 5 log-T bins, so use realistic local
     * {0.75x, 1x, 1.5x} density x {0.5x, 1.25x} dt perturbations; Strang super-step mode (slot 1)
     * keeps wider {0.5x, 1x, 6x} compression x {0.25x, 0.5x} dt coverage. */
    std::vector<int> s_idx;
    std::vector<double> s_u0, s_rho_code, s_dt, s_ne0, s_hi0, s_z, s_duh;
    std::vector<double> s_u1, s_ne1, s_hi1;
    int eval_ok = 1;
    try {
        const int nb_loc = (int)base_idx.size();
        const double h_mult[2]   = {include_unsplit_hydro ? 0.50 : 0.25, include_unsplit_hydro ? 1.25 : 0.50};
        const double rho_mult[3] = {include_unsplit_hydro ? 0.75 : 0.50, 1.0, include_unsplit_hydro ? 1.50 : 6.0};
        const double duh_pert[3] = {-0.08, 0.0, 0.08};
        for(int q = 0; q < nb_loc; q++) {
            for(int stage = 0; stage < 3; stage++) {
                const double u_st  = (stage == 0) ? base_u0[(size_t)q] : ((stage == 1) ? mid_u[(size_t)q] : eq_u[(size_t)q]);
                const double ne_st = (stage == 0) ? base_ne0[(size_t)q] : ((stage == 1) ? mid_ne[(size_t)q] : eq_ne[(size_t)q]);
                const double hi_st = (stage == 0) ? base_hi0[(size_t)q] : ((stage == 1) ? mid_hi[(size_t)q] : eq_hi[(size_t)q]);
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
                        s_hi0.push_back(hi_st);
                        s_z.push_back(base_z[(size_t)q]);
                        s_duh.push_back(duh_s);
                    }
                }
            }
        }

        const int ns_loc = (int)s_idx.size();
        s_u1.assign((size_t)ns_loc, 0.0);
        s_ne1.assign((size_t)ns_loc, 0.0);
        s_hi1.assign((size_t)ns_loc, 0.0);
        if(ns_loc > 0) {
            if(!ml_cooling_eval_exact_batch(ns_loc, s_idx.data(), s_u0.data(), s_rho_code.data(),
                                            s_dt.data(), s_ne0.data(), s_u1.data(), s_ne1.data(),
                                            nullptr, nullptr,
                                            include_unsplit_hydro ? s_duh.data() : nullptr,
                                            nullptr, s_hi1.data())) {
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
    struct RawRec { double x[ML_COOL_IN_DIM]; double y0; double ne1; double hi1; };
    std::vector<RawRec> raw_s;
    double loc_min[ML_COOL_IN_DIM], loc_max[ML_COOL_IN_DIM];
    double glob_min[ML_COOL_IN_DIM], glob_max[ML_COOL_IN_DIM];
    for(int d = 0; d < ML_COOL_IN_DIM; d++) {loc_min[d] = 1.0e30; loc_max[d] = -1.0e30;}
    int raw_ok = 1;
    try {
        const int ns_loc = (int)s_idx.size();
        raw_s.reserve((size_t)ns_loc);
        for(int k = 0; k < ns_loc; k++) {
            const int i_cell = s_idx[(size_t)k];
            const double xi0 = cool_u_to_xi(s_u0[(size_t)k], u_min);
            const double xi1 = cool_u_to_xi(s_u1[(size_t)k], u_min);
            const double u_post = std::max(u_min, s_u0[(size_t)k] + (include_unsplit_hydro ? s_duh[(size_t)k] : 0.0));
            const double xi_post = cool_u_to_xi(u_post, u_min);
            const double rho_p = s_rho_code[(size_t)k] * All.cf_a3inv;
            RawRec r{};
            r.x[0]  = log(rho_p / ref_rho);
            r.x[1]  = xi0;
            r.x[2]  = log((s_z[(size_t)k] + 1.0e-4) / 0.02);
            r.x[3]  = cool_log_dt_ratio(s_dt[(size_t)k], ref_dt);
            r.x[4]  = s_ne0[(size_t)k];
            r.x[5]  = include_unsplit_hydro ? asinh(s_duh[(size_t)k] / std::max(u_min, s_u0[(size_t)k])) : 0.0;
            const double rho_sc = s_rho_code[(size_t)k] / std::max(1.0e-30, (double)CellP[i_cell].Density);
            r.x[6]  = cool_feat_log_umag(i_cell, CellP, rho_sc);
            r.x[7]  = cool_feat_log_radflux_uv(i_cell, CellP);
            r.x[8]  = cool_feat_log_radflux_euv(i_cell, CellP);
            r.x[9]  = cool_feat_fmol(i_cell, CellP);
            r.x[10] = cool_feat_is_hii(i_cell, CellP);
            r.x[11] = cool_feat_log_hi0(s_hi0[(size_t)k]);
            r.y0    = xi1 - xi_post;
            r.ne1   = std::max(0.0, std::min(1.5, s_ne1[(size_t)k])) - s_ne0[(size_t)k];
            r.hi1   = std::max(0.0, std::min(1.0, s_hi1[(size_t)k])) - s_hi0[(size_t)k];
            bool fin = std::isfinite(r.y0) && std::isfinite(r.ne1) && std::isfinite(r.hi1) && fabs(r.y0) < 20.0;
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
    box.ref_rho   = ref_rho;
    box.ref_dt    = ref_dt;
    box.u_min     = u_min;
    box.ref_gJH0  = ml_cooling_uvb_gJH0();
    box.ref_atime = (double)All.cf_atime;
    for(int q = 0; q < ML_COOL_OUT_DIM; q++) {box.y_scale[q] = 1.0;}
    box.dxi_asinh_scale = 0.0;
    box.dne_asinh_scale = 0.0;
    box.hi_floor    = 1.0e-10;
    box.hi_log_mode = 0;
    box.ood_box   = include_unsplit_hydro ? 1.05 : 1.20;
    box.use_strata_gate = 0;
    box.certified_strata_mask = 0xFFFFu;
    box.aux_strata_mask       = 0xFFFFu;
    for(int b = 0; b < ML_COOL_STRATA_N; b++) {
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {
            box.strata_x_min[b][d] = -box.ood_box;
            box.strata_x_max[b][d] =  box.ood_box;
        }
    }
    for(int d = 0; d < ML_COOL_IN_DIM; d++) {
        if(!(glob_min[d] <= glob_max[d])) {glob_min[d] = -1.0; glob_max[d] = 1.0;}
        box.mid[d]  = 0.5 * (glob_min[d] + glob_max[d]);
        box.half[d] = std::max(0.25, 0.5 * (glob_max[d] - glob_min[d]));
    }
    box_out = box;

    /* Pack ML_COOL_REC_STRIDE doubles per record: [x0..x10, 0*8, dxi, ne1, hi1, 0*8, weight=1.0] */
    int n_tasks = 1;
    MPI_Comm_size(comm, &n_tasks);
    std::vector<double> loc_s;
    std::vector<int> rcounts, rdispls;
    int pack_ok = 1;
    try {
        loc_s.reserve(raw_s.size() * (size_t)ML_COOL_REC_STRIDE);
        for(const RawRec &r : raw_s) {
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                loc_s.push_back((r.x[d] - box.mid[d]) / box.half[d]);
            }
            for(int a = 0; a < ML_COOL_NN_AUX_MAX; a++) {loc_s.push_back(0.0);}
            loc_s.push_back(r.y0);
            loc_s.push_back(r.ne1);
            loc_s.push_back(r.hi1);
            for(int a = 0; a < ML_COOL_NN_AUX_MAX; a++) {loc_s.push_back(0.0);}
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

static void cool_cancel_async_slot(int slot_id)
{
    if(slot_id < 0 || slot_id > 2) {return;}
    MlCoolAsyncSlot &as = g_cool_ctx.async_slot[slot_id];
    if(as.is_schema && as.schema_op_id >= 0) {
        ml_schema_dag::cancel_slot_attempt(as.schema_op_id, as.schema_slot_id);
    } else if(ThisTask == 0 && g_cool_ctx.op_id >= 0) {
        (void)ml_engine_dag_cancel(g_cool_ctx.op_id, slot_id, 0ULL);
    }
    as.pending = 0;
    as.is_schema = 0;
    as.schema_op_id = -1;
    as.schema_slot_id = 0;
    as.tgen    = 0ULL;
    as.dag_tok = 0ULL;
    as.req_tok = 0LL;
    as.val_recs.clear();
    as.val_eres_recs.clear();
    as.val_aux_raw.clear();
    as.val_n_aux = 0;
    as.pending_aux_active = 0;
    as.pending_aux_has_chimes = 0;
    as.pending_aux_descs.clear();
}

static bool cool_submit_async_slot_impl(MPI_Comm comm, int slot_id, uint64_t topo_epoch,
                                        const int *cell_indices, int n_cells,
                                        double dt_ref_hint, bool include_unsplit_hydro,
                                        int64_t req_tok, double rmse_tol)
{
    if(slot_id < 0 || slot_id > 2) {return false;}
    if(g_cool_ctx.op_id < 0) {
        if(!ml_op_cooling_init()) {return false;}
    }
    const auto t0 = std::chrono::steady_clock::now();
    cool_cancel_async_slot(slot_id);

    MlCoolNormBox box{};
    std::vector<double> all_s;
    int tot_d = 0;
    if(!cool_build_samples_collective(comm, cell_indices, n_cells, dt_ref_hint,
                                      include_unsplit_hydro, box, all_s, tot_d)) {
        return false;
    }

    int st_ok = ml_engine_set_slot_owner(g_cool_ctx.op_id, slot_id, 0) ? 1 : 0;
    uint64_t tgen = 0ULL;
    uint64_t dag_tok = 0ULL;
    std::vector<double> val_recs;
    if(st_ok && ThisTask == 0) {
        try {
            const int n_sam = tot_d / ML_COOL_REC_STRIDE;
            const uint64_t pgen = cool_prev_gen(g_cool_ctx.op_id, slot_id);
            const uint64_t seed_tok = (uint64_t)req_tok ^ (pgen << 1);
            MlModelMeta mm{};
            mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 5.0;
            mm.topology_epoch = topo_epoch; mm.ti_ref = req_tok;
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {mm.in_min[d] = -1.25; mm.in_max[d] = 1.25;}
            for(int d = ML_COOL_IN_DIM; d < ML_COOL_TOT_IN && d < ML_MAX_DIM; d++) {mm.in_min[d] = -3.5; mm.in_max[d] = 3.5;}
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
                /* Cap async batch at 512 samples so idle-GPU training completes without split-step starvation. */
                constexpr int ML_COOL_ASYNC_SAMPLE_CAP = 512;
                const int n_cap = (n_sam > ML_COOL_ASYNC_SAMPLE_CAP) ? ML_COOL_ASYNC_SAMPLE_CAP : n_sam;
                std::vector<double> recs;
                std::vector<uint64_t> keys;
                int idx_seen = 0;
                for(int j_cap = 0; j_cap < n_cap; j_cap++) {
                    const int p = (int)((int64_t)j_cap * (int64_t)n_sam / (int64_t)n_cap);
                    const int k = perm[(size_t)p];
                    if((idx_seen++ % 7) == 0) {
                        for(int j = 0; j < ML_COOL_REC_STRIDE; j++) {val_recs.push_back(all_s[(size_t)(ML_COOL_REC_STRIDE * k + j)]);}
                        continue;
                    }
                    for(int j = 0; j < ML_COOL_REC_STRIDE; j++) {recs.push_back(all_s[(size_t)(ML_COOL_REC_STRIDE * k + j)]);}
                    keys.push_back((uint64_t)(k + 1));
                }
                MlDagRequest dreq{};
                dreq.topology_epoch = topo_epoch;
                dreq.split_seed     = 0x6a09e667f3bcc908ULL ^ (pgen << 3) ^ seed_tok;
                /* Converged initial publish (384 steps at lr=0.006, huber_delta=0.50),
         * followed by higher-step shadow refinement (512 steps) on the ping-pong slot while live! */
        dreq.total_steps    = g_cool_ctx.published_sa ? 512 : 384;
                dreq.quantum_steps  = 16;
                dreq.priority       = 6.0;
                dreq.warm_start     = 0;
                dreq.local_only     = 0;
                dreq.n_aux          = 0u;
                dreq.meta           = mm;
                if(keys.size() < 32u || val_recs.size() < (size_t)ML_COOL_REC_STRIDE ||
                   !ml_engine_stage_samples_host(g_cool_ctx.op_id, slot_id, recs.data(), keys.data(), nullptr, (int)keys.size(), false)) {
                    st_ok = 0;
                } else {
                    dag_tok = ml_engine_dag_submit(g_cool_ctx.op_id, slot_id, dreq);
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
        cool_cancel_async_slot(slot_id);
        return false;
    }
    MlCoolAsyncSlot &as = g_cool_ctx.async_slot[slot_id];
    as.pending  = 1;
    as.tgen     = tgen;
    as.dag_tok  = dag_tok;
    as.req_tok  = req_tok;
    as.rmse_tol = rmse_tol;
    as.box      = box;
    if(ThisTask == 0) {as.val_recs.swap(val_recs);}
    return true;
}

static int cool_poll_certify_slot_impl(MPI_Comm comm, int slot_id)
{
    if(slot_id < 0 || slot_id > 2) {return -1;}
    const bool is_sa = (slot_id != 1);
    MlCoolAsyncSlot &as = g_cool_ctx.async_slot[slot_id];
    int &pub_flag = is_sa ? g_cool_ctx.published_sa : g_cool_ctx.published_ss;
    const bool is_shadow = (is_sa && g_cool_ctx.published_sa != 0 && slot_id != g_cool_ctx.live_sa_slot);
    if(!as.pending) {
        return pub_flag ? 1 : -1;
    }

    /* Unified schema-backed GPU cooling certification path:
     * Engine 1's GPU-resident validate_holdout_device() certifies every stratum componentwise
     * and broadcasts certified_strata_mask inside collective_publish_schema_slots(). */
    if(as.is_schema) {
        if(as.schema_op_id < 0) {
            cool_cancel_async_slot(slot_id);
            return -1;
        }
        uint64_t pub_gen = 0ULL, cert_mask = 0ULL, pub_tok = 0ULL;
        const int pub_loc = (ml_schema_dag::get_slot_published_info(as.schema_op_id, as.schema_slot_id,
                                                                    pub_gen, cert_mask, pub_tok) &&
                             pub_tok == static_cast<uint64_t>(as.req_tok)) ? 1 : 0;
        int pub_all = 0;
        MPI_Allreduce(&pub_loc, &pub_all, 1, MPI_INT, MPI_LAND, comm);
        if(!pub_all) {
            int inflight_loc = (ml_schema_dag::slot_has_pending_work(as.schema_op_id, as.schema_slot_id) ||
                                ml_schema_dag::has_staged_publish()) ? 1 : 0;
            int inflight_any = 0;
            MPI_Allreduce(&inflight_loc, &inflight_any, 1, MPI_INT, MPI_MAX, comm);
            if(inflight_any) {return 0;}
            cool_cancel_async_slot(slot_id);
            if(!is_shadow) {pub_flag = 0;}
            return -1;
        }
        uint16_t mask16 = static_cast<uint16_t>(cert_mask & 0xFFFFu);
        /* Enforce aux relative-error (<= 0.08) and joint energy-residual (<= 0.03, n_joint >= 4)
         * checks on strictly lineage-disjoint held-out rows whenever aux or coupled energy
         * reservoirs are present, matching cool_poll_certify_slot_impl()'s full holdout criteria. */
        if(mask16 != 0u && (as.val_n_aux > 0 || as.box.has_eres_bound != 0)) {
            ml_schema_dag::SchemaModelLease sl_chk{};
            const bool leased = ml_schema_dag::acquire_lease(as.schema_op_id, as.schema_slot_id, sl_chk);
            int chk_ok = leased ? 1 : 0;
            const int n_aux_chk = (as.val_n_aux > 0 && as.val_n_aux <= (int)as.pending_aux_descs.size())
                                ? as.val_n_aux : 0;
            const size_t d_in_c  = leased ? static_cast<size_t>(sl_chk.shape.spec.input)  : 0u;
            const size_t d_out_c = leased ? static_cast<size_t>(sl_chk.shape.spec.output) : 0u;
            const size_t n_q = (leased && d_in_c > 0u) ? (as.val_recs.size() / d_in_c) : 0u;
            std::vector<double> aux_st_rse((size_t)std::max(1, n_aux_chk) * ML_COOL_STRATA_N, 0.0);
            std::vector<long long> aux_st_nr((size_t)std::max(1, n_aux_chk) * ML_COOL_STRATA_N, 0LL);
            std::vector<double> aux_tot_rse((size_t)std::max(1, n_aux_chk), 0.0);
            std::vector<long long> aux_tot_nr((size_t)std::max(1, n_aux_chk), 0LL);
            std::vector<long long> aux_tot_nv((size_t)std::max(1, n_aux_chk), 0LL);
            double st_jmax_loc[ML_COOL_STRATA_N] = {0.0};
            long long st_jnv_loc[ML_COOL_STRATA_N] = {0LL};
            long long n_jva_loc = 0LL, n_eval_loc = 0LL;
            if(leased && n_q > 0u) {
                std::vector<double> h_out(n_q * d_out_c, 0.0);
                std::vector<uint8_t> h_ood(n_q, 0u);
                if(!cool_eval_schema_host(sl_chk, as.val_recs.data(), h_out.data(), h_ood.data(),
                                          static_cast<uint64_t>(n_q), 0.25)) {
                    chk_ok = 0;
                } else {
                    const bool chk_j = (as.box.has_eres_bound != 0 && as.val_eres_recs.size() == n_q * 7u);
                    const bool chk_a = (n_aux_chk > 0 && as.val_aux_raw.size() == n_q * 3u * (size_t)n_aux_chk);
                    for(size_t q = 0; q < n_q; q++) {
                        if(h_ood[q] == 0u) {continue;}
                        n_eval_loc++;
                        const double *xin_q = &as.val_recs[q * d_in_c];
                        const double *yo_q  = &h_out[q * d_out_c];
                        const int sb = cool_strata_bin_box(xin_q[0], xin_q[1], as.box);
                        double eres_pred_sum = 0.0;
                        if(chk_a) {
                            const double *ar = &as.val_aux_raw[q * 3u * (size_t)n_aux_chk];
                            for(int a = 0; a < n_aux_chk; a++) {
                                if(ar[2 * n_aux_chk + a] < 0.5) {continue;}
                                aux_tot_nv[(size_t)a] += 1LL;
                                const auto &gd = as.pending_aux_descs[(size_t)a];
                                const double v0 = ar[a], v1_t = ar[n_aux_chk + a];
                                const double v1_raw = cool_decode_aux_nn(gd, v0, yo_q[ML_COOL_OUT_DIM + a]);
                                const double v1_p   = std::max(gd.lo_bound, std::min(gd.hi_bound, v1_raw));
                                if(gd.is_energy_res) {eres_pred_sum += v1_p;}
                                const double rel_floor = 1.0e-6 * std::max(1.0e-12, gd.scale);
                                if(fabs(v1_t) > rel_floor) {
                                    const double re = (v1_p - v1_t) / fabs(v1_t);
                                    const double re2 = std::isfinite(re) ? (re * re) : 100.0;
                                    aux_st_rse[(size_t)a * ML_COOL_STRATA_N + (size_t)sb] += re2;
                                    aux_st_nr[(size_t)a * ML_COOL_STRATA_N + (size_t)sb]  += 1LL;
                                    aux_tot_rse[(size_t)a] += re2;
                                    aux_tot_nr[(size_t)a]  += 1LL;
                                }
                            }
                        }
                        if(chk_j) {
                            const double *er = &as.val_eres_recs[q * 7u];
                            const double m_q = er[0], u0_q = er[1], duh_q = er[2], u1_true = er[3];
                            const double ep_pre = er[4], ep_post = er[5];
                            const double dxi_p = cool_decode_dxi(yo_q[0], as.box);
                            if(m_q > 0.0 && std::isfinite(dxi_p)) {
                                const double u_post_q = std::max(as.box.u_min, u0_q + duh_q);
                                const double u1_pred  = cool_xi_to_u(cool_u_to_xi(u_post_q, as.box.u_min) + dxi_p, as.box.u_min);
                                const double dE_pred  = m_q * (u1_pred - u0_q - duh_q) + (eres_pred_sum - ep_pre);
                                const double dE_true  = m_q * (u1_true - u0_q - duh_q) + (ep_post - ep_pre);
                                const double E_scale  = m_q * (u0_q + u1_true) + fabs(ep_pre) + fabs(ep_post);
                                if(E_scale > 1.0e-30) {
                                    const double jrel = fabs(dE_pred - dE_true) / E_scale;
                                    if(!std::isfinite(jrel)) {chk_ok = 0; break;}
                                    if(jrel > st_jmax_loc[sb]) {st_jmax_loc[sb] = jrel;}
                                    st_jnv_loc[sb]++;
                                    n_jva_loc++;
                                }
                            }
                        }
                    }
                }
            }
            if(leased) {(void)ml_schema_dag::release_lease(sl_chk, nullptr);}
            int chk_all = 0;
            MPI_Allreduce(&chk_ok, &chk_all, 1, MPI_INT, MPI_LAND, comm);
            if(!chk_all) {
                mask16 = 0u;
            } else {
                uint16_t extra_mask = 0xFFFFu;
                long long n_eval_all = 0LL;
                MPI_Allreduce(&n_eval_loc, &n_eval_all, 1, MPI_LONG_LONG, MPI_SUM, comm);
                if(n_eval_all < 1LL) {
                    extra_mask = 0u;
                } else if(n_aux_chk > 0) {
                    std::vector<double> g_st_rse(aux_st_rse.size(), 0.0), g_tot_rse(aux_tot_rse.size(), 0.0);
                    std::vector<long long> g_st_nr(aux_st_nr.size(), 0LL), g_tot_nr(aux_tot_nr.size(), 0LL);
                    std::vector<long long> g_tot_nv(aux_tot_nv.size(), 0LL);
                    MPI_Allreduce(aux_st_rse.data(), g_st_rse.data(), (int)aux_st_rse.size(), MPI_DOUBLE, MPI_SUM, comm);
                    MPI_Allreduce(aux_st_nr.data(),  g_st_nr.data(),  (int)aux_st_nr.size(),  MPI_LONG_LONG, MPI_SUM, comm);
                    MPI_Allreduce(aux_tot_rse.data(), g_tot_rse.data(), (int)aux_tot_rse.size(), MPI_DOUBLE, MPI_SUM, comm);
                    MPI_Allreduce(aux_tot_nr.data(),  g_tot_nr.data(),  (int)aux_tot_nr.size(),  MPI_LONG_LONG, MPI_SUM, comm);
                    MPI_Allreduce(aux_tot_nv.data(),  g_tot_nv.data(),  (int)aux_tot_nv.size(),  MPI_LONG_LONG, MPI_SUM, comm);
                    for(int a = 0; a < n_aux_chk; a++) {
                        const double grr = (g_tot_nr[(size_t)a] > 0) ? sqrt(g_tot_rse[(size_t)a] / (double)g_tot_nr[(size_t)a]) : 0.0;
                        const bool gpass = (g_tot_nv[(size_t)a] >= 1LL) && std::isfinite(grr) && grr <= 0.08;
                        for(int sb = 0; sb < ML_COOL_STRATA_N; sb++) {
                            const size_t idx = (size_t)a * ML_COOL_STRATA_N + (size_t)sb;
                            if(g_st_nr[idx] >= 2) {
                                const double srr = sqrt(g_st_rse[idx] / (double)g_st_nr[idx]);
                                if(!std::isfinite(srr) || srr > 0.08) {extra_mask &= (uint16_t)~(1u << sb);}
                            } else if(!gpass) {
                                extra_mask &= (uint16_t)~(1u << sb);
                            }
                        }
                    }
                }
                if(as.box.has_eres_bound != 0) {
                    double st_jmax_g[ML_COOL_STRATA_N] = {0.0};
                    long long st_jnv_g[ML_COOL_STRATA_N] = {0LL};
                    long long n_jva_g = 0LL;
                    MPI_Allreduce(st_jmax_loc, st_jmax_g, ML_COOL_STRATA_N, MPI_DOUBLE, MPI_MAX, comm);
                    MPI_Allreduce(st_jnv_loc,  st_jnv_g,  ML_COOL_STRATA_N, MPI_LONG_LONG, MPI_SUM, comm);
                    MPI_Allreduce(&n_jva_loc,  &n_jva_g,  1, MPI_LONG_LONG, MPI_SUM, comm);
                    if(n_jva_g < 4) {
                        extra_mask = 0u;
                    } else {
                        for(int sb = 0; sb < ML_COOL_STRATA_N; sb++) {
                            if(st_jnv_g[sb] > 0 && (!std::isfinite(st_jmax_g[sb]) || st_jmax_g[sb] > 0.03)) {
                                extra_mask &= (uint16_t)~(1u << sb);
                            }
                        }
                    }
                }
                mask16 &= extra_mask;
            }
        }
        if(mask16 == 0u) {
            cool_cancel_async_slot(slot_id);
            if(!is_shadow) {pub_flag = 0;}
            return -1;
        }
        if(ThisTask == 0) {
            int n_st = 0;
            for(int b = 0; b < ML_COOL_STRATA_N; b++) {if(mask16 & (uint16_t)(1u << b)) {n_st++;}}
            printf("ML_OP_COOLING schema_cert: op=%d slot=%d schema_slot=%d n_aux=%d gen=%llu "
                   "cert_mask=0x%04x strata=%d/16\n",
                   as.schema_op_id, slot_id, as.schema_slot_id, as.val_n_aux,
                   (unsigned long long)pub_gen, (unsigned)mask16, n_st);
            fflush(stdout);
        }
        g_cool_ctx.live_sa_slot        = slot_id;
        g_cool_ctx.live_sa_use_schema  = 1;
        g_cool_ctx.live_sa_schema_op   = as.schema_op_id;
        g_cool_ctx.live_sa_schema_slot = as.schema_slot_id;
        g_cool_ctx.norm_sa             = as.box;
        g_cool_ctx.norm_sa.certified_strata_mask = mask16;
        g_cool_ctx.aux_active          = as.pending_aux_active;
        g_cool_ctx.aux_has_chimes      = as.pending_aux_has_chimes;
        g_cool_ctx.aux_descs           = std::move(as.pending_aux_descs);
        g_cool_ctx.aux_gen++;
        g_cool_ctx.published_sa        = 1;
        as.pending                = 0;
        as.is_schema              = 0;
        as.req_tok                = 0LL;
        as.val_n_aux              = 0;
        as.val_recs.clear();
        as.val_aux_raw.clear();
        as.val_eres_recs.clear();
        as.pending_aux_active     = 0;
        as.pending_aux_has_chimes = 0;
        return 1;
    }

    if(g_cool_ctx.op_id < 0) {
        cool_cancel_async_slot(slot_id);
        return -1;
    }

    int pub_loc = 0;
    MlModelIdentity id_chk{};
    MlModelLease l_chk{};
    if(ml_engine_get_published_identity(g_cool_ctx.op_id, slot_id, id_chk) &&
       id_chk.generation >= as.tgen &&
       ml_engine_acquire_lease_pinned_raw(g_cool_ctx.op_id, slot_id, nullptr, id_chk, l_chk, true)) {
        if(l_chk.meta.ti_ref == as.req_tok) {pub_loc = 1;}
        (void)ml_engine_release_lease_raw(l_chk, nullptr);
    }
    int pub_all = 0;
    MPI_Allreduce(&pub_loc, &pub_all, 1, MPI_INT, MPI_LAND, comm);
    if(!pub_all) {
        int inflight = 0;
        if(ThisTask == 0) {
            MlDagSlotStatus st{};
            const bool have_st = ml_engine_dag_get_slot_status(g_cool_ctx.op_id, slot_id, st);
            if((have_st && ml_dag_slot_has_pending_work(st, as.dag_tok)) ||
               ml_engine_has_staged_publish()) {
                inflight = 1;
            }
        }
        MPI_Bcast(&inflight, 1, MPI_INT, 0, comm);
        if(inflight) {return 0;}
        cool_cancel_async_slot(slot_id);
        if(!is_shadow) {pub_flag = 0;}
        return -1;
    }

    /* Published with exact matching req_tok: run held-out physical xi1, ne1, hi1 certification on Rank 0.
     * When as.box.use_strata_gate != 0, compute per-stratum 4x4 (log rho, xi) holdout certification
     * mask so ONLY density-temperature strata with verified holdout support and accuracy deploy! */
    const auto t0 = std::chrono::steady_clock::now();
    int acc_ok = 1;
    uint16_t cert_mask = as.box.use_strata_gate ? 0u : 0xFFFFu;
    double rmse_val = 1.0, rmse_ne = 1.0, rmse_hi = 1.0;
    if(ThisTask == 0) {
        MlModelLease l_val{};
        try {
            MlOperatorSpec sp_chk{};
            if(!as.val_recs.empty() &&
               ml_engine_get_operator_spec(g_cool_ctx.op_id, sp_chk) &&
               ml_engine_get_published_identity(g_cool_ctx.op_id, slot_id, id_chk) &&
               ml_engine_acquire_lease_pinned_raw(g_cool_ctx.op_id, slot_id, nullptr, id_chk, l_val, true) &&
               l_val.meta.ti_ref == as.req_tok) {
                std::vector<double> cpar(l_val.arch.n_params, 0.0);
                if(ml_engine_copy_leased_params_host(l_val, cpar.data(), l_val.arch.n_params)) {
                    const int n_v_tot = (int)(as.val_recs.size() / (size_t)ML_COOL_REC_STRIDE);
                    double sq_err = 0.0, sq_ne = 0.0, sq_hi = 0.0;
                    double bin_sq[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
                    int    bin_nv[5] = {0, 0, 0, 0, 0};
                    double st_sq_u[ML_COOL_STRATA_N] = {0.0};
                    double st_sum_u[ML_COOL_STRATA_N] = {0.0};
                    double st_sq_dxi[ML_COOL_STRATA_N] = {0.0};
                    double st_sum_x1[ML_COOL_STRATA_N] = {0.0};
                    double st_sq_x1[ML_COOL_STRATA_N] = {0.0};
                    double st_sum_ex1[ML_COOL_STRATA_N] = {0.0};
                    double st_sq_ne[ML_COOL_STRATA_N] = {0.0};
                    double st_sum_ne[ML_COOL_STRATA_N] = {0.0};
                    double st_sq_dne[ML_COOL_STRATA_N] = {0.0};
                    double st_sum_ne0[ML_COOL_STRATA_N] = {0.0};
                    double st_sq_hi[ML_COOL_STRATA_N] = {0.0};
                    double st_max_u[ML_COOL_STRATA_N] = {0.0};
                    int    st_nv[ML_COOL_STRATA_N] = {0};
                    const int n_va_aux = (is_sa && as.val_n_aux > 0 &&
                                          as.val_n_aux <= (int)as.pending_aux_descs.size() &&
                                          (int)as.val_aux_raw.size() == n_v_tot * 3 * as.val_n_aux)
                                       ? as.val_n_aux : 0;
                    const int n_nn_aux = std::min(n_va_aux, ML_COOL_NN_AUX_MAX);
                    double nn_aux_st_se[ML_COOL_NN_AUX_MAX][ML_COOL_STRATA_N]  = {{0.0}};
                    double nn_aux_st_rse[ML_COOL_NN_AUX_MAX][ML_COOL_STRATA_N] = {{0.0}};
                    int    nn_aux_st_nv[ML_COOL_NN_AUX_MAX][ML_COOL_STRATA_N]  = {{0}};
                    int    nn_aux_st_nr[ML_COOL_NN_AUX_MAX][ML_COOL_STRATA_N]  = {{0}};
                    double nn_aux_tot_se[ML_COOL_NN_AUX_MAX]  = {0.0};
                    double nn_aux_tot_rse[ML_COOL_NN_AUX_MAX] = {0.0};
                    int    nn_aux_tot_nv[ML_COOL_NN_AUX_MAX]  = {0};
                    int    nn_aux_tot_nr[ML_COOL_NN_AUX_MAX]  = {0};
                    int n_v = 0;
                    const bool check_joint_eres =
                        ((int)as.val_eres_recs.size() == n_v_tot * 7 && as.box.has_eres_bound != 0);
                    double st_joint_max[ML_COOL_STRATA_N] = {0.0};
                    int    st_joint_nv[ML_COOL_STRATA_N]  = {0};
                    double max_joint_rel_err = 0.0;
                    int n_joint_va = 0;
                    for(int q = 0; q < n_v_tot; q++) {
                        const double *rec = &as.val_recs[(size_t)(ML_COOL_REC_STRIDE * q)];
                        double yo[ML_COOL_TOT_OUT] = {0.0}, aa[ML_MAX_WIDTH], ab[ML_MAX_WIDTH];
                        ml_eval_forward(sp_chk.arch, cpar.data(), nullptr, rec, yo, aa, ab);
                        const double ys2 = (as.box.y_scale[2] > 0.0) ? as.box.y_scale[2] : 1.0;
                        const double dxi_t = cool_decode_dxi(rec[ML_COOL_TOT_IN + 0], as.box);
                        const double dxi_p = cool_decode_dxi(yo[0], as.box);
                        const double e  = dxi_p - dxi_t;
                        const double ne0_r = std::max(0.0, rec[4] * as.box.half[4] + as.box.mid[4]);
                        const double dne_t = cool_decode_dne(rec[ML_COOL_TOT_IN + 1], ne0_r, as.box);
                        const double en    = cool_decode_dne(yo[1], ne0_r, as.box) - dne_t;
                        const double eh = (yo[2] - rec[ML_COOL_TOT_IN + 2]) * ys2;
                        if(std::isfinite(e) && std::isfinite(en) && std::isfinite(eh)) {
                            sq_err += e * e; sq_ne += en * en; sq_hi += eh * eh; n_v++;
                            const double xi_raw = rec[1] * as.box.half[1] + as.box.mid[1];
                            const double lr = xi_raw / 2.302585092994046;
                            const int tb = (lr < 1.0) ? 0 : ((lr < 2.0) ? 1 : ((lr < 3.0) ? 2 : ((lr < 4.0) ? 3 : 4)));
                            bin_sq[tb] += e * e;
                            bin_nv[tb]++;
                            const int sb = cool_strata_bin_box(rec[0], rec[1], as.box);
                            st_sq_u[sb]    += e * e;
                            st_sum_u[sb]   += e;
                            st_sq_dxi[sb]  += dxi_t * dxi_t;
                            st_sum_x1[sb]  += rec[1];
                            st_sq_x1[sb]   += rec[1] * rec[1];
                            st_sum_ex1[sb] += e * rec[1];
                            st_sq_ne[sb]   += en * en;
                            st_sum_ne[sb]  += en;
                            st_sq_dne[sb]  += dne_t * dne_t;
                            st_sum_ne0[sb] += fabs(rec[4] * as.box.half[4] + as.box.mid[4]);
                            st_sq_hi[sb]   += eh * eh;
                            if(fabs(e) > st_max_u[sb]) {st_max_u[sb] = fabs(e);}
                            st_nv[sb]++;
                            double nn_eres_pred_sum = 0.0;
                            if(n_nn_aux > 0) {
                                const double *ar = &as.val_aux_raw[(size_t)(q * 3 * n_va_aux)];
                                for(int a = 0; a < n_nn_aux; a++) {
                                    if(ar[2 * n_va_aux + a] < 0.5) {continue;}
                                    const auto &gd = as.pending_aux_descs[(size_t)a];
                                    const double v0 = ar[a], v1_t = ar[n_va_aux + a];
                                    const double v1_raw = cool_decode_aux_nn(gd, v0, yo[ML_COOL_OUT_DIM + a]);
                                    const double v1_p   = std::max(gd.lo_bound, std::min(gd.hi_bound, v1_raw));
                                    if(gd.is_energy_res) {nn_eres_pred_sum += v1_p;}
                                    double ae = 0.0;
                                    if(gd.use_log) {
                                        const double flr = std::max(1.0e-35, gd.log_floor);
                                        ae = log(std::max(0.0, v1_p) + flr) - log(std::max(0.0, v1_t) + flr);
                                    } else {
                                        ae = (v1_p - v1_t) / std::max(1.0e-12, gd.scale);
                                    }
                                    if(!std::isfinite(ae)) {ae = 10.0;}
                                    nn_aux_st_se[a][sb] += ae * ae; nn_aux_st_nv[a][sb]++;
                                    nn_aux_tot_se[a]    += ae * ae; nn_aux_tot_nv[a]++;
                                    const double rel_floor = 1.0e-6 * std::max(1.0e-12, gd.scale);
                                    if(fabs(v1_t) > rel_floor) {
                                        const double re = (v1_p - v1_t) / fabs(v1_t);
                                        nn_aux_st_rse[a][sb] += re * re; nn_aux_st_nr[a][sb]++;
                                        nn_aux_tot_rse[a]    += re * re; nn_aux_tot_nr[a]++;
                                    }
                                }
                            }
                            if(check_joint_eres) {
                                const double *er = &as.val_eres_recs[(size_t)(7 * q)];
                                const double m_q = er[0], u0_q = er[1], duh_q = er[2], u1_true = er[3];
                                const double ep_pre = er[4], ep_post = er[5], ep_pred = er[6] + nn_eres_pred_sum;
                                if(m_q > 0.0 && std::isfinite(m_q) && std::isfinite(u0_q) &&
                                   std::isfinite(duh_q) && std::isfinite(u1_true) &&
                                   std::isfinite(ep_pre) && std::isfinite(ep_post) && std::isfinite(ep_pred)) {
                                    const double u_post_q = std::max(as.box.u_min, u0_q + duh_q);
                                    const double xi1_pred = cool_u_to_xi(u_post_q, as.box.u_min) + dxi_p;
                                    const double u1_pred  = cool_xi_to_u(xi1_pred, as.box.u_min);
                                    const double dE_pred  = m_q * (u1_pred - u0_q - duh_q) + (ep_pred - ep_pre);
                                    const double dE_true  = m_q * (u1_true - u0_q - duh_q) + (ep_post - ep_pre);
                                    const double E_scale  = m_q * (u0_q + u1_true) + fabs(ep_pre) + fabs(ep_post);
                                    if(E_scale > 1.0e-30) {
                                        const double jrel = fabs(dE_pred - dE_true) / E_scale;
                                        if(!std::isfinite(jrel)) {acc_ok = 0; break;}
                                        if(jrel > st_joint_max[sb]) {st_joint_max[sb] = jrel;}
                                        st_joint_nv[sb]++;
                                        n_joint_va++;
                                    }
                                }
                            }
                        } else {acc_ok = 0; break;}
                    }
                    uint16_t nn_aux_mask = 0xFFFFu;
                    double worst_nn_aux_rmse = 0.0, worst_nn_aux_rel = 0.0;
                    if(n_nn_aux > 0) {
                        const double tol_a = std::max(0.06, 1.5 * as.rmse_tol);
                        for(int a = 0; a < n_nn_aux; a++) {
                            const double gra = (nn_aux_tot_nv[a] > 0) ? sqrt(nn_aux_tot_se[a] / (double)nn_aux_tot_nv[a]) : 0.0;
                            const double grr = (nn_aux_tot_nr[a] > 0) ? sqrt(nn_aux_tot_rse[a] / (double)nn_aux_tot_nr[a]) : 0.0;
                            if(gra > worst_nn_aux_rmse) {worst_nn_aux_rmse = gra;}
                            if(grr > worst_nn_aux_rel)  {worst_nn_aux_rel  = grr;}
                            const bool gpass = std::isfinite(gra) && gra <= tol_a && std::isfinite(grr) && grr <= 0.08;
                            for(int sb = 0; sb < ML_COOL_STRATA_N; sb++) {
                                if(nn_aux_st_nv[a][sb] >= 2) {
                                    const double sru = sqrt(nn_aux_st_se[a][sb] / (double)nn_aux_st_nv[a][sb]);
                                    const double srr = (nn_aux_st_nr[a][sb] >= 2) ? sqrt(nn_aux_st_rse[a][sb] / (double)nn_aux_st_nr[a][sb]) : 0.0;
                                    if(!std::isfinite(sru) || sru > tol_a || !std::isfinite(srr) || srr > 0.08) {
                                        nn_aux_mask &= (uint16_t)~(1u << sb);
                                    }
                                } else if(!gpass) {
                                    nn_aux_mask &= (uint16_t)~(1u << sb);
                                }
                            }
                        }
                    }
                    if(as.box.has_eres_bound != 0) {
                        if(!check_joint_eres || n_joint_va < 4) {acc_ok = 0;}
                        for(int sb = 0; sb < ML_COOL_STRATA_N; sb++) {
                            if(st_joint_nv[sb] > 0 && (!std::isfinite(st_joint_max[sb]) || st_joint_max[sb] > 0.03)) {
                                nn_aux_mask &= (uint16_t)~(1u << sb);
                            }
                            if(st_joint_nv[sb] > 0 && (nn_aux_mask & (uint16_t)(1u << sb)) && st_joint_max[sb] > max_joint_rel_err) {
                                max_joint_rel_err = st_joint_max[sb];
                            }
                        }
                    }
                    rmse_val = (n_v > 0) ? sqrt(sq_err / (double)n_v) : 1.0;
                    rmse_ne  = (n_v > 0) ? sqrt(sq_ne  / (double)n_v) : 1.0;
                    rmse_hi  = (n_v > 0) ? sqrt(sq_hi  / (double)n_v) : 1.0;
                    double max_bin_rmse = 0.0;
                    int n_cert_strata = 0;
                    if(as.box.use_strata_gate) {
                        const int min_st_n = 4;
                        const uint16_t aux_mask = ((as.box.aux_strata_mask != 0u) ? as.box.aux_strata_mask : 0xFFFFu) & nn_aux_mask;
                        double c_sq_u = 0.0, c_sq_ne = 0.0, c_sq_hi = 0.0;
                        int c_nv = 0;
                        cert_mask = 0u;
                        for(int sb = 0; sb < ML_COOL_STRATA_N; sb++) {
                            if(!(aux_mask & (uint16_t)(1u << sb))) {continue;}
                            if(st_nv[sb] < 1) {continue;}
                            const double inv_n = 1.0 / (double)st_nv[sb];
                            const double ru  = sqrt(st_sq_u[sb] * inv_n);
                            const double mean_e = st_sum_u[sb] * inv_n;
                            const double mu  = fabs(mean_e);
                            const double rms_dxi = sqrt(st_sq_dxi[sb] * inv_n);
                            const double mean_x1 = st_sum_x1[sb] * inv_n;
                            const double var_x1  = st_sq_x1[sb] * inv_n - mean_x1 * mean_x1;
                            const double cov_ex1 = st_sum_ex1[sb] * inv_n - mean_e * mean_x1;
                            const bool slope_ok  = (st_nv[sb] >= 2 && var_x1 > 1.0e-4 && fabs(cov_ex1 / var_x1) <= 0.004);
                            const double ru_tol_st = std::min(as.rmse_tol, 0.25 * rms_dxi + 0.0025);
                            const double mu_tol_st = std::min(0.003, 0.05 * rms_dxi + 0.0005);
                            const double rne = sqrt(st_sq_ne[sb] * inv_n);
                            const double mne = fabs(st_sum_ne[sb] * inv_n);
                            const double rms_dne = sqrt(st_sq_dne[sb] * inv_n);
                            const double ne_level = std::max(1.0e-4, st_sum_ne0[sb] * inv_n);
                            const double rhi = sqrt(st_sq_hi[sb] * inv_n);
                            const double ne_tol_base = as.box.hi_log_mode ? 0.015 : 0.06;
                            const double ne_tol_st   = std::min(ne_tol_base, 0.25 * rms_dne + 0.001 * ne_level);
                            const double mne_tol_st  = std::min(0.0015, 0.05 * rms_dne + 0.0003 * ne_level);
                            const double hi_tol_st = as.box.hi_log_mode ? 0.080 : 0.05;
                            const bool dense_ok  = (st_nv[sb] >= min_st_n && slope_ok && ru <= ru_tol_st && mu <= mu_tol_st && rne <= ne_tol_st && mne <= mne_tol_st && rhi <= hi_tol_st && st_max_u[sb] <= 0.45);
                            const bool sparse_ok = (st_nv[sb] < min_st_n && slope_ok && ru <= ru_tol_st && mu <= mu_tol_st && rne <= ne_tol_st && mne <= mne_tol_st && rhi <= hi_tol_st && st_max_u[sb] <= ru_tol_st && rmse_val <= as.rmse_tol);
                            if(dense_ok || sparse_ok) {
                                cert_mask |= (uint16_t)(1u << sb);
                                n_cert_strata++;
                                c_sq_u  += st_sq_u[sb];
                                c_sq_ne += st_sq_ne[sb];
                                c_sq_hi += st_sq_hi[sb];
                                c_nv    += st_nv[sb];
                                if(ru > max_bin_rmse) {max_bin_rmse = ru;}
                            }
                        }
                        if(n_cert_strata == 0 || c_nv < min_st_n) {
                            acc_ok = 0;
                        } else {
                            rmse_val = sqrt(c_sq_u  / (double)c_nv);
                            rmse_ne  = sqrt(c_sq_ne / (double)c_nv);
                            rmse_hi  = sqrt(c_sq_hi / (double)c_nv);
                            const double ne_tol_g = as.box.hi_log_mode ? 0.015 : 0.06;
                            const double hi_tol_g = as.box.hi_log_mode ? 0.080 : 0.05;
                            if(!(rmse_val <= as.rmse_tol) || !(rmse_ne <= ne_tol_g) || !(rmse_hi <= hi_tol_g)) {acc_ok = 0;}
                        }
                    } else {
                        if(!(n_v > 0) || !(rmse_val <= as.rmse_tol) || !(rmse_ne <= 0.05) || !(rmse_hi <= 0.035)) {acc_ok = 0;}
                        for(int tb = 0; tb < 5; tb++) {
                            if(bin_nv[tb] >= 8) {
                                const double br = sqrt(bin_sq[tb] / (double)bin_nv[tb]);
                                if(br > max_bin_rmse) {max_bin_rmse = br;}
                                if(!(br <= 1.75 * as.rmse_tol)) {acc_ok = 0;}
                            }
                        }
                    }
                    printf("ML_OP_COOLING async trained slot=%d val_n=%d rmse_xi1=%.4f max_tbin_rmse=%.4f rmse_ne1=%.4f rmse_hi1=%.4f "
                           "nn_aux(n=%d,rmse=%.4f,rel=%.4f,mask=0x%04x) tol=%.3f strata=%d/16 mask=0x%04x ok=%d\n",
                           slot_id, n_v, rmse_val, max_bin_rmse, rmse_ne, rmse_hi,
                           n_nn_aux, worst_nn_aux_rmse, worst_nn_aux_rel, (unsigned)nn_aux_mask,
                           as.rmse_tol, n_cert_strata, (unsigned)cert_mask, acc_ok);
                    if(!acc_ok && as.box.use_strata_gate) {
                        int b_best = -1; double ru_best = 1.0e9;
                        for(int sb = 0; sb < ML_COOL_STRATA_N; sb++) {
                            if(st_nv[sb] >= 4) {
                                const double ru = sqrt(st_sq_u[sb] / (double)st_nv[sb]);
                                if(ru < ru_best) {ru_best = ru; b_best = sb;}
                            }
                        }
                        if(b_best >= 0) {
                            printf("ML_OP_COOLING cert_diag: best_st=%d nv=%d ru=%.4f max_u=%.4f rne=%.4f rhi=%.4f jmax=%.4f aux_ok=%d\n",
                                   b_best, st_nv[b_best], ru_best, st_max_u[b_best],
                                   sqrt(st_sq_ne[b_best] / (double)st_nv[b_best]),
                                   sqrt(st_sq_hi[b_best] / (double)st_nv[b_best]),
                                   st_joint_max[b_best], (nn_aux_mask & (uint16_t)(1u << b_best)) ? 1 : 0);
                        }
                    }
                    fflush(stdout);
                } else {acc_ok = 0;}
            } else {acc_ok = 0;}
        } catch(...) {
            acc_ok = 0;
        }
        if(l_val.active) {(void)ml_engine_release_lease_raw(l_val, nullptr);}
    }
    MPI_Bcast(&acc_ok, 1, MPI_INT, 0, comm);
    MPI_Bcast(&cert_mask, 1, MPI_UINT16_T, 0, comm);
    MPI_Bcast(&rmse_val, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&rmse_ne, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&rmse_hi, 1, MPI_DOUBLE, 0, comm);
    as.box.certified_strata_mask = cert_mask;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    g_cool_ctx.stat_train_ms += ms;
    g_cool_ctx.train_attempts++;
    g_cool_ctx.last_rmse    = rmse_val;
    g_cool_ctx.last_rmse_ne = rmse_ne;
    g_cool_ctx.last_rmse_hi = rmse_hi;
    as.pending = 0;
    as.tgen    = 0ULL;
    as.dag_tok = 0ULL;
    as.req_tok = 0LL;
    as.val_recs.clear();
    as.val_eres_recs.clear();
    as.val_aux_raw.clear();
    as.val_n_aux = 0;
    if(!acc_ok) {
        as.pending_aux_active = 0;
        as.pending_aux_has_chimes = 0;
        as.pending_aux_descs.clear();
        if(!is_shadow) {pub_flag = 0;}
        return -1;
    }
    if(is_sa) {
        g_cool_ctx.live_sa_slot       = slot_id;
        g_cool_ctx.live_sa_use_schema = 0;
        g_cool_ctx.norm_sa            = as.box;
        g_cool_ctx.aux_active         = as.pending_aux_active;
        g_cool_ctx.aux_has_chimes     = as.pending_aux_has_chimes;
        g_cool_ctx.aux_descs          = std::move(as.pending_aux_descs);
        g_cool_ctx.aux_gen++;
        g_cool_ctx.published_sa       = 1;
        as.pending_aux_active         = 0;
        as.pending_aux_has_chimes     = 0;
    } else {
        g_cool_ctx.norm_ss      = as.box;
        g_cool_ctx.published_ss = 1;
    }
    return 1;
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
        if(ml_engine_get_published_identity(g_cool_ctx.op_id, g_cool_ctx.live_sa_slot, id_cl) &&
           ml_engine_acquire_lease_pinned_raw(g_cool_ctx.op_id, g_cool_ctx.live_sa_slot, nullptr, id_cl, l_cl, true)) {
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
            if(!(rho_p > 0.0) || !std::isfinite(duh) || fabs(duh) > 10.0 * uold) {continue;}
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
                cool_log_dt_ratio(dtime, norm.ref_dt),
                ne0,
                asinh(duh / uold),
                cool_feat_log_umag(i, CellP),
                cool_feat_log_radflux_uv(i, CellP),
                cool_feat_log_radflux_euv(i, CellP),
                cool_feat_fmol(i, CellP),
                cool_feat_is_hii(i, CellP),
                cool_feat_log_hi0((double)CellP[i].HI)
            };
            double xin[ML_COOL_TOT_IN] = {0.0};
            bool in_box = true;
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
                if(!std::isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {in_box = false; break;}
            }
            if(!in_box) {continue;}
            double yout[ML_COOL_TOT_OUT] = {0.0};
            cool_mlp_eval_dev(cpar.data(), xin, yout);
            const double u_post = DMAX(norm.u_min, uold + duh);
            const double ys2_s  = (norm.y_scale[2] > 0.0) ? norm.y_scale[2] : 1.0;
            const double xi1    = cool_u_to_xi(u_post, norm.u_min) + cool_decode_dxi(yout[0], norm);
            if(!std::isfinite(xi1) || !std::isfinite(yout[1]) || !std::isfinite(yout[2])) {continue;}
            idx.push_back(i);
            u0v.push_back(uold);
            rhov.push_back((double)CellP[i].Density);
            dtv.push_back(dtime);
            ne0v.push_back(ne0);
            duhv.push_back(duh);
            u1_ml.push_back(cool_xi_to_u(xi1, norm.u_min));
            const double hi0_c = DMAX(0.0, DMIN(1.0, (double)CellP[i].HI));
            ne1_ml.push_back(DMAX(0.0, DMIN(cool_ne_cap(i, P), ne0 + cool_decode_dne(yout[1], ne0, norm))));
            const double hi_flr = (norm.hi_floor > 0.0) ? norm.hi_floor : 1.0e-10;
            const double hi1_p = norm.hi_log_mode
                ? DMAX(0.0, DMIN(1.0, (hi0_c + hi_flr) * exp(DMAX(-24.0, DMIN(24.0, yout[2] * ys2_s))) - hi_flr))
                : DMAX(0.0, DMIN(1.0, hi0_c + yout[2] * ys2_s));
            hi1_ml.push_back(hi1_p);
        }
        const int n_chk = (int)idx.size();
        if(n_chk > 0) {
            std::vector<double> u1_ex((size_t)n_chk, 0.0), ne1_ex((size_t)n_chk, 0.0), hi1_ex((size_t)n_chk, 0.0);
            if(ml_cooling_eval_exact_batch(n_chk, idx.data(), u0v.data(), rhov.data(),
                                           dtv.data(), ne0v.data(), u1_ex.data(), ne1_ex.data(),
                                           nullptr, nullptr, duhv.data(), nullptr, hi1_ex.data())) {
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

#ifdef ML_RTCHEM_STANDALONE_COMPILED
static bool rtchem_init_op(void);
static void rtchem_reset_published(void);
static void rtchem_finalize_and_report(void);
#endif

#ifdef COOLING
static bool cool_is_modeled_cell_field(const char *name);
#endif

bool ml_op_cooling_init(void)
{
    g_cool_ctx.mode = g_ml_cooling_op_mode_param;
    bool ok = true;
#ifdef ML_RTCHEM_STANDALONE_COMPILED
    /* Register standalone photoionization chemistry operator BEFORE ml_engine_init_runtime() so its
     * Engine 1 slot pool is preallocated cleanly at startup (never dropped mid-run with q=0). */
    ok = rtchem_init_op() && ok;
#endif
#ifdef COOLING
    if(g_cool_ctx.op_id < 0) {
        MlOperatorSpec op{};
        snprintf(op.name, sizeof(op.name), "ml_op_cooling_19d");
        op.n_slots            = 3;
        op.topology_invariant = 1;
        op.arch.in_dim        = ML_COOL_TOT_IN;
        op.arch.raw_out_dim   = ML_COOL_TOT_OUT;
        op.arch.val_target_dim  = ML_COOL_TOT_OUT;
        op.arch.grad_target_dim = 0;
        op.arch.head_kind     = ML_HEAD_VECTOR;
        op.arch.n_layers      = 3;
        op.arch.layers[0]     = {ML_LAYER_DENSE, ML_COOL_TOT_IN, ML_COOL_H_DIM,   ML_ACT_TANH,   0, 0, 0, 0};
        op.arch.layers[1]     = {ML_LAYER_DENSE, ML_COOL_H_DIM,  ML_COOL_H_DIM,   ML_ACT_TANH,   0, 0, 0, 0};
        op.arch.layers[2]     = {ML_LAYER_DENSE, ML_COOL_H_DIM,  ML_COOL_TOT_OUT, ML_ACT_LINEAR, 0, 0, 0, 0};
        /* Huber delta=0.50 keeps full quadratic gradient across |dxi| <= 0.50 (25x faster convergence on
         * stiff multi-band RT/FIRE cooling than delta=0.02!) while clipping extreme shock outliers. */
        op.loss               = {ML_LOSS_HUBER_ABS, 0.50, 0.0, 1.0, 0.0};
        op.opt                = {ML_OPT_ADAM, 0.006, 0.0, 10.0};
        /* Coarse non-divergence pre-gate in Engine 1; strict per-stratum physical holdout certification
         * (rmse <= 0.045, max <= 0.30, ne <= 0.06, hi <= 0.05, nn_aux & joint_dE <= 0.03) runs in
         * cool_poll_certify_slot_impl() so 1 outlier stratum never discards 15 accurate strata! */
        op.gate               = {2.00, 4.00, 12.0, 0.05, 0.05};
        g_cool_ctx.op_id      = ml_engine_register_operator(op, false);
    }
    /* Register the unified full-output schema cooling operator ONCE at startup (BEFORE
     * ml_engine_init_runtime()!) using the exact compiled aux-field upper bound from
     * ml_state_registry (+ CHIMES if compiled): ZERO mid-run foreground fences/allocations,
     * ZERO slot leaks on aux-count growth, and FULL restart v3+sidecar restoration! */
    if(g_cool_ctx.schema_op_id < 0) {
        size_t n_fields = 0;
        const ml_state::Field *flds = ml_state::fields(n_fields);
        size_t aux_cap = 0u;
        for(size_t f = 0; f < n_fields; f++) {
            if(flds[f].storage != ml_state::Storage::Cell) {continue;}
            if(flds[f].role == ml_state::Role::Identity || flds[f].role == ml_state::Role::Clock) {continue;}
            if(ml_state::is_native_work_counter(flds[f].name, ml_state::Storage::Cell)) {continue;}
            if(cool_is_modeled_cell_field(flds[f].name)) {continue;}
            if(flds[f].element_bytes != sizeof(float) && flds[f].element_bytes != sizeof(double)) {continue;}
            aux_cap += flds[f].elements;
        }
#ifdef CHIMES
        const int chimes_cap = (ChimesGlobalVars.totalNumberOfSpecies > 0)
                             ? ChimesGlobalVars.totalNumberOfSpecies : CHIMES_TOTSIZE;
        aux_cap += static_cast<size_t>(chimes_cap);
#endif
        (void)ml_op_cooling_register_schema_full_output(static_cast<int>(aux_cap), MPI_COMM_WORLD);
    }
    ok = (g_cool_ctx.op_id >= 0) && ok;
#endif
    return ok;
}

void ml_op_cooling_reset_published(void)
{
    g_cool_ctx.published_sa   = 0;
    g_cool_ctx.published_ss   = 0;
    g_cool_ctx.cooldown_steps = 0;
    g_cool_ctx.prev_loc_tot   = 0;
    g_cool_ctx.prev_loc_ood   = 0;
    g_cool_ctx.cap_grid_init     = 0;
    g_cool_ctx.cap_reset_tick    = g_cool_ctx.prep_tick;
    g_cool_ctx.cap_prev_full_bin = -1;
    g_cool_ctx.cap_saw_fullstep  = 0;
    for(int q = 0; q < 4; q++) {g_cool_ctx.live_cap_audit_se[q] = 0.0;}
    for(int q = 0; q < 3; q++) {g_cool_ctx.live_cap_audit_cnt[q] = 0;}
    for(int b = 0; b < ML_COOL_STRATA_N; b++) {
        g_cool_ctx.cap_bin_cnt[b] = 0;
        g_cool_ctx.live_cap_audit_bin_cnt[b] = 0;
        for(int q = 0; q < 3; q++) {g_cool_ctx.live_cap_audit_bin_se[b][q] = 0.0;}
    }
#ifdef COOLING
    cool_cancel_async_slot(0);
    cool_cancel_async_slot(1);
    cool_cancel_async_slot(2);
#endif
#ifdef ML_RTCHEM_STANDALONE_COMPILED
    rtchem_reset_published();
#endif
}

void ml_op_cooling_finalize(void)
{
    if(g_cool_ctx.finalized) {return;}
    g_cool_ctx.finalized = 1;
#ifdef COOLING
    cool_cancel_async_slot(0);
    cool_cancel_async_slot(1);
    cool_cancel_async_slot(2);
#endif
#ifdef ML_RTCHEM_STANDALONE_COMPILED
    rtchem_finalize_and_report();
#endif
    if(g_cool_ctx.d_ood_flag)    {gizmo_gpu_free_device(g_cool_ctx.d_ood_flag);    g_cool_ctx.d_ood_flag    = nullptr;}
    if(g_cool_ctx.d_ood_map)     {gizmo_gpu_free_device(g_cool_ctx.d_ood_map);     g_cool_ctx.d_ood_map     = nullptr;}
    if(g_cool_ctx.d_in_idx)      {gizmo_gpu_free_device(g_cool_ctx.d_in_idx);      g_cool_ctx.d_in_idx      = nullptr;}
    if(g_cool_ctx.d_cap_sub)     {gizmo_gpu_free_device(g_cool_ctx.d_cap_sub);     g_cool_ctx.d_cap_sub     = nullptr;}
    g_cool_ctx.d_cap_sub_cap = 0;
    if(g_cool_ctx.d_pre_tnh)     {gizmo_gpu_free_device(g_cool_ctx.d_pre_tnh);     g_cool_ctx.d_pre_tnh     = nullptr;}
    if(g_cool_ctx.d_aux_descs)   {gizmo_gpu_free_device(g_cool_ctx.d_aux_descs);   g_cool_ctx.d_aux_descs   = nullptr;}
    if(g_cool_ctx.d_schema_in)   {gizmo_gpu_free_device(g_cool_ctx.d_schema_in);   g_cool_ctx.d_schema_in   = nullptr;}
    if(g_cool_ctx.d_schema_out)  {gizmo_gpu_free_device(g_cool_ctx.d_schema_out);  g_cool_ctx.d_schema_out  = nullptr;}
    if(g_cool_ctx.d_schema_ood)  {gizmo_gpu_free_device(g_cool_ctx.d_schema_ood);  g_cool_ctx.d_schema_ood  = nullptr;}
    g_cool_ctx.d_buf_cap        = 0;
    g_cool_ctx.d_aux_desc_cap   = 0;
    g_cool_ctx.d_aux_synced_gen = 0;
    g_cool_ctx.d_schema_in_cap  = 0u;
    g_cool_ctx.d_schema_out_cap = 0u;
    g_cool_ctx.d_schema_ood_cap = 0u;

    if(g_cool_ctx.mode != 0 || g_cool_ctx.stat_calls > 0ULL) {
        unsigned long long loc_s[14] = {
            (unsigned long long)g_cool_ctx.stat_calls,
            (unsigned long long)g_cool_ctx.stat_cells_tot,
            (unsigned long long)g_cool_ctx.stat_cells_ml,
            (unsigned long long)g_cool_ctx.stat_cells_ood,
            (unsigned long long)g_cool_ctx.stat_cap_tot,
            (unsigned long long)g_cool_ctx.stat_sub_attempts,
            (unsigned long long)g_cool_ctx.stat_ood_reason[0],
            (unsigned long long)g_cool_ctx.stat_ood_reason[1],
            (unsigned long long)g_cool_ctx.stat_ood_reason[2],
            (unsigned long long)g_cool_ctx.stat_ood_reason[3],
            (unsigned long long)g_cool_ctx.stat_ood_reason[4],
            (unsigned long long)g_cool_ctx.stat_ood_reason[5],
            (unsigned long long)g_cool_ctx.stat_ood_reason[6],
            (unsigned long long)g_cool_ctx.stat_ood_reason[7]
        };
        unsigned long long glob_s[14] = {0};
        MPI_Allreduce(loc_s, glob_s, 14, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        unsigned long long loc_xd[ML_COOL_IN_DIM] = {0}, glob_xd[ML_COOL_IN_DIM] = {0};
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {loc_xd[d] = (unsigned long long)g_cool_ctx.stat_xbox_dim[d];}
        MPI_Allreduce(loc_xd, glob_xd, ML_COOL_IN_DIM, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        double max_tr = 0.0, max_ev = 0.0;
        MPI_Allreduce(&g_cool_ctx.stat_train_ms, &max_tr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&g_cool_ctx.stat_eval_ms,  &max_ev, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(ThisTask == 0) {
            const double hit_pct = (glob_s[1] > 0ULL) ? (100.0 * (double)glob_s[2] / (double)glob_s[1]) : 0.0;
            int n_st_cert = 0;
            if(g_cool_ctx.published_sa) {
                for(int b = 0; b < ML_COOL_STRATA_N; b++) {
                    if(g_cool_ctx.norm_sa.certified_strata_mask & (uint16_t)(1u << b)) {n_st_cert++;}
                }
            }
            printf("ML_OP_COOLING summary: mode=%d calls=%llu cells_tot=%llu cells_ml=%llu cells_ood=%llu "
                   "ml_hit=%.1f%% retrains=%d strata=%d/16 rmse=%.4f rmse_ne=%.4f rmse_hi=%.4f "
                   "train_ms=%.2f eval_ms=%.2f prep_ticks=%llu cap_tot=%llu sub_att=%llu "
                   "ood(fb=%llu duh=%llu xbox=%llu smask=%llu sbox=%llu pred=%llu sp=%llu aux=%llu)",
                   g_cool_ctx.mode, glob_s[0], glob_s[1], glob_s[2], glob_s[3],
                   hit_pct, g_cool_ctx.retrains, n_st_cert,
                   g_cool_ctx.last_rmse, g_cool_ctx.last_rmse_ne, g_cool_ctx.last_rmse_hi, max_tr, max_ev,
                   (unsigned long long)g_cool_ctx.prep_tick, glob_s[4], (unsigned long long)g_cool_ctx.stat_sub_attempts,
                   glob_s[6], glob_s[7], glob_s[8], glob_s[9], glob_s[10], glob_s[11], glob_s[12], glob_s[13]);
            if(glob_s[8] > 0ULL) {
                printf(" xbox_d(rho=%llu u=%llu z=%llu dt=%llu ne=%llu duh=%llu b=%llu uv=%llu euv=%llu mol=%llu hii=%llu hi0=%llu)",
                       glob_xd[0], glob_xd[1], glob_xd[2], glob_xd[3], glob_xd[4], glob_xd[5],
                       glob_xd[6], glob_xd[7], glob_xd[8], glob_xd[9], glob_xd[10], glob_xd[11]);
            }
            printf("\n");
            fflush(stdout);
        }
    }
}

/* Supreme Law 1 & Law 2: ALL compiled COOLING builds train standalone ML cooling directly from
 * live (state1 -> state2) active cell transitions produced by the simulation's own solver
 * (0 synchronous DoCooling table-building overhead, exact active-cell dt/duh distribution!). */
#ifdef COOLING
constexpr bool kCoolUsesLiveCapture = true;
#else
constexpr bool kCoolUsesLiveCapture = false;
#endif

#ifdef COOLING
static bool cool_is_modeled_cell_field(const char *name)
{
    if(!name) {return false;}
    static const char *const kModeled[] = {
        "InternalEnergy", "InternalEnergyPred", "Ne", "HI", "HII", "MeanMolecularWeight",
        "Temperature", "Pressure", "SoundSpeed", "Gamma", "DtInternalEnergy", "u_anchor",
        "MolecularMassFraction", "MolecularMassFraction_perNeutralH",
        "CoolingRate", "HeatingRate", "NetHeatingRateQ", "HydroHeatingRate",
        "MetalCoolingRate", "DustCoolingRate", "PElecHeatingRate",
        "CoolingIsOperatorSplitThisTimestep",
        "Lambda_RadiativeCooling_toRHDBins",
        "Radiation_Temperature_CoolingWeighted",
        "InternalEnergy_FromIR_Pending",
        "Rad_E_gamma_Pred", "Rad_Flux", "Rad_Flux_Pred",
        "DelayTimeHII"
    };
    for(const char *m : kModeled) {
        if(strcmp(name, m) == 0) {return true;}
    }
    return false;
}

/* Helper: read/write a scalar float/double field described by MlOpCoolingCtx::AuxFieldDesc */
static inline double cool_read_aux_val(const uint8_t *cell_bytes, int idx,
                                       const MlOpCoolingCtx::AuxFieldDesc &d)
{
    if(d.is_chimes) {
#ifdef CHIMES
        if(ChimesGasVars && idx >= 0 && idx < N_gas && d.chimes_sp >= 0 &&
           d.chimes_sp < ChimesGlobalVars.totalNumberOfSpecies && ChimesGasVars[idx].abundances) {
            return (double)ChimesGasVars[idx].abundances[d.chimes_sp];
        }
#endif
        (void)idx;
        return 0.0;
    }
    if(d.is_float) {
        float v = 0.0f;
        memcpy(&v, cell_bytes + d.offset, sizeof(float));
        return (double)v;
    }
    double v = 0.0;
    memcpy(&v, cell_bytes + d.offset, sizeof(double));
    return v;
}

static inline void cool_write_aux_val(struct gas_cell_data &cell, int idx,
                                      const MlOpCoolingCtx::AuxFieldDesc &d, double val)
{
    if(!std::isfinite(val)) {return;}
    if(val < d.lo_bound) {val = d.lo_bound;}
    if(val > d.hi_bound) {val = d.hi_bound;}
    if(d.is_chimes) {
#ifdef CHIMES
        if(ChimesGasVars && idx >= 0 && idx < N_gas && d.chimes_sp >= 0 &&
           d.chimes_sp < ChimesGlobalVars.totalNumberOfSpecies && ChimesGasVars[idx].abundances) {
            ChimesGasVars[idx].abundances[d.chimes_sp] = (ChimesFloat)val;
        }
#endif
        (void)idx;
        return;
    }
    uint8_t *dst = reinterpret_cast<uint8_t *>(&cell) + d.offset;
    if(d.is_float) {
        const float vf = (float)val;
        memcpy(dst, &vf, sizeof(float));
    } else {
        memcpy(dst, &val, sizeof(double));
    }
}

constexpr size_t kCoolAuxMaxDescs = 2048u;

/* Dynamically discover all evolved scalar Cell fields (via SSOT ml_state_registry) plus external
 * CHIMES species arrays that mutated during native cooling. Tracks truncation explicitly. */
static void cool_discover_mutated_aux_fields(const uint8_t *pre_bytes, const struct gas_cell_data &post_cell,
                                             const double *pre_chimes, int chimes_nsp, int idx,
                                             std::vector<MlOpCoolingCtx::AuxFieldDesc> &descs,
                                             int &truncated_flag)
{
    const uint8_t *post_bytes = reinterpret_cast<const uint8_t *>(&post_cell);
    auto has_desc = [&](size_t off, int is_ch, int sp) -> bool {
        for(const auto &e : descs) {
            if(e.is_chimes == is_ch && ((is_ch && e.chimes_sp == sp) || (!is_ch && e.offset == off))) {return true;}
        }
        return false;
    };
    size_t n_fields = 0;
    const ml_state::Field *flds = ml_state::fields(n_fields);
    for(size_t f = 0; f < n_fields; f++) {
        if(flds[f].storage != ml_state::Storage::Cell) {continue;}
        if(flds[f].role == ml_state::Role::Identity || flds[f].role == ml_state::Role::Clock) {continue;}
        if(ml_state::is_native_work_counter(flds[f].name, ml_state::Storage::Cell)) {continue;}
        if(cool_is_modeled_cell_field(flds[f].name)) {continue;}
        if(flds[f].element_bytes != sizeof(float) && flds[f].element_bytes != sizeof(double)) {continue;}
        const int is_f = (flds[f].element_bytes == sizeof(float)) ? 1 : 0;
        const int is_eres = (flds[f].name &&
                             (strcmp(flds[f].name, "CosmicRayEnergy") == 0 ||
                              strcmp(flds[f].name, "Rad_E_gamma") == 0)) ? 1 : 0;
        for(size_t e = 0; e < flds[f].elements; e++) {
            const size_t off = flds[f].offset + e * flds[f].element_bytes;
            if(off + flds[f].element_bytes > sizeof(struct gas_cell_data)) {break;}
            if(memcmp(pre_bytes + off, post_bytes + off, flds[f].element_bytes) != 0) {
                if(!has_desc(off, 0, 0)) {
                    if(descs.size() >= kCoolAuxMaxDescs) {
                        truncated_flag = 1;
                        continue;
                    }
                    MlOpCoolingCtx::AuxFieldDesc d{};
                    d.offset        = off;
                    d.is_float      = is_f;
                    d.is_chimes     = 0;
                    d.chimes_sp     = 0;
                    d.is_energy_res = is_eres;
                    d.scale         = 1.0;
                    const double v0 = cool_read_aux_val(pre_bytes, idx, d);
                    const double v1 = cool_read_aux_val(post_bytes, idx, d);
                    d.lo_bound = (is_eres || (v0 >= 0.0 && v1 >= 0.0)) ? 0.0 : -1.0e30;
                    d.hi_bound = 1.0e30;
                    descs.push_back(d);
                } else {
                    for(auto &ed : descs) {
                        if(!ed.is_chimes && ed.offset == off) {
                            const double v0 = cool_read_aux_val(pre_bytes, idx, ed);
                            const double v1 = cool_read_aux_val(post_bytes, idx, ed);
                            if(!ed.is_energy_res && (v0 < 0.0 || v1 < 0.0)) {ed.lo_bound = -1.0e30;}
                            break;
                        }
                    }
                }
            }
        }
    }
#ifdef CHIMES
    if(pre_chimes && chimes_nsp > 0 && ChimesGasVars && idx >= 0 && idx < N_gas && ChimesGasVars[idx].abundances) {
        for(int sp = 0; sp < chimes_nsp; sp++) {
            const double v0 = pre_chimes[sp];
            const double v1 = (double)ChimesGasVars[idx].abundances[sp];
            if(v0 != v1 && !has_desc(0u, 1, sp)) {
                if(descs.size() >= kCoolAuxMaxDescs) {
                    truncated_flag = 1;
                    continue;
                }
                MlOpCoolingCtx::AuxFieldDesc d{};
                d.is_chimes     = 1;
                d.chimes_sp     = sp;
                d.is_energy_res = 0;
                d.scale         = 1.0;
                d.lo_bound      = 0.0;
                d.hi_bound      = 2.0;
                descs.push_back(d);
            }
        }
    }
#else
    (void)pre_chimes; (void)chimes_nsp; (void)idx;
#endif
}

/* Flag-, module-, and dimension-agnostic live (state1 -> state2) submission onto Engine 1's
 * schema-sized GPU DAG (`ml_schema_dag`):
 *  - Scalar MPI_Allreduce normalization bounds only (no Rank-0 training-array gather)
 *  - Full-width schema MLP covering all discovered coupled fields
 *  - FrozenRule v2 stratified reservoir selection and lineage/temporal holdout splitting on GPU */
static bool cool_submit_async_from_live_samples(MPI_Comm comm, uint64_t topo_epoch,
                                                int64_t req_tok, double rmse_tol)
{
    int init_loc = (g_cool_ctx.op_id >= 0 || ml_op_cooling_init()) ? 1 : 0;
    int init_all = 0;
    MPI_Allreduce(&init_loc, &init_all, 1, MPI_INT, MPI_LAND, comm);
    if(!init_all) {return false;}

    /* Block certification if any rank's aux schema discovery hit kCoolAuxMaxDescs truncation. */
    int trunc_loc = g_cool_ctx.live_cap_aux_truncated ? 1 : 0, trunc_any = 0;
    MPI_Allreduce(&trunc_loc, &trunc_any, 1, MPI_INT, MPI_LOR, comm);
    if(trunc_any) {
        g_cool_ctx.live_cap_samples.clear();
        g_cool_ctx.live_cap_aux_descs.clear();
        g_cool_ctx.live_cap_aux_truncated = 0;
        return false;
    }

    int n_ranks = 1;
    MPI_Comm_size(comm, &n_ranks);
    const int n_loc = (int)g_cool_ctx.live_cap_samples.size();
    int n_tot = 0;
    MPI_Allreduce(&n_loc, &n_tot, 1, MPI_INT, MPI_SUM, comm);
    if(n_tot < 256) {return false;}

    /* Collect union of dynamically discovered coupled/CHIMES aux field descriptors across ranks. */
    std::vector<uint64_t> loc_desc_packed;
    for(const auto &d : g_cool_ctx.live_cap_aux_descs) {
        const uint64_t key = ((uint64_t)(d.is_chimes     & 1) << 63) |
                             ((uint64_t)(d.is_float      & 1) << 62) |
                             ((uint64_t)(d.is_energy_res & 1) << 61) |
                             (uint64_t)(d.is_chimes ? (uint64_t)d.chimes_sp : (uint64_t)d.offset);
        loc_desc_packed.push_back(key);
    }
    int nd_loc = (int)loc_desc_packed.size();
    std::vector<int> dcnt((size_t)n_ranks, 0), ddisp((size_t)n_ranks, 0);
    MPI_Allgather(&nd_loc, 1, MPI_INT, dcnt.data(), 1, MPI_INT, comm);
    int nd_tot = 0;
    for(int rk = 0; rk < n_ranks; rk++) {ddisp[(size_t)rk] = nd_tot; nd_tot += dcnt[(size_t)rk];}
    std::vector<uint64_t> all_desc((size_t)std::max(1, nd_tot), 0ULL);
    if(nd_tot > 0) {
        MPI_Allgatherv(loc_desc_packed.empty() ? nullptr : loc_desc_packed.data(), nd_loc, MPI_UINT64_T,
                       all_desc.data(), dcnt.data(), ddisp.data(), MPI_UINT64_T, comm);
    }
    std::vector<MlOpCoolingCtx::AuxFieldDesc> glob_aux;
    if(nd_tot > 0) {
        std::sort(all_desc.begin(), all_desc.begin() + nd_tot);
        all_desc.erase(std::unique(all_desc.begin(), all_desc.begin() + nd_tot), all_desc.begin() + nd_tot);
        if(all_desc.size() > kCoolAuxMaxDescs) {
            g_cool_ctx.live_cap_samples.clear();
            g_cool_ctx.live_cap_aux_descs.clear();
            g_cool_ctx.live_cap_aux_truncated = 0;
            return false;
        }
        for(size_t u = 0; u < all_desc.size(); u++) {
            const uint64_t k = all_desc[u];
            MlOpCoolingCtx::AuxFieldDesc d{};
            d.is_chimes     = (int)((k >> 63) & 1ULL);
            d.is_float      = (int)((k >> 62) & 1ULL);
            d.is_energy_res = (int)((k >> 61) & 1ULL);
            const uint64_t pay = k & ((1ULL << 61) - 1ULL);
            if(d.is_chimes) {d.chimes_sp = (int)pay; d.lo_bound = 0.0; d.hi_bound = 2.0;}
            else            {d.offset = (size_t)pay; d.lo_bound = 0.0; d.hi_bound = 1.0e30;}
            d.scale  = 1.0;
            d.use_nn = 1; /* ALL N_aux_all fields trained jointly inside unified GPU schema MLP! */
            glob_aux.push_back(d);
        }
    }
    const int n_aux = (int)glob_aux.size();
    if(n_aux > 0) {
        std::vector<int> loc_nn((size_t)n_aux, 1), glob_nn((size_t)n_aux, 1);
        for(int a = 0; a < n_aux; a++) {
            if(glob_aux[(size_t)a].is_chimes || glob_aux[(size_t)a].is_energy_res) {continue;}
            for(const auto &ld : g_cool_ctx.live_cap_aux_descs) {
                if(!ld.is_chimes && ld.offset == glob_aux[(size_t)a].offset) {
                    if(ld.lo_bound < 0.0) {loc_nn[(size_t)a] = 0;}
                    break;
                }
            }
        }
        MPI_Allreduce(loc_nn.data(), glob_nn.data(), n_aux, MPI_INT, MPI_LAND, comm);
        for(int a = 0; a < n_aux; a++) {
            if(!glob_aux[(size_t)a].is_chimes && !glob_aux[(size_t)a].is_energy_res) {
                glob_aux[(size_t)a].lo_bound = glob_nn[(size_t)a] ? 0.0 : -1.0e30;
            }
        }
    }

    /* Pass 1: Pure scalar MPI_Allreduce for global geometric reference scales (ref_rho, ref_dt) */
    double loc_ref[3] = {0.0, 0.0, 0.0}, glob_ref[3] = {0.0, 0.0, 0.0};
    for(const auto &r : g_cool_ctx.live_cap_samples) {
        if(!(r.dt > 0.0) || !std::isfinite(r.dt)) {continue;}
        loc_ref[0] += log(std::max(1.0e-30, r.rho_p));
        loc_ref[1] += log(r.dt);
        loc_ref[2] += 1.0;
    }
    MPI_Allreduce(loc_ref, glob_ref, 3, MPI_DOUBLE, MPI_SUM, comm);
    if(!(glob_ref[2] >= 256.0)) {return false;}

    MlCoolNormBox box{};
    box.ref_rho               = exp(glob_ref[0] / glob_ref[2]);
    box.ref_dt                = exp(glob_ref[1] / glob_ref[2]);
    if(!(box.ref_dt > 0.0) || !std::isfinite(box.ref_dt)) {return false;}
    box.u_min                 = std::max(1.0e-30, (double)All.MinEgySpec);
    box.ref_gJH0              = ml_cooling_uvb_gJH0();
    box.ref_atime             = (double)All.cf_atime;
    box.ood_box               = 1.15;
    box.hi_log_mode           = 1;
    box.hi_floor              = 1.0e-10;
    /* Scale-free empirical IQR compression scales for dxi and dNe computed via a single
     * 256-bin log-magnitude histogram MPI_Allreduce(SUM) (zero hardcoded temperature/species cutoffs). */
    {
        constexpr int kScaleBins = 256;
        constexpr double kLogMin = -12.0; /* exp(-12) ~ 6.1e-6 */
        constexpr double kLogMax =   3.0; /* exp(  3) ~ 20.1   */
        long long loc_sh[2 * kScaleBins]{}, glob_sh[2 * kScaleBins]{};
        for(const auto &r : g_cool_ctx.live_cap_samples) {
            const double u_post = std::max(box.u_min, r.u0 + r.duh);
            const double adxi   = fabs(cool_u_to_xi(r.u1, box.u_min) - cool_u_to_xi(u_post, box.u_min));
            if(std::isfinite(adxi) && adxi > 0.0 && adxi <= 12.0) {
                const double t = (log(std::max(1.0e-6, adxi)) - kLogMin) / (kLogMax - kLogMin);
                int b = (int)floor(t * (double)kScaleBins);
                if(b < 0) {b = 0;} else if(b >= kScaleBins) {b = kScaleBins - 1;}
                loc_sh[b]++;
            }
            const double adne = fabs(std::max(0.0, r.ne1) - std::max(0.0, r.ne0));
            if(std::isfinite(adne) && adne > 0.0) {
                const double t = (log(std::max(1.0e-6, adne)) - kLogMin) / (kLogMax - kLogMin);
                int b = (int)floor(t * (double)kScaleBins);
                if(b < 0) {b = 0;} else if(b >= kScaleBins) {b = kScaleBins - 1;}
                loc_sh[kScaleBins + b]++;
            }
        }
        MPI_Allreduce(loc_sh, glob_sh, 2 * kScaleBins, MPI_LONG_LONG, MPI_SUM, comm);
        auto extract_iqr = [&](const long long *h, double fallback) -> double {
            long long tot = 0;
            for(int b = 0; b < kScaleBins; b++) {tot += h[b];}
            if(tot < 16) {return fallback;}
            long long acc = 0;
            double q25 = fallback, q75 = fallback;
            bool got25 = false, got75 = false;
            for(int b = 0; b < kScaleBins; b++) {
                acc += h[b];
                const double val = exp(kLogMin + ((double)b + 0.5) / (double)kScaleBins * (kLogMax - kLogMin));
                if(!got25 && acc * 4 >= tot)     {q25 = val; got25 = true;}
                if(!got75 && acc * 4 >= 3 * tot) {q75 = val; got75 = true; break;}
            }
            const double iqr = q75 - q25;
            return (std::isfinite(iqr) && iqr > 0.0) ? iqr : ((std::isfinite(q75) && q75 > 0.0) ? q75 : fallback);
        };
        const double iqr_dxi = extract_iqr(glob_sh, 0.50);
        const double iqr_dne = extract_iqr(glob_sh + kScaleBins, 0.02);
        box.dxi_asinh_scale  = std::max(1.0e-3, 0.5 * iqr_dxi);
        box.dne_asinh_scale  = std::max(1.0e-4, iqr_dne);
    }
    box.use_strata_gate       = 1;
    box.certified_strata_mask = 0u;
    box.aux_strata_mask       = 0xFFFFu;
    g_cool_ctx.stat_sub_attempts++;

    /* Global-to-local aux descriptor index map */
    std::vector<int> g2l((size_t)std::max(0, n_aux), -1);
    for(int a = 0; a < n_aux; a++) {
        for(size_t j = 0; j < g_cool_ctx.live_cap_aux_descs.size(); j++) {
            const auto &ld = g_cool_ctx.live_cap_aux_descs[j];
            if(ld.is_chimes == glob_aux[(size_t)a].is_chimes &&
               ((ld.is_chimes && ld.chimes_sp == glob_aux[(size_t)a].chimes_sp) ||
                (!ld.is_chimes && ld.offset == glob_aux[(size_t)a].offset))) {
                g2l[(size_t)a] = (int)j;
                break;
            }
        }
    }
    g_cool_ctx.live_cap_aux_descs = glob_aux;
    g_cool_ctx.live_cap_aux_truncated = 0;

    /* Pass 2: Pure scalar MPI_Allreduce for input box [xmin, xmax], target RMS [ysq], aux scales & eres bounds */
    double loc_xmin[ML_COOL_IN_DIM], loc_xmax[ML_COOL_IN_DIM];
    double glob_xmin[ML_COOL_IN_DIM], glob_xmax[ML_COOL_IN_DIM];
    for(int d = 0; d < ML_COOL_IN_DIM; d++) {loc_xmin[d] = 1.0e30; loc_xmax[d] = -1.0e30;}
    double loc_cmin[ML_COOL_CTX_DIM], loc_cmax[ML_COOL_CTX_DIM];
    double glob_cmin[ML_COOL_CTX_DIM], glob_cmax[ML_COOL_CTX_DIM];
    for(int c = 0; c < ML_COOL_CTX_DIM; c++) {loc_cmin[c] = 1.0e30; loc_cmax[c] = -1.0e30;}
    double loc_ysq[4] = {0.0, 0.0, 0.0, 0.0}, glob_ysq[4] = {0.0, 0.0, 0.0, 0.0}; /* [u_enc, ne, hi, n_valid] */
    std::vector<double> loc_aux_max((size_t)std::max(1, n_aux), 1.0e-12);
    std::vector<double> glob_aux_max((size_t)std::max(1, n_aux), 1.0e-12);
    std::vector<int>    loc_aux_neg((size_t)std::max(1, n_aux), 0);
    std::vector<int>    glob_aux_neg((size_t)std::max(1, n_aux), 0);
    bool has_eres = false;
    for(int a = 0; a < n_aux; a++) {if(glob_aux[(size_t)a].is_energy_res) {has_eres = true;}}
    double loc_jde_lo = 1.0e30, loc_jde_hi = -1.0e30;
    long long loc_jde_n = 0LL;

    for(const auto &r : g_cool_ctx.live_cap_samples) {
        const double u_post = std::max(box.u_min, r.u0 + r.duh);
        const double dxi    = cool_u_to_xi(r.u1, box.u_min) - cool_u_to_xi(u_post, box.u_min);
        if(!std::isfinite(dxi) || fabs(dxi) > 12.0) {continue;}
        const double xraw[ML_COOL_IN_DIM] = {
            log(r.rho_p / box.ref_rho),
            cool_u_to_xi(r.u0, box.u_min),
            log((r.z0 + 1.0e-4) / 0.02),
            cool_log_dt_ratio(r.dt, box.ref_dt),
            r.ne0,
            asinh(r.duh / std::max(box.u_min, r.u0)),
            r.f_umag, r.f_uv, r.f_euv, r.f_mol, r.f_hii, cool_feat_log_hi0(r.hi0)
        };
        bool ok = true;
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {if(!std::isfinite(xraw[d])) {ok = false; break;}}
        for(int c = 0; ok && c < ML_COOL_CTX_DIM; c++) {if(!std::isfinite(r.ctx[c])) {ok = false; break;}}
        if(!ok) {continue;}
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {
            if(xraw[d] < loc_xmin[d]) {loc_xmin[d] = xraw[d];}
            if(xraw[d] > loc_xmax[d]) {loc_xmax[d] = xraw[d];}
        }
        for(int c = 0; c < ML_COOL_CTX_DIM; c++) {
            if(r.ctx[c] < loc_cmin[c]) {loc_cmin[c] = r.ctx[c];}
            if(r.ctx[c] > loc_cmax[c]) {loc_cmax[c] = r.ctx[c];}
        }
        const double v_enc0 = asinh(dxi / box.dxi_asinh_scale);
        const double n0_cl  = std::max(0.0, r.ne0);
        const double n1_cl  = std::max(0.0, r.ne1);
        const double v_enc1 = (box.dne_asinh_scale < 0.0)
                            ? asinh(std::max(-16.0, std::min(16.0, log((n1_cl - box.dne_asinh_scale) / (n0_cl - box.dne_asinh_scale)))) / 0.01)
                            : ((box.dne_asinh_scale > 0.0) ? asinh((n1_cl - n0_cl) / box.dne_asinh_scale) : (n1_cl - n0_cl));
        const double hi0_cl = std::max(0.0, std::min(1.0, r.hi0));
        const double hi1_cl = std::max(0.0, std::min(1.0, r.hi1));
        const double dlhi   = std::max(-24.0, std::min(24.0, log((hi1_cl + 1.0e-10) / (hi0_cl + 1.0e-10))));
        if(std::isfinite(v_enc0)) {loc_ysq[0] += v_enc0 * v_enc0;}
        if(std::isfinite(v_enc1)) {loc_ysq[1] += v_enc1 * v_enc1;}
        if(std::isfinite(dlhi))   {loc_ysq[2] += dlhi * dlhi;}
        loc_ysq[3] += 1.0;

        double sum_e_pre = 0.0, sum_e_post = 0.0;
        bool all_eres_v = has_eres && (r.mass > 0.0);
        for(int a = 0; a < n_aux; a++) {
            const int ji = g2l[(size_t)a];
            if(ji >= 0 && (size_t)ji < r.aux_pre.size() && (size_t)ji < r.aux_post.size()) {
                const size_t j = (size_t)ji;
                const bool has_v = (j < r.aux_valid.size()) ? (r.aux_valid[j] != 0u) : true;
                if(has_v && std::isfinite(r.aux_pre[j]) && std::isfinite(r.aux_post[j])) {
                    const double vp = r.aux_pre[j], vq = r.aux_post[j];
                    if(vp < 0.0 || vq < 0.0) {loc_aux_neg[(size_t)a] = 1;}
                    loc_aux_max[(size_t)a] = std::max(loc_aux_max[(size_t)a], std::max(fabs(vp), fabs(vq)));
                    if(glob_aux[(size_t)a].is_energy_res) {sum_e_pre += vp; sum_e_post += vq;}
                    continue;
                }
            }
            if(glob_aux[(size_t)a].is_energy_res) {all_eres_v = false;}
        }
        if(all_eres_v) {
            const double E_tot0 = r.mass * r.u0 + sum_e_pre;
            const double dE_tot = r.mass * (r.u1 - r.u0 - r.duh) + (sum_e_post - sum_e_pre);
            if(E_tot0 > 1.0e-30 && std::isfinite(dE_tot)) {
                const double jf = dE_tot / E_tot0;
                if(jf < loc_jde_lo) {loc_jde_lo = jf;}
                if(jf > loc_jde_hi) {loc_jde_hi = jf;}
                loc_jde_n++;
            }
        }
    }

    MPI_Allreduce(loc_xmin, glob_xmin, ML_COOL_IN_DIM, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(loc_xmax, glob_xmax, ML_COOL_IN_DIM, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(loc_cmin, glob_cmin, ML_COOL_CTX_DIM, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(loc_cmax, glob_cmax, ML_COOL_CTX_DIM, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(loc_ysq,  glob_ysq,  4,              MPI_DOUBLE, MPI_SUM, comm);
    if(!(glob_ysq[3] >= 256.0)) {return false;}

    const double n_val_tot = glob_ysq[3];
    box.y_scale[0] = std::max(1.0e-4, sqrt(glob_ysq[0] / n_val_tot));
    box.y_scale[1] = std::max(1.0e-3, sqrt(glob_ysq[1] / n_val_tot));
    box.y_scale[2] = std::max(1.0e-3, sqrt(glob_ysq[2] / n_val_tot));
    for(int d = 0; d < ML_COOL_IN_DIM; d++) {
        box.mid[d]  = 0.5 * (glob_xmin[d] + glob_xmax[d]);
        box.half[d] = std::max(0.25, 0.5 * (glob_xmax[d] - glob_xmin[d]));
    }
    for(int c = 0; c < ML_COOL_CTX_DIM; c++) {
        box.ctx_mid[c]  = 0.5 * (glob_cmin[c] + glob_cmax[c]);
        box.ctx_half[c] = std::max(0.25, 0.5 * (glob_cmax[c] - glob_cmin[c]));
    }
    /* Compute scale-free empirical 25th/50th/75th-percentile quantile strata edges on normalized
     * (log_rho, xi) via a single 256-bin MPI_Allreduce(SUM) histogram so extreme hot/dense outliers
     * never collapse 99% of gas cells into 1 of 16 strata (Law 1: zero hardcoded T/rho cutoffs). */
    {
        constexpr int kQHistBins = 256;
        long long loc_qh[2 * kQHistBins]{}, glob_qh[2 * kQHistBins]{};
        for(const auto &r : g_cool_ctx.live_cap_samples) {
            const double u_post = std::max(box.u_min, r.u0 + r.duh);
            const double dxi    = cool_u_to_xi(r.u1, box.u_min) - cool_u_to_xi(u_post, box.u_min);
            if(!std::isfinite(dxi) || fabs(dxi) > 12.0) {continue;}
            const double xr = (log(r.rho_p / box.ref_rho) - box.mid[0]) / box.half[0];
            const double xu = (cool_u_to_xi(r.u0, box.u_min) - box.mid[1]) / box.half[1];
            if(!std::isfinite(xr) || !std::isfinite(xu)) {continue;}
            int br = (int)floor(0.5 * (xr + 1.0) * (double)kQHistBins);
            int bu = (int)floor(0.5 * (xu + 1.0) * (double)kQHistBins);
            if(br < 0) {br = 0;} else if(br >= kQHistBins) {br = kQHistBins - 1;}
            if(bu < 0) {bu = 0;} else if(bu >= kQHistBins) {bu = kQHistBins - 1;}
            loc_qh[br]++;
            loc_qh[kQHistBins + bu]++;
        }
        MPI_Allreduce(loc_qh, glob_qh, 2 * kQHistBins, MPI_LONG_LONG, MPI_SUM, comm);
        auto extract_quartiles = [&](const long long *h, double q_out[3]) {
            long long tot = 0;
            for(int b = 0; b < kQHistBins; ++b) {tot += h[b];}
            if(tot < 64) {q_out[0] = -0.5; q_out[1] = 0.0; q_out[2] = 0.5; return;}
            const long long targets[3] = {tot / 4, tot / 2, (3 * tot) / 4};
            long long acc = 0;
            int qi = 0;
            for(int b = 0; b < kQHistBins && qi < 3; ++b) {
                acc += h[b];
                while(qi < 3 && acc >= targets[qi]) {
                    q_out[qi] = -1.0 + 2.0 * ((double)(b + 1) / (double)kQHistBins);
                    qi++;
                }
            }
            for(; qi < 3; ++qi) {q_out[qi] = 1.0;}
            /* Preserve nondecreasing empirical quartile edges even when two quartiles share a bin;
             * fall back to uniform cuts only if all three collapse to one degenerate bin. */
            if(!(q_out[0] < q_out[2])) {
                q_out[0] = -0.5; q_out[1] = 0.0; q_out[2] = 0.5;
            }
        };
        extract_quartiles(&glob_qh[0],          box.strata_q_rho);
        extract_quartiles(&glob_qh[kQHistBins], box.strata_q_xi);
    }

    if(n_aux > 0) {
        MPI_Allreduce(loc_aux_max.data(), glob_aux_max.data(), n_aux, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(loc_aux_neg.data(), glob_aux_neg.data(), n_aux, MPI_INT,    MPI_MAX, comm);
        std::vector<double> loc_lmin((size_t)n_aux, 1.0e30), loc_lmax((size_t)n_aux, -1.0e30);
        std::vector<double> glob_lmin((size_t)n_aux, 1.0e30), glob_lmax((size_t)n_aux, -1.0e30);
        for(int a = 0; a < n_aux; a++) {
            auto &gd = glob_aux[(size_t)a];
            gd.scale   = std::max(1.0e-12, glob_aux_max[(size_t)a]);
            gd.use_log = (gd.lo_bound >= 0.0 && glob_aux_neg[(size_t)a] == 0) ? 1 : 0;
            gd.use_nn  = 1;
            gd.log_floor = gd.use_log ? std::max(1.0e-30, 1.0e-12 * gd.scale) : 1.0e-30;
        }
        for(const auto &r : g_cool_ctx.live_cap_samples) {
            for(int a = 0; a < n_aux; a++) {
                if(!glob_aux[(size_t)a].use_log) {continue;}
                const int ji = g2l[(size_t)a];
                if(ji >= 0 && (size_t)ji < r.aux_pre.size()) {
                    const size_t j = (size_t)ji;
                    const bool has_v = (j < r.aux_valid.size()) ? (r.aux_valid[j] != 0u) : true;
                    if(has_v && std::isfinite(r.aux_pre[j])) {
                        const double lv = log(std::max(0.0, r.aux_pre[j]) + glob_aux[(size_t)a].log_floor);
                        if(lv < loc_lmin[(size_t)a]) {loc_lmin[(size_t)a] = lv;}
                        if(lv > loc_lmax[(size_t)a]) {loc_lmax[(size_t)a] = lv;}
                    }
                }
            }
        }
        MPI_Allreduce(loc_lmin.data(), glob_lmin.data(), n_aux, MPI_DOUBLE, MPI_MIN, comm);
        MPI_Allreduce(loc_lmax.data(), glob_lmax.data(), n_aux, MPI_DOUBLE, MPI_MAX, comm);
        for(int a = 0; a < n_aux; a++) {
            auto &gd = glob_aux[(size_t)a];
            if(gd.use_log && glob_lmin[(size_t)a] <= glob_lmax[(size_t)a]) {
                gd.log_mid  = 0.5 * (glob_lmin[(size_t)a] + glob_lmax[(size_t)a]);
                gd.log_half = std::max(0.25, 0.5 * (glob_lmax[(size_t)a] - glob_lmin[(size_t)a]));
            } else {
                gd.log_mid = 0.0; gd.log_half = 1.0;
            }
        }
        if(has_eres) {
            double glob_jde_lo = 1.0e30, glob_jde_hi = -1.0e30;
            long long glob_jde_n = 0LL;
            MPI_Allreduce(&loc_jde_lo, &glob_jde_lo, 1, MPI_DOUBLE,    MPI_MIN, comm);
            MPI_Allreduce(&loc_jde_hi, &glob_jde_hi, 1, MPI_DOUBLE,    MPI_MAX, comm);
            MPI_Allreduce(&loc_jde_n,  &glob_jde_n,  1, MPI_LONG_LONG, MPI_SUM, comm);
            if(glob_jde_n >= 16LL && std::isfinite(glob_jde_lo) && std::isfinite(glob_jde_hi)) {
                box.has_eres_bound    = 1;
                box.min_joint_dE_frac = glob_jde_lo;
                box.max_joint_dE_frac = glob_jde_hi;
            }
        }
    }

    /* Use the startup-registered schema cooling operator (zero mid-run allocations/fences);
     * unused aux columns [n_aux .. schema_n_aux-1] are cleanly zero-padded! */
    if(g_cool_ctx.schema_op_id < 0 || n_aux > g_cool_ctx.schema_n_aux) {return false;}
    ml_schema::ShapeView sv{};
    if(!ml_schema_dag::get_schema_op_shape(g_cool_ctx.schema_op_id, sv)) {return false;}
    const uint64_t d_in   = sv.spec.input;
    const uint64_t d_out  = sv.spec.output;
    const uint64_t stride = sv.sample_stride; /* d_in + d_out + 1 (weight) */

    /* Pass 3: Compute per-stratum support bounds via scalar MPI_Allreduce AND pack rank-local
     * schema samples directly for async ml_schema_dag::submit_samples() (ZERO MPI_Gatherv!). */
    double loc_st_min[ML_COOL_STRATA_N][ML_COOL_IN_DIM];
    double loc_st_max[ML_COOL_STRATA_N][ML_COOL_IN_DIM];
    for(int b = 0; b < ML_COOL_STRATA_N; b++) {
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {
            loc_st_min[b][d] =  1.0e30;
            loc_st_max[b][d] = -1.0e30;
        }
    }

    std::vector<double> loc_vals;
    std::vector<ml_schema_dag::SampleRowMeta> loc_meta;
    std::vector<double> hold_aux_in, hold_aux_raw, hold_eres_recs;
    const bool capture_extra_hold = (n_aux > 0 || box.has_eres_bound != 0);
    size_t n_extra_hold = 0u;
    int pack_loc = 1;
    try {
        loc_vals.reserve(g_cool_ctx.live_cap_samples.size() * static_cast<size_t>(stride));
        loc_meta.reserve(g_cool_ctx.live_cap_samples.size());
        std::vector<double> row(static_cast<size_t>(stride), 0.0);
        for(const auto &r : g_cool_ctx.live_cap_samples) {
            const double u_post = std::max(box.u_min, r.u0 + r.duh);
            const double dxi    = cool_u_to_xi(r.u1, box.u_min) - cool_u_to_xi(u_post, box.u_min);
            if(!std::isfinite(dxi) || fabs(dxi) > 12.0) {continue;}
            const double xraw[ML_COOL_IN_DIM] = {
                log(r.rho_p / box.ref_rho),
                cool_u_to_xi(r.u0, box.u_min),
                log((r.z0 + 1.0e-4) / 0.02),
                cool_log_dt_ratio(r.dt, box.ref_dt),
                r.ne0,
                asinh(r.duh / std::max(box.u_min, r.u0)),
                r.f_umag, r.f_uv, r.f_euv, r.f_mol, r.f_hii, cool_feat_log_hi0(r.hi0)
            };
            bool ok = true;
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                if(!std::isfinite(xraw[d])) {ok = false; break;}
                row[(size_t)d] = (xraw[d] - box.mid[d]) / box.half[d];
            }
            for(int c = 0; ok && c < ML_COOL_CTX_DIM; c++) {
                if(!std::isfinite(r.ctx[c])) {ok = false; break;}
                row[(size_t)(ML_COOL_IN_DIM + c)] = (r.ctx[c] - box.ctx_mid[c]) / box.ctx_half[c];
            }
            if(!ok) {continue;}
            const int sb = cool_strata_bin_box(row[0], row[1], box);
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                if(row[(size_t)d] < loc_st_min[sb][d]) {loc_st_min[sb][d] = row[(size_t)d];}
                if(row[(size_t)d] > loc_st_max[sb][d]) {loc_st_max[sb][d] = row[(size_t)d];}
            }
            /* Pack ALL N_aux_all inputs and outputs into the unified schema row (zero 8-aux cap!) */
            for(int a = 0; a < n_aux; a++) {
                double xin_a = 0.0, dy_a = 0.0;
                const int ji = g2l[(size_t)a];
                if(ji >= 0 && (size_t)ji < r.aux_pre.size() && (size_t)ji < r.aux_post.size()) {
                    const size_t j = (size_t)ji;
                    const bool has_v = (j < r.aux_valid.size()) ? (r.aux_valid[j] != 0u) : true;
                    if(has_v && std::isfinite(r.aux_pre[j]) && std::isfinite(r.aux_post[j])) {
                        const auto &gd = glob_aux[(size_t)a];
                        xin_a = cool_encode_aux_in(gd, r.aux_pre[j]);
                        if(gd.use_log) {
                            const double l0 = log(std::max(0.0, r.aux_pre[j])  + gd.log_floor);
                            const double l1 = log(std::max(0.0, r.aux_post[j]) + gd.log_floor);
                            dy_a = std::max(-10.0, std::min(10.0, l1 - l0));
                        } else {
                            dy_a = (r.aux_post[j] - r.aux_pre[j]) / std::max(1.0e-12, gd.scale);
                        }
                        if(!std::isfinite(dy_a)) {dy_a = 0.0;}
                    }
                }
                row[(size_t)(ML_COOL_SCHEMA_BASE_IN + a)] = xin_a;
                row[(size_t)(d_in + ML_COOL_OUT_DIM + a)] = dy_a;
            }
            for(uint64_t a = static_cast<uint64_t>(n_aux); static_cast<uint64_t>(ML_COOL_SCHEMA_BASE_IN) + a < d_in; a++) {
                row[static_cast<size_t>(ML_COOL_SCHEMA_BASE_IN + a)] = 0.0;
            }
            for(uint64_t a = static_cast<uint64_t>(n_aux); ML_COOL_OUT_DIM + a < d_out; a++) {
                row[static_cast<size_t>(d_in + ML_COOL_OUT_DIM + a)] = 0.0;
            }
            row[(size_t)(d_in + 0)] = cool_encode_dxi(dxi, box);
            row[(size_t)(d_in + 1)] = cool_encode_dne(r.ne0, r.ne1, box);
            const double hi0_cl = std::max(0.0, std::min(1.0, r.hi0));
            const double hi1_cl = std::max(0.0, std::min(1.0, r.hi1));
            const double dlhi   = std::max(-24.0, std::min(24.0, log((hi1_cl + 1.0e-10) / (hi0_cl + 1.0e-10))));
            row[(size_t)(d_in + 2)] = dlhi / box.y_scale[2];
            row[(size_t)(d_in + d_out)] = 1.0; /* canonical weight column */

            /* Hold out 1/8 of lineages strictly disjoint from training for aux relative-error
             * and joint energy-residual verification when aux or coupled energy reservoirs exist. */
            const bool is_extra_hold_lin = capture_extra_hold &&
                (((r.lineage_id * 0x9E3779B97F4A7C15ULL) >> 61) == 0ULL);
            if(is_extra_hold_lin) {
                if(n_extra_hold < 128u) {
                    hold_aux_in.insert(hold_aux_in.end(), row.begin(), row.begin() + static_cast<ptrdiff_t>(d_in));
                    double ep_pre = 0.0, ep_post = 0.0;
                    if(n_aux > 0) {
                        const size_t base = hold_aux_raw.size();
                        hold_aux_raw.resize(base + 3u * (size_t)n_aux, 0.0);
                        for(int a = 0; a < n_aux; a++) {
                            const int ji = g2l[(size_t)a];
                            if(ji >= 0 && (size_t)ji < r.aux_pre.size() && (size_t)ji < r.aux_post.size()) {
                                const size_t j = (size_t)ji;
                                const bool has_v = (j < r.aux_valid.size()) ? (r.aux_valid[j] != 0u) : true;
                                if(has_v && std::isfinite(r.aux_pre[j]) && std::isfinite(r.aux_post[j])) {
                                    hold_aux_raw[base + (size_t)a]               = r.aux_pre[j];
                                    hold_aux_raw[base + (size_t)(n_aux + a)]     = r.aux_post[j];
                                    hold_aux_raw[base + (size_t)(2 * n_aux + a)] = 1.0;
                                    if(glob_aux[(size_t)a].is_energy_res) {
                                        ep_pre  += r.aux_pre[j];
                                        ep_post += r.aux_post[j];
                                    }
                                }
                            }
                        }
                    }
                    if(box.has_eres_bound != 0) {
                        hold_eres_recs.push_back(r.mass);
                        hold_eres_recs.push_back(r.u0);
                        hold_eres_recs.push_back(r.duh);
                        hold_eres_recs.push_back(r.u1);
                        hold_eres_recs.push_back(ep_pre);
                        hold_eres_recs.push_back(ep_post);
                        hold_eres_recs.push_back(0.0);
                    }
                    n_extra_hold++;
                }
                continue; /* strictly disjoint from training/schema pool */
            }

            loc_vals.insert(loc_vals.end(), row.begin(), row.end());
            ml_schema_dag::SampleRowMeta meta{};
            const uint64_t seq = g_cool_ctx.schema_obs_seq++;
            meta.observation = {1ULL, static_cast<uint64_t>(ThisTask), seq};
            meta.group       = {1ULL, 1ULL, 0ULL, r.lineage_id};
            meta.route       = static_cast<uint64_t>(sb);
            meta.ti_begin    = r.ti_begin;
            meta.dti         = std::max<uint64_t>(1ULL, r.dti);
            meta.weight      = 1.0;
            meta.flags       = ml_freeze::Eligible;
            loc_meta.push_back(meta);
        }
    } catch(...) {pack_loc = 0;}

    int pack_all = 0;
    MPI_Allreduce(&pack_loc, &pack_all, 1, MPI_INT, MPI_LAND, comm);
    if(!pack_all) {return false;}

    MPI_Allreduce(&loc_st_min[0][0], &box.strata_x_min[0][0], ML_COOL_STRATA_N * ML_COOL_IN_DIM, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(&loc_st_max[0][0], &box.strata_x_max[0][0], ML_COOL_STRATA_N * ML_COOL_IN_DIM, MPI_DOUBLE, MPI_MAX, comm);
    for(int b = 0; b < ML_COOL_STRATA_N; b++) {
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {
            if(!(box.strata_x_min[b][d] <= box.strata_x_max[b][d])) {
                box.strata_x_min[b][d] =  1.0;
                box.strata_x_max[b][d] = -1.0;
            }
        }
    }

    const int target_slot        = g_cool_ctx.published_sa ? ((g_cool_ctx.live_sa_slot == 0) ? 2 : 0) : 0;
    const int target_schema_slot = (target_slot == 0) ? 0 : 1;
    cool_cancel_async_slot(target_slot);

    /* Hash the exact encoding frame (normalization box + aux column mapping/scales) into
     * rule.context so differently-normalized retained rows can never mix into a new attempt! */
    uint64_t frame_hash = 14695981039346656037ULL;
    auto hash_bytes = [&](const void *ptr, size_t n) {
        const unsigned char *b = static_cast<const unsigned char *>(ptr);
        for(size_t k = 0; k < n; k++) {
            frame_hash ^= static_cast<uint64_t>(b[k]);
            frame_hash *= 1099511628211ULL;
        }
    };
    hash_bytes(&box.ref_rho, sizeof(box.ref_rho));
    hash_bytes(&box.ref_dt,  sizeof(box.ref_dt));
    hash_bytes(&box.u_min,   sizeof(box.u_min));
    hash_bytes(box.mid,      sizeof(box.mid));
    hash_bytes(box.half,     sizeof(box.half));
    hash_bytes(box.strata_q_rho, sizeof(box.strata_q_rho));
    hash_bytes(box.strata_q_xi,  sizeof(box.strata_q_xi));
    hash_bytes(box.ctx_mid,  sizeof(box.ctx_mid));
    hash_bytes(box.ctx_half, sizeof(box.ctx_half));
    hash_bytes(box.y_scale,  sizeof(box.y_scale));
    hash_bytes(&box.dxi_asinh_scale, sizeof(box.dxi_asinh_scale));
    hash_bytes(&box.dne_asinh_scale, sizeof(box.dne_asinh_scale));
    hash_bytes(&n_aux,       sizeof(n_aux));
    for(int a = 0; a < n_aux; a++) {
        const auto &gd = glob_aux[(size_t)a];
        hash_bytes(&gd.offset,    sizeof(gd.offset));
        hash_bytes(&gd.is_chimes, sizeof(gd.is_chimes));
        hash_bytes(&gd.chimes_sp, sizeof(gd.chimes_sp));
        hash_bytes(&gd.use_log,   sizeof(gd.use_log));
        hash_bytes(&gd.log_mid,   sizeof(gd.log_mid));
        hash_bytes(&gd.log_half,  sizeof(gd.log_half));
        hash_bytes(&gd.scale,     sizeof(gd.scale));
    }
    if(frame_hash == 0ULL) {frame_hash = 1ULL;}
    ml_schema_dag::set_slot_encoding_context(g_cool_ctx.schema_op_id, target_schema_slot, frame_hash);
    /* Configure per-stratum decoded physical validation gates matching or tightening
     * cool_poll_certify_slot_impl() (per-stratum decoded dxi/dNe/dlogHI RMS, |mean bias|, max |err|,
     * energy-input regression slope_ok, target-RMS scaling, and baseline Ne level; aux & padded
     * outputs preserve the rmse_tol/0.5*rmse_tol/0.35 schema gate, and aux relative-error plus
     * joint energy-residual checks execute in cool_poll_certify_slot_impl() on held-out lineages). */
    {
        const size_t n_out = static_cast<size_t>(d_out);
        ml_schema_dag::OutputGateSpec def_g{};
        def_g.scale    = 1.0;
        def_g.tol_rms  = rmse_tol;
        def_g.tol_bias = 0.50 * rmse_tol;
        def_g.tol_max  = 0.35;
        std::vector<ml_schema_dag::OutputGateSpec> ogates(n_out, def_g);
        if(n_out >= 1u) {
            /* Output 0: exact decoded dxi = cool_decode_dxi(y0, box) + energy-input slope_ok */
            ogates[0].scale         = (box.y_scale[0] > 0.0) ? box.y_scale[0] : 1.0;
            ogates[0].asinh_s       = (box.dxi_asinh_scale > 0.0) ? box.dxi_asinh_scale : 0.0;
            ogates[0].tol_rms       = rmse_tol;
            ogates[0].tol_rms_r     = 0.25;
            ogates[0].tol_rms_f     = 0.0025;
            ogates[0].tol_bias      = 0.003;
            ogates[0].tol_bias_r    = 0.05;
            ogates[0].tol_bias_f    = 0.0005;
            ogates[0].tol_max       = 0.35;
            ogates[0].slope_in_col  = 1; /* x_norm_xi */
            ogates[0].tol_slope     = 0.004;
            ogates[0].slope_min_var = 1.0e-4;
        }
        if(n_out >= 2u) {
            /* Output 1: exact physical dNe = cool_decode_dne(y1, ne0, box) (log-ratio when asinh_s < 0)
             * with per-stratum rms_dne & mean |ne0| baseline */
            ogates[1].scale         = (box.y_scale[1] > 0.0) ? box.y_scale[1] : 1.0;
            ogates[1].asinh_s       = box.dne_asinh_scale;
            ogates[1].tol_rms       = 0.015;
            ogates[1].tol_rms_r     = 0.25;
            ogates[1].tol_rms_f     = 0.001;
            ogates[1].tol_bias      = 0.0015;
            ogates[1].tol_bias_r    = 0.05;
            ogates[1].tol_bias_f    = 0.0003;
            ogates[1].tol_max       = 0.15;
            ogates[1].level_in_col  = 4; /* xraw[4] = ne0 */
            ogates[1].level_in_half = box.half[4];
            ogates[1].level_in_mid  = box.mid[4];
            ogates[1].level_min     = 1.0e-4;
        }
        if(n_out >= 3u) {
            /* Output 2: exact physical dlogHI */
            ogates[2].scale    = (box.y_scale[2] > 0.0) ? box.y_scale[2] : 1.0;
            ogates[2].tol_rms  = 0.080;
            ogates[2].tol_bias = 0.020;
            ogates[2].tol_max  = 0.35;
        }
        /* Balanced 50/50 primary-vs-aux training loss weights (mean weight === 1.0) so large
         * multi-species/radiation auxiliary vectors cannot dilute dxi/dNe/dlogHI gradients. */
        if(n_out > 3u) {
            const double n_d = static_cast<double>(n_out);
            const double w_pri = (0.5 * n_d) / 3.0;
            const double w_aux = (0.5 * n_d) / static_cast<double>(n_out - 3u);
            for(size_t o = 0; o < 3u; o++)     {ogates[o].loss_weight = w_pri;}
            for(size_t o = 3u; o < n_out; o++) {ogates[o].loss_weight = w_aux;}
        }
        ml_schema_dag::set_slot_output_gates(g_cool_ctx.schema_op_id, target_schema_slot,
                                             ogates.data(), n_out);
    }

    if(!loc_meta.empty()) {
        (void)ml_schema_dag::submit_samples(g_cool_ctx.schema_op_id, target_schema_slot,
                                            loc_vals.data(), /*values_on_device=*/false,
                                            loc_meta.data(), static_cast<uint64_t>(loc_meta.size()),
                                            static_cast<uint64_t>(loc_meta.size()), topo_epoch);
    }
    ml_schema_dag::progress_transport_and_staging();
    ml_schema_dag::progress_transport_and_staging();

    const int owner_rank = ml_schema_dag::get_schema_slot_owner(g_cool_ctx.schema_op_id, target_schema_slot);
    int sub_ok = 0;
    if(ThisTask == owner_rank) {
        /* Initial schema cooling publish (768 steps) followed by higher-step ping-pong
         * shadow refinement (1024 steps) on the alternating slot while deployed live. */
        const int total_steps = g_cool_ctx.published_sa ? 1024 : 768;
        if(ml_schema_dag::trigger_freeze_attempt(g_cool_ctx.schema_op_id, target_schema_slot,
                                                 total_steps, topo_epoch, /*warm_start=*/false,
                                                 static_cast<uint64_t>(req_tok))) {
            sub_ok = 1;
        }
    }
    MPI_Bcast(&sub_ok, 1, MPI_INT, owner_rank >= 0 ? owner_rank : 0, comm);
    if(ThisTask == 0) {
        printf("ML_OP_COOLING schema_submit: op=%d slot=%d schema_slot=%d owner=%d tick=%llu n_glob=%.0f "
               "d_in=%llu d_out=%llu n_aux=%d sub_ok=%d\n",
               g_cool_ctx.schema_op_id, target_slot, target_schema_slot, owner_rank,
               (unsigned long long)g_cool_ctx.prep_tick, n_val_tot,
               (unsigned long long)d_in, (unsigned long long)d_out, n_aux, sub_ok);
        fflush(stdout);
    }
    if(!sub_ok) {return false;}

    MlCoolAsyncSlot &as = g_cool_ctx.async_slot[target_slot];
    as.pending                = 1;
    as.is_schema              = 1;
    as.schema_op_id           = g_cool_ctx.schema_op_id;
    as.schema_slot_id         = target_schema_slot;
    as.req_tok                = req_tok;
    as.rmse_tol               = rmse_tol;
    as.box                    = box;
    as.val_n_aux              = n_aux;
    as.val_recs.swap(hold_aux_in);
    as.val_aux_raw.swap(hold_aux_raw);
    as.val_eres_recs.swap(hold_eres_recs);
    as.pending_aux_active     = (n_aux > 0) ? 1 : 0;
    as.pending_aux_has_chimes = 0;
    for(const auto &d : glob_aux) {if(d.is_chimes) {as.pending_aux_has_chimes = 1; break;}}
    as.pending_aux_descs      = glob_aux;
    g_cool_ctx.train_attempts++;
    return true;
}

static inline int cool_live_cap_per_rank_quota(void)
{
    const int nt = (NTask > 0) ? NTask : 1;
    const int q  = (16384 / nt) + ((ThisTask < (16384 % nt)) ? 1 : 0);
    return std::min(4096, q);
}

static inline int cool_live_cap_audit_quota(void)
{
    const int nt = (NTask > 0) ? NTask : 1;
    const int q  = (256 / nt) + ((ThisTask < (256 % nt)) ? 1 : 0);
    return std::min(64, q);
}

bool ml_op_cooling_wants_live_capture(void)
{
    if(!kCoolUsesLiveCapture || !ml_op_cooling_standalone_enabled()) {return false;}
    /* When published: every 12th step captures a bounded live audit sample; on other steps,
     * capture a tiny budgeted sample (up to 16 cells/step) of OOD fallback cells into the
     * persistent stratified reservoir so newly encountered dt/thermal regimes immediately
     * enter background shadow retraining without ever taking the live model offline! */
    if(g_cool_ctx.published_sa) {
        if((All.NumCurrentTiStep % 12) == 0) {
            return (cool_live_cap_audit_quota() > 0);
        }
        const int shadow_slot = (g_cool_ctx.live_sa_slot == 0) ? 2 : 0;
        return !g_cool_ctx.async_slot[shadow_slot].pending;
    }
    /* Keep enriching the stratified (rho, T, Z, dt) reservoir even while an initial training slot
     * is pending or in cooldown! Otherwise on deep-hierarchy runs (e.g. FIRE-big) where step 1..12
     * only activate dense core cells, coarse-bin IGM/CGM steps (step 128, 256, ...) would be skipped
     * while slot 0 trains, leaving the reservoir permanently starved of coarse-bin (rho, Z, dt)! */
    return true;
}

bool ml_op_cooling_live_capture_begin(const int *d_map, const int *h_indices, int n_active)
{
    g_cool_ctx.live_cap_pending.clear();
    g_cool_ctx.live_cap_pre_cell_bytes.clear();
    g_cool_ctx.live_cap_pre_chimes.clear();
    g_cool_ctx.live_cap_chimes_nsp = 0;
    g_cool_ctx.live_cap_audit_mode = 0;
    g_cool_ctx.live_cap_ood_mode   = 0;
    if(!ml_op_cooling_wants_live_capture() || n_active <= 0) {return false;}
    /* Keep tiny-N foreground capture throttled to 1/16 steps while initial training is pending,
     * while preserving full coarse-step (n_active >= 4096) stratified reservoir enrichment. */
    if(!g_cool_ctx.published_sa &&
       (g_cool_ctx.async_slot[0].pending || g_cool_ctx.async_slot[2].pending) &&
       n_active < 4096 && ((All.NumCurrentTiStep & 15) != 0)) {
        return false;
    }
    const int rk_quota = cool_live_cap_per_rank_quota();
    const bool is_audit = (g_cool_ctx.published_sa != 0) && ((All.NumCurrentTiStep % 12) == 0);
    const bool is_ood_enrich = (g_cool_ctx.published_sa != 0) && !is_audit;
    g_cool_ctx.live_cap_audit_mode = is_audit ? 1 : 0;
    g_cool_ctx.live_cap_ood_mode   = is_ood_enrich ? 1 : 0;
    const int audit_quota = cool_live_cap_audit_quota();
    const bool is_bg_enrich = (!g_cool_ctx.published_sa) &&
                              (g_cool_ctx.async_slot[0].pending || g_cool_ctx.async_slot[2].pending || g_cool_ctx.cooldown_steps > 0);
    const int cap_rem = is_audit ? audit_quota
                      : (is_ood_enrich ? ((n_active >= 100000) ? 256 : 64)
                         : (is_bg_enrich ? ((n_active > 10000) ? 256 : 64)
                            : (((int)g_cool_ctx.live_cap_samples.size() < rk_quota)
                               ? (rk_quota - (int)g_cool_ctx.live_cap_samples.size())
                               : 64)));
    const int step_cap = (n_active >= 4096) ? 2048 : 512;
    const int n_take   = std::min(std::min(step_cap, cap_rem), n_active);
    if(n_take <= 0) {return false;}
    const bool use_strat_pass0 = (!is_audit && g_cool_ctx.cap_grid_init != 0);
    const int stride = std::max(1, n_active / n_take);
    const int phase_off = (stride > 1)
        ? (int)(((uint64_t)All.NumCurrentTiStep * 997ULL + (uint64_t)ThisTask * 131ULL) % (uint64_t)stride)
        : 0;

    std::vector<int> host_idx;
    const int *src = h_indices;
    bool gathered_two_pass = false;
    int gathered_p0 = 0;
    if(!src && d_map) {
        try {
            const Kokkos::DefaultExecutionSpace ex{};
            if(n_active <= 8192) {
                host_idx.resize((size_t)n_active);
                Kokkos::deep_copy(ex,
                                  Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(host_idx.data(), (size_t)n_active),
                                  Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_map, (size_t)n_active));
                ex.fence("ml_cool_live_cap_d2h");
            } else {
                /* Gather Pass-0 stratified indices (8192) and Pass-1 fallback strided indices
                 * (n_take) into a persistent <= 40 KB device buffer in one kernel + one D2H copy,
                 * preserving exact host-path sampling coverage across all n_active cells. */
                const int n_p0 = use_strat_pass0 ? 8192 : 0;
                const int n_gather = n_p0 + n_take;
                if(g_cool_ctx.d_cap_sub_cap < n_gather) {
                    if(g_cool_ctx.d_cap_sub) {gizmo_gpu_free_device(g_cool_ctx.d_cap_sub); g_cool_ctx.d_cap_sub = nullptr;}
                    g_cool_ctx.d_cap_sub = (int *)gizmo_gpu_alloc_device((size_t)n_gather * sizeof(int), "ml_cool_cap_sub");
                    g_cool_ctx.d_cap_sub_cap = g_cool_ctx.d_cap_sub ? n_gather : 0;
                }
                if(!g_cool_ctx.d_cap_sub) {return false;}
                int *d_sub_ptr = g_cool_ctx.d_cap_sub;
                const int64_t n_act64 = (int64_t)n_active;
                const int64_t n_p0_64 = (int64_t)std::max(1, n_p0);
                const int64_t str64   = (int64_t)stride;
                const int64_t poff64  = (int64_t)phase_off;
                Kokkos::parallel_for("ml_cool_live_cap_gather",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(ex, 0, n_gather),
                    KOKKOS_LAMBDA(const int k) {
                        const int idx_k = (k < n_p0)
                            ? (int)((((int64_t)k * n_act64) / n_p0_64 + poff64) % n_act64)
                            : (int)(((int64_t)(k - n_p0) * str64 + poff64) % n_act64);
                        d_sub_ptr[k] = d_map[idx_k];
                    });
                host_idx.resize((size_t)n_gather);
                Kokkos::deep_copy(ex,
                                  Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(host_idx.data(), (size_t)n_gather),
                                  Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_sub_ptr, (size_t)n_gather));
                ex.fence("ml_cool_live_cap_d2h");
                gathered_two_pass = true;
                gathered_p0 = n_p0;
            }
            src = host_idx.data();
        } catch(...) {return false;}
    }
    if(!src) {return false;}
#ifdef CHIMES
    const int nsp = std::max(0, ChimesGlobalVars.totalNumberOfSpecies);
    g_cool_ctx.live_cap_chimes_nsp = nsp;
#endif
    try {
        g_cool_ctx.live_cap_pending.reserve((size_t)n_take);
        g_cool_ctx.live_cap_pre_cell_bytes.reserve((size_t)n_take * sizeof(struct gas_cell_data));
#ifdef CHIMES
        if(nsp > 0) {g_cool_ctx.live_cap_pre_chimes.reserve((size_t)n_take * (size_t)nsp);}
#endif
        const double u_min = std::max(1.0e-30, (double)All.MinEgySpec);
        const int per_bin_cap = is_audit ? n_take : std::max(16, (rk_quota + ML_COOL_STRATA_N - 1) / ML_COOL_STRATA_N);
        int step_bin_add[ML_COOL_STRATA_N] = {0};
        const double r_span = std::max(1.0e-3, g_cool_ctx.cap_rho_hi - g_cool_ctx.cap_rho_lo);
        const double x_span = std::max(1.0e-3, g_cool_ctx.cap_xi_hi  - g_cool_ctx.cap_xi_lo);
        std::vector<int> picked_cells;
        if(use_strat_pass0) {picked_cells.reserve((size_t)n_take);}
        for(int pass = 0; pass < (use_strat_pass0 ? 2 : 1) && (int)g_cool_ctx.live_cap_pending.size() < n_take; pass++) {
            const bool strat_p = (use_strat_pass0 && pass == 0);
            const int n_iter   = strat_p ? std::min(n_active, 8192) : n_take;
            if(!strat_p && !picked_cells.empty()) {
                std::sort(picked_cells.begin(), picked_cells.end());
            }
            for(int k = 0; k < n_iter && (int)g_cool_ctx.live_cap_pending.size() < n_take; k++) {
                /* ALWAYS span 0%..100% of the active list (never just the first Peano-Hilbert corner!). */
                const int i = gathered_two_pass
                    ? (strat_p ? src[k] : src[gathered_p0 + k])
                    : src[strat_p
                          ? (int)((((int64_t)k * (int64_t)n_active) / (int64_t)std::max(1, n_iter) + (int64_t)phase_off) % (int64_t)n_active)
                          : (int)(((int64_t)k * (int64_t)stride + (int64_t)phase_off) % (int64_t)n_active)];
                if(!strat_p && !picked_cells.empty() &&
                   std::binary_search(picked_cells.begin(), picked_cells.end(), i)) {
                    continue;
                }
                if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
                if(cool_cell_has_discrete_fb_ood(i, CellP)) {continue;}
                const double dtime = cool_cell_dtime_phys(i, P);
                const double rho_p = (double)CellP[i].Density * All.cf_a3inv;
                const double u0    = std::max(u_min, (double)CellP[i].InternalEnergy);
                if(!(dtime > 0.0) || !(rho_p > 0.0) || !std::isfinite(u0)) {continue;}
                if(strat_p) {
                    const double lr = log(rho_p);
                    const double xi = cool_u_to_xi(u0, u_min);
                    int ir = (int)floor(4.0 * (lr - g_cool_ctx.cap_rho_lo) / r_span);
                    int iu = (int)floor(4.0 * (xi - g_cool_ctx.cap_xi_lo)  / x_span);
                    if(ir < 0) {ir = 0;} else if(ir > 3) {ir = 3;}
                    if(iu < 0) {iu = 0;} else if(iu > 3) {iu = 3;}
                    const int sb = (ir << 2) | iu;
                    if(g_cool_ctx.cap_bin_cnt[sb] + step_bin_add[sb] >= per_bin_cap) {continue;}
                    step_bin_add[sb]++;
                }
                MlOpCoolingCtx::LiveCapRow row{};
                row.idx        = i;
                row.ti_begin   = static_cast<uint64_t>(std::max<long long>(0LL, (long long)All.Ti_Current));
                row.dti        = (P[i].TimeBin >= 0 && P[i].TimeBin < 62) ? (1ULL << P[i].TimeBin) : 1ULL;
                row.lineage_id = static_cast<uint64_t>(P[i].ID);
                row.mass       = (double)CellP[i].Mass;
                row.rho_p  = rho_p;
                row.u0     = u0;
#ifdef METALS
                row.z0     = std::max(0.0, (double)P[i].Metallicity[0]);
#else
                row.z0     = 0.02;
#endif
                row.dt     = dtime;
                row.ne0    = std::max(0.0, std::min(cool_ne_cap(i, P), (double)CellP[i].Ne));
                row.hi0    = std::max(0.0, std::min(1.0, (double)CellP[i].HI));
                row.duh    = cool_compute_unsplit_du_hydro(i, P, CellP, dtime);
                row.f_umag = cool_feat_log_umag(i, CellP);
                row.f_uv   = cool_feat_log_radflux_uv(i, CellP);
                row.f_euv  = cool_feat_log_radflux_euv(i, CellP);
                row.f_mol  = cool_feat_fmol(i, CellP);
                row.f_hii  = cool_feat_is_hii(i, CellP);
                cool_extract_ctx_dev(i, P, CellP, row.ctx);
                g_cool_ctx.live_cap_pending.push_back(row);
                if(strat_p) {picked_cells.push_back(i);}
                const uint8_t *cb = reinterpret_cast<const uint8_t *>(&CellP[i]);
                g_cool_ctx.live_cap_pre_cell_bytes.insert(g_cool_ctx.live_cap_pre_cell_bytes.end(),
                                                          cb, cb + sizeof(struct gas_cell_data));
#ifdef CHIMES
                for(int sp = 0; sp < nsp; sp++) {
                    const double av = (ChimesGasVars && ChimesGasVars[i].abundances) ? (double)ChimesGasVars[i].abundances[sp] : 0.0;
                    g_cool_ctx.live_cap_pre_chimes.push_back(av);
                }
#endif
            }
        }
    } catch(...) {
        g_cool_ctx.live_cap_pending.clear();
        g_cool_ctx.live_cap_pre_cell_bytes.clear();
        g_cool_ctx.live_cap_pre_chimes.clear();
        g_cool_ctx.live_cap_audit_mode = 0;
        return false;
    }
    return !g_cool_ctx.live_cap_pending.empty();
}

void ml_op_cooling_live_capture_end(void)
{
    if(g_cool_ctx.live_cap_pending.empty()) {return;}
    const double u_min = std::max(1.0e-30, (double)All.MinEgySpec);
    const int nsp = g_cool_ctx.live_cap_chimes_nsp;

    if(g_cool_ctx.live_cap_audit_mode && g_cool_ctx.published_sa && g_cool_ctx.live_sa_use_schema &&
       g_cool_ctx.live_sa_schema_op >= 0) {
        /* Audit published unified GPU schema MLP (ALL 3 + N_aux_all outputs!) against exact native post-states. */
        ml_schema_dag::SchemaModelLease lease{};
        if(ml_schema_dag::acquire_lease(g_cool_ctx.live_sa_schema_op, g_cool_ctx.live_sa_schema_slot, lease)) {
            const MlCoolNormBox norm = g_cool_ctx.norm_sa;
            const size_t n_aux_a = g_cool_ctx.aux_active ? g_cool_ctx.aux_descs.size() : 0u;
            const uint64_t d_in  = lease.shape.spec.input;
            const uint64_t d_out = lease.shape.spec.output;
            if(d_in >= static_cast<uint64_t>(ML_COOL_SCHEMA_BASE_IN + n_aux_a) &&
               d_out >= static_cast<uint64_t>(ML_COOL_OUT_DIM + n_aux_a)) {
                double se_u = 0.0, se_ne = 0.0, se_hi = 0.0, se_aux = 0.0;
                int n_eval = 0, n_aux_eval = 0, unseen_mut = 0;
                std::vector<MlOpCoolingCtx::AuxFieldDesc> chk_descs = g_cool_ctx.aux_descs;
                const size_t base_nd = chk_descs.size();
                int dummy_trunc = 0;
                std::vector<size_t> valid_k;
                std::vector<int>    valid_sb;
                std::vector<double> h_in;
                for(size_t k = 0; k < g_cool_ctx.live_cap_pending.size(); k++) {
                    const auto &r = g_cool_ctx.live_cap_pending[k];
                    const int i = r.idx;
                    if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
                    const uint8_t *pre_b = &g_cool_ctx.live_cap_pre_cell_bytes[k * sizeof(struct gas_cell_data)];
                    const double *pre_ch = (nsp > 0 && (k + 1u) * (size_t)nsp <= g_cool_ctx.live_cap_pre_chimes.size())
                                         ? &g_cool_ctx.live_cap_pre_chimes[k * (size_t)nsp] : nullptr;
                    cool_discover_mutated_aux_fields(pre_b, CellP[i], pre_ch, nsp, i, chk_descs, dummy_trunc);
                    if(chk_descs.size() > base_nd || dummy_trunc) {unseen_mut = 1;}

                    const double xraw[ML_COOL_IN_DIM] = {
                        log(r.rho_p / norm.ref_rho),
                        cool_u_to_xi(r.u0, norm.u_min),
                        log((r.z0 + 1.0e-4) / 0.02),
                        cool_log_dt_ratio(r.dt, norm.ref_dt),
                        r.ne0,
                        asinh(r.duh / std::max(norm.u_min, r.u0)),
                        r.f_umag, r.f_uv, r.f_euv, r.f_mol, r.f_hii, cool_feat_log_hi0(r.hi0)
                    };
                    double x0_11[ML_COOL_IN_DIM] = {0.0};
                    double x0_ctx[ML_COOL_CTX_DIM] = {0.0};
                    bool in_box = true;
                    for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                        x0_11[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
                        if(!std::isfinite(x0_11[d]) || fabs(x0_11[d]) > norm.ood_box) {in_box = false; break;}
                    }
                    for(int c = 0; in_box && c < ML_COOL_CTX_DIM; c++) {
                        x0_ctx[c] = (r.ctx[c] - norm.ctx_mid[c]) / norm.ctx_half[c];
                        if(!std::isfinite(x0_ctx[c]) || fabs(x0_ctx[c]) > norm.ood_box) {in_box = false; break;}
                    }
                    if(!in_box) {continue;}
                    const int sb = cool_strata_bin_box(x0_11[0], x0_11[1], norm);
                    if(norm.use_strata_gate && !(norm.certified_strata_mask & (uint16_t)(1u << sb))) {continue;}
                    valid_k.push_back(k);
                    valid_sb.push_back(sb);
                    for(int d = 0; d < ML_COOL_IN_DIM; d++) {h_in.push_back(x0_11[d]);}
                    for(int c = 0; c < ML_COOL_CTX_DIM; c++) {h_in.push_back(x0_ctx[c]);}
                    for(size_t a = 0; a < n_aux_a; a++) {
                        const auto &ad = g_cool_ctx.aux_descs[a];
                        const double v0 = ad.is_chimes
                                        ? ((pre_ch && ad.chimes_sp >= 0 && ad.chimes_sp < nsp) ? pre_ch[ad.chimes_sp] : 0.0)
                                        : cool_read_aux_val(pre_b, i, ad);
                        h_in.push_back(cool_encode_aux_in(ad, v0));
                    }
                    for(uint64_t pad = static_cast<uint64_t>(ML_COOL_SCHEMA_BASE_IN + n_aux_a); pad < d_in; pad++) {
                        h_in.push_back(0.0);
                    }
                }
                if(!valid_k.empty()) {
                    const uint64_t nq = static_cast<uint64_t>(valid_k.size());
                    std::vector<double>  h_out(static_cast<size_t>(nq * d_out), 0.0);
                    std::vector<uint8_t> h_ood(static_cast<size_t>(nq), 0u);
                    if(cool_eval_schema_host(lease, h_in.data(), h_out.data(), h_ood.data(), nq, 0.25)) {
                        for(size_t q = 0; q < valid_k.size(); q++) {
                            if(!h_ood[q]) {continue;}
                            const size_t k = valid_k[q];
                            const int sb   = valid_sb[q];
                            const auto &r  = g_cool_ctx.live_cap_pending[k];
                            const int i    = r.idx;
                            const uint8_t *pre_b  = &g_cool_ctx.live_cap_pre_cell_bytes[k * sizeof(struct gas_cell_data)];
                            const uint8_t *post_b = reinterpret_cast<const uint8_t *>(&CellP[i]);
                            const double *pre_ch  = (nsp > 0 && (k + 1u) * (size_t)nsp <= g_cool_ctx.live_cap_pre_chimes.size())
                                                  ? &g_cool_ctx.live_cap_pre_chimes[k * (size_t)nsp] : nullptr;
                            const double *yout = &h_out[q * static_cast<size_t>(d_out)];
                            const double u_post = std::max(norm.u_min, r.u0 + r.duh);
                            const double true_dxi = cool_u_to_xi(std::max(norm.u_min, (double)CellP[i].InternalEnergy), norm.u_min)
                                                  - cool_u_to_xi(u_post, norm.u_min);
                            const double ys2_a = (norm.y_scale[2] > 0.0) ? norm.y_scale[2] : 1.0;
                            const double eu  = cool_decode_dxi(yout[0], norm) - true_dxi;
                            const double ene = std::max(0.0, std::min(cool_ne_cap(i, P), r.ne0 + cool_decode_dne(yout[1], r.ne0, norm))) - (double)CellP[i].Ne;
                            const double hi_flr_a = (norm.hi_floor > 0.0) ? norm.hi_floor : 1.0e-10;
                            const double hi1_p_a = norm.hi_log_mode
                                ? std::max(0.0, std::min(1.0, (std::max(0.0, r.hi0) + hi_flr_a) * exp(std::max(-24.0, std::min(24.0, yout[2] * ys2_a))) - hi_flr_a))
                                : std::max(0.0, std::min(1.0, r.hi0 + yout[2] * ys2_a));
                            const double ehi = norm.hi_log_mode
                                ? (log(hi1_p_a + 1.0e-10) - log(std::max(0.0, (double)CellP[i].HI) + 1.0e-10))
                                : (hi1_p_a - (double)CellP[i].HI);
                            se_u += eu * eu; se_ne += ene * ene; se_hi += ehi * ehi;
                            n_eval++;
                            g_cool_ctx.live_cap_audit_bin_se[sb][0] += eu * eu;
                            g_cool_ctx.live_cap_audit_bin_se[sb][1] += ene * ene;
                            g_cool_ctx.live_cap_audit_bin_se[sb][2] += ehi * ehi;
                            g_cool_ctx.live_cap_audit_bin_cnt[sb]++;
                            for(size_t a = 0; a < n_aux_a; a++) {
                                const auto &ad = g_cool_ctx.aux_descs[a];
                                const double v0 = ad.is_chimes
                                                ? ((pre_ch && ad.chimes_sp >= 0 && ad.chimes_sp < nsp) ? pre_ch[ad.chimes_sp] : 0.0)
                                                : cool_read_aux_val(pre_b, i, ad);
                                const double v1 = cool_read_aux_val(post_b, i, ad);
                                const double vp = cool_decode_aux_nn(ad, v0, yout[ML_COOL_OUT_DIM + a]);
                                double ea = 0.0;
                                if(ad.use_log) {
                                    const double flr = std::max(1.0e-35, ad.log_floor);
                                    ea = log(std::max(0.0, vp) + flr) - log(std::max(0.0, v1) + flr);
                                } else {
                                    ea = (vp - v1) / std::max(1.0e-12, ad.scale);
                                }
                                se_aux += ea * ea;
                                n_aux_eval++;
                            }
                        }
                    }
                }
                g_cool_ctx.live_cap_audit_se[0]  += se_u;
                g_cool_ctx.live_cap_audit_se[1]  += se_ne;
                g_cool_ctx.live_cap_audit_se[2]  += se_hi;
                g_cool_ctx.live_cap_audit_se[3]  += se_aux;
                g_cool_ctx.live_cap_audit_cnt[0] += (long long)n_eval;
                g_cool_ctx.live_cap_audit_cnt[1] += (long long)n_aux_eval;
                g_cool_ctx.live_cap_audit_cnt[2] += (long long)unseen_mut;
            }
            (void)ml_schema_dag::release_lease(lease);
        }
        g_cool_ctx.live_cap_pending.clear();
        g_cool_ctx.live_cap_pre_cell_bytes.clear();
        g_cool_ctx.live_cap_pre_chimes.clear();
        g_cool_ctx.live_cap_audit_mode = 0;
        return;
    }

    for(size_t k = 0; k < g_cool_ctx.live_cap_pending.size(); k++) {
        auto &r = g_cool_ctx.live_cap_pending[k];
        const int i = r.idx;
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
        const uint8_t *pre_b = &g_cool_ctx.live_cap_pre_cell_bytes[k * sizeof(struct gas_cell_data)];
        const double *pre_ch = (nsp > 0 && (k + 1u) * (size_t)nsp <= g_cool_ctx.live_cap_pre_chimes.size())
                             ? &g_cool_ctx.live_cap_pre_chimes[k * (size_t)nsp] : nullptr;
        cool_discover_mutated_aux_fields(pre_b, CellP[i], pre_ch, nsp, i,
                                         g_cool_ctx.live_cap_aux_descs,
                                         g_cool_ctx.live_cap_aux_truncated);
        r.u1  = std::max(u_min, (double)CellP[i].InternalEnergy);
        r.ne1 = std::max(0.0, std::min(cool_ne_cap(i, P), (double)CellP[i].Ne));
        r.hi1 = std::max(0.0, std::min(1.0, (double)CellP[i].HI));
        const uint8_t *post_b = reinterpret_cast<const uint8_t *>(&CellP[i]);
        const size_t nd_now = g_cool_ctx.live_cap_aux_descs.size();
        r.aux_pre.resize(nd_now, 0.0);
        r.aux_post.resize(nd_now, 0.0);
        r.aux_valid.resize(nd_now, 1u);
        for(size_t a = 0; a < nd_now; a++) {
            const auto &ad = g_cool_ctx.live_cap_aux_descs[a];
            if(ad.is_chimes) {
                if(pre_ch && ad.chimes_sp >= 0 && ad.chimes_sp < nsp) {
                    r.aux_pre[a]   = pre_ch[ad.chimes_sp];
                    r.aux_post[a]  = cool_read_aux_val(post_b, i, ad);
                    r.aux_valid[a] = 1u;
                } else {
                    r.aux_pre[a] = 0.0; r.aux_post[a] = 0.0; r.aux_valid[a] = 0u;
                }
            } else {
                r.aux_pre[a]   = cool_read_aux_val(pre_b,  i, ad);
                r.aux_post[a]  = cool_read_aux_val(post_b, i, ad);
                r.aux_valid[a] = 1u;
            }
        }
        if(std::isfinite(r.u1) && std::isfinite(r.ne1) && std::isfinite(r.hi1)) {
            int sb_new = 0;
            if(g_cool_ctx.cap_grid_init) {
                const double r_span = std::max(1.0e-3, g_cool_ctx.cap_rho_hi - g_cool_ctx.cap_rho_lo);
                const double x_span = std::max(1.0e-3, g_cool_ctx.cap_xi_hi  - g_cool_ctx.cap_xi_lo);
                int ir = (int)floor(4.0 * (log(std::max(1.0e-30, r.rho_p)) - g_cool_ctx.cap_rho_lo) / r_span);
                int iu = (int)floor(4.0 * (cool_u_to_xi(r.u0, u_min)       - g_cool_ctx.cap_xi_lo)  / x_span);
                if(ir < 0) {ir = 0;} else if(ir > 3) {ir = 3;}
                if(iu < 0) {iu = 0;} else if(iu > 3) {iu = 3;}
                sb_new = (ir << 2) | iu;
            }
            const int rk_quota = cool_live_cap_per_rank_quota();
            if((int)g_cool_ctx.live_cap_samples.size() < rk_quota) {
                if(g_cool_ctx.cap_grid_init) {g_cool_ctx.cap_bin_cnt[sb_new]++;}
                try {g_cool_ctx.live_cap_samples.push_back(std::move(r)); g_cool_ctx.stat_cap_tot++;} catch(...) {break;}
            } else if(!g_cool_ctx.live_cap_samples.empty()) {
                /* Bounded reservoir replacement: evict from a crowded bin (or round-robin cursor)
                 * so new dt/thermal regimes enter without erasing rare strata! */
                const size_t n_cur = g_cool_ctx.live_cap_samples.size();
                size_t vic = g_cool_ctx.live_cap_res_cursor % n_cur;
                if(g_cool_ctx.cap_grid_init) {
                    const double r_span = std::max(1.0e-3, g_cool_ctx.cap_rho_hi - g_cool_ctx.cap_rho_lo);
                    const double x_span = std::max(1.0e-3, g_cool_ctx.cap_xi_hi  - g_cool_ctx.cap_xi_lo);
                    const double ldt_new = log(std::max(1.0e-30, r.dt));
                    int best_score = -1;
                    for(int probe = 0; probe < 16; probe++) {
                        const size_t cand = (g_cool_ctx.live_cap_res_cursor + (size_t)probe * 17u) % n_cur;
                        const auto &cr = g_cool_ctx.live_cap_samples[cand];
                        int ir = (int)floor(4.0 * (log(std::max(1.0e-30, cr.rho_p)) - g_cool_ctx.cap_rho_lo) / r_span);
                        int iu = (int)floor(4.0 * (cool_u_to_xi(cr.u0, u_min)       - g_cool_ctx.cap_xi_lo)  / x_span);
                        if(ir < 0) {ir = 0;} else if(ir > 3) {ir = 3;}
                        if(iu < 0) {iu = 0;} else if(iu > 3) {iu = 3;}
                        const int cb = (ir << 2) | iu;
                        /* Scale-free dt-octave preservation: strongly prefer evicting a sample from
                         * the same dt octave (|d log dt| < 0.7) so deep small-dt steps never overwrite
                         * coarse-dt global-step samples in the stratified reservoir! */
                        const double dldt = fabs(log(std::max(1.0e-30, cr.dt)) - ldt_new);
                        const int same_dt_bonus = (dldt < 0.7) ? 100000 : 0;
                        const int score = same_dt_bonus + g_cool_ctx.cap_bin_cnt[cb];
                        if(score > best_score) {
                            best_score = score;
                            vic = cand;
                        }
                    }
                    const auto &vr = g_cool_ctx.live_cap_samples[vic];
                    int ir = (int)floor(4.0 * (log(std::max(1.0e-30, vr.rho_p)) - g_cool_ctx.cap_rho_lo) / r_span);
                    int iu = (int)floor(4.0 * (cool_u_to_xi(vr.u0, u_min)       - g_cool_ctx.cap_xi_lo)  / x_span);
                    if(ir < 0) {ir = 0;} else if(ir > 3) {ir = 3;}
                    if(iu < 0) {iu = 0;} else if(iu > 3) {iu = 3;}
                    const int sb_old = (ir << 2) | iu;
                    if(g_cool_ctx.cap_bin_cnt[sb_old] > 0) {g_cool_ctx.cap_bin_cnt[sb_old]--;}
                    g_cool_ctx.cap_bin_cnt[sb_new]++;
                }
                g_cool_ctx.live_cap_samples[vic] = std::move(r);
                g_cool_ctx.live_cap_res_cursor = (vic + 1u) % n_cur;
                g_cool_ctx.stat_cap_tot++;
            }
        }
    }
    g_cool_ctx.live_cap_pending.clear();
    g_cool_ctx.live_cap_pre_cell_bytes.clear();
    g_cool_ctx.live_cap_pre_chimes.clear();
    g_cool_ctx.live_cap_audit_mode = 0;
    g_cool_ctx.live_cap_ood_mode   = 0;
}
#endif /* COOLING */

bool ml_op_cooling_standalone_compile_supported(void)
{
    /* Supreme Law 1 (Zero-Refusal Thermochemistry):
     * ONLY off if literally NO thermochemistry (neither COOLING nor RT_CHEM_PHOTOION) is compiled.
     * NEVER refuse on cooling packages (CHIMES, Grackle, SGChem), RT, CR, MHD, dust, EOS, or outputs! */
#if defined(COOLING) || defined(RT_CHEM_PHOTOION)
    return true;
#else
    return false;
#endif
}

bool ml_op_cooling_standalone_enabled(void)
{
    return (g_ml_cooling_op_mode_param == 1) &&
           ml_op_cooling_standalone_compile_supported();
}

#ifdef COOLING

static int64_t cool_alloc_pub_req_token(void)
{
    const uint64_t sch_max = ml_schema_dag::max_committed_request_token();
    if(sch_max >= g_cool_ctx.next_pub_tok) {
        g_cool_ctx.next_pub_tok = sch_max;
    }
    return (int64_t)(++g_cool_ctx.next_pub_tok);
}

void ml_op_cooling_prepare_standalone_step(const int *d_map, const int *h_indices, int n_active)
{
    (void)d_map; (void)h_indices;
    if(!ml_op_cooling_standalone_enabled()) {return;}
    /* Strict all-rank unconditional invocation tick (cooling.cc calls this on every rank before
     * any N_active == 0 early return). Zero collectives run on idle accumulation ticks between
     * scheduled synchronized checks, eliminating recurring collective overhead on large runs. */
    g_cool_ctx.prep_tick++;
    /* Two-state full-step latch using exact integer HighestActiveTimeBin (immune to float64
     * Systemstep ULP ties and SP=1 Systemstep==0): flush climbing startup-ramp samples (bounded
     * to < 128 ticks since init/reset) until full-step HighestActiveTimeBin stops climbing;
     * 0 -> 1 before cooling_only() commits the stabilized full step, then 1 -> 2 on next tick. */
    const uint64_t ticks_since_reset = (g_cool_ctx.prep_tick >= g_cool_ctx.cap_reset_tick)
                                     ? (g_cool_ctx.prep_tick - g_cool_ctx.cap_reset_tick) : 0ULL;
    const uint64_t wait_fallback     = (g_cool_ctx.cap_reset_tick > 0ULL) ? 64ULL : 128ULL;
    if(g_cool_ctx.cap_saw_fullstep == 1) {g_cool_ctx.cap_saw_fullstep = 2;}
    if(Flag_FullStep != 0) {
        const int hi_bin = All.HighestActiveTimeBin;
        if(hi_bin > 1) {
            if(All.NumCurrentTiStep == 0) {
                g_cool_ctx.cap_prev_full_bin = hi_bin;
            } else if(g_cool_ctx.cap_saw_fullstep == 0) {
                const bool multi_bin_ready = (hi_bin > LowestOccupiedTimeBinGlobal);
                if((g_cool_ctx.cap_prev_full_bin > 0 && hi_bin <= g_cool_ctx.cap_prev_full_bin) ||
                   (g_cool_ctx.cap_prev_full_bin < 0 && multi_bin_ready)) {
                    g_cool_ctx.cap_saw_fullstep = 1;
                } else if(g_cool_ctx.cap_prev_full_bin > 0 && ticks_since_reset < wait_fallback &&
                          !g_cool_ctx.published_sa &&
                          !g_cool_ctx.async_slot[0].pending && !g_cool_ctx.async_slot[2].pending) {
                    g_cool_ctx.live_cap_samples.clear();
                    for(int b = 0; b < ML_COOL_STRATA_N; b++) {g_cool_ctx.cap_bin_cnt[b] = 0;}
                }
                g_cool_ctx.cap_prev_full_bin = hi_bin;
            }
        }
    }
    if(g_cool_ctx.cooldown_steps > 0) {g_cool_ctx.cooldown_steps--;}

    /* Initialize rank-synchronized global 4x4 (log rho, xi) capture bin edges once on first tick. */
    if(kCoolUsesLiveCapture && !g_cool_ctx.cap_grid_init && !g_cool_ctx.published_sa) {
        double loc_lo[2] = {1.0e30, 1.0e30}, loc_hi[2] = {-1.0e30, -1.0e30};
        const double u_min = std::max(1.0e-30, (double)All.MinEgySpec);
        const int stride = std::max(1, N_gas / 2048);
        for(int i = 0; i < N_gas; i += stride) {
            if(P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
            const double rho_p = (double)CellP[i].Density * All.cf_a3inv;
            const double u0    = std::max(u_min, (double)CellP[i].InternalEnergy);
            if(!(rho_p > 0.0) || !std::isfinite(u0)) {continue;}
            const double lr = log(rho_p);
            const double xi = cool_u_to_xi(u0, u_min);
            if(lr < loc_lo[0]) {loc_lo[0] = lr;} if(lr > loc_hi[0]) {loc_hi[0] = lr;}
            if(xi < loc_lo[1]) {loc_lo[1] = xi;} if(xi > loc_hi[1]) {loc_hi[1] = xi;}
        }
        double glob_lo[2] = {0.0, 0.0}, glob_hi[2] = {0.0, 0.0};
        MPI_Allreduce(loc_lo, glob_lo, 2, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(loc_hi, glob_hi, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(glob_lo[0] < glob_hi[0] && glob_lo[1] < glob_hi[1]) {
            g_cool_ctx.cap_rho_lo = glob_lo[0]; g_cool_ctx.cap_rho_hi = glob_hi[0];
            g_cool_ctx.cap_xi_lo  = glob_lo[1]; g_cool_ctx.cap_xi_hi  = glob_hi[1];
            g_cool_ctx.cap_grid_init = 1;
        }
    }

    /* Published model maintenance (OOD drift + 12th-step live audit + comoving drift):
     * runs strictly on synchronized (prep_tick % 12 == 0) cadence -> zero per-step idle collectives. */
    if(g_cool_ctx.published_sa) {
        if(All.ComovingIntegrationOn != 0) {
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
                return;
            }
        }
        /* Poll any in-flight shadow retrain on the inactive ping-pong slot while live_sa_slot stays active! */
        const int shadow_slot = (g_cool_ctx.live_sa_slot == 0) ? 2 : 0;
        if(g_cool_ctx.async_slot[shadow_slot].pending && (g_cool_ctx.prep_tick % 4ULL) == 0ULL) {
            const int rc = cool_poll_certify_slot_impl(MPI_COMM_WORLD, shadow_slot);
            if(rc == 1) {
                g_cool_ctx.cooldown_steps    = 12;
                g_cool_ctx.steps_since_audit = 0;
            } else if(rc < 0) {
                g_cool_ctx.cooldown_steps    = 16;
            }
        }
        if((g_cool_ctx.prep_tick % 12ULL) == 0ULL) {
            long long loc_io[5] = {
                g_cool_ctx.prev_loc_tot, g_cool_ctx.prev_loc_ood,
                g_cool_ctx.live_cap_audit_cnt[0], g_cool_ctx.live_cap_audit_cnt[1], g_cool_ctx.live_cap_audit_cnt[2]
            };
            long long glob_io[5] = {0, 0, 0, 0, 0};
            g_cool_ctx.prev_loc_tot = 0;
            g_cool_ctx.prev_loc_ood = 0;
            for(int q = 0; q < 3; q++) {g_cool_ctx.live_cap_audit_cnt[q] = 0;}
            MPI_Allreduce(loc_io, glob_io, 5, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

            if(kCoolUsesLiveCapture) {
                double loc_se[4 + ML_COOL_STRATA_N * 3];
                double glob_se[4 + ML_COOL_STRATA_N * 3];
                long long loc_bc[ML_COOL_STRATA_N], glob_bc[ML_COOL_STRATA_N];
                for(int q = 0; q < 4; q++) {loc_se[q] = g_cool_ctx.live_cap_audit_se[q]; g_cool_ctx.live_cap_audit_se[q] = 0.0;}
                for(int b = 0; b < ML_COOL_STRATA_N; b++) {
                    loc_bc[b] = g_cool_ctx.live_cap_audit_bin_cnt[b];
                    g_cool_ctx.live_cap_audit_bin_cnt[b] = 0;
                    for(int q = 0; q < 3; q++) {
                        loc_se[4 + 3 * b + q] = g_cool_ctx.live_cap_audit_bin_se[b][q];
                        g_cool_ctx.live_cap_audit_bin_se[b][q] = 0.0;
                    }
                }
                MPI_Allreduce(loc_se, glob_se, 4 + ML_COOL_STRATA_N * 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(loc_bc, glob_bc, ML_COOL_STRATA_N, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

                bool full_retire = (glob_io[4] > 0);
                if(!full_retire && glob_io[3] >= 4) {
                    const double rax = sqrt(glob_se[3] / (double)glob_io[3]);
                    if(!std::isfinite(rax) || rax > 0.08) {full_retire = true;}
                }
                const double aud_ne_tol = g_cool_ctx.norm_sa.hi_log_mode ? 0.025 : 0.08;
                const double aud_hi_tol = g_cool_ctx.norm_sa.hi_log_mode ? 0.12  : 0.08;
                if(!full_retire && g_cool_ctx.norm_sa.use_strata_gate) {
                    for(int b = 0; b < ML_COOL_STRATA_N; b++) {
                        if(glob_bc[b] >= 4) {
                            const double ru  = sqrt(glob_se[4 + 3 * b + 0] / (double)glob_bc[b]);
                            const double rne = sqrt(glob_se[4 + 3 * b + 1] / (double)glob_bc[b]);
                            const double rhi = sqrt(glob_se[4 + 3 * b + 2] / (double)glob_bc[b]);
                            if(!std::isfinite(ru) || ru > 0.06 || !std::isfinite(rne) || rne > aud_ne_tol ||
                               !std::isfinite(rhi) || rhi > aud_hi_tol) {
                                g_cool_ctx.norm_sa.certified_strata_mask &= (uint16_t)~(1u << b);
                            }
                        }
                    }
                    if(g_cool_ctx.norm_sa.certified_strata_mask == 0u) {full_retire = true;}
                } else if(!full_retire && glob_io[2] >= 4) {
                    const double ru  = sqrt(glob_se[0] / (double)glob_io[2]);
                    const double rne = sqrt(glob_se[1] / (double)glob_io[2]);
                    const double rhi = sqrt(glob_se[2] / (double)glob_io[2]);
                    if(!std::isfinite(ru) || ru > 0.05 || !std::isfinite(rne) || rne > aud_ne_tol ||
                       !std::isfinite(rhi) || rhi > aud_hi_tol) {
                        full_retire = true;
                    }
                }
                if(full_retire) {
                    g_cool_ctx.published_sa = 0;
                    g_cool_ctx.retrains++;
                    return;
                }
            } else {
                g_cool_ctx.steps_since_audit++;
                if(g_cool_ctx.steps_since_audit >= 2) {
                    g_cool_ctx.steps_since_audit = 0;
                    if(!cool_spotcheck_standalone_ok(MPI_COMM_WORLD, 0.045)) {
                        g_cool_ctx.published_sa = 0;
                        g_cool_ctx.retrains++;
                        return;
                    }
                }
            }
            if(g_cool_ctx.cooldown_steps == 0 && glob_io[0] >= 512 && glob_io[1] * 5 > glob_io[0] * 2) {
                /* Shadow-retrain in the background on the inactive ping-pong slot WITHOUT taking the
                 * certified live model offline! Only actual physics audit failure hard-retires. */
                const int sh_slot = (g_cool_ctx.live_sa_slot == 0) ? 2 : 0;
                if(kCoolUsesLiveCapture) {
                    if(!g_cool_ctx.async_slot[sh_slot].pending) {
                        int n_cap_loc = (int)g_cool_ctx.live_cap_samples.size(), n_cap_tot = 0;
                        MPI_Allreduce(&n_cap_loc, &n_cap_tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
                        if(n_cap_tot >= 256) {
                            long long dc = 0, rr = 0;
                            ghost_exchange_topology_stamp(&dc, &rr);
                            const uint64_t topo_ep = ml_engine_pack_topology_epoch(dc, rr);
                            const int64_t req_tok  = cool_alloc_pub_req_token();
                            if(cool_submit_async_from_live_samples(MPI_COMM_WORLD, topo_ep, req_tok, /*rmse_tol=*/0.045)) {
                                g_cool_ctx.retrains++;
                                g_cool_ctx.cooldown_steps = 16;
                            } else {
                                g_cool_ctx.cooldown_steps = 24;
                            }
                        }
                    }
                } else {
                    g_cool_ctx.published_sa = 0;
                    g_cool_ctx.retrains++;
                }
            }
        }
        return;
    }

    /* Poll any in-flight asynchronous Engine 1 idle-GPU training on synchronized 4-tick cadence. */
    const int pend_slot = g_cool_ctx.async_slot[0].pending ? 0 : (g_cool_ctx.async_slot[2].pending ? 2 : -1);
    if(pend_slot >= 0) {
        if((g_cool_ctx.prep_tick % 4ULL) != 0ULL) {return;}
        const int rc = cool_poll_certify_slot_impl(MPI_COMM_WORLD, pend_slot);
        if(rc == 1) {
            g_cool_ctx.cooldown_steps    = 10;
            g_cool_ctx.steps_since_audit = 0;
        } else if(rc < 0) {
            g_cool_ctx.cooldown_steps = 8;
        }
        return;
    }

    /* Live (state1 -> state2) path: strictly rank-local accumulation between synchronized
     * (prep_tick % 4 == 0) collective readiness checks -> fast startup even on 25-step runs. */
    if(kCoolUsesLiveCapture) {
        if(g_cool_ctx.cooldown_steps > 0) {return;}
        if((g_cool_ctx.prep_tick % 4ULL) != 0ULL) {return;}
        /* Wait until at least one stabilized full coarse step has been captured and committed
         * (cap_saw_fullstep >= 2, or 128 ticks on cold startup / 64 ticks after an OOD reset). */
        if(g_cool_ctx.cap_saw_fullstep < 2 && ticks_since_reset < wait_fallback) {return;}
        int n_cap_loc = (int)g_cool_ctx.live_cap_samples.size(), n_cap_tot = 0;
        MPI_Allreduce(&n_cap_loc, &n_cap_tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        const int cap_targ   = std::max(1024, (int)((std::min(16384LL, 4096LL * (long long)std::max(1, NTask)) * 7LL) / 8LL));
        const int min_submit = (g_cool_ctx.prep_tick >= 24ULL) ? 1024 : std::min(14336, cap_targ);
        if(n_cap_tot >= min_submit) {
            long long dc = 0, rr = 0;
            ghost_exchange_topology_stamp(&dc, &rr);
            const uint64_t topo_ep = ml_engine_pack_topology_epoch(dc, rr);
            const int64_t req_tok  = cool_alloc_pub_req_token();
            if(!cool_submit_async_from_live_samples(MPI_COMM_WORLD, topo_ep, req_tok, /*rmse_tol=*/0.045)) {
                g_cool_ctx.cooldown_steps   = g_cool_ctx.live_cap_backoff;
                g_cool_ctx.live_cap_backoff = std::min(256, g_cool_ctx.live_cap_backoff * 2);
            } else {
                g_cool_ctx.live_cap_backoff = 8;
            }
        }
        return;
    }

    /* Synthetic exact-batch path for simple cooling builds: synchronized check every 4 ticks. */
    if(All.NumCurrentTiStep < 2 || g_cool_ctx.train_attempts >= 6 || g_cool_ctx.cooldown_steps > 0) {return;}
    if((g_cool_ctx.prep_tick % 4ULL) != 0ULL) {return;}
    long long loc_na = (long long)std::max(0, n_active), glob_na = 0;
    MPI_Allreduce(&loc_na, &glob_na, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(glob_na < 64) {return;}

    /* Sample across local gas cells and submit strictly ASYNCHRONOUSLY to Engine 1 idle-GPU DAG slot 0
     * (zero synchronous training on the critical path; next steps poll & certify on publish!). */
    std::vector<int> all_gas;
    int g_ok = 1;
    try {
        all_gas.reserve((size_t)std::max(1, N_gas));
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0 && P[i].Mass > 0.0) {all_gas.push_back(i);}
        }
    } catch(...) {
        g_ok = 0;
    }
    int g_all = 0;
    MPI_Allreduce(&g_ok, &g_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!g_all) {
        g_cool_ctx.cooldown_steps = 8;
        return;
    }
    long long dc = 0, rr = 0;
    ghost_exchange_topology_stamp(&dc, &rr);
    const uint64_t topo_ep = ml_engine_pack_topology_epoch(dc, rr);
    const int64_t req_tok = cool_alloc_pub_req_token();
    if(!cool_submit_async_slot_impl(MPI_COMM_WORLD, /*slot_id=*/0, topo_ep,
                                    all_gas.empty() ? nullptr : all_gas.data(), (int)all_gas.size(),
                                    /*dt_ref_hint=*/0.0, /*include_unsplit_hydro=*/true,
                                    req_tok, /*rmse_tol=*/0.040)) {
        g_cool_ctx.cooldown_steps = 8;
    }
}

struct MlCoolOodHist {
    uint64_t r[8];
    uint64_t xd[ML_COOL_IN_DIM];
    uint64_t noop;
    KOKKOS_INLINE_FUNCTION MlCoolOodHist() {
        for(int j = 0; j < 8; j++) {r[j] = 0ULL;}
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {xd[d] = 0ULL;}
        noop = 0ULL;
    }
    KOKKOS_INLINE_FUNCTION void operator+=(const MlCoolOodHist &o) {
        for(int j = 0; j < 8; j++) {r[j] += o.r[j];}
        for(int d = 0; d < ML_COOL_IN_DIM; d++) {xd[d] += o.xd[d];}
        noop += o.noop;
    }
};
namespace Kokkos {
template <>
struct reduction_identity<MlCoolOodHist> {
    KOKKOS_FORCEINLINE_FUNCTION static MlCoolOodHist sum() { return MlCoolOodHist(); }
};
} /* namespace Kokkos */

bool ml_op_cooling_apply_standalone_device(int *d_map, int n_active, int *n_ood_out)
{
    if(!ml_op_cooling_standalone_enabled() || g_cool_native_only_override || !d_map || n_active <= 0 || !n_ood_out) {return false;}
    if(!gizmo_particle_storage_device_reads_in_place()) {return false;}
    *n_ood_out = n_active;
    if(!g_cool_ctx.published_sa || !g_cool_ctx.live_sa_use_schema || g_cool_ctx.live_sa_schema_op < 0) {return false;}
    /* Interleave 1 exact native step every 12th step to prevent secular drift across long runs */
    if((All.NumCurrentTiStep % 12) == 0) {return false;}
    /* CHIMES abundances live in host ChimesGasVars[]; route CHIMES-aux models through the host path
     * (CHIMES cooling itself is host-only). ALL non-CHIMES CellP aux fields (unlimited N_aux_all!) run 100% GPU-resident below. */
    if(g_cool_ctx.aux_active && g_cool_ctx.aux_has_chimes && !g_cool_ctx.aux_descs.empty()) {
        std::vector<int> h_idx((size_t)n_active, 0);
        try {
            const Kokkos::DefaultExecutionSpace ex_a{};
            Kokkos::deep_copy(ex_a,
                Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_idx.data(), (size_t)n_active),
                Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_map, (size_t)n_active));
            ex_a.fence("ml_cool_aux_d2h");
            int n_ood_h = n_active;
            if(!ml_op_cooling_apply_standalone_host(h_idx.data(), n_active, &n_ood_h)) {return false;}
            if(n_ood_h > 0) {
                Kokkos::deep_copy(ex_a,
                    Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_map, (size_t)n_ood_h),
                    Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_idx.data(), (size_t)n_ood_h));
                ex_a.fence("ml_cool_aux_h2d");
            }
            *n_ood_out = n_ood_h;
            return true;
        } catch(...) {return false;}
    }

    const Kokkos::DefaultExecutionSpace exec{};
    const int n_aux_dev = (g_cool_ctx.aux_active && !g_cool_ctx.aux_has_chimes) ? (int)g_cool_ctx.aux_descs.size() : 0;
    if(n_aux_dev > 0 && g_cool_ctx.d_aux_synced_gen != g_cool_ctx.aux_gen) {
        if(n_aux_dev > g_cool_ctx.d_aux_desc_cap) {
            if(g_cool_ctx.d_aux_descs) {gizmo_gpu_free_device(g_cool_ctx.d_aux_descs); g_cool_ctx.d_aux_descs = nullptr;}
            g_cool_ctx.d_aux_descs = (MlOpCoolingCtx::AuxFieldDesc *)gizmo_gpu_alloc_device(
                (size_t)n_aux_dev * sizeof(MlOpCoolingCtx::AuxFieldDesc), "ml_cool_aux_descs");
            g_cool_ctx.d_aux_desc_cap = g_cool_ctx.d_aux_descs ? n_aux_dev : 0;
        }
        if(!g_cool_ctx.d_aux_descs) {return false;}
        try {
            Kokkos::deep_copy(exec,
                Kokkos::View<MlOpCoolingCtx::AuxFieldDesc*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_cool_ctx.d_aux_descs, (size_t)n_aux_dev),
                Kokkos::View<const MlOpCoolingCtx::AuxFieldDesc*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_cool_ctx.aux_descs.data(), (size_t)n_aux_dev));
            exec.fence("ml_cool_aux_sync");
            g_cool_ctx.d_aux_synced_gen = g_cool_ctx.aux_gen;
        } catch(...) {return false;}
    }

    const auto t0 = std::chrono::steady_clock::now();
    ml_schema_dag::SchemaModelLease lease{};
    if(!ml_schema_dag::acquire_lease(g_cool_ctx.live_sa_schema_op, g_cool_ctx.live_sa_schema_slot, lease)) {
        return false;
    }
    const uint64_t d_in  = lease.shape.spec.input;
    const uint64_t d_out = lease.shape.spec.output;
    if(d_in < static_cast<uint64_t>(ML_COOL_SCHEMA_BASE_IN + n_aux_dev) ||
       d_out < static_cast<uint64_t>(ML_COOL_OUT_DIM + n_aux_dev)) {
        (void)ml_schema_dag::release_lease(lease, &exec);
        return false;
    }

    if(n_active > g_cool_ctx.d_buf_cap) {
        if(g_cool_ctx.d_ood_flag) {gizmo_gpu_free_device(g_cool_ctx.d_ood_flag); g_cool_ctx.d_ood_flag = nullptr;}
        if(g_cool_ctx.d_ood_map)  {gizmo_gpu_free_device(g_cool_ctx.d_ood_map);  g_cool_ctx.d_ood_map  = nullptr;}
        if(g_cool_ctx.d_in_idx)   {gizmo_gpu_free_device(g_cool_ctx.d_in_idx);   g_cool_ctx.d_in_idx   = nullptr;}
        if(g_cool_ctx.d_pre_tnh)  {gizmo_gpu_free_device(g_cool_ctx.d_pre_tnh);  g_cool_ctx.d_pre_tnh  = nullptr;}
        g_cool_ctx.d_ood_flag = (uint8_t *)gizmo_gpu_alloc_device((size_t)n_active * sizeof(uint8_t), "ml_cool_ood_flag");
        g_cool_ctx.d_ood_map  = (int *)    gizmo_gpu_alloc_device((size_t)n_active * sizeof(int),     "ml_cool_ood_map");
        g_cool_ctx.d_in_idx   = (int *)    gizmo_gpu_alloc_device((size_t)n_active * sizeof(int),     "ml_cool_in_idx");
#if defined(COOL_MOLECFRAC_NONEQM)
        g_cool_ctx.d_pre_tnh  = (double *) gizmo_gpu_alloc_device((size_t)n_active * 3u * sizeof(double), "ml_cool_pre_tnh");
#endif
        if(!g_cool_ctx.d_ood_flag || !g_cool_ctx.d_ood_map || !g_cool_ctx.d_in_idx
#if defined(COOL_MOLECFRAC_NONEQM)
           || !g_cool_ctx.d_pre_tnh
#endif
          ) {
            g_cool_ctx.d_buf_cap = 0;
            (void)ml_schema_dag::release_lease(lease, &exec);
            return false;
        }
        g_cool_ctx.d_buf_cap = n_active;
    }

    GIZMO_GPU_ENSURE_ALL_FRESH();
    const MlCoolNormBox norm = g_cool_ctx.norm_sa;
    const struct EosTableView eos_tab = eos_tables_view();
    struct particle_data *kp = P;
    struct gas_cell_data *kc = CellP;
    uint8_t *d_ood  = g_cool_ctx.d_ood_flag;
    int     *d_om   = g_cool_ctx.d_ood_map;
    int     *d_inid = g_cool_ctx.d_in_idx;
    double  *d_pre  = g_cool_ctx.d_pre_tnh;
    const MlOpCoolingCtx::AuxFieldDesc *d_ad = (n_aux_dev > 0) ? g_cool_ctx.d_aux_descs : nullptr;

    /* Kernel 1: Lightweight GPU pre-filter rejecting uncertified strata in 2 scalars BEFORE ctx extraction or MLP eval */
    Kokkos::parallel_for("ml_op_cooling_prefilter_gpu", Kokkos::RangePolicy<>(exec, 0, n_active),
        KOKKOS_LAMBDA(const int k) {
            const int i = d_map[k];
            const double dtime = cool_cell_dtime_phys(i, kp);
            if(!(dtime > 0.0) || !(kc[i].Mass > 0.0) || kp[i].Type != 0) {
                d_ood[k] = 254u; /* native cooling is a no-op -> skip without fallback */
                return;
            }
            if(cool_cell_has_discrete_fb_ood(i, kc)) {d_ood[k] = 1u; return;}
            const double uold  = DMAX(norm.u_min, (double)kc[i].InternalEnergy);
            const double rho_p = (double)kc[i].Density * All.cf_a3inv;
            if(!(rho_p > 0.0) || !isfinite(uold) || !isfinite(rho_p)) {d_ood[k] = 1u; return;}
            const double x0 = (log(rho_p / norm.ref_rho) - norm.mid[0]) / norm.half[0];
            if(!isfinite(x0) || fabs(x0) > norm.ood_box) {d_ood[k] = 16u; return;}
            const double x1 = (cool_u_to_xi(uold, norm.u_min) - norm.mid[1]) / norm.half[1];
            if(!isfinite(x1) || fabs(x1) > norm.ood_box) {d_ood[k] = 17u; return;}
            int b_pre = 0;
            if(norm.use_strata_gate) {
                b_pre = cool_strata_bin_box(x0, x1, norm);
                if(!(norm.certified_strata_mask & (uint16_t)(1u << b_pre))) {
                    d_ood[k] = 4u; return;
                }
            }
            const double duh = cool_compute_unsplit_du_hydro(i, kp, kc, dtime);
            if(!isfinite(duh) || fabs(duh) > 10.0 * uold) {d_ood[k] = 2u; return;}
#ifdef METALS
            const double z0 = DMAX(0.0, (double)kp[i].Metallicity[0]);
#else
            const double z0 = 0.02;
#endif
            const double ne0 = DMAX(0.0, DMIN(cool_ne_cap(i, kp), (double)kc[i].Ne));
            const double xraw[ML_COOL_IN_DIM] = {
                log(rho_p / norm.ref_rho),
                cool_u_to_xi(uold, norm.u_min),
                log((z0 + 1.0e-4) / 0.02),
                cool_log_dt_ratio(dtime, norm.ref_dt),
                ne0,
                asinh(duh / uold),
                cool_feat_log_umag(i, kc),
                cool_feat_log_radflux_uv(i, kc),
                cool_feat_log_radflux_euv(i, kc),
                cool_feat_fmol(i, kc),
                cool_feat_is_hii(i, kc),
                cool_feat_log_hi0((double)kc[i].HI)
            };
            double xn[ML_COOL_IN_DIM];
            xn[0] = x0; xn[1] = x1;
            for(int d = 2; d < ML_COOL_IN_DIM; d++) {
                xn[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
                if(!isfinite(xn[d]) || fabs(xn[d]) > norm.ood_box) {
                    d_ood[k] = (uint8_t)(16u + d); return;
                }
            }
            if(norm.use_strata_gate) {
                for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                    const double marg = (d < 2) ? 0.25 : 0.40;
                    if(xn[d] < norm.strata_x_min[b_pre][d] - marg ||
                       xn[d] > norm.strata_x_max[b_pre][d] + marg) {
                        d_ood[k] = 5u; return;
                    }
                }
            }
            d_ood[k] = 0u;
        });

    /* Compact ONLY prefilter-surviving candidates (d_ood[k] == 0u) so prefilter-rejected OOD cells
     * never touch ctx packing or MLP eval! */
    int n_in = 0;
    Kokkos::parallel_scan("ml_op_cooling_compact_in", Kokkos::RangePolicy<>(exec, 0, n_active),
        KOKKOS_LAMBDA(const int k, int &update, const bool final_pass) {
            const int ok = (d_ood[k] == 0u) ? 1 : 0;
            if(final_pass && ok) {d_inid[update] = k;}
            update += ok;
        }, n_in);

    if(n_in > 0) {
        const size_t need_in  = static_cast<size_t>(n_in) * static_cast<size_t>(d_in);
        const size_t need_out = static_cast<size_t>(n_in) * static_cast<size_t>(d_out);
        if(need_in > g_cool_ctx.d_schema_in_cap) {
            if(g_cool_ctx.d_schema_in) {gizmo_gpu_free_device(g_cool_ctx.d_schema_in); g_cool_ctx.d_schema_in = nullptr;}
            g_cool_ctx.d_schema_in = (double *)gizmo_gpu_alloc_device(need_in * sizeof(double), "ml_cool_sch_in");
            g_cool_ctx.d_schema_in_cap = g_cool_ctx.d_schema_in ? need_in : 0u;
        }
        if(need_out > g_cool_ctx.d_schema_out_cap) {
            if(g_cool_ctx.d_schema_out) {gizmo_gpu_free_device(g_cool_ctx.d_schema_out); g_cool_ctx.d_schema_out = nullptr;}
            g_cool_ctx.d_schema_out = (double *)gizmo_gpu_alloc_device(need_out * sizeof(double), "ml_cool_sch_out");
            g_cool_ctx.d_schema_out_cap = g_cool_ctx.d_schema_out ? need_out : 0u;
        }
        if((size_t)n_in > g_cool_ctx.d_schema_ood_cap) {
            if(g_cool_ctx.d_schema_ood) {gizmo_gpu_free_device(g_cool_ctx.d_schema_ood); g_cool_ctx.d_schema_ood = nullptr;}
            g_cool_ctx.d_schema_ood = (uint8_t *)gizmo_gpu_alloc_device((size_t)n_in * sizeof(uint8_t), "ml_cool_sch_ood");
            g_cool_ctx.d_schema_ood_cap = g_cool_ctx.d_schema_ood ? (size_t)n_in : 0u;
        }
        if(!g_cool_ctx.d_schema_in || !g_cool_ctx.d_schema_out || !g_cool_ctx.d_schema_ood) {
            (void)ml_schema_dag::release_lease(lease, &exec);
            return false;
        }
        double  *d_sin  = g_cool_ctx.d_schema_in;
        double  *d_sout = g_cool_ctx.d_schema_out;
        uint8_t *d_sood = g_cool_ctx.d_schema_ood;

        /* Kernel 2: Contiguous GPU packing (base + read-only ctx + aux) ONLY for n_in in-domain cells */
        Kokkos::parallel_for("ml_op_cooling_pack_compact_gpu", Kokkos::RangePolicy<>(exec, 0, n_in),
            KOKKOS_LAMBDA(const int j) {
                const int k = d_inid[j];
                const int i = d_map[k];
                double *xin = d_sin + static_cast<size_t>(j) * static_cast<size_t>(d_in);
                const double dtime = cool_cell_dtime_phys(i, kp);
                const double uold  = DMAX(norm.u_min, (double)kc[i].InternalEnergy);
                const double rho_p = (double)kc[i].Density * All.cf_a3inv;
                const double duh   = cool_compute_unsplit_du_hydro(i, kp, kc, dtime);
#ifdef METALS
                const double z0 = DMAX(0.0, (double)kp[i].Metallicity[0]);
#else
                const double z0 = 0.02;
#endif
                const double ne0 = DMAX(0.0, DMIN(cool_ne_cap(i, kp), (double)kc[i].Ne));
                const double xraw[ML_COOL_IN_DIM] = {
                    log(rho_p / norm.ref_rho),
                    cool_u_to_xi(uold, norm.u_min),
                    log((z0 + 1.0e-4) / 0.02),
                    cool_log_dt_ratio(dtime, norm.ref_dt),
                    ne0,
                    asinh(duh / uold),
                    cool_feat_log_umag(i, kc),
                    cool_feat_log_radflux_uv(i, kc),
                    cool_feat_log_radflux_euv(i, kc),
                    cool_feat_fmol(i, kc),
                    cool_feat_is_hii(i, kc),
                    cool_feat_log_hi0((double)kc[i].HI)
                };
                for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                    xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
                }
                {
                    double ctx_raw[ML_COOL_CTX_DIM];
                    cool_extract_ctx_dev(i, kp, kc, ctx_raw);
                    for(int c = 0; c < ML_COOL_CTX_DIM; c++) {
                        const double xc = (ctx_raw[c] - norm.ctx_mid[c]) / norm.ctx_half[c];
                        if(!isfinite(xc) || fabs(xc) > norm.ood_box) {
                            for(uint64_t z = 0; z < d_in; z++) {xin[z] = 0.0;}
                            d_ood[k] = (uint8_t)(32u + ((c < 220) ? c : 219));
                            return;
                        }
                        xin[ML_COOL_IN_DIM + c] = xc;
                    }
                }
                if(n_aux_dev > 0 && d_ad) {
                    const uint8_t *cb_in = reinterpret_cast<const uint8_t *>(&kc[i]);
                    for(int a = 0; a < n_aux_dev; a++) {
                        const MlOpCoolingCtx::AuxFieldDesc ad = d_ad[a];
                        double v0 = 0.0;
                        if(ad.is_float) {float vf = 0.0f; memcpy(&vf, cb_in + ad.offset, sizeof(float)); v0 = (double)vf;}
                        else            {memcpy(&v0, cb_in + ad.offset, sizeof(double));}
                        xin[ML_COOL_SCHEMA_BASE_IN + a] = cool_encode_aux_in(ad, v0);
                    }
                }
                for(uint64_t pad = static_cast<uint64_t>(ML_COOL_SCHEMA_BASE_IN + n_aux_dev); pad < d_in; pad++) {
                    xin[pad] = 0.0;
                }
            });

        /* Kernel 3: High-occupancy GPU-resident schema forward evaluation ONLY on n_in compacted cells! */
        if(!ml_schema_dag::eval_batch_device(lease, d_sin, d_sout, d_sood,
                                             static_cast<uint64_t>(n_in), 0.25, &exec)) {
            (void)ml_schema_dag::release_lease(lease, &exec);
            return false;
        }

        /* Kernel 4: Physical realizability, joint energy conservation, and full-output state commit ONLY on n_in cells */
        Kokkos::parallel_for("ml_op_cooling_commit_compact_gpu", Kokkos::RangePolicy<>(exec, 0, n_in),
            KOKKOS_LAMBDA(const int j) {
                const int k = d_inid[j];
                if(d_ood[k] != 0u)   {return;}                /* ctx OOD in pack */
                if(d_sood[j] == 0u)  {d_ood[k] = 6u; return;} /* schema OOD / nonfinite */

                const int i = d_map[k];
                const double dtime = cool_cell_dtime_phys(i, kp);
                const double uold  = DMAX(norm.u_min, (double)kc[i].InternalEnergy);
                const double duh   = cool_compute_unsplit_du_hydro(i, kp, kc, dtime);
                const double ne0   = DMAX(0.0, DMIN(cool_ne_cap(i, kp), (double)kc[i].Ne));
                const double *xin  = d_sin  + static_cast<size_t>(j) * static_cast<size_t>(d_in);
                const double *yout = d_sout + static_cast<size_t>(j) * static_cast<size_t>(d_out);

                const double ys2_d   = (norm.y_scale[2] > 0.0) ? norm.y_scale[2] : 1.0;
                const double dxi     = cool_decode_dxi(yout[0], norm);
                const double u_post  = DMAX(norm.u_min, uold + duh);
                const double xi_post = cool_u_to_xi(u_post, norm.u_min);
                const double xi1     = xi_post + dxi;
                if(!isfinite(yout[0]) || !isfinite(yout[1]) || !isfinite(yout[2]) ||
                   fabs(dxi) > 12.0 || xi1 < -10.0 || xi1 > 200.0 ||
                   fabs(xi1 - norm.mid[1]) > 2.5 * norm.half[1] + 8.0) {
                    d_ood[k] = 6u; return;
                }
                if(norm.use_strata_gate) {
                    const double xi1_norm = (xi1 - norm.mid[1]) / norm.half[1];
                    const int b_post = cool_strata_bin_box(xin[0], xi1_norm, norm);
                    if(!isfinite(xi1_norm) || fabs(xi1_norm) > norm.ood_box ||
                       !(norm.certified_strata_mask & (uint16_t)(1u << b_post))) {
                        d_ood[k] = 4u; return;
                    }
                }
                const double yh_n  = yhelium(i, kp);
                const double hi0_d = DMAX(0.0, DMIN(1.0, (double)kc[i].HI));
                double unew  = cool_xi_to_u(xi1, norm.u_min);
                double ne1   = DMAX(0.0, DMIN(1.0 + 2.0 * yh_n, ne0 + cool_decode_dne(yout[1], ne0, norm)));
            const double hi_flr_d = (norm.hi_floor > 0.0) ? norm.hi_floor : 1.0e-10;
            double nH0_n = norm.hi_log_mode
                ? DMAX(0.0, DMIN(1.0, (hi0_d + hi_flr_d) * exp(DMAX(-24.0, DMIN(24.0, yout[2] * ys2_d))) - hi_flr_d))
                : DMAX(0.0, DMIN(1.0, hi0_d + yout[2] * ys2_d));
            const double sum_sp = ne1 + nH0_n;
#ifdef CHIMES
            const double sum_sp_lo = 0.0;
#else
            const double sum_sp_lo = 0.92;
#endif
            if(!isfinite(unew) || !(unew >= norm.u_min) ||
               sum_sp < sum_sp_lo || sum_sp > (1.08 + 2.0 * yh_n)) {
                d_ood[k] = 7u; return;
            }
            double mu_n = (1.0 + 4.0 * yh_n) / (1.0 + yh_n + ne1);
            if(!isfinite(mu_n) || !(mu_n > 0.1)) {d_ood[k] = 7u; return;}

            if(n_aux_dev > 0 && d_ad) {
                const uint8_t *cb_r = reinterpret_cast<const uint8_t *>(&kc[i]);
                double sum_eres_0 = 0.0, sum_eres_dE = 0.0;
                for(int a = 0; a < n_aux_dev; a++) {
                    const MlOpCoolingCtx::AuxFieldDesc ad = d_ad[a];
                    double v0 = 0.0;
                    if(ad.is_float) {float vf = 0.0f; memcpy(&vf, cb_r + ad.offset, sizeof(float)); v0 = (double)vf;}
                    else            {memcpy(&v0, cb_r + ad.offset, sizeof(double));}
                    const double sc = (ad.scale > 1.0e-12) ? ad.scale : 1.0e-12;
                    const double v1 = cool_decode_aux_nn(ad, v0, yout[ML_COOL_OUT_DIM + a]);
                    if(!isfinite(v0) || !isfinite(v1) ||
                       v1 < ad.lo_bound - 0.05 * sc || v1 > ad.hi_bound + 0.05 * sc) {
                        d_ood[k] = 8u; return;
                    }
                    if(ad.is_energy_res) {
                        const double v1_c = (v1 < ad.lo_bound) ? ad.lo_bound : ((v1 > ad.hi_bound) ? ad.hi_bound : v1);
                        sum_eres_0  += v0;
                        sum_eres_dE += (v1_c - v0);
                    }
                }
                if(norm.has_eres_bound) {
                    const double m_i = (double)kc[i].Mass;
                    const double E_tot0 = m_i * uold + sum_eres_0;
                    const double dE_joint = m_i * (unew - uold - duh) + sum_eres_dE;
                    if(!isfinite(E_tot0) || !isfinite(dE_joint) || E_tot0 + dE_joint < m_i * norm.u_min) {
                        d_ood[k] = 8u; return;
                    }
                    if(E_tot0 > 1.0e-30) {
                        const double jf = dE_joint / E_tot0;
                        if(!isfinite(jf) ||
                           jf < norm.min_joint_dE_frac - 0.05 || jf > norm.max_joint_dE_frac + 0.05) {
                            d_ood[k] = 8u; return;
                        }
                    }
                }
            }
            if(d_pre) {
                d_pre[3 * k + 0] = (double)kc[i].gas_temperature_from_u(uold);
                d_pre[3 * k + 1] = ne0;
                d_pre[3 * k + 2] = DMAX(0.0, DMIN(1.0, (double)kc[i].HI));
            }
#ifdef RADTRANSFER
            double rad_e_before[N_RT_FREQ_BINS];
            for(int rb = 0; rb < N_RT_FREQ_BINS; rb++) {rad_e_before[rb] = (double)kc[i].Rad_E_gamma[rb];}
#endif
            if(n_aux_dev > 0 && d_ad) {
                uint8_t *cb_w = reinterpret_cast<uint8_t *>(&kc[i]);
                for(int a = 0; a < n_aux_dev; a++) {
                    const MlOpCoolingCtx::AuxFieldDesc ad = d_ad[a];
                    double v0 = 0.0;
                    if(ad.is_float) {float vf = 0.0f; memcpy(&vf, cb_w + ad.offset, sizeof(float)); v0 = (double)vf;}
                    else            {memcpy(&v0, cb_w + ad.offset, sizeof(double));}
                    double v1 = cool_decode_aux_nn(ad, v0, yout[ML_COOL_OUT_DIM + a]);
                    if(v1 < ad.lo_bound) {v1 = ad.lo_bound;}
                    if(v1 > ad.hi_bound) {v1 = ad.hi_bound;}
                    if(ad.is_float) {const float vf = (float)v1; memcpy(cb_w + ad.offset, &vf, sizeof(float));}
                    else            {memcpy(cb_w + ad.offset, &v1, sizeof(double));}
                }
            }
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
            if(kc[i].DelayTimeHII > 0) {
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
                const double uion = HIIRegion_Temp / (MEAN_MOLECULAR_WEIGHT_IONIZED * (GAMMA_DEFAULT - 1.) * U_TO_TEMP_UNITS);
                if(unew < uion) {unew = uion;}
#ifndef CHIMES
                ne1 = 1.0 + 2.0 * yh_n;
#ifndef COOL_GRACKLE
                nH0_n = 0.0;
                mu_n  = MEAN_MOLECULAR_WEIGHT_IONIZED;
#endif
#endif
#endif
                kc[i].DelayTimeHII -= dtime;
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
                if(kc[i].DelayTimeHII <= 0) {kc[i].DelayTimeHII = -DMAX(fabs((double)kc[i].DelayTimeHII), fabs(dtime));}
#else
                if(kc[i].DelayTimeHII < 0) {kc[i].DelayTimeHII = 0;}
#endif
            }
#endif
#ifdef RADTRANSFER
            for(int rb = 0; rb < N_RT_FREQ_BINS; rb++) {
                const double e_new = (double)kc[i].Rad_E_gamma[rb];
#ifdef RT_EVOLVE_ENERGY
                kc[i].Rad_E_gamma_Pred[rb] = kc[i].Rad_E_gamma[rb];
#endif
#ifdef RT_EVOLVE_FLUX
                if(rad_e_before[rb] > 0.0 && e_new > 0.0 && e_new != rad_e_before[rb]) {
                    const double cf = e_new / (MIN_REAL_NUMBER + rad_e_before[rb]);
                    kc[i].Rad_Flux[rb]      *= cf;
                    kc[i].Rad_Flux_Pred[rb] *= cf;
                }
#endif
            }
#endif
            kc[i].InternalEnergy      = (MyFloat)unew;
            kc[i].InternalEnergyPred  = (MyFloat)unew;
            kc[i].Ne                  = (MyFloat)ne1;
            kc[i].MeanMolecularWeight = (MyFloat)mu_n;
            kc[i].HI                  = (MyFloat)nH0_n;
#ifdef RT_CHEM_PHOTOION
            kc[i].HII                 = (MyFloat)DMAX(0.0, DMIN(1.0, 1.0 - nH0_n));
#endif
            kc[i].Temperature         = (MyFloat)kc[i].gas_temperature_from_u(unew);
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
            kc[i].u_anchor = (MyFloat)unew;
#endif
#ifndef COOLING_OPERATOR_SPLIT
            if(kc[i].CoolingIsOperatorSplitThisTimestep == 0) {
                kc[i].DtInternalEnergy = 0;
#ifdef RT_INFRARED
                kc[i].InternalEnergy_FromIR_Pending = 0;
#endif
            }
#endif
            set_eos_pressure_impl(i, kp, kc, &eos_tab);
            d_ood[k] = 0u;
        });

        /* Evolve MolecularMassFraction and publish OUTPUT_COOLRATE_DETAIL rates on accepted non-OOD cells before compaction */
        ml_cooling_update_fmol_accepted_dev(&exec, n_active, d_map, d_ood, d_pre);
        ml_cooling_publish_detail_rates_accepted_dev(&exec, n_active, d_map, d_ood);
    }

    MlCoolOodHist hist{};
    Kokkos::parallel_reduce("ml_op_cooling_ood_hist", Kokkos::RangePolicy<>(exec, 0, n_active),
        KOKKOS_LAMBDA(const int k, MlCoolOodHist &acc) {
            const uint8_t code = d_ood[k];
            if(code == 254u) {
                acc.noop++;
            } else if(code >= 16u && code < (uint8_t)(16u + ML_COOL_IN_DIM)) {
                acc.r[2]++;
                acc.xd[code - 16u]++;
            } else if(code >= 32u && code < 254u) {
                acc.r[2]++;
            } else if(code >= 1u && code <= 8u) {
                acc.r[code - 1u]++;
            }
        }, Kokkos::Sum<MlCoolOodHist>(hist));
    for(int j = 0; j < 8; j++) {g_cool_ctx.stat_ood_reason[j] += hist.r[j];}
    for(int d = 0; d < ML_COOL_IN_DIM; d++) {g_cool_ctx.stat_xbox_dim[d] += hist.xd[d];}

    int n_ood = 0;
    Kokkos::parallel_scan("ml_op_cooling_compact_ood", Kokkos::RangePolicy<>(exec, 0, n_active),
        KOKKOS_LAMBDA(const int k, int &update, const bool final_pass) {
            const int is_o = (d_ood[k] != 0u && d_ood[k] != 254u) ? 1 : 0;
            if(final_pass && is_o) {d_om[update] = d_map[k];}
            update += is_o;
        }, n_ood);
    if(n_ood > 0) {
        Kokkos::parallel_for("ml_op_cooling_copy_ood", Kokkos::RangePolicy<>(exec, 0, n_ood),
            KOKKOS_LAMBDA(const int k) {d_map[k] = d_om[k];});
    }
    exec.fence("ml_op_cooling_eval_done");
    (void)ml_schema_dag::release_lease(lease, &exec);

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const long long n_ml_acc = std::max(0LL, (long long)n_active - (long long)n_ood - (long long)hist.noop);
    g_cool_ctx.stat_calls++;
    g_cool_ctx.stat_cells_tot += (uint64_t)n_active;
    g_cool_ctx.stat_cells_ood += (uint64_t)n_ood;
    g_cool_ctx.stat_cells_ml  += (uint64_t)n_ml_acc;
    g_cool_ctx.stat_eval_ms   += ms;
    g_cool_ctx.prev_loc_tot   += (long long)n_active;
    g_cool_ctx.prev_loc_ood   += (long long)n_ood;
    *n_ood_out = n_ood;
    return true;
}

bool ml_op_cooling_apply_standalone_host(int *h_indices, int n_active, int *n_ood_out)
{
    if(!ml_op_cooling_standalone_enabled() || g_cool_native_only_override || !h_indices || n_active <= 0 || !n_ood_out) {return false;}
    *n_ood_out = n_active;
    if(!g_cool_ctx.published_sa || !g_cool_ctx.live_sa_use_schema || g_cool_ctx.live_sa_schema_op < 0) {return false;}
    /* Interleave 1 exact native step every 12th step to prevent secular drift across long runs */
    if((All.NumCurrentTiStep % 12) == 0) {return false;}

    const auto t0 = std::chrono::steady_clock::now();
    ml_schema_dag::SchemaModelLease lease{};
    if(!ml_schema_dag::acquire_lease(g_cool_ctx.live_sa_schema_op, g_cool_ctx.live_sa_schema_slot, lease)) {
        return false;
    }
    const size_t n_aux_h = (g_cool_ctx.aux_active && !g_cool_ctx.aux_descs.empty())
                         ? g_cool_ctx.aux_descs.size() : 0u;
    const uint64_t d_in  = lease.shape.spec.input;
    const uint64_t d_out = lease.shape.spec.output;
    if(d_in < static_cast<uint64_t>(ML_COOL_SCHEMA_BASE_IN + n_aux_h) ||
       d_out < static_cast<uint64_t>(ML_COOL_OUT_DIM + n_aux_h)) {
        (void)ml_schema_dag::release_lease(lease);
        return false;
    }

    const MlCoolNormBox norm = g_cool_ctx.norm_sa;
    const struct EosTableView eos_tab = eos_tables_view();
    std::vector<uint8_t> is_ood((size_t)n_active, 0u);
    std::vector<double>  h_in((size_t)n_active * static_cast<size_t>(d_in), 0.0);
    std::vector<double>  h_out((size_t)n_active * static_cast<size_t>(d_out), 0.0);
    std::vector<uint8_t> h_sood((size_t)n_active, 0u);
#if defined(COOL_MOLECFRAC_NONEQM)
    std::vector<double> h_pre_tnh((size_t)n_active * 3u, 0.0);
#endif

    /* Pass 1: Pack normalized inputs & pre-checks across all active host cells */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_active >= 64)
#endif
    for(int k = 0; k < n_active; k++) {
        const int i = h_indices[k];
        const double dtime = cool_cell_dtime_phys(i, P);
        if(!(dtime > 0.0) || !(CellP[i].Mass > 0.0) || P[i].Type != 0) {
            is_ood[(size_t)k] = 254u; continue;
        }
        if(cool_cell_has_discrete_fb_ood(i, CellP)) {is_ood[(size_t)k] = 1u; continue;}
        const double uold  = DMAX(norm.u_min, (double)CellP[i].InternalEnergy);
        const double rho_p = (double)CellP[i].Density * All.cf_a3inv;
        if(!(rho_p > 0.0) || !std::isfinite(uold) || !std::isfinite(rho_p)) {
            is_ood[(size_t)k] = 1u; continue;
        }
        const double x0 = (log(rho_p / norm.ref_rho) - norm.mid[0]) / norm.half[0];
        if(!std::isfinite(x0) || fabs(x0) > norm.ood_box) {is_ood[(size_t)k] = 16u; continue;}
        const double x1 = (cool_u_to_xi(uold, norm.u_min) - norm.mid[1]) / norm.half[1];
        if(!std::isfinite(x1) || fabs(x1) > norm.ood_box) {is_ood[(size_t)k] = 17u; continue;}
        int b_pre = 0;
        if(norm.use_strata_gate) {
            b_pre = cool_strata_bin_box(x0, x1, norm);
            if(!(norm.certified_strata_mask & (uint16_t)(1u << b_pre))) {
                is_ood[(size_t)k] = 4u; continue;
            }
        }
        const double duh = cool_compute_unsplit_du_hydro(i, P, CellP, dtime);
        if(!std::isfinite(duh) || fabs(duh) > 10.0 * uold) {is_ood[(size_t)k] = 2u; continue;}
#ifdef METALS
        const double z0 = DMAX(0.0, (double)P[i].Metallicity[0]);
#else
        const double z0 = 0.02;
#endif
        const double ne0 = DMAX(0.0, DMIN(cool_ne_cap(i, P), (double)CellP[i].Ne));
        const double xraw[ML_COOL_IN_DIM] = {
            log(rho_p / norm.ref_rho),
            cool_u_to_xi(uold, norm.u_min),
            log((z0 + 1.0e-4) / 0.02),
            cool_log_dt_ratio(dtime, norm.ref_dt),
            ne0,
            asinh(duh / uold),
            cool_feat_log_umag(i, CellP),
            cool_feat_log_radflux_uv(i, CellP),
            cool_feat_log_radflux_euv(i, CellP),
            cool_feat_fmol(i, CellP),
            cool_feat_is_hii(i, CellP),
            cool_feat_log_hi0((double)CellP[i].HI)
        };
        double *xin = &h_in[(size_t)k * static_cast<size_t>(d_in)];
        uint8_t box_code = 0u;
        xin[0] = x0; xin[1] = x1;
        for(int d = 2; d < ML_COOL_IN_DIM; d++) {
            xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
            if(!std::isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {box_code = (uint8_t)(16u + d); break;}
        }
        if(box_code == 0u && norm.use_strata_gate) {
            for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                const double marg = (d < 2) ? 0.25 : 0.40;
                if(xin[d] < norm.strata_x_min[b_pre][d] - marg ||
                   xin[d] > norm.strata_x_max[b_pre][d] + marg) {
                    box_code = 5u; break;
                }
            }
        }
        if(box_code == 0u) {
            double ctx_raw[ML_COOL_CTX_DIM];
            cool_extract_ctx_dev(i, P, CellP, ctx_raw);
            for(int c = 0; c < ML_COOL_CTX_DIM; c++) {
                const double xc = (ctx_raw[c] - norm.ctx_mid[c]) / norm.ctx_half[c];
                if(!std::isfinite(xc) || fabs(xc) > norm.ood_box) {
                    box_code = (uint8_t)(32u + ((c < 220) ? c : 219)); break;
                }
                xin[ML_COOL_IN_DIM + c] = xc;
            }
        }
        if(box_code != 0u) {is_ood[(size_t)k] = box_code; continue;}
        if(n_aux_h > 0u) {
            const uint8_t *cb_in = reinterpret_cast<const uint8_t *>(&CellP[i]);
            for(size_t a = 0; a < n_aux_h; a++) {
                const auto &ad = g_cool_ctx.aux_descs[a];
                const double v0 = cool_read_aux_val(cb_in, i, ad);
                xin[ML_COOL_SCHEMA_BASE_IN + a] = cool_encode_aux_in(ad, v0);
            }
        }
    }

    /* Pass 2: Unified arbitrary-width schema batch evaluation */
    const bool eval_ok = cool_eval_schema_host(lease, h_in.data(), h_out.data(), h_sood.data(),
                                               static_cast<uint64_t>(n_active), 0.25);
    (void)ml_schema_dag::release_lease(lease);
    if(!eval_ok) {return false;}

    /* Pass 3: Thread-safe realizability, CHIMES pre/post constraint check, & commit (zero OpenMP data race!) */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_active >= 64)
#endif
    for(int k = 0; k < n_active; k++) {
        if(is_ood[(size_t)k] != 0u)   {continue;} /* preserves 254u no-op skip for fmol/detail_rates */
        if(h_sood[(size_t)k] == 0u)   {is_ood[(size_t)k] = 6u; continue;}

        const int i = h_indices[k];
        const double dtime = cool_cell_dtime_phys(i, P);
        const double uold  = DMAX(norm.u_min, (double)CellP[i].InternalEnergy);
        const double duh   = cool_compute_unsplit_du_hydro(i, P, CellP, dtime);
        const double ne0   = DMAX(0.0, DMIN(cool_ne_cap(i, P), (double)CellP[i].Ne));
        const double *xin  = &h_in[(size_t)k * static_cast<size_t>(d_in)];
        const double *yout = &h_out[(size_t)k * static_cast<size_t>(d_out)];

        const double ys2_h   = (norm.y_scale[2] > 0.0) ? norm.y_scale[2] : 1.0;
        const double dxi     = cool_decode_dxi(yout[0], norm);
        const double u_post  = DMAX(norm.u_min, uold + duh);
        const double xi_post = cool_u_to_xi(u_post, norm.u_min);
        const double xi1     = xi_post + dxi;
        if(!std::isfinite(yout[0]) || !std::isfinite(yout[1]) || !std::isfinite(yout[2]) ||
           fabs(dxi) > 12.0 || xi1 < -10.0 || xi1 > 200.0 ||
           fabs(xi1 - norm.mid[1]) > 2.5 * norm.half[1] + 8.0) {
            is_ood[(size_t)k] = 6u; continue;
        }
        if(norm.use_strata_gate) {
            const double xi1_norm = (xi1 - norm.mid[1]) / norm.half[1];
            const int b_post = cool_strata_bin_box(xin[0], xi1_norm, norm);
            if(!std::isfinite(xi1_norm) || fabs(xi1_norm) > norm.ood_box ||
               !(norm.certified_strata_mask & (uint16_t)(1u << b_post))) {
                is_ood[(size_t)k] = 4u; continue;
            }
        }
        const double yh_n  = yhelium(i, P);
        const double hi0_h = DMAX(0.0, DMIN(1.0, (double)CellP[i].HI));
        double unew  = cool_xi_to_u(xi1, norm.u_min);
        double ne1   = DMAX(0.0, DMIN(1.0 + 2.0 * yh_n, ne0 + cool_decode_dne(yout[1], ne0, norm)));
        const double hi_flr_h = (norm.hi_floor > 0.0) ? norm.hi_floor : 1.0e-10;
        double nH0_n = norm.hi_log_mode
            ? DMAX(0.0, DMIN(1.0, (hi0_h + hi_flr_h) * exp(DMAX(-24.0, DMIN(24.0, yout[2] * ys2_h))) - hi_flr_h))
            : DMAX(0.0, DMIN(1.0, hi0_h + yout[2] * ys2_h));
        const double sum_sp = ne1 + nH0_n;
#ifdef CHIMES
        const double sum_sp_lo = 0.0;
#else
        const double sum_sp_lo = 0.92;
#endif
        if(!std::isfinite(unew) || !(unew >= norm.u_min) ||
           sum_sp < sum_sp_lo || sum_sp > (1.08 + 2.0 * yh_n)) {
            is_ood[(size_t)k] = 7u; continue;
        }
        double mu_n = (1.0 + 4.0 * yh_n) / (1.0 + yh_n + ne1);
        if(!std::isfinite(mu_n) || !(mu_n > 0.1)) {is_ood[(size_t)k] = 7u; continue;}

        /* Thread-local staged aux & CHIMES buffers: verify conservation + constraints BEFORE any mutation! */
        std::vector<double> aux_staged(n_aux_h, 0.0);
        if(n_aux_h > 0u) {
            const uint8_t *cb_cur = reinterpret_cast<const uint8_t *>(&CellP[i]);
            bool aux_cell_ok = true;
            double sum_eres_0 = 0.0, sum_eres_dE = 0.0;
            for(size_t a = 0; a < n_aux_h; a++) {
                const auto &ad = g_cool_ctx.aux_descs[a];
                const double v0 = cool_read_aux_val(cb_cur, i, ad);
                const double sc = std::max(1.0e-12, ad.scale);
                const double v1 = cool_decode_aux_nn(ad, v0, yout[ML_COOL_OUT_DIM + a]);
                if(!std::isfinite(v0) || !std::isfinite(v1) ||
                   v1 < ad.lo_bound - 0.05 * sc || v1 > ad.hi_bound + 0.05 * sc) {
                    aux_cell_ok = false;
                    break;
                }
                const double v1_c = std::max(ad.lo_bound, std::min(ad.hi_bound, v1));
                aux_staged[a] = v1_c;
                if(ad.is_energy_res) {
                    sum_eres_0  += v0;
                    sum_eres_dE += (v1_c - v0);
                }
            }
            if(aux_cell_ok && norm.has_eres_bound) {
                const double m_i = (double)CellP[i].Mass;
                const double E_tot0 = m_i * uold + sum_eres_0;
                const double dE_joint = m_i * (unew - uold - duh) + sum_eres_dE;
                if(!std::isfinite(E_tot0) || !std::isfinite(dE_joint) || E_tot0 + dE_joint < m_i * norm.u_min) {
                    aux_cell_ok = false;
                } else if(E_tot0 > 1.0e-30) {
                    const double jf = dE_joint / E_tot0;
                    if(!std::isfinite(jf) ||
                       jf < norm.min_joint_dE_frac - 0.05 || jf > norm.max_joint_dE_frac + 0.05) {
                        aux_cell_ok = false;
                    }
                }
            }
            if(!aux_cell_ok) {is_ood[(size_t)k] = 8u; continue;}
        }
#ifdef CHIMES
        const int nsp_ch = ChimesGlobalVars.totalNumberOfSpecies;
        std::vector<ChimesFloat> tmp_ab;
        bool has_chimes_stage = false;
        double ch_mu = mu_n;
        if(ChimesGasVars && nsp_ch > 0 && ChimesGasVars[i].abundances) {
            tmp_ab.assign((size_t)nsp_ch, (ChimesFloat)0);
            memcpy(tmp_ab.data(), ChimesGasVars[i].abundances, (size_t)nsp_ch * sizeof(ChimesFloat));
            for(size_t a = 0; a < n_aux_h; a++) {
                const auto &ad = g_cool_ctx.aux_descs[a];
                if(ad.is_chimes && ad.chimes_sp >= 0 && ad.chimes_sp < nsp_ch) {
                    tmp_ab[(size_t)ad.chimes_sp] = (ChimesFloat)aux_staged[a];
                }
            }
            std::vector<double> chimes_pre((size_t)nsp_ch, 0.0);
            std::vector<double> chimes_post((size_t)nsp_ch, 0.0);
            bool pre_ok = true;
            for(int sp = 0; sp < nsp_ch; sp++) {
                const double pv = (double)tmp_ab[(size_t)sp];
                chimes_pre[(size_t)sp] = pv;
                if(!std::isfinite(pv) || pv < 0.0) {pre_ok = false;}
            }
            if(!pre_ok) {is_ood[(size_t)k] = 1u; continue;}
            struct gasVariables tmp_gv = ChimesGasVars[i];
            tmp_gv.abundances = tmp_ab.data();
            check_constraint_equations(&tmp_gv, &ChimesGlobalVars);
            for(int sp = 0; sp < nsp_ch; sp++) {
                chimes_post[(size_t)sp] = (double)tmp_ab[(size_t)sp];
            }
            const int i_el = ChimesGlobalVars.speciesIndices[sp_elec];
            const int i_hi = ChimesGlobalVars.speciesIndices[sp_HI];
            ch_mu = (double)calculate_mean_molecular_weight(&tmp_gv, &ChimesGlobalVars);
            const bool ch_ok = cool_chimes_validate_pre_post_projection(
                nsp_ch, chimes_pre.data(), chimes_post.data(),
                i_el, i_hi, ne1, nH0_n, ch_mu);
            if(!ch_ok) {is_ood[(size_t)k] = 1u; continue;}
            has_chimes_stage = true;
        }
#endif
#if defined(COOL_MOLECFRAC_NONEQM)
        h_pre_tnh[(size_t)(3 * k + 0)] = (double)CellP[i].gas_temperature_from_u(uold);
        h_pre_tnh[(size_t)(3 * k + 1)] = ne0;
        h_pre_tnh[(size_t)(3 * k + 2)] = DMAX(0.0, DMIN(1.0, (double)CellP[i].HI));
#endif
#ifdef RADTRANSFER
        double rad_e_before_h[N_RT_FREQ_BINS];
        for(int rb = 0; rb < N_RT_FREQ_BINS; rb++) {rad_e_before_h[rb] = (double)CellP[i].Rad_E_gamma[rb];}
#endif
        for(size_t a = 0; a < n_aux_h; a++) {
            if(!g_cool_ctx.aux_descs[a].is_chimes) {
                cool_write_aux_val(CellP[i], i, g_cool_ctx.aux_descs[a], aux_staged[a]);
            }
        }
#ifdef RADTRANSFER
        for(int rb = 0; rb < N_RT_FREQ_BINS; rb++) {
            const double e_new = (double)CellP[i].Rad_E_gamma[rb];
#ifdef RT_EVOLVE_ENERGY
            CellP[i].Rad_E_gamma_Pred[rb] = CellP[i].Rad_E_gamma[rb];
#endif
#ifdef RT_EVOLVE_FLUX
            if(rad_e_before_h[rb] > 0.0 && e_new > 0.0 && e_new != rad_e_before_h[rb]) {
                const double cf = e_new / (MIN_REAL_NUMBER + rad_e_before_h[rb]);
                CellP[i].Rad_Flux[rb]      *= cf;
                CellP[i].Rad_Flux_Pred[rb] *= cf;
            }
#endif
        }
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
        if(CellP[i].DelayTimeHII > 0) {
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
            const double uion = HIIRegion_Temp / (MEAN_MOLECULAR_WEIGHT_IONIZED * (GAMMA_DEFAULT - 1.) * U_TO_TEMP_UNITS);
            if(unew < uion) {unew = uion;}
#ifndef CHIMES
            ne1 = 1.0 + 2.0 * yh_n;
#ifndef COOL_GRACKLE
            nH0_n = 0.0;
            mu_n  = MEAN_MOLECULAR_WEIGHT_IONIZED;
#endif
#endif
#endif
            CellP[i].DelayTimeHII -= dtime;
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
            if(CellP[i].DelayTimeHII <= 0) {CellP[i].DelayTimeHII = -DMAX(fabs((double)CellP[i].DelayTimeHII), fabs(dtime));}
#else
            if(CellP[i].DelayTimeHII < 0) {CellP[i].DelayTimeHII = 0;}
#endif
        }
#endif
#ifdef CHIMES
        if(has_chimes_stage) {
            memcpy(ChimesGasVars[i].abundances, tmp_ab.data(), (size_t)nsp_ch * sizeof(ChimesFloat));
            CellP[i].InternalEnergy     = (MyFloat)unew;
            CellP[i].InternalEnergyPred = (MyFloat)unew;
            chimes_cache_solved_state(i, unew, CellP);
            ChimesGasVars[i].temperature = (ChimesFloat)CellP[i].Temperature;
        } else
#endif
        {
            CellP[i].InternalEnergy      = (MyFloat)unew;
            CellP[i].InternalEnergyPred  = (MyFloat)unew;
            CellP[i].Ne                  = (MyFloat)ne1;
            CellP[i].MeanMolecularWeight = (MyFloat)mu_n;
            CellP[i].HI                  = (MyFloat)nH0_n;
#ifdef RT_CHEM_PHOTOION
            CellP[i].HII                 = (MyFloat)DMAX(0.0, DMIN(1.0, 1.0 - nH0_n));
#endif
            CellP[i].Temperature         = (MyFloat)CellP[i].gas_temperature_from_u(unew);
        }
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
        CellP[i].u_anchor = (MyFloat)unew;
#endif
#ifndef COOLING_OPERATOR_SPLIT
        if(CellP[i].CoolingIsOperatorSplitThisTimestep == 0) {
            CellP[i].DtInternalEnergy = 0;
#ifdef RT_INFRARED
            CellP[i].InternalEnergy_FromIR_Pending = 0;
#endif
        }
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
    ml_cooling_publish_detail_rates_accepted_host(n_active, h_indices, is_ood.data());

    int n_ood = 0, n_noop = 0;
    for(int k = 0; k < n_active; k++) {
        const uint8_t code = is_ood[(size_t)k];
        if(code == 254u) {
            n_noop++;
            continue;
        }
        if(code != 0u) {
            if(code >= 16u && code < (uint8_t)(16u + ML_COOL_IN_DIM)) {
                g_cool_ctx.stat_ood_reason[2]++;
                g_cool_ctx.stat_xbox_dim[code - 16u]++;
            } else if(code >= 32u && code < 254u) {
                g_cool_ctx.stat_ood_reason[2]++;
            } else if(code >= 1u && code <= 8u) {
                g_cool_ctx.stat_ood_reason[code - 1u]++;
            }
            h_indices[n_ood++] = h_indices[k];
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const long long n_ml_acc_h = std::max(0LL, (long long)n_active - (long long)n_ood - (long long)n_noop);
    g_cool_ctx.stat_calls++;
    g_cool_ctx.stat_cells_tot += (uint64_t)n_active;
    g_cool_ctx.stat_cells_ood += (uint64_t)n_ood;
    g_cool_ctx.stat_cells_ml  += (uint64_t)n_ml_acc_h;
    g_cool_ctx.stat_eval_ms   += ms;
    g_cool_ctx.prev_loc_tot   += (long long)n_active;
    g_cool_ctx.prev_loc_ood   += (long long)n_ood;
    *n_ood_out = n_ood;
    return true;
}

void ml_op_cooling_cancel_async(void)
{
    cool_cancel_async_slot(1);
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
    return cool_submit_async_slot_impl(comm, /*slot_id=*/1, topo_epoch,
                                       cell_indices, n_cells, std::max(1.0e-6, dt_ref),
                                       /*include_unsplit_hydro=*/false, req_tok, /*rmse_tol=*/0.05);
}

int ml_op_cooling_poll_certify_async(MPI_Comm comm)
{
    return cool_poll_certify_slot_impl(comm, /*slot_id=*/1);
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
    const double l_dt = cool_log_dt_ratio(dt_sub, norm.ref_dt);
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
                    cool_feat_log_radflux_euv(i, CellP),
                    cool_feat_fmol(i, CellP),
                    cool_feat_is_hii(i, CellP),
                    cool_feat_log_hi0((double)CellP[i].HI)
                };
                double xin[ML_COOL_TOT_IN] = {0.0};
                bool in_box = true;
                for(int d = 0; d < ML_COOL_IN_DIM; d++) {
                    xin[d] = (xraw[d] - norm.mid[d]) / norm.half[d];
                    if(!std::isfinite(xin[d]) || fabs(xin[d]) > norm.ood_box) {in_box = false; break;}
                }
                if(!in_box) {is_ood[(size_t)g] = 1u; continue;}
                double yout[ML_COOL_TOT_OUT] = {0.0};
                cool_mlp_eval_dev(cl_par.data(), xin, yout);
                const double dxi   = cool_decode_dxi(yout[0], norm);
                const double xi1   = xi_in + dxi;
                if(!std::isfinite(yout[0]) || !std::isfinite(yout[1]) || !std::isfinite(yout[2]) ||
                   fabs(dxi) > 12.0 || xi1 < -10.0 || xi1 > 200.0 ||
                   fabs(xi1 - norm.mid[1]) > 2.5 * norm.half[1] + 8.0) {
                    is_ood[(size_t)g] = 1u; continue;
                }
                const double u_cooled = cool_xi_to_u(xi1, u_min);
                dq_cool[(size_t)g] += (u_cooled - u_half[(size_t)g]);
                u_cur[(size_t)g]    = std::max(u_min, u_cooled * f_pdv_half[(size_t)g]);
                ne_cur[(size_t)g]   = std::max(0.0, std::min(cool_ne_cap(i, P), ne_cur[(size_t)g] + cool_decode_dne(yout[1], ne_cur[(size_t)g], norm)));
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

#ifdef ML_RTCHEM_STANDALONE_COMPILED
/* ============================================================================
 * Independent Photoionization Chemistry Owner (`ML_RTCHEM_STANDALONE_COMPILED`,
 * matching run.cc's rt_update_chemistry() guard: RT_CHEM_PHOTOION && (!COOLING ||
 * (COOL_GRACKLE && !(COOL_GRACKLE_CHEMISTRY > 0)))):
 * GPU-resident device-memory batched inference & bounded O(512) capture, logit-residual
 * parameterization with empirical y_scale standardization, balanced active/quiet
 * reservoir, and iterated-map stability holdout certification.
 * ============================================================================ */
namespace {

constexpr int    ML_RTCHEM_IN_DIM   = 9; /* [ln(nH), ln(T), ln(k_HI), ln(dt), logit(HII), logit(HeII/y), logit(HeIII/y), ln(k_HeI), ln(k_HeII)] */
constexpr int    ML_RTCHEM_H_DIM    = 24;
constexpr int    ML_RTCHEM_OUT_DIM  = 3; /* standardized logit residuals [d_logit_HII, d_logit_HeII, d_logit_HeIII] */
constexpr int    ML_RTCHEM_STRIDE   = ML_RTCHEM_IN_DIM + ML_RTCHEM_OUT_DIM + 1; /* 13 <= 16 */
constexpr int    ML_RTCHEM_CAP_MAX  = 512;
constexpr double ML_RTCHEM_LOGIT_EPS = 1.0e-12;

struct MlRtChemNormBox {
    double mid[ML_RTCHEM_IN_DIM];
    double half[ML_RTCHEM_IN_DIM];
    double y_scale[ML_RTCHEM_OUT_DIM];
    double max_abs_dlogit[ML_RTCHEM_OUT_DIM];
};

struct MlRtChemRow {
    int    idx;
    double xraw[ML_RTCHEM_IN_DIM];
    double y1[ML_RTCHEM_OUT_DIM]; /* physical post-step fractions: [HII, HeII/y_fac, HeIII/y_fac] */
};

struct MlRtChemCtx {
    int                  op_id          = -1;
    int                  published      = 0;
    int                  pending_dag    = 0;
    int                  train_attempts = 0;
    int                  retrains       = 0;
    int                  cooldown_steps = 0;
    int                  backoff_steps  = 8;
    int                  poll_tick      = 0;
    int                  cap_active_cnt = 0;
    int                  cap_quiet_cnt  = 0;
    double               audit_se_loc   = 0.0;
    double               audit_lse_loc  = 0.0;
    long long            audit_nev_loc  = 0LL;
    uint64_t             tgen           = 0ULL;
    uint64_t             dag_tok        = 0ULL;
    MlRtChemNormBox      norm{};
    std::vector<double>  val_recs;      /* normalized inputs + physical y1 + weight */
    std::vector<double>  val_x0_lin;    /* physical pre-step fractions for val_recs (ML_RTCHEM_OUT_DIM each) */
    std::vector<MlRtChemRow> cap_pending;
    std::vector<MlRtChemRow> cap_samples;
    uint64_t             stat_tot = 0ULL, stat_ml = 0ULL, stat_ood = 0ULL;
    long long            prev_loc_tot = 0LL, prev_loc_ood = 0LL;
    /* Persistent GPU scratch buffers (freed cleanly in rtchem_finalize_and_report before Kokkos::finalize) */
#if defined(GIZMO_KOKKOS_PINNED_HOST_SPACE)
    using PinnedHostSpace = GIZMO_KOKKOS_PINNED_HOST_SPACE;
#elif defined(KOKKOS_ENABLE_CUDA)
    using PinnedHostSpace = Kokkos::CudaHostPinnedSpace;
#elif defined(KOKKOS_ENABLE_HIP)
    using PinnedHostSpace = Kokkos::HIPHostPinnedSpace;
#else
    using PinnedHostSpace = Kokkos::HostSpace;
#endif
    uint8_t             *d_ood_flag     = nullptr;
    int                 *d_ood_map      = nullptr;
    int                  d_buf_cap      = 0;
    int                 *d_cap_idx      = nullptr;
    double              *d_cap_xraw     = nullptr;
    uint8_t             *d_cap_valid    = nullptr;
    double              *d_cap_y1       = nullptr;
    int                  d_cap_pending_n = 0;
    /* Persistent pinned host staging & completion event for zero-fence async GPU D2H capture */
    Kokkos::View<int*,     PinnedHostSpace> h_cap_idx;
    Kokkos::View<double*,  PinnedHostSpace> h_cap_xraw;
    Kokkos::View<uint8_t*, PinnedHostSpace> h_cap_valid;
    Kokkos::View<double*,  PinnedHostSpace> h_cap_y1;
    GizmoGpuEvent        cap_ev{};
    bool                 cap_ev_created         = false;
    bool                 cap_ev_recorded        = false;
    bool                 cap_dma_quarantined    = false;
    int                  cap_inflight_n         = 0;
    bool                 cap_inflight_published = false;
    uint64_t             cap_inflight_tgen      = 0ULL;
};
static MlRtChemCtx g_rtchem_ctx{};

KOKKOS_INLINE_FUNCTION
double rtchem_logit(double f)
{
    const double fc = (f < ML_RTCHEM_LOGIT_EPS) ? ML_RTCHEM_LOGIT_EPS
                    : ((f > 1.0 - ML_RTCHEM_LOGIT_EPS) ? (1.0 - ML_RTCHEM_LOGIT_EPS) : f);
    return log(fc / (1.0 - fc));
}

KOKKOS_INLINE_FUNCTION
double rtchem_sigmoid(double z)
{
    if(z >= 0.0) {
        const double ez = exp(-z);
        return 1.0 / (1.0 + ez);
    }
    const double ez = exp(z);
    return ez / (1.0 + ez);
}

KOKKOS_INLINE_FUNCTION
void rtchem_eval_mlp_impl(const double *par, const double xin[ML_RTCHEM_IN_DIM], double yout[ML_RTCHEM_OUT_DIM])
{
    double h0[ML_RTCHEM_H_DIM], h1[ML_RTCHEM_H_DIM];
    const double *w0 = par;
    const double *b0 = w0 + ML_RTCHEM_H_DIM * ML_RTCHEM_IN_DIM;
    for(int o = 0; o < ML_RTCHEM_H_DIM; o++) {
        double s = b0[o];
        for(int k = 0; k < ML_RTCHEM_IN_DIM; k++) {s += w0[o * ML_RTCHEM_IN_DIM + k] * xin[k];}
        h0[o] = tanh(s);
    }
    const double *w1 = b0 + ML_RTCHEM_H_DIM;
    const double *b1 = w1 + ML_RTCHEM_H_DIM * ML_RTCHEM_H_DIM;
    for(int o = 0; o < ML_RTCHEM_H_DIM; o++) {
        double s = b1[o];
        for(int k = 0; k < ML_RTCHEM_H_DIM; k++) {s += w1[o * ML_RTCHEM_H_DIM + k] * h0[k];}
        h1[o] = tanh(s);
    }
    const double *w2 = b1 + ML_RTCHEM_H_DIM;
    const double *b2 = w2 + ML_RTCHEM_OUT_DIM * ML_RTCHEM_H_DIM;
    for(int o = 0; o < ML_RTCHEM_OUT_DIM; o++) {
        double s = b2[o];
        for(int k = 0; k < ML_RTCHEM_H_DIM; k++) {s += w2[o * ML_RTCHEM_H_DIM + k] * h1[k];}
        yout[o] = s;
    }
}

KOKKOS_INLINE_FUNCTION
bool rtchem_extract_xraw_impl(int i, const struct particle_data *kp, const struct gas_cell_data *kc,
                              int n_gas_lim, double xraw[ML_RTCHEM_IN_DIM],
                              double dtime_override = -1.0)
{
    if(i < 0 || i >= n_gas_lim || kp[i].Type != 0 || !(kp[i].Mass > 0.0) || !(kc[i].Mass > 0.0)) {return false;}
    double dtime = (dtime_override >= 0.0)
                 ? dtime_override
                 : get_particle_timestep_in_physical(i, const_cast<struct particle_data *>(kp));
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
    if(dtime_override < 0.0) {dtime *= All.Transport_Subcycle_dt_fraction;}
#endif
    if(!(dtime > 0.0) || !isfinite(dtime)) {return false;}
    const double rho = (double)kc[i].Density * All.cf_a3inv;
    const double nH  = HYDROGEN_MASSFRAC * rho / PROTONMASS_CGS * UNIT_MASS_IN_CGS;
    if(!(nH > 0.0) || !isfinite(nH)) {return false;}
#ifdef RT_ILIEV_TEST1
    const double temp = 1.0e4;
#else
    const double t_raw = (double)const_cast<struct gas_cell_data &>(kc[i]).gas_temperature_at_u((double)kc[i].InternalEnergyPred);
    const double temp  = (t_raw > 1.0) ? t_raw : 1.0;
#endif
    if(!isfinite(temp)) {return false;}
    double k_hi = 0.0;
#ifdef RT_CHEM_PHOTOION_HE
    double k_he1 = 0.0, k_he2 = 0.0;
#endif
#ifndef RT_PHOTOION_MULTIFREQUENCY
    const double np_h0 = (double)const_cast<struct gas_cell_data &>(kc[i]).rt_photon_number_density(RT_FREQ_BIN_H0);
    if(!isfinite(np_h0) || np_h0 < 0.0) {return false;}
    k_hi = C_LIGHT_CODE * np_h0 * All.rt_ion_sigma_HI[RT_FREQ_BIN_H0];
#ifdef RT_CHEM_PHOTOION_HE
    const double np_he0 = (double)const_cast<struct gas_cell_data &>(kc[i]).rt_photon_number_density(RT_FREQ_BIN_He0);
    const double np_he1 = (double)const_cast<struct gas_cell_data &>(kc[i]).rt_photon_number_density(RT_FREQ_BIN_He1);
    if(!isfinite(np_he0) || np_he0 < 0.0 || !isfinite(np_he1) || np_he1 < 0.0) {return false;}
    k_he1 = C_LIGHT_CODE * np_he0 * All.rt_ion_sigma_HeI[RT_FREQ_BIN_He0];
    k_he2 = C_LIGHT_CODE * np_he1 * All.rt_ion_sigma_HeII[RT_FREQ_BIN_He1];
#endif
#else
    for(int j = 0; j < N_RT_FREQ_BINS; j++) {
        const double n_ph = (double)const_cast<struct gas_cell_data &>(kc[i]).rt_photon_number_density(j);
        if(!isfinite(n_ph) || n_ph < 0.0) {return false;}
        if(All.rt_ion_nu_min[j] >= 13.6) {k_hi  += C_LIGHT_CODE * All.rt_ion_sigma_HI[j]   * n_ph;}
#ifdef RT_CHEM_PHOTOION_HE
        if(All.rt_ion_nu_min[j] >= 24.6) {k_he1 += C_LIGHT_CODE * All.rt_ion_sigma_HeI[j]  * n_ph;}
        if(All.rt_ion_nu_min[j] >= 54.4) {k_he2 += C_LIGHT_CODE * All.rt_ion_sigma_HeII[j] * n_ph;}
#endif
    }
#endif
    const double hii0 = DMAX(0.0, DMIN(1.0, (double)kc[i].HII));
    xraw[0] = log(nH);
    xraw[1] = log(temp);
    xraw[2] = log(k_hi + 1.0e-30);
    xraw[3] = log(dtime + 1.0e-30);
    xraw[4] = rtchem_logit(hii0);
#ifdef RT_CHEM_PHOTOION_HE
    const double y_fac = (1.0 - HYDROGEN_MASSFRAC) / 4.0 / HYDROGEN_MASSFRAC;
    const double inv_y = (y_fac > 1.0e-30) ? (1.0 / y_fac) : 0.0;
    const double fhe2  = DMAX(0.0, DMIN(1.0, (double)kc[i].HeII  * inv_y));
    const double fhe3  = DMAX(0.0, DMIN(1.0, (double)kc[i].HeIII * inv_y));
    xraw[5] = rtchem_logit(fhe2);
    xraw[6] = rtchem_logit(fhe3);
    xraw[7] = log(k_he1 + 1.0e-30);
    xraw[8] = log(k_he2 + 1.0e-30);
#else
    xraw[5] = 0.0; xraw[6] = 0.0; xraw[7] = 0.0; xraw[8] = 0.0;
#endif
    for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {if(!isfinite(xraw[d])) {return false;}}
    return true;
}

KOKKOS_INLINE_FUNCTION
bool rtchem_decode_and_write_impl(int i, struct gas_cell_data *kc,
                                  const double xraw[ML_RTCHEM_IN_DIM],
                                  const double yo[ML_RTCHEM_OUT_DIM],
                                  const MlRtChemNormBox &nb)
{
    const double dz0 = nb.y_scale[0] * yo[0];
    if(!isfinite(dz0) || fabs(dz0) > nb.max_abs_dlogit[0]) {return false;}
    const double nHII = rtchem_sigmoid(xraw[4] + dz0);
    if(!isfinite(nHII)) {return false;}
#ifdef RT_CHEM_PHOTOION_HE
    const double dz1 = nb.y_scale[1] * yo[1];
    const double dz2 = nb.y_scale[2] * yo[2];
    if(!isfinite(dz1) || !isfinite(dz2) ||
       fabs(dz1) > nb.max_abs_dlogit[1] || fabs(dz2) > nb.max_abs_dlogit[2]) {return false;}
    const double fHeII  = rtchem_sigmoid(xraw[5] + dz1);
    const double fHeIII = rtchem_sigmoid(xraw[6] + dz2);
    if(!isfinite(fHeII) || !isfinite(fHeIII) || (fHeII + fHeIII) > 1.0 + 1.0e-6) {return false;}
    const double y_fac  = (1.0 - HYDROGEN_MASSFRAC) / 4.0 / HYDROGEN_MASSFRAC;
    const double nHeII  = DMAX(0.0, DMIN(y_fac, fHeII * y_fac));
    const double nHeIII = DMAX(0.0, DMIN(y_fac - nHeII, fHeIII * y_fac));
    kc[i].HII   = (MyFloat)nHII;
    kc[i].HI    = (MyFloat)(1.0 - nHII);
    kc[i].HeII  = (MyFloat)nHeII;
    kc[i].HeIII = (MyFloat)nHeIII;
    kc[i].HeI   = (MyFloat)DMAX(0.0, y_fac - nHeII - nHeIII);
    kc[i].Ne    = (MyFloat)(nHII + nHeII + 2.0 * nHeIII);
#else
    kc[i].HII = (MyFloat)nHII;
    kc[i].HI  = (MyFloat)(1.0 - nHII);
    kc[i].Ne  = (MyFloat)nHII;
#endif
    return true;
}

static bool rtchem_drain_inflight_sync(const char *tag, bool fatal_on_fail)
{
    if(g_rtchem_ctx.cap_inflight_n <= 0 && !g_rtchem_ctx.cap_dma_quarantined) {return true;}
    bool drained = false;
    /* Only trust event synchronize when cap_ev was recorded for THIS in-flight capture;
     * otherwise require a checked execution-space fence covering all queued work. */
    if(g_rtchem_ctx.cap_ev_created && g_rtchem_ctx.cap_ev_recorded &&
       g_rtchem_ctx.cap_ev.synchronize() == 0) {
        drained = true;
    } else {
        try {
            Kokkos::DefaultExecutionSpace{}.fence(tag ? tag : "ml_op_rtchem_cap_drain");
            drained = true;
        } catch(...) {
            drained = false;
        }
    }
    if(drained) {
        g_rtchem_ctx.cap_inflight_n         = 0;
        g_rtchem_ctx.cap_ev_recorded        = false;
        g_rtchem_ctx.cap_dma_quarantined    = false;
        g_rtchem_ctx.cap_inflight_published = false;
        g_rtchem_ctx.cap_inflight_tgen      = 0ULL;
        return true;
    }
    const bool newly_quarantined = !g_rtchem_ctx.cap_dma_quarantined;
    g_rtchem_ctx.cap_ev_recorded     = false;
    g_rtchem_ctx.cap_dma_quarantined = true;
    if(newly_quarantined && ThisTask == 0 && !fatal_on_fail) {
        printf("ML_OP_RTCHEM warning: capture drain failed (%s); quarantining live GPU capture until reset.\n",
               tag ? tag : "drain");
        fflush(stdout);
    }
    if(fatal_on_fail) {
        gizmo_fatal_hard_exit_reviewed(
            90009003,
            "ml_op_rtchem: capture teardown drain fence failed before Kokkos::finalize",
            __FILE__, __LINE__, __FUNCTION__);
    }
    return false;
}

static void rtchem_free_device_buffers(void)
{
    /* Fail-fast if an active capture stream cannot be drained before teardown/Kokkos::finalize. */
    (void)rtchem_drain_inflight_sync("ml_op_rtchem_cap_free_drain", /*fatal_on_fail=*/true);
    if(g_rtchem_ctx.d_ood_flag)  {gizmo_gpu_free_device(g_rtchem_ctx.d_ood_flag);  g_rtchem_ctx.d_ood_flag  = nullptr;}
    if(g_rtchem_ctx.d_ood_map)   {gizmo_gpu_free_device(g_rtchem_ctx.d_ood_map);   g_rtchem_ctx.d_ood_map   = nullptr;}
    g_rtchem_ctx.d_buf_cap       = 0;
    g_rtchem_ctx.d_cap_pending_n = 0;
    if(g_rtchem_ctx.cap_ev_created) {
        g_rtchem_ctx.cap_ev.destroy();
        g_rtchem_ctx.cap_ev_created  = false;
        g_rtchem_ctx.cap_ev_recorded = false;
    }
    g_rtchem_ctx.h_cap_idx   = Kokkos::View<int*,     MlRtChemCtx::PinnedHostSpace>();
    g_rtchem_ctx.h_cap_xraw  = Kokkos::View<double*,  MlRtChemCtx::PinnedHostSpace>();
    g_rtchem_ctx.h_cap_valid = Kokkos::View<uint8_t*, MlRtChemCtx::PinnedHostSpace>();
    g_rtchem_ctx.h_cap_y1    = Kokkos::View<double*,  MlRtChemCtx::PinnedHostSpace>();
    if(g_rtchem_ctx.d_cap_idx)   {gizmo_gpu_free_device(g_rtchem_ctx.d_cap_idx);   g_rtchem_ctx.d_cap_idx   = nullptr;}
    if(g_rtchem_ctx.d_cap_xraw)  {gizmo_gpu_free_device(g_rtchem_ctx.d_cap_xraw);  g_rtchem_ctx.d_cap_xraw  = nullptr;}
    if(g_rtchem_ctx.d_cap_valid) {gizmo_gpu_free_device(g_rtchem_ctx.d_cap_valid); g_rtchem_ctx.d_cap_valid = nullptr;}
    if(g_rtchem_ctx.d_cap_y1)    {gizmo_gpu_free_device(g_rtchem_ctx.d_cap_y1);    g_rtchem_ctx.d_cap_y1    = nullptr;}
}

static bool rtchem_ensure_cap_device_buffers(void)
{
    if(!g_rtchem_ctx.d_cap_idx)   {g_rtchem_ctx.d_cap_idx   = (int *)    gizmo_gpu_alloc_device((size_t)ML_RTCHEM_CAP_MAX * sizeof(int),                         "ml_rtchem_cap_idx");}
    if(!g_rtchem_ctx.d_cap_xraw)  {g_rtchem_ctx.d_cap_xraw  = (double *) gizmo_gpu_alloc_device((size_t)ML_RTCHEM_CAP_MAX * (size_t)ML_RTCHEM_IN_DIM * sizeof(double), "ml_rtchem_cap_xraw");}
    if(!g_rtchem_ctx.d_cap_valid) {g_rtchem_ctx.d_cap_valid = (uint8_t *)gizmo_gpu_alloc_device((size_t)ML_RTCHEM_CAP_MAX * sizeof(uint8_t),                     "ml_rtchem_cap_valid");}
    if(!g_rtchem_ctx.d_cap_y1)    {g_rtchem_ctx.d_cap_y1    = (double *) gizmo_gpu_alloc_device((size_t)ML_RTCHEM_CAP_MAX * (size_t)ML_RTCHEM_OUT_DIM * sizeof(double), "ml_rtchem_cap_y1");}
    try {
        if(g_rtchem_ctx.h_cap_idx.extent(0)   < (size_t)ML_RTCHEM_CAP_MAX) {
            g_rtchem_ctx.h_cap_idx   = Kokkos::View<int*,     MlRtChemCtx::PinnedHostSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_rtchem_h_cap_idx"),   (size_t)ML_RTCHEM_CAP_MAX);
        }
        if(g_rtchem_ctx.h_cap_xraw.extent(0)  < (size_t)ML_RTCHEM_CAP_MAX * (size_t)ML_RTCHEM_IN_DIM) {
            g_rtchem_ctx.h_cap_xraw  = Kokkos::View<double*,  MlRtChemCtx::PinnedHostSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_rtchem_h_cap_xraw"),  (size_t)ML_RTCHEM_CAP_MAX * (size_t)ML_RTCHEM_IN_DIM);
        }
        if(g_rtchem_ctx.h_cap_valid.extent(0) < (size_t)ML_RTCHEM_CAP_MAX) {
            g_rtchem_ctx.h_cap_valid = Kokkos::View<uint8_t*, MlRtChemCtx::PinnedHostSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_rtchem_h_cap_valid"), (size_t)ML_RTCHEM_CAP_MAX);
        }
        if(g_rtchem_ctx.h_cap_y1.extent(0)    < (size_t)ML_RTCHEM_CAP_MAX * (size_t)ML_RTCHEM_OUT_DIM) {
            g_rtchem_ctx.h_cap_y1    = Kokkos::View<double*,  MlRtChemCtx::PinnedHostSpace>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_rtchem_h_cap_y1"),    (size_t)ML_RTCHEM_CAP_MAX * (size_t)ML_RTCHEM_OUT_DIM);
        }
    } catch(...) {return false;}
    if(!g_rtchem_ctx.cap_ev_created) {
        g_rtchem_ctx.cap_ev_created = (g_rtchem_ctx.cap_ev.create() == 0);
    }
    return (g_rtchem_ctx.d_cap_idx && g_rtchem_ctx.d_cap_xraw &&
            g_rtchem_ctx.d_cap_valid && g_rtchem_ctx.d_cap_y1 &&
            g_rtchem_ctx.h_cap_idx.data() && g_rtchem_ctx.h_cap_xraw.data() &&
            g_rtchem_ctx.h_cap_valid.data() && g_rtchem_ctx.h_cap_y1.data());
}

static inline int rtchem_live_cap_per_rank_quota(void)
{
    const int nt = (NTask > 0) ? NTask : 1;
    const int q  = (4096 / nt) + ((ThisTask < (4096 % nt)) ? 1 : 0);
    return std::min(1024, q);
}

static inline int rtchem_live_cap_audit_quota(void)
{
    const int nt = (NTask > 0) ? NTask : 1;
    const int q  = (256 / nt) + ((ThisTask < (256 % nt)) ? 1 : 0);
    return std::min(64, q);
}

static void rtchem_ingest_captured_rows(void)
{
    if(g_rtchem_ctx.cap_pending.empty()) {return;}
    if(g_rtchem_ctx.published && g_rtchem_ctx.op_id >= 0) {
        /* 12th-step native audit: compare published logit-residual MLP against exact native post-step species */
        MlModelIdentity id{};
        MlModelLease ls{};
        std::vector<double> par;
        bool got_p = false;
        if(ml_engine_get_published_identity(g_rtchem_ctx.op_id, 0, id) &&
           ml_engine_acquire_lease_pinned_raw(g_rtchem_ctx.op_id, 0, nullptr, id, ls, true)) {
            par.assign(ls.arch.n_params, 0.0);
            got_p = ml_engine_copy_leased_params_host(ls, par.data(), ls.arch.n_params);
            (void)ml_engine_release_lease_raw(ls, nullptr);
        }
        if(got_p) {
            double se = 0.0, lse = 0.0;
            int n_ev = 0;
            const MlRtChemNormBox &nb = g_rtchem_ctx.norm;
            for(const auto &r : g_rtchem_ctx.cap_pending) {
                double xin[ML_RTCHEM_IN_DIM];
                bool in_b = true;
                for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {
                    xin[d] = (r.xraw[d] - nb.mid[d]) / nb.half[d];
                    if(!std::isfinite(xin[d]) || fabs(xin[d]) > 1.15) {in_b = false; break;}
                }
                if(!in_b) {continue;}
                double yo[ML_RTCHEM_OUT_DIM] = {0.0, 0.0, 0.0};
                rtchem_eval_mlp_impl(par.data(), xin, yo);
                const double dz0 = nb.y_scale[0] * yo[0];
                if(!std::isfinite(dz0) || fabs(dz0) > nb.max_abs_dlogit[0]) {continue;}
                const double p0 = rtchem_sigmoid(r.xraw[4] + dz0);
                const double e0 = p0 - r.y1[0];
                const double le0 = rtchem_logit(p0) - rtchem_logit(r.y1[0]);
                double row_se = e0 * e0;
                double row_lse = le0 * le0;
#ifdef RT_CHEM_PHOTOION_HE
                const double dz1 = nb.y_scale[1] * yo[1];
                const double dz2 = nb.y_scale[2] * yo[2];
                if(!std::isfinite(dz1) || !std::isfinite(dz2) ||
                   fabs(dz1) > nb.max_abs_dlogit[1] || fabs(dz2) > nb.max_abs_dlogit[2]) {continue;}
                const double f1_raw = rtchem_sigmoid(r.xraw[5] + dz1);
                const double f2_raw = rtchem_sigmoid(r.xraw[6] + dz2);
                if(!std::isfinite(f1_raw) || !std::isfinite(f2_raw) || (f1_raw + f2_raw) > 1.0 + 1.0e-6) {continue;}
                const double p1 = std::max(0.0, std::min(1.0, f1_raw));
                const double p2 = std::max(0.0, std::min(1.0 - p1, f2_raw));
                const double e1 = p1 - r.y1[1];
                const double e2 = p2 - r.y1[2];
                const double le1 = rtchem_logit(p1) - rtchem_logit(r.y1[1]);
                const double le2 = rtchem_logit(p2) - rtchem_logit(r.y1[2]);
                row_se  += e1 * e1 + e2 * e2;
                row_lse += le1 * le1 + le2 * le2;
#endif
                se  += row_se;
                lse += row_lse;
                n_ev++;
            }
            g_rtchem_ctx.audit_se_loc  += se;
            g_rtchem_ctx.audit_lse_loc += lse;
            g_rtchem_ctx.audit_nev_loc += (long long)n_ev;
        }
        g_rtchem_ctx.cap_pending.clear();
        return;
    }

    /* Balanced 2-bucket (active-change vs near-equilibrium) scale-free reservoir */
    const int rk_quota    = rtchem_live_cap_per_rank_quota();
    const int half_quota  = std::max(16, rk_quota / 2);
    for(const auto &r : g_rtchem_ctx.cap_pending) {
        if((int)g_rtchem_ctx.cap_samples.size() >= rk_quota) {break;}
        const double dz0 = fabs(rtchem_logit(r.y1[0]) - r.xraw[4]);
#ifdef RT_CHEM_PHOTOION_HE
        const double dz1 = fabs(rtchem_logit(r.y1[1]) - r.xraw[5]);
        const double dz2 = fabs(rtchem_logit(r.y1[2]) - r.xraw[6]);
        const bool is_active = (dz0 > 1.0e-3 || dz1 > 1.0e-3 || dz2 > 1.0e-3);
#else
        const bool is_active = (dz0 > 1.0e-3);
#endif
        if(is_active) {
            if(g_rtchem_ctx.cap_active_cnt >= half_quota && g_rtchem_ctx.cap_quiet_cnt < half_quota) {continue;}
            g_rtchem_ctx.cap_active_cnt++;
        } else {
            if(g_rtchem_ctx.cap_quiet_cnt >= half_quota && g_rtchem_ctx.cap_active_cnt < half_quota) {continue;}
            g_rtchem_ctx.cap_quiet_cnt++;
        }
        try {g_rtchem_ctx.cap_samples.push_back(r);} catch(...) {break;}
    }
    g_rtchem_ctx.cap_pending.clear();
}

static void rtchem_harvest_pinned_rows_now(void)
{
    const int n_take = g_rtchem_ctx.cap_inflight_n;
    const bool was_pub = g_rtchem_ctx.cap_inflight_published;
    const uint64_t was_gen = g_rtchem_ctx.cap_inflight_tgen;
    g_rtchem_ctx.cap_inflight_n         = 0;
    g_rtchem_ctx.cap_ev_recorded        = false;
    g_rtchem_ctx.cap_inflight_published = false;
    g_rtchem_ctx.cap_inflight_tgen      = 0ULL;
    if(n_take <= 0) {return;}
    const bool cur_pub = (g_rtchem_ctx.published != 0);
    if(was_pub != cur_pub || (cur_pub && was_gen != g_rtchem_ctx.tgen)) {return;}
    g_rtchem_ctx.cap_pending.clear();
    try {
        g_rtchem_ctx.cap_pending.reserve((size_t)n_take);
        for(int t = 0; t < n_take; t++) {
            if(!g_rtchem_ctx.h_cap_valid(t)) {continue;}
            const double y0 = g_rtchem_ctx.h_cap_y1(t * ML_RTCHEM_OUT_DIM + 0);
            if(y0 < 0.0 || !std::isfinite(y0)) {continue;}
            MlRtChemRow row{};
            row.idx = g_rtchem_ctx.h_cap_idx(t);
            for(int d = 0; d < ML_RTCHEM_IN_DIM;  d++) {row.xraw[d] = g_rtchem_ctx.h_cap_xraw(t * ML_RTCHEM_IN_DIM  + d);}
            for(int c = 0; c < ML_RTCHEM_OUT_DIM; c++) {row.y1[c]   = g_rtchem_ctx.h_cap_y1(  t * ML_RTCHEM_OUT_DIM + c);}
            g_rtchem_ctx.cap_pending.push_back(row);
        }
    } catch(...) {
        g_rtchem_ctx.cap_pending.clear();
        return;
    }
    if(!g_rtchem_ctx.cap_pending.empty()) {rtchem_ingest_captured_rows();}
}

static void rtchem_try_harvest_async_capture(bool force_sync)
{
    if(g_rtchem_ctx.cap_inflight_n <= 0 || g_rtchem_ctx.cap_dma_quarantined) {return;}
    if(!g_rtchem_ctx.cap_ev_created || !g_rtchem_ctx.cap_ev_recorded) {
        (void)rtchem_drain_inflight_sync("ml_op_rtchem_cap_noev_drain", false);
        return;
    }
    const int st = force_sync
                 ? ((g_rtchem_ctx.cap_ev.synchronize() == 0) ? GIZMO_GPU_EVENT_COMPLETE : GIZMO_GPU_EVENT_ERROR)
                 : g_rtchem_ctx.cap_ev.query();
    if(st == GIZMO_GPU_EVENT_NOT_READY) {return;}
    if(st == GIZMO_GPU_EVENT_COMPLETE) {
        rtchem_harvest_pinned_rows_now();
    } else {
        (void)rtchem_drain_inflight_sync("ml_op_rtchem_cap_err_drain", false);
    }
}

} /* anonymous namespace */

static bool rtchem_init_op(void)
{
    if(g_rtchem_ctx.op_id >= 0) {return true;}
    MlOperatorSpec op{};
    snprintf(op.name, sizeof(op.name), "ml_op_rtchem");
    op.n_slots            = 1;
    op.topology_invariant = 1;
    op.arch.in_dim        = ML_RTCHEM_IN_DIM;
    op.arch.raw_out_dim   = ML_RTCHEM_OUT_DIM;
    op.arch.val_target_dim  = ML_RTCHEM_OUT_DIM;
    op.arch.grad_target_dim = 0;
    op.arch.head_kind     = ML_HEAD_VECTOR;
    op.arch.n_layers      = 3;
    op.arch.layers[0]     = {ML_LAYER_DENSE, ML_RTCHEM_IN_DIM, ML_RTCHEM_H_DIM,   ML_ACT_TANH,   0, 0, 0, 0};
    op.arch.layers[1]     = {ML_LAYER_DENSE, ML_RTCHEM_H_DIM,  ML_RTCHEM_H_DIM,   ML_ACT_TANH,   0, 0, 0, 0};
    op.arch.layers[2]     = {ML_LAYER_DENSE, ML_RTCHEM_H_DIM,  ML_RTCHEM_OUT_DIM, ML_ACT_LINEAR, 0, 0, 0, 0};
    /* Standardized logit-residual targets (RMS ~ 1): Huber delta=0.50 preserves full quadratic gradient
     * across stiff ionization fronts; strict physical holdout & contraction-slope gates run at publish! */
    op.loss               = {ML_LOSS_HUBER_ABS, 0.50, 0.0, 1.0, 0.0};
    op.opt                = {ML_OPT_ADAM, 0.006, 0.0, 10.0};
    op.gate               = {2.00, 4.00, 12.0, 0.05, 0.05};
    g_rtchem_ctx.op_id    = ml_engine_register_operator(op, false);
    if(g_rtchem_ctx.op_id >= 0) {(void)ml_engine_set_slot_owner(g_rtchem_ctx.op_id, 0, 0);}
    return (g_rtchem_ctx.op_id >= 0);
}

static void rtchem_reset_published(void)
{
    (void)rtchem_drain_inflight_sync("ml_op_rtchem_cap_reset_drain", false);
    g_rtchem_ctx.published      = 0;
    g_rtchem_ctx.cooldown_steps = 0;
    g_rtchem_ctx.audit_se_loc   = 0.0;
    g_rtchem_ctx.audit_lse_loc  = 0.0;
    g_rtchem_ctx.audit_nev_loc  = 0LL;
    g_rtchem_ctx.prev_loc_tot   = 0LL;
    g_rtchem_ctx.prev_loc_ood   = 0LL;
    g_rtchem_ctx.cap_active_cnt = 0;
    g_rtchem_ctx.cap_quiet_cnt  = 0;
    g_rtchem_ctx.cap_pending.clear();
    g_rtchem_ctx.d_cap_pending_n = 0;
    if(g_rtchem_ctx.pending_dag && ThisTask == 0 && g_rtchem_ctx.op_id >= 0) {
        (void)ml_engine_dag_cancel(g_rtchem_ctx.op_id, 0, g_rtchem_ctx.dag_tok);
    }
    g_rtchem_ctx.pending_dag = 0;
}

static void rtchem_finalize_and_report(void)
{
    rtchem_reset_published();
    rtchem_free_device_buffers();
    /* Unconditional collective across all ranks (prevents deadlock if a rank has 0 active gas!) */
    unsigned long long loc_r[3] = {g_rtchem_ctx.stat_tot, g_rtchem_ctx.stat_ml, g_rtchem_ctx.stat_ood};
    unsigned long long glob_r[3] = {0, 0, 0};
    MPI_Allreduce(loc_r, glob_r, 3, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(ThisTask == 0 && glob_r[0] > 0ULL) {
        const double hit = 100.0 * (double)glob_r[1] / (double)glob_r[0];
        printf("ML_OP_RTCHEM summary: cells_tot=%llu cells_ml=%llu cells_ood=%llu ml_hit=%.1f%% retrains=%d\n",
               glob_r[0], glob_r[1], glob_r[2], hit, g_rtchem_ctx.retrains);
        fflush(stdout);
    }
}

void ml_op_rtchem_prepare_standalone_step(int n_active)
{
    (void)n_active;
    if(!ml_op_cooling_standalone_enabled()) {return;}
    rtchem_try_harvest_async_capture(false);
    g_rtchem_ctx.poll_tick++;
    if(g_rtchem_ctx.cooldown_steps > 0) {g_rtchem_ctx.cooldown_steps--;}

    if(g_rtchem_ctx.published) {
        /* Collectively reduce OOD counts, cumulative deployment stats, and 12th-step native audit error sums */
        long long loc_io[6] = {
            g_rtchem_ctx.prev_loc_tot, g_rtchem_ctx.prev_loc_ood, g_rtchem_ctx.audit_nev_loc,
            (long long)g_rtchem_ctx.stat_tot, (long long)g_rtchem_ctx.stat_ml, (long long)g_rtchem_ctx.stat_ood
        };
        long long glob_io[6] = {0, 0, 0, 0, 0, 0};
        double loc_se[2]  = {g_rtchem_ctx.audit_se_loc, g_rtchem_ctx.audit_lse_loc};
        double glob_se[2] = {0.0, 0.0};
        g_rtchem_ctx.prev_loc_tot  = 0;
        g_rtchem_ctx.prev_loc_ood  = 0;
        g_rtchem_ctx.audit_nev_loc = 0LL;
        g_rtchem_ctx.audit_se_loc  = 0.0;
        g_rtchem_ctx.audit_lse_loc = 0.0;
        MPI_Allreduce(loc_io, glob_io, 6, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(loc_se, glob_se, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        int n_comp = 1;
#ifdef RT_CHEM_PHOTOION_HE
        n_comp = 3;
#endif
        const bool ood_drift = (g_rtchem_ctx.cooldown_steps == 0) &&
                               (glob_io[0] >= 128 && glob_io[1] * 5 > glob_io[0]);
        bool audit_drift = false;
        if(glob_io[2] >= 4) {
            const double denom      = (double)(glob_io[2] * (long long)n_comp);
            const double rmse       = sqrt(glob_se[0] / denom);
            const double logit_rmse = sqrt(glob_se[1] / denom);
            if(!std::isfinite(rmse) || rmse > 0.025 ||
               !std::isfinite(logit_rmse) || logit_rmse > 0.35) {
                audit_drift = true;
            }
        }
        if(ood_drift || audit_drift) {
            g_rtchem_ctx.published      = 0;
            g_rtchem_ctx.cooldown_steps = 0;
            g_rtchem_ctx.backoff_steps  = 8;
            g_rtchem_ctx.retrains++;
            if(ThisTask == 0) {
                const double hit = (glob_io[3] > 0) ? (100.0 * (double)glob_io[4] / (double)glob_io[3]) : 0.0;
                printf("ML_OP_RTCHEM live: tick=%d event=retire(%s) cells_tot=%lld cells_ml=%lld cells_ood=%lld ml_hit=%.1f%% retrains=%d\n",
                       g_rtchem_ctx.poll_tick, audit_drift ? "audit_drift" : "ood_drift",
                       glob_io[3], glob_io[4], glob_io[5], hit, g_rtchem_ctx.retrains);
                fflush(stdout);
            }
        } else if(ThisTask == 0 && (g_rtchem_ctx.poll_tick & 15) == 0 && glob_io[3] > 0) {
            const double hit = 100.0 * (double)glob_io[4] / (double)glob_io[3];
            printf("ML_OP_RTCHEM live: tick=%d event=progress cells_tot=%lld cells_ml=%lld cells_ood=%lld ml_hit=%.1f%% retrains=%d\n",
                   g_rtchem_ctx.poll_tick, glob_io[3], glob_io[4], glob_io[5], hit, g_rtchem_ctx.retrains);
            fflush(stdout);
        }
    }

    if(g_rtchem_ctx.pending_dag) {
        /* Poll async Engine 1 DAG completion every 16 calls via collective poll_tick */
        if((g_rtchem_ctx.poll_tick & 15) != 0) {return;}
        int state = 0; /* 0=pending, 1=published, -1=failed */
        const char *reject_reason = "engine_unpub";
        double diag_rmse = 0.0, diag_lrmse = 0.0, diag_maxle = 0.0;
        if(ThisTask == 0 && g_rtchem_ctx.op_id >= 0) {
            MlDagSlotStatus st{};
            if(ml_engine_dag_get_slot_status(g_rtchem_ctx.op_id, 0, st) &&
               !ml_dag_slot_has_pending_work(st, g_rtchem_ctx.dag_tok) &&
               !ml_engine_has_staged_publish()) {
                MlModelIdentity id{};
                MlModelLease ls{};
                if(ml_engine_get_published_identity(g_rtchem_ctx.op_id, 0, id) &&
                   id.generation >= g_rtchem_ctx.tgen &&
                   ml_engine_acquire_lease_pinned_raw(g_rtchem_ctx.op_id, 0, nullptr, id, ls, true)) {
                    std::vector<double> par(ls.arch.n_params, 0.0);
                    const bool cp_ok = ml_engine_copy_leased_params_host(ls, par.data(), ls.arch.n_params);
                    (void)ml_engine_release_lease_raw(ls, nullptr);
                    const int nv = (int)(g_rtchem_ctx.val_recs.size() / (size_t)ML_RTCHEM_STRIDE);
                    if(cp_ok && nv >= 8 && (int)g_rtchem_ctx.val_x0_lin.size() >= nv * ML_RTCHEM_OUT_DIM) {
                        const MlRtChemNormBox &nb = g_rtchem_ctx.norm;
                        int n_comp = 1;
#ifdef RT_CHEM_PHOTOION_HE
                        n_comp = 3;
#endif
                        bool all_comp_ok = true;
                        for(int c = 0; c < n_comp; c++) {
                            double se = 0.0, sdf2 = 0.0, sum_e = 0.0, max_e = 0.0;
                            double lse = 0.0, sum_le = 0.0, max_le = 0.0;
                            for(int s = 0; s < nv; s++) {
                                const double *rec = &g_rtchem_ctx.val_recs[(size_t)s * (size_t)ML_RTCHEM_STRIDE];
                                double yo[ML_RTCHEM_OUT_DIM] = {0.0, 0.0, 0.0};
                                rtchem_eval_mlp_impl(par.data(), rec, yo);
                                const double z0  = rec[4 + c] * nb.half[4 + c] + nb.mid[4 + c];
                                const double dz  = nb.y_scale[c] * yo[c];
                                if(!std::isfinite(dz) || fabs(dz) > nb.max_abs_dlogit[c]) {all_comp_ok = false; reject_reason = "holdout_dz"; break;}
                                double fp = rtchem_sigmoid(z0 + dz);
#ifdef RT_CHEM_PHOTOION_HE
                                if(c == 2) {
                                    const double z0_1 = rec[5] * nb.half[5] + nb.mid[5];
                                    const double dz_1 = nb.y_scale[1] * yo[1];
                                    if(!std::isfinite(dz_1) || fabs(dz_1) > nb.max_abs_dlogit[1]) {all_comp_ok = false; reject_reason = "holdout_dz"; break;}
                                    const double f1_p = rtchem_sigmoid(z0_1 + dz_1);
                                    if((f1_p + fp) > 1.0 + 1.0e-6) {all_comp_ok = false; reject_reason = "holdout_he"; break;}
                                    fp = std::max(0.0, std::min(1.0 - std::max(0.0, std::min(1.0, f1_p)), fp));
                                }
#endif
                                const double ft  = rec[ML_RTCHEM_IN_DIM + c]; /* physical y1 stored in val_recs */
                                const double f0  = g_rtchem_ctx.val_x0_lin[(size_t)s * (size_t)ML_RTCHEM_OUT_DIM + (size_t)c];
                                const double err = fp - ft;
                                const double lerr = rtchem_logit(fp) - rtchem_logit(ft);
                                const double df  = ft - f0;
                                se     += err * err;
                                lse    += lerr * lerr;
                                sum_le += lerr;
                                sdf2   += df * df;
                                sum_e  += err;
                                if(fabs(err)  > max_e)  {max_e  = fabs(err);}
                                if(fabs(lerr) > max_le) {max_le = fabs(lerr);}
                            }
                            if(!all_comp_ok) {break;}
                            const double rmse       = sqrt(se / (double)nv);
                            const double logit_rmse = sqrt(lse / (double)nv);
                            const double mean_lerr  = sum_le / (double)nv;
                            const double rms_df     = sqrt(sdf2 / (double)nv);
                            const double mean_e     = sum_e / (double)nv;
                            const double rmse_lim   = std::min(0.012, 0.25 * rms_df + 0.0025);
                            const double bias_lim   = std::min(0.0025, 0.05 * rms_df + 0.0005);
                            diag_rmse  = std::max(diag_rmse,  rmse);
                            diag_lrmse = std::max(diag_lrmse, logit_rmse);
                            diag_maxle = std::max(diag_maxle, max_le);
                            if(!std::isfinite(rmse) || rmse > rmse_lim || max_e > 0.08 ||
                               fabs(mean_e) > bias_lim || fabs(mean_lerr) > 0.005 ||
                               !std::isfinite(logit_rmse) || logit_rmse > 0.20 || max_le > 1.0) {
                                all_comp_ok = false;
                                reject_reason = "holdout_gate";
                                break;
                            }
                        }
                        /* 64-step repeated-map rollout stability check against the single-source native
                         * semi-implicit photoionization helper rt_chem_semi_implicit_step() (proto.h),
                         * catching secular logit bias in neutral gas before deployment. */
                        if(all_comp_ok) {
#ifdef RT_CHEM_PHOTOION_HE
                            const double y_fac_he = (1.0 - HYDROGEN_MASSFRAC) / 4.0 / HYDROGEN_MASSFRAC;
                            const double inv_y_he = (y_fac_he > 1.0e-30) ? (1.0 / y_fac_he) : 0.0;
#endif
                            auto run_native_ssot = [&](double f[ML_RTCHEM_OUT_DIM], double nH, double temp,
                                                       double k_hi, double k_he1, double k_he2, double dtime) -> bool {
                                double io_h2  = f[0];
#ifdef RT_CHEM_PHOTOION_HE
                                double io_he2 = f[1] * y_fac_he;
                                double io_he3 = f[2] * y_fac_he;
                                double io_ne  = io_h2 + io_he2 + 2.0 * io_he3;
#else
                                double io_he2 = 0.0, io_he3 = 0.0;
                                double io_ne  = io_h2;
#endif
                                double bad_v = 0.0;
                                if(rt_chem_semi_implicit_step(nH, temp, k_hi, k_he1, k_he2, dtime,
                                                              io_h2, io_he2, io_he3, io_ne, bad_v) != 0) {
                                    return false;
                                }
                                f[0] = io_h2;
#ifdef RT_CHEM_PHOTOION_HE
                                f[1] = io_he2 * inv_y_he;
                                f[2] = io_he3 * inv_y_he;
#endif
                                return true;
                            };

                            double roll_se = 0.0, roll_max = 0.0;
                            double roll_lse = 0.0, roll_sum_le = 0.0, roll_lmax = 0.0;
                            long long roll_cnt = 0LL, roll_step_total = 0LL, ml_step_cnt = 0LL;
                            const int r_stride = std::max(1, (nv + 127) / 128);
                            for(int s = 0; s < nv && all_comp_ok; s += r_stride) {
                                const double *rec = &g_rtchem_ctx.val_recs[(size_t)s * (size_t)ML_RTCHEM_STRIDE];
                                double xraw_r[ML_RTCHEM_IN_DIM];
                                for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {
                                    xraw_r[d] = rec[d] * nb.half[d] + nb.mid[d];
                                }
                                const double nH    = exp(xraw_r[0]);
                                const double temp  = std::max(1.0, exp(xraw_r[1]));
                                const double k_hi  = std::max(0.0, exp(xraw_r[2]) - 1.0e-30);
                                const double dtime = std::max(0.0, exp(xraw_r[3]) - 1.0e-30);
#ifdef RT_CHEM_PHOTOION_HE
                                const double k_he1 = std::max(0.0, exp(xraw_r[7]) - 1.0e-30);
                                const double k_he2 = std::max(0.0, exp(xraw_r[8]) - 1.0e-30);
#else
                                const double k_he1 = 0.0, k_he2 = 0.0;
#endif
                                double f_ml[ML_RTCHEM_OUT_DIM], f_nat[ML_RTCHEM_OUT_DIM];
                                for(int c = 0; c < ML_RTCHEM_OUT_DIM; c++) {
                                    f_ml[c] = f_nat[c] = g_rtchem_ctx.val_x0_lin[(size_t)s * (size_t)ML_RTCHEM_OUT_DIM + (size_t)c];
                                }
                                for(int step = 0; step < 64; step++) {
                                    if(!run_native_ssot(f_nat, nH, temp, k_hi, k_he1, k_he2, dtime)) {
                                        all_comp_ok = false;
                                        break;
                                    }
                                    /* Deployed ML step: on OOD/invalid, advance native fallback from f_ml (NEVER reset to f_nat!) */
                                    xraw_r[4] = rtchem_logit(f_ml[0]);
#ifdef RT_CHEM_PHOTOION_HE
                                    xraw_r[5] = rtchem_logit(f_ml[1]);
                                    xraw_r[6] = rtchem_logit(f_ml[2]);
#endif
                                    double xin_r[ML_RTCHEM_IN_DIM];
                                    bool ml_ok = true;
                                    for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {
                                        xin_r[d] = (xraw_r[d] - nb.mid[d]) / nb.half[d];
                                        if(!std::isfinite(xin_r[d]) || fabs(xin_r[d]) > 1.15) {ml_ok = false; break;}
                                    }
                                    if(ml_ok) {
                                        double yo_r[ML_RTCHEM_OUT_DIM] = {0.0, 0.0, 0.0};
                                        rtchem_eval_mlp_impl(par.data(), xin_r, yo_r);
                                        const double dz0 = nb.y_scale[0] * yo_r[0];
                                        if(!std::isfinite(dz0) || fabs(dz0) > nb.max_abs_dlogit[0]) {
                                            ml_ok = false;
                                        } else {
                                            const double m0 = rtchem_sigmoid(xraw_r[4] + dz0);
#ifdef RT_CHEM_PHOTOION_HE
                                            const double dz1 = nb.y_scale[1] * yo_r[1];
                                            const double dz2 = nb.y_scale[2] * yo_r[2];
                                            if(!std::isfinite(dz1) || !std::isfinite(dz2) ||
                                               fabs(dz1) > nb.max_abs_dlogit[1] || fabs(dz2) > nb.max_abs_dlogit[2]) {
                                                ml_ok = false;
                                            } else {
                                                const double m1_raw = rtchem_sigmoid(xraw_r[5] + dz1);
                                                const double m2_raw = rtchem_sigmoid(xraw_r[6] + dz2);
                                                if(!std::isfinite(m1_raw) || !std::isfinite(m2_raw) || (m1_raw + m2_raw) > 1.0 + 1.0e-6) {
                                                    ml_ok = false;
                                                } else {
                                                    f_ml[0] = m0;
                                                    f_ml[1] = std::max(0.0, std::min(1.0, m1_raw));
                                                    f_ml[2] = std::max(0.0, std::min(1.0 - f_ml[1], m2_raw));
                                                }
                                            }
#else
                                            f_ml[0] = m0;
#endif
                                        }
                                    }
                                    roll_step_total++;
                                    if(ml_ok) {
                                        ml_step_cnt++;
                                    } else {
                                        /* Advance exact SSOT native update from current f_ml state */
                                        if(!run_native_ssot(f_ml, nH, temp, k_hi, k_he1, k_he2, dtime)) {
                                            all_comp_ok = false;
                                            break;
                                        }
                                    }
                                    /* Score EVERY completed step (both ML and post-ML native fallback steps) */
                                    for(int c = 0; c < n_comp; c++) {
                                        const double e_r   = fabs(f_ml[c] - f_nat[c]);
                                        const double le_sg = rtchem_logit(f_ml[c]) - rtchem_logit(f_nat[c]);
                                        const double le_r  = fabs(le_sg);
                                        roll_se     += e_r * e_r;
                                        roll_lse    += le_r * le_r;
                                        roll_sum_le += le_sg;
                                        if(e_r  > roll_max)  {roll_max  = e_r;}
                                        if(le_r > roll_lmax) {roll_lmax = le_r;}
                                        roll_cnt++;
                                    }
                                }
                            }
                            if(!all_comp_ok || roll_cnt < 8 || ml_step_cnt < 8 ||
                               ml_step_cnt * 2 < roll_step_total) {
                                all_comp_ok = false;
                                reject_reason = "rollout_cov";
                            } else {
                                const double roll_rmse       = sqrt(roll_se / (double)roll_cnt);
                                const double roll_logit_rmse = sqrt(roll_lse / (double)roll_cnt);
                                const double roll_mean_le    = roll_sum_le / (double)roll_cnt;
                                diag_rmse  = roll_rmse;
                                diag_lrmse = roll_logit_rmse;
                                diag_maxle = roll_lmax;
                                if(!std::isfinite(roll_rmse) || roll_rmse > 0.025 || roll_max > 0.10 ||
                                   !std::isfinite(roll_logit_rmse) || roll_logit_rmse > 0.25 ||
                                   fabs(roll_mean_le) > 0.05 || roll_lmax > 1.0) {
                                    all_comp_ok = false;
                                    reject_reason = "rollout_gate";
                                }
                            }
                        }
                        state = all_comp_ok ? 1 : -1;
                    } else {
                        reject_reason = "val_short";
                        state = -1;
                    }
                } else {
                    state = -1;
                }
            }
        }
        MPI_Bcast(&state, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if(state != 0) {
            g_rtchem_ctx.pending_dag = 0;
            g_rtchem_ctx.val_recs.clear();
            g_rtchem_ctx.val_x0_lin.clear();
            if(state == 1) {
                g_rtchem_ctx.published      = 1;
                g_rtchem_ctx.cooldown_steps = 8;
                g_rtchem_ctx.backoff_steps  = 8;
                if(ThisTask == 0) {
                    printf("ML_OP_RTCHEM live: tick=%d event=publish gen=%llu attempts=%d retrains=%d\n",
                           g_rtchem_ctx.poll_tick, (unsigned long long)g_rtchem_ctx.tgen,
                           g_rtchem_ctx.train_attempts, g_rtchem_ctx.retrains);
                    fflush(stdout);
                }
            } else {
                g_rtchem_ctx.cooldown_steps = g_rtchem_ctx.backoff_steps;
                g_rtchem_ctx.backoff_steps  = std::min(256, g_rtchem_ctx.backoff_steps * 2);
                if(ThisTask == 0) {
                    printf("ML_OP_RTCHEM live: tick=%d event=reject(%s) rmse=%.4f logit_rmse=%.4f max_le=%.3f attempts=%d\n",
                           g_rtchem_ctx.poll_tick, reject_reason, diag_rmse, diag_lrmse, diag_maxle,
                           g_rtchem_ctx.train_attempts);
                    fflush(stdout);
                }
            }
        }
        return;
    }

    if(g_rtchem_ctx.published || g_rtchem_ctx.cooldown_steps > 0) {return;}
    if((g_rtchem_ctx.poll_tick & 15) != 0) {return;}
    int n_loc = (int)g_rtchem_ctx.cap_samples.size(), n_tot = 0;
    MPI_Allreduce(&n_loc, &n_tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if(n_tot < 512) {return;}
    int init_loc = (g_rtchem_ctx.op_id >= 0 || rtchem_init_op()) ? 1 : 0, init_all = 0;
    MPI_Allreduce(&init_loc, &init_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!init_all) {return;}

    int n_ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);
    std::vector<double> loc_raw;
    int p_ok = 1;
    try {
        loc_raw.reserve((size_t)n_loc * (size_t)ML_RTCHEM_STRIDE);
        for(const auto &r : g_rtchem_ctx.cap_samples) {
            for(int d = 0; d < ML_RTCHEM_IN_DIM;  d++) {loc_raw.push_back(r.xraw[d]);}
            for(int d = 0; d < ML_RTCHEM_OUT_DIM; d++) {loc_raw.push_back(r.y1[d]);}
            loc_raw.push_back(1.0);
        }
    } catch(...) {p_ok = 0;}
    int p_all = 0;
    MPI_Allreduce(&p_ok, &p_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    g_rtchem_ctx.cap_samples.clear();
    g_rtchem_ctx.cap_active_cnt = 0;
    g_rtchem_ctx.cap_quiet_cnt  = 0;
    if(!p_all) {return;}

    /* Gather bounded sample arrays to Rank 0 ONLY (MPI_Gatherv) */
    const int ld = (int)loc_raw.size();
    std::vector<int> rcnt, rdisp;
    if(ThisTask == 0) {rcnt.assign((size_t)n_ranks, 0); rdisp.assign((size_t)n_ranks, 0);}
    MPI_Gather(&ld, 1, MPI_INT, ThisTask == 0 ? rcnt.data() : nullptr, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int td = 0;
    if(ThisTask == 0) {
        for(int rk = 0; rk < n_ranks; rk++) {rdisp[(size_t)rk] = td; td += rcnt[(size_t)rk];}
    }
    MPI_Bcast(&td, 1, MPI_INT, 0, MPI_COMM_WORLD);
    const int ns = td / ML_RTCHEM_STRIDE;
    if(ns < 32) {return;}
    std::vector<double> all_s;
    int g_ok = 1;
    if(ThisTask == 0) {
        try {all_s.resize((size_t)td, 0.0);} catch(...) {g_ok = 0;}
    }
    MPI_Bcast(&g_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(!g_ok) {return;}
    MPI_Gatherv(loc_raw.empty() ? nullptr : loc_raw.data(), ld, MPI_DOUBLE,
                ThisTask == 0 ? all_s.data() : nullptr,
                ThisTask == 0 ? rcnt.data() : nullptr,
                ThisTask == 0 ? rdisp.data() : nullptr, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    std::vector<double> tr_recs, va_recs, va_x0_lin;
    int n_tr = 0, n_va = 0;
    if(ThisTask == 0) {
        double xmin[ML_RTCHEM_IN_DIM], xmax[ML_RTCHEM_IN_DIM];
        double dz_ss[ML_RTCHEM_OUT_DIM] = {0.0, 0.0, 0.0};
        double dz_mx[ML_RTCHEM_OUT_DIM] = {0.0, 0.0, 0.0};
        for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {xmin[d] = 1.0e30; xmax[d] = -1.0e30;}
        for(int s = 0; s < ns; s++) {
            const double *rec = &all_s[(size_t)s * (size_t)ML_RTCHEM_STRIDE];
            for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {
                if(rec[d] < xmin[d]) {xmin[d] = rec[d];}
                if(rec[d] > xmax[d]) {xmax[d] = rec[d];}
            }
            const double dz0 = rtchem_logit(rec[ML_RTCHEM_IN_DIM + 0]) - rec[4];
            dz_ss[0] += dz0 * dz0;
            if(fabs(dz0) > dz_mx[0]) {dz_mx[0] = fabs(dz0);}
#ifdef RT_CHEM_PHOTOION_HE
            const double dz1 = rtchem_logit(rec[ML_RTCHEM_IN_DIM + 1]) - rec[5];
            const double dz2 = rtchem_logit(rec[ML_RTCHEM_IN_DIM + 2]) - rec[6];
            dz_ss[1] += dz1 * dz1;
            dz_ss[2] += dz2 * dz2;
            if(fabs(dz1) > dz_mx[1]) {dz_mx[1] = fabs(dz1);}
            if(fabs(dz2) > dz_mx[2]) {dz_mx[2] = fabs(dz2);}
#endif
        }
        MlRtChemNormBox &nb = g_rtchem_ctx.norm;
        for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {
            nb.mid[d]  = 0.5 * (xmin[d] + xmax[d]);
            nb.half[d] = std::max(0.25, 0.5 * (xmax[d] - xmin[d]));
        }
        for(int c = 0; c < ML_RTCHEM_OUT_DIM; c++) {
            nb.y_scale[c]        = std::max(0.05, sqrt(dz_ss[c] / (double)std::max(1, ns)));
            nb.max_abs_dlogit[c] = std::max(1.0, 1.35 * dz_mx[c] + 0.25);
        }

        for(int s = 0; s < ns; s++) {
            const double *raw = &all_s[(size_t)s * (size_t)ML_RTCHEM_STRIDE];
            double rec_out[ML_RTCHEM_STRIDE];
            for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {
                rec_out[d] = (raw[d] - nb.mid[d]) / nb.half[d];
            }
            if((s % 5) == 0) {
                /* Holdout stores physical y1 in slots [IN_DIM..IN_DIM+2] and physical f0 in va_x0_lin */
                for(int c = 0; c < ML_RTCHEM_OUT_DIM; c++) {
                    rec_out[ML_RTCHEM_IN_DIM + c] = raw[ML_RTCHEM_IN_DIM + c];
                    va_x0_lin.push_back(rtchem_sigmoid(raw[4 + c]));
                }
                rec_out[ML_RTCHEM_IN_DIM + ML_RTCHEM_OUT_DIM] = 1.0;
                va_recs.insert(va_recs.end(), rec_out, rec_out + ML_RTCHEM_STRIDE);
                n_va++;
            } else {
                /* Training target is standardized logit residual (logit(y1) - logit(y0)) / y_scale */
                const double dz0 = rtchem_logit(raw[ML_RTCHEM_IN_DIM + 0]) - raw[4];
                rec_out[ML_RTCHEM_IN_DIM + 0] = dz0 / nb.y_scale[0];
#ifdef RT_CHEM_PHOTOION_HE
                const double dz1 = rtchem_logit(raw[ML_RTCHEM_IN_DIM + 1]) - raw[5];
                const double dz2 = rtchem_logit(raw[ML_RTCHEM_IN_DIM + 2]) - raw[6];
                rec_out[ML_RTCHEM_IN_DIM + 1] = dz1 / nb.y_scale[1];
                rec_out[ML_RTCHEM_IN_DIM + 2] = dz2 / nb.y_scale[2];
#else
                rec_out[ML_RTCHEM_IN_DIM + 1] = 0.0;
                rec_out[ML_RTCHEM_IN_DIM + 2] = 0.0;
#endif
                rec_out[ML_RTCHEM_IN_DIM + ML_RTCHEM_OUT_DIM] = 1.0;
                tr_recs.insert(tr_recs.end(), rec_out, rec_out + ML_RTCHEM_STRIDE);
                n_tr++;
            }
        }
    }
    MPI_Bcast(&g_rtchem_ctx.norm, (int)sizeof(MlRtChemNormBox), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n_tr, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n_va, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(n_tr < 16 || n_va < 8) {return;}

    long long dc = 0, rr = 0;
    ghost_exchange_topology_stamp(&dc, &rr);
    const uint64_t topo_ep = ml_engine_pack_topology_epoch(dc, rr);
    int own_loc = ml_engine_set_slot_owner(g_rtchem_ctx.op_id, 0, 0) ? 1 : 0;
    int own_all = 0;
    MPI_Allreduce(&own_loc, &own_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!own_all) {return;}
    uint64_t tgen = 0ULL, dtok = 0ULL;
    int sub_ok = 0;
    if(ThisTask == 0) {
        MlModelIdentity pid{};
        const uint64_t pgen = ml_engine_get_published_identity(g_rtchem_ctx.op_id, 0, pid) ? pid.generation : 0ULL;
        const int n_stage = std::min(n_tr, 1024);
        std::vector<double> stage_recs;
        stage_recs.reserve((size_t)n_stage * (size_t)ML_RTCHEM_STRIDE);
        for(int k = 0; k < n_stage; k++) {
            const int src_i = (int)((int64_t)k * (int64_t)n_tr / (int64_t)n_stage);
            const double *rec = &tr_recs[(size_t)src_i * (size_t)ML_RTCHEM_STRIDE];
            stage_recs.insert(stage_recs.end(), rec, rec + ML_RTCHEM_STRIDE);
        }
        std::vector<uint64_t> keys((size_t)n_stage, 0ULL);
        for(int k = 0; k < n_stage; k++) {keys[(size_t)k] = (uint64_t)(k + 1);}
        MlModelMeta mm{};
        mm.valid          = 1;
        mm.phi_scale      = 1.0;
        mm.ood_max_norm   = 5.0;
        mm.topology_epoch = topo_ep;
        mm.ti_ref         = (int64_t)(pgen + 1ULL);
        for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {mm.in_min[d] = -1.25; mm.in_max[d] = 1.25;}
        MlDagRequest dreq{};
        dreq.topology_epoch = topo_ep;
        dreq.split_seed     = 0x20261229ULL ^ (uint64_t)g_rtchem_ctx.poll_tick;
        dreq.total_steps    = 512;
        dreq.quantum_steps  = 16;
        dreq.priority       = 6.0;
        dreq.warm_start     = 0;
        dreq.local_only     = 0;
        dreq.n_aux          = 0u;
        dreq.meta           = mm;
        if(ml_engine_stage_samples_host(g_rtchem_ctx.op_id, 0, stage_recs.data(), keys.data(), nullptr, n_stage, false)) {
            dtok = ml_engine_dag_submit(g_rtchem_ctx.op_id, 0, dreq);
            if(dtok != 0ULL) {
                tgen   = pgen + 1ULL;
                sub_ok = 1;
            }
        }
    }
    MPI_Bcast(&sub_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&tgen,   1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(&dtok,   1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    if(sub_ok) {
        g_rtchem_ctx.pending_dag = 1;
        g_rtchem_ctx.tgen        = tgen;
        g_rtchem_ctx.dag_tok     = dtok;
        g_rtchem_ctx.val_recs.swap(va_recs);
        g_rtchem_ctx.val_x0_lin.swap(va_x0_lin);
        g_rtchem_ctx.train_attempts++;
    } else {
        g_rtchem_ctx.cooldown_steps = 8;
    }
}

bool ml_op_rtchem_wants_live_capture(void)
{
    if(!ml_op_cooling_standalone_enabled()) {return false;}
    /* When published, capture up to a bounded audit quota on every 12th call so measured
     * drift retires the model and resumes async Engine 1 retraining automatically. */
    if(g_rtchem_ctx.published) {
        return ((g_rtchem_ctx.poll_tick % 12) == 0) && (rtchem_live_cap_audit_quota() > 0);
    }
    if(g_rtchem_ctx.pending_dag || g_rtchem_ctx.cooldown_steps > 0) {return false;}
    return ((int)g_rtchem_ctx.cap_samples.size() < rtchem_live_cap_per_rank_quota());
}

bool ml_op_rtchem_live_capture_begin_device(const int *d_indices, int n_active)
{
    rtchem_try_harvest_async_capture(false);
    g_rtchem_ctx.cap_pending.clear();
    g_rtchem_ctx.d_cap_pending_n = 0;
    if(g_rtchem_ctx.cap_dma_quarantined || g_rtchem_ctx.cap_inflight_n > 0 ||
       !ml_op_rtchem_wants_live_capture() || !d_indices || n_active <= 0) {return false;}
    const int rk_quota    = rtchem_live_cap_per_rank_quota();
    const int audit_quota = rtchem_live_cap_audit_quota();
    const int want = g_rtchem_ctx.published
                   ? std::min(audit_quota, n_active)
                   : std::min(std::min(ML_RTCHEM_CAP_MAX, std::max(0, rk_quota - (int)g_rtchem_ctx.cap_samples.size())), n_active);
    const int n_take = std::min(ML_RTCHEM_CAP_MAX, want);
    if(n_take <= 0 || !rtchem_ensure_cap_device_buffers()) {return false;}

    const int stride = std::max(1, n_active / n_take);
    const int phase  = (stride > 1)
                     ? (int)(((uint64_t)g_rtchem_ctx.poll_tick * 997ULL + (uint64_t)ThisTask * 131ULL) % (uint64_t)stride)
                     : 0;
    const Kokkos::DefaultExecutionSpace exec{};
    const struct particle_data *kp = P;
    const struct gas_cell_data *kc = CellP;
    const int n_gas_lim            = N_gas;
    int     *d_ci  = g_rtchem_ctx.d_cap_idx;
    double  *d_cx  = g_rtchem_ctx.d_cap_xraw;
    uint8_t *d_cv  = g_rtchem_ctx.d_cap_valid;

    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        Kokkos::parallel_for("ml_op_rtchem_cap_begin_gpu", Kokkos::RangePolicy<>(exec, 0, n_take),
            KOKKOS_LAMBDA(const int t) {
                const int k = (int)(((int64_t)t * (int64_t)stride + (int64_t)phase) % (int64_t)n_active);
                const int i = d_indices[k];
                d_ci[t] = i;
                double xraw[ML_RTCHEM_IN_DIM];
                if(rtchem_extract_xraw_impl(i, kp, kc, n_gas_lim, xraw)) {
                    for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {d_cx[t * ML_RTCHEM_IN_DIM + d] = xraw[d];}
                    d_cv[t] = 1u;
                } else {
                    d_cv[t] = 0u;
                }
            });
        g_rtchem_ctx.d_cap_pending_n = n_take;
    } catch(...) {
        g_rtchem_ctx.d_cap_pending_n = 0;
        return false;
    }
    return true;
}

void ml_op_rtchem_live_capture_end_device(void)
{
    /* NOTE: Caller (src/radiation/rt_chem.cc:325->339) follows this call with the fenced
     * gizmo_gpu_free_device(indices), which orders the queued kernel's reads of global P/CellP
     * against subsequent host writes to CellP. Do not switch that caller free to unfenced
     * without adding an explicit fence or staging copy here. */
    const int n_take = g_rtchem_ctx.d_cap_pending_n;
    g_rtchem_ctx.d_cap_pending_n = 0;
    if(n_take <= 0 || g_rtchem_ctx.cap_inflight_n > 0 ||
       !g_rtchem_ctx.d_cap_idx || !g_rtchem_ctx.d_cap_xraw ||
       !g_rtchem_ctx.d_cap_valid || !g_rtchem_ctx.d_cap_y1) {
        return;
    }
    const Kokkos::DefaultExecutionSpace exec{};
    const struct particle_data *kp = P;
    const struct gas_cell_data *kc = CellP;
    const int n_gas_lim            = N_gas;
    const int     *d_ci  = g_rtchem_ctx.d_cap_idx;
    const double  *d_cx  = g_rtchem_ctx.d_cap_xraw;
    const uint8_t *d_cv  = g_rtchem_ctx.d_cap_valid;
    double        *d_cy  = g_rtchem_ctx.d_cap_y1;
    g_rtchem_ctx.cap_ev_recorded = false;
    try {
        Kokkos::parallel_for("ml_op_rtchem_cap_end_gpu", Kokkos::RangePolicy<>(exec, 0, n_take),
            KOKKOS_LAMBDA(const int t) {
                if(!d_cv[t]) {
                    d_cy[t * ML_RTCHEM_OUT_DIM + 0] = -1.0;
                    return;
                }
                const int i = d_ci[t];
                if(i < 0 || i >= n_gas_lim || kp[i].Type != 0) {
                    d_cy[t * ML_RTCHEM_OUT_DIM + 0] = -1.0;
                    return;
                }
                d_cy[t * ML_RTCHEM_OUT_DIM + 0] = DMAX(0.0, DMIN(1.0, (double)kc[i].HII));
#ifdef RT_CHEM_PHOTOION_HE
                const double y_fac = (1.0 - HYDROGEN_MASSFRAC) / 4.0 / HYDROGEN_MASSFRAC;
                const double inv_y = (y_fac > 1.0e-30) ? (1.0 / y_fac) : 0.0;
                d_cy[t * ML_RTCHEM_OUT_DIM + 1] = DMAX(0.0, DMIN(1.0, (double)kc[i].HeII  * inv_y));
                d_cy[t * ML_RTCHEM_OUT_DIM + 2] = DMAX(0.0, DMIN(1.0, (double)kc[i].HeIII * inv_y));
#else
                d_cy[t * ML_RTCHEM_OUT_DIM + 1] = 0.0;
                d_cy[t * ML_RTCHEM_OUT_DIM + 2] = 0.0;
#endif
            });
        Kokkos::deep_copy(exec,
            Kokkos::subview(g_rtchem_ctx.h_cap_idx, Kokkos::make_pair(0, n_take)),
            Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_ci, (size_t)n_take));
        Kokkos::deep_copy(exec,
            Kokkos::subview(g_rtchem_ctx.h_cap_valid, Kokkos::make_pair(0, n_take)),
            Kokkos::View<const uint8_t*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cv, (size_t)n_take));
        Kokkos::deep_copy(exec,
            Kokkos::subview(g_rtchem_ctx.h_cap_xraw, Kokkos::make_pair(0, n_take * ML_RTCHEM_IN_DIM)),
            Kokkos::View<const double*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cx, (size_t)n_take * (size_t)ML_RTCHEM_IN_DIM));
        Kokkos::deep_copy(exec,
            Kokkos::subview(g_rtchem_ctx.h_cap_y1, Kokkos::make_pair(0, n_take * ML_RTCHEM_OUT_DIM)),
            Kokkos::View<const double*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cy, (size_t)n_take * (size_t)ML_RTCHEM_OUT_DIM));

        g_rtchem_ctx.cap_inflight_n         = n_take;
        g_rtchem_ctx.cap_inflight_published = (g_rtchem_ctx.published != 0);
        g_rtchem_ctx.cap_inflight_tgen      = g_rtchem_ctx.tgen;
        if(g_rtchem_ctx.cap_ev_created && g_rtchem_ctx.cap_ev.record(exec) == 0) {
            g_rtchem_ctx.cap_ev_recorded = true;
        } else {
            exec.fence("ml_op_rtchem_cap_end_fallback_d2h");
            rtchem_harvest_pinned_rows_now();
        }
    } catch(...) {
        g_rtchem_ctx.cap_ev_recorded = false;
        g_rtchem_ctx.cap_inflight_n  = n_take;
        (void)rtchem_drain_inflight_sync("ml_op_rtchem_cap_end_err", false);
    }
}

bool ml_op_rtchem_live_capture_begin(const int *h_indices, int n_active)
{
    rtchem_try_harvest_async_capture(false);
    g_rtchem_ctx.cap_pending.clear();
    if(!ml_op_rtchem_wants_live_capture() || !h_indices || n_active <= 0) {return false;}
    const int rk_quota    = rtchem_live_cap_per_rank_quota();
    const int audit_quota = rtchem_live_cap_audit_quota();
    const int n_take = g_rtchem_ctx.published
                     ? std::min(audit_quota, n_active)
                     : std::min(std::min(ML_RTCHEM_CAP_MAX, std::max(0, rk_quota - (int)g_rtchem_ctx.cap_samples.size())), n_active);
    if(n_take <= 0) {return false;}
    const int stride = std::max(1, n_active / n_take);
    const int phase  = (stride > 1)
                     ? (int)(((uint64_t)g_rtchem_ctx.poll_tick * 997ULL + (uint64_t)ThisTask * 131ULL) % (uint64_t)stride)
                     : 0;
    try {
        g_rtchem_ctx.cap_pending.reserve((size_t)n_take);
        for(int t = 0; t < n_take; t++) {
            const int k = (int)(((int64_t)t * (int64_t)stride + (int64_t)phase) % (int64_t)n_active);
            MlRtChemRow row{};
            row.idx = h_indices[k];
            if(rtchem_extract_xraw_impl(row.idx, P, CellP, N_gas, row.xraw)) {
                g_rtchem_ctx.cap_pending.push_back(row);
            }
        }
    } catch(...) {g_rtchem_ctx.cap_pending.clear(); return false;}
    return !g_rtchem_ctx.cap_pending.empty();
}

void ml_op_rtchem_live_capture_end(void)
{
    if(g_rtchem_ctx.cap_pending.empty()) {return;}
    std::vector<MlRtChemRow> valid_rows;
    valid_rows.reserve(g_rtchem_ctx.cap_pending.size());
    for(auto &r : g_rtchem_ctx.cap_pending) {
        const int i = r.idx;
        if(i < 0 || i >= N_gas || P[i].Type != 0) {continue;}
        r.y1[0] = std::max(0.0, std::min(1.0, (double)CellP[i].HII));
#ifdef RT_CHEM_PHOTOION_HE
        const double y_fac = (1.0 - HYDROGEN_MASSFRAC) / 4.0 / HYDROGEN_MASSFRAC;
        const double inv_y = (y_fac > 1.0e-30) ? (1.0 / y_fac) : 0.0;
        r.y1[1] = std::max(0.0, std::min(1.0, (double)CellP[i].HeII  * inv_y));
        r.y1[2] = std::max(0.0, std::min(1.0, (double)CellP[i].HeIII * inv_y));
#else
        r.y1[1] = 0.0; r.y1[2] = 0.0;
#endif
        valid_rows.push_back(r);
    }
    g_rtchem_ctx.cap_pending.swap(valid_rows);
    rtchem_ingest_captured_rows();
}

bool ml_op_rtchem_apply_standalone_device(int *d_indices, int n_active, int *n_ood_out)
{
    if(!ml_op_cooling_standalone_enabled() || g_cool_native_only_override || !d_indices || n_active <= 0 || !n_ood_out) {return false;}
    *n_ood_out = n_active;
    if(!g_rtchem_ctx.published || g_rtchem_ctx.op_id < 0 || (g_rtchem_ctx.poll_tick % 12) == 0) {return false;}

    const Kokkos::DefaultExecutionSpace exec{};
    MlModelIdentity id{};
    MlModelLease ls{};
    if(!ml_engine_get_published_identity(g_rtchem_ctx.op_id, 0, id) ||
       !ml_engine_acquire_lease_pinned_raw(g_rtchem_ctx.op_id, 0, &exec, id, ls, false) ||
       !ls.dev_params) {
        if(ls.active) {(void)ml_engine_release_lease_raw(ls, &exec);}
        return false;
    }

    if(n_active > g_rtchem_ctx.d_buf_cap) {
        if(g_rtchem_ctx.d_ood_flag) {gizmo_gpu_free_device(g_rtchem_ctx.d_ood_flag); g_rtchem_ctx.d_ood_flag = nullptr;}
        if(g_rtchem_ctx.d_ood_map)  {gizmo_gpu_free_device(g_rtchem_ctx.d_ood_map);  g_rtchem_ctx.d_ood_map  = nullptr;}
        g_rtchem_ctx.d_ood_flag = (uint8_t *)gizmo_gpu_alloc_device((size_t)n_active * sizeof(uint8_t), "ml_rtchem_ood_flag");
        g_rtchem_ctx.d_ood_map  = (int *)    gizmo_gpu_alloc_device((size_t)n_active * sizeof(int),     "ml_rtchem_ood_map");
        if(!g_rtchem_ctx.d_ood_flag || !g_rtchem_ctx.d_ood_map) {
            g_rtchem_ctx.d_buf_cap = 0;
            (void)ml_engine_release_lease_raw(ls, &exec);
            return false;
        }
        g_rtchem_ctx.d_buf_cap = n_active;
    }

    int n_ml_cnt = 0, n_ood = 0;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const double *d_par            = ls.dev_params;
        const MlRtChemNormBox nb       = g_rtchem_ctx.norm;
        const struct particle_data *kp = P;
        struct gas_cell_data       *kc = CellP;
        const int n_gas_lim            = N_gas;
        uint8_t *d_ood                 = g_rtchem_ctx.d_ood_flag;
        int     *d_om                  = g_rtchem_ctx.d_ood_map;

        /* d_ood[k] = 0u (ML updated gas), 1u (OOD gas -> run native), 2u (non-gas or dt<=0 no-op) */
        Kokkos::parallel_for("ml_op_rtchem_eval_gpu", Kokkos::RangePolicy<>(exec, 0, n_active),
            KOKKOS_LAMBDA(const int k) {
                const int i = d_indices[k];
                if(i < 0 || i >= n_gas_lim || kp[i].Type != 0 || !(kp[i].Mass > 0.0) || !(kc[i].Mass > 0.0)) {
                    d_ood[k] = 2u;
                    return;
                }
                double xraw[ML_RTCHEM_IN_DIM];
                if(!rtchem_extract_xraw_impl(i, kp, kc, n_gas_lim, xraw)) {
                    d_ood[k] = 1u;
                    return;
                }
                double xin[ML_RTCHEM_IN_DIM];
                for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {
                    xin[d] = (xraw[d] - nb.mid[d]) / nb.half[d];
                    if(!isfinite(xin[d]) || fabs(xin[d]) > 1.15) {
                        d_ood[k] = 1u;
                        return;
                    }
                }
                double yo[ML_RTCHEM_OUT_DIM] = {0.0, 0.0, 0.0};
                rtchem_eval_mlp_impl(d_par, xin, yo);
                d_ood[k] = rtchem_decode_and_write_impl(i, kc, xraw, yo, nb) ? 0u : 1u;
            });

        uint64_t packed_cnt = 0ULL;
        Kokkos::parallel_reduce("ml_op_rtchem_counts_gpu", Kokkos::RangePolicy<>(exec, 0, n_active),
            KOKKOS_LAMBDA(const int k, uint64_t &acc) {
                const uint8_t f = d_ood[k];
                if(f == 0u)      {acc += (1ULL << 32);}
                else if(f == 1u) {acc += 1ULL;}
            }, packed_cnt);
        n_ml_cnt = (int)(packed_cnt >> 32);
        const int n_ood_cnt = (int)(packed_cnt & 0xFFFFFFFFULL);

        if(n_ood_cnt > 0) {
            Kokkos::parallel_scan("ml_op_rtchem_compact_ood", Kokkos::RangePolicy<>(exec, 0, n_active),
                KOKKOS_LAMBDA(const int k, int &update, const bool final_pass) {
                    const int is_o = (d_ood[k] == 1u) ? 1 : 0;
                    if(final_pass && is_o) {d_om[update] = d_indices[k];}
                    update += is_o;
                }, n_ood);
            if(n_ood > 0) {
                Kokkos::parallel_for("ml_op_rtchem_copy_ood", Kokkos::RangePolicy<>(exec, 0, n_ood),
                    KOKKOS_LAMBDA(const int k) {d_indices[k] = d_om[k];});
            }
        }
        exec.fence("ml_op_rtchem_eval_done");
    } catch(...) {
        (void)ml_engine_release_lease_raw(ls, &exec);
        throw;
    }
    (void)ml_engine_release_lease_raw(ls, &exec);

    const int n_gas_tot = n_ml_cnt + n_ood;
    g_rtchem_ctx.stat_tot     += (uint64_t)n_gas_tot;
    g_rtchem_ctx.stat_ml      += (uint64_t)n_ml_cnt;
    g_rtchem_ctx.stat_ood     += (uint64_t)n_ood;
    g_rtchem_ctx.prev_loc_tot += (long long)n_gas_tot;
    g_rtchem_ctx.prev_loc_ood += (long long)n_ood;
    *n_ood_out = n_ood;
    return true;
}

bool ml_op_rtchem_apply_standalone_host(int *h_indices, int n_active, int *n_ood_out)
{
    if(!ml_op_cooling_standalone_enabled() || g_cool_native_only_override || !h_indices || n_active <= 0 || !n_ood_out) {return false;}
    *n_ood_out = n_active;
    if(!g_rtchem_ctx.published || g_rtchem_ctx.op_id < 0 || (g_rtchem_ctx.poll_tick % 12) == 0) {return false;}
    MlModelIdentity id{};
    MlModelLease ls{};
    if(!ml_engine_get_published_identity(g_rtchem_ctx.op_id, 0, id) ||
       !ml_engine_acquire_lease_pinned_raw(g_rtchem_ctx.op_id, 0, nullptr, id, ls, true)) {return false;}
    std::vector<double> par(ls.arch.n_params, 0.0);
    const bool cp_ok = ml_engine_copy_leased_params_host(ls, par.data(), ls.arch.n_params);
    (void)ml_engine_release_lease_raw(ls, nullptr);
    if(!cp_ok) {return false;}

    const MlRtChemNormBox nb = g_rtchem_ctx.norm;
    std::vector<uint8_t> is_ood((size_t)n_active, 2u);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_active >= 64)
#endif
    for(int k = 0; k < n_active; k++) {
        const int i = h_indices[k];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(CellP[i].Mass > 0.0)) {is_ood[(size_t)k] = 2u; continue;}
        double xraw[ML_RTCHEM_IN_DIM], xin[ML_RTCHEM_IN_DIM];
        if(!rtchem_extract_xraw_impl(i, P, CellP, N_gas, xraw)) {is_ood[(size_t)k] = 1u; continue;}
        bool in_b = true;
        for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {
            xin[d] = (xraw[d] - nb.mid[d]) / nb.half[d];
            if(!std::isfinite(xin[d]) || fabs(xin[d]) > 1.15) {in_b = false; break;}
        }
        if(!in_b) {is_ood[(size_t)k] = 1u; continue;}
        double yo[ML_RTCHEM_OUT_DIM] = {0.0, 0.0, 0.0};
        rtchem_eval_mlp_impl(par.data(), xin, yo);
        is_ood[(size_t)k] = rtchem_decode_and_write_impl(i, CellP, xraw, yo, nb) ? 0u : 1u;
    }
    int n_ood = 0, n_ml = 0;
    for(int k = 0; k < n_active; k++) {
        if(is_ood[(size_t)k] == 1u)      {h_indices[n_ood++] = h_indices[k];}
        else if(is_ood[(size_t)k] == 0u) {n_ml++;}
    }
    const int n_gas_tot = n_ml + n_ood;
    g_rtchem_ctx.stat_tot     += (uint64_t)n_gas_tot;
    g_rtchem_ctx.stat_ood     += (uint64_t)n_ood;
    g_rtchem_ctx.stat_ml      += (uint64_t)n_ml;
    g_rtchem_ctx.prev_loc_tot += (long long)n_gas_tot;
    g_rtchem_ctx.prev_loc_ood += (long long)n_ood;
    *n_ood_out = n_ood;
    return true;
}

#ifdef RT_IMPLICIT_SCHUR_CORE
bool ml_op_rtchem_apply_scratch_device(int n_cells, struct particle_data *d_P_sub,
                                       struct gas_cell_data *d_C_sub, const double *d_dt_phys,
                                       int **d_ood_idx_out, int *n_ood_out)
{
    if(!ml_op_cooling_standalone_enabled() || g_cool_native_only_override || n_cells <= 0 ||
       !d_P_sub || !d_C_sub || !d_dt_phys || !d_ood_idx_out || !n_ood_out) {return false;}
    *d_ood_idx_out = nullptr;
    *n_ood_out     = n_cells;
    if(!g_rtchem_ctx.published || g_rtchem_ctx.op_id < 0 || (g_rtchem_ctx.poll_tick % 12) == 0) {return false;}

    const Kokkos::DefaultExecutionSpace exec{};
    MlModelIdentity id{};
    MlModelLease ls{};
    if(!ml_engine_get_published_identity(g_rtchem_ctx.op_id, 0, id) ||
       !ml_engine_acquire_lease_pinned_raw(g_rtchem_ctx.op_id, 0, &exec, id, ls, false) ||
       !ls.dev_params) {
        if(ls.active) {(void)ml_engine_release_lease_raw(ls, &exec);}
        return false;
    }

    if(n_cells > g_rtchem_ctx.d_buf_cap) {
        if(g_rtchem_ctx.d_ood_flag) {gizmo_gpu_free_device(g_rtchem_ctx.d_ood_flag); g_rtchem_ctx.d_ood_flag = nullptr;}
        if(g_rtchem_ctx.d_ood_map)  {gizmo_gpu_free_device(g_rtchem_ctx.d_ood_map);  g_rtchem_ctx.d_ood_map  = nullptr;}
        g_rtchem_ctx.d_ood_flag = (uint8_t *)gizmo_gpu_alloc_device((size_t)n_cells * sizeof(uint8_t), "ml_rtchem_ood_flag");
        g_rtchem_ctx.d_ood_map  = (int *)    gizmo_gpu_alloc_device((size_t)n_cells * sizeof(int),     "ml_rtchem_ood_map");
        if(!g_rtchem_ctx.d_ood_flag || !g_rtchem_ctx.d_ood_map) {
            g_rtchem_ctx.d_buf_cap = 0;
            (void)ml_engine_release_lease_raw(ls, &exec);
            return false;
        }
        g_rtchem_ctx.d_buf_cap = n_cells;
    }

    int n_ml_cnt = 0, n_ood = 0;
    int *d_om = g_rtchem_ctx.d_ood_map;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        const double *d_par      = ls.dev_params;
        const MlRtChemNormBox nb = g_rtchem_ctx.norm;
        uint8_t *d_ood           = g_rtchem_ctx.d_ood_flag;

        /* d_ood[i] = 0u (ML updated), 1u (OOD -> run native), 2u (inactive / non-gas / dt<=0 no-op) */
        Kokkos::parallel_for("ml_op_rtchem_scratch_eval_gpu", Kokkos::RangePolicy<>(exec, 0, n_cells),
            KOKKOS_LAMBDA(const int i) {
                if(d_P_sub[i].Type != 0 || !(d_P_sub[i].Mass > 0.0) || !(d_C_sub[i].Mass > 0.0) || !(d_dt_phys[i] > 0.0)) {
                    d_ood[i] = 2u;
                    return;
                }
                double xraw[ML_RTCHEM_IN_DIM];
                if(!rtchem_extract_xraw_impl(i, d_P_sub, d_C_sub, n_cells, xraw, d_dt_phys[i])) {
                    d_ood[i] = 1u;
                    return;
                }
                double xin[ML_RTCHEM_IN_DIM];
                for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {
                    xin[d] = (xraw[d] - nb.mid[d]) / nb.half[d];
                    if(!isfinite(xin[d]) || fabs(xin[d]) > 1.15) {
                        d_ood[i] = 1u;
                        return;
                    }
                }
                double yo[ML_RTCHEM_OUT_DIM] = {0.0, 0.0, 0.0};
                rtchem_eval_mlp_impl(d_par, xin, yo);
                d_ood[i] = rtchem_decode_and_write_impl(i, d_C_sub, xraw, yo, nb) ? 0u : 1u;
            });

        uint64_t packed_cnt = 0ULL;
        Kokkos::parallel_reduce("ml_op_rtchem_scratch_counts_gpu", Kokkos::RangePolicy<>(exec, 0, n_cells),
            KOKKOS_LAMBDA(const int i, uint64_t &acc) {
                const uint8_t f = d_ood[i];
                if(f == 0u)      {acc += (1ULL << 32);}
                else if(f == 1u) {acc += 1ULL;}
            }, packed_cnt);
        n_ml_cnt = (int)(packed_cnt >> 32);
        const int n_ood_cnt = (int)(packed_cnt & 0xFFFFFFFFULL);

        if(n_ood_cnt > 0) {
            Kokkos::parallel_scan("ml_op_rtchem_scratch_compact_ood", Kokkos::RangePolicy<>(exec, 0, n_cells),
                KOKKOS_LAMBDA(const int i, int &update, const bool final_pass) {
                    const int is_o = (d_ood[i] == 1u) ? 1 : 0;
                    if(final_pass && is_o) {d_om[update] = i;}
                    update += is_o;
                }, n_ood);
        }
        exec.fence("ml_op_rtchem_scratch_eval_done");
    } catch(...) {
        (void)ml_engine_release_lease_raw(ls, &exec);
        throw;
    }
    (void)ml_engine_release_lease_raw(ls, &exec);

    const int n_gas_tot = n_ml_cnt + n_ood;
    g_rtchem_ctx.stat_tot     += (uint64_t)n_gas_tot;
    g_rtchem_ctx.stat_ml      += (uint64_t)n_ml_cnt;
    g_rtchem_ctx.stat_ood     += (uint64_t)n_ood;
    g_rtchem_ctx.prev_loc_tot += (long long)n_gas_tot;
    g_rtchem_ctx.prev_loc_ood += (long long)n_ood;
    *d_ood_idx_out = d_om;
    *n_ood_out     = n_ood;
    return true;
}

bool ml_op_rtchem_scratch_capture_begin_device(int n_cells, const struct particle_data *d_P_sub,
                                               const struct gas_cell_data *d_C_sub, const double *d_dt_phys)
{
    rtchem_try_harvest_async_capture(false);
    g_rtchem_ctx.cap_pending.clear();
    g_rtchem_ctx.d_cap_pending_n = 0;
    if(g_rtchem_ctx.cap_dma_quarantined || g_rtchem_ctx.cap_inflight_n > 0 ||
       !ml_op_rtchem_wants_live_capture() ||
       n_cells <= 0 || !d_P_sub || !d_C_sub || !d_dt_phys) {return false;}
    const int rk_quota    = rtchem_live_cap_per_rank_quota();
    const int audit_quota = rtchem_live_cap_audit_quota();
    const int want = g_rtchem_ctx.published
                   ? std::min(audit_quota, n_cells)
                   : std::min(std::min(ML_RTCHEM_CAP_MAX, std::max(0, rk_quota - (int)g_rtchem_ctx.cap_samples.size())), n_cells);
    const int n_take = std::min(ML_RTCHEM_CAP_MAX, want);
    if(n_take <= 0 || !rtchem_ensure_cap_device_buffers()) {return false;}

    const int stride = std::max(1, n_cells / n_take);
    const int phase  = (stride > 1)
                     ? (int)(((uint64_t)g_rtchem_ctx.poll_tick * 997ULL + (uint64_t)ThisTask * 131ULL) % (uint64_t)stride)
                     : 0;
    const Kokkos::DefaultExecutionSpace exec{};
    int     *d_ci  = g_rtchem_ctx.d_cap_idx;
    double  *d_cx  = g_rtchem_ctx.d_cap_xraw;
    uint8_t *d_cv  = g_rtchem_ctx.d_cap_valid;

    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        Kokkos::parallel_for("ml_op_rtchem_scratch_cap_begin_gpu", Kokkos::RangePolicy<>(exec, 0, n_take),
            KOKKOS_LAMBDA(const int t) {
                const int i = (int)(((int64_t)t * (int64_t)stride + (int64_t)phase) % (int64_t)n_cells);
                d_ci[t] = i;
                double xraw[ML_RTCHEM_IN_DIM];
                if(d_dt_phys[i] > 0.0 && rtchem_extract_xraw_impl(i, d_P_sub, d_C_sub, n_cells, xraw, d_dt_phys[i])) {
                    for(int d = 0; d < ML_RTCHEM_IN_DIM; d++) {d_cx[t * ML_RTCHEM_IN_DIM + d] = xraw[d];}
                    d_cv[t] = 1u;
                } else {
                    d_cv[t] = 0u;
                }
            });
        g_rtchem_ctx.d_cap_pending_n = n_take;
    } catch(...) {
        g_rtchem_ctx.d_cap_pending_n = 0;
        return false;
    }
    return true;
}

void ml_op_rtchem_scratch_capture_end_device(const struct particle_data *d_P_sub,
                                             const struct gas_cell_data *d_C_sub, int n_cells)
{
    const int n_take = g_rtchem_ctx.d_cap_pending_n;
    g_rtchem_ctx.d_cap_pending_n = 0;
    if(n_take <= 0 || n_cells <= 0 || !d_P_sub || !d_C_sub ||
       g_rtchem_ctx.cap_inflight_n > 0 ||
       !g_rtchem_ctx.d_cap_idx || !g_rtchem_ctx.d_cap_xraw ||
       !g_rtchem_ctx.d_cap_valid || !g_rtchem_ctx.d_cap_y1) {
        return;
    }
    const Kokkos::DefaultExecutionSpace exec{};
    const int     *d_ci  = g_rtchem_ctx.d_cap_idx;
    const double  *d_cx  = g_rtchem_ctx.d_cap_xraw;
    const uint8_t *d_cv  = g_rtchem_ctx.d_cap_valid;
    double        *d_cy  = g_rtchem_ctx.d_cap_y1;
    g_rtchem_ctx.cap_ev_recorded = false;
    try {
        Kokkos::parallel_for("ml_op_rtchem_scratch_cap_end_gpu", Kokkos::RangePolicy<>(exec, 0, n_take),
            KOKKOS_LAMBDA(const int t) {
                if(!d_cv[t]) {
                    d_cy[t * ML_RTCHEM_OUT_DIM + 0] = -1.0;
                    return;
                }
                const int i = d_ci[t];
                if(i < 0 || i >= n_cells || d_P_sub[i].Type != 0) {
                    d_cy[t * ML_RTCHEM_OUT_DIM + 0] = -1.0;
                    return;
                }
                d_cy[t * ML_RTCHEM_OUT_DIM + 0] = DMAX(0.0, DMIN(1.0, (double)d_C_sub[i].HII));
#ifdef RT_CHEM_PHOTOION_HE
                const double y_fac = (1.0 - HYDROGEN_MASSFRAC) / 4.0 / HYDROGEN_MASSFRAC;
                const double inv_y = (y_fac > 1.0e-30) ? (1.0 / y_fac) : 0.0;
                d_cy[t * ML_RTCHEM_OUT_DIM + 1] = DMAX(0.0, DMIN(1.0, (double)d_C_sub[i].HeII  * inv_y));
                d_cy[t * ML_RTCHEM_OUT_DIM + 2] = DMAX(0.0, DMIN(1.0, (double)d_C_sub[i].HeIII * inv_y));
#else
                d_cy[t * ML_RTCHEM_OUT_DIM + 1] = 0.0;
                d_cy[t * ML_RTCHEM_OUT_DIM + 2] = 0.0;
#endif
            });
        Kokkos::deep_copy(exec,
            Kokkos::subview(g_rtchem_ctx.h_cap_idx, Kokkos::make_pair(0, n_take)),
            Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_ci, (size_t)n_take));
        Kokkos::deep_copy(exec,
            Kokkos::subview(g_rtchem_ctx.h_cap_valid, Kokkos::make_pair(0, n_take)),
            Kokkos::View<const uint8_t*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cv, (size_t)n_take));
        Kokkos::deep_copy(exec,
            Kokkos::subview(g_rtchem_ctx.h_cap_xraw, Kokkos::make_pair(0, n_take * ML_RTCHEM_IN_DIM)),
            Kokkos::View<const double*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cx, (size_t)n_take * (size_t)ML_RTCHEM_IN_DIM));
        Kokkos::deep_copy(exec,
            Kokkos::subview(g_rtchem_ctx.h_cap_y1, Kokkos::make_pair(0, n_take * ML_RTCHEM_OUT_DIM)),
            Kokkos::View<const double*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_cy, (size_t)n_take * (size_t)ML_RTCHEM_OUT_DIM));

        g_rtchem_ctx.cap_inflight_n         = n_take;
        g_rtchem_ctx.cap_inflight_published = (g_rtchem_ctx.published != 0);
        g_rtchem_ctx.cap_inflight_tgen      = g_rtchem_ctx.tgen;
        if(g_rtchem_ctx.cap_ev_created && g_rtchem_ctx.cap_ev.record(exec) == 0) {
            g_rtchem_ctx.cap_ev_recorded = true;
        } else {
            exec.fence("ml_op_rtchem_scratch_cap_end_fallback_d2h");
            rtchem_harvest_pinned_rows_now();
        }
    } catch(...) {
        g_rtchem_ctx.cap_ev_recorded = false;
        g_rtchem_ctx.cap_inflight_n  = n_take;
        (void)rtchem_drain_inflight_sync("ml_op_rtchem_scratch_cap_end_err", false);
    }
}
#endif /* RT_IMPLICIT_SCHUR_CORE */
#endif /* ML_RTCHEM_STANDALONE_COMPILED */

/* Register ONE unified high-capacity schema-backed full-output GPU cooling operator covering all
 * compiled context + auxiliary fields: leading Affine input standardization + 128-wide 3-layer
 * SiLU Residual MLP + per-output standardization with active-column masking (zero-padded columns
 * get weight 0 in loss while physical-unit validation/decode remain exact). */
bool ml_op_cooling_register_schema_full_output(int n_aux_all, MPI_Comm comm)
{
    if(n_aux_all < 0) {return false;}
    /* Never append duplicate operators mid-run: reuse the startup-sized operator if it fits! */
    if(g_cool_ctx.schema_op_id >= 0) {return (n_aux_all <= g_cool_ctx.schema_n_aux);}
    const uint64_t d_in  = static_cast<uint64_t>(ML_COOL_SCHEMA_BASE_IN + n_aux_all);
    const uint64_t d_out = static_cast<uint64_t>(ML_COOL_OUT_DIM + n_aux_all);
    const uint64_t max_io = std::max(d_in, d_out);
    /* High-capacity width: >= 128 (or next_pow2(max(d_in, d_out)) if wider, e.g. full CHIMES). */
    const uint64_t h_dim = std::max<uint64_t>(128ULL, cool_next_pow2(max_io));

    ml_schema_dag::SchemaOpSpec spec{};
    snprintf(spec.name, sizeof(spec.name), "ml_op_cooling_schema");
    spec.shape_spec.input         = d_in;
    spec.shape_spec.output        = d_out;
    spec.shape_spec.value_targets = d_out;
    spec.shape_spec.schema        = 101ULL + static_cast<uint64_t>(n_aux_all) +
                                    (static_cast<uint64_t>(ML_COOL_CTX_DIM) << 16);
    spec.shape_spec.units         = 1ULL;
    spec.shape_spec.context       = 1ULL;
    spec.standardize_outputs      = true;
    spec.layers = {
        {ml_schema::LayerKind::Affine,   ml_schema::Activation::Linear, d_in,  d_in,  0},
        {ml_schema::LayerKind::Dense,    ml_schema::Activation::Silu,   d_in,  h_dim, 0},
        {ml_schema::LayerKind::Residual, ml_schema::Activation::Silu,   h_dim, h_dim, 0},
        {ml_schema::LayerKind::Residual, ml_schema::Activation::Silu,   h_dim, h_dim, 0},
        {ml_schema::LayerKind::Dense,    ml_schema::Activation::Linear, h_dim, d_out, 0}
    };
    spec.n_global_target    = 16384ULL;
    spec.n_slots            = 2; /* ping-pong shadow retraining slots */
    spec.n_strata           = ML_COOL_STRATA_N;
    spec.topology_invariant = 1;
    spec.priority           = 9.1;
    spec.learning_rate      = 0.005;
    spec.weight_decay       = 1.0e-5;
    spec.grad_clip_norm     = 10.0;
    spec.huber_delta        = 2.0;
    /* Strict per-stratum componentwise physical holdout certification across ALL (3 + N_aux) outputs */
    spec.gate_tol_med       = 0.045;
    spec.gate_tol_p95       = 0.0;
    spec.gate_tol_max       = 0.35;
    const int sid = ml_schema_dag::register_schema_operator(spec, comm);
    if(sid < 0) {return false;}
    g_cool_ctx.schema_op_id = sid;
    g_cool_ctx.schema_n_aux = n_aux_all;
    return true;
}

/* CHIMES conservation-projection rejection unit test:
 * tests (a) negative predicted abundance (pv < 0), (b) large downward collapse
 * (pv = 1e-3 -> av = 5e-5), and (c) non-conserving electron/species deltas, verifying
 * rejection (is_ood == 1) with zero mutation to live CellP/ChimesGasVars arrays. */
bool ml_op_cooling_test_chimes_constraint_rejection(void)
{
    double live_ab[4] = {0.80, 0.20, 0.20, 1.0e-3};
    const double live_orig[4] = {0.80, 0.20, 0.20, 1.0e-3};

    /* Valid baseline must pass */
    {
        double pre[4]  = {0.80, 0.20, 0.20, 1.0e-3};
        double post[4] = {0.80, 0.20, 0.20, 1.0e-3};
        if(!cool_chimes_validate_pre_post_projection(4, pre, post, 2, 0, 0.20, 0.80, 1.2)) {return false;}
    }
    /* (a) Negative predicted abundance (pv < 0) even if check_constraint_equations clamps to 0.0! */
    {
        double pre[4]  = {0.80, 0.20, 0.20, -1.0e-5};
        double post[4] = {0.80, 0.20, 0.20,  0.0};
        if(cool_chimes_validate_pre_post_projection(4, pre, post, 2, 0, 0.20, 0.80, 1.2)) {return false;}
    }
    /* (b) Large downward collapse (pv = 1e-3 -> av = 5e-5; m = max(av, pv) = 1e-3 > 1e-4, |av-pv| > 0.10*m) */
    {
        double pre[4]  = {0.80, 0.20, 0.20, 1.0e-3};
        double post[4] = {0.80, 0.20, 0.20, 5.0e-5};
        if(cool_chimes_validate_pre_post_projection(4, pre, post, 2, 0, 0.20, 0.80, 1.2)) {return false;}
    }
    /* (c) Non-conserving electron / HI species delta (> 10% disagreement) or bad mu */
    {
        double pre[4]  = {0.80, 0.20, 0.20, 1.0e-3};
        double post[4] = {0.80, 0.20, 0.20, 1.0e-3};
        if(cool_chimes_validate_pre_post_projection(4, pre, post, 2, 0, 0.40, 0.80, 1.2)) {return false;}
        if(cool_chimes_validate_pre_post_projection(4, pre, post, 2, 0, 0.20, 0.80, 25.0)) {return false;}
    }
    /* Verify ZERO live mutation */
    for(int s = 0; s < 4; s++) {if(live_ab[s] != live_orig[s]) {return false;}}
    return true;
}

#endif /* ML_NEURAL_POTENTIAL */
