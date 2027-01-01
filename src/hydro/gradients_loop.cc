/* hydro/gradients_loop.cc — host hooks + toplevel for GradientsSpec.
 *
 * See hydro/gradients_loop.h for the Spec contract. This file owns:
 *   - populate_device_context (grad_iter ferry to device)
 *   - apply_active_writeback  (replays out2particle_GasGrad{,_iter})
 *   - merge_accum             (peer-rank reduction for Mode B remote)
 *   - GasGrad_isactive        (host-side narrow predicate, migrated from
 *                              the retired hydro/gradients.cc)
 *   - construct_gradient, local_slopelimiter
 *                             (host helpers, migrated from the retired
 *                              hydro/gradients.cc; used by the between-iter
 *                              MHD-CG block + the post-iter finalization
 *                              loop in hydro_gradient_calc below)
 *   - hydro_gradient_calc     (toplevel — replaces the legacy walker in
 *                              the retired hydro/gradients.cc)
 *
 * MHD-CG outer loop ordering: the ghost refresh runs AFTER the host
 * between-iter work and BEFORE the next iteration's kernel, so both sides
 * of every cross-rank pair see the same slope-limited fields. The
 * post-iter finalization loop is SERIAL (OMP parallelization requires a
 * per-i purity audit of the calculate_and_assign_* helpers first).
 *
 * Written by Philip F. Hopkins (phopkins@caltech.edu) for GIZMO. */

#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <optional>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"  /* MUST precede allvars.h: installs device-pass `#define All AllDeviceMirror` redirect before cell_data.h is parsed */
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_control.h"
#include "../system/eigen_symmetric.h"
#include "../system/gpu_particles_arena.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../mesh/kernel.h"                   /* MUST precede gradients_loop.h
                                                * — kernel.h has no include guards */
#ifdef MHD_NON_IDEAL
#include "../core/predict_functions.h"
#include "../eos/cosmic_ray_fluid/cosmic_ray_functions.h"
#endif
#include "../eos/eos_functions.h"
#ifdef EOS_ELASTIC
#include "../solids/elastic_physics_functions.h"
#endif
#if defined(RADTRANSFER) || (defined(MHD_NON_IDEAL) && defined(METALS) && defined(COOL_LOW_TEMPERATURES) && !defined(SINGLE_STAR_SINK_DYNAMICS))
#include "../radiation/rt_functions.h"
#endif
#include "../mesh/neighbor_loop_runner.h"
#include "../mesh/neighbor_list.h"            /* gizmo_sym_* — still maintained for hydro_force */
#include "hydro_corridor.h"                   /* mode + external_csr accessors */
#include "compute_finitevol_faces_functions.h"
#include "gradients_loop.h"
#ifdef TURB_DIFF_DYNAMIC
#include "../mesh/ghost_symlist_lifecycle.h"  /* gizmo_ghost_safety_factor */
#endif
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
#include "../mesh/ghost_writeback.h"
#include "../mesh/ghost_writeback_ops.h"

/* The local cells the metal exchange can touch in this step, recorded when their pair count leaves zero, so that applying
 * the exchange scales with the active cells. Without the memory, or past the cap, the caller scans all gas cells. */
static const int METAL_EXCHANGE_TOUCHED_CAP = 65536;
static int *s_metal_touched_list = nullptr, *s_metal_touched_count = nullptr;

void metal_exchange_record_touched(int i)
{
    if(!s_metal_touched_count) {return;}
    const int slot = __atomic_fetch_add(s_metal_touched_count, 1, __ATOMIC_RELAXED);
    if(slot < METAL_EXCHANGE_TOUCHED_CAP) {s_metal_touched_list[slot] = i;}
}

/* number of recorded cells (the list in *list), or -1 if all gas cells have to be scanned; empties the record */
int metal_exchange_take_touched(const int **list)
{
    *list = s_metal_touched_list;
    if(!s_metal_touched_count) {return -1;}
    const int n = *s_metal_touched_count; *s_metal_touched_count = 0;
    return (n < 0 || n > METAL_EXCHANGE_TOUCHED_CAP) ? -1 : n;
}

void metal_exchange_release_touched(void)
{
    if(s_metal_touched_list)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_metal_touched_list);  s_metal_touched_list = nullptr;}
    if(s_metal_touched_count) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(s_metal_touched_count); s_metal_touched_count = nullptr;}
}

/* Mode A: pair counts written to imported ghosts return to their home ranks */
GHOST_WRITEBACK_BUNDLE_BEGIN(gradients)
    GHOST_WRITEBACK_GAS_ADD(MetalExchangeNumPairs)
GHOST_WRITEBACK_BUNDLE_END(gradients)

void GradientsSpec::ghost_writeback_begin(const neighbor_loop_args& /*args*/, const NeighborLoopPlan& /*plan*/)
{
    ghost_writeback_begin_bundle(gradients_ghost_writeback_bundle_ptr());
}

void GradientsSpec::ghost_writeback_end(const neighbor_loop_args& /*args*/, const NeighborLoopPlan& /*plan*/)
{
    ghost_writeback_end_bundle(gradients_ghost_writeback_bundle_ptr());
}
#endif

namespace {
using namespace particle_arena;
constexpr FieldMask gradient_reads = fields(FG_GEOM) | fields(FG_HYDRO_PRIM)
    | fields(FG_GRAD) | fields(FG_TIMEBIN) | fields(FG_THERM_COOL)
#ifdef RADTRANSFER
    | fields(FG_RT)
#endif
    ;
constexpr FieldMask gradient_writes = fields(FG_GRAD)
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    | fields(FG_HYDRO_PRIM)
#endif
#if defined(RADTRANSFER) || (defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED))
    | fields(FG_RT)
#endif
    ;
}
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
struct cbe_gas_gradient_ghost_payload {
    MyDouble prev_rho[CBE_INTEGRATOR_NBASIS][3];
};
static void cbe_gas_gradient_ghost_pack(int index, char *dst)
{
    struct cbe_gas_gradient_ghost_payload p = {};
    if(index < N_gas && P[index].Type == 0) {
        memcpy(p.prev_rho, CellP[index].Gradients_CBE_prev_rho, sizeof(p.prev_rho));
    }
    memcpy(dst, &p, sizeof(p));
}
static void cbe_gas_gradient_ghost_unpack(int index, const char *src)
{
    if(P[index].Type != 0) return;
    struct cbe_gas_gradient_ghost_payload p;
    memcpy(&p, src, sizeof(p));
    memcpy(CellP[index].Gradients_CBE_prev_rho, p.prev_rho, sizeof(p.prev_rho));
}
static int cbe_gas_gradient_pack_device(const int *slots, char *buffer, int n, size_t bytes)
{
    if(bytes != sizeof(cbe_gas_gradient_ghost_payload) || !gizmo_particle_storage_device_reads_in_place()) {return 0;}
    if(n <= 0) {return 1;}
    auto phase = device_begin(fields(FG_GEOM) | fields(FG_GRAD), 0, "cbe_prev_rho_pack");
    const auto *p = phase.p;
    const auto *cell = phase.cell;
    auto *records = reinterpret_cast<cbe_gas_gradient_ghost_payload *>(buffer);
    const int gas = N_gas;
    const Kokkos::DefaultExecutionSpace exec;
    Kokkos::parallel_for("cbe_prev_rho_pack", Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(int k) {
        const int i = slots[k];
        cbe_gas_gradient_ghost_payload record{};
        if(i < gas && p[i].Type == 0) {
            memcpy(record.prev_rho, cell[i].Gradients_CBE_prev_rho, sizeof(record.prev_rho));
        }
        records[k] = record;
    });
    device_end(phase);
    exec.fence("cbe_prev_rho_pack_ready");
    return gizmo_gpu_check_last_error("cbe_prev_rho_pack", n, 0) ? -1 : 1;
}

static int cbe_gas_gradient_unpack_device(const int *slots, const char *buffer, int n, size_t bytes,
                                          const int *, int)
{
    if(bytes != sizeof(cbe_gas_gradient_ghost_payload) || !gizmo_particle_storage_device_reads_in_place()) {return 0;}
    if(n <= 0) {return 1;}
    auto phase = device_begin(fields(FG_GEOM), fields(FG_GRAD), "cbe_prev_rho_unpack");
    const auto *p = phase.p;
    auto *cell = phase.cell;
    const auto *records = reinterpret_cast<const cbe_gas_gradient_ghost_payload *>(buffer);
    Kokkos::parallel_for("cbe_prev_rho_unpack", n, KOKKOS_LAMBDA(int k) {
        const int i = slots[k];
        if(p[i].Type == 0) {
            memcpy(cell[i].Gradients_CBE_prev_rho, records[k].prev_rho, sizeof(records[k].prev_rho));
        }
    });
    device_end(phase);
    return gizmo_gpu_check_last_error("cbe_prev_rho_unpack", n, 0) ? -1 : 1;
}

static const struct ghost_compact_record cbe_gas_gradient_ghost_record = {
    sizeof(struct cbe_gas_gradient_ghost_payload),
    cbe_gas_gradient_ghost_pack,
    cbe_gas_gradient_ghost_unpack,
    nullptr, nullptr, cbe_gas_gradient_pack_device, cbe_gas_gradient_unpack_device, true
};

void CbeGasGradLimitSpec::apply_active_writeback(const neighbor_loop_args&, int, int i,
                                                  const AccumData &a)
{
    for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++)
        for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++) {
            const double phi = isfinite(a.phi[kb][km]) ? DMAX(0.0, DMIN(1.0, a.phi[kb][km])) : 0.0;
            for(int kd = 0; kd < 3; kd++)
                CellP[i].Gradients_CBE_basis_moments[kb][km][kd] *= phi;
        }
#ifdef CBE_INTEGRATOR_RADIATION
    for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
        const double phi=isfinite(a.rad_phi[kf][kb])?DMAX(0.0,DMIN(1.0,a.rad_phi[kf][kb])):0.0;
        for(int km=0;km<9;km++) for(int kd=0;kd<3;kd++) CellP[i].CBE_Rad_gradients[kf][kb][km][kd]*=(float)phi;
#ifdef RT_INFRARED
        if(kf==RT_FREQ_BIN_INFRARED) for(int kd=0;kd<3;kd++) CellP[i].CBE_Rad_IR_S_gradients[kb][kd]*=(float)phi;
#endif
    }
#endif
}
#endif

/* MAX/MIN macros mirroring the legacy preset versions from
 * hydro/gradients.cc (mode parameter ignored — these are the symmetric
 * re-formulation versions). Local to this file. */
#define ASSIGN_ADD_PRESET(x, y, mode) (x += y)
#define MAX_ADD(x, y, mode)           ((y > x) ? (x = y) : (1))
#define MIN_ADD(x, y, mode)           ((y < x) ? (x = y) : (1))

/* ============================================================================
 * Host-side narrow predicate. Used by GasGrad_isactive_gpu() (via this same
 * source via gradient_functions.h's device wrapper) and by other host
 * callers; preserved from the retired hydro/gradients.cc:61.
 * ========================================================================== */
int GasGrad_isactive(int i, struct particle_data *pp, struct gas_cell_data *cell)
{
    if(pp[i].Type != 0) return 0;
    if(pp[i].Mass <= 0) return 0;
    if(cell[i].Density <= 0 || pp[i].KernelRadius <= 0) return 0;
#if defined(GALSF_SUBGRID_WINDS) && !defined(TURB_DIFF_DYNAMIC)
    if(cell[i].DelayTime > 0) return 0;
#endif
    return 1;
}

/* ============================================================================
 * Host helpers migrated from the retired hydro/gradients.cc. Used by the
 * between-iter MHD-CG block and the post-iter finalization loop below.
 * ========================================================================== */
void local_slopelimiter(double *grad, double valmax, double valmin, double alim, double h,
                        double shoot_tol, int pos_preserve, double d_max, double val_cen)
{
    local_slopelimiter_3_impl(grad, valmax, valmin, alim, h, shoot_tol, pos_preserve, d_max, val_cen);
}

#ifdef SOLID_OWN_VELOCITY_GRADIENT
/* Velocity gradient of a solid from its solid neighbours only: the least-squares fit (the same pair weights as the ordinary gradient)
 * with a regularised inverse of the separation moments, 1/lambda -> lambda/(lambda^2 + (0.01 lambda_max)^2): a direction keeps
 * 1/(1 + (0.01 lambda_max/lambda)^2) of its least-squares weight, so one sampled below ~0.01 lambda_max fades out (a plain inverse would
 * amplify its noise without bound; the weight peaks at 50/lambda_max there): a lone solid cell gets no gradient, a one-cell-thick
 * sheet only its in-plane part. */
static void solid_neighbour_velocity_gradient(const struct temporary_data_topass &pass, double velocity_gradient[3][3])
{
    double moments[NUMDIMS*NUMDIMS], eigenvalues[NUMDIMS], eigenvectors[NUMDIMS*NUMDIMS], inverse[3][3] = {{0}}, largest = 0;
    for(int a = 0; a < NUMDIMS; a++) { for(int b = 0; b < NUMDIMS; b++) { moments[NUMDIMS*a + b] = pass.SolidSeparationMoments[a][b]; } }
    eigen_symmetric(moments, eigenvalues, eigenvectors, NUMDIMS);
    for(int e = 0; e < NUMDIMS; e++) { largest = DMAX(largest, fabs(eigenvalues[e])); }
    for(int e = 0; e < NUMDIMS; e++) {
        double floor2 = 1.e-4 * largest*largest, weight = (eigenvalues[e] > 0) ? eigenvalues[e] / (eigenvalues[e]*eigenvalues[e] + floor2) : 0;
        for(int a = 0; a < NUMDIMS; a++) { for(int b = 0; b < NUMDIMS; b++) { inverse[a][b] += eigenvectors[NUMDIMS*e + a] * eigenvectors[NUMDIMS*e + b] * weight; } }
    }
    for(int j = 0; j < 3; j++) { for(int k = 0; k < 3; k++) {
        velocity_gradient[j][k] = 0;
        for(int l = 0; l < NUMDIMS; l++) { velocity_gradient[j][k] += pass.SolidVelocityDifferences[j][l] * inverse[l][k]; }
    }}
}
#endif

void construct_gradient(Vec3<MyDouble>& grad, int i)
{
    construct_gradient_impl(grad, CellP[i].ConditionNumber, CellP[i].Density,
                            P[i].DrkernNgbFactor, CellP[i].NV_T);
}

/* ============================================================================
 * Gradient finalization pieces shared by the main gradient pass and the
 * transported-fields-only pass the transport sub-steps run.
 * ========================================================================== */

/* The slope-limiter settings of cell i (max_distance: the farthest neighbour in its kernel). */
static struct gradient_slope_limiter_settings gradient_slope_limiter_settings_for(int i, double max_distance)
{
    return gradient_slope_limiter_settings_for_vals(P[i].KernelRadius, CellP[i].ConditionNumber, max_distance);
}

/* Zero cell i's transported-field gradients before a pass sums into them. */
static void gradient_transport_zero(int i)
{
#ifdef COSMIC_RAY_FLUID
    for(int k2 = 0; k2 < N_CR_PARTICLE_BINS; k2++) { CellP[i].Gradients.CosmicRayPressure[k2] = {}; }
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
    for(int k2 = 0; k2 < N_RT_FREQ_BINS; k2++) { CellP[i].Gradients.Rad_E_gamma_ET[k2] = {}; }
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
    for(int k2 = 0; k2 < N_RT_FREQ_BINS; k2++) {
        for(int k3 = 0; k3 < 3; k3++) { CellP[i].Gradients.Rad_E_gamma_Grad[k2][k3] = 0; }
        for(int k4 = 0; k4 < 3; k4++) for(int k5 = 0; k5 < 3; k5++) {
            CellP[i].Gradients.Rad_Flux_Grad[k2][k4][k5] = 0;
        }
    }
#endif
    (void)i;
}

/* Write a pass's transported-field sums for cell i: the cosmic-ray pressure gradients into the
 * cell, the radiation-energy gradient into the pass scratch, the second-order M1 flux gradients
 * into the cell, the Eddington-tensor-weighted gradient (NV_T applied) into the cell, and the
 * extrema the limiter reads into the scratch. `pass` is the per-cell scratch (main pass:
 * temporary_data_topass; sub-step pass: transport_gradient_passer), `out` the pass's sums. */
template <class Passer, class Out>
static void gradient_transport_writeback(int i, Passer &pass, const Out &out)
{
#ifdef COSMIC_RAY_FLUID
    for(int j = 0; j < N_CR_PARTICLE_BINS; j++) {
#ifdef GRADIENT_TRANSPORT_FIELDS_SLOPE_LIMITED
        MAX_ADD(pass.Maxima.CosmicRayPressure[j], out.Maxima.CosmicRayPressure[j], 0);
        MIN_ADD(pass.Minima.CosmicRayPressure[j], out.Minima.CosmicRayPressure[j], 0);
#endif
        for(int k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(CellP[i].Gradients.CosmicRayPressure[j][k], out.Gradients[k].CosmicRayPressure[j], 0); }
    }
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
    for(int j = 0; j < N_RT_FREQ_BINS; j++) {
#ifdef GRADIENT_TRANSPORT_FIELDS_SLOPE_LIMITED
        MAX_ADD(pass.Maxima.Rad_E_gamma[j], out.Maxima.Rad_E_gamma[j], 0);
        MIN_ADD(pass.Minima.Rad_E_gamma[j], out.Minima.Rad_E_gamma[j], 0);
#endif
        for(int k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(pass.Gradients_Rad_E_gamma[j][k], out.Gradients[k].Rad_E_gamma[j], 0); }
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
        for(int k_d = 0; k_d < 3; k_d++) {
            MAX_ADD(pass.Maxima.Rad_Flux[j][k_d], out.Maxima.Rad_Flux[j][k_d], 0);
            MIN_ADD(pass.Minima.Rad_Flux[j][k_d], out.Minima.Rad_Flux[j][k_d], 0);
            for(int k = 0; k < 3; k++) {
                ASSIGN_ADD_PRESET(CellP[i].Gradients.Rad_Flux_Grad[j][k_d][k], out.Gradients[k].Rad_Flux[j][k_d], 0);
            }
        }
#endif
    }
#ifdef RT_COMPGRAD_ET_IN_NGB_LOOP
    /* The gradient dotted into the Eddington tensor (NV_T matvec replay). */
    for(int k_freq = 0; k_freq < N_RT_FREQ_BINS; k_freq++) {
        for(int k_xyz = 0; k_xyz < 3; k_xyz++) {
            for(int j_xyz = 0; j_xyz < 3; j_xyz++) {
                for(int i_xyz = 0; i_xyz < 3; i_xyz++) {
                    CellP[i].Gradients.Rad_E_gamma_ET[k_freq][k_xyz] +=
                        CellP[i].NV_T[j_xyz][i_xyz] *
                        out.Gradients[i_xyz].Rad_E_gamma_ET[k_freq][k_xyz][j_xyz];
                }
            }
        }
    }
#endif
#endif
    (void)i; (void)pass; (void)out;
}

/* Finish cell i's transported-field gradients and what derives from them: the NV_T (or SPH)
 * normalization, the radiation opacities, flux limiters and Eddington-tensor gradients, the
 * radiation slope limiters, and the cosmic-ray diffusion coefficients. Reads the cell's other,
 * already finished gradients (velocity, magnetic field) but writes none of them. */
template <class Passer>
static void gradient_transport_finalize(int i, Passer &pass, const struct gradient_slope_limiter_settings &limiter, int update_gas_and_ir_kappas = 1)
{
    gradient_transport_construct_grads_impl(CellP[i].Gradients, pass,
                                            CellP[i].ConditionNumber, CellP[i].Density,
                                            P[i].DrkernNgbFactor, CellP[i].NV_T);

#ifdef RADTRANSFER
    rt_update_kappas_for_cell(i, update_gas_and_ir_kappas, P, CellP);
#endif
    {
        MyFloat dummy_rad[1] = {0};
        Vec3<MyFloat> dummy_flux[1] = {};
        SymmetricTensor2<MyFloat> dummy_et[1] = {};
        const MyFloat *rad_e_arg = dummy_rad;
        const Vec3<MyFloat> *rad_flux_arg = dummy_flux;
        const SymmetricTensor2<MyFloat> *et_arg = dummy_et;
        const MyFloat *rad_kappa_arg = dummy_rad;
        MyFloat *rad_flux_lim_arg = dummy_rad;
#ifdef RADTRANSFER
        rad_e_arg     = CellP[i].Rad_E_gamma_Pred;
        rad_kappa_arg = CellP[i].Rad_Kappa;
#if defined(RT_FLUXLIMITER) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        rad_flux_lim_arg = CellP[i].Rad_Flux_Limiter;
#endif
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
        rad_flux_arg = CellP[i].Rad_Flux_Pred;
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && !defined(RT_OTVET)
        et_arg = CellP[i].ET;
#endif
        gradient_transport_finalize_rt_impl(
            CellP[i].Gradients, pass, limiter,
            P[i].Mass, CellP[i].Density, P[i].Get_Particle_Size(),
            rad_e_arg, rad_flux_arg, et_arg, rad_kappa_arg, rad_flux_lim_arg);
    }

#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES)
    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) { CellP[i].CosmicRayDiffusionCoeff[k] = 0; }
    if(CellP[i].Density > 0 && P[i].Mass > 0) {
        CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients(i, P, CellP);
    }
#endif
    (void)pass; (void)limiter; (void)update_gas_and_ir_kappas;
}

#ifdef TURB_DIFF_DYNAMIC
/* ============================================================================
 * Search reach under TURB_DIFF_DYNAMIC. The pair body accumulates Velocity_hat
 * over every pair inside either particle's widened radius
 * (TurbDynamicDiffFac * h, gradient_functions.h), before its ordinary
 * max(h_i, h_j) test, so the search must reach that far on both sides. The
 * factor is never below 1: the ordinary gradients still need support to h. It
 * is the same factor the shared gas neighbour list is built with.
 * ========================================================================== */
double GradientsSpec::search_radius(const neighbor_loop_args& /*args*/, int /*active_slot*/, int i)
{
    return gizmo_ghost_safety_factor() * (double)P[i].KernelRadius;
}

double GradientsSpec::symmetric_neighbor_radius_scale()
{
    return gizmo_ghost_safety_factor();
}
#endif

/* ============================================================================
 * DeviceContext extension: grad_iter ferry. Reads aux->grad_iter set by
 * the toplevel before each runner call.
 * ========================================================================== */
void GradientsSpec::populate_device_context(const neighbor_loop_args& args,
                                             DeviceContext& ctx)
{
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    if(!s_metal_touched_count) {
        s_metal_touched_list  = (int *) gizmo_gpu_alloc_shared((size_t) METAL_EXCHANGE_TOUCHED_CAP * sizeof(int), "metal_exchange_touched");
        s_metal_touched_count = (int *) gizmo_gpu_alloc_shared(sizeof(int), "metal_exchange_n_touched");
        if(!s_metal_touched_list || !s_metal_touched_count) {metal_exchange_release_touched();} else {*s_metal_touched_count = 0;}
    }
    ctx.touched_list = s_metal_touched_list; ctx.touched_count = s_metal_touched_count; ctx.touched_cap = METAL_EXCHANGE_TOUCHED_CAP; ctx.n_gas_local = N_gas;
#endif
    Aux *aux = nlr_aux<GradientsSpec>(args);
    ctx.grad_iter = (aux != nullptr) ? aux->grad_iter : 0;
}

/* ============================================================================
 * apply_active_writeback — replay out2particle_GasGrad (grad_iter==0) or
 * out2particle_GasGrad_iter (grad_iter>0). Iter-0 path is line-for-line
 * out2particle_GasGrad (gradients.cc:267-456). Iter>0 path mirrors
 * out2particle_GasGrad_iter (gradients.cc:253-263) — pulls FaceDotB out of
 * accum, plus PhiGrad (MIDPOINT) reconstructed from accum.Gradients[k].Phi.
 *
 * `mode` parameter from the legacy functions is hard-coded to 0 here
 * because the runner already aggregates all neighbor contributions into
 * `accum` before calling us — ASSIGN_ADD_PRESET / MAX_ADD / MIN_ADD all
 * ignore mode (symmetric re-formulation), so behaviour is unchanged.
 * ========================================================================== */
void GradientsSpec::apply_active_writeback(const neighbor_loop_args& args,
                                            int /*active_slot*/, int i,
                                            const AccumData& accum_in)
{
    Aux *aux = nlr_aux<GradientsSpec>(args);
    const int grad_iter = (aux != nullptr) ? aux->grad_iter : 0;
    struct temporary_data_topass *passer = (aux != nullptr) ? aux->passer : nullptr;
    if(passer == nullptr) {
        /* Defensive: should never be reached while healthy (GPU pipeline sets
         * device_writeback_enabled, and run_mode_a returns early on a pending stop). */
        if(gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(7711, "GradientsSpec::apply_active_writeback: host writeback reached without passer",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        return;
    }
    /* The legacy out2particle_GasGrad functions take a non-const out pointer
     * but only read it. const_cast to reuse legacy assignment macros. */
    struct GasGraddata_out_ *out = const_cast<struct GasGraddata_out_*>(&accum_in);

#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
    if(grad_iter == 0) {
        double M[3][3], Minv[3][3];
        for(int ka = 0; ka < 3; ka++)
            for(int kb = 0; kb < 3; kb++) M[ka][kb] = out->CBE_M[ka][kb];
        const double cond_threshold = 10.0 * CONDITION_NUMBER_DANGER;
        double trace = 0;
        for(int kd = 0; kd < NUMDIMS; kd++) trace += M[kd][kd];
        double cond_term = 1.05 * (trace / (double)NUMDIMS) / cond_threshold;
        bool valid = false;
        for(int it = 0; it < 50; it++) {
            const double cond = matrix_invert_ndims(M, Minv);
            valid = isfinite(cond) && cond < cond_threshold;
            for(int ka = 0; ka < NUMDIMS && valid; ka++)
                for(int kb = 0; kb < NUMDIMS && valid; kb++)
                    if(!isfinite(Minv[ka][kb])) valid = false;
            if(valid) break;
            if(!isfinite(cond_term) || cond_term <= 0) cond_term = MIN_REAL_NUMBER;
            for(int kd = 0; kd < NUMDIMS; kd++) M[kd][kd] += cond_term;
            cond_term *= 1.2;
        }
        for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++)
            for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++)
                for(int kd = 0; kd < 3; kd++) {
                    double g = 0;
                    if(valid)
                        for(int ke = 0; ke < 3; ke++) g += Minv[kd][ke] * out->CBE_B[kb][km][ke];
                    CellP[i].Gradients_CBE_basis_moments[kb][km][kd] = isfinite(g) ? g : 0;
                }
#ifdef CBE_INTEGRATOR_RADIATION
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++)
            for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++)
                for(int km=0;km<9;km++) for(int kd=0;kd<3;kd++) {
                    double g=0;
                    if(valid) for(int ke=0;ke<3;ke++) g+=Minv[kd][ke]*out->CBE_Rad_B[kf][kb][km][ke];
                    CellP[i].CBE_Rad_gradients[kf][kb][km][kd]=(float)(isfinite(g)?g:0);
                }
#ifdef RT_INFRARED
        for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) for(int kd=0;kd<3;kd++) {
            double g=0;
            if(valid) for(int ke=0;ke<3;ke++) g+=Minv[kd][ke]*out->CBE_Rad_IR_S_B[kb][ke];
            CellP[i].CBE_Rad_IR_S_gradients[kb][kd]=(float)(isfinite(g)?g:0);
        }
#endif
#endif
    }
#endif

    /* ---------- iter>0 path: out2particle_GasGrad_iter ---------- */
#ifdef MHD_CONSTRAINED_GRADIENT
    if(grad_iter > 0) {
        ASSIGN_ADD_PRESET(passer[i].FaceDotB, out->FaceDotB, 0);
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
        /* Legacy adapter (gradients.cc:670-682) extracted PhiGrad components
         * from out->Gradients[k].Phi (k=0..2). out2particle_GasGrad_iter
         * (line 259) then did ASSIGN_ADD_PRESET on PhiGrad. Combine here. */
        for(int k = 0; k < 3; k++) {
            ASSIGN_ADD_PRESET(passer[i].PhiGrad[k], out->Gradients[k].Phi, 0);
        }
#endif
        return;
    }
#else
    (void)grad_iter;
#endif

    /* ---------- iter==0 path: out2particle_GasGrad (line-for-line) ---------- */

#ifdef MHD_CONSTRAINED_GRADIENT
    {
        ASSIGN_ADD_PRESET(passer[i].FaceDotB, out->FaceDotB, 0);
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
        for(int k = 0; k < 3; k++) {
            ASSIGN_ADD_PRESET(passer[i].PhiGrad[k], out->Gradients[k].Phi, 0);
        }
#endif
    }
#endif

    {
        int j, k;
        MAX_ADD(passer[i].MaxDistance, out->MaxDistance, 0);
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
        if(out->MetalExchangeNumPairs > 0 && __atomic_fetch_add(&CellP[i].MetalExchangeNumPairs, out->MetalExchangeNumPairs, __ATOMIC_RELAXED) == 0) {metal_exchange_record_touched(i);} /* added: neighbours' counts are already in */
#endif
#ifdef SOLID_OWN_VELOCITY_GRADIENT
        for(j = 0; j < 3; j++) { for(k = 0; k < 3; k++) { passer[i].SolidVelocityDifferences[j][k] += out->SolidVelocityDifferences[j][k]; passer[i].SolidSeparationMoments[j][k] += out->SolidSeparationMoments[j][k]; } }
        passer[i].GasNeighbours += out->GasNeighbours;
#endif
#ifdef TURB_DIFF_DYNAMIC
        for(j = 0; j < 3; j++) {
            MAX_ADD(passer[i].Maxima.Velocity_bar[j], out->Maxima.Velocity_bar[j], 0);
            MIN_ADD(passer[i].Minima.Velocity_bar[j], out->Minima.Velocity_bar[j], 0);
            ASSIGN_ADD_PRESET(CellP[i].Velocity_hat[j], out->Velocity_hat[j], 0);
            for(k = 0; k < 3; k++) {
                ASSIGN_ADD_PRESET(passer[i].GradVelocity_bar[j][k], out->Gradients[k].Velocity_bar[j], 0);
            }
        }
#endif

#if defined(KERNEL_CRK_FACES)
        ASSIGN_ADD_PRESET(passer[i].m0, out->m0, 0);
        for(k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(passer[i].dm0[k], out->dm0[k], 0); }
        for(j = 0; j < 3; j++) {
            ASSIGN_ADD_PRESET(passer[i].m1[j], out->m1[j], 0);
            for(k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(passer[i].dm1[j][k], out->dm1[j][k], 0); }
        }
        for(j = 0; j < 6; j++) {
            ASSIGN_ADD_PRESET(passer[i].m2[j], out->m2[j], 0);
            for(k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(passer[i].dm2[j][k], out->dm2[j][k], 0); }
        }
#endif

#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION==6) && !(defined(HYDRO_EXACT_FACE_CLOSURE) && (NUMDIMS == 1))
        ASSIGN_ADD_PRESET(passer[i].GlassAcc, out->GlassAcc, 0);
#endif
#ifdef SPHAV_CD10_VISCOSITY_SWITCH
        ASSIGN_ADD_PRESET(CellP[i].alpha_limiter, out->alpha_limiter, 0);
#endif

        MAX_ADD(passer[i].Maxima.Density,  out->Maxima.Density,  0);
        MIN_ADD(passer[i].Minima.Density,  out->Minima.Density,  0);
        MAX_ADD(passer[i].Maxima.Pressure, out->Maxima.Pressure, 0);
        MIN_ADD(passer[i].Minima.Pressure, out->Minima.Pressure, 0);
#ifdef GENERAL_RELATIVITY
        MAX_ADD(passer[i].Maxima.RestMassDensity, out->Maxima.RestMassDensity, 0);
        MIN_ADD(passer[i].Minima.RestMassDensity, out->Minima.RestMassDensity, 0);
#endif
        for(k = 0; k < 3; k++) {
            ASSIGN_ADD_PRESET(CellP[i].Gradients.Density[k],  out->Gradients[k].Density,  0);
#ifdef GENERAL_RELATIVITY
            ASSIGN_ADD_PRESET(CellP[i].Gradients.RestMassDensity[k], out->Gradients[k].RestMassDensity, 0);
#endif
            ASSIGN_ADD_PRESET(CellP[i].Gradients.Pressure[k], out->Gradients[k].Pressure, 0);
        }
#ifdef DOGRAD_INTERNAL_ENERGY
        MAX_ADD(passer[i].Maxima.InternalEnergy, out->Maxima.InternalEnergy, 0);
        MIN_ADD(passer[i].Minima.InternalEnergy, out->Minima.InternalEnergy, 0);
        for(k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(CellP[i].Gradients.InternalEnergy[k], out->Gradients[k].InternalEnergy, 0); }
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
        MAX_ADD(passer[i].Maxima.ElectronNumberDensity, out->Maxima.ElectronNumberDensity, 0);
        MIN_ADD(passer[i].Minima.ElectronNumberDensity, out->Minima.ElectronNumberDensity, 0);
        for(k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(CellP[i].Gradients.ElectronNumberDensity[k], out->Gradients[k].ElectronNumberDensity, 0); }
        MAX_ADD(passer[i].Maxima.ElectronTemperature, out->Maxima.ElectronTemperature, 0);
        MIN_ADD(passer[i].Minima.ElectronTemperature, out->Minima.ElectronTemperature, 0);
        for(k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(CellP[i].Gradients.ElectronTemperature[k], out->Gradients[k].ElectronTemperature, 0); }
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
        for(j = 0; j < 3; j++) {
            MAX_ADD(passer[i].Maxima.E_battery_T2[j], out->Maxima.E_battery_T2[j], 0);
            MIN_ADD(passer[i].Minima.E_battery_T2[j], out->Minima.E_battery_T2[j], 0);
            for(k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(CellP[i].Gradients.E_battery_T2[j][k], out->Gradients[k].E_battery_T2[j], 0); }
        }
#endif
#ifdef DOGRAD_SOUNDSPEED
        MAX_ADD(passer[i].Maxima.SoundSpeed, out->Maxima.SoundSpeed, 0);
        MIN_ADD(passer[i].Minima.SoundSpeed, out->Minima.SoundSpeed, 0);
        for(k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(CellP[i].Gradients.SoundSpeed[k], out->Gradients[k].SoundSpeed, 0); }
#endif

        for(j = 0; j < 3; j++) {
            MAX_ADD(passer[i].Maxima.Velocity[j], out->Maxima.Velocity[j], 0);
            MIN_ADD(passer[i].Minima.Velocity[j], out->Minima.Velocity[j], 0);
            for(k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(CellP[i].Gradients.Velocity[j][k], out->Gradients[k].Velocity[j], 0); }
        }

#ifdef MAGNETIC
#ifdef HYDRO_SPH
#ifdef DIVBCLEANING_DEDNER
        ASSIGN_ADD_PRESET(CellP[i].divB, out->divB, 0);
#endif
        ASSIGN_ADD_PRESET(CellP[i].DtB, out->DtB, 0);
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
        for(j = 0; j < 3; j++) {
            ASSIGN_ADD_PRESET(CellP[i].Face_Area[j], out->Face_Area[j], 0);
            for(k = 0; k < 3; k++) {
                ASSIGN_ADD_PRESET(passer[i].BGrad[j][k],       out->Gradients[k].B[j],     0);
                ASSIGN_ADD_PRESET(passer[i].FaceCrossX[j][k],  out->FaceCrossX[j][k],      0);
            }
        }
#endif
        for(j = 0; j < 3; j++) {
            MAX_ADD(passer[i].Maxima.B[j], out->Maxima.B[j], 0);
            MIN_ADD(passer[i].Minima.B[j], out->Minima.B[j], 0);
            for(k = 0; k < 3; k++) {
#ifndef MHD_CONSTRAINED_GRADIENT
                ASSIGN_ADD_PRESET(CellP[i].Gradients.B[j][k], out->Gradients[k].B[j], 0);
#endif
            }
        }
#ifdef DIVBCLEANING_DEDNER
        MAX_ADD(passer[i].Maxima.Phi, out->Maxima.Phi, 0);
        MIN_ADD(passer[i].Minima.Phi, out->Minima.Phi, 0);
#ifndef MHD_CONSTRAINED_GRADIENT_MIDPOINT
        for(k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(CellP[i].Gradients.Phi[k], out->Gradients[k].Phi, 0); }
#endif
#endif
#endif /* MAGNETIC */

#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
        for(j = 0; j < NUM_METAL_SPECIES; j++) {
            MAX_ADD(passer[i].Maxima.Metallicity[j], out->Maxima.Metallicity[j], 0);
            MIN_ADD(passer[i].Minima.Metallicity[j], out->Minima.Metallicity[j], 0);
            for(k = 0; k < 3; k++) { ASSIGN_ADD_PRESET(CellP[i].Gradients.Metallicity[j][k], out->Gradients[k].Metallicity[j], 0); }
        }
#endif

        gradient_transport_writeback(i, passer[i], *out);

#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
        ASSIGN_ADD_PRESET(P[i].AGS_zeta, out->AGS_zeta, 0);
#endif
#if HYDRO_REGULAR_GRID_STATIC
        if(out->rg_mask != 0u) {
            for(int d = 0; d < 3; d++) {
                for(int s = 0; s < 4; s++) {
                    const unsigned int bit = (1u << (4 * d + s));
                    if((out->rg_mask & bit) != 0u) {
                        passer[i].rg_mask |= bit;
                        passer[i].rg_drho[d][s] = out->rg_drho[d][s];
                        passer[i].rg_dP[d][s]   = out->rg_dP[d][s];
                        for(int k2 = 0; k2 < 3; k2++) { passer[i].rg_dv[k2][d][s] = out->rg_dv[k2][d][s]; }
#ifdef DOGRAD_INTERNAL_ENERGY
                        passer[i].rg_du[d][s]  = out->rg_du[d][s];
#endif
#ifdef DOGRAD_SOUNDSPEED
                        passer[i].rg_dcs[d][s] = out->rg_dcs[d][s];
#endif
#if defined(MAGNETIC) && !defined(MHD_CONSTRAINED_GRADIENT)
                        for(int k2 = 0; k2 < 3; k2++) { passer[i].rg_dB[k2][d][s] = out->rg_dB[k2][d][s]; }
#endif
                    }
                }
            }
        }
#endif
    }
}


#ifdef MHD_CONSTRAINED_GRADIENT
/* ============================================================================
 * GradientsIterSpec host hooks (grad_iter>0, slim GasGraddata_out_iter_).
 * Each mirrors the corresponding GradientsSpec hook restricted to the fields
 * the iter>0 writeback consumes (FaceDotB + MIDPOINT PhiGrad), so behaviour is
 * bitwise-identical to the full path on the constrained-gradient passes.
 * ========================================================================== */
void GradientsIterSpec::populate_device_context(const neighbor_loop_args& args,
                                                 DeviceContext& ctx)
{
    Aux *aux = nlr_aux<GradientsIterSpec>(args);
    ctx.grad_iter = (aux != nullptr) ? aux->grad_iter : 0;
}

/* Slim replay of out2particle_GasGrad_iter: FaceDotB (+ MIDPOINT PhiGrad) from
 * the slim accum into passer[i]. Mirrors GradientsSpec::apply_active_writeback's
 * grad_iter>0 branch, reading the dedicated slim PhiGrad field in place of
 * out->Gradients[k].Phi. */
void GradientsIterSpec::apply_active_writeback(const neighbor_loop_args& args,
                                               int /*active_slot*/, int i,
                                               const AccumData& accum_in)
{
    Aux *aux = nlr_aux<GradientsIterSpec>(args);
    struct temporary_data_topass *passer = (aux != nullptr) ? aux->passer : nullptr;
    if(passer == nullptr) {
        /* Defensive: should never be reached while healthy. */
        if(gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(7711, "GradientsIterSpec::apply_active_writeback: host writeback reached without passer",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        return;
    }
    const struct GasGraddata_out_iter_ *out = &accum_in;   /* read-only: slim writeback never mutates accum */

    ASSIGN_ADD_PRESET(passer[i].FaceDotB, out->FaceDotB, 0);
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
    for(int k = 0; k < 3; k++) {
        ASSIGN_ADD_PRESET(passer[i].PhiGrad[k], out->PhiGrad[k], 0);
    }
#endif
}


#endif /* MHD_CONSTRAINED_GRADIENT */

/* ============================================================================
 * GPU-resident gradients pipeline (writeback, MHD constrained-gradient passes,
 * and post-iteration finalization).
 *
 * Dual-backend portability:
 *   - Discrete GPUs (`gizmo_particle_storage_device_reads_in_place() == 0`):
 *     avoids GPU faults on host-preferred P/CellP by staging compact active
 *     inputs/outputs through double-buffered pinned H2D/D2H tiles.
 *   - Coherent/unified GPUs (`device_reads_in_place() == 1`): zero-copy
 *     in-place device reads/writes directly on canonical P_canon / CellP_canon.
 *   - Host-space backends and small staged active sets: standard host path.
 * ========================================================================== */
#if GIZMO_GRADIENTS_GPU_PIPELINE

static constexpr size_t GIZMO_GRAD_DEV_POOL_MAX_BYTES = (size_t)3ULL << 30; /* 3 GiB cap */

/* The ISRF CR model without a tree column depends on the density gradient
 * this pass constructs. Stage its other inputs and evaluate it on the GPU. */
#if defined(MHD_NON_IDEAL) && defined(RT_ISRF_BACKGROUND) && defined(DO_DENSITY_AROUND_NONGAS_PARTICLES) && \
    !defined(COSMIC_RAY_FLUID) && !defined(COSMIC_RAY_SUBGRID_LEBRON) && !defined(RT_USE_TREECOL_FOR_NH)
#define GRAD_NONIDEAL_CR_USES_NEW_GRADRHO
#endif

struct GradCompactIn {
#ifdef MHD_NON_IDEAL
    NonIdealMhdInputs nonideal;
#endif
#ifdef GRAD_NONIDEAL_CR_USES_NEW_GRADRHO
    decltype(particle_data::NumNgb) cr_num_ngb;
#ifdef METALS
    MyFloat cr_metallicity;
    MyFloat cr_iron;
#endif
#endif
    MyFloat Mass;
    MyFloat KernelRadius;
    MyFloat DrkernNgbFactor;
    double  ParticleSize;
    MyDouble Density;
#ifdef GENERAL_RELATIVITY
    double RestMassDensity;
#endif
    MyDouble Pressure;
    MyDouble ConditionNumber;
    SymmetricTensor2<MyDouble> NV_T;
    Vec3<MyDouble> VelPred;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    MyFloat NumNgb;
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION) && defined(SPECIAL_GAS_TREATMENT_IN_HIGHRESREGION)
    Vec3<MyDouble> Pos;   /* the zeta gate's high-res PM softening clamp depends on position */
#endif
#endif
#if defined(DOGRAD_INTERNAL_ENERGY) || defined(CONDUCTION_SPITZER) || defined(VISCOSITY_BRAGINSKII)
    MyDouble InternalEnergyPred;
#endif
#if defined(DOGRAD_SOUNDSPEED) || defined(CONDUCTION_SPITZER) || defined(VISCOSITY_BRAGINSKII)
    double cs_eff;
#endif
#if defined(CONDUCTION_SPITZER) || defined(VISCOSITY_BRAGINSKII)
    double cs_therm;
    double ion_frac;
#endif
#ifdef MAGNETIC
    Vec3<MyDouble> BPred;
    MyDouble divB;
#endif
#ifdef TURB_DIFF_DYNAMIC
    Vec3<MyDouble> Velocity_bar;
    MyDouble MagShear_bar;
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
    MyFloat Metallicity[NUM_METAL_SPECIES];
#endif
#ifdef RADTRANSFER
    MyFloat Rad_E_gamma_Pred[N_RT_FREQ_BINS];
    MyFloat Rad_Kappa[N_RT_FREQ_BINS];
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
    Vec3<MyFloat> Rad_Flux_Pred[N_RT_FREQ_BINS];
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && !defined(RT_OTVET)
    SymmetricTensor2<MyFloat> ET[N_RT_FREQ_BINS];
#endif
#ifdef RT_CHEM_PHOTOION
    MyFloat HI;
#if defined(RT_CHEM_PHOTOION_HE) && defined(RT_PHOTOION_MULTIFREQUENCY)
    MyFloat HeI;
    MyFloat HeII;
#endif
#endif
#if defined(RT_HARD_XRAY) || defined(RT_SOFT_XRAY) || defined(RT_PHOTOELECTRIC) || defined(RT_NUV) || defined(RT_OPTICAL_NIR) || defined(RT_LYMAN_WERNER) || defined(RT_INFRARED)
    double Zfac;
    double kappa_HHe;
#endif
#ifdef RT_INFRARED
    double Dust_Temperature;
    double Radiation_Temperature;
    double zmetals;
    double x_elec;
    double Tgas_pred;
    double k_mol_scale;
#ifdef COOLING
    double ir_x_H0;
    double ir_x_Hp;
#endif
#endif
#endif /* RADTRANSFER */
};

struct GradCompactOut {
    decltype(CellP[0].Gradients) Gradients;
#ifdef MHD_NON_IDEAL
    MyFloat Eta_MHD_OhmicResistivity_Coeff;
    MyFloat Eta_MHD_HallEffect_Coeff;
    MyFloat Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    Vec3<MyFloat> Face_Area;
    int FlagForConstrainedGradients;
#endif
#if defined(TURB_DRIVING) || defined(OUTPUT_VORTICITY)
    Vec3<MyFloat> Vorticity;
#endif
#if (SINGLE_STAR_SINK_FORMATION & 4)
    MyFloat Density_Relative_Maximum_in_Kernel;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    MyFloat AGS_zeta;
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    Vec3<MyFloat> GradRho;
#endif
#ifdef CONDUCTION
    MyFloat Kappa_Conduction;
#endif
#ifdef VISCOSITY
    MyFloat Eta_ShearViscosity;
    MyFloat Zeta_BulkViscosity;
#endif
#ifdef TURB_DIFFUSION
    MyFloat TD_DiffCoeff;
#endif
#ifdef TURB_DIFF_DYNAMIC
    Vec3<MyDouble> Velocity_hat;
    Mat3<MyDouble> VelShear_bar;
    MyDouble MagShear;
    MyDouble MagShear_bar;
#endif
#ifdef RADTRANSFER
    MyFloat Rad_Kappa[N_RT_FREQ_BINS];
#if defined(RT_FLUXLIMITER) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    MyFloat Rad_Flux_Limiter[N_RT_FREQ_BINS];
#endif
#ifdef RT_INFRARED
    MyFloat Dust_Temperature;
    MyFloat Radiation_Temperature;
#endif
#endif
};

#ifdef MHD_CONSTRAINED_GRADIENT
struct GradCgSync {
    int            FlagForConstrainedGradients;
    Vec3<MyDouble> GradB[3];
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
    Vec3<MyDouble> GradPhi;
#endif
};
#endif

static_assert(std::is_trivially_copyable<GradCompactIn>::value,  "GradCompactIn must be trivially copyable");
static_assert(std::is_trivially_copyable<GradCompactOut>::value, "GradCompactOut must be trivially copyable");

#if !defined(METALS_EXACT_PAIRWISE_EXCHANGE) \
    && !defined(MHD_NON_IDEAL) \
    && !HYDRO_REGULAR_GRID_STATIC \
    && !defined(CBE_INTEGRATOR_ON_GAS_MESH) \
    && !defined(TURB_DIFF_DYNAMIC)
#define GIZMO_GRAD_SMALL_FUSED_SUPPORTED 1
#if defined(KOKKOS_ENABLE_HIP)
static constexpr int GIZMO_GRAD_SMALL_FUSED_MAX_ROWS = 4096;
#else
static constexpr int GIZMO_GRAD_SMALL_FUSED_MAX_ROWS = 1024;
#endif
#else
#define GIZMO_GRAD_SMALL_FUSED_SUPPORTED 0
#endif

struct GradDevPool {
    struct temporary_data_topass *d_passer  = nullptr;
    GradCompactIn                *d_in      = nullptr;
    GradCompactOut               *d_out     = nullptr;
#ifdef MHD_CONSTRAINED_GRADIENT
    GradCgSync                   *d_cg_sync = nullptr;
    size_t cap_cg_sync = 0;
#endif
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
    GradientsSpec::ActiveData    *d_small_in  = nullptr;
    struct GasGraddata_out_      *d_small_out = nullptr;
    size_t cap_small_in  = 0;
    size_t cap_small_out = 0;
#endif
    int                          *d_act     = nullptr;
    int                          *d_zm_act  = nullptr;
    int                          *d_zm_out  = nullptr;
    int                          *d_zm_cnt  = nullptr;
    size_t cap_passer = 0;
    size_t cap_in     = 0;
    size_t cap_out    = 0;
    size_t cap_act    = 0;
    size_t cap_zm     = 0;
    int    in_use     = 0;
};

static GradDevPool g_grad_dev_pool;

static void grad_dev_pool_free_all_unfenced(void)
{
    if(g_grad_dev_pool.d_passer) { gizmo_gpu_free_device_unfenced(g_grad_dev_pool.d_passer); g_grad_dev_pool.d_passer = nullptr; }
    if(g_grad_dev_pool.d_in)     { gizmo_gpu_free_device_unfenced(g_grad_dev_pool.d_in);     g_grad_dev_pool.d_in     = nullptr; }
    if(g_grad_dev_pool.d_out)    { gizmo_gpu_free_device_unfenced(g_grad_dev_pool.d_out);    g_grad_dev_pool.d_out    = nullptr; }
#ifdef MHD_CONSTRAINED_GRADIENT
    if(g_grad_dev_pool.d_cg_sync){ gizmo_gpu_free_device_unfenced(g_grad_dev_pool.d_cg_sync);g_grad_dev_pool.d_cg_sync= nullptr; }
    g_grad_dev_pool.cap_cg_sync = 0;
#endif
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
    if(g_grad_dev_pool.d_small_in)  { gizmo_gpu_free_device_unfenced(g_grad_dev_pool.d_small_in);  g_grad_dev_pool.d_small_in  = nullptr; }
    if(g_grad_dev_pool.d_small_out) { gizmo_gpu_free_device_unfenced(g_grad_dev_pool.d_small_out); g_grad_dev_pool.d_small_out = nullptr; }
    g_grad_dev_pool.cap_small_in  = 0;
    g_grad_dev_pool.cap_small_out = 0;
#endif
    if(g_grad_dev_pool.d_act)    { gizmo_gpu_free_device_unfenced(g_grad_dev_pool.d_act);    g_grad_dev_pool.d_act    = nullptr; }
    if(g_grad_dev_pool.d_zm_act) { gizmo_gpu_free_device_unfenced(g_grad_dev_pool.d_zm_act); g_grad_dev_pool.d_zm_act = nullptr; }
    if(g_grad_dev_pool.d_zm_out) { gizmo_gpu_free_device_unfenced(g_grad_dev_pool.d_zm_out); g_grad_dev_pool.d_zm_out = nullptr; }
    if(g_grad_dev_pool.d_zm_cnt) { gizmo_gpu_free_device_unfenced(g_grad_dev_pool.d_zm_cnt); g_grad_dev_pool.d_zm_cnt = nullptr; }
    g_grad_dev_pool.cap_passer = 0;
    g_grad_dev_pool.cap_in     = 0;
    g_grad_dev_pool.cap_out    = 0;
    g_grad_dev_pool.cap_act    = 0;
    g_grad_dev_pool.cap_zm     = 0;
}

static bool grad_yield_prepared_resources();

extern "C" int gradients_dev_pool_trim_if_idle(void)
{
    if(g_grad_dev_pool.in_use > 0 && !grad_yield_prepared_resources()) {return 0;}
    const int had_any = (g_grad_dev_pool.d_passer != nullptr
                      || g_grad_dev_pool.d_in != nullptr
                      || g_grad_dev_pool.d_out != nullptr
#ifdef MHD_CONSTRAINED_GRADIENT
                      || g_grad_dev_pool.d_cg_sync != nullptr
#endif
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
                      || g_grad_dev_pool.d_small_in != nullptr
                      || g_grad_dev_pool.d_small_out != nullptr
#endif
                      || g_grad_dev_pool.d_act != nullptr
                      || g_grad_dev_pool.d_zm_act != nullptr
                      || g_grad_dev_pool.d_zm_out != nullptr
                      || g_grad_dev_pool.d_zm_cnt != nullptr) ? 1 : 0;
    if(had_any) {
        try {
            Kokkos::fence("grad_dev_pool_trim");
        } catch(...) {
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009001, "gradients_dev_pool_trim_if_idle: device fence failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            return 0;
        }
        grad_dev_pool_free_all_unfenced();
    }
    return had_any;
}

extern "C" void gradients_dev_pool_release_all(void)
{
    hydro_gradient_corridor_release_gate();
    g_grad_dev_pool.in_use = 0;
    if(g_grad_dev_pool.d_passer || g_grad_dev_pool.d_in || g_grad_dev_pool.d_out
#ifdef MHD_CONSTRAINED_GRADIENT
       || g_grad_dev_pool.d_cg_sync
#endif
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
       || g_grad_dev_pool.d_small_in || g_grad_dev_pool.d_small_out
#endif
       || g_grad_dev_pool.d_act || g_grad_dev_pool.d_zm_act
       || g_grad_dev_pool.d_zm_out || g_grad_dev_pool.d_zm_cnt) {
        Kokkos::fence("grad_dev_pool_release");
    }
    grad_dev_pool_free_all_unfenced();
}

struct GradDevPoolLease {
    bool held = false;
    GradDevPoolLease() = default;
    void release() {
        if(held) {
            if(g_grad_dev_pool.in_use > 0) {g_grad_dev_pool.in_use--;}
            held = false;
        }
    }
    void take_from(GradDevPoolLease &other) {
        if(&other == this) {return;}
        release();
        held = other.held;
        other.held = false;
    }
    ~GradDevPoolLease() {
        release();
    }
    GradDevPoolLease(const GradDevPoolLease &) = delete;
    GradDevPoolLease &operator=(const GradDevPoolLease &) = delete;
};

struct CorridorGradGateState {
    bool valid = false;
    bool resources_prepared = false;
    bool in_place = false;
    const nlr_external_csr *csr = nullptr;
    int n_act = 0;
    int gate_out[5] = {};
    unsigned long long pool_epoch = 0;
    uint64_t layout_gen = 0;
    int64_t step = -1;
    integertime ti = -1;
    GradDevPoolLease lease;
};
static CorridorGradGateState g_corridor_grad_gate;

void hydro_gradient_corridor_release_gate(void)
{
    g_corridor_grad_gate.resources_prepared = false;
    g_corridor_grad_gate.valid = false;
    g_corridor_grad_gate.csr = nullptr;
    g_corridor_grad_gate.n_act = 0;
    g_corridor_grad_gate.pool_epoch = 0;
    g_corridor_grad_gate.layout_gen = 0;
    g_corridor_grad_gate.step = -1;
    g_corridor_grad_gate.ti = -1;
    g_corridor_grad_gate.lease.release();
}

static bool grad_yield_prepared_resources()
{
    if(!g_corridor_grad_gate.resources_prepared || g_corridor_grad_gate.valid
       || !g_corridor_grad_gate.lease.held || g_grad_dev_pool.in_use != 1) {return false;}
    hydro_gradient_corridor_release_gate();
    return true;
}

void hydro_gradient_corridor_release_prepared_resources(void)
{
    if(g_corridor_grad_gate.resources_prepared && !g_corridor_grad_gate.valid) {hydro_gradient_corridor_release_gate();}
}

struct GradPoolRequired {
    size_t passer = 0, in = 0, out = 0, cg = 0, act = 0;
    size_t small_in = 0, small_out = 0, total = 0;
};

static bool grad_bytes_add(size_t &total, size_t bytes)
{
    if(bytes > size_t(-1) - total) {return false;}
    total += bytes;
    return true;
}

#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
static inline void grad_small_scratch_bytes(size_t &sin_bytes, size_t &sout_bytes)
{
    sin_bytes  = (size_t)GIZMO_GRAD_SMALL_FUSED_MAX_ROWS * sizeof(GradientsSpec::ActiveData);
    sout_bytes = (size_t)GIZMO_GRAD_SMALL_FUSED_MAX_ROWS * sizeof(struct GasGraddata_out_);
}
#endif

static bool grad_pool_required(int n_act, bool in_place, GradPoolRequired &r)
{
    r = {};
    if(n_act <= 0) {return false;}
    const size_t n = (size_t)n_act;
    const auto size_for = [n](size_t item, size_t &bytes) {
        if(item > size_t(-1) / n) {return false;}
        bytes = n * item;
        return true;
    };
    if(!size_for(sizeof(struct temporary_data_topass), r.passer)
       || (in_place && !size_for(sizeof(int), r.act))
       || (!in_place && (!size_for(sizeof(GradCompactIn), r.in)
                        || !size_for(sizeof(GradCompactOut), r.out)))) {return false;}
#ifdef MHD_CONSTRAINED_GRADIENT
    if(!in_place && NUMBER_OF_GRADIENT_ITERATIONS > 1
       && !size_for(sizeof(GradCgSync), r.cg)) {return false;}
#endif
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
    if(in_place && n_act < GIZMO_GRAD_SMALL_FUSED_MAX_ROWS) {
        grad_small_scratch_bytes(r.small_in, r.small_out);
    }
#endif
    return grad_bytes_add(r.total, r.passer) && grad_bytes_add(r.total, r.in)
        && grad_bytes_add(r.total, r.out) && grad_bytes_add(r.total, r.cg)
        && grad_bytes_add(r.total, r.act);
}

static bool grad_pool_covers(const GradPoolRequired &r, bool small)
{
    return g_grad_dev_pool.d_passer && g_grad_dev_pool.cap_passer >= r.passer
        && (!r.in || (g_grad_dev_pool.d_in && g_grad_dev_pool.cap_in >= r.in))
        && (!r.out || (g_grad_dev_pool.d_out && g_grad_dev_pool.cap_out >= r.out))
#ifdef MHD_CONSTRAINED_GRADIENT
        && (!r.cg || (g_grad_dev_pool.d_cg_sync && g_grad_dev_pool.cap_cg_sync >= r.cg))
#endif
        && (!r.act || (g_grad_dev_pool.d_act && g_grad_dev_pool.cap_act >= r.act))
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
        && (!small || (r.small_in && r.small_out && g_grad_dev_pool.d_small_in
            && g_grad_dev_pool.d_small_out && g_grad_dev_pool.cap_small_in >= r.small_in
            && g_grad_dev_pool.cap_small_out >= r.small_out))
#else
        && !small
#endif
        ;
}

#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
static bool grad_pool_retained_bound(size_t &bytes)
{
    bytes = 0;
    const auto add = [&bytes](const void *ptr, size_t request) {
        if(!ptr) {return true;}
        if(!request) {return false;}
        const size_t bound = gizmo_gpu_device_reservation_bound(request);
        return bound >= request && grad_bytes_add(bytes, bound);
    };
    if(g_grad_dev_pool.cap_zm > size_t(-1) / sizeof(int)) {return false;}
    const size_t zm = g_grad_dev_pool.cap_zm * sizeof(int);
    return add(g_grad_dev_pool.d_passer, g_grad_dev_pool.cap_passer)
        && add(g_grad_dev_pool.d_in, g_grad_dev_pool.cap_in)
        && add(g_grad_dev_pool.d_out, g_grad_dev_pool.cap_out)
#ifdef MHD_CONSTRAINED_GRADIENT
        && add(g_grad_dev_pool.d_cg_sync, g_grad_dev_pool.cap_cg_sync)
#endif
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
        && add(g_grad_dev_pool.d_small_in, g_grad_dev_pool.cap_small_in)
        && add(g_grad_dev_pool.d_small_out, g_grad_dev_pool.cap_small_out)
#endif
        && add(g_grad_dev_pool.d_act, g_grad_dev_pool.cap_act)
        && add(g_grad_dev_pool.d_zm_act, zm) && add(g_grad_dev_pool.d_zm_out, zm)
        && add(g_grad_dev_pool.d_zm_cnt, sizeof(int));
}

#endif

static bool grad_dev_pool_acquire(int n_act, bool in_place, size_t d_accums_est, GradDevPoolLease &lease)
{
    if(n_act <= 0) { return false; }
    GradPoolRequired required;
    if(!grad_pool_required(n_act, in_place, required)) {return false;}
    const size_t need_passer = required.passer, need_in = required.in, need_out = required.out;
    [[maybe_unused]] const size_t need_cg = required.cg;
    const size_t need_act = required.act;
    const size_t total_need = required.total;
    if(total_need > GIZMO_GRAD_DEV_POOL_MAX_BYTES) { return false; }

    /* Hold the lease BEFORE computing grow_delta and querying gizmo_device_has_room()
     * so memory pressure trimming cannot evict our own retained pool mid-preflight. */
    g_grad_dev_pool.in_use++;
    lease.held = true;

    size_t grow_delta = 0;
    if(need_passer > g_grad_dev_pool.cap_passer) { grow_delta += need_passer; }
    if(need_in     > g_grad_dev_pool.cap_in)     { grow_delta += need_in; }
    if(need_out    > g_grad_dev_pool.cap_out)    { grow_delta += need_out; }
#ifdef MHD_CONSTRAINED_GRADIENT
    if(need_cg     > g_grad_dev_pool.cap_cg_sync){ grow_delta += need_cg; }
#endif
    if(need_act    > g_grad_dev_pool.cap_act)    { grow_delta += need_act; }

    if(!gizmo_device_has_room(grow_delta + d_accums_est, 0.55)) {
        g_grad_dev_pool.in_use--;
        lease.held = false;
        return false;
    }

    auto ensure_buf = [&](void **ptr, size_t *cap, size_t need, const char *tag) -> bool {
        if(need == 0 || (*ptr != nullptr && *cap >= need)) { return true; }
        if(*ptr != nullptr) {
            Kokkos::fence("grad_dev_pool_grow");
            gizmo_gpu_free_device_unfenced(*ptr);
            *ptr = nullptr;
            *cap = 0;
        }
        void *p = gizmo_gpu_alloc_device(need, tag);
        if(p == nullptr) { return false; }
        *ptr = p;
        *cap = need;
        return true;
    };

    if(!ensure_buf((void **)&g_grad_dev_pool.d_passer, &g_grad_dev_pool.cap_passer, need_passer, "grad_dev_passer")
    || !ensure_buf((void **)&g_grad_dev_pool.d_in,     &g_grad_dev_pool.cap_in,     need_in,     "grad_dev_in")
    || !ensure_buf((void **)&g_grad_dev_pool.d_out,    &g_grad_dev_pool.cap_out,    need_out,    "grad_dev_out")
#ifdef MHD_CONSTRAINED_GRADIENT
    || !ensure_buf((void **)&g_grad_dev_pool.d_cg_sync,&g_grad_dev_pool.cap_cg_sync,need_cg,     "grad_dev_cg_sync")
#endif
    || !ensure_buf((void **)&g_grad_dev_pool.d_act,    &g_grad_dev_pool.cap_act,    need_act,    "grad_dev_act")) {
        try { Kokkos::fence("grad_dev_pool_acquire_fail"); } catch(...) {}
        grad_dev_pool_free_all_unfenced();
        g_grad_dev_pool.in_use--;
        lease.held = false;
        return false;
    }

#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
    /* Best-effort fixed-cap scratch (<GIZMO_GRAD_SMALL_FUSED_MAX_ROWS) for single-kernel fused
     * ordered_small_rows gradients; pre-warm on any in-place acquire (using a
     * non-trimming HBM check on >=GIZMO_GRAD_SMALL_FUSED_MAX_ROWS steps) so queued GradFirstSegment
     * is ready from the very first small step without triggering idle-pool trims. */
    if(in_place && (g_grad_dev_pool.d_small_in == nullptr || g_grad_dev_pool.d_small_out == nullptr)) {
        size_t need_sin = 0, need_sout = 0;
        grad_small_scratch_bytes(need_sin, need_sout);
        const bool small_fits = (n_act < GIZMO_GRAD_SMALL_FUSED_MAX_ROWS)
            ? (gizmo_device_has_room(need_sin + need_sout, 0.55) != 0)
            : (gizmo_gpu_let_hbm_fits(need_sin + need_sout) != 0);
        if(small_fits) {
            if(!g_grad_dev_pool.d_small_in) {
                void *p = gizmo_gpu_alloc_device(need_sin, "grad_dev_small_in");
                if(p) { g_grad_dev_pool.d_small_in = (GradientsSpec::ActiveData *)p; g_grad_dev_pool.cap_small_in = need_sin; }
            }
            if(!g_grad_dev_pool.d_small_out && g_grad_dev_pool.d_small_in) {
                void *p = gizmo_gpu_alloc_device(need_sout, "grad_dev_small_out");
                if(p) { g_grad_dev_pool.d_small_out = (struct GasGraddata_out_ *)p; g_grad_dev_pool.cap_small_out = need_sout; }
            }
        }
    }
#endif

    return true;
}

template <typename T, typename PackFn>
static int grad_stream_h2d_gather(T *d_dst, const int *active_list, int n_act, PackFn &&pack_fn)
{
    if(n_act <= 0) { return 0; }
    void *pin_slots[2] = {nullptr, nullptr};
    size_t slot_bytes = 0;
    if(!gizmo_gpu_copy_staging_get_slots(&pin_slots[0], &pin_slots[1], &slot_bytes) || slot_bytes < sizeof(T)) {
        gizmo_request_controlled_stop(7711, "grad_stream_h2d_gather: pinned copy staging unavailable", __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    const size_t tile_max_sz = slot_bytes / sizeof(T);
    const int tile_max = (tile_max_sz > (size_t)INT_MAX) ? INT_MAX : (int)tile_max_sz;
    Kokkos::DefaultExecutionSpace exec;
    GizmoGpuEvent ev[2];
    const int have_ev = (ev[0].create() == 0 && ev[1].create() == 0) ? 1 : 0;
    if(!have_ev) { ev[0].destroy(); ev[1].destroy(); }
    int ev_ok[2] = {0, 0};
    int in_flight[2] = {0, 0};
    int err = 0;
    int slot = 0;

    for(int off = 0; off < n_act && !err; off += tile_max) {
        const int cnt = (n_act - off < tile_max) ? (n_act - off) : tile_max;
        if(in_flight[slot]) {
            if(ev_ok[slot]) {
                if(ev[slot].synchronize() != 0) { err = 1; break; }
            } else {
                try { exec.fence("grad_h2d_wait"); } catch(const std::exception &) { err = 1; break; }
            }
            in_flight[slot] = 0;
            ev_ok[slot] = 0;
        }
        T *h_buf = (T *)pin_slots[slot];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
        for(int k = 0; k < cnt; k++) {
            pack_fn(active_list[off + k], h_buf[k]);
        }
        const size_t copy_bytes = (size_t)cnt * sizeof(T);
        try {
            Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                d_v((char *)(d_dst + off), copy_bytes);
            Kokkos::View<const char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                h_v((const char *)h_buf, copy_bytes);
            Kokkos::deep_copy(exec, d_v, h_v);
        } catch(const std::exception &) {
            err = 1;
            break;
        }
        ev_ok[slot] = (have_ev && ev[slot].record(exec) == 0) ? 1 : 0;
        if(!ev_ok[slot]) {
            try { exec.fence("grad_h2d_rec_fb"); } catch(const std::exception &) { err = 1; break; }
        }
        in_flight[slot] = 1;
        slot ^= 1;
    }
    if(have_ev) {
        for(int s = 0; s < 2; s++) {
            if(!err && in_flight[s] && ev_ok[s] && ev[s].synchronize() != 0) { err = 1; }
        }
        ev[0].destroy(); ev[1].destroy();
    } else if(!err && (in_flight[0] || in_flight[1])) {
        try { exec.fence("grad_h2d_done"); } catch(const std::exception &) { err = 1; }
    }
    if(err) {
        try { exec.fence("grad_h2d_err"); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "grad_stream_h2d_gather: recovery fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(7711, fmsg, __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(7711, "grad_stream_h2d_gather: H2D transfer failed", __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 0;
}

template <typename T, typename UnpackFn>
static int grad_stream_d2h_scatter(const T *d_src, const int *active_list, int n_act, UnpackFn &&unpack_fn)
{
    if(n_act <= 0) { return 0; }
    void *pin_slots[2] = {nullptr, nullptr};
    size_t slot_bytes = 0;
    if(!gizmo_gpu_copy_staging_get_slots(&pin_slots[0], &pin_slots[1], &slot_bytes) || slot_bytes < sizeof(T)) {
        gizmo_request_controlled_stop(7711, "grad_stream_d2h_scatter: pinned copy staging unavailable", __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    const size_t tile_max_sz = slot_bytes / sizeof(T);
    const int tile_max = (tile_max_sz > (size_t)INT_MAX) ? INT_MAX : (int)tile_max_sz;
    Kokkos::DefaultExecutionSpace exec;
    GizmoGpuEvent ev[2];
    const int have_ev = (ev[0].create() == 0 && ev[1].create() == 0) ? 1 : 0;
    if(!have_ev) { ev[0].destroy(); ev[1].destroy(); }
    int ev_ok[2] = {0, 0};
    int in_flight[2] = {0, 0};
    int err = 0;

    auto launch_tile = [&](int off, int cnt, int slot) {
        const size_t copy_bytes = (size_t)cnt * sizeof(T);
        try {
            Kokkos::View<char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                h_v((char *)pin_slots[slot], copy_bytes);
            Kokkos::View<const char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                d_v((const char *)(d_src + off), copy_bytes);
            Kokkos::deep_copy(exec, h_v, d_v);
        } catch(const std::exception &) {
            err = 1;
            return;
        }
        ev_ok[slot] = (have_ev && ev[slot].record(exec) == 0) ? 1 : 0;
        if(!ev_ok[slot]) {
            try { exec.fence("grad_d2h_rec_fb"); } catch(const std::exception &) { err = 1; return; }
        }
        in_flight[slot] = 1;
    };

    const int first_cnt = (n_act < tile_max) ? n_act : tile_max;
    launch_tile(0, first_cnt, 0);
    int slot = 0;
    for(int off = 0; off < n_act && !err; off += tile_max) {
        const int cnt = (n_act - off < tile_max) ? (n_act - off) : tile_max;
        const int next_off = off + cnt;
        const int next_slot = slot ^ 1;
        if(next_off < n_act) {
            const int next_cnt = (n_act - next_off < tile_max) ? (n_act - next_off) : tile_max;
            launch_tile(next_off, next_cnt, next_slot);
        }
        if(err) { break; }
        if(in_flight[slot]) {
            if(ev_ok[slot]) {
                if(ev[slot].synchronize() != 0) { err = 1; break; }
            } else {
                try { exec.fence("grad_d2h_wait"); } catch(const std::exception &) { err = 1; break; }
            }
            in_flight[slot] = 0;
            ev_ok[slot] = 0;
        }
        const T *h_buf = (const T *)pin_slots[slot];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
        for(int k = 0; k < cnt; k++) {
            unpack_fn(active_list[off + k], h_buf[k]);
        }
        slot = next_slot;
    }
    if(have_ev) {
        for(int s = 0; s < 2; s++) {
            if(!err && in_flight[s] && ev_ok[s] && ev[s].synchronize() != 0) { err = 1; }
        }
        ev[0].destroy(); ev[1].destroy();
    } else if(!err && (in_flight[0] || in_flight[1])) {
        try { exec.fence("grad_d2h_done"); } catch(const std::exception &) { err = 1; }
    }
    if(err) {
        try { exec.fence("grad_d2h_err"); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "grad_stream_d2h_scatter: recovery fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(7711, fmsg, __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(7711, "grad_stream_d2h_scatter: D2H transfer failed", __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 0;
}

bool GradientsSpec::device_writeback_enabled(const neighbor_loop_args& args, int num_active)
{
    const Aux *aux = nlr_aux<GradientsSpec>(args);
    return (aux != nullptr && aux->use_gpu_writeback != 0 && aux->d_passer != nullptr
            && num_active > 0 && num_active == aux->gpu_num_active);
}

KOKKOS_INLINE_FUNCTION
static void grad_zero_row_in_place_impl(struct temporary_data_topass &pass,
                                        struct particle_data *phase_p,
                                        struct gas_cell_data *phase_cell,
                                        int i,
                                        double smoothInv_d)
{
    constexpr size_t passer_elem_bytes = sizeof(struct temporary_data_topass);
    constexpr size_t passer_u64_words  = passer_elem_bytes / sizeof(uint64_t);
    static_assert(alignof(struct temporary_data_topass) >= alignof(uint64_t),
                  "temporary_data_topass must be 8-byte aligned for u64 zeroing");
    uint8_t *pb = reinterpret_cast<uint8_t *>(&pass);
    uint64_t *pw = reinterpret_cast<uint64_t *>(pb);
    for(size_t w = 0; w < passer_u64_words; ++w) {pw[w] = 0ULL;}
    for(size_t b = passer_u64_words * sizeof(uint64_t); b < passer_elem_bytes; ++b) {pb[b] = 0u;}
#ifdef TURB_DIFF_DYNAMIC
    phase_cell[i].Velocity_hat = phase_cell[i].Velocity_bar * smoothInv_d;
#else
    (void)smoothInv_d;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    phase_p[i].AGS_zeta = 0;
#else
    (void)phase_p;
#endif
    phase_cell[i].Gradients.Density  = {};
    phase_cell[i].Gradients.Pressure = {};
    phase_cell[i].Gradients.Velocity = {};
#ifdef GENERAL_RELATIVITY
    phase_cell[i].Gradients.RestMassDensity = {};
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
    phase_cell[i].Gradients.InternalEnergy = {};
#endif
#ifdef COSMIC_RAY_FLUID
    for(int k2 = 0; k2 < N_CR_PARTICLE_BINS; k2++) { phase_cell[i].Gradients.CosmicRayPressure[k2] = {}; }
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
    for(int k2 = 0; k2 < N_RT_FREQ_BINS; k2++) { phase_cell[i].Gradients.Rad_E_gamma_ET[k2] = {}; }
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
    for(int k2 = 0; k2 < N_RT_FREQ_BINS; k2++) {
        for(int k3 = 0; k3 < 3; k3++) { phase_cell[i].Gradients.Rad_E_gamma_Grad[k2][k3] = 0; }
        for(int k4 = 0; k4 < 3; k4++) for(int k5 = 0; k5 < 3; k5++) { phase_cell[i].Gradients.Rad_Flux_Grad[k2][k4][k5] = 0; }
    }
#endif
#ifdef DOGRAD_SOUNDSPEED
    phase_cell[i].Gradients.SoundSpeed = {};
#endif
#ifdef MAGNETIC
#ifndef MHD_CONSTRAINED_GRADIENT
    phase_cell[i].Gradients.B = {};
#else
    phase_cell[i].Face_Area = {};
#endif
#if defined(DIVBCLEANING_DEDNER) && !defined(MHD_CONSTRAINED_GRADIENT_MIDPOINT)
    phase_cell[i].Gradients.Phi = {};
#endif
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
    for(int k2 = 0; k2 < NUM_METAL_SPECIES; k2++) { phase_cell[i].Gradients.Metallicity[k2] = {}; }
#endif
}

KOKKOS_INLINE_FUNCTION
static void grad_apply_wb_row_impl(struct temporary_data_topass &pass,
                                   const struct GasGraddata_out_ &out,
                                   struct particle_data *P_canon,
                                   struct gas_cell_data *CellP_canon,
                                   int i,
                                   const GradCompactIn *d_in,
                                   GradCompactOut *d_out,
                                   int aa,
                                   int in_place,
                                   int grad_iter)
{
#ifdef MHD_CONSTRAINED_GRADIENT
    if(grad_iter > 0) {
        pass.FaceDotB += out.FaceDotB;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
        for(int k = 0; k < 3; k++) { pass.PhiGrad[k] += out.Gradients[k].Phi; }
#endif
        return;
    }
    pass.FaceDotB += out.FaceDotB;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
    for(int k = 0; k < 3; k++) { pass.PhiGrad[k] += out.Gradients[k].Phi; }
#endif
#else
    (void)grad_iter;
#endif

    auto &G = in_place ? CellP_canon[i].Gradients : d_out[aa].Gradients;
    if(out.MaxDistance > pass.MaxDistance) { pass.MaxDistance = out.MaxDistance; }

    if(out.Maxima.Density  > pass.Maxima.Density)  { pass.Maxima.Density  = out.Maxima.Density; }
    if(out.Minima.Density  < pass.Minima.Density)  { pass.Minima.Density  = out.Minima.Density; }
    if(out.Maxima.Pressure > pass.Maxima.Pressure) { pass.Maxima.Pressure = out.Maxima.Pressure; }
    if(out.Minima.Pressure < pass.Minima.Pressure) { pass.Minima.Pressure = out.Minima.Pressure; }
    for(int k = 0; k < 3; k++) {
        G.Density[k]  += out.Gradients[k].Density;
        G.Pressure[k] += out.Gradients[k].Pressure;
    }
#ifdef GENERAL_RELATIVITY
    if(out.Maxima.RestMassDensity > pass.Maxima.RestMassDensity) { pass.Maxima.RestMassDensity = out.Maxima.RestMassDensity; }
    if(out.Minima.RestMassDensity < pass.Minima.RestMassDensity) { pass.Minima.RestMassDensity = out.Minima.RestMassDensity; }
    for(int k = 0; k < 3; k++) { G.RestMassDensity[k] += out.Gradients[k].RestMassDensity; }
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
    if(out.Maxima.InternalEnergy > pass.Maxima.InternalEnergy) { pass.Maxima.InternalEnergy = out.Maxima.InternalEnergy; }
    if(out.Minima.InternalEnergy < pass.Minima.InternalEnergy) { pass.Minima.InternalEnergy = out.Minima.InternalEnergy; }
    for(int k = 0; k < 3; k++) { G.InternalEnergy[k] += out.Gradients[k].InternalEnergy; }
#endif
#ifdef DOGRAD_SOUNDSPEED
    if(out.Maxima.SoundSpeed > pass.Maxima.SoundSpeed) { pass.Maxima.SoundSpeed = out.Maxima.SoundSpeed; }
    if(out.Minima.SoundSpeed < pass.Minima.SoundSpeed) { pass.Minima.SoundSpeed = out.Minima.SoundSpeed; }
    for(int k = 0; k < 3; k++) { G.SoundSpeed[k] += out.Gradients[k].SoundSpeed; }
#endif
    for(int j = 0; j < 3; j++) {
        if(out.Maxima.Velocity[j] > pass.Maxima.Velocity[j]) { pass.Maxima.Velocity[j] = out.Maxima.Velocity[j]; }
        if(out.Minima.Velocity[j] < pass.Minima.Velocity[j]) { pass.Minima.Velocity[j] = out.Minima.Velocity[j]; }
        for(int k = 0; k < 3; k++) { G.Velocity[j][k] += out.Gradients[k].Velocity[j]; }
    }
#ifdef TURB_DIFF_DYNAMIC
    for(int j = 0; j < 3; j++) {
        if(out.Maxima.Velocity_bar[j] > pass.Maxima.Velocity_bar[j]) { pass.Maxima.Velocity_bar[j] = out.Maxima.Velocity_bar[j]; }
        if(out.Minima.Velocity_bar[j] < pass.Minima.Velocity_bar[j]) { pass.Minima.Velocity_bar[j] = out.Minima.Velocity_bar[j]; }
        if(in_place) { CellP_canon[i].Velocity_hat[j] += out.Velocity_hat[j]; }
        else         { d_out[aa].Velocity_hat[j]      += out.Velocity_hat[j]; }
        for(int k = 0; k < 3; k++) { pass.GradVelocity_bar[j][k] += out.Gradients[k].Velocity_bar[j]; }
    }
#endif
#ifdef MAGNETIC
#ifdef MHD_CONSTRAINED_GRADIENT
    Vec3<MyFloat> &fa = in_place ? CellP_canon[i].Face_Area : d_out[aa].Face_Area;
    for(int j = 0; j < 3; j++) {
        fa[j] += out.Face_Area[j];
        for(int k = 0; k < 3; k++) {
            pass.BGrad[j][k]      += out.Gradients[k].B[j];
            pass.FaceCrossX[j][k] += out.FaceCrossX[j][k];
        }
    }
#endif
    for(int j = 0; j < 3; j++) {
        if(out.Maxima.B[j] > pass.Maxima.B[j]) { pass.Maxima.B[j] = out.Maxima.B[j]; }
        if(out.Minima.B[j] < pass.Minima.B[j]) { pass.Minima.B[j] = out.Minima.B[j]; }
#ifndef MHD_CONSTRAINED_GRADIENT
        for(int k = 0; k < 3; k++) { G.B[j][k] += out.Gradients[k].B[j]; }
#endif
    }
#ifdef DIVBCLEANING_DEDNER
    if(out.Maxima.Phi > pass.Maxima.Phi) { pass.Maxima.Phi = out.Maxima.Phi; }
    if(out.Minima.Phi < pass.Minima.Phi) { pass.Minima.Phi = out.Minima.Phi; }
#ifndef MHD_CONSTRAINED_GRADIENT_MIDPOINT
    for(int k = 0; k < 3; k++) { G.Phi[k] += out.Gradients[k].Phi; }
#endif
#endif
#endif /* MAGNETIC */
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
    for(int j = 0; j < NUM_METAL_SPECIES; j++) {
        if(out.Maxima.Metallicity[j] > pass.Maxima.Metallicity[j]) { pass.Maxima.Metallicity[j] = out.Maxima.Metallicity[j]; }
        if(out.Minima.Metallicity[j] < pass.Minima.Metallicity[j]) { pass.Minima.Metallicity[j] = out.Minima.Metallicity[j]; }
        for(int k = 0; k < 3; k++) { G.Metallicity[j][k] += out.Gradients[k].Metallicity[j]; }
    }
#endif
#ifdef COSMIC_RAY_FLUID
    for(int j = 0; j < N_CR_PARTICLE_BINS; j++) {
#ifdef GRADIENT_TRANSPORT_FIELDS_SLOPE_LIMITED
        if(out.Maxima.CosmicRayPressure[j] > pass.Maxima.CosmicRayPressure[j]) { pass.Maxima.CosmicRayPressure[j] = out.Maxima.CosmicRayPressure[j]; }
        if(out.Minima.CosmicRayPressure[j] < pass.Minima.CosmicRayPressure[j]) { pass.Minima.CosmicRayPressure[j] = out.Minima.CosmicRayPressure[j]; }
#endif
        for(int k = 0; k < 3; k++) { G.CosmicRayPressure[j][k] += out.Gradients[k].CosmicRayPressure[j]; }
    }
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
    for(int j = 0; j < N_RT_FREQ_BINS; j++) {
#ifdef GRADIENT_TRANSPORT_FIELDS_SLOPE_LIMITED
        if(out.Maxima.Rad_E_gamma[j] > pass.Maxima.Rad_E_gamma[j]) { pass.Maxima.Rad_E_gamma[j] = out.Maxima.Rad_E_gamma[j]; }
        if(out.Minima.Rad_E_gamma[j] < pass.Minima.Rad_E_gamma[j]) { pass.Minima.Rad_E_gamma[j] = out.Minima.Rad_E_gamma[j]; }
#endif
        for(int k = 0; k < 3; k++) { pass.Gradients_Rad_E_gamma[j][k] += out.Gradients[k].Rad_E_gamma[j]; }
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
        for(int k_d = 0; k_d < 3; k_d++) {
            if(out.Maxima.Rad_Flux[j][k_d] > pass.Maxima.Rad_Flux[j][k_d]) { pass.Maxima.Rad_Flux[j][k_d] = out.Maxima.Rad_Flux[j][k_d]; }
            if(out.Minima.Rad_Flux[j][k_d] < pass.Minima.Rad_Flux[j][k_d]) { pass.Minima.Rad_Flux[j][k_d] = out.Minima.Rad_Flux[j][k_d]; }
            for(int k = 0; k < 3; k++) { G.Rad_Flux_Grad[j][k_d][k] += out.Gradients[k].Rad_Flux[j][k_d]; }
        }
#endif
    }
#ifdef RT_COMPGRAD_ET_IN_NGB_LOOP
    const SymmetricTensor2<MyDouble> &nv_t_i = in_place ? CellP_canon[i].NV_T : d_in[aa].NV_T;
    for(int k_freq = 0; k_freq < N_RT_FREQ_BINS; k_freq++) {
        for(int k_xyz = 0; k_xyz < 3; k_xyz++) {
            for(int j_xyz = 0; j_xyz < 3; j_xyz++) {
                for(int i_xyz = 0; i_xyz < 3; i_xyz++) {
                    G.Rad_E_gamma_ET[k_freq][k_xyz] +=
                        nv_t_i[j_xyz][i_xyz] * out.Gradients[i_xyz].Rad_E_gamma_ET[k_freq][k_xyz][j_xyz];
                }
            }
        }
    }
#endif
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    if(in_place) { P_canon[i].AGS_zeta += out.AGS_zeta; }
    else         { d_out[aa].AGS_zeta  += out.AGS_zeta; }
#else
    (void)P_canon;
#endif
#if HYDRO_REGULAR_GRID_STATIC
    if(out.rg_mask != 0u) {
        for(int d = 0; d < 3; d++) {
            for(int s = 0; s < 4; s++) {
                const unsigned int bit = (1u << (4 * d + s));
                if((out.rg_mask & bit) != 0u) {
                    pass.rg_mask |= bit;
                    pass.rg_drho[d][s] = out.rg_drho[d][s];
                    pass.rg_dP[d][s]   = out.rg_dP[d][s];
                    for(int k2 = 0; k2 < 3; k2++) { pass.rg_dv[k2][d][s] = out.rg_dv[k2][d][s]; }
#ifdef DOGRAD_INTERNAL_ENERGY
                    pass.rg_du[d][s]  = out.rg_du[d][s];
#endif
#ifdef DOGRAD_SOUNDSPEED
                    pass.rg_dcs[d][s] = out.rg_dcs[d][s];
#endif
#if defined(MAGNETIC) && !defined(MHD_CONSTRAINED_GRADIENT)
                    for(int k2 = 0; k2 < 3; k2++) { pass.rg_dB[k2][d][s] = out.rg_dB[k2][d][s]; }
#endif
                }
            }
        }
    }
#endif
    (void)d_in; (void)d_out; (void)aa; (void)i;
}

void GradientsSpec::apply_active_writeback_device(const neighbor_loop_args& args,
                                                  const int *d_active_chunk,
                                                  int chunk_offset,
                                                  int chunk_count,
                                                  const AccumData *d_accums,
                                                  struct particle_data *P_canon,
                                                  struct gas_cell_data *CellP_canon)
{
    const Aux *aux = nlr_aux<GradientsSpec>(args);
    if(aux == nullptr || chunk_count <= 0) { return; }
    struct temporary_data_topass *d_passer = aux->d_passer;
    const GradCompactIn  *d_in  = (const GradCompactIn *)aux->d_grad_in;
    GradCompactOut       *d_out = (GradCompactOut *)aux->d_grad_out;
    const int in_place = aux->gpu_in_place;
    const int grad_iter = aux->grad_iter;
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    int *const touched_list = s_metal_touched_list, *const touched_count = s_metal_touched_count;
    const int n_gas_local = N_gas;
#endif

    GIZMO_GPU_ENSURE_ALL_FRESH();
    Kokkos::parallel_for("grad_dev_wb", chunk_count, KOKKOS_LAMBDA(const int kk) {
        const int aa = chunk_offset + kk;
        const int i  = d_active_chunk[kk];
        const struct GasGraddata_out_ &out = d_accums[kk];
        struct temporary_data_topass &pass = d_passer[aa];

#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
        /* the row's own count, as the host writeback adds it: neighbours' counts are already in */
        if(grad_iter == 0 && out.MetalExchangeNumPairs > 0
           && Kokkos::atomic_fetch_add(&CellP_canon[i].MetalExchangeNumPairs, out.MetalExchangeNumPairs) == 0
           && i < n_gas_local && touched_count) {
            const int slot = Kokkos::atomic_fetch_add(touched_count, 1);
            if(slot < METAL_EXCHANGE_TOUCHED_CAP) {touched_list[slot] = i;}
        }
#endif
        grad_apply_wb_row_impl(pass, out, P_canon, CellP_canon, i, d_in, d_out, aa, in_place, grad_iter);
    });
}

#ifdef MHD_CONSTRAINED_GRADIENT
bool GradientsIterSpec::device_writeback_enabled(const neighbor_loop_args& args, int num_active)
{
    const Aux *aux = nlr_aux<GradientsIterSpec>(args);
    return (aux != nullptr && aux->use_gpu_writeback != 0 && aux->d_passer != nullptr
            && num_active > 0 && num_active == aux->gpu_num_active);
}

void GradientsIterSpec::apply_active_writeback_device(const neighbor_loop_args& args,
                                                      const int *d_active_chunk,
                                                      int chunk_offset,
                                                      int chunk_count,
                                                      const AccumData *d_accums,
                                                      struct particle_data * /*P_canon*/,
                                                      struct gas_cell_data * /*CellP_canon*/)
{
    const Aux *aux = nlr_aux<GradientsIterSpec>(args);
    if(aux == nullptr || chunk_count <= 0) { return; }
    struct temporary_data_topass *d_passer = aux->d_passer;
    (void)d_active_chunk;

    GIZMO_GPU_ENSURE_ALL_FRESH();
    Kokkos::parallel_for("grad_iter_dev_wb", chunk_count, KOKKOS_LAMBDA(const int kk) {
        const int aa = chunk_offset + kk;
        const struct GasGraddata_out_iter_ &out = d_accums[kk];
        d_passer[aa].FaceDotB += out.FaceDotB;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
        for(int k = 0; k < 3; k++) { d_passer[aa].PhiGrad[k] += out.PhiGrad[k]; }
#endif
    });
}
#endif /* MHD_CONSTRAINED_GRADIENT */

#else /* !GIZMO_GRADIENTS_GPU_PIPELINE */

extern "C" int  gradients_dev_pool_trim_if_idle(void) { return 0; }
extern "C" void gradients_dev_pool_release_all(void) {}
bool hydro_gradient_corridor_preflight(int gate_in[5]) { (void)gate_in; return false; }
void hydro_gradient_corridor_publish_gate(const int gate_out[5], unsigned long long pool_epoch)
{
    (void)gate_out; (void)pool_epoch;
}
void hydro_gradient_corridor_release_gate(void) {}
bool hydro_gradient_corridor_prepare_resources(int n, size_t *bytes)
{
    (void)n; if(bytes) {*bytes = 0;} return false;
}
void hydro_gradient_corridor_release_prepared_resources(void) {}

#endif /* GIZMO_GRADIENTS_GPU_PIPELINE */

#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
/* ============================================================================
 * The transported-fields-only gradient pass of the transport sub-steps.
 * Row scratch and the rows' search radii are sized to the active rows and held
 * across the sub-steps of one step (released by
 * hydro_transport_gradients_release after the last).
 * ========================================================================== */
static std::vector<struct transport_gradient_passer> g_transport_grad_passer;
static std::vector<double> g_transport_grad_query_radii;

void TransportGradientsSpec::apply_active_writeback(const neighbor_loop_args& args, int active_slot, int i,
                                                    const AccumData& accum)
{
    Aux *aux = nlr_aux<TransportGradientsSpec>(args);
    gradient_transport_writeback(i, aux->passer[active_slot], accum);
#ifdef GRADIENT_TRANSPORT_FIELDS_SLOPE_LIMITED
    MAX_ADD(aux->passer[active_slot].MaxDistance, accum.MaxDistance, 0);   /* as GradientsSpec's writeback: the limiter's reach */
#endif
}

#ifdef TRANSPORT_GRADIENTS_DIRECT_FASTPATH
extern bool transport_gradients_evaluate_gpu(
    struct particle_data *, struct gas_cell_data *,
    int, int *, int, int64_t *, int *, int64_t,
    int, struct transport_grad_pair_weight *, int64_t, int, int);
#endif

/* Recompute, for the active gas of the shared symmetric list (gizmo_sym_*, the
 * sub-steps' topology, with ghost values current), the transported-field
 * gradients and what derives from them (gradient_transport_finalize), from the
 * current transported values. Collective: every rank calls it on every sub-step. */
void hydro_transport_gradients_refresh(int n_rows, int transport_sub,
                                       struct transport_grad_pair_weight *grad_weights,
                                       int64_t grad_weight_pairs,
                                       int run_on_host)
{
    if(!gizmo_sym_any_active_global) {return;}   /* the same answer on every rank */
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
    const int update_gas_and_ir_kappas = 1;
#else
    const int update_gas_and_ir_kappas = (transport_sub == 0) ? 1 : 0;
#endif
#ifdef TRANSPORT_GRADIENTS_DIRECT_FASTPATH
    if(n_rows > 0) {
        extern int64_t transport_subcycle_prefix_pairs(int n_rows);
        const int64_t csr_pairs_now = transport_subcycle_prefix_pairs(n_rows);
        const bool device_opacity = transport_gradients_evaluate_gpu(P, CellP, NumPart,
                                         gizmo_sym_active_indices, n_rows,
                                         gizmo_sym_csr_offsets(),
                                         gizmo_sym_neighbor_list.neighbors,
                                         csr_pairs_now, transport_sub,
                                         grad_weights, grad_weight_pairs,
                                         run_on_host, update_gas_and_ir_kappas);
#if !defined(COSMIC_RAY_FLUID) || defined(CRFLUID_EVOLVE_SCATTERINGWAVES) || defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED)
        if(device_opacity) {return;}
#endif
        (void)device_opacity;
#if (defined(RADTRANSFER) && !defined(TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU)) || (defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED))
        if(!transport_subcycle_require_host_rows()) {return;}
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows))
#endif
        for(int aa = 0; aa < n_rows; aa++) {
            const int i = gizmo_sym_active_indices[aa];
#if defined(RADTRANSFER) && !defined(TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU)
            if(!device_opacity) {rt_update_kappas_for_cell(i, update_gas_and_ir_kappas, P, CellP);}
#endif
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED)
            for(int k = 0; k < N_CR_PARTICLE_BINS; k++) { CellP[i].CosmicRayDiffusionCoeff[k] = 0; }
            if(CellP[i].Density > 0 && P[i].Mass > 0) {
                CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients(i, P, CellP);
            }
#endif
        }
#endif
    }
    return;
#else
    (void)grad_weights; (void)grad_weight_pairs; (void)run_on_host;
    if(n_rows > 0 && !transport_subcycle_require_host_rows()) {return;}
    g_transport_grad_passer.resize((size_t)(n_rows > 0 ? n_rows : 1));
    struct transport_gradient_passer *passer = g_transport_grad_passer.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows))
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        memset(&passer[aa], 0, sizeof(struct transport_gradient_passer));
        gradient_transport_zero(gizmo_sym_active_indices[aa]);
    }

    if(!gizmo_sym_ensure_host_csr()) {return;}
    nlr_external_csr csr;
    gizmo_sym_external_csr_view(&csr, g_transport_grad_query_radii, "transport sub-steps", nullptr, n_rows);
    TransportGradientsAux aux;
    aux.passer = passer;
    neighbor_loop_args args = nlr_default_args();
    args.aux               = &aux;
    args.active_list       = csr.active_indices;
    args.num_active        = csr.num_active;
    args.external_csr      = &csr;
    args.dispatch_override = NlrForceMode::A;
    run_neighbor_loop<TransportGradientsSpec>(args);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows))
#endif
    for(int aa = 0; aa < n_rows; aa++) {
        const int i = gizmo_sym_active_indices[aa];
#ifdef GRADIENT_TRANSPORT_FIELDS_SLOPE_LIMITED
        const struct gradient_slope_limiter_settings limiter = gradient_slope_limiter_settings_for(i, passer[aa].MaxDistance);
#else
        const struct gradient_slope_limiter_settings limiter = {0, 0, 0, 0, 0};   /* no limiter acts on these fields */
#endif
        gradient_transport_finalize(i, passer[aa], limiter, update_gas_and_ir_kappas);
    }
#endif /* TRANSPORT_GRADIENTS_DIRECT_FASTPATH */
}

void hydro_transport_gradients_release(void)
{
    std::vector<struct transport_gradient_passer>().swap(g_transport_grad_passer);
    std::vector<double>().swap(g_transport_grad_query_radii);
}
#endif /* TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS */


/* ============================================================================
 * Toplevel: hydro_gradient_calc — replaces the legacy walker in the retired
 * hydro/gradients.cc. Structure:
 *
 *   0. TURB_DIFF_DYNAMIC: smooth Velocity_bar on its owners, so the refresh
 *      below ships the value the pair term reads on neighbours.
 *   1. Corridor ghost-value refresh (Mode A; topology was built once at
 *      gizmo_hydro_corridor_begin — this function builds nothing); without
 *      a writer of this stage compiled, only the pool-identity check.
 *   2. Allocate GasGradDataPasser off the mymalloc LIFO stack (local
 *      std::vector — symlist stays at LIFO top, refresh is unobstructed).
 *   3. Host-side zero of CellP[i].Gradients.* / passer[i] / etc.
 *   4. Invalidate arena (host mutated state the next kernel reads).
 *   5. MHD-CG outer loop:
 *        a. Zero per-iter passer fields (FaceDotB / PhiGrad).
 *        b. Set aux.grad_iter; build args (corridor CSR in Mode A;
 *           corridor-built active list in Mode B).
 *        c. run_neighbor_loop<GradientsSpec>(args).
 *        d. Host between-iter MHD-CG block (slope-limit B / CG correction
 *           sweeps / MIDPOINT Phi-gradient build).
 *        e. corridor ghost-refresh BEFORE next iter (NTask>1 MHD_CG only;
 *           skipped after final iter).
 *   6. SERIAL post-iter finalization loop (OMP parallelization needs a
 *      per-i purity audit of calculate_and_assign_* first).
 *   7. No final refresh here — hydro_force refreshes at its own top.
 * ========================================================================== */
#ifdef MHD_CONSTRAINED_GRADIENT
/* Compact ghost record for between-iteration MHD constrained-gradient refreshes:
 * carries only the fields mutated by the host CG block between grad_iter and
 * grad_iter + 1 (FlagForConstrainedGradients, Gradients.B, and optional
 * Gradients.Phi), avoiding a full particle_data + gas_cell_data exchange. */
struct mhd_cg_iter_ghost_payload {
    int            flag_cg;
    Vec3<MyDouble> grad_B[3];
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
    Vec3<MyDouble> grad_Phi;
#endif
};

KOKKOS_INLINE_FUNCTION
static void mhd_cg_iter_pack_one(const struct particle_data *P_d, const struct gas_cell_data *C_d,
                                 int ngas, int index, struct mhd_cg_iter_ghost_payload &p)
{
    if(P_d[index].Type != 0 || index >= ngas) {
        p = {};
    } else {
        p.flag_cg = C_d[index].FlagForConstrainedGradients;
        for(int k = 0; k < 3; k++) { p.grad_B[k] = C_d[index].Gradients.B[k]; }
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
        p.grad_Phi = C_d[index].Gradients.Phi;
#endif
    }
}

KOKKOS_INLINE_FUNCTION
static void mhd_cg_iter_unpack_one(const struct particle_data *P_d, struct gas_cell_data *C_d,
                                   int index, const struct mhd_cg_iter_ghost_payload &p)
{
    if(P_d[index].Type != 0) { return; }
    C_d[index].FlagForConstrainedGradients = p.flag_cg;
    for(int k = 0; k < 3; k++) { C_d[index].Gradients.B[k] = p.grad_B[k]; }
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
    C_d[index].Gradients.Phi = p.grad_Phi;
#endif
}

static void mhd_cg_iter_ghost_pack(int index, char *dst)
{
    struct mhd_cg_iter_ghost_payload p;
    mhd_cg_iter_pack_one(P, CellP, N_gas, index, p);
    memcpy(dst, &p, sizeof(p));
}

static void mhd_cg_iter_ghost_unpack(int index, const char *src)
{
    struct mhd_cg_iter_ghost_payload p;
    memcpy(&p, src, sizeof(p));
    mhd_cg_iter_unpack_one(P, CellP, index, p);
}

static int mhd_cg_iter_pack_finish_deferred(int n)
{
    return gizmo_gpu_check_last_error("mhd_cg_iter_pack_dev", n, 0);
}

static int mhd_cg_iter_ghost_pack_device(const int *d_slots, char *d_buf, int n, size_t rb)
{
    if(rb != sizeof(struct mhd_cg_iter_ghost_payload)
       || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host()) {
        return 0;
    }
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    auto phase = device_begin(fields(FG_GEOM) | fields(FG_GRAD), 0, "mhd_cg_iter_ghost_pack_device");
    const auto *P_d = phase.p;
    const struct gas_cell_data *C_d = phase.cell;
    const int ngas = N_gas;
    auto *dst_arr = reinterpret_cast<struct mhd_cg_iter_ghost_payload *>(d_buf);
    try {
        const Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("mhd_cg_iter_pack_dev", Kokkos::RangePolicy<>(exec, 0, n),
            KOKKOS_LAMBDA(const int k) {
                mhd_cg_iter_pack_one(P_d, C_d, ngas, d_slots[k], dst_arr[k]);
            });
        device_end(phase);
        if(ghost_pack_fence_deferred()) {
            /* Caller immediately chains same-stream D2H + fence + deferred finish (no intervening host acquire). */
            if(gizmo_gpu_check_launch_error("mhd_cg_iter_pack_dev", n)) {
                try {exec.fence("mhd_cg_iter_pack_launch_err");}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "mhd_cg_iter_ghost_pack_device: launch-error recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                return -1;
            }
            ghost_pack_note_deferred_launch(mhd_cg_iter_pack_finish_deferred, n);
            return 1;
        }
        exec.fence("mhd_cg_iter_pack_dev_fence");
        if(gizmo_gpu_check_last_error("mhd_cg_iter_pack_dev", n, 0)) {return -1;}
    } catch(...) {
        if(phase.p) {device_end(phase);}
        try { Kokkos::fence("mhd_cg_iter_pack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "mhd_cg_iter_ghost_pack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "mhd_cg_iter_ghost_pack_device: kernel failed", __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

static void mhd_cg_iter_prepare_host_pack()
{
    try {Kokkos::DefaultExecutionSpace().fence("mhd_cg_iter_host_pack");}
    catch(...) {
        gizmo_request_controlled_stop(90009001, "MHD-CG completion before host pack failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
}

static int mhd_cg_iter_ghost_unpack_device_impl(const int *d_slots, const char *d_buf, int n, size_t rb,
                                                const int * /*h_slots*/, int class_id, bool allow_async)
{
    if(rb != sizeof(struct mhd_cg_iter_ghost_payload)
       || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_default_space_is_host()) {
        return 0;
    }
    const Kokkos::DefaultExecutionSpace exec;
    if(n == -2) {
        if(!allow_async) {return 1;}
        try {
            exec.fence("mhd_cg_iter_unpack_drain");
            if(gizmo_gpu_check_last_error("mhd_cg_iter_unpack_drain", 0, 0)) {return -1;}
        } catch(...) {
            gizmo_request_controlled_stop(90009001, "mhd_cg_iter_ghost_unpack_device: drain fence failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            return -1;
        }
        return 1;
    }
    if(!d_slots && !d_buf && n == 0) {return 1;}
    if(n <= 0) {return 1;}
    auto phase = device_begin(fields(FG_GEOM), fields(FG_GRAD), "mhd_cg_iter_ghost_unpack_device");
    const auto *P_d = phase.p;
    struct gas_cell_data *C_d = phase.cell;
    const auto *src_arr = reinterpret_cast<const struct mhd_cg_iter_ghost_payload *>(d_buf);
    const bool need_fence = !allow_async || class_id < 0 || gizmo_sym_num_active == 0
        || gizmo_gpu_memory_is_host_coherent();
    try {
        Kokkos::parallel_for("mhd_cg_iter_unpack_dev", Kokkos::RangePolicy<>(exec, 0, n),
            KOKKOS_LAMBDA(const int k) {
                mhd_cg_iter_unpack_one(P_d, C_d, d_slots[k], src_arr[k]);
            });
        device_end(phase);
        if(need_fence) {
            exec.fence("mhd_cg_iter_unpack_dev_fence");
            if(gizmo_gpu_check_last_error("mhd_cg_iter_unpack_dev", n, 0)) {return -1;}
        } else {
            if(gizmo_gpu_check_launch_error("mhd_cg_iter_unpack_dev", n)) {return -1;}
        }
    } catch(...) {
        if(phase.p) {device_end(phase);}
        try { exec.fence("mhd_cg_iter_unpack_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "mhd_cg_iter_ghost_unpack_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "mhd_cg_iter_ghost_unpack_device: kernel failed", __FILE__, __LINE__, __FUNCTION__);
        return -1;
    }
    return 1;
}

static int mhd_cg_iter_ghost_unpack_device(const int *d_slots, const char *d_buf, int n, size_t rb,
                                           const int *h_slots, int class_id)
{
    return mhd_cg_iter_ghost_unpack_device_impl(d_slots, d_buf, n, rb, h_slots, class_id, false);
}

static int mhd_cg_iter_ghost_unpack_device_async(const int *d_slots, const char *d_buf, int n, size_t rb,
                                                 const int *h_slots, int class_id)
{
    return mhd_cg_iter_ghost_unpack_device_impl(d_slots, d_buf, n, rb, h_slots, class_id, true);
}
#endif /* MHD_CONSTRAINED_GRADIENT */

#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
static bool grad_csr_small_ok(const nlr_external_csr *csr, int n_act)
{
    if(n_act == 0) {return true;}
    if(n_act < 0 || !csr || !csr->device) {return false;}
    const auto *list = csr->device;
    if(list->num_active != n_act || !list->offsets || list->host_only_empty_offsets) {return false;}
    bool count_admitted = false;
    if(gpu_ngb_has_pending(list)) {
        const auto &pending = list->pending_device;
        count_admitted = gpu_ngb_queued_metadata_valid(list)
            && pending.capacity <= (int64_t)INT_MAX;
    } else if(list->host_count_ready) {
        count_admitted = list->total_pairs >= 0 && list->total_pairs <= (int64_t)INT_MAX
            && (list->total_pairs == 0 || list->neighbors);
    } else if(gpu_ngb_resident_count_valid(list)) {
        count_admitted = list->pair_capacity > 0 && list->pair_capacity <= (int64_t)INT_MAX;
    }
    return count_admitted
        && csr->search_mode == GradientsSpec::search_mode
        && csr->type_mask == GradientsSpec::neighbor_type_mask
        && csr->neighbor_radius_scale == 1.0
        && csr->radius_policy == GradientsSpec::radius_policy
        && (NTask == 1 || (ghost_pool_is_live() && csr->pool_epoch == ghost_provenance_epoch()));
}
#endif

#if GIZMO_GRADIENTS_GPU_PIPELINE
/* Value-owned launch inputs; storage remains owned by the enclosing gradient call. */
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
struct GradSmallInitArgs {
    const int *d_act;
    struct temporary_data_topass *d_passer;
    struct particle_data *phase_p;
    struct gas_cell_data *phase_cell;
    GradientsSpec::ActiveData *d_small_in;
    struct GasGraddata_out_ *d_small_out;
    GradientsSpec::DeviceContext dctx;
    NlrCommonScalars cs;
    const int64_t *d_offsets;
    const int *d_neighbors;
    int row_count;
    gpu_ngb_pending_device_view_t producer_dependency{};
};

#if defined(KOKKOS_ENABLE_HIP)
static constexpr int kSmallTeamWidth = 64;
using GradSmallTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 2>>;
template <class TeamMember, int kSmallTeamWidth>
struct GradSmallInitTeamKernel : GradSmallInitArgs {
    KOKKOS_INLINE_FUNCTION
    void operator()(const TeamMember &team) const
    {
        if(!producer_dependency.allows_work()) {return;}
        const int aa   = team.league_rank();
        const int lane = team.team_rank();
        const int i    = d_act[aa];
        GradientsSpec::ActiveData &active = d_small_in[aa];
        struct GasGraddata_out_   &accum  = d_small_out[aa];
        if(lane == 0) {
            grad_zero_row_in_place_impl(d_passer[aa], phase_p, phase_cell, i, 0.0);
            GradientsSpec::load_active_into(active, dctx, aa, i, (double)phase_p[i].KernelRadius, cs);
        }
        team.team_barrier();
        const int64_t start = d_offsets[aa];
        const int64_t end   = d_offsets[aa + 1];
        const int row_len   = (end > start) ? (int)(end - start) : 0;
        if(row_len > 0) {
            GradientsSpec::template reduce_row<true>(active, dctx, d_neighbors + start, row_len,
                                                     accum, lane, kSmallTeamWidth);
            if(lane == 0) {
                grad_apply_wb_row_impl(d_passer[aa], accum, phase_p, phase_cell, i, nullptr, nullptr, aa, 1, 0);
            }
        }
    }
};
#else
struct GradSmallInitRangeKernel : GradSmallInitArgs {
    KOKKOS_INLINE_FUNCTION
    void operator()(const int aa) const
    {
        if(!producer_dependency.allows_work()) {return;}
        const int i = d_act[aa];
        grad_zero_row_in_place_impl(d_passer[aa], phase_p, phase_cell, i, 0.0);
        GradientsSpec::ActiveData &active = d_small_in[aa];
        struct GasGraddata_out_   &accum  = d_small_out[aa];
        GradientsSpec::zero_accum(accum);
        GradientsSpec::load_active_into(active, dctx, aa, i, (double)phase_p[i].KernelRadius, cs);
        NoScatter scatter{};
        IdentitySidecar id{};
        const int64_t start = d_offsets[aa];
        const int64_t end   = d_offsets[aa + 1];
        for(int64_t nn = start; nn < end; ++nn) {
            const int j = d_neighbors[nn];
            const auto nb = GradientsSpec::load_neighbor(dctx, j, id, active);
            GradientsSpec::pair_kernel(active, nb, accum, scatter, cs);
        }
        grad_apply_wb_row_impl(d_passer[aa], accum, phase_p, phase_cell, i, nullptr, nullptr, aa, 1, 0);
    }
};
#endif

static bool grad_small_init_resources_ok()
{
#if defined(KOKKOS_ENABLE_HIP)
    static int admitted = -1;
    if(admitted < 0) {
        try {
            const GradSmallTeamPolicy policy(1, kSmallTeamWidth);
            const GradSmallInitTeamKernel<GradSmallTeamPolicy::member_type, kSmallTeamWidth> probe{GradSmallInitArgs{}};
            admitted = policy.team_size_max(probe, Kokkos::ParallelForTag()) >= kSmallTeamWidth;
        } catch(...) {admitted = 0;}
    }
    return admitted != 0;
#else
    return true; // RangePolicy selects its launch shape for the actual functor.
#endif
}
#endif

bool hydro_gradient_corridor_prepare_resources(int num_active, size_t *retained_bytes)
{
    if(retained_bytes) {*retained_bytes = 0;}
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED && defined(MHD_CONSTRAINED_GRADIENT) \
    && !defined(HYDRO_VOLUME_CORRECTIONS) && !defined(TURB_DIFF_DYNAMIC)
    constexpr bool has_forward_boundary = NUMBER_OF_GRADIENT_ITERATIONS > 1;
    /* Called after import: any repaired row has at most NumPart entries. */
    if(!has_forward_boundary || NTask <= 1 || !gizmo_sym_all_active_gas_eligible
       || gizmo_hydro_corridor_mg_step()
       || NumPart <= 0 || num_active > INT_MAX / NumPart
       || !retained_bytes || num_active <= 0 || num_active >= GIZMO_GRAD_SMALL_FUSED_MAX_ROWS
       || gizmo_gpu_default_space_is_host() || gizmo_gpu_memory_is_host_coherent()
       || !gizmo_particle_storage_device_reads_in_place() || gizmo_controlled_stop_local_reason()
       || g_grad_dev_pool.in_use != 0 || g_corridor_grad_gate.valid
       || g_corridor_grad_gate.lease.held || g_corridor_grad_gate.resources_prepared) {return false;}
    GradPoolRequired required;
    size_t retained = 0;
    if(!grad_pool_required(num_active, true, required)
       || !grad_pool_covers(required, true) || !grad_small_init_resources_ok()
       || !grad_pool_retained_bound(retained)
       || !gpu_ngb_queued_consumer_fits(num_active, retained)) {return false;}
    g_grad_dev_pool.in_use++;
    g_corridor_grad_gate.lease.held = true;
    g_corridor_grad_gate.resources_prepared = true;
    g_corridor_grad_gate.in_place = true;
    g_corridor_grad_gate.n_act = num_active;
    g_corridor_grad_gate.step = All.NumCurrentTiStep;
    g_corridor_grad_gate.ti = All.Ti_Current;
    *retained_bytes = retained;
    return true;
#else
    (void)num_active;
    return false;
#endif
}

#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED && defined(MHD_CONSTRAINED_GRADIENT) \
    && !defined(HYDRO_VOLUME_CORRECTIONS) && !defined(TURB_DIFF_DYNAMIC)
struct GradPreparedRetentionCtx {
    int num_active;
    int64_t step;
    integertime ti;
};

static bool hydro_gradient_prepared_retention_valid(const void *ctx, size_t retained_bytes)
{
    if(!ctx) {return false;}
    const auto &c = *static_cast<const GradPreparedRetentionCtx *>(ctx);
    GradPoolRequired required;
    size_t now = 0;
    return g_corridor_grad_gate.resources_prepared && !g_corridor_grad_gate.valid
        && g_corridor_grad_gate.lease.held && g_grad_dev_pool.in_use == 1
        && g_corridor_grad_gate.n_act == c.num_active && g_corridor_grad_gate.step == c.step
        && g_corridor_grad_gate.ti == c.ti && c.step == All.NumCurrentTiStep && c.ti == All.Ti_Current
        && !gizmo_controlled_stop_local_reason()
        && grad_pool_required(c.num_active, true, required)
        && grad_pool_covers(required, true)
        && grad_pool_retained_bound(now) && now <= retained_bytes;
}

static bool hydro_gradient_prepared_sym_builder(struct particle_data *P_host, int num_total,
                                                int *active_indices, int num_active,
                                                neighbor_list_t *out, double search_radius_factor,
                                                int try_heap, gpu_neighbor_list_t *keep_device,
                                                int copy_host_neighbors, double *raw_radii_out,
                                                const int *device_active_indices)
{
    /* try_heap (keep_for_substeps) is unused on device_only (copy_host_neighbors == 0), and
     * GradFirstSegment settles gizmo_sym_neighbor_list_device in mhd_cg_iter before grad_iter 1,
     * well before hydro_force or transport_subcycle consume the CSR. */
    size_t retained_bytes = 0;
    if(copy_host_neighbors != 0 || keep_device != &gizmo_sym_neighbor_list_device
       || out != &gizmo_sym_neighbor_list || raw_radii_out != nullptr
       || search_radius_factor != 1.0 || !device_active_indices
       || NTask <= 1 || !ghost_pool_is_live() || gizmo_hydro_corridor_mg_step()
       || num_active <= 0 || num_active >= GIZMO_GRAD_SMALL_FUSED_MAX_ROWS
       || !hydro_gradient_corridor_prepare_resources(num_active, &retained_bytes)) {
        return false;
    }
    const GradPreparedRetentionCtx ctx{num_active, All.NumCurrentTiStep, All.Ti_Current};
    gpu_ngb_queued_request_t req{};
    req.stable_destination = &gizmo_sym_neighbor_list_device;
    req.enable = true;
    req.consumer_retained_bytes = retained_bytes;
    req.consumer_retention_certified = true;
    req.consumer_retention_valid = &hydro_gradient_prepared_retention_valid;
    req.consumer_retention_context = &ctx;
    gpu_build_symmetric_neighbor_list(P_host, num_total, active_indices, num_active, out,
                                      search_radius_factor, try_heap, keep_device,
                                      copy_host_neighbors, raw_radii_out, device_active_indices, &req);
    if(!gpu_ngb_has_pending(keep_device)) {
        hydro_gradient_corridor_release_prepared_resources();
    }
    return true;
}
#endif

#ifdef MHD_CONSTRAINED_GRADIENT
struct GradNonfinalCgArgs {
    const int *d_act;
    struct temporary_data_topass *d_passer;
    GradCompactIn *d_in;
    GradCompactOut *d_out;
    GradCgSync *d_cg_sync;
    struct particle_data *phase_p;
    struct gas_cell_data *phase_cell;
    int ip;
    int need_cg_sync;
    int row_count;
    gpu_ngb_pending_device_view_t producer_dependency{};
};

struct GradNonfinalCgKernel : GradNonfinalCgArgs {
    KOKKOS_INLINE_FUNCTION
    void operator()(const int aa) const
    {
        if(!producer_dependency.allows_work()) {return;}
        const int i = ip ? d_act[aa] : 0;
        const double mass_i = ip ? (double)phase_p[i].Mass : (double)d_in[aa].Mass;
        const double h_i    = ip ? (double)phase_p[i].KernelRadius : (double)d_in[aa].KernelRadius;
        const double drk_i  = ip ? (double)phase_p[i].DrkernNgbFactor : (double)d_in[aa].DrkernNgbFactor;
        const double psize  = ip ? phase_p[i].Get_Particle_Size() : d_in[aa].ParticleSize;
        const double rho_i  = ip ? (double)phase_cell[i].Density : (double)d_in[aa].Density;
        const double P_i    = ip ? (double)phase_cell[i].Pressure : (double)d_in[aa].Pressure;
        const double cnum_i = ip ? (double)phase_cell[i].ConditionNumber : (double)d_in[aa].ConditionNumber;
        const SymmetricTensor2<MyDouble> &nv_t_i = ip ? phase_cell[i].NV_T : d_in[aa].NV_T;
        const Vec3<MyDouble> BPred_i = ip ? phase_cell[i].BPred : d_in[aa].BPred;
        const double divB_i = ip ? (double)phase_cell[i].divB : (double)d_in[aa].divB;
        const Vec3<MyFloat> Face_Area_i = ip ? phase_cell[i].Face_Area : d_out[aa].Face_Area;

        Mat3<MyDouble> gB{};
        Vec3<MyDouble> gPhi{};
        int flag_cg = 1;
        gradient_mhd_cg_apply_cell_impl(mass_i, h_i, drk_i, psize, rho_i, P_i, cnum_i,
                                        nv_t_i, BPred_i, divB_i, Face_Area_i, d_passer[aa],
                                        gB, gPhi, flag_cg);
        if(ip) {
            phase_cell[i].FlagForConstrainedGradients = flag_cg;
            phase_cell[i].Gradients.B = gB;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
            phase_cell[i].Gradients.Phi = gPhi;
#endif
        } else {
            d_out[aa].FlagForConstrainedGradients = flag_cg;
            d_out[aa].Gradients.B = gB;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
            d_out[aa].Gradients.Phi = gPhi;
#endif
            if(need_cg_sync) {
                d_cg_sync[aa].FlagForConstrainedGradients = flag_cg;
                for(int k = 0; k < 3; k++) { d_cg_sync[aa].GradB[k] = gB[k]; }
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
                d_cg_sync[aa].GradPhi = gPhi;
#endif
            }
        }
        (void)gPhi;
    }
};
#endif

#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED && defined(MHD_CONSTRAINED_GRADIENT)
/* The enclosing invocation owns the lease and closes this frame before refresh mutates ghosts. */
struct GradFirstSegment {
    GradSmallInitArgs init;
    GradNonfinalCgArgs cg{};
    GradDevPoolLease &lease;
    const nlr_external_csr *csr;
    const Kokkos::DefaultExecutionSpace exec;
    gpu_ngb_pending_token_t token;
    uint64_t layout, row_order;
    unsigned long long ghost_epoch;
    integertime ti;
    int64_t step;
    int num_total;
    bool cg_captured = false, closed = false, replay_queued = false;

    GradFirstSegment(const GradSmallInitArgs &a, GradDevPoolLease &l,
                     const nlr_external_csr *c, const Kokkos::DefaultExecutionSpace &e)
        : init(a), lease(l), csr(c), exec(e), token(c->device->pending_token),
          layout(c->layout.generation), row_order(c->row_order),
          ghost_epoch(ghost_provenance_epoch()), ti(All.Ti_Current),
          step(All.NumCurrentTiStep), num_total(NumPart) {}
    GradFirstSegment(const GradFirstSegment &) = delete;
    GradFirstSegment &operator=(const GradFirstSegment &) = delete;

    bool live() const {
        GradPoolRequired required;
        const auto *now = gizmo_hydro_corridor_external_csr(false);
        return lease.held && g_grad_dev_pool.in_use > 0 && now == csr && now && now->device
            && now->device == &gizmo_sym_neighbor_list_device && now->num_active == init.row_count
            && now->row_order == row_order && row_order != 0 && now->layout.generation == layout
            && layout == particle_arena::layout_stamp().generation
            && ghost_epoch == ghost_provenance_epoch() && ti == All.Ti_Current
            && step == All.NumCurrentTiStep && num_total == NumPart && num_total > 0
            && init.row_count > 0 && init.row_count < GIZMO_GRAD_SMALL_FUSED_MAX_ROWS
            && init.row_count <= INT_MAX / num_total && gizmo_sym_all_active_gas_eligible
            && gizmo_particle_storage_device_reads_in_place() && !gizmo_gpu_memory_is_host_coherent()
            && !gizmo_gpu_default_space_is_host() && grad_csr_small_ok(now, init.row_count)
            && grad_pool_required(init.row_count, true, required) && grad_pool_covers(required, true)
            && init.d_act == now->device->d_active
            && init.d_passer == g_grad_dev_pool.d_passer
            && init.d_small_in == g_grad_dev_pool.d_small_in && init.d_small_out == g_grad_dev_pool.d_small_out
            && !gizmo_controlled_stop_local_reason();
    }
    bool token_live() const {
        const auto &list = gizmo_sym_neighbor_list_device;
        return list.pending_token.owner == token.owner && list.pending_token.generation == token.generation
            && gpu_ngb_queued_metadata_valid(&list);
    }
    void clear_dependencies() {
        init.producer_dependency = {};
        cg.producer_dependency = {};
    }
    void stop_and_drain(const char *reason) noexcept {
        closed = true;
        if(!gizmo_controlled_stop_local_reason()) {
            gizmo_request_controlled_stop(7712, reason, __FILE__, __LINE__, __FUNCTION__);
        }
        try {
            exec.fence("grad_first_segment_stop");
            gpu_ngb_drain_pending();
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "first gradient segment drain failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        clear_dependencies();
        replay_queued = false;
    }
    bool capture_cg(const GradNonfinalCgArgs &a) {
        if(closed || !live() || !token_live() || a.row_count != init.row_count
           || a.d_act != init.d_act || a.d_passer != init.d_passer || a.ip != 1 || a.need_cg_sync
           || !a.producer_dependency.queued || a.producer_dependency.generation != token.generation
           || a.producer_dependency.ready != init.producer_dependency.ready
           || a.producer_dependency.count != init.producer_dependency.count
           || a.producer_dependency.error != init.producer_dependency.error
           || a.producer_dependency.drift_error != init.producer_dependency.drift_error) {
            stop_and_drain("first gradient segment changed before CG submission");
            return false;
        }
        cg = a;
        cg_captured = true;
        return true;
    }
    void replay() {
        const auto *list = csr->device;
        init.d_offsets = list->offsets;
        init.d_neighbors = list->neighbors;
        GIZMO_GPU_ENSURE_ALL_FRESH();
        auto phase = device_begin(gradient_reads, gradient_writes, "grad_gpu_small_init_pairs_wb");
        init.phase_p = phase.p; init.phase_cell = phase.cell;
        init.dctx.P = phase.p; init.dctx.P_write = phase.p; init.dctx.CellP = phase.cell;
        init.dctx.num_total = NumPart;
        try {
            replay_queued = true;
#if defined(KOKKOS_ENABLE_HIP)
            const GradSmallTeamPolicy policy(exec, init.row_count, kSmallTeamWidth);
            Kokkos::parallel_for("grad_gpu_small_init_pairs_wb", policy,
                GradSmallInitTeamKernel<GradSmallTeamPolicy::member_type, kSmallTeamWidth>{init});
#else
            Kokkos::parallel_for("grad_gpu_small_init_pairs_wb",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, init.row_count), GradSmallInitRangeKernel{init});
#endif
        } catch(...) {device_end(phase); throw;}
        device_end(phase);
        phase = device_begin(gradient_reads, gradient_writes, "grad_gpu_mhd_cg");
        cg.phase_p = phase.p; cg.phase_cell = phase.cell;
        try {
            Kokkos::parallel_for("grad_gpu_mhd_cg",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, cg.row_count), GradNonfinalCgKernel{cg});
        } catch(...) {device_end(phase); throw;}
        device_end(phase);
    }
    static ghost_pack_completion_t pack_fenced(void *ctx, const int *slots, char *buffer, int n, size_t rb) {
        auto &frame = *static_cast<GradFirstSegment *>(ctx);
        if(frame.closed) {
            frame.replay_queued = false; // this invocation also certifies the preceding queue has completed
            return gizmo_controlled_stop_local_reason() ? ghost_pack_completion_t::Stopped : ghost_pack_completion_t::Ready;
        }
        if(gizmo_controlled_stop_local_reason()) {
            frame.stop_and_drain("first gradient segment stopped before pack");
            return ghost_pack_completion_t::Stopped;
        }
        try {
            gpu_ngb_completion_t outcome;
            auto &list = gizmo_sym_neighbor_list_device;
            if(frame.token_live()) {outcome = gpu_ngb_settle_pending(&list, true);}
            else if(!gpu_ngb_completed_outcome(frame.token, &outcome)) {
                frame.stop_and_drain("first gradient segment lost producer outcome");
                return ghost_pack_completion_t::Stopped;
            }
            frame.clear_dependencies();
            if(outcome == gpu_ngb_completion_t::Stopped || !frame.cg_captured || !frame.live()) {
                frame.stop_and_drain("first gradient segment completion is invalid");
                return ghost_pack_completion_t::Stopped;
            }
            frame.closed = true;
            if(outcome == gpu_ngb_completion_t::Ready) {return ghost_pack_completion_t::Ready;}
            if(n < 0 || rb != sizeof(mhd_cg_iter_ghost_payload) || (n > 0 && (!slots || !buffer))) {
                frame.stop_and_drain("first gradient segment pack target is invalid");
                return ghost_pack_completion_t::Stopped;
            }
            frame.replay();
            if(gizmo_gpu_check_launch_error("grad_first_segment_replay", frame.init.row_count)
               || (n > 0 && mhd_cg_iter_ghost_pack_device(slots, buffer, n, rb) <= 0)) {
                frame.stop_and_drain("first gradient segment replay pack failed");
                return ghost_pack_completion_t::Stopped;
            }
            return ghost_pack_completion_t::RepackQueued;
        } catch(...) {
            frame.stop_and_drain("first gradient segment replay failed");
            return ghost_pack_completion_t::Stopped;
        }
    }
    void after_refresh() {
        if(!closed) {stop_and_drain("first gradient segment completion hook was skipped");}
        else if(gizmo_controlled_stop_local_reason() && replay_queued) {stop_and_drain("first gradient segment refresh stopped");}
        else {replay_queued = false;}
    }
    ~GradFirstSegment() {
        if(!closed || replay_queued) {stop_and_drain("first gradient segment left scope before completion");}
    }
};
#endif

static void hydro_gradient_calc_gpu_pipeline(const nlr_external_csr *corridor_csr_init,
                                             int n_act, bool in_place,
                                             GradDevPoolLease &lease,
                                             const std::vector<int> &zero_mass_gas,
                                             bool skip_initial_stop_poll,
                                             bool all_ordered_rows,
                                             bool all_small_fused,
                                             bool *shadow_updated_inline_out)
{
    if(shadow_updated_inline_out) { *shadow_updated_inline_out = false; }
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED && defined(MHD_CONSTRAINED_GRADIENT)
    std::optional<GradFirstSegment> first_segment;
    auto capture_first = [&](const GradSmallInitArgs &first, const nlr_external_csr *csr,
                             const Kokkos::DefaultExecutionSpace &exec) -> bool {
        if(!first.producer_dependency.queued) {return true;}
        if(!first_segment) {first_segment.emplace(first, lease, csr, exec);}
        if(!all_small_fused || !in_place || !zero_mass_gas.empty() || NTask <= 1
           || NUMBER_OF_GRADIENT_ITERATIONS <= 1 || !first_segment->live() || !first_segment->token_live()) {
            first_segment->stop_and_drain("first gradient segment admission changed");
            return false;
        }
        return true;
    };
#else
    (void)lease;
#endif
    struct temporary_data_topass *d_passer = (n_act > 0) ? g_grad_dev_pool.d_passer : nullptr;
    GradCompactIn                *d_in     = (n_act > 0) ? g_grad_dev_pool.d_in     : nullptr;
    GradCompactOut               *d_out    = (n_act > 0) ? g_grad_dev_pool.d_out    : nullptr;
#ifdef MHD_CONSTRAINED_GRADIENT
    GradCgSync                   *d_cg_sync = (n_act > 0) ? g_grad_dev_pool.d_cg_sync : nullptr;
#endif
    const int *d_act = nullptr;
    auto select_device_rows = [&](const nlr_external_csr *csr) -> const int * {
        if(n_act == 0) {return nullptr;}
        if(csr && csr->device && csr->device->d_active && csr->device->num_active == n_act
           && csr->layout.generation == particle_arena::layout_stamp().generation) {
            return static_cast<const int *>(csr->device->d_active);
        }
        const int *rows = (csr && csr->num_active == n_act) ? csr->active_indices : gizmo_sym_active_indices;
        if(!rows || !gizmo_gpu_copy_to_device_staged(g_grad_dev_pool.d_act, rows, (size_t)n_act * sizeof(int))) {
            gizmo_request_controlled_stop(7711, "gradients could not stage compatibility rows",
                                          __FILE__, __LINE__, __FUNCTION__);
            return static_cast<const int *>(nullptr);
        }
        return static_cast<const int *>(g_grad_dev_pool.d_act);
    };
    const int *act_host = corridor_csr_init->active_indices;

    if(in_place) {
        d_act = select_device_rows(corridor_csr_init);
    } else {
        auto pack_in = [](int i, GradCompactIn &in) {
#ifdef GRAD_NONIDEAL_CR_USES_NEW_GRADRHO
            in.nonideal = gather_nonideal_mhd_inputs(i, P, CellP, false);
            in.cr_num_ngb = P[i].NumNgb;
#ifdef METALS
            in.cr_metallicity = P[i].Metallicity[0];
            in.cr_iron = 0;
#if (NUM_METAL_SPECIES > 10)
            in.cr_iron = P[i].Metallicity[10];
#endif
#endif
#elif defined(MHD_NON_IDEAL)
            in.nonideal = gather_nonideal_mhd_inputs(i, P, CellP);
#endif
            in.Mass            = P[i].Mass;
            in.KernelRadius    = P[i].KernelRadius;
            in.DrkernNgbFactor = P[i].DrkernNgbFactor;
            in.ParticleSize    = P[i].Get_Particle_Size();
            in.Density         = CellP[i].Density;
#ifdef GENERAL_RELATIVITY
            in.RestMassDensity = gr_get_primitive_density(CellP[i].Density, CellP[i].VelPred, &CellP[i].gr, CellP[i].gr.limiter);
#endif
            in.Pressure        = CellP[i].Pressure;
            in.ConditionNumber = CellP[i].ConditionNumber;
            in.NV_T            = CellP[i].NV_T;
            in.VelPred         = CellP[i].VelPred;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
            in.NumNgb          = P[i].NumNgb;
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION) && defined(SPECIAL_GAS_TREATMENT_IN_HIGHRESREGION)
            in.Pos             = P[i].Pos;
#endif
#endif
#if defined(DOGRAD_INTERNAL_ENERGY) || defined(CONDUCTION_SPITZER) || defined(VISCOSITY_BRAGINSKII)
            in.InternalEnergyPred = CellP[i].InternalEnergyPred;
#endif
#if defined(DOGRAD_SOUNDSPEED) || defined(CONDUCTION_SPITZER) || defined(VISCOSITY_BRAGINSKII)
            in.cs_eff = CellP[i].effective_soundspeed();
#endif
#if defined(CONDUCTION_SPITZER) || defined(VISCOSITY_BRAGINSKII)
            in.cs_therm = CellP[i].thermal_soundspeed();
            in.ion_frac = 1.0;
#ifdef COOLING
            in.ion_frac = CellP[i].Ne / (1. + 2. * yhelium(i, P));
#endif
#endif
#ifdef MAGNETIC
            in.BPred = CellP[i].BPred;
            in.divB  = CellP[i].divB;
#endif
#ifdef TURB_DIFF_DYNAMIC
            in.Velocity_bar = CellP[i].Velocity_bar;
            in.MagShear_bar = CellP[i].MagShear_bar;
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
            for(int k = 0; k < NUM_METAL_SPECIES; k++) { in.Metallicity[k] = P[i].Metallicity[k]; }
#endif
#ifdef RADTRANSFER
            for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                in.Rad_E_gamma_Pred[k] = CellP[i].Rad_E_gamma_Pred[k];
                in.Rad_Kappa[k]        = CellP[i].Rad_Kappa[k];
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
                in.Rad_Flux_Pred[k]    = CellP[i].Rad_Flux_Pred[k];
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && !defined(RT_OTVET)
                in.ET[k] = CellP[i].ET[k];
#endif
            }
#ifdef RT_CHEM_PHOTOION
            in.HI = CellP[i].HI;
#if defined(RT_CHEM_PHOTOION_HE) && defined(RT_PHOTOION_MULTIFREQUENCY)
            in.HeI  = CellP[i].HeI;
            in.HeII = CellP[i].HeII;
#endif
#endif
#if defined(RT_HARD_XRAY) || defined(RT_SOFT_XRAY) || defined(RT_PHOTOELECTRIC) || defined(RT_NUV) || defined(RT_OPTICAL_NIR) || defined(RT_LYMAN_WERNER) || defined(RT_INFRARED)
            in.Zfac = 1.0;
#ifdef METALS
            in.Zfac = P[i].Metallicity[0] / All.SolarAbundances[0];
#endif
            in.kappa_HHe = 0.35;
#if defined(COOLING) && !defined(CHIMES)
            in.kappa_HHe = 0.02 + 0.35 * CellP[i].Ne;
#endif
#endif
#ifdef RT_INFRARED
            in.Dust_Temperature      = CellP[i].Dust_Temperature;
            in.Radiation_Temperature = CellP[i].Radiation_Temperature;
            in.zmetals = 0.014;
#ifdef METALS
            in.zmetals = P[i].Metallicity[0];
#endif
            in.x_elec = 1.0;
#if defined(COOLING) && !defined(CHIMES)
            in.x_elec = CellP[i].Ne;
#endif
            in.Tgas_pred = CellP[i].gas_temperature_at_u(CellP[i].InternalEnergyPred);
            in.k_mol_scale = 0.1;
#ifdef COOL_MOLECFRAC_NONEQM
            in.k_mol_scale = CellP[i].MolecularMassFraction;
#endif
#ifdef COOLING
#ifdef RT_CHEM_PHOTOION
            in.ir_x_H0 = CellP[i].HI;
            in.ir_x_Hp = CellP[i].HII;
#else
            {
                double u_in = CellP[i].InternalEnergy, rho_in = CellP[i].Density * All.cf_a3inv;
                double mu = 1, ne = 1, nHI = 0, nHII = 0;
                (void) ThermalProperties(u_in, rho_in, i, &mu, &ne, &nHI, &nHII, P, CellP);
                in.ir_x_H0 = nHI;
                in.ir_x_Hp = nHII;
            }
#endif
#endif
#endif /* RT_INFRARED */
#endif /* RADTRANSFER */
        };
        (void) grad_stream_h2d_gather(d_in, act_host, n_act, pack_in);
    }
    /* All ranks must agree to stop before entering the collective loop. When the
     * collective entry vote already proved ordered_device_rows (zero row staging)
     * and zero pending stops on all ranks, skip the redundant Allreduce. */
    if(!skip_initial_stop_poll) {
        gizmo_exit_bad_stop_if_requested("gradients:initial_gpu_row_staging");
    }

    /* Zero d_passer[0..n_act) + output gradients on GPU (matches host zeroing verbatim:
     * preserves Gradients.B under MHD_CONSTRAINED_GRADIENT and Gradients.Phi under
     * MHD_CONSTRAINED_GRADIENT_MIDPOINT before grad_iter == 0!). When all ranks agreed
     * on all_small_fused (ordered_small_rows), zero_init + CSR pair eval + writeback
     * are fused into one kernel per iteration below, skipping NlrModeA dispatch/Allreduces. */
    [[maybe_unused]] bool cg_fence_deferred = false;
    std::vector<struct temporary_data_topass> zero_mass_passer;
    if(!all_small_fused && n_act > 0 && gizmo_controlled_stop_local_reason() == NULL) {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        auto phase = in_place ? device_begin(gradient_reads, gradient_writes, "grad_gpu_zero_init") : DevicePhase{};
        [[maybe_unused]] auto *phase_p = phase.p;
        auto *phase_cell = phase.cell;
        try {
            Kokkos::DefaultExecutionSpace exec;
            if(!in_place) {
                Kokkos::View<uint8_t *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                    passer_bytes((uint8_t *)d_passer, (size_t)n_act * sizeof(struct temporary_data_topass));
                Kokkos::deep_copy(exec, passer_bytes, (uint8_t)0);
                Kokkos::View<uint8_t *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                    out_bytes((uint8_t *)d_out, (size_t)n_act * sizeof(GradCompactOut));
                Kokkos::deep_copy(exec, out_bytes, (uint8_t)0);
#ifdef TURB_DIFF_DYNAMIC
                const double smoothInv_d = 1.0 / All.TurbDynamicDiffSmoothing;
                Kokkos::parallel_for("grad_gpu_dyndiff_init_compact", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_act),
                                     KOKKOS_LAMBDA(const int aa) {
                    d_out[aa].Velocity_hat = d_in[aa].Velocity_bar * smoothInv_d;
                    d_out[aa].MagShear_bar = d_in[aa].MagShear_bar;
                });
#endif
            } else {
#ifdef TURB_DIFF_DYNAMIC
                const double smoothInv_d = 1.0 / All.TurbDynamicDiffSmoothing;
#else
                const double smoothInv_d = 0.0;
#endif
                Kokkos::parallel_for("grad_gpu_zero_init", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_act),
                                     KOKKOS_LAMBDA(const int aa) {
                    const int i = d_act[aa];
                    grad_zero_row_in_place_impl(d_passer[aa], phase_p, phase_cell, i, smoothInv_d);
                });
            }
            if(!in_place) {exec.fence("grad_gpu_zero_init");}
            gizmo_gpu_check_last_error("grad_gpu_zero_init", n_act);
        } catch(const std::exception &) {
            gizmo_request_controlled_stop(7711, "hydro_gradient_calc_gpu_pipeline: zero init failed", __FILE__, __LINE__, __FUNCTION__);
        }
        if(in_place) {device_end(phase);}
    }

    /* Handle any omitted active gas cells with Mass <= 0 (typically 0 cells) on host for 100% parity. */
    if(!zero_mass_gas.empty()) {
        zero_mass_passer.resize(zero_mass_gas.size());
        memset(zero_mass_passer.data(), 0, zero_mass_passer.size() * sizeof(struct temporary_data_topass));
        for(size_t z = 0; z < zero_mass_gas.size(); z++) {
            const int i = zero_mass_gas[z];
#ifdef TURB_DIFF_DYNAMIC
            CellP[i].Velocity_hat = CellP[i].Velocity_bar * (1.0 / All.TurbDynamicDiffSmoothing);
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
            P[i].AGS_zeta = 0;
#endif
            CellP[i].Gradients.Density  = {};
            CellP[i].Gradients.Pressure = {};
            CellP[i].Gradients.Velocity = {};
#ifdef GENERAL_RELATIVITY
            CellP[i].Gradients.RestMassDensity = {};
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
            CellP[i].Gradients.InternalEnergy = {};
#endif
            gradient_transport_zero(i);
#ifdef DOGRAD_SOUNDSPEED
            CellP[i].Gradients.SoundSpeed = {};
#endif
#ifdef MAGNETIC
#ifndef MHD_CONSTRAINED_GRADIENT
            CellP[i].Gradients.B = {};
#else
            CellP[i].Face_Area = {};
#endif
#if defined(DIVBCLEANING_DEDNER) && !defined(MHD_CONSTRAINED_GRADIENT_MIDPOINT)
            CellP[i].Gradients.Phi = {};
#endif
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
            for(int k2 = 0; k2 < NUM_METAL_SPECIES; k2++) { CellP[i].Gradients.Metallicity[k2] = {}; }
#endif
        }
    }

    GradientsAux aux = {};
    aux.passer            = nullptr;
    aux.grad_iter         = 0;
    aux.d_passer          = d_passer;
    aux.d_grad_in         = in_place ? nullptr : (void *)d_in;
    aux.d_grad_out        = in_place ? nullptr : (void *)d_out;
    aux.use_gpu_writeback = (n_act > 0) ? 1 : 0;
    aux.gpu_in_place      = in_place ? 1 : 0;
    aux.gpu_num_active    = n_act;

    for(int grad_iter = 0; grad_iter < NUMBER_OF_GRADIENT_ITERATIONS; grad_iter++) {
        aux.grad_iter = grad_iter;
        [[maybe_unused]] gpu_ngb_pending_device_view_t iteration_dependency{};

#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
        if(all_small_fused) {
            const nlr_external_csr *corridor_csr = (grad_iter == 0)
                ? corridor_csr_init : gizmo_hydro_corridor_external_csr(false);
            if(n_act > 0 && gizmo_controlled_stop_local_reason() == NULL) {
                const bool csr_ok = in_place && grad_csr_small_ok(corridor_csr, n_act);
                if(!csr_ok) {
                    gizmo_request_controlled_stop(7712, "hydro_gradient_calc_gpu_pipeline: small fused CSR unavailable",
                                                  __FILE__, __LINE__, __FUNCTION__);
                } else {
                    iteration_dependency = corridor_csr->device->pending_device;
#ifndef MHD_CONSTRAINED_GRADIENT
                    if(iteration_dependency.queued) {
                        if(gpu_ngb_settle_pending(&gizmo_sym_neighbor_list_device, false) == gpu_ngb_completion_t::Stopped) {
                            gizmo_request_controlled_stop(7712, "hydro_gradient_calc_gpu_pipeline: queued CSR settle failed",
                                                          __FILE__, __LINE__, __FUNCTION__);
                        }
                        iteration_dependency = {};
                    }
#endif
                    const int64_t *d_offsets   = corridor_csr->device->offsets;
                    const int     *d_neighbors = corridor_csr->device->neighbors;
                    GradientsSpec::ActiveData *d_small_in  = g_grad_dev_pool.d_small_in;
                    struct GasGraddata_out_   *d_small_out = g_grad_dev_pool.d_small_out;
                    const auto cs = nlr_common_scalars_from_all();
                    GIZMO_GPU_ENSURE_ALL_FRESH();
                    auto phase = device_begin(gradient_reads, (grad_iter == 0) ? gradient_writes : 0,
                                              (grad_iter == 0) ? "grad_gpu_small_init_pairs_wb" : "grad_gpu_small_iter_pairs_wb");
                    auto *phase_p    = phase.p;
                    auto *phase_cell = phase.cell;
                    GradientsSpec::DeviceContext dctx = {};
                    dctx.P         = phase_p;
                    dctx.CellP     = phase_cell;
                    dctx.P_write   = phase_p;
                    dctx.num_total = NumPart;
                    dctx.grad_iter = grad_iter;
                    try {
                        const Kokkos::DefaultExecutionSpace exec;
#if defined(KOKKOS_ENABLE_HIP)
                        const GradSmallTeamPolicy small_policy(exec, n_act, kSmallTeamWidth);
                        if(grad_iter == 0) {
                            const GradSmallInitArgs first = {d_act, d_passer, phase_p, phase_cell, d_small_in, d_small_out,
                                                             dctx, cs, d_offsets, d_neighbors, n_act, iteration_dependency};
#ifdef MHD_CONSTRAINED_GRADIENT
                            const bool submit_first = capture_first(first, corridor_csr, exec);
#else
                            const bool submit_first = true;
#endif
                            if(submit_first) {
                                Kokkos::parallel_for("grad_gpu_small_init_pairs_wb", small_policy,
                                                     GradSmallInitTeamKernel<GradSmallTeamPolicy::member_type, kSmallTeamWidth>{first});
                            }
                            cg_fence_deferred = true;
                            if(gizmo_gpu_check_launch_error("grad_gpu_small_init_pairs_wb", n_act)) {
                                gizmo_request_controlled_stop(7711, "hydro_gradient_calc_gpu_pipeline: small fused kernel launch failed",
                                                              __FILE__, __LINE__, __FUNCTION__);
                            }
                        }
#ifdef MHD_CONSTRAINED_GRADIENT
                        else {
                            Kokkos::parallel_for("grad_gpu_small_iter_pairs_wb", small_policy,
                                                 KOKKOS_LAMBDA(const GradSmallTeamPolicy::member_type &team) {
                                const int aa   = team.league_rank();
                                const int lane = team.team_rank();
                                const int i    = d_act[aa];
                                GradientsSpec::ActiveData &active = d_small_in[aa];
                                if(lane == 0) {
                                    d_passer[aa].FaceDotB = 0;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
                                    d_passer[aa].PhiGrad = {};
#endif
                                    GradientsSpec::load_active_into(active, dctx, aa, i, (double)phase_p[i].KernelRadius, cs);
                                }
                                team.team_barrier();
                                const int64_t start = d_offsets[aa];
                                const int64_t end   = d_offsets[aa + 1];
                                GradientsIterSpec::AccumData accum_iter;
                                GradientsIterSpec::zero_accum(accum_iter);
                                NoScatter scatter{};
                                IdentitySidecar id{};
                                for(int64_t nn = start + lane; nn < end; nn += kSmallTeamWidth) {
                                    const int j = d_neighbors[nn];
                                    const auto nb = GradientsIterSpec::load_neighbor(dctx, j, id, active);
                                    GradientsIterSpec::pair_kernel(active, nb, accum_iter, scatter, cs);
                                }
#if defined(__HIP_DEVICE_COMPILE__)
                                for(int shift = kSmallTeamWidth / 2; shift > 0; shift /= 2) {
                                    const double other_fdb = __shfl_down(accum_iter.FaceDotB, shift, kSmallTeamWidth);
                                    if(lane < shift) { accum_iter.FaceDotB += other_fdb; }
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
                                    for(int k = 0; k < 3; k++) {
                                        const double other_pg = __shfl_down(accum_iter.PhiGrad[k], shift, kSmallTeamWidth);
                                        if(lane < shift) { accum_iter.PhiGrad[k] += other_pg; }
                                    }
#endif
                                }
#endif
                                if(lane == 0) {
                                    d_passer[aa].FaceDotB += accum_iter.FaceDotB;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
                                    for(int k = 0; k < 3; k++) { d_passer[aa].PhiGrad[k] += accum_iter.PhiGrad[k]; }
#endif
                                }
                            });
                            cg_fence_deferred = true;
                            if(gizmo_gpu_check_launch_error("grad_gpu_small_iter_pairs_wb", n_act)) {
                                gizmo_request_controlled_stop(7711, "hydro_gradient_calc_gpu_pipeline: small fused iter kernel launch failed",
                                                              __FILE__, __LINE__, __FUNCTION__);
                            }
                        }
#endif
#else /* !KOKKOS_ENABLE_HIP */
                        using GradSmallPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>;
                        if(grad_iter == 0) {
                            const GradSmallInitArgs first = {d_act, d_passer, phase_p, phase_cell, d_small_in, d_small_out,
                                                             dctx, cs, d_offsets, d_neighbors, n_act, iteration_dependency};
#ifdef MHD_CONSTRAINED_GRADIENT
                            const bool submit_first = capture_first(first, corridor_csr, exec);
#else
                            const bool submit_first = true;
#endif
                            if(submit_first) {
                                Kokkos::parallel_for("grad_gpu_small_init_pairs_wb", GradSmallPolicy(exec, 0, n_act),
                                                     GradSmallInitRangeKernel{first});
                            }
                            cg_fence_deferred = true;
                            if(gizmo_gpu_check_launch_error("grad_gpu_small_init_pairs_wb", n_act)) {
                                gizmo_request_controlled_stop(7711, "hydro_gradient_calc_gpu_pipeline: small fused kernel launch failed",
                                                              __FILE__, __LINE__, __FUNCTION__);
                            }
                        }
#ifdef MHD_CONSTRAINED_GRADIENT
                        else {
                            Kokkos::parallel_for("grad_gpu_small_iter_pairs_wb", GradSmallPolicy(exec, 0, n_act),
                                                 KOKKOS_LAMBDA(const int aa) {
                                const int i = d_act[aa];
                                d_passer[aa].FaceDotB = 0;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
                                d_passer[aa].PhiGrad = {};
#endif
                                GradientsSpec::ActiveData &active = d_small_in[aa];
                                GradientsIterSpec::AccumData accum_iter;
                                GradientsIterSpec::zero_accum(accum_iter);
                                GradientsSpec::load_active_into(active, dctx, aa, i, (double)phase_p[i].KernelRadius, cs);
                                NoScatter scatter{};
                                IdentitySidecar id{};
                                const int64_t start = d_offsets[aa];
                                const int64_t end   = d_offsets[aa + 1];
                                for(int64_t nn = start; nn < end; ++nn) {
                                    const int j = d_neighbors[nn];
                                    const auto nb = GradientsIterSpec::load_neighbor(dctx, j, id, active);
                                    GradientsIterSpec::pair_kernel(active, nb, accum_iter, scatter, cs);
                                }
                                d_passer[aa].FaceDotB += accum_iter.FaceDotB;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
                                for(int k = 0; k < 3; k++) { d_passer[aa].PhiGrad[k] += accum_iter.PhiGrad[k]; }
#endif
                            });
                            cg_fence_deferred = true;
                            if(gizmo_gpu_check_launch_error("grad_gpu_small_iter_pairs_wb", n_act)) {
                                gizmo_request_controlled_stop(7711, "hydro_gradient_calc_gpu_pipeline: small fused iter kernel launch failed",
                                                              __FILE__, __LINE__, __FUNCTION__);
                            }
                        }
#endif
#endif /* KOKKOS_ENABLE_HIP */
                    } catch(const std::exception &) {
                        gizmo_request_controlled_stop(7711, "hydro_gradient_calc_gpu_pipeline: small fused kernel failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                    device_end(phase);
                }
            }
        } else
#endif
        {
        if(grad_iter > 0 && n_act > 0 && gizmo_controlled_stop_local_reason() == NULL) {
#ifdef MHD_CONSTRAINED_GRADIENT
            GIZMO_GPU_ENSURE_ALL_FRESH();
            try {
                Kokkos::parallel_for("grad_gpu_zero_iter", n_act, KOKKOS_LAMBDA(const int aa) {
                    d_passer[aa].FaceDotB = 0;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
                    d_passer[aa].PhiGrad = {};
#endif
                });
                gizmo_gpu_check_last_error("grad_gpu_zero_iter", n_act);
            } catch(const std::exception &) {
                gizmo_request_controlled_stop(7711, "hydro_gradient_calc_gpu_pipeline: zero_iter kernel failed", __FILE__, __LINE__, __FUNCTION__);
            }
#endif
        }

        neighbor_loop_args args = nlr_default_args();
        args.aux = &aux;
        const nlr_external_csr *corridor_csr = nlr_corridor_compat_csr(!in_place, NlrCorridorReadSite::GradientIteration);
        if(corridor_csr != nullptr) {
            gizmo_hydro_corridor_bind_rows(args, *corridor_csr);
        } else {
            args.active_list       = gizmo_sym_active_indices;
            args.num_active        = gizmo_sym_num_active;
            args.dispatch_override = NlrForceMode::A;
        }
        if(args.num_active != n_act) {
            gizmo_request_controlled_stop(7712, "hydro_gradient_calc_gpu_pipeline: active gas count changed across iterations",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        /* Keep every rank entering the collective run_neighbor_loop and mhd_cg_iter
         * ghost refresh in lockstep; disable device writeback on local failure so
         * host writeback safely no-ops (passer == nullptr) until the global stop check. */
        if(args.num_active != n_act || gizmo_controlled_stop_local_reason() != NULL) {
            aux.use_gpu_writeback = 0;
        }

#ifdef MHD_CONSTRAINED_GRADIENT
        if(grad_iter > 0) {
            run_neighbor_loop<GradientsIterSpec>(args);
        } else
#endif
        {
            run_neighbor_loop<GradientsSpec>(args);
        }
        } /* end non-small-fused pair eval */

#ifdef MHD_CONSTRAINED_GRADIENT
        if(gizmo_controlled_stop_local_reason() == NULL) {
            const bool is_last_iter = (grad_iter + 1 == NUMBER_OF_GRADIENT_ITERATIONS);
            /* On the final iteration, fuse MHD-CG directly into the first post-iter
             * finalize/construct kernel below (pure per-row, zero neighbor reads on
             * Gradients.B/Phi), eliminating 1 GPU launch + device_begin/end per step.
             * Non-last iterations still execute standalone before mhd_cg_iter ghost refresh. */
            if(!is_last_iter && n_act > 0) {
            const int ip = in_place ? 1 : 0;
            const int need_cg_sync = !in_place ? 1 : 0;
            GIZMO_GPU_ENSURE_ALL_FRESH();
            auto phase = in_place ? device_begin(gradient_reads, gradient_writes, "grad_gpu_mhd_cg") : DevicePhase{};
            [[maybe_unused]] auto *phase_p = phase.p;
            auto *phase_cell = phase.cell;
            try {
                const GradNonfinalCgArgs first_cg = {d_act, d_passer, d_in, d_out, d_cg_sync,
                                                     phase_p, phase_cell, ip, need_cg_sync, n_act, iteration_dependency};
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
                const bool submit_cg = !first_segment || grad_iter != 0 || first_segment->capture_cg(first_cg);
#else
                const bool submit_cg = true;
#endif
                if(submit_cg) {
                    Kokkos::parallel_for("grad_gpu_mhd_cg", n_act, GradNonfinalCgKernel{first_cg});
                }
#ifndef GIZMO_GPU_ARENA_DEBUG
                const bool skip_cg_fence = in_place && !need_cg_sync && zero_mass_gas.empty()
                    && (NTask > 1)
                    && !gizmo_gpu_memory_is_host_coherent();
#else
                const bool skip_cg_fence = false;
#endif
                if(skip_cg_fence) {
                    cg_fence_deferred = true;
                    if(gizmo_gpu_check_launch_error("grad_gpu_mhd_cg", n_act)) {
                        gizmo_request_controlled_stop(7711, "hydro_gradient_calc_gpu_pipeline: MHD-CG kernel launch failed", __FILE__, __LINE__, __FUNCTION__);
                    }
                } else {
                    Kokkos::fence("grad_gpu_mhd_cg");
                    cg_fence_deferred = false;
                }
            } catch(const std::exception &) {
                gizmo_request_controlled_stop(7711, "hydro_gradient_calc_gpu_pipeline: MHD-CG kernel failed", __FILE__, __LINE__, __FUNCTION__);
            }
            if(in_place) {device_end(phase);}

            if(need_cg_sync && gizmo_controlled_stop_local_reason() == NULL) {
                auto unpack_cg = [](int i, const GradCgSync &s) {
                    CellP[i].FlagForConstrainedGradients = s.FlagForConstrainedGradients;
                    for(int k = 0; k < 3; k++) { CellP[i].Gradients.B[k] = s.GradB[k]; }
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
                    CellP[i].Gradients.Phi = s.GradPhi;
#endif
                };
                (void) grad_stream_d2h_scatter(d_cg_sync, act_host, n_act, unpack_cg);
                gpu_particles_arena_invalidate();
            }
            }

            for(size_t z = 0; z < zero_mass_gas.size(); z++) {
                const int i = zero_mass_gas[z];
                CellP[i].FlagForConstrainedGradients = 0;
                CellP[i].Gradients.B = {};
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
                CellP[i].Gradients.Phi = {};
#endif
            }
        }

        if(grad_iter + 1 < NUMBER_OF_GRADIENT_ITERATIONS && NTask > 1) {
            static const struct ghost_compact_record mhd_cg_rec_sync = {
                sizeof(struct mhd_cg_iter_ghost_payload),
                mhd_cg_iter_ghost_pack,
                mhd_cg_iter_ghost_unpack,
                NULL, NULL,
                mhd_cg_iter_ghost_pack_device,
                mhd_cg_iter_ghost_unpack_device, true
            };
            static const struct ghost_compact_record mhd_cg_rec_async = {
                sizeof(struct mhd_cg_iter_ghost_payload),
                mhd_cg_iter_ghost_pack,
                mhd_cg_iter_ghost_unpack,
                NULL, mhd_cg_iter_prepare_host_pack,
                mhd_cg_iter_ghost_pack_device,
                mhd_cg_iter_ghost_unpack_device_async, true
            };
            const bool cg_async = in_place && zero_mass_gas.empty() && !gizmo_gpu_memory_is_host_coherent();
            const ghost_compact_record *cg_record = cg_async ? &mhd_cg_rec_async : &mhd_cg_rec_sync;
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
            std::optional<ghost_compact_record> first_record;
            if(grad_iter == 0 && first_segment && !first_segment->closed) {
                first_record.emplace(*cg_record);
                first_record->on_pack_fenced = &GradFirstSegment::pack_fenced;
                first_record->on_pack_fenced_ctx = &*first_segment;
                cg_record = &*first_record;
            }
#endif
            gizmo_hydro_corridor_refresh_ghost_values_compact_active_gas("mhd_cg_iter", cg_record);
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
            if(grad_iter == 0 && first_segment) {first_segment->after_refresh();}
#endif
            cg_fence_deferred = false;
            if(in_place) {
                d_act = select_device_rows(gizmo_hydro_corridor_external_csr(false));
            }
            if(!all_small_fused) {
                gizmo_exit_bad_stop_if_requested("gradients:mhd_cg_gpu_row_staging");
            }
        }
#endif /* MHD_CONSTRAINED_GRADIENT */
    } /* end grad_iter loop */

    /* Post-iter Finalize GPU Kernel (construct_gradient + conduction/viscosity +
     * slope limiters + turb_diff + RT kappas & flux limiters) using the shared
     * single-source-of-truth helpers in gradient_functions.h / rt_functions.h. */
    if(n_act > 0 && gizmo_controlled_stop_local_reason() != NULL && cg_fence_deferred) {
        try { Kokkos::fence("grad_gpu_mhd_cg_stop_drain"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "hydro_gradient_calc_gpu_pipeline: deferred CG drain failed on stop",
                __FILE__, __LINE__, __FUNCTION__);
        }
        cg_fence_deferred = false;
    }
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    int shadow_n = 0;
    HostWalkShadowParticle *shadow_d = nullptr;
    if(in_place && all_small_fused) {
        if constexpr (Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible) {
            shadow_d = host_walk_shadow_writable_ptr(&shadow_n);
        }
    }
#endif
    if(n_act > 0 && gizmo_controlled_stop_local_reason() == NULL) {
        const int ip = in_place ? 1 : 0;
#if HYDRO_REGULAR_GRID_STATIC
        const double k_rg_dx0 = All.RegularGridDx[0];
        const double k_rg_dx1 = All.RegularGridDx[1];
        const double k_rg_dx2 = All.RegularGridDx[2];
#endif
        GIZMO_GPU_ENSURE_ALL_FRESH();
        auto phase = in_place ? device_begin(gradient_reads, gradient_writes, "grad_gpu_finalize") : DevicePhase{};
        [[maybe_unused]] auto *phase_p = phase.p;
        auto *phase_cell = phase.cell;
        try {
#if defined(KOKKOS_ENABLE_HIP)
            using GradFinPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<256, 2>>;
#else
            using GradFinPolicy = Kokkos::RangePolicy<>;
#endif
            const Kokkos::DefaultExecutionSpace exec;
            const GradFinPolicy rows(exec, 0, n_act);
#ifdef MHD_NON_IDEAL
            Kokkos::parallel_for("grad_gpu_construct", rows, KOKKOS_LAMBDA(const int aa) {
#else
            Kokkos::parallel_for("grad_gpu_finalize", rows, KOKKOS_LAMBDA(const int aa) {
#endif
                const int i = ip ? d_act[aa] : 0;
                [[maybe_unused]] const double mass_i = ip ? (double)phase_p[i].Mass : (double)d_in[aa].Mass;
                [[maybe_unused]] const double h_i    = ip ? (double)phase_p[i].KernelRadius : (double)d_in[aa].KernelRadius;
                const double drk_i  = ip ? (double)phase_p[i].DrkernNgbFactor : (double)d_in[aa].DrkernNgbFactor;
                const double psize  = ip ? phase_p[i].Get_Particle_Size() : d_in[aa].ParticleSize;
                const double rho_i  = ip ? (double)phase_cell[i].Density : (double)d_in[aa].Density;
                [[maybe_unused]] const double P_i    = ip ? (double)phase_cell[i].Pressure : (double)d_in[aa].Pressure;
                const double cnum_i = ip ? (double)phase_cell[i].ConditionNumber : (double)d_in[aa].ConditionNumber;
                const SymmetricTensor2<MyDouble> &nv_t_i = ip ? phase_cell[i].NV_T : d_in[aa].NV_T;
                [[maybe_unused]] const Vec3<double> vel_pred_i = ip ? Vec3<double>(phase_cell[i].VelPred) : Vec3<double>(d_in[aa].VelPred);

                [[maybe_unused]] struct temporary_data_topass &pass = d_passer[aa];
                auto &G = ip ? phase_cell[i].Gradients : d_out[aa].Gradients;

#ifdef MHD_CONSTRAINED_GRADIENT
                {
                    const Vec3<MyDouble> BPred_cg = ip ? phase_cell[i].BPred : d_in[aa].BPred;
                    const double divB_cg = ip ? (double)phase_cell[i].divB : (double)d_in[aa].divB;
                    const Vec3<MyFloat> Face_Area_cg = ip ? phase_cell[i].Face_Area : d_out[aa].Face_Area;
                    Mat3<MyDouble> gB{};
                    Vec3<MyDouble> gPhi{};
                    int flag_cg = 1;
                    gradient_mhd_cg_apply_cell_impl(mass_i, h_i, drk_i, psize, rho_i, P_i, cnum_i,
                                                    nv_t_i, BPred_cg, divB_cg, Face_Area_cg, pass,
                                                    gB, gPhi, flag_cg);
                    if(ip) {
                        phase_cell[i].FlagForConstrainedGradients = flag_cg;
                        phase_cell[i].Gradients.B = gB;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
                        phase_cell[i].Gradients.Phi = gPhi;
#endif
                    } else {
                        d_out[aa].FlagForConstrainedGradients = flag_cg;
                        d_out[aa].Gradients.B = gB;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
                        d_out[aa].Gradients.Phi = gPhi;
#endif
                    }
                    (void)gPhi;
                }
#endif

                gradient_construct_core_grads_impl(G, cnum_i, rho_i, drk_i, nv_t_i);
#if HYDRO_REGULAR_GRID_STATIC
                {
                    const double rg_dx_loc[3] = {k_rg_dx0, k_rg_dx1, k_rg_dx2};
                    regular_grid_construct_core_grads_impl(G, pass, rg_dx_loc);
                }
#endif
#ifdef GENERAL_RELATIVITY
                construct_gradient_impl(G.RestMassDensity, cnum_i, rho_i, drk_i, nv_t_i);
#endif
#ifdef TURB_DIFF_DYNAMIC
                for(int k_dd = 0; k_dd < 3; k_dd++) {
                    construct_gradient_impl(pass.GradVelocity_bar[k_dd], cnum_i, rho_i, drk_i, nv_t_i);
                }
#endif

#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                if(ip) { phase_p[i].GradRho = G.Density; }
                else   { d_out[aa].GradRho  = G.Density; }
#endif

#if defined(TURB_DRIVING) || defined(OUTPUT_VORTICITY)
                if(ip) { phase_cell[i].Vorticity = G.Velocity.curl(); }
                else   { d_out[aa].Vorticity      = G.Velocity.curl(); }
#endif

#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
                {
                    const double numngb_i = ip ? (double)phase_p[i].NumNgb : (double)d_in[aa].NumNgb;
                    MyFloat &ags_z = ip ? phase_p[i].AGS_zeta : d_out[aa].AGS_zeta;
#if defined(PMGRID) && defined(PM_PLACEHIGHRESREGION) && defined(SPECIAL_GAS_TREATMENT_IN_HIGHRESREGION)
                    const Vec3<double> pos_i = ip ? phase_p[i].Pos : d_in[aa].Pos;   /* the high-res PM clamp depends on position */
#else
                    const Vec3<double> pos_i = {};   /* the softening limits do not depend on position in this build */
#endif
                    gradient_finalize_ags_zeta_impl(ags_z, numngb_i, h_i, mass_i, drk_i, pos_i);
                    if(ip && shadow_d && i < shadow_n) { shadow_d[i].AgsZeta = ags_z; }
                }
#endif

                /* Conduction & viscosity coefficients (before slope-limiting, matching host order). */
                [[maybe_unused]] double kappa_c = 0.0, eta_v = 0.0, zeta_v = 0.0;
#if defined(CONDUCTION) || defined(VISCOSITY)
                {
                    double u_int = 0.0, ion_frac = 1.0, cs_eff = 0.0, cs_therm = 0.0;
#if (defined(CONDUCTION_SPITZER) || defined(VISCOSITY_BRAGINSKII))
                    u_int    = ip ? (double)phase_cell[i].InternalEnergyPred : (double)d_in[aa].InternalEnergyPred;
                    cs_eff   = ip ? phase_cell[i].effective_soundspeed() : d_in[aa].cs_eff;
                    cs_therm = ip ? phase_cell[i].thermal_soundspeed() : d_in[aa].cs_therm;
#ifdef COOLING
                    ion_frac = ip ? (phase_cell[i].Ne / (1. + 2. * yhelium(i, phase_p))) : d_in[aa].ion_frac;
#endif
#endif
                    Vec3<double> bfield_cv{};
#ifdef MAGNETIC
                    {
                        const Vec3<MyDouble> BPred_cv = ip ? phase_cell[i].BPred : d_in[aa].BPred;
                        bfield_cv = (mass_i > 0) ? (BPred_cv * (rho_i / mass_i)) : Vec3<double>{};
                    }
#endif
                    Vec3<MyDouble> grad_u_cv{};
#ifdef DOGRAD_INTERNAL_ENERGY
                    grad_u_cv = G.InternalEnergy;
#endif
                    compute_conduction_and_viscosity_coeffs_impl(
                        rho_i, u_int, ion_frac, cs_eff, cs_therm, psize,
                        vel_pred_i, bfield_cv, grad_u_cv, G.Velocity,
                        &kappa_c, &eta_v, &zeta_v);
                }
#endif

#ifdef MHD_NON_IDEAL
#ifdef CONDUCTION
                (ip ? phase_cell[i].Kappa_Conduction : d_out[aa].Kappa_Conduction) = kappa_c;
#endif
#ifdef VISCOSITY
                (ip ? phase_cell[i].Eta_ShearViscosity : d_out[aa].Eta_ShearViscosity) = eta_v;
                (ip ? phase_cell[i].Zeta_BulkViscosity : d_out[aa].Zeta_BulkViscosity) = zeta_v;
#endif
            });

            /* Correction terms use the constructed magnetic gradient before
             * slope limiting. Keep the chemistry out of the limiter kernel. */
            Kokkos::parallel_for("grad_gpu_nonideal_mhd", rows, KOKKOS_LAMBDA(const int aa) {
                if(ip) {
                    calculate_and_assign_nonideal_mhd_coefficients(d_act[aa], phase_p, phase_cell);
                } else {
                    double grad_b_sq = 0;
                    NonIdealMhdInputs in = d_in[aa].nonideal;
#if defined(MHD_NON_IDEAL_CORRECTIONTERMS) || defined(GRAD_NONIDEAL_CR_USES_NEW_GRADRHO)
                    if(!nonideal_mhd_ionization_pending()) {
#ifdef MHD_NON_IDEAL_CORRECTIONTERMS
                        grad_b_sq = d_out[aa].Gradients.B.frobenius_norm_sq();
#endif
#ifdef GRAD_NONIDEAL_CR_USES_NEW_GRADRHO
                        const auto &staged = d_in[aa];
                        double column = evaluate_NH_from_GradRho(d_out[aa].GradRho, staged.KernelRadius,
                                                                 staged.Density, staged.cr_num_ngb, 1, -1, nullptr)
                                        * UNIT_SURFDEN_IN_CGS;
                        in.zeta_cr = 1.e-5 * cosmic_ray_isrf_energy_density_cgs(column);
#ifdef METALS
                        in.zeta_cr = cosmic_ray_ionization_add_radioactive_decay(in.zeta_cr, staged.cr_metallicity, staged.cr_iron);
#endif
#endif
                    }
#endif
                    calculate_and_assign_nonideal_mhd_coefficients(in, grad_b_sq, d_out[aa]);
                }
            });

            Kokkos::parallel_for("grad_gpu_finalize", rows, KOKKOS_LAMBDA(const int aa) {
                const int i = ip ? d_act[aa] : 0;
                const double mass_i = ip ? (double)phase_p[i].Mass : (double)d_in[aa].Mass;
                const double h_i = ip ? (double)phase_p[i].KernelRadius : (double)d_in[aa].KernelRadius;
                const double drk_i = ip ? (double)phase_p[i].DrkernNgbFactor : (double)d_in[aa].DrkernNgbFactor;
                const double rho_i = ip ? (double)phase_cell[i].Density : (double)d_in[aa].Density;
                const double P_i = ip ? (double)phase_cell[i].Pressure : (double)d_in[aa].Pressure;
                const double cnum_i = ip ? (double)phase_cell[i].ConditionNumber : (double)d_in[aa].ConditionNumber;
                const SymmetricTensor2<MyDouble> &nv_t_i = ip ? phase_cell[i].NV_T : d_in[aa].NV_T;
                [[maybe_unused]] const Vec3<double> vel_pred_i = ip ? Vec3<double>(phase_cell[i].VelPred) : Vec3<double>(d_in[aa].VelPred);
                const double psize = ip ? phase_p[i].Get_Particle_Size() : d_in[aa].ParticleSize;
                struct temporary_data_topass &pass = d_passer[aa];
                auto &G = ip ? phase_cell[i].Gradients : d_out[aa].Gradients;
                [[maybe_unused]] double kappa_c = 0.0, eta_v = 0.0, zeta_v = 0.0;
#ifdef CONDUCTION
                kappa_c = ip ? phase_cell[i].Kappa_Conduction : d_out[aa].Kappa_Conduction;
#endif
#ifdef VISCOSITY
                eta_v = ip ? phase_cell[i].Eta_ShearViscosity : d_out[aa].Eta_ShearViscosity;
                zeta_v = ip ? phase_cell[i].Zeta_BulkViscosity : d_out[aa].Zeta_BulkViscosity;
#endif
#endif

#ifdef EOS_ELASTIC
                if(ip) { elastic_body_update_driftkick_P(i, 1., 2, phase_p, phase_cell); }
#endif

                /* Slope limiter block */
                const struct gradient_slope_limiter_settings limiter =
                    gradient_slope_limiter_settings_for_vals(h_i, cnum_i, pass.MaxDistance);
#ifdef GENERAL_RELATIVITY
                const double rest_mass_density = ip
                    ? gr_get_primitive_density(rho_i, vel_pred_i, &phase_cell[i].gr, phase_cell[i].gr.limiter)
                    : d_in[aa].RestMassDensity;
                local_slopelimiter_impl(G.RestMassDensity, pass.Maxima.RestMassDensity, pass.Minima.RestMassDensity,
                                        limiter.a_limiter, limiter.h_lim, 0., 1, limiter.d_max, rest_mass_density);
#endif
#ifdef TURB_DIFF_DYNAMIC
                for(int k1_dd = 0; k1_dd < 3; k1_dd++) {
                    local_slopelimiter_impl(pass.GradVelocity_bar[k1_dd],
                                            pass.Maxima.Velocity_bar[k1_dd],
                                            pass.Minima.Velocity_bar[k1_dd],
                                            limiter.a_limiter, limiter.h_lim, limiter.stol, 0, 0, 0);
                }
#endif
#if (SINGLE_STAR_SINK_FORMATION & 4)
                if(ip) { phase_cell[i].Density_Relative_Maximum_in_Kernel = pass.Maxima.Density; }
                else   { d_out[aa].Density_Relative_Maximum_in_Kernel      = pass.Maxima.Density; }
#endif
                {
                    double u_pred_lim = 0.0, cs_lim_i = 0.0, divB_lim = 0.0;
                    Vec3<MyDouble> BPred_lim{};
                    MyFloat dummy_z[1] = {0};
                    const MyFloat *metals_arg = dummy_z;
#ifdef DOGRAD_INTERNAL_ENERGY
                    u_pred_lim = ip ? (double)phase_cell[i].InternalEnergyPred : (double)d_in[aa].InternalEnergyPred;
#endif
#ifdef DOGRAD_SOUNDSPEED
                    cs_lim_i = ip ? phase_cell[i].effective_soundspeed() : d_in[aa].cs_eff;
#endif
#if defined(MAGNETIC) && !defined(MHD_CONSTRAINED_GRADIENT)
                    BPred_lim = ip ? phase_cell[i].BPred : d_in[aa].BPred;
                    divB_lim  = ip ? (double)phase_cell[i].divB : (double)d_in[aa].divB;
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
                    metals_arg = ip ? phase_p[i].Metallicity : d_in[aa].Metallicity;
#endif
                    gradient_apply_core_slopelimiters_impl(
                        G, pass, limiter, mass_i, rho_i, P_i, u_pred_lim, cs_lim_i, h_i,
                        divB_lim, BPred_lim, metals_arg);
                }

#ifdef TURB_DIFFUSION
                /* Match host eos.cc field precision when MyFloat is single precision: base
                 * Spitzer/Braginskii values are stored in MyFloat fields before the turbulent
                 * contribution is added. */
                kappa_c = (double)(MyFloat)kappa_c;
                eta_v   = (double)(MyFloat)eta_v;
                zeta_v  = (double)(MyFloat)zeta_v;
                double td_diff = 0.0;
#ifdef TURB_DIFF_DYNAMIC
                {
                    const Vec3<double> vel_bar_i = ip ? Vec3<double>(phase_cell[i].Velocity_bar) : Vec3<double>(d_in[aa].Velocity_bar);
                    Mat3<MyDouble> &vsb = ip ? phase_cell[i].VelShear_bar : d_out[aa].VelShear_bar;
                    for(int k1_ = 0; k1_ < 3; k1_++) for(int k2_ = 0; k2_ < 3; k2_++) {
                        vsb[k1_][k2_] = 0.5 * (pass.GradVelocity_bar[k1_][k2_] + pass.GradVelocity_bar[k2_][k1_]);
                    }
                    Vec3<MyDouble> &vhat_ref = ip ? phase_cell[i].Velocity_hat : d_out[aa].Velocity_hat;
                    MyDouble *ms_ptr  = ip ? &phase_cell[i].MagShear     : &d_out[aa].MagShear;
                    MyDouble *msb_ptr = ip ? &phase_cell[i].MagShear_bar : &d_out[aa].MagShear_bar;
                    compute_turb_diff_dynamic_coeffs_impl(rho_i, psize, vel_pred_i, vel_bar_i, G.Velocity,
                                                          vsb, vhat_ref, ms_ptr, msb_ptr,
                                                          &td_diff, &kappa_c, &eta_v, &zeta_v);
                }
#else
                compute_turb_diff_coeffs_impl(rho_i, psize, vel_pred_i, G.Velocity,
                                              &td_diff, &kappa_c, &eta_v, &zeta_v);
#endif
                if(ip) { phase_cell[i].TD_DiffCoeff = td_diff; }
                else   { d_out[aa].TD_DiffCoeff      = td_diff; }
#endif
#ifdef CONDUCTION
                if(ip) { phase_cell[i].Kappa_Conduction = kappa_c; }
                else   { d_out[aa].Kappa_Conduction      = kappa_c; }
#endif
#ifdef VISCOSITY
                if(ip) {
                    phase_cell[i].Eta_ShearViscosity = eta_v;
                    phase_cell[i].Zeta_BulkViscosity = zeta_v;
                } else {
                    d_out[aa].Eta_ShearViscosity = eta_v;
                    d_out[aa].Zeta_BulkViscosity = zeta_v;
                }
#endif

                /* Transport finalize (CR + RT gradients, opacities, flux limiters, slope limiters) */
                gradient_transport_construct_grads_impl(G, pass, cnum_i, rho_i, drk_i, nv_t_i);

#ifdef RADTRANSFER
                if(ip) {
                    rt_update_kappas_for_cell(i, 1, phase_p, phase_cell);
                } else {
                    const GradCompactIn &in = d_in[aa];
                    MyFloat *rk = d_out[aa].Rad_Kappa;
                    /* Preserve any frequency bins not overwritten by rt_update_kappas_vals_impl. */
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) { rk[kf] = in.Rad_Kappa[kf]; }
                    double hi_val = 0.0, hei_val = 0.0, heii_val = 0.0;
#ifdef RT_CHEM_PHOTOION
                    hi_val = in.HI;
#if defined(RT_CHEM_PHOTOION_HE) && defined(RT_PHOTOION_MULTIFREQUENCY)
                    hei_val = in.HeI;
                    heii_val = in.HeII;
#endif
#endif
                    double Zfac = 1.0, kappa_HHe = 0.35, fdust_vs_solar = 1.0, ir_kappa_val = 0.0;
#if defined(RT_HARD_XRAY) || defined(RT_SOFT_XRAY) || defined(RT_PHOTOELECTRIC) || defined(RT_NUV) || defined(RT_OPTICAL_NIR) || defined(RT_LYMAN_WERNER) || defined(RT_INFRARED)
                    Zfac = in.Zfac;
                    kappa_HHe = in.kappa_HHe;
#ifdef RT_INFRARED
                    {
                        double T_dust_em = in.Dust_Temperature;
                        double Trad = in.Radiation_Temperature;
                        const double T_min = get_min_allowed_dustIRrad_temperature();
                        if(isnan(T_dust_em)) { T_dust_em = 1.e4; }
                        if(T_dust_em <= T_min) { T_dust_em = T_min; }
                        if(Trad <= T_min)      { Trad = T_min; }
                        d_out[aa].Dust_Temperature      = T_dust_em;
                        d_out[aa].Radiation_Temperature = Trad;
                        fdust_vs_solar = rt_ir_fdust_vs_solar_pure(T_dust_em);
                        struct rt_ir_gas_cell_state st;
#ifdef COOLING
                        const double x_H0 = in.ir_x_H0, x_Hp = in.ir_x_Hp;
#else
                        const double x_H0 = 0.0, x_Hp = 0.0;
#endif
                        rt_ir_gas_cell_state_init_vals(Zfac, in.zmetals, in.x_elec, in.Tgas_pred,
                                                       rho_i, in.k_mol_scale, x_H0, x_Hp, &st);
                        struct rt_ir_trad_gas_cache tc;
                        tc.Trad_eval = -1.0;
                        tc.have_k_electron = 0;
                        tc.k_electron = 0.0;
                        double kd_tot = 0, kd_abs = 0, kg_tot = 0, kg_abs = 0;
                        rt_kappa_adaptive_IR_from_cache(T_dust_em, Trad, fdust_vs_solar, 1, 1, st, &tc,
                                                        &kd_tot, &kd_abs, &kg_tot, &kg_abs);
                        ir_kappa_val = kd_tot + kg_tot;
                    }
#endif
#endif
                    rt_update_kappas_vals_impl(1, hi_val, hei_val, heii_val,
                                               Zfac, kappa_HHe, fdust_vs_solar, ir_kappa_val, rk);
                }
#endif /* RADTRANSFER */
                {
                    MyFloat dummy_rad[1] = {0};
                    Vec3<MyFloat> dummy_flux[1] = {};
                    SymmetricTensor2<MyFloat> dummy_et[1] = {};
                    const MyFloat *rad_e_arg = dummy_rad;
                    const Vec3<MyFloat> *rad_flux_arg = dummy_flux;
                    const SymmetricTensor2<MyFloat> *et_arg = dummy_et;
                    const MyFloat *rad_kappa_arg = dummy_rad;
                    MyFloat *rad_flux_lim_arg = dummy_rad;
#ifdef RADTRANSFER
                    rad_e_arg     = ip ? phase_cell[i].Rad_E_gamma_Pred : d_in[aa].Rad_E_gamma_Pred;
                    rad_kappa_arg = ip ? phase_cell[i].Rad_Kappa : d_out[aa].Rad_Kappa;
#if defined(RT_FLUXLIMITER) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    rad_flux_lim_arg = ip ? phase_cell[i].Rad_Flux_Limiter : d_out[aa].Rad_Flux_Limiter;
#endif
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
                    rad_flux_arg = ip ? phase_cell[i].Rad_Flux_Pred : d_in[aa].Rad_Flux_Pred;
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && !defined(RT_OTVET)
                    et_arg = ip ? phase_cell[i].ET : d_in[aa].ET;
#endif
                    gradient_transport_finalize_rt_impl(
                        G, pass, limiter, mass_i, rho_i, psize,
                        rad_e_arg, rad_flux_arg, et_arg, rad_kappa_arg, rad_flux_lim_arg);
                }
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED)
                if(ip) {
                    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) { phase_cell[i].CosmicRayDiffusionCoeff[k] = 0; }
                    if(phase_cell[i].Density > 0 && phase_p[i].Mass > 0) {
                        CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients(i, phase_p, phase_cell);
                    }
                }
#endif
                (void)phase_p; (void)d_in; (void)d_out;
            });
#if !defined(GIZMO_GPU_ARENA_DEBUG) \
    && !defined(TURB_DIFF_DYNAMIC) \
    && !(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4) \
    && (!defined(COSMIC_RAY_FLUID) || defined(CRFLUID_EVOLVE_SCATTERINGWAVES) || defined(CRFLUID_DIFFUSION_DEVICE_SUPPORTED))
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
            StepActiveDeviceView shadow_dev_chk;
            const bool shadow_defer_ok = (shadow_d == nullptr)
                && (!host_walk_shadow_is_populated()
                    || (all_ordered_rows && step_borrow_active_device(shadow_dev_chk)));
#else
            (void)all_ordered_rows;
            const bool shadow_defer_ok = true;
#endif
            const bool defer_finalize_fence = in_place && zero_mass_gas.empty()
                && !gizmo_gpu_memory_is_host_coherent()
                && !gizmo_hydro_corridor_mg_step()
                && gizmo_controlled_stop_local_reason() == NULL
                && shadow_defer_ok;
#else
            (void)all_ordered_rows;
            const bool defer_finalize_fence = false;
#endif
            if(defer_finalize_fence) {
                if(gizmo_gpu_check_launch_error("grad_gpu_finalize", n_act)) {
                    try { Kokkos::fence("grad_gpu_finalize_launch_err"); }
                    catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "hydro_gradient_calc_gpu_pipeline: finalize launch-error drain failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    gizmo_request_controlled_stop(7711, "hydro_gradient_calc_gpu_pipeline: finalize kernel launch failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
            } else {
                Kokkos::fence("grad_gpu_finalize");
            }
            cg_fence_deferred = false;
        } catch(const std::exception &) {
            if(cg_fence_deferred) {
                try { Kokkos::fence("grad_gpu_finalize_err"); }
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "hydro_gradient_calc_gpu_pipeline: finalize error drain failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                cg_fence_deferred = false;
            }
            gizmo_request_controlled_stop(7711, "hydro_gradient_calc_gpu_pipeline: finalize kernel failed", __FILE__, __LINE__, __FUNCTION__);
        }
        if(in_place) {device_end(phase);}

        if(!in_place && gizmo_controlled_stop_local_reason() == NULL) {
            auto unpack_out = [](int i, const GradCompactOut &out) {
                CellP[i].Gradients = out.Gradients;
#ifdef MHD_NON_IDEAL
                CellP[i].Eta_MHD_OhmicResistivity_Coeff = out.Eta_MHD_OhmicResistivity_Coeff;
                CellP[i].Eta_MHD_HallEffect_Coeff = out.Eta_MHD_HallEffect_Coeff;
                CellP[i].Eta_MHD_AmbiPolarDiffusion_Coeff = out.Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
                CellP[i].Face_Area                   = out.Face_Area;
                CellP[i].FlagForConstrainedGradients = out.FlagForConstrainedGradients;
#endif
#if defined(TURB_DRIVING) || defined(OUTPUT_VORTICITY)
                CellP[i].Vorticity = out.Vorticity;
#endif
#if (SINGLE_STAR_SINK_FORMATION & 4)
                CellP[i].Density_Relative_Maximum_in_Kernel = out.Density_Relative_Maximum_in_Kernel;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
                P[i].AGS_zeta = out.AGS_zeta;
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                P[i].GradRho = out.GradRho;
#endif
#ifdef CONDUCTION
                CellP[i].Kappa_Conduction = out.Kappa_Conduction;
#endif
#ifdef VISCOSITY
                CellP[i].Eta_ShearViscosity = out.Eta_ShearViscosity;
                CellP[i].Zeta_BulkViscosity = out.Zeta_BulkViscosity;
#endif
#ifdef TURB_DIFFUSION
                CellP[i].TD_DiffCoeff = out.TD_DiffCoeff;
#endif
#ifdef TURB_DIFF_DYNAMIC
                CellP[i].Velocity_hat = out.Velocity_hat;
                CellP[i].VelShear_bar = out.VelShear_bar;
                CellP[i].MagShear     = out.MagShear;
                CellP[i].MagShear_bar = out.MagShear_bar;
#endif
#ifdef RADTRANSFER
                for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                    CellP[i].Rad_Kappa[k] = out.Rad_Kappa[k];
#if defined(RT_FLUXLIMITER) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                    CellP[i].Rad_Flux_Limiter[k] = out.Rad_Flux_Limiter[k];
#endif
                }
#ifdef RT_INFRARED
                CellP[i].Dust_Temperature      = out.Dust_Temperature;
                CellP[i].Radiation_Temperature = out.Radiation_Temperature;
#endif
#endif
            };
            (void) grad_stream_d2h_scatter(d_out, act_host, n_act, unpack_out);
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES)
            if(gizmo_controlled_stop_local_reason() == NULL) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_act))
#endif
                for(int aa = 0; aa < n_act; aa++) {
                    const int i = act_host[aa];
                    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) { CellP[i].CosmicRayDiffusionCoeff[k] = 0; }
                    if(CellP[i].Density > 0 && P[i].Mass > 0) {
                        CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients(i, P, CellP);
                    }
                }
            }
#endif
            gpu_particles_arena_invalidate();
        }
    }

    /* Finalize any omitted Mass<=0 active gas cells on host (usually 0 cells). */
    for(size_t z = 0; z < zero_mass_gas.size(); z++) {
        const int i = zero_mass_gas[z];
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
        P[i].GradRho = CellP[i].Gradients.Density;
#endif
#if defined(TURB_DRIVING) || defined(OUTPUT_VORTICITY)
        CellP[i].Vorticity = CellP[i].Gradients.Velocity.curl();
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
        if(in_place && all_small_fused) { host_walk_shadow_update_particle(i); }
#endif
#if (SINGLE_STAR_SINK_FORMATION & 4)
        CellP[i].Density_Relative_Maximum_in_Kernel = zero_mass_passer[z].Maxima.Density;
#endif
        calculate_and_assign_conduction_and_viscosity_coefficients(i, P, CellP);
        calculate_and_assign_nonideal_mhd_coefficients(i, P, CellP);
#ifdef TURB_DIFFUSION
#ifdef TURB_DIFF_DYNAMIC
        CellP[i].VelShear_bar = Mat3<MyDouble>{};
#endif
        calculate_and_assign_turbulent_diffusion_coefficients(i, P, CellP);
#endif
#ifdef EOS_ELASTIC
        elastic_body_update_driftkick_P(i, 1., 2, P, CellP);
#endif
        const struct gradient_slope_limiter_settings limiter = gradient_slope_limiter_settings_for(i, 0.0);
        gradient_transport_finalize(i, zero_mass_passer[z], limiter);
    }
    if(shadow_updated_inline_out) {
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
        *shadow_updated_inline_out = in_place && all_small_fused && (gizmo_controlled_stop_local_reason() == NULL)
            && (!host_walk_shadow_is_populated() || shadow_d != nullptr);
#else
        *shadow_updated_inline_out = true;
#endif
    }
}
static void grad_compute_local_gate(bool corridor_built_csr,
                                    bool &in_place_out,
                                    const nlr_external_csr *&corridor_csr_init_out,
                                    int &n_act_out,
                                    GradDevPoolLease &lease,
                                    int gate_in[5])
{
    const bool in_place = (gizmo_particle_storage_device_reads_in_place() != 0);
    const nlr_external_csr *corridor_csr_init = corridor_built_csr
        ? nlr_corridor_compat_csr(!in_place, NlrCorridorReadSite::GradientInit) : nullptr;
    const int n_act = (corridor_csr_init != nullptr) ? corridor_csr_init->num_active : 0;
    int local_ready = (corridor_built_csr && corridor_csr_init != nullptr) ? 1 : 0;
    /* On coherent CPU+GPU machines (GH200/GB200) running in host system-memory (ATS) mode,
     * device gradient kernels would read/write host-resident P[]/CellP[] across NVLink-C2C
     * from multiple ranks per GPU; keep those calls on local host OpenMP threads. */
    if(gizmo_gpu_memory_is_host_coherent() && !gizmo_particle_storage_is_device_resident()) {
        local_ready = 0;
    }
#ifdef EOS_ELASTIC
    if(!in_place) { local_ready = 0; }
#endif
    bool staging_ok = in_place;
    if(local_ready && n_act > 0 && !in_place) {
        void *s0 = nullptr, *s1 = nullptr;
        size_t sb = 0;
        staging_ok = (gizmo_gpu_copy_staging_get_slots(&s0, &s1, &sb) != 0
                      && sb >= sizeof(GradCompactIn) && sb >= sizeof(GradCompactOut));
    }
    if(local_ready && n_act > 0) {
        const size_t d_accums_est = (size_t)n_act * sizeof(struct GasGraddata_out_);
        GradPoolRequired required;
        if(lease.held && (!in_place || !grad_pool_required(n_act, in_place, required)
                         || !grad_pool_covers(required, true))) {lease.release();}
        if(!lease.held && gpu_ngb_has_pending(&gizmo_sym_neighbor_list_device)) {
            gpu_ngb_drain_pending();
            if(gizmo_controlled_stop_local_reason()) {local_ready = 0;}
        }
        if(!local_ready || !staging_ok || (!lease.held && !grad_dev_pool_acquire(n_act, in_place, d_accums_est, lease))) {
            local_ready = 0;
        }
    }
    const bool resident_csr = in_place && !gizmo_gpu_memory_is_host_coherent()
        && (n_act == 0 || (corridor_csr_init && corridor_csr_init->device
            && corridor_csr_init->device->d_active
            && corridor_csr_init->device->num_active == n_act
            && corridor_csr_init->layout.generation == particle_arena::layout_stamp().generation));
    /* Ordered device rows let admitted small batches update the host walk shadow
     * from device indices. Empty ranks join the same readiness vote. */
    const bool ordered_device_rows = resident_csr && (n_act == 0
        || (corridor_csr_init->row_order != 0
            && corridor_csr_init->device_active_indices == corridor_csr_init->device->d_active));
    const int row_readiness = ordered_device_rows ? 2 : (resident_csr ? 1 : 0);
    const int local_no_stop = (gizmo_controlled_stop_local_reason() == NULL) ? 1 : 0;
#if GIZMO_GRAD_SMALL_FUSED_SUPPORTED
    const bool local_csr_small_ok = grad_csr_small_ok(corridor_csr_init, n_act)
        && (n_act == 0
            || (g_grad_dev_pool.d_small_in != nullptr
                && g_grad_dev_pool.d_small_out != nullptr
                && g_grad_dev_pool.cap_small_in >= (size_t)n_act * sizeof(GradientsSpec::ActiveData)
                && g_grad_dev_pool.cap_small_out >= (size_t)n_act * sizeof(struct GasGraddata_out_)));
    const int local_small_fused = (in_place && ordered_device_rows && local_no_stop
        && gizmo_sym_all_active_gas_eligible
        && n_act < GIZMO_GRAD_SMALL_FUSED_MAX_ROWS && local_csr_small_ok
        && (n_act == 0 || grad_small_init_resources_ok())) ? 1 : 0;
#else
    const int local_small_fused = 0;
#endif
    in_place_out = in_place;
    corridor_csr_init_out = corridor_csr_init;
    n_act_out = n_act;
    gate_in[0] = local_ready;
    gate_in[1] = -n_act;
    gate_in[2] = row_readiness;
    gate_in[3] = local_no_stop;
    gate_in[4] = local_small_fused;
}

bool hydro_gradient_corridor_preflight(int gate_in[5])
{
    GradDevPoolLease prepared;
    const auto *live = gizmo_hydro_corridor_external_csr(false);
    const bool reuse = g_corridor_grad_gate.resources_prepared && live
        && !gizmo_gpu_default_space_is_host()
        && g_corridor_grad_gate.n_act == live->num_active
        && g_corridor_grad_gate.step == All.NumCurrentTiStep
        && g_corridor_grad_gate.ti == All.Ti_Current
        && gizmo_particle_storage_device_reads_in_place()
        && !gizmo_gpu_memory_is_host_coherent() && !gizmo_controlled_stop_local_reason();
    if(reuse) {prepared.take_from(g_corridor_grad_gate.lease);}
    hydro_gradient_corridor_release_gate();
    g_corridor_grad_gate.lease.take_from(prepared);
    if(gizmo_gpu_default_space_is_host()) {return false;}
    const bool corridor_built_csr = (gizmo_hydro_corridor_external_csr(false) != nullptr);
    grad_compute_local_gate(corridor_built_csr,
                            g_corridor_grad_gate.in_place,
                            g_corridor_grad_gate.csr,
                            g_corridor_grad_gate.n_act,
                            g_corridor_grad_gate.lease,
                            gate_in);
    return true;
}

void hydro_gradient_corridor_publish_gate(const int gate_out[5], unsigned long long pool_epoch)
{
    for(int k = 0; k < 5; ++k) {g_corridor_grad_gate.gate_out[k] = gate_out[k];}
    g_corridor_grad_gate.pool_epoch = pool_epoch;
    g_corridor_grad_gate.layout_gen = particle_arena::layout_stamp().generation;
    g_corridor_grad_gate.step       = All.NumCurrentTiStep;
    g_corridor_grad_gate.ti         = All.Ti_Current;
    g_corridor_grad_gate.valid      = true;
}

#endif /* GIZMO_GRADIENTS_GPU_PIPELINE */

void hydro_gradient_calc(void)
{
    cpu_charge(CPU_DENSMISC, measure_time());
    double t0 = my_second();
    /* The per-active host loops below each write only their own particle, so they thread over the
     * active list on any step with enough actives to pay for it. */
    StepActiveDeviceView step_active;
    const bool native_active_list = step_borrow_active_device(step_active);
    if(!native_active_list) {step_materialize_active();}
    int n_active_list = native_active_list ? step_active.count : (int)ActiveParticleList.size();

#ifdef TURB_DIFF_DYNAMIC
    /* (0) Velocity_bar takes its smoothing once, on its owner, before anything
     * reads it on a neighbour: the Velocity_hat pair term differences the
     * neighbour's Velocity_bar against the particle's own, so the ghost refresh
     * below must ship the scaled value. Done in either corridor mode, never
     * inside the refresh (whose fallback can rebuild and repeat). */
    {
        int scaled_gpu = 0;
        if(n_active_list > 0 &&
           !gizmo_gpu_default_space_is_host() &&
           gizmo_particle_storage_is_device_resident() &&
           ((native_active_list && !gizmo_gpu_memory_is_host_coherent() && n_active_list >= 256) ||
            gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) n_active_list)))
        {
            int *d_act_v = native_active_list ? nullptr : (int *) gizmo_gpu_alloc_device((size_t) n_active_list * sizeof(int), "grad_vbar_scale_act");
            if(native_active_list || d_act_v) {
                try {
                    GIZMO_GPU_ENSURE_ALL_FRESH();
                    if(d_act_v) {
                        gizmo_gpu_copy_to_device(d_act_v, ActiveParticleList.data(), (size_t) n_active_list * sizeof(int));
                    }
                    const struct particle_data *kp = P;
                    struct gas_cell_data *kc = CellP;
                    const int *kact = native_active_list ? step_active.ids : d_act_v;
                    const double smooth_fac = All.TurbDynamicDiffSmoothing;
                    gizmo_gpu_kernel_launch("grad_vbar_smooth", n_active_list, KOKKOS_LAMBDA(const int idx) {
                        const int i = kact[idx];
                        volatile int gas = kp[i].Type == 0;
                        if(gas) {kc[i].Velocity_bar *= smooth_fac;}
                    });
                    gizmo_gpu_free_device(d_act_v);
                    gpu_particles_arena_invalidate();
                    scaled_gpu = 1;
                } catch(...) {
                    try {
                        Kokkos::fence();
                    } catch(...) {
                        gizmo_fatal_hard_exit_reviewed(7715, "grad_vbar_smooth: recovery fence failed",
                                                       __FILE__, __LINE__, __FUNCTION__);
                    }
                    gizmo_request_controlled_stop(7715, "grad_vbar_smooth: device launch failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                    gizmo_gpu_free_device_unfenced(d_act_v);
                    scaled_gpu = 1; /* preserve collective participation */
                }
            }
        }
        if(!scaled_gpu) {
            step_materialize_active();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_active_list))
#endif
            for(int idx = 0; idx < n_active_list; idx++) {
                const int i = ActiveParticleList[idx];
                if(P[i].Type == 0) {CellP[i].Velocity_bar *= All.TurbDynamicDiffSmoothing;}
            }
        }
    }
#endif

    /* (1) Corridor topology. The shared active list (and, in Mode A, the
     * ghost pool + CSR) was built ONCE at gizmo_hydro_corridor_begin(); this
     * function builds nothing. Mode A with a published view: refresh ghost
     * field values (owner-side fields written since the corridor import:
     * cellcorrections' volumes, density and pressure; the dynamic-diffusion
     * filter's Velocity_bar and Norm_hat), or, with neither compiled, only
     * check the pool is still the corridor's own import — the refresh may
     * rebuild+republish the CSR view, so the view is re-fetched per
     * iteration below, never cached across a refresh. Mode B: nothing to do
     * here (request-driven walkers use the corridor-built active list; no
     * ghosts, no CSR). Mode A WITHOUT a published view and with active gas
     * is a corridor sequencing bug — fail loudly, never quietly rebuild. */
    const GizmoHydroCorridorMode   corridor_mode = gizmo_hydro_corridor_get_mode();
#if GIZMO_GRADIENTS_GPU_PIPELINE
    /* A failed plan can re-import during revalidation, before the local gate. */
    if(!g_corridor_grad_gate.valid && gpu_ngb_has_pending(&gizmo_sym_neighbor_list_device)) {
        gpu_ngb_drain_pending();
    }
#endif
    const bool corridor_built_csr = (gizmo_hydro_corridor_external_csr(false) != nullptr);
    if(corridor_built_csr) {
#if defined(HYDRO_VOLUME_CORRECTIONS) || defined(TURB_DIFF_DYNAMIC)
        gizmo_hydro_corridor_refresh_ghost_values("pre_gradients");
#else
        /* Neither writer of the "pre_gradients" stage is compiled (the only
         * routines between gizmo_hydro_corridor_begin and here, in accel.cc;
         * keep this condition in step with them), so the corridor import is
         * still current: a value refresh here would ship every ghost again
         * unchanged. */
        gizmo_hydro_corridor_revalidate_ghost_pool("pre_gradients");
#endif
    } else if(corridor_mode == GizmoHydroCorridorMode::MODE_A
              && gizmo_sym_any_active_global) {
        printf("FATAL: hydro_gradient_calc in Mode A with active gas but no published corridor CSR on task %d.\n", ThisTask);
        fflush(stdout);
        endrun(7315);
    }

#if GIZMO_GRADIENTS_GPU_PIPELINE
    /* Collective entry gate: all ranks must agree before entering hydro_gradient_calc_gpu_pipeline()
     * so MHD-CG inter-iteration ghost exchanges never mix host and device pack_device callbacks
     * across ranks when one rank falls below GPU_OFFLOAD_PARTICLE_LOOP (e.g. STARFORGE Step 83).
     * Mode A + gizmo_sym_any_active_global is already collective (Mode B tiny-N skips with zero MPI). */
    if(corridor_mode == GizmoHydroCorridorMode::MODE_A
       && gizmo_sym_any_active_global
       && !gizmo_gpu_default_space_is_host()
       && !gizmo_hydro_corridor_mg_step()) {
        bool in_place = false;
        const nlr_external_csr *corridor_csr_init = nullptr;
        int n_act = 0;
        GradDevPoolLease lease;
        int gate_out[5] = {};
        /* Gate-consumption choice depends strictly on the collective g_corridor_grad_gate.valid
         * flag published iff corridor_plan_build_for_corridor() succeeded on every rank (never
         * branch MPI sequence on a local stamp mismatch). Verify local stamps fail-loudly. */
        const bool use_fused_gate = g_corridor_grad_gate.valid;
        if(use_fused_gate) {
            in_place = g_corridor_grad_gate.in_place;
            corridor_csr_init = g_corridor_grad_gate.csr;
            n_act = g_corridor_grad_gate.n_act;
            const unsigned long long stamped_epoch = g_corridor_grad_gate.pool_epoch;
            const uint64_t stamped_layout = g_corridor_grad_gate.layout_gen;
            const int64_t stamped_step = g_corridor_grad_gate.step;
            const integertime stamped_ti = g_corridor_grad_gate.ti;
            lease.take_from(g_corridor_grad_gate.lease);
            for(int k = 0; k < 5; ++k) {gate_out[k] = g_corridor_grad_gate.gate_out[k];}
            g_corridor_grad_gate.valid = false;
            g_corridor_grad_gate.csr = nullptr;
            g_corridor_grad_gate.n_act = 0;
            const nlr_external_csr *live_csr = corridor_built_csr
                ? nlr_corridor_compat_csr(!in_place, NlrCorridorReadSite::GradientInit) : nullptr;
            if(!corridor_built_csr || live_csr != corridor_csr_init
               || stamped_step != All.NumCurrentTiStep || stamped_ti != All.Ti_Current
               || stamped_epoch != gizmo_hydro_corridor_pool_epoch()
               || stamped_layout != particle_arena::layout_stamp().generation) {
                gizmo_fatal_hard_exit_reviewed(7315,
                    "hydro_gradient_calc: fused corridor gate stamp mismatch",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        } else {
            hydro_gradient_corridor_release_gate();
            int gate_in[5] = {};
            grad_compute_local_gate(corridor_built_csr, in_place, corridor_csr_init, n_act, lease, gate_in);
            for(int k = 0; k < 5; ++k) {gate_out[k] = gate_in[k];}
            if(NTask > 1) {
                MPI_Allreduce(gate_in, gate_out, 5, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            }
        }
        const int all_ready = gate_out[0];
        const int max_n_act = -gate_out[1];
        const bool all_ordered_rows = (gate_out[2] == 2);
        const bool skip_initial_stop_poll = all_ordered_rows && (gate_out[3] == 1);
        const bool all_small_fused = (gate_out[4] == 1) && all_ordered_rows;
        if((!all_ready || !all_small_fused)
           && gpu_ngb_has_pending(&gizmo_sym_neighbor_list_device)) {
            gpu_ngb_drain_pending();
        }
        const int offload_min = gizmo_gpu_offload_min_count(GPU_OFFLOAD_PARTICLE_LOOP);
        if(all_ready && max_n_act > 0
           && (all_ordered_rows || (gate_out[2] && max_n_act >= 256) || max_n_act >= offload_min)) {
                [[maybe_unused]] const bool ordered_small_rows = all_ordered_rows && max_n_act < 256;
                std::vector<int> zero_mass_gas;
                /* The corridor's ordered selection already checked every active gas mass. */
                bool zm_done_gpu = gizmo_sym_all_active_gas_eligible;
                StepActiveDeviceView active;
                const bool native_active = in_place && step_borrow_active_device(active);
                const int n_zm_candidates = native_active ? active.count : n_active_list;
                if(!zm_done_gpu && in_place && n_zm_candidates > 0) {
                    /* Hold a pool lease even when this rank has n_act == 0 eligible gradient rows
                     * so gizmo_device_has_room() below cannot trim g_grad_dev_pool during growth. */
                    GradDevPoolLease zm_lease;
                    g_grad_dev_pool.in_use++;
                    zm_lease.held = true;
                    const size_t need_zm = (size_t)n_zm_candidates;
                    if(!g_grad_dev_pool.d_zm_act || !g_grad_dev_pool.d_zm_out || g_grad_dev_pool.cap_zm < need_zm) {
                        size_t want_zm = (g_grad_dev_pool.cap_zm > 0 && need_zm < g_grad_dev_pool.cap_zm * 2)
                                       ? (g_grad_dev_pool.cap_zm * 2) : need_zm;
                        if(!gizmo_device_has_room(want_zm * 2ULL * sizeof(int), 0.35)) {want_zm = need_zm;}
                        if(gizmo_device_has_room(want_zm * 2ULL * sizeof(int), 0.35)) {
                            struct ZmScopedDevFree {
                                int *p = nullptr;
                                ~ZmScopedDevFree() { if(p) { gizmo_gpu_free_device_unfenced(p); } }
                                int *release() { int *r = p; p = nullptr; return r; }
                            };
                            try {
                                ZmScopedDevFree na, no;
                                na.p = (int *) gizmo_gpu_alloc_device(want_zm * sizeof(int), "grad_zm_act");
                                if(na.p) { no.p = (int *) gizmo_gpu_alloc_device(want_zm * sizeof(int), "grad_zm_out"); }
                                if(na.p && no.p) {
                                    if(g_grad_dev_pool.d_zm_act || g_grad_dev_pool.d_zm_out) {
                                        Kokkos::DefaultExecutionSpace().fence("grad_zm_pool_grow");
                                        if(g_grad_dev_pool.d_zm_act) { gizmo_gpu_free_device_unfenced(g_grad_dev_pool.d_zm_act); }
                                        if(g_grad_dev_pool.d_zm_out) { gizmo_gpu_free_device_unfenced(g_grad_dev_pool.d_zm_out); }
                                    }
                                    g_grad_dev_pool.d_zm_act = na.release();
                                    g_grad_dev_pool.d_zm_out = no.release();
                                    g_grad_dev_pool.cap_zm   = want_zm;
                                }
                            } catch(...) {}
                        }
                    }
                    if(!g_grad_dev_pool.d_zm_cnt && g_grad_dev_pool.d_zm_act && g_grad_dev_pool.d_zm_out) {
                        g_grad_dev_pool.d_zm_cnt = (int *) gizmo_gpu_alloc_device(sizeof(int), "grad_zm_cnt");
                    }
                    int *staged_active = native_active ? nullptr : g_grad_dev_pool.d_zm_act;
                    const int *d_act = native_active ? active.ids : staged_active;
                    int *d_zm  = g_grad_dev_pool.d_zm_out;
                    int *d_cnt = g_grad_dev_pool.d_zm_cnt;
                    if(d_cnt && d_act && d_zm && g_grad_dev_pool.cap_zm >= need_zm) {
                        const Kokkos::DefaultExecutionSpace exec;
                        using UmDevInt   = Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                        using UmHostCInt = Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                        int zm_cnt = 0;
                        try {
                            if(staged_active) {
                                Kokkos::deep_copy(exec, UmDevInt(staged_active, n_zm_candidates),
                                                  UmHostCInt(ActiveParticleList.data(), n_zm_candidates));
                            }
                            GIZMO_GPU_ENSURE_ALL_FRESH();
                            Kokkos::deep_copy(exec, UmDevInt(d_cnt, 1), 0);
                            const struct particle_data *kp = P;
                            Kokkos::parallel_for("grad_zero_mass_scan", Kokkos::RangePolicy<>(exec, 0, n_zm_candidates), KOKKOS_LAMBDA(const int idx) {
                                const int i = d_act[idx];
                                volatile int omitted = kp[i].Type == 0 && !(kp[i].Mass > 0);
                                if(omitted) {
                                    const int pos = Kokkos::atomic_fetch_add(d_cnt, 1);
                                    d_zm[pos] = i;
                                }
                            });
                            Kokkos::View<int, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_cnt(&zm_cnt);
                            Kokkos::View<int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_cnt_v(d_cnt);
                            Kokkos::deep_copy(exec, h_cnt, d_cnt_v);
                            exec.fence("grad_zero_mass_cnt");
                            if(zm_cnt > 0) {
                                zero_mass_gas.resize((size_t)zm_cnt);
                                Kokkos::deep_copy(exec,
                                                  Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(zero_mass_gas.data(), (size_t)zm_cnt),
                                                  Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_zm, (size_t)zm_cnt));
                                exec.fence("grad_zero_mass_d2h");
                            }
                            zm_done_gpu = true;
                        } catch(...) {
                            try {
                                exec.fence("grad_zero_mass_err");
                            } catch(...) {
                                gizmo_fatal_hard_exit_reviewed(7715, "grad_zero_mass_scan: recovery fence failed",
                                                               __FILE__, __LINE__, __FUNCTION__);
                            }
                            zero_mass_gas.clear();
                            zm_done_gpu = false;
                        }
                    }
                }
                if(!zm_done_gpu) {
                    step_materialize_active();
                    for(int idx = 0; idx < n_active_list; idx++) {
                        const int i = ActiveParticleList[idx];
                        if(P[i].Type == 0 && !(P[i].Mass > 0)) { zero_mass_gas.push_back(i); }
                    }
                }
                bool shadow_updated_inline = false;
                hydro_gradient_calc_gpu_pipeline(corridor_csr_init, n_act, in_place, lease, zero_mass_gas,
                                                 skip_initial_stop_poll, all_ordered_rows, all_small_fused,
                                                 &shadow_updated_inline);
#ifdef OTH_P0_SCOREBOARD
                int device_shadow_rows = 0;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
                if(!shadow_updated_inline) {
                    StepActiveDeviceView shadow_active;
                    if(all_ordered_rows && step_borrow_active_device(shadow_active)) {
                        host_walk_shadow_update_device_indices(shadow_active.ids, shadow_active.count);
#ifdef OTH_P0_SCOREBOARD
                        device_shadow_rows = shadow_active.count;
#endif
                    } else {
                        step_materialize_active();
                        host_walk_shadow_update_indices(ActiveParticleList.data(), n_active_list);
                    }
                }
#endif
#ifdef OTH_P0_SCOREBOARD
                if(ordered_small_rows) {
                    nlr_note_tiny_resident_gradients(/*below_cutoff=*/max_n_act < offload_min, !zm_done_gpu, device_shadow_rows);
                }
#endif
                double t1 = my_second();
                cpu_chain_sync(t1);
                (void)t0; (void)t1;
                return;
        }
    }
#endif

    step_materialize_active();
    n_active_list = (int)ActiveParticleList.size();
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_active_list))
#endif
    for(int idx = 0; idx < n_active_list; idx++) {
        const int i = ActiveParticleList[idx];
        if(P[i].Type != 0 || P[i].Mass <= 0) continue;
        for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++)
            for(int kd = 0; kd < 3; kd++)
                CellP[i].Gradients_CBE_prev_rho[kb][kd] =
                    CellP[i].Gradients_CBE_basis_moments[kb][0][kd];
    }
    gizmo_hydro_corridor_refresh_ghost_values_compact_active_gas("cbe_prev_rho", &cbe_gas_gradient_ghost_record);
#endif

    /* (2) Per-active gradient scratch — persistent capacity-managed raw buffer
     * (grow-only up to GIZMO_GRAD_PASSER_RETAIN_CAP_BYTES with 1.25x headroom,
     * transient RAII storage for larger requests). Transient scratch: every
     * entry that is read is first zeroed by the per-active memset below, and
     * non-active entries are never accessed (apply_active_writeback writes only
     * passer[i] for the active home i; finalize reads only ActiveParticleList).
     * Raw malloc avoids copying dead scratch and avoids faulting/zeroing
     * O(N_gas) untouched pages when N_gas grows on a tiny-N step. On host OOM,
     * record a collective-safe controlled stop and leave passer_base=nullptr so
     * this rank still traverses the collective gradient communication path. */
    static_assert(std::is_trivially_copyable<struct temporary_data_topass>::value,
                  "temporary_data_topass must be trivially copyable for raw scratch storage");
    static constexpr size_t GIZMO_GRAD_PASSER_RETAIN_CAP_BYTES = 512ULL * 1024ULL * 1024ULL;
    struct GasGradPasserHolder {
        struct temporary_data_topass *ptr = nullptr;
        size_t cap = 0;
        ~GasGradPasserHolder() { free(ptr); }
    };
    static GasGradPasserHolder gas_grad_passer_storage;
    GasGradPasserHolder transient_passer;
    const size_t elem_sz = sizeof(struct temporary_data_topass);
    const size_t need_passer = (N_gas > 0) ? (size_t)N_gas : 1;
    const size_t need_bytes = (need_passer <= SIZE_MAX / elem_sz) ? (need_passer * elem_sz) : SIZE_MAX;
    struct temporary_data_topass *passer_base = nullptr;
    if(need_bytes <= GIZMO_GRAD_PASSER_RETAIN_CAP_BYTES) {
        if(need_passer > gas_grad_passer_storage.cap) {
            free(gas_grad_passer_storage.ptr);
            gas_grad_passer_storage.ptr = nullptr;
            gas_grad_passer_storage.cap = 0;
            size_t alloc_cap = need_passer + (need_passer >> 2);
            const size_t max_ret_cap = GIZMO_GRAD_PASSER_RETAIN_CAP_BYTES / elem_sz;
            if(alloc_cap < need_passer || alloc_cap > max_ret_cap) {alloc_cap = max_ret_cap;}
            if(alloc_cap < need_passer) {alloc_cap = need_passer;}
            struct temporary_data_topass *p = (struct temporary_data_topass *)malloc(alloc_cap * elem_sz);
            if(!p && alloc_cap > need_passer) {
                alloc_cap = need_passer;
                p = (struct temporary_data_topass *)malloc(alloc_cap * elem_sz);
            }
            if(p) {
                gas_grad_passer_storage.ptr = p;
                gas_grad_passer_storage.cap = alloc_cap;
            }
        }
        passer_base = gas_grad_passer_storage.ptr;
    } else {
        /* Over retention cap: release retained buffer first to maximize free RAM for transient alloc. */
        free(gas_grad_passer_storage.ptr);
        gas_grad_passer_storage.ptr = nullptr;
        gas_grad_passer_storage.cap = 0;
        if(need_bytes < SIZE_MAX) {
            transient_passer.ptr = (struct temporary_data_topass *)malloc(need_bytes);
            if(transient_passer.ptr) {transient_passer.cap = need_passer;}
        }
        passer_base = transient_passer.ptr;
    }
    if(!passer_base) {
        gizmo_request_controlled_stop(7711, "hydro_gradient_calc: failed to allocate gas_grad_passer_storage",
                                      __FILE__, __LINE__, __FUNCTION__);
    }

    /* (3) Zero CellP[i].Gradients.*, P[i].AGS_zeta, passer[i], etc. on host
     * for every active gas particle. Mirrors hydro/gradients.cc:552-620
     * verbatim. */
#ifdef TURB_DIFF_DYNAMIC
    double smoothInv = 1.0 / All.TurbDynamicDiffSmoothing;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_active_list))
#endif
    for(int idx = 0; idx < n_active_list; idx++) {
        const int i = ActiveParticleList[idx];
        if(P[i].Type != 0) continue;
        int k2;
        if(passer_base) {memset(&passer_base[i], 0, sizeof(struct temporary_data_topass));}
#ifdef HYDRO_SPH
#ifdef MAGNETIC
        CellP[i].DtB = {};
#endif
#ifdef DIVBCLEANING_DEDNER
        CellP[i].divB = 0;
#endif
#ifdef SPHAV_CD10_VISCOSITY_SWITCH
        CellP[i].alpha_limiter = 0;
#endif
#endif
#ifdef TURB_DIFF_DYNAMIC
        CellP[i].Velocity_hat = CellP[i].Velocity_bar * smoothInv;   /* Velocity_bar already smoothed in (0) */
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
        P[i].AGS_zeta = 0;
#endif
        CellP[i].Gradients.Density  = {};
        CellP[i].Gradients.Pressure = {};
        CellP[i].Gradients.Velocity = {};
#ifdef GENERAL_RELATIVITY
        CellP[i].Gradients.RestMassDensity = {};
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
        CellP[i].Gradients.InternalEnergy = {};
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
        CellP[i].Gradients.ElectronNumberDensity = {};
        CellP[i].Gradients.ElectronTemperature   = {};
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
        CellP[i].Gradients.E_battery_T2 = {};
#endif
        gradient_transport_zero(i);
#ifdef DOGRAD_SOUNDSPEED
        CellP[i].Gradients.SoundSpeed = {};
#endif
#ifdef MAGNETIC
#ifndef MHD_CONSTRAINED_GRADIENT
        CellP[i].Gradients.B = {};
#else
        CellP[i].Face_Area = {};
#endif
#if defined(DIVBCLEANING_DEDNER) && !defined(MHD_CONSTRAINED_GRADIENT_MIDPOINT)
        CellP[i].Gradients.Phi = {};
#endif
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
        for(k2 = 0; k2 < NUM_METAL_SPECIES; k2++) { CellP[i].Gradients.Metallicity[k2] = {}; }
#endif
        (void)k2;
    }

    /* (4) Arena invalidation: host zeroed CellP[i].Gradients.* / AGS_zeta;
     * arena (if previously populated by density_gpu) is stale. */
    gpu_particles_arena_invalidate();

    /* (5) MHD-CG outer loop. */
    GradientsAux aux = {};
    aux.passer    = passer_base;
    aux.grad_iter = 0;

    /* Active-list source: both modes use the corridor-built broad list —
     * Mode A via the published CSR view, Mode B via gizmo_sym_active_indices
     * directly. Using gizmo_sym_* (rather than a fresh nlr_build_active_list)
     * matches the legacy GPU walker exactly AND keeps the LIFO clean: an
     * in-iter nlr_build_active_list would mymalloc on top of the sym_* arena,
     * blocking the between-iter corridor refresh from freeing
     * sym_neighbor_list — abort 814. */
    const bool nothing_to_do =
        (!corridor_built_csr) && (!gizmo_sym_any_active_global);

    for(int grad_iter = 0; (!nothing_to_do) && grad_iter < NUMBER_OF_GRADIENT_ITERATIONS; grad_iter++) {
        aux.grad_iter = grad_iter;

        /* (5a) Zero per-iter passer fields (mirrors gradients.cc:637-646). */
        if(grad_iter > 0 && passer_base) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_active_list))
#endif
            for(int idx = 0; idx < n_active_list; idx++) {
                const int i = ActiveParticleList[idx];
                if(P[i].Type != 0) continue;
#ifdef MHD_CONSTRAINED_GRADIENT
                passer_base[i].FaceDotB = 0;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
                passer_base[i].PhiGrad = {};
#endif
#endif
            }
        }

        /* (5b) Build args. Mode A consumes the corridor's external CSR with
         * its broad row list; the view is RE-FETCHED here every iteration
         * because a corridor ghost refresh (pre-gradients or between MHD-CG
         * iters) may rebuild+republish it — a cached pointer would go stale.
         * Mode B uses the corridor-built gizmo_sym_active_indices directly. */
        neighbor_loop_args args = nlr_default_args();
        args.aux = &aux;

        const nlr_external_csr *corridor_csr = nlr_corridor_compat_csr(true, NlrCorridorReadSite::GradientHost);
        if(!passer_base) {
            /* Host scratch OOM on this rank (controlled stop 7711 already requested):
             * pass an empty active list while preserving corridor_csr ownership so
             * Mode A skips ghost teardown/re-import and allocates zero scratch, and
             * Mode B drains cleanly on its dispatch reduction. */
            args.active_list  = nullptr;
            args.num_active   = 0;
            args.external_csr = corridor_csr;
            if(corridor_csr != nullptr || corridor_mode == GizmoHydroCorridorMode::MODE_A) {
                args.dispatch_override = NlrForceMode::A;
            } else if(corridor_mode == GizmoHydroCorridorMode::MODE_B) {
                args.dispatch_override = NlrForceMode::B;
            }
        } else if(corridor_csr != nullptr) {
            args.active_list       = corridor_csr->active_indices;
            args.num_active        = corridor_csr->num_active;
            args.external_csr      = corridor_csr;
            args.dispatch_override = NlrForceMode::A;
        } else {
            args.active_list = gizmo_sym_active_indices;
            args.num_active  = gizmo_sym_num_active;
            if(corridor_mode == GizmoHydroCorridorMode::MODE_A) {
                args.dispatch_override = NlrForceMode::A;
            } else if(corridor_mode == GizmoHydroCorridorMode::MODE_B) {
                args.dispatch_override = NlrForceMode::B;
                args.global_active_known_nonempty = true;
            }
        }

        /* (5c) Kernel dispatch. grad_iter==0 runs the full GradientsSpec;
         * grad_iter>0 (constrained-gradient iterations) runs the slim
         * GradientsIterSpec, which carries only the FaceDotB(+PhiGrad) the
         * iter>0 writeback reads — dropping the dead full-struct payload. The
         * runner is pass-agnostic; the Spec type is the only thing that changes. */
#ifdef MHD_CONSTRAINED_GRADIENT
        if(grad_iter > 0) {
            run_neighbor_loop<GradientsIterSpec>(args);
        } else
#endif
        {
            run_neighbor_loop<GradientsSpec>(args);
        }

#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
        if(grad_iter == 0) {
            const nlr_external_csr *cbe_csr = nlr_corridor_compat_csr(true, NlrCorridorReadSite::GradientCbe);
            if(cbe_csr != nullptr) {
                args.external_csr = cbe_csr;
                args.active_list  = passer_base ? cbe_csr->active_indices : nullptr;
                args.num_active   = passer_base ? cbe_csr->num_active : 0;
                args.dispatch_override = NlrForceMode::A;
            }
            run_neighbor_loop<CbeGasGradLimitSpec>(args);
        }
#endif

        /* (5d) Host between-iter MHD-CG block — verbatim from
         * hydro/gradients.cc:689-829. */
#ifdef MHD_CONSTRAINED_GRADIENT
        if(passer_base) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_active_list))
#endif
        for(int idx = 0; idx < n_active_list; idx++) {
            const int i = ActiveParticleList[idx];
            if(P[i].Type != 0) continue;
            Mat3<MyDouble> gB{};
            Vec3<MyDouble> gPhi{};
            int flag_cg = 1;
            gradient_mhd_cg_apply_cell_impl(P[i].Mass, P[i].KernelRadius, P[i].DrkernNgbFactor,
                                            P[i].Get_Particle_Size(), CellP[i].Density, CellP[i].Pressure,
                                            CellP[i].ConditionNumber, CellP[i].NV_T,
                                            CellP[i].BPred, CellP[i].divB, CellP[i].Face_Area,
                                            passer_base[i], gB, gPhi, flag_cg);
            CellP[i].FlagForConstrainedGradients = flag_cg;
            CellP[i].Gradients.B = gB;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
            CellP[i].Gradients.Phi = gPhi;
#endif
            (void)gPhi;
        }
        }
#endif /* MHD_CONSTRAINED_GRADIENT */

        /* (5e) Refresh ghosts between MHD-CG iters AFTER the host
         * between-iter work, BEFORE the next iter's kernel, so cross-rank
         * pairs see the slope-limited fields. NTask>1 only; skipped after
         * the final iter. The corridor's refresh republishes the CSR view
         * (re-fetched at the top of the next iteration). Mode B has no
         * ghosts to refresh (request/reply reads live peer state). */
#if defined(MHD_CONSTRAINED_GRADIENT)
        if(grad_iter + 1 < NUMBER_OF_GRADIENT_ITERATIONS && NTask > 1) {
            if(corridor_built_csr) {
                static const struct ghost_compact_record mhd_cg_rec = {
                    sizeof(struct mhd_cg_iter_ghost_payload),
                    mhd_cg_iter_ghost_pack,
                    mhd_cg_iter_ghost_unpack,
                    NULL, NULL,
                    mhd_cg_iter_ghost_pack_device,
                    mhd_cg_iter_ghost_unpack_device, true
                };
                gizmo_hydro_corridor_refresh_ghost_values_compact_active_gas("mhd_cg_iter", &mhd_cg_rec);
            }
        }
#endif
    } /* end grad_iter loop */

    /* (6) Post-iter finalization loop — OMP-parallel.
     *
     * Per-i pure body: every write targets CellP[i] / P[i] only (no
     * CellP[j] / P[j] cross-particle writes — those happened during the
     * pair-kernel and were reduced into accum before apply_active_writeback
     * ran). The three calculate_and_assign_* helpers (eos/eos.cc:372,
     * :492, :567) take (i, P, CellP) and were audited per-i pure: zero
     * cell[non-i] / pp[non-i] indexing.
     *
     * schedule(dynamic) absorbs the substantial #ifdef-gated per-i cost
     * imbalance (RT block + KERNEL_CRK_FACES tensor inversion + MHD-CG
     * slope-limit work). Range-for over ActiveParticleList rewritten to
     * indexed for so OMP can partition. Body verbatim from
     * hydro/gradients.cc:851-1223 (with GasGradDataPasser[i] mechanically
     * rewritten as passer_base[i]). */
    if(!nothing_to_do && passer_base) {
    const int n_active_total = (int)ActiveParticleList.size();
    const int *active_list_data = ActiveParticleList.data();
#ifdef _OPENMP
    const int grad_chunk = gizmo_omp_particle_chunk((long long) n_active_total);
#pragma omp parallel for schedule(dynamic, grad_chunk) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_active_total))
#endif
    for(int aa = 0; aa < n_active_total; aa++) {
        int i = active_list_data[aa];
        if(P[i].Type != 0) continue;
        int k, k1;
        (void)k; (void)k1;
        gradient_construct_core_grads_impl(CellP[i].Gradients, CellP[i].ConditionNumber,
                                           CellP[i].Density, P[i].DrkernNgbFactor, CellP[i].NV_T);
#if HYDRO_REGULAR_GRID_STATIC
        regular_grid_construct_core_grads_impl(CellP[i].Gradients, passer_base[i], All.RegularGridDx);
#endif
#ifdef GENERAL_RELATIVITY
        construct_gradient(CellP[i].Gradients.RestMassDensity, i);
#endif
#ifdef TURB_DIFF_DYNAMIC
        for(k = 0; k < 3; k++) { construct_gradient(passer_base[i].GradVelocity_bar[k], i); }
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
        construct_gradient(CellP[i].Gradients.ElectronNumberDensity, i);
        construct_gradient(CellP[i].Gradients.ElectronTemperature, i);
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
        for(k = 0; k < 3; k++) { construct_gradient(CellP[i].Gradients.E_battery_T2[k], i); }
#endif

#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
        P[i].GradRho = CellP[i].Gradients.Density;
#endif

#if defined(TURB_DRIVING) || defined(OUTPUT_VORTICITY)
        CellP[i].Vorticity = CellP[i].Gradients.Velocity.curl();
#endif

#ifdef SPH_TP12_ARTIFICIAL_RESISTIVITY
        {
            double GradBMag = CellP[i].Gradients.B.frobenius_norm_sq();
            double rho_over_m = CellP[i].Density / P[i].Mass;
            double BMag = CellP[i].BPred.norm_sq() * rho_over_m * rho_over_m;
            CellP[i].Balpha = DMAX(DMIN(P[i].KernelRadius * sqrt(GradBMag / (BMag + 1.0e-33)),
                                        0.1 * All.ArtMagDispConst), 0.005);
        }
#endif

#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
        gradient_finalize_ags_zeta_impl(P[i].AGS_zeta, P[i].NumNgb, P[i].KernelRadius, P[i].Mass, P[i].DrkernNgbFactor, P[i].Pos);
        host_walk_shadow_update_particle(i);
#endif

#ifdef HYDRO_SPH
#ifdef MAGNETIC
        if(CellP[i].Density > 0) {
            CellP[i].DtB *= P[i].DrkernNgbFactor * P[i].Mass / (CellP[i].Density * CellP[i].Density) / All.cf_atime;
#ifdef DIVBCLEANING_DEDNER
            CellP[i].divB *= P[i].DrkernNgbFactor * P[i].Mass / (CellP[i].Density * CellP[i].Density);
            if((!isnan(CellP[i].divB)) && (P[i].KernelRadius > 0) && (CellP[i].divB != 0) && (CellP[i].Density > 0)) {
                double tmp_ded = 0.5 * CellP[i].MaxSignalVel;
                double rho_over_m_divb = CellP[i].Density / P[i].Mass;
                double b2_max = CellP[i].BPred.norm_sq() * rho_over_m_divb * rho_over_m_divb;
                b2_max = 100.0 * fabs(sqrt(b2_max) * All.cf_a2inv * P[i].Mass
                          / (CellP[i].Density * All.cf_a3inv) * 1.0
                          / (P[i].KernelRadius * All.cf_atime));
                if(fabs(CellP[i].divB) > b2_max) { CellP[i].divB *= b2_max / fabs(CellP[i].divB); }
                CellP[i].DtPhi = -tmp_ded * tmp_ded * All.DivBcleanHyperbolicSigma
                                  * CellP[i].divB * CellP[i].Density * All.cf_a3inv;
            } else {
                CellP[i].DtPhi = 0; CellP[i].divB = 0; CellP[i].DtB = {};
            }
            CellP[i].divB = 0.0;
#endif
        } else {
            CellP[i].DtB = {};
#ifdef DIVBCLEANING_DEDNER
            CellP[i].divB = 0; CellP[i].DtPhi = 0;
#endif
        }
#endif

#ifdef SPHAV_CD10_VISCOSITY_SWITCH
        {
            CellP[i].alpha_limiter /= CellP[i].Density;
            double NV_dt = get_particle_timestep_in_physical(i, P);
            double NV_dummy = fabs(1.0 * pow(1.0 - CellP[i].alpha_limiter, 4.0) * CellP[i].NV_DivVel);
            double NV_denominator = NV_dummy * NV_dummy + CellP[i].NV_trSSt; /* zero where the gas has no velocity gradient */
            double NV_limiter = (NV_denominator > 0) ? NV_dummy * NV_dummy / NV_denominator : 0;
            double NV_A = DMAX(-CellP[i].NV_dt_DivVel, 0.0);
            double divVel_physical = CellP[i].NV_DivVel;
            if(All.ComovingIntegrationOn) { divVel_physical += 3 * All.cf_hubble_a; }
            if(divVel_physical >= 0.0) { NV_A = 0.0; }
            double h_eff = P[i].Get_Particle_Size() * All.cf_atime / 0.5;
            double cs_nv = CellP[i].effective_soundspeed();
            double alphaloc = All.ViscosityAMax * h_eff * h_eff * NV_A / (0.36 * cs_nv * cs_nv + h_eff * h_eff * NV_A);
            if(CellP[i].alpha < alphaloc) { CellP[i].alpha = alphaloc; }
            else if(CellP[i].alpha > alphaloc) {
                CellP[i].alpha = alphaloc + (CellP[i].alpha - alphaloc)
                                  * exp(-NV_dt * (0.5 * fabs(CellP[i].MaxSignalVel)) / (0.5 * h_eff) * 0.05);
            }
            if(CellP[i].alpha < All.ViscosityAMin) { CellP[i].alpha = All.ViscosityAMin; }
            CellP[i].alpha_limiter = DMAX(NV_limiter, All.ViscosityAMin / CellP[i].alpha);
        }
#else
        {
            double divVel = All.cf_a2inv * fabs(CellP[i].Gradients.Velocity.trace());
            if(All.ComovingIntegrationOn) { divVel += 3 * All.cf_hubble_a; }
            Vec3<double> CurlVel = CellP[i].Gradients.Velocity.curl();
            double MagCurl = All.cf_a2inv * CurlVel.norm();
            double fac_mu = 1 / All.cf_atime;
            CellP[i].alpha_limiter = divVel / (divVel + MagCurl
                                       + 0.0001 * CellP[i].effective_soundspeed()
                                                 / (P[i].Get_Particle_Size()) / fac_mu);
        }
#endif
#endif

        calculate_and_assign_conduction_and_viscosity_coefficients(i, P, CellP);
        calculate_and_assign_nonideal_mhd_coefficients(i, P, CellP);

#if defined(RADTRANSFER) && defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION)
        if(CellP[i].Interpolated_Opacity[0] < 1.e-3 * All.Dust_to_Gas_Mass_Ratio * 0.75
                 * All.Grain_Q_at_MaxGrainSize
                 / ((All.Grain_Internal_Density / UNIT_DENSITY_IN_CGS)
                    * (All.Grain_Size_Max / UNIT_LENGTH_IN_CGS))) {
            double gmax = -1;
            if(P[i].GravAccel[GRAV_DIRECTION_RDI] < gmax) {
                P[i].GravAccel[GRAV_DIRECTION_RDI] = gmax;
            }
        }
#endif

#ifdef SOLID_OWN_VELOCITY_GRADIENT
        /* a solid beside gas deforms with its own material, not with the gas flowing past it: its stress rate and the velocity
           divergence that evolves its volume use the velocity gradient of its solid neighbours (the hydro gradient, for its
           reconstruction, and the kernel divergence, for its kernel radius, keep every neighbour) */
        CellP[i].SolidBesideGas = (solid_material_is_elastic(CellP[i].CompositionType) && passer_base[i].GasNeighbours > 0);
        if(CellP[i].SolidBesideGas) {
            double velocity_gradient[3][3], divergence = 0;
            solid_neighbour_velocity_gradient(passer_base[i], velocity_gradient);
            for(k = 0; k < NUMDIMS; k++) { divergence += velocity_gradient[k][k]; }
            CellP[i].SolidVelocityDivergence = divergence;
#ifdef EOS_ELASTIC
            elastic_stress_rate(i, velocity_gradient);
#endif
        }
#ifdef EOS_ELASTIC
        else {elastic_body_update_driftkick(i, 1., 2);}
#endif
#elif defined(EOS_ELASTIC)
        elastic_body_update_driftkick(i, 1., 2);
#endif

        /* Slope limiter block */
        const struct gradient_slope_limiter_settings limiter = gradient_slope_limiter_settings_for(i, passer_base[i].MaxDistance);
        {
            const double stol = limiter.stol, h_lim = limiter.h_lim, d_max = limiter.d_max, a_limiter = limiter.a_limiter;
            (void)stol; (void)h_lim; (void)d_max; (void)a_limiter;

#if (SINGLE_STAR_SINK_FORMATION & 4)
            CellP[i].Density_Relative_Maximum_in_Kernel = passer_base[i].Maxima.Density;
#endif
#ifdef GENERAL_RELATIVITY
            local_slopelimiter(CellP[i].Gradients.RestMassDensity, passer_base[i].Maxima.RestMassDensity, passer_base[i].Minima.RestMassDensity,
                               a_limiter, h_lim, 0., 1, d_max, gr_get_primitive_density(CellP[i].Density, CellP[i].VelPred, &(CellP[i].gr), CellP[i].gr.limiter));
#endif
#ifdef TURB_DIFF_DYNAMIC
            for(k1 = 0; k1 < 3; k1++) {
                local_slopelimiter(passer_base[i].GradVelocity_bar[k1],
                                   passer_base[i].Maxima.Velocity_bar[k1],
                                   passer_base[i].Minima.Velocity_bar[k1],
                                   a_limiter, h_lim, stol, 0, 0, 0);
            }
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
            local_slopelimiter(CellP[i].Gradients.ElectronNumberDensity,
                               passer_base[i].Maxima.ElectronNumberDensity, passer_base[i].Minima.ElectronNumberDensity,
                               a_limiter, h_lim, stol, 1, d_max, CellP[i].n_e());
            local_slopelimiter(CellP[i].Gradients.ElectronTemperature,
                               passer_base[i].Maxima.ElectronTemperature, passer_base[i].Minima.ElectronTemperature,
                               a_limiter, h_lim, stol, 1, d_max, CellP[i].T_e());
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
            for(k1 = 0; k1 < 3; k1++) {
                local_slopelimiter(CellP[i].Gradients.E_battery_T2[k1],
                                   passer_base[i].Maxima.E_battery_T2[k1], passer_base[i].Minima.E_battery_T2[k1],
                                   a_limiter, h_lim, stol, 0, 0, 0);
            }
#endif
            double u_pred_lim = 0.0, cs_lim_i = 0.0, divB_lim = 0.0;
            Vec3<MyDouble> BPred_lim{};
            MyFloat dummy_z[1] = {0};
            const MyFloat *metals_arg = dummy_z;
#ifdef DOGRAD_INTERNAL_ENERGY
            u_pred_lim = CellP[i].InternalEnergyPred;
#endif
#ifdef DOGRAD_SOUNDSPEED
            cs_lim_i = CellP[i].effective_soundspeed();
#endif
#if defined(MAGNETIC) && !defined(MHD_CONSTRAINED_GRADIENT)
            BPred_lim = CellP[i].BPred;
            divB_lim  = CellP[i].divB;
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
            metals_arg = P[i].Metallicity;
#endif
            gradient_apply_core_slopelimiters_impl(
                CellP[i].Gradients, passer_base[i], limiter,
                P[i].Mass, CellP[i].Density, CellP[i].Pressure, u_pred_lim, cs_lim_i,
                P[i].KernelRadius, divB_lim, BPred_lim, metals_arg);
        }

#ifdef TURB_DIFFUSION
#ifdef TURB_DIFF_DYNAMIC
        for(int k1_ = 0; k1_ < 3; k1_++) for(int k2_ = 0; k2_ < 3; k2_++) {
            CellP[i].VelShear_bar[k1_][k2_] = 0.5 * (passer_base[i].GradVelocity_bar[k1_][k2_]
                                                  + passer_base[i].GradVelocity_bar[k2_][k1_]);
        }
#endif
        calculate_and_assign_turbulent_diffusion_coefficients(i, P, CellP);
#endif

        gradient_transport_finalize(i, passer_base[i], limiter);

#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION==6) && !(defined(HYDRO_EXACT_FACE_CLOSURE) && (NUMDIMS == 1))
        if(All.Time > 0) {
            double cs_invelunits = CellP[i].effective_soundspeed() * All.cf_atime;
            double L_i_code = P[i].Get_Particle_Size();
            Vec3<double> dvel = L_i_code * L_i_code * passer_base[i].GlassAcc;
            double velnorm = dvel.norm();
            double dtx = get_particle_timestep_in_physical(i, P);
            if(velnorm > 0 && dtx > 0) {
                double v00 = 0.5 * DMIN(cs_invelunits * (0.5 * velnorm),
                                       All.CourantFac * (L_i_code / dtx) / All.cf_a2inv);
                CellP[i].ParticleVel += v00 * (dvel / velnorm);
            }
        }
#endif

#if defined(KERNEL_CRK_FACES)
        {
            double m0, dm0[3], m1[3], dm1[3][3], m2[3][3], m2i[3][3], dm2[3][3][3], Cnum_m2;
            m0 = passer_base[i].m0;
            for(k = 0; k < 3; k++) {
                dm0[k] = passer_base[i].dm0[k];
                m1[k]  = passer_base[i].m1[k];
                for(int k_x = 0; k_x < 3; k_x++) {
                    dm1[k][k_x] = passer_base[i].dm1[k][k_x];
                    int k_tmp = 0;
                    if((k == 0) && (k_x == 0)) { k_tmp = 0; }
                    if((k == 1) && (k_x == 1)) { k_tmp = 1; }
                    if((k == 2) && (k_x == 2)) { k_tmp = 2; }
                    if((k == 0) && (k_x == 1)) { k_tmp = 3; }
                    if((k == 1) && (k_x == 0)) { k_tmp = 3; }
                    if((k == 0) && (k_x == 2)) { k_tmp = 4; }
                    if((k == 2) && (k_x == 0)) { k_tmp = 4; }
                    if((k == 1) && (k_x == 2)) { k_tmp = 5; }
                    if((k == 2) && (k_x == 1)) { k_tmp = 5; }
                    m2[k][k_x] = passer_base[i].m2[k_tmp]; m2i[k][k_x] = 0;
                    for(int k_y = 0; k_y < 3; k_y++) { dm2[k][k_x][k_y] = passer_base[i].dm2[k_tmp][k_y]; }
                }
            }
            for(k = 0; k < 3; k++) { dm1[k][k] += m0; }
            for(k = 0; k < 3; k++) for(int k_x = 0; k_x < 3; k_x++) {
                dm2[k][k_x][k_x] += m1[k]; dm2[k_x][k][k_x] += m1[k];
            }
            Cnum_m2 = matrix_invert_ndims(m2, m2i);
            (void)Cnum_m2;
            double A = 0, B[3] = {0}, Bdotm1 = 0, dB[3][3] = {{0}}, dA[3] = {0};
            for(k = 0; k < 3; k++) {
                for(int k_x = 0; k_x < 3; k_x++) { B[k] += -m2i[k][k_x] * m1[k_x]; }
                Bdotm1 += B[k] * m1[k];
            }
            A = 1. / (m0 + Bdotm1);

            double minus_m2i_dm1_dotm1[3] = {0}, contracted_twotensor[3][3] = {{0}};
            double contracted_twotensor_x[3][3] = {{0}}, contracted_twotensor_dotm1[3] = {0};
            for(int k_gamma = 0; k_gamma < 3; k_gamma++) {
                for(int k_alpha = 0; k_alpha < 3; k_alpha++) {
                    contracted_twotensor_x[k_alpha][k_gamma] = 0;
                    for(int k_beta = 0; k_beta < 3; k_beta++) {
                        contracted_twotensor[k_beta][k_gamma] = 0;
                        for(int k_delta = 0; k_delta < 3; k_delta++) {
                            contracted_twotensor[k_beta][k_gamma] += dm2[k_beta][k_delta][k_gamma] * B[k_delta];
                        }
                        contracted_twotensor_x[k_alpha][k_gamma] += dm2[k_alpha][k_beta][k_gamma] * B[k_beta];
                        dB[k_alpha][k_gamma] += -m2i[k_alpha][k_beta]
                            * (dm1[k_beta][k_gamma] + contracted_twotensor[k_beta][k_gamma]);
                    }
                    minus_m2i_dm1_dotm1[k_gamma] += 2. * B[k_alpha] * dm1[k_alpha][k_gamma];
                    contracted_twotensor_dotm1[k_gamma] += B[k_alpha] * contracted_twotensor_x[k_alpha][k_gamma];
                }
                dA[k_gamma] = -A * A * (dm0[k_gamma] + minus_m2i_dm1_dotm1[k_gamma]
                                + contracted_twotensor_dotm1[k_gamma]);
            }

            double vector_corr[3] = {0}, tensor_corr[3][3] = {{0}};
            for(k = 0; k < 3; k++) {
                vector_corr[k] = dA[k] + A * B[k];
                for(int k_x = 0; k_x < 3; k_x++) {
                    tensor_corr[k][k_x] = B[k] * dA[k_x] + A * dB[k][k_x];
                }
            }
            CellP[i].Tensor_CRK_Face_Corrections[0] = A;
            for(k = 0; k < 3; k++) { CellP[i].Tensor_CRK_Face_Corrections[1 + k] = B[k]; }
            for(k = 0; k < 3; k++) { CellP[i].Tensor_CRK_Face_Corrections[1 + 3 + k] = vector_corr[k]; }
            for(k = 0; k < 3; k++) for(int k_x = 0; k_x < 3; k_x++) {
                CellP[i].Tensor_CRK_Face_Corrections[1 + 3 + 3 + 3 * k + k_x] = tensor_corr[k][k_x];
            }
        }
#endif
    } /* end finalization for-each-active */
    } /* end if !nothing_to_do */

    /* (7) NO ghost refresh here: hydro_force runs the corridor refresh at
     * its own top instead. Refreshing here would be both insufficient (owner
     * values still change between here and hydro_force: MG gradient
     * correction, dynamic-diffusion calc, and any intervening loop whose own
     * runner import+cleanup tears the corridor pool down) and redundant with
     * the hydro_force-top refresh that must happen anyway. Mode B has no
     * ghosts to refresh. */
    double t1 = my_second(); cpu_chain_sync(t1);

    (void)t0; (void)t1;
}

gpu_ngb_prepared_build_t gpu_ngb_prepared_sym_builder(void)
{
#if GIZMO_GRADIENTS_GPU_PIPELINE && GIZMO_GRAD_SMALL_FUSED_SUPPORTED \
    && defined(MHD_CONSTRAINED_GRADIENT) \
    && !defined(HYDRO_VOLUME_CORRECTIONS) && !defined(TURB_DIFF_DYNAMIC)
    return (NUMBER_OF_GRADIENT_ITERATIONS > 1) ? &hydro_gradient_prepared_sym_builder : nullptr;
#else
    return nullptr;
#endif
}
