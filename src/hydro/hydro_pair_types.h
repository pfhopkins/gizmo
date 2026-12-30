/* hydro_pair_types.h -- shared helpers for per-pair hydro physics sub-modules.
 *
 * Provides:
 *   - HLL_DIFFUSION_COMPROMISE_FACTOR / HLL_DIFFUSION_OVERSHOOT_FACTOR macros
 *   - hll_correction_fn(): pure function replacing the old HLL_correction macro
 *
 * These were previously defined inline inside hydro_functions.h / hydro_evaluate.h
 * (and relied on captured locals), which blocked the per-module physics fragments
 * from being extracted into standalone KOKKOS_INLINE_FUNCTIONs. Centralising them
 * here lets conduction/viscosity/CR-diffusion/RT-explicit/turb-diffusion functions
 * take all their inputs as explicit arguments.
 *
 * Requires allvars.h / kernel.h / hydro_structs.h already included.
 */

#ifndef HYDRO_PAIR_TYPES_H
#define HYDRO_PAIR_TYPES_H

#include <type_traits>
#ifdef __cplusplus
#include "../system/gpu_particles_arena.h"
#endif

/* Canonical default for RT_ENHANCED_NUMERICAL_DIFFUSION (previously defaulted
 * in rt_diffusion_explicit_functions.h) so transport sub-step predicates
 * cannot disagree across translation units. */
#ifndef RT_ENHANCED_NUMERICAL_DIFFUSION
#define RT_ENHANCED_NUMERICAL_DIFFUSION
#endif

/* What one call of the hydro pair function (hydro_accumulate_neighbor) computes:
   the full hydro pass, or the first / a later transport sub-step (TRANSPORT_SUBCYCLE). */
#define HYDRO_PAIR_HYDRO_PASS         0
#define HYDRO_PAIR_SUBSTEP_FIRST      1
#define HYDRO_PAIR_SUBSTEP_LATER      2
#define HYDRO_PAIR_SUBSTEP_WAKEUP_ONLY 3
/* Later sub-steps may skip the reconstruction and Riemann solve only where nothing they
   feed into the transport fluxes changes between sub-steps: not with MFV (each sub-step's
   mass flux carries cosmic rays across the face), not with cooling inside the sub-steps
   (it changes the pressure and sound speed), not in GR. Elsewhere every sub-step is a
   first sub-step. With MFM+GALSF the solve sets the pair signal speed, which the first
   sub-step then keeps for the later ones. */
#if defined(HYDRO_MESHLESS_FINITE_MASS) && !defined(GENERAL_RELATIVITY) && !(defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING))
#define HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN
#endif

#if defined(TRANSPORT_SUBCYCLE) && (defined(RADTRANSFER) || defined(COSMIC_RAY_FLUID)) \
    && !defined(CBE_INTEGRATOR_ON_GAS_MESH) && !defined(CBE_INTEGRATOR_RAD_OWN_MESH) \
    && !defined(CHIMES) && !defined(COOL_GRACKLE)
#define TRANSPORT_SUBSTEP_KICK_INPLACE_GPU 1
#endif

/* Later transport sub-steps can replay cached pair geometry (written on sub-step 0)
 * when every enabled transport consumer reads only those cached pair scalars plus
 * current per-cell transport fields (no kernel.dp or rinv). */
#if defined(TRANSPORT_SUBCYCLE) && defined(HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN) && \
    !defined(CBE_INTEGRATOR_RADIATION) && \
    !(defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 1)) && \
    !defined(RT_EVOLVE_INTENSITIES) && \
    (!defined(RT_SOLVER_EXPLICIT) || (defined(RT_EVOLVE_ENERGY) && defined(RT_EVOLVE_FLUX) && !defined(RT_M1_SECONDORDER) && defined(RT_ENHANCED_NUMERICAL_DIFFUSION)))
#define HYDRO_PAIR_SUBSTEP_CACHED_GEOM
#endif

/* Compact POD caching frozen pair geometry from transport sub-step 0
 * for the prefix of CSR pairs that execute on later sub-steps (s > 0).
 * Without COSMIC_RAY_FLUID, r and vsig are never read by the cached RT evaluator,
 * so the struct shrinks from 64 B -> 48 B (25% less HBM footprint & pair bandwidth).
 * Under CRFLUID_EVOLVE_SCATTERINGWAVES, vsig/r are unused and replaced by A_dot_bhat
 * + capped Alfven speeds (72 B). */
#if !defined(COSMIC_RAY_FLUID)
#define HYDRO_PAIR_SUBSTEP_GEOM_RT_ONLY 1
#endif
struct transport_substep_pair_geom {
    double Face_Area_Vec[3];
    double Face_Area_Norm;   /* 0.0 sentinel: pair skipped or zero face */
    double half_dfvel;       /* 0.5 * fabs(face_vel_i - face_vel_j) */
#if defined(CRFLUID_EVOLVE_SCATTERINGWAVES)
    double A_dot_bhat;       /* Face_Area_Vec . bhat from sub-step 0 */
    double alfven_i;         /* sqrt(kernel.alfven2_i) (capped) from sub-step 0 */
    double alfven_j;         /* sqrt(kernel.alfven2_j) (capped) from sub-step 0 */
#elif !defined(HYDRO_PAIR_SUBSTEP_GEOM_RT_ONLY)
    double vsig;             /* kernel.vsig from sub-step 0 Riemann solve */
    double r;                /* kernel.r */
#endif
    double Particle_Size_j;  /* cell size of neighbor j */
};
#ifdef HYDRO_PAIR_SUBSTEP_GEOM_RT_ONLY
static_assert(sizeof(struct transport_substep_pair_geom) == 48,
              "RT-only transport_substep_pair_geom must be 48 bytes");
#elif defined(CRFLUID_EVOLVE_SCATTERINGWAVES)
static_assert(sizeof(struct transport_substep_pair_geom) == 72,
              "Scattering-wave transport_substep_pair_geom must be 72 bytes");
#else
static_assert(sizeof(struct transport_substep_pair_geom) == 64,
              "transport_substep_pair_geom must be 64 bytes");
#endif
static_assert(std::is_trivially_copyable<struct transport_substep_pair_geom>::value,
              "transport_substep_pair_geom must be trivially copyable");
static_assert(std::is_standard_layout<struct transport_substep_pair_geom>::value,
              "transport_substep_pair_geom must be standard layout");

/* The radiation gradients a slope limiter acts on (FLD/OTVET energy, second-order M1);
 * the cosmic-ray pressure gradient and first-order M1 energy gradient are not limited.
 * Canonical definition here so gradient_functions.h, gradients_loop.{h,cc}, density_gpu.cc,
 * and transport_subcycle.cc all agree. */
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && (!defined(RT_EVOLVE_FLUX) || defined(RT_M1_SECONDORDER))
#define GRADIENT_TRANSPORT_FIELDS_SLOPE_LIMITED
#endif

/* Direct fused Kokkos kernel + cached 24-byte pair weight vector for the
 * transported-fields-only gradient refresh when neither slope-limiter extrema
 * nor in-loop Eddington-tensor differencing is active (covers MFM/MFV CR and
 * first-order M1 RT builds). */
#if defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && \
    !defined(GRADIENT_TRANSPORT_FIELDS_SLOPE_LIMITED) && \
    !defined(RT_COMPGRAD_ET_IN_NGB_LOOP)
#define TRANSPORT_GRADIENTS_DIRECT_FASTPATH
#endif

/* Fuse rt_update_kappas_for_cell() directly into transport_gradients_evaluate_gpu()
 * whenever every opacity branch is device-callable (eliminates a full-array host C2C
 * sweep on every RADTRANSFER transport sub-step). */
#if defined(TRANSPORT_GRADIENTS_DIRECT_FASTPATH) && defined(RADTRANSFER) && \
    !defined(RT_OPACITY_FROM_EXPLICIT_GRAINS) && !defined(COOL_GRACKLE) && !defined(CHIMES) && \
    !(defined(RT_INFRARED) && defined(COOLING) && !defined(RT_CHEM_PHOTOION))
#define TRANSPORT_GRADIENTS_FUSE_RT_KAPPAS_GPU 1
#endif

/* Frozen 24-byte pair gradient weight vector (-wk_for_grad * dp) cached on
 * sub-step 0 for the prefix of CSR pairs active on later sub-steps (s > 0).
 * Zero vector {0,0,0} is the sentinel for skipped / out-of-kernel (r >= h_i) pairs. */
struct transport_grad_pair_weight {
    double w[3];
};
static_assert(sizeof(struct transport_grad_pair_weight) == 24,
              "transport_grad_pair_weight must be 24 bytes");
static_assert(std::is_trivially_copyable<struct transport_grad_pair_weight>::value,
              "transport_grad_pair_weight must be trivially copyable");
static_assert(std::is_standard_layout<struct transport_grad_pair_weight>::value,
              "transport_grad_pair_weight must be standard layout");

/* Per-active row invariants precomputed once per active particle rather than
 * recomputed for every neighbor j in hydro_accumulate_neighbor. */
struct hydro_row_precomp {
    double V_i;
    double Particle_Size_i;
    double hinv_i;
    double hinv3_i;
    double hinv4_i;
#if defined(RT_SOLVER_EXPLICIT) && (N_RT_FREQ_BINS > 0) && (!defined(RT_EVOLVE_FLUX) || defined(RT_EVOLVE_INTENSITIES) || !defined(RT_ENHANCED_NUMERICAL_DIFFUSION))
    double tau_c_i[N_RT_FREQ_BINS];
#endif
#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM)
    double cr_inv_gamma_m1[N_CR_PARTICLE_BINS];
#endif
};

/* Geometry-only row precomputation for SkipCrFlux == true (omits CR/RT bin arrays). */
struct hydro_row_precomp_geom {
    double V_i;
    double Particle_Size_i;
    double hinv_i;
    double hinv3_i;
    double hinv4_i;
};

/* Stack-only pair reciprocals precomputed once per neighbor pair on the cached
 * transport sub-step path so CR and RT pair kernels share them without
 * repeating FP64 divisions. */
struct transport_pair_reciprocals {
    double V_i_phys;
    double V_j_phys;
    double inv_V_i_phys;
    double inv_V_j_phys;
    double inv_dt;
    double L_min;
    double inv_L_min;
    double inv_atime;
#ifdef COSMIC_RAY_FLUID
    double cr_inv_vol_j_phys;
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    double A_dot_bhat;
    double alfven_i;
    double alfven_j;
#endif
#endif
};

/* With per-cell transport sub-step levels the rows of the sub-steps' shared list are sorted by how often each cell
   updates: the rows from row_end[c-1] (0 for c = 0) up to row_end[c] update once every 2^c sub-steps, each update
   covering min(2^c, sub_steps_left) sub-steps of the cell's own step. n_classes = 0: every row updates on every sub-step. */
#define TRANSPORT_LEVEL_MAX_CLASSES 31
struct transport_level_rows {int n_classes; int sub_steps_left; int row_end[TRANSPORT_LEVEL_MAX_CLASSES];};
KOKKOS_INLINE_FUNCTION int transport_level_span_of_row(const struct transport_level_rows &rows, int aa)
{
    if(rows.n_classes <= 0) {return 1;}
    int c = 0; while(c < rows.n_classes - 1 && aa >= rows.row_end[c]) {c++;}
    const int stride = 1 << c;
    return (stride < rows.sub_steps_left) ? stride : rows.sub_steps_left;
}

#ifndef HLL_DIFFUSION_COMPROMISE_FACTOR
#ifdef MAGNETIC
#define HLL_DIFFUSION_COMPROMISE_FACTOR 1.1
#else
#define HLL_DIFFUSION_COMPROMISE_FACTOR 1.5
#endif
#endif

#ifndef HLL_DIFFUSION_OVERSHOOT_FACTOR
#if !defined(MAGNETIC) || defined(GALSF) || defined(COOLING) || defined(SINK_PARTICLES)
#define HLL_DIFFUSION_OVERSHOOT_FACTOR  0.005
#else
#define HLL_DIFFUSION_OVERSHOOT_FACTOR  1.0
#endif
#endif

KOKKOS_INLINE_FUNCTION
double hll_correction_fn(double ui, double uj, double wt, double kappa,
                         double v_hll, double Face_Area_Norm, double r, double cf_atime)
{
    double k_hll = v_hll * wt * r * cf_atime / fabs(kappa);
    k_hll = (0.2 + k_hll) / (0.2 + k_hll + k_hll * k_hll);
    return -1.0 * k_hll * Face_Area_Norm * v_hll * (ui - uj);
}

/* ownership of a pair exchange (METALS_EXACT_PAIRWISE_EXCHANGE): the endpoint in the lower time bin (always active when the other is)
   applies it to both cells; in equal bins each side applies half; otherwise the other side does it */
#define PAIR_EXCHANGE_I_OWNS(bin_i, bin_j) ((bin_i) < (bin_j))
#define PAIR_EXCHANGE_SPLIT(bin_i, bin_j)  ((bin_i) == (bin_j))

#ifdef HYDRO_PAIR_SUBSTEP_CACHED_GEOM
struct transport_substep_out {
#if defined(RT_SOLVER_EXPLICIT)
#if defined(RT_EVOLVE_ENERGY)
    MyFloat Dt_Rad_E_gamma[N_RT_FREQ_BINS];
#endif
#if defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    Vec3<MyFloat> Dt_Rad_Flux[N_RT_FREQ_BINS];
#endif
#if defined(RT_INFRARED)
    MyFloat Dt_Rad_E_gamma_T_weighted_IR;
#endif
#endif
#ifdef COSMIC_RAY_FLUID
    MyDouble DtCosmicRayEnergy[N_CR_PARTICLE_BINS];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    MyDouble DtCosmicRayAlfvenEnergy[N_CR_PARTICLE_BINS][2];
#endif
#if defined(CRFLUID_EVOLVE_SPECTRUM)
    MyDouble DtCosmicRay_Number_in_Bin[N_CR_PARTICLE_BINS];
#endif
#endif
#if !defined(RT_SOLVER_EXPLICIT) && !defined(COSMIC_RAY_FLUID)
    int _unused_pad;
#endif
};

#if defined(TRANSPORT_SUBCYCLE) && defined(RT_SOLVER_EXPLICIT) && !defined(COSMIC_RAY_FLUID) && !defined(CBE_INTEGRATOR_RADIATION)
#define TRANSPORT_SUBSTEP_COMPACT_HBM
/* Compact device-resident cell snapshot (~312 B/cell vs ~3,336 B/cell for P+CellP)
 * holding every per-cell field read by hydro_substep_cached_kernel on later sub-steps.
 * Reuses rt_diffusion_explicit_compute_pair_impl verbatim via template parameters,
 * eliminating per-substep XNACK host<->GPU paging of full CellP on discrete GPUs. */
struct transport_substep_cell_compact {
    MyDouble Mass;
    MyDouble Density;
    double V_code;
    double inv_V_code;
    double dt_phys;
    Vec3<MyDouble> VelPred;
#ifdef SHEARING_BOX
    Vec3<MyDouble> Pos;
#endif
#ifdef SINK_WIND_SPAWN
    MyIDType ID;
    MyDouble ConditionNumber; /* already sign-flipped when FlagForConstrainedGradients == 0 */
#endif
    MyDouble Rad_E_gamma_Pred[N_RT_FREQ_BINS];
    Vec3<MyDouble> Rad_Flux_Pred[N_RT_FREQ_BINS];
    MyDouble Rad_Kappa[N_RT_FREQ_BINS];
#ifdef RT_FLUXLIMITER
    MyFloat Rad_Flux_Limiter[N_RT_FREQ_BINS];
#endif
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    SymmetricTensor2<MyDouble> ET[N_RT_FREQ_BINS];
#endif
#ifdef RT_INFRARED
    MyDouble Radiation_Temperature;
#endif
    KOKKOS_INLINE_FUNCTION double flux_limiter(int k_freq) const {
#ifdef RT_FLUXLIMITER
        return Rad_Flux_Limiter[k_freq];
#else
        (void)k_freq;
        return 1.0;
#endif
    }
};

#if !defined(KERNEL_CRK_FACES) && !defined(EOS_ELASTIC) && !defined(HYDRO_REGULAR_GRID)
#define TRANSPORT_SUBSTEP_FIRST_COMPACT_HBM
/* Substep-0-only geometry companion (~96 B/cell): active only for sub-step 0 and
 * retained in the idle device HBM pool across non-decomp steps up to the 1024 MiB
 * combined pool cap (freed on domain decomposition, full gravity tree builds,
 * transport-acquire trim, or teardown). Supplies the exact inputs needed by
 * compute_finitevol_faces() and inactive-neighbor wakeup detection without
 * reading full 3.4 KB CellP over XNACK or bloating transport_substep_cell_compact. */
struct transport_substep_cell_geom {
    Vec3<MyDouble> Pos;
    MyDouble KernelRadius;
    SymmetricTensor2<MyDouble> NV_T;
    MyDouble ConditionNumber;
#ifdef GALSF_SUBGRID_WINDS
    MyFloat DelayTime;
#endif
#ifdef HYDRO_MULTIFLUID
    unsigned char FluidType;
#endif
    signed char TimeBin;
};

#if !defined(TRANSPORT_SUBCYCLE_COOLING) && \
    !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && \
    !defined(GENERAL_RELATIVITY) && \
    !defined(HYDRO_MESHLESS_FINITE_VOLUME) && \
    !defined(HYDRO_SPH) && \
    !defined(EOS_ANEOS) && \
    !defined(EOS_TILLOTSON) && \
    !defined(EOS_HELMHOLTZ) && \
    !defined(MHD_MODIFIED_GRADIENT) && \
    !defined(KERNEL_CRK_FACES) && \
    !defined(COSMIC_RAY_FLUID) && \
    !defined(CBE_INTEGRATOR_RADIATION) && \
    !defined(SHEARING_BOX) && \
    !defined(TURB_DIFF_DYNAMIC)
#define TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE 1

/* SSOT POD payloads & KOKKOS_INLINE_FUNCTION pack/unpack for two-tier compact ghost restore
 * (shared verbatim between host transport_subcycle.cc and GPU-direct density_gpu.cc). */
struct transport_restore_tier1_payload {
    decltype(particle_data::Pos) Pos;
    decltype(particle_data::Mass) Mass;
    decltype(particle_data::KernelRadius) KernelRadius;
    decltype(particle_data::dt_step) dt_step;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    decltype(particle_data::TimestepDilationFactor) TimestepDilationFactor;
#endif
#ifdef SINK_WIND_SPAWN
    decltype(particle_data::ID) ID;
#endif
    decltype(gas_cell_data::Density) Density;
    decltype(gas_cell_data::VelPred) VelPred;
    decltype(gas_cell_data::NV_T) NV_T;
    decltype(gas_cell_data::ConditionNumber) ConditionNumber;
#ifdef MHD_NON_IDEAL
    decltype(gas_cell_data::Eta_MHD_OhmicResistivity_Coeff) Eta_MHD_OhmicResistivity_Coeff;
    decltype(gas_cell_data::Eta_MHD_HallEffect_Coeff) Eta_MHD_HallEffect_Coeff;
    decltype(gas_cell_data::Eta_MHD_AmbiPolarDiffusion_Coeff) Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    decltype(gas_cell_data::NonIdealMHDFluxPred) NonIdealMHDFluxPred;
#endif
    decltype(gas_cell_data::Rad_E_gamma_Pred) Rad_E_gamma_Pred;
    decltype(gas_cell_data::Rad_Flux_Pred) Rad_Flux_Pred;
    decltype(gas_cell_data::Rad_Kappa) Rad_Kappa;
#ifdef RT_FLUXLIMITER
    decltype(gas_cell_data::Rad_Flux_Limiter) Rad_Flux_Limiter;
#endif
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    decltype(gas_cell_data::ET) ET;
#endif
#ifdef RT_INFRARED
    decltype(gas_cell_data::Radiation_Temperature) Radiation_Temperature;
#endif
#ifdef GALSF_SUBGRID_WINDS
    decltype(gas_cell_data::DelayTime) DelayTime;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    decltype(gas_cell_data::Transport_Dt_Subcycle) Transport_Dt_Subcycle;
#endif
    decltype(particle_data::Type) Type;
#ifdef MHD_CONSTRAINED_GRADIENT
    decltype(gas_cell_data::FlagForConstrainedGradients) FlagForConstrainedGradients;
#endif
    decltype(particle_data::TimeBin) TimeBin;
#ifdef HYDRO_MULTIFLUID
    decltype(particle_data::FluidType) FluidType;
#endif
};

static KOKKOS_INLINE_FUNCTION void transport_restore_tier1_pack_one(
    const struct particle_data *P_arr, const struct gas_cell_data *C_arr,
    int n_gas, int index, struct transport_restore_tier1_payload &dst)
{
    memset(&dst, 0, sizeof(dst));
    const struct particle_data &p = P_arr[index];
    dst.Type         = p.Type;
    dst.Mass         = p.Mass;
    dst.TimeBin      = p.TimeBin;
    dst.Pos          = p.Pos;
    dst.KernelRadius = p.KernelRadius;
    dst.dt_step      = p.dt_step;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    dst.TimestepDilationFactor = p.TimestepDilationFactor;
#endif
#ifdef SINK_WIND_SPAWN
    dst.ID = p.ID;
#endif
#ifdef HYDRO_MULTIFLUID
    dst.FluidType = p.FluidType;
#endif
    if(p.Type != 0 || index >= n_gas) {return;}
    const struct gas_cell_data &c = C_arr[index];
    dst.Density         = c.Density;
    dst.VelPred         = c.VelPred;
    dst.NV_T            = c.NV_T;
    dst.ConditionNumber = c.ConditionNumber;
#ifdef MHD_NON_IDEAL
    dst.Eta_MHD_OhmicResistivity_Coeff = c.Eta_MHD_OhmicResistivity_Coeff;
    dst.Eta_MHD_HallEffect_Coeff = c.Eta_MHD_HallEffect_Coeff;
    dst.Eta_MHD_AmbiPolarDiffusion_Coeff = c.Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    dst.NonIdealMHDFluxPred = c.NonIdealMHDFluxPred;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    dst.FlagForConstrainedGradients = c.FlagForConstrainedGradients;
#endif
#ifdef GALSF_SUBGRID_WINDS
    dst.DelayTime = c.DelayTime;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    dst.Transport_Dt_Subcycle = c.Transport_Dt_Subcycle;
#endif
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
        dst.Rad_E_gamma_Pred[kf] = c.Rad_E_gamma_Pred[kf];
        dst.Rad_Flux_Pred[kf]    = c.Rad_Flux_Pred[kf];
        dst.Rad_Kappa[kf]        = c.Rad_Kappa[kf];
#ifdef RT_FLUXLIMITER
        dst.Rad_Flux_Limiter[kf] = c.Rad_Flux_Limiter[kf];
#endif
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        dst.ET[kf]               = c.ET[kf];
#endif
    }
#ifdef RT_INFRARED
    dst.Radiation_Temperature = c.Radiation_Temperature;
#endif
}

static KOKKOS_INLINE_FUNCTION void transport_restore_tier1_unpack_one(
    struct particle_data *P_arr, struct gas_cell_data *C_arr,
    integertime ti_current, int index, const struct transport_restore_tier1_payload &src)
{
    struct particle_data &p = P_arr[index];
    p.Type         = src.Type;
    p.Mass         = src.Mass;
    p.TimeBin      = src.TimeBin;
    p.Pos          = src.Pos;
    p.KernelRadius = src.KernelRadius;
    p.dt_step      = src.dt_step;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    p.TimestepDilationFactor = src.TimestepDilationFactor;
#endif
#ifdef SINK_WIND_SPAWN
    p.ID = src.ID;
#endif
#ifdef HYDRO_MULTIFLUID
    p.FluidType = src.FluidType;
#endif
    p.Ti_current = ti_current;
    if(p.Type != 0) {return;}
    struct gas_cell_data &c = C_arr[index];
    c.Density         = src.Density;
    c.VelPred         = src.VelPred;
    c.NV_T            = src.NV_T;
    c.ConditionNumber = src.ConditionNumber;
#ifdef MHD_NON_IDEAL
    c.Eta_MHD_OhmicResistivity_Coeff = src.Eta_MHD_OhmicResistivity_Coeff;
    c.Eta_MHD_HallEffect_Coeff = src.Eta_MHD_HallEffect_Coeff;
    c.Eta_MHD_AmbiPolarDiffusion_Coeff = src.Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    c.NonIdealMHDFluxPred = src.NonIdealMHDFluxPred;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    c.FlagForConstrainedGradients = src.FlagForConstrainedGradients;
#endif
#ifdef GALSF_SUBGRID_WINDS
    c.DelayTime = src.DelayTime;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    c.Transport_Dt_Subcycle = src.Transport_Dt_Subcycle;
#endif
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
        c.Rad_E_gamma_Pred[kf] = src.Rad_E_gamma_Pred[kf];
        c.Rad_Flux_Pred[kf]    = src.Rad_Flux_Pred[kf];
        c.Rad_Kappa[kf]        = src.Rad_Kappa[kf];
#ifdef RT_FLUXLIMITER
        c.Rad_Flux_Limiter[kf] = src.Rad_Flux_Limiter[kf];
#endif
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
        c.ET[kf]               = src.ET[kf];
#endif
    }
#ifdef RT_INFRARED
    c.Radiation_Temperature = src.Radiation_Temperature;
#endif
}

#ifdef __cplusplus
static constexpr particle_arena::FieldMask transport_restore_tier1_write_mask(void)
{
    using namespace particle_arena;
    FieldMask m = fields(FG_GEOM) | fields(FG_TIMEBIN) | fields(FG_HYDRO_PRIM) | fields(FG_RT);
#ifdef MHD_CONSTRAINED_GRADIENT
    m |= fields(FG_GRAD);
#endif
#if defined(HYDRO_MULTIFLUID) || defined(MHD_NON_IDEAL) || defined(MHD_NON_IDEAL_EVOLVED_FLUX) \
    || defined(GALSF_SUBGRID_WINDS) || !defined(RT_EVOLVE_FLUX)
    m |= fields(FG_COLD_ALL);
#endif
    return m;
}
#endif

struct transport_restore_tier2_payload {
    decltype(particle_data::NumNgb) NumNgb;
    decltype(gas_cell_data::Mass) Mass;
    decltype(gas_cell_data::Pressure) Pressure;
    decltype(gas_cell_data::InternalEnergyPred) InternalEnergyPred;
    decltype(gas_cell_data::MaxSignalVel) MaxSignalVel;
    decltype(gas_cell_data::FaceClosureError) FaceClosureError;
    decltype(gas_cell_data::Temperature) Temperature;
    decltype(gas_cell_data::Gamma) Gamma;
    decltype(gas_cell_data::MeanMolecularWeight) MeanMolecularWeight;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    decltype(gas_cell_data::u_anchor) u_anchor;
#endif
#ifdef EOS_GENERAL
    decltype(gas_cell_data::SoundSpeed) SoundSpeed;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    decltype(gas_cell_data::MolecularMassFraction) MolecularMassFraction;
    decltype(gas_cell_data::Ne) Ne;
#endif
    Vec3<MyDouble> Grad_Density;
    Vec3<MyDouble> Grad_Pressure;
    Mat3<MyDouble> Grad_Velocity;
#ifdef DOGRAD_SOUNDSPEED
    Vec3<MyDouble> Grad_SoundSpeed;
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
    Vec3<MyDouble> Grad_InternalEnergy;
#endif
#ifdef MAGNETIC
    decltype(gas_cell_data::BPred) BPred;
    Mat3<MyDouble> Grad_B;
#ifdef DIVBCLEANING_DEDNER
    decltype(gas_cell_data::PhiPred) PhiPred;
    Vec3<MyDouble> Grad_Phi;
#endif
#endif
};

static KOKKOS_INLINE_FUNCTION void transport_restore_tier2_pack_one(
    const struct particle_data *P_arr, const struct gas_cell_data *C_arr,
    int n_gas, int index, struct transport_restore_tier2_payload &dst)
{
    memset(&dst, 0, sizeof(dst));
    if(P_arr[index].Type != 0 || index >= n_gas) {return;}
    const struct particle_data &p = P_arr[index];
    const struct gas_cell_data &c = C_arr[index];
    dst.NumNgb              = p.NumNgb;
    dst.Mass                = c.Mass;
    dst.Pressure            = c.Pressure;
    dst.InternalEnergyPred  = c.InternalEnergyPred;
    dst.MaxSignalVel        = c.MaxSignalVel;
    dst.FaceClosureError    = c.FaceClosureError;
    dst.Temperature         = c.Temperature;
    dst.Gamma               = c.Gamma;
    dst.MeanMolecularWeight = c.MeanMolecularWeight;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    dst.u_anchor = c.u_anchor;
#endif
#ifdef EOS_GENERAL
    dst.SoundSpeed = c.SoundSpeed;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    dst.MolecularMassFraction = c.MolecularMassFraction;
    dst.Ne                    = c.Ne;
#endif
    dst.Grad_Density  = c.Gradients.Density;
    dst.Grad_Pressure = c.Gradients.Pressure;
    dst.Grad_Velocity = c.Gradients.Velocity;
#ifdef DOGRAD_SOUNDSPEED
    dst.Grad_SoundSpeed = c.Gradients.SoundSpeed;
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
    dst.Grad_InternalEnergy = c.Gradients.InternalEnergy;
#endif
#ifdef MAGNETIC
    dst.BPred  = c.BPred;
    dst.Grad_B = c.Gradients.B;
#ifdef DIVBCLEANING_DEDNER
    dst.PhiPred  = c.PhiPred;
    dst.Grad_Phi = c.Gradients.Phi;
#endif
#endif
}

static KOKKOS_INLINE_FUNCTION void transport_restore_tier2_unpack_one(
    struct particle_data *P_arr, struct gas_cell_data *C_arr,
    int index, const struct transport_restore_tier2_payload &src)
{
    if(P_arr[index].Type != 0) {return;}
    struct particle_data &p = P_arr[index];
    struct gas_cell_data &c = C_arr[index];
    p.NumNgb              = src.NumNgb;
    c.Mass                = src.Mass;
    c.Pressure            = src.Pressure;
    c.InternalEnergyPred  = src.InternalEnergyPred;
    c.MaxSignalVel        = src.MaxSignalVel;
    c.FaceClosureError    = src.FaceClosureError;
    c.Temperature         = src.Temperature;
    c.Gamma               = src.Gamma;
    c.MeanMolecularWeight = src.MeanMolecularWeight;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    c.u_anchor = src.u_anchor;
#endif
#ifdef EOS_GENERAL
    c.SoundSpeed = src.SoundSpeed;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    c.MolecularMassFraction = src.MolecularMassFraction;
    c.Ne                    = src.Ne;
#endif
    c.Gradients.Density  = src.Grad_Density;
    c.Gradients.Pressure = src.Grad_Pressure;
    c.Gradients.Velocity = src.Grad_Velocity;
#ifdef DOGRAD_SOUNDSPEED
    c.Gradients.SoundSpeed = src.Grad_SoundSpeed;
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
    c.Gradients.InternalEnergy = src.Grad_InternalEnergy;
#endif
#ifdef MAGNETIC
    c.BPred       = src.BPred;
    c.Gradients.B = src.Grad_B;
#ifdef DIVBCLEANING_DEDNER
    c.PhiPred       = src.PhiPred;
    c.Gradients.Phi = src.Grad_Phi;
#endif
#endif
}
#ifdef __cplusplus
static constexpr particle_arena::FieldMask transport_restore_tier2_write_mask(void)
{
    using namespace particle_arena;
    FieldMask m = fields(FG_GEOM) | fields(FG_HYDRO_PRIM) | fields(FG_HYDRO_ACCUM)
                | fields(FG_GRAD) | fields(FG_THERM_COOL);
#if defined(EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS) || defined(COOL_MOLECFRAC_NONEQM)
    m |= fields(FG_COLD_ALL);
#endif
    return m;
}
#endif

#endif /* TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE */
#endif /* !KERNEL_CRK_FACES && !EOS_ELASTIC && !HYDRO_REGULAR_GRID */

#if defined(RADTRANSFER) && defined(RT_INFRARED) && \
    defined(RT_EVOLVE_FLUX) && defined(RT_COMPGRAD_EDDINGTON_TENSOR) && \
    !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && \
    !defined(RT_OPACITY_FROM_EXPLICIT_GRAINS) && !defined(GALSF_ISMDUSTCHEM_MODEL) && \
    !defined(GALSF_FB_FIRE_RT_LONGRANGE) && !defined(NUCLEAR_NETWORK_NEUTRINOS) && \
    !defined(RT_FREEFREE) && !defined(CHIMES) && \
    !defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION) && \
    !defined(HYDRO_MULTIFLUID_DM) && !defined(COOLING_OPERATOR_SPLIT)
#define TRANSPORT_SUBSTEP_KICK_COMPACT_HBM

struct transport_substep_kick_ghost_export {
    int cell_idx;
    MyFloat Rad_E_gamma_Pred[N_RT_FREQ_BINS];
    Vec3<MyFloat> Rad_Flux_Pred[N_RT_FREQ_BINS];
    MyFloat Rad_Kappa_IR;
    MyFloat Radiation_Temperature;
    MyFloat Dust_Temperature;
};

#if (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)) && \
    defined(RT_EVOLVE_ENERGY) && !defined(RT_EVOLVE_INTENSITIES)
#define TRANSPORT_SUBSTEP_TILED_FLUX
#endif
#if !defined(TRANSPORT_SUBCYCLE_COOLING) && !defined(RT_EVOLVE_INTENSITIES)
#define TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE 1
/* Single-source-of-truth wire layout shared by transport_subcycle.cc, cooling.cc (kick export),
 * and density_gpu.cc (direct GPU ghost unpack). Field order matches transport_substep_ghost_fields. */
static constexpr size_t TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES =
      sizeof(MyFloat) * N_RT_FREQ_BINS
    + sizeof(MyFloat)
    + sizeof(MyFloat)
    + sizeof(Vec3<MyFloat>) * N_RT_FREQ_BINS;

/* Packed POD wire record matching transport_substep_direct_ghost_pack_wire/unpack_wire byte-for-byte
 * for coalesced GPU-direct pack/unpack kernels (no padding because every field has MyFloat alignment). */
struct transport_substep_direct_ghost_wire_rec {
    MyFloat Rad_E_gamma_Pred[N_RT_FREQ_BINS];
    MyFloat Rad_Kappa_IR;
    MyFloat Radiation_Temperature;
    Vec3<MyFloat> Rad_Flux_Pred[N_RT_FREQ_BINS];
};
static_assert(sizeof(struct transport_substep_direct_ghost_wire_rec) == TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES,
              "transport_substep_direct_ghost_wire_rec must match wire byte layout with zero padding");

static inline void transport_substep_direct_ghost_pack_wire(
    char *dst,
    const MyFloat rad_e[N_RT_FREQ_BINS],
    MyFloat kappa_ir,
    MyFloat rad_temp,
    const Vec3<MyFloat> rad_flux[N_RT_FREQ_BINS])
{
    memcpy(dst, rad_e, sizeof(MyFloat) * N_RT_FREQ_BINS); dst += sizeof(MyFloat) * N_RT_FREQ_BINS;
    memcpy(dst, &kappa_ir, sizeof(MyFloat));               dst += sizeof(MyFloat);
    memcpy(dst, &rad_temp, sizeof(MyFloat));               dst += sizeof(MyFloat);
    memcpy(dst, rad_flux, sizeof(Vec3<MyFloat>) * N_RT_FREQ_BINS);
}

static inline void transport_substep_direct_ghost_unpack_wire(
    const char *src,
    MyFloat rad_e[N_RT_FREQ_BINS],
    MyFloat *kappa_ir,
    MyFloat *rad_temp,
    Vec3<MyFloat> rad_flux[N_RT_FREQ_BINS])
{
    memcpy(rad_e, src, sizeof(MyFloat) * N_RT_FREQ_BINS); src += sizeof(MyFloat) * N_RT_FREQ_BINS;
    memcpy(kappa_ir, src, sizeof(MyFloat));               src += sizeof(MyFloat);
    memcpy(rad_temp, src, sizeof(MyFloat));               src += sizeof(MyFloat);
    memcpy(rad_flux, src, sizeof(Vec3<MyFloat>) * N_RT_FREQ_BINS);
}
#endif
#endif
#endif /* TRANSPORT_SUBSTEP_COMPACT_HBM */
#endif /* HYDRO_PAIR_SUBSTEP_CACHED_GEOM */

#ifdef TRANSPORT_SUBCYCLE
/* Single-source-of-truth sub-step ghost field visitors shared between host packing
 * (transport_subcycle.cc) and device HBM packing/unpacking (density_gpu.cc).
 * Every field visited is trivially copyable; functors carry KOKKOS_INLINE_FUNCTION
 * so nvcc/hipcc emit zero host/device call warnings. */
struct transport_field_byte_counter {
    size_t bytes;
    template <typename T>
    KOKKOS_INLINE_FUNCTION void operator()(const T &field) { bytes += sizeof(field); }
};
struct transport_field_byte_packer {
    char *dst;
    template <typename T>
    KOKKOS_INLINE_FUNCTION void operator()(const T &field) { memcpy(dst, &field, sizeof(field)); dst += sizeof(field); }
};
struct transport_field_byte_unpacker {
    const char *src;
    template <typename T>
    KOKKOS_INLINE_FUNCTION void operator()(T &field) { memcpy(&field, src, sizeof(field)); src += sizeof(field); }
};

template <typename Visit>
static KOKKOS_INLINE_FUNCTION void transport_substep_ghost_fields(struct particle_data &p, struct gas_cell_data &c, Visit &&visit)
{
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
    visit(c.InternalEnergy); visit(c.InternalEnergyPred);
    visit(c.Pressure); visit(c.Temperature); visit(c.Gamma); visit(c.MeanMolecularWeight);
    visit(c.Ne); visit(c.HI);
#if defined(RT_SOLVER_EXPLICIT)
    /* Mixed-frame radiative cooling back-reaction updates both Vel and VelPred. */
    visit(p.Vel); visit(c.VelPred);
#endif
#if defined(EXTERNAL_CHEMISTRY_REPORTS_SPECIES) && !defined(RT_CHEM_PHOTOION)
    visit(c.HII);
#endif
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    visit(c.u_anchor);
#endif
#ifdef EOS_GENERAL
    visit(c.SoundSpeed);
#ifdef EOS_CARRIES_YE
    visit(c.Ye);
#endif
#ifdef EOS_CARRIES_ABAR
    visit(c.Abar);
#endif
#endif
#if defined(OUTPUT_MOLECULAR_FRACTION) || defined(COOL_MOLECFRAC_NONEQM) || defined(EXTERNAL_CHEMISTRY_REPORTS_H2)
    visit(c.MolecularMassFraction);
#if defined(COOL_MOLECFRAC_NONEQM)
    visit(c.MolecularMassFraction_perNeutralH);
#endif
#endif
#ifdef GIZMO_TRACK_ELECTRON_STATE
    visit(c.n_e_cell); visit(c.T_e_cell);
#ifdef TWO_TEMPERATURE_PLASMA
    visit(c.u_e_cell);
#endif
#endif
#ifdef RT_CHEM_PHOTOION
    visit(c.HII);
#ifdef RT_CHEM_PHOTOION_HE
    visit(c.HeI); visit(c.HeII); visit(c.HeIII);
#endif
#endif
#ifdef RT_INFRARED
    visit(c.Radiation_Temperature_CoolingWeighted);
#endif
#endif
#ifdef COSMIC_RAY_FLUID
    visit(c.CosmicRayEnergyPred); visit(c.CosmicRayFluxPred); visit(c.CosmicRayEnergy);
#ifdef CRFLUID_EVOLVE_SPECTRUM
    visit(c.CosmicRay_Number_in_Bin); visit(c.Flux_Number_to_Energy_Correction_Factor);
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    visit(c.CosmicRayAlfvenEnergyPred); visit(c.CosmicRayDiffusionCoeff);
#endif
#endif
#ifdef RT_SOLVER_EXPLICIT
    visit(c.Rad_E_gamma_Pred);
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    visit(c.CBE_Rad_moments_pred);
#ifdef RT_INFRARED
    visit(c.CBE_Rad_IR_S_pred);
#endif
#endif
#ifndef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
#if !defined(TRANSPORT_SUBCYCLE_COOLING) && !defined(CBE_INTEGRATOR_RADIATION) && defined(RT_INFRARED)
    visit(c.Rad_Kappa[RT_FREQ_BIN_INFRARED]);
    visit(c.Radiation_Temperature);
#else
    visit(c.Rad_Kappa);
#ifdef RT_INFRARED
    visit(c.Radiation_Temperature); visit(c.Dust_Temperature);
#endif
#endif
#endif
#ifdef RT_EVOLVE_FLUX
    visit(c.Rad_Flux_Pred);
#endif
#ifdef RT_EVOLVE_INTENSITIES
    visit(c.Rad_Intensity_Pred);
#endif
#if defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && defined(RT_COMPGRAD_ET_IN_NGB_LOOP)
    visit(c.ET);
#endif
#endif
    (void)p; (void)c; (void)visit;
}

#ifdef __cplusplus
static constexpr particle_arena::FieldMask transport_substep_generic_write_mask(void)
{
    using namespace particle_arena;
    FieldMask m = 0;
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
    m |= fields(FG_THERM_COOL) | fields(FG_HYDRO_PRIM);
#ifdef RT_SOLVER_EXPLICIT
    m |= fields(FG_GEOM);
#endif
#if (defined(EXTERNAL_CHEMISTRY_REPORTS_SPECIES) && !defined(RT_CHEM_PHOTOION)) \
    || defined(EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS) || defined(EOS_CARRIES_YE) || defined(EOS_CARRIES_ABAR) \
    || defined(OUTPUT_MOLECULAR_FRACTION) || defined(COOL_MOLECFRAC_NONEQM) || defined(EXTERNAL_CHEMISTRY_REPORTS_H2) \
    || defined(GIZMO_TRACK_ELECTRON_STATE) || defined(RT_CHEM_PHOTOION) || defined(RT_INFRARED)
    m |= fields(FG_COLD_ALL);
#endif
#endif
#if defined(COSMIC_RAY_FLUID) || defined(RT_SOLVER_EXPLICIT)
    m |= fields(FG_RT);
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    m |= fields(FG_COLD_ALL);
#endif
    return m;
}
#endif

static inline size_t transport_substep_ghost_record_bytes_ssot(void)
{
    static struct particle_data p_probe;
    static struct gas_cell_data probe;
    transport_field_byte_counter counter{0};
    transport_substep_ghost_fields(p_probe, probe, counter);
    return counter.bytes;
}

#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
template <typename Visit>
static KOKKOS_INLINE_FUNCTION void transport_gradient_ghost_fields(struct gas_cell_data &c, Visit &&visit)
{
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
    visit(c.CBE_Rad_gradients);
#ifdef RT_INFRARED
    visit(c.CBE_Rad_IR_S_gradients);
#endif
#endif
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES)
    visit(c.CosmicRayDiffusionCoeff);
#endif
#ifdef RT_SOLVER_EXPLICIT
    visit(c.Rad_Kappa);
#ifdef RT_INFRARED
    visit(c.Radiation_Temperature); visit(c.Dust_Temperature);
#endif
#endif
#if defined(RT_FLUXLIMITER) && defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    visit(c.Rad_Flux_Limiter);
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && !defined(RT_EVOLVE_FLUX)
    visit(c.Gradients.Rad_E_gamma_ET);
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
    visit(c.Gradients.Rad_E_gamma_Grad); visit(c.Gradients.Rad_Flux_Grad);
#endif
    (void)c; (void)visit;
}

#ifdef __cplusplus
static constexpr particle_arena::FieldMask transport_gradient_write_mask(void)
{
    using namespace particle_arena;
    FieldMask m = 0;
#if defined(COSMIC_RAY_FLUID) || defined(RT_SOLVER_EXPLICIT) || (defined(RT_FLUXLIMITER) && defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    m |= fields(FG_RT);
#endif
#if (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && !defined(RT_EVOLVE_FLUX)) \
    || (defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX))
    m |= fields(FG_GRAD);
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
    m |= fields(FG_COLD_ALL);
#endif
    return m;
}
#endif

static inline size_t transport_gradient_ghost_record_bytes_ssot(void)
{
    static struct gas_cell_data probe;
    transport_field_byte_counter counter{0};
    transport_gradient_ghost_fields(probe, counter);
    return counter.bytes;
}
#endif /* TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS */

/* 1-tier full-consumer GPU-direct compact ghost restore for audited MFM CR / MG /
 * TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS builds excluded from the RT-only two-tier split.
 * Placed OUTSIDE TRANSPORT_SUBSTEP_COMPACT_HBM (which excludes COSMIC_RAY_FLUID and non-RT)
 * so M13 CR+MG and MG-only builds actually enable it.
 * Note: hydro-pass-only fields (TD_DiffCoeff, Kappa_Conduction, Eta/Zeta viscosity,
 * Vorticity, Balpha) are skipped during transport substeps (IsSubstep guard in hydro_functions.h). */
#if !defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE) && \
    (defined(COSMIC_RAY_FLUID) || defined(MHD_MODIFIED_GRADIENT) || defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS)) && \
    !defined(TRANSPORT_SUBCYCLE_COOLING) && \
    !defined(GENERAL_RELATIVITY) && \
    !defined(HYDRO_MESHLESS_FINITE_VOLUME) && \
    !defined(HYDRO_SPH) && \
    !defined(HYDRO_VOLUME_CORRECTIONS) && \
    !defined(HYDRO_REGULAR_GRID) && \
    !defined(EOS_ANEOS) && \
    !defined(EOS_TILLOTSON) && \
    !defined(EOS_HELMHOLTZ) && \
    !defined(EOS_ELASTIC) && \
    !defined(EOS_CARRIES_YE) && \
    !defined(EOS_CARRIES_ABAR) && \
    !defined(METALS_EXACT_PAIRWISE_EXCHANGE) && \
    !defined(KERNEL_CRK_FACES) && \
    !defined(CBE_INTEGRATOR_ON_GAS_MESH) && \
    !defined(CBE_INTEGRATOR_RADIATION) && \
    !defined(SOLID_OWN_VELOCITY_GRADIENT) && \
    !defined(CHIMES) && \
    !defined(CHIMES_TURB_DIFF_IONS) && \
    !defined(SHEARING_BOX) && \
    !defined(BOX_SHEARING) && \
    !defined(TURB_DIFF_DYNAMIC) && \
    !defined(RT_EVOLVE_INTENSITIES) && \
    !(defined(RT_SOLVER_EXPLICIT) && !defined(RT_EVOLVE_FLUX) && defined(RT_RADPRESSURE_IN_HYDRO)) && \
    !(defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION) && defined(RADTRANSFER)) && \
    !(defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES) && (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4))
#define TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL 1

struct transport_restore_full_payload {
    decltype(particle_data::Pos) Pos;
    decltype(particle_data::Mass) Mass;
    decltype(particle_data::KernelRadius) KernelRadius;
    decltype(particle_data::dt_step) dt_step;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    decltype(particle_data::TimestepDilationFactor) TimestepDilationFactor;
#endif
#ifdef HYDRO_MESHLESS_FINITE_MASS
    decltype(particle_data::DrkernNgbFactor) DrkernNgbFactor;
#endif
#ifdef TURB_DIFF_METALS
    decltype(particle_data::Metallicity) Metallicity;
#endif
#if defined(SINK_WIND_SPAWN) || defined(BOX_BND_PARTICLES)
    decltype(particle_data::ID) ID;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    decltype(particle_data::AGS_zeta) AGS_zeta;
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    decltype(particle_data::GradRho) GradRho;
#endif
    decltype(gas_cell_data::Density) Density;
    decltype(gas_cell_data::Pressure) Pressure;
    decltype(gas_cell_data::VelPred) VelPred;
    decltype(gas_cell_data::NV_T) NV_T;
    decltype(gas_cell_data::ConditionNumber) ConditionNumber;
    decltype(gas_cell_data::MaxSignalVel) MaxSignalVel;
    decltype(gas_cell_data::Gradients) Gradients;
#if !defined(HYDRO_KERNEL_SURFACE_VOLCORR)
    decltype(gas_cell_data::FaceClosureError) FaceClosureError;
#endif
    decltype(gas_cell_data::InternalEnergyPred) InternalEnergyPred;
    decltype(gas_cell_data::Temperature) Temperature;
    decltype(gas_cell_data::Gamma) Gamma;
    decltype(gas_cell_data::MeanMolecularWeight) MeanMolecularWeight;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    decltype(gas_cell_data::u_anchor) u_anchor;
#endif
#ifdef EOS_GENERAL
    decltype(gas_cell_data::SoundSpeed) SoundSpeed;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    decltype(gas_cell_data::MolecularMassFraction) MolecularMassFraction;
    decltype(gas_cell_data::Ne) Ne;
#endif
#if defined(MAGNETIC) || defined(COSMIC_RAY_FLUID)
    decltype(gas_cell_data::Mass) CellMass;
#endif
#ifdef MAGNETIC
    decltype(gas_cell_data::BPred) BPred;
#ifdef DIVBCLEANING_DEDNER
    decltype(gas_cell_data::PhiPred) PhiPred;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    decltype(gas_cell_data::FlagForConstrainedGradients) FlagForConstrainedGradients;
    decltype(gas_cell_data::Face_Area) Face_Area;
#endif
#endif
#ifdef MHD_MODIFIED_GRADIENT
    decltype(gas_cell_data::MG_cgcoeff) MG_cgcoeff;
    decltype(gas_cell_data::MG_piece_token) MG_piece_token;
    decltype(gas_cell_data::MG_envelope) MG_envelope;
#endif
#ifdef MHD_NON_IDEAL
    decltype(gas_cell_data::Eta_MHD_OhmicResistivity_Coeff) Eta_MHD_OhmicResistivity_Coeff;
    decltype(gas_cell_data::Eta_MHD_HallEffect_Coeff) Eta_MHD_HallEffect_Coeff;
    decltype(gas_cell_data::Eta_MHD_AmbiPolarDiffusion_Coeff) Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    decltype(gas_cell_data::NonIdealMHDFluxPred) NonIdealMHDFluxPred;
#endif
#ifdef COSMIC_RAY_FLUID
    decltype(gas_cell_data::CosmicRayEnergy) CosmicRayEnergy;
    decltype(gas_cell_data::CosmicRayEnergyPred) CosmicRayEnergyPred;
    decltype(gas_cell_data::CosmicRayDiffusionCoeff) CosmicRayDiffusionCoeff;
    decltype(gas_cell_data::CosmicRayFluxPred) CosmicRayFluxPred;
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    decltype(gas_cell_data::CosmicRayAlfvenEnergyPred) CosmicRayAlfvenEnergyPred;
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
    decltype(gas_cell_data::CosmicRay_Number_in_Bin) CosmicRay_Number_in_Bin;
    decltype(gas_cell_data::Flux_Number_to_Energy_Correction_Factor) Flux_Number_to_Energy_Correction_Factor;
#endif
#endif
#if defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0))
    decltype(gas_cell_data::Rad_E_gamma_Pred) Rad_E_gamma_Pred;
#endif
#if (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_COMPGRAD_ET_IN_NGB_LOOP)) || \
    (defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    decltype(gas_cell_data::ET) ET;
#endif
#if defined(RT_EVOLVE_FLUX) && (defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_M1_SECONDORDER)))
    decltype(gas_cell_data::Rad_Flux_Pred) Rad_Flux_Pred;
#endif
#ifdef RT_SOLVER_EXPLICIT
    decltype(gas_cell_data::Rad_Kappa) Rad_Kappa;
#ifdef RT_INFRARED
    decltype(gas_cell_data::Radiation_Temperature) Radiation_Temperature;
    decltype(gas_cell_data::Dust_Temperature) Dust_Temperature;
#endif
#endif
#if defined(RT_FLUXLIMITER) && (defined(RT_SOLVER_EXPLICIT) || defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    decltype(gas_cell_data::Rad_Flux_Limiter) Rad_Flux_Limiter;
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    decltype(gas_cell_data::Rad_Flux_UV) Rad_Flux_UV;
    decltype(gas_cell_data::Rad_Flux_EUV) Rad_Flux_EUV;
#endif
#ifdef GALSF_SUBGRID_WINDS
    decltype(gas_cell_data::DelayTime) DelayTime;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
    decltype(gas_cell_data::n_e_cell) n_e_cell;
    decltype(gas_cell_data::T_e_cell) T_e_cell;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
    decltype(gas_cell_data::E_battery_T2_cell) E_battery_T2_cell;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    decltype(gas_cell_data::Transport_Dt_Subcycle) Transport_Dt_Subcycle;
#endif
    decltype(particle_data::Type) Type;
    decltype(particle_data::TimeBin) TimeBin;
#ifdef HYDRO_MULTIFLUID
    decltype(particle_data::FluidType) FluidType;
#endif
};

static KOKKOS_INLINE_FUNCTION void transport_restore_full_pack_one(
    const struct particle_data *P_arr, const struct gas_cell_data *C_arr,
    int n_gas, int index, struct transport_restore_full_payload &dst)
{
    memset(&dst, 0, sizeof(dst));
    const struct particle_data &p = P_arr[index];
    dst.Type         = p.Type;
    dst.Mass         = p.Mass;
    dst.TimeBin      = p.TimeBin;
    dst.Pos          = p.Pos;
    dst.KernelRadius = p.KernelRadius;
    dst.dt_step      = p.dt_step;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    dst.TimestepDilationFactor = p.TimestepDilationFactor;
#endif
#ifdef HYDRO_MESHLESS_FINITE_MASS
    dst.DrkernNgbFactor = p.DrkernNgbFactor;
#endif
#ifdef TURB_DIFF_METALS
    memcpy(dst.Metallicity, p.Metallicity, sizeof(dst.Metallicity));
#endif
#if defined(SINK_WIND_SPAWN) || defined(BOX_BND_PARTICLES)
    dst.ID = p.ID;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    dst.AGS_zeta = p.AGS_zeta;
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    dst.GradRho = p.GradRho;
#endif
#ifdef HYDRO_MULTIFLUID
    dst.FluidType = p.FluidType;
#endif
    if(p.Type != 0 || index >= n_gas) {return;}
    const struct gas_cell_data &c = C_arr[index];
    dst.Density             = c.Density;
    dst.Pressure            = c.Pressure;
    dst.VelPred             = c.VelPred;
    dst.NV_T                = c.NV_T;
    dst.ConditionNumber     = c.ConditionNumber;
    dst.MaxSignalVel        = c.MaxSignalVel;
    memcpy(&dst.Gradients, &c.Gradients, sizeof(dst.Gradients));
#if !defined(HYDRO_KERNEL_SURFACE_VOLCORR)
    dst.FaceClosureError    = c.FaceClosureError;
#endif
    dst.InternalEnergyPred  = c.InternalEnergyPred;
    dst.Temperature         = c.Temperature;
    dst.Gamma               = c.Gamma;
    dst.MeanMolecularWeight = c.MeanMolecularWeight;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    dst.u_anchor = c.u_anchor;
#endif
#ifdef EOS_GENERAL
    dst.SoundSpeed = c.SoundSpeed;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    dst.MolecularMassFraction = c.MolecularMassFraction;
    dst.Ne                    = c.Ne;
#endif
#if defined(MAGNETIC) || defined(COSMIC_RAY_FLUID)
    dst.CellMass = c.Mass;
#endif
#ifdef MAGNETIC
    dst.BPred = c.BPred;
#ifdef DIVBCLEANING_DEDNER
    dst.PhiPred = c.PhiPred;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    dst.FlagForConstrainedGradients = c.FlagForConstrainedGradients;
    dst.Face_Area                   = c.Face_Area;
#endif
#endif
#ifdef MHD_MODIFIED_GRADIENT
    dst.MG_cgcoeff     = c.MG_cgcoeff;
    dst.MG_piece_token = c.MG_piece_token;
    dst.MG_envelope    = c.MG_envelope;
#endif
#ifdef MHD_NON_IDEAL
    dst.Eta_MHD_OhmicResistivity_Coeff   = c.Eta_MHD_OhmicResistivity_Coeff;
    dst.Eta_MHD_HallEffect_Coeff         = c.Eta_MHD_HallEffect_Coeff;
    dst.Eta_MHD_AmbiPolarDiffusion_Coeff = c.Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    dst.NonIdealMHDFluxPred = c.NonIdealMHDFluxPred;
#endif
#ifdef COSMIC_RAY_FLUID
    memcpy(dst.CosmicRayEnergy, c.CosmicRayEnergy, sizeof(dst.CosmicRayEnergy));
    memcpy(dst.CosmicRayEnergyPred, c.CosmicRayEnergyPred, sizeof(dst.CosmicRayEnergyPred));
    memcpy(dst.CosmicRayDiffusionCoeff, c.CosmicRayDiffusionCoeff, sizeof(dst.CosmicRayDiffusionCoeff));
    memcpy(dst.CosmicRayFluxPred, c.CosmicRayFluxPred, sizeof(dst.CosmicRayFluxPred));
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    memcpy(dst.CosmicRayAlfvenEnergyPred, c.CosmicRayAlfvenEnergyPred, sizeof(dst.CosmicRayAlfvenEnergyPred));
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
    memcpy(dst.CosmicRay_Number_in_Bin, c.CosmicRay_Number_in_Bin, sizeof(dst.CosmicRay_Number_in_Bin));
    memcpy(dst.Flux_Number_to_Energy_Correction_Factor, c.Flux_Number_to_Energy_Correction_Factor,
           sizeof(dst.Flux_Number_to_Energy_Correction_Factor));
#endif
#endif
#if defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0))
    memcpy(dst.Rad_E_gamma_Pred, c.Rad_E_gamma_Pred, sizeof(dst.Rad_E_gamma_Pred));
#endif
#if (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_COMPGRAD_ET_IN_NGB_LOOP)) || \
    (defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    memcpy(dst.ET, c.ET, sizeof(dst.ET));
#endif
#if defined(RT_EVOLVE_FLUX) && (defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_M1_SECONDORDER)))
    memcpy(dst.Rad_Flux_Pred, c.Rad_Flux_Pred, sizeof(dst.Rad_Flux_Pred));
#endif
#ifdef RT_SOLVER_EXPLICIT
    memcpy(dst.Rad_Kappa, c.Rad_Kappa, sizeof(dst.Rad_Kappa));
#ifdef RT_INFRARED
    dst.Radiation_Temperature = c.Radiation_Temperature;
    dst.Dust_Temperature      = c.Dust_Temperature;
#endif
#endif
#if defined(RT_FLUXLIMITER) && (defined(RT_SOLVER_EXPLICIT) || defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    memcpy(dst.Rad_Flux_Limiter, c.Rad_Flux_Limiter, sizeof(dst.Rad_Flux_Limiter));
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    dst.Rad_Flux_UV  = c.Rad_Flux_UV;
    dst.Rad_Flux_EUV = c.Rad_Flux_EUV;
#endif
#ifdef GALSF_SUBGRID_WINDS
    dst.DelayTime = c.DelayTime;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
    dst.n_e_cell = c.n_e_cell;
    dst.T_e_cell = c.T_e_cell;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
    dst.E_battery_T2_cell = c.E_battery_T2_cell;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    dst.Transport_Dt_Subcycle = c.Transport_Dt_Subcycle;
#endif
}

static KOKKOS_INLINE_FUNCTION void transport_restore_full_unpack_one(
    struct particle_data *P_arr, struct gas_cell_data *C_arr,
    int max_gas, integertime ti_current, int index, const struct transport_restore_full_payload &src)
{
    struct particle_data &p = P_arr[index];
    p.Type         = src.Type;
    p.Mass         = src.Mass;
    p.TimeBin      = src.TimeBin;
    p.Pos          = src.Pos;
    p.KernelRadius = src.KernelRadius;
    p.dt_step      = src.dt_step;
    p.Ti_current   = ti_current;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    p.TimestepDilationFactor = src.TimestepDilationFactor;
#endif
#ifdef HYDRO_MESHLESS_FINITE_MASS
    p.DrkernNgbFactor = src.DrkernNgbFactor;
#endif
#ifdef TURB_DIFF_METALS
    memcpy(p.Metallicity, src.Metallicity, sizeof(p.Metallicity));
#endif
#if defined(SINK_WIND_SPAWN) || defined(BOX_BND_PARTICLES)
    p.ID = src.ID;
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    p.AGS_zeta = src.AGS_zeta;
#endif
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    p.GradRho = src.GradRho;
#endif
#ifdef HYDRO_MULTIFLUID
    p.FluidType = src.FluidType;
#endif
    if(p.Type != 0 || index < 0 || index >= max_gas) {return;}
    struct gas_cell_data &c = C_arr[index];
    c.Density             = src.Density;
    c.Pressure            = src.Pressure;
    c.VelPred             = src.VelPred;
    c.NV_T                = src.NV_T;
    c.ConditionNumber     = src.ConditionNumber;
    c.MaxSignalVel        = src.MaxSignalVel;
    memcpy(&c.Gradients, &src.Gradients, sizeof(c.Gradients));
#if !defined(HYDRO_KERNEL_SURFACE_VOLCORR)
    c.FaceClosureError    = src.FaceClosureError;
#endif
    c.InternalEnergyPred  = src.InternalEnergyPred;
    c.Temperature         = src.Temperature;
    c.Gamma               = src.Gamma;
    c.MeanMolecularWeight = src.MeanMolecularWeight;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    c.u_anchor = src.u_anchor;
#endif
#ifdef EOS_GENERAL
    c.SoundSpeed = src.SoundSpeed;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    c.MolecularMassFraction = src.MolecularMassFraction;
    c.Ne                    = src.Ne;
#endif
#if defined(MAGNETIC) || defined(COSMIC_RAY_FLUID)
    c.Mass = src.CellMass;
#endif
#ifdef MAGNETIC
    c.BPred = src.BPred;
#ifdef DIVBCLEANING_DEDNER
    c.PhiPred = src.PhiPred;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    c.FlagForConstrainedGradients = src.FlagForConstrainedGradients;
    c.Face_Area                   = src.Face_Area;
#endif
#endif
#ifdef MHD_MODIFIED_GRADIENT
    c.MG_cgcoeff     = src.MG_cgcoeff;
    c.MG_piece_token = src.MG_piece_token;
    c.MG_envelope    = src.MG_envelope;
#endif
#ifdef MHD_NON_IDEAL
    c.Eta_MHD_OhmicResistivity_Coeff   = src.Eta_MHD_OhmicResistivity_Coeff;
    c.Eta_MHD_HallEffect_Coeff         = src.Eta_MHD_HallEffect_Coeff;
    c.Eta_MHD_AmbiPolarDiffusion_Coeff = src.Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    c.NonIdealMHDFluxPred = src.NonIdealMHDFluxPred;
#endif
#ifdef COSMIC_RAY_FLUID
    memcpy(c.CosmicRayEnergy, src.CosmicRayEnergy, sizeof(c.CosmicRayEnergy));
    memcpy(c.CosmicRayEnergyPred, src.CosmicRayEnergyPred, sizeof(c.CosmicRayEnergyPred));
    memcpy(c.CosmicRayDiffusionCoeff, src.CosmicRayDiffusionCoeff, sizeof(c.CosmicRayDiffusionCoeff));
    memcpy(c.CosmicRayFluxPred, src.CosmicRayFluxPred, sizeof(c.CosmicRayFluxPred));
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    memcpy(c.CosmicRayAlfvenEnergyPred, src.CosmicRayAlfvenEnergyPred, sizeof(c.CosmicRayAlfvenEnergyPred));
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
    memcpy(c.CosmicRay_Number_in_Bin, src.CosmicRay_Number_in_Bin, sizeof(c.CosmicRay_Number_in_Bin));
    memcpy(c.Flux_Number_to_Energy_Correction_Factor, src.Flux_Number_to_Energy_Correction_Factor,
           sizeof(c.Flux_Number_to_Energy_Correction_Factor));
#endif
#endif
#if defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0))
    memcpy(c.Rad_E_gamma_Pred, src.Rad_E_gamma_Pred, sizeof(c.Rad_E_gamma_Pred));
#endif
#if (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_COMPGRAD_ET_IN_NGB_LOOP)) || \
    (defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    memcpy(c.ET, src.ET, sizeof(c.ET));
#endif
#if defined(RT_EVOLVE_FLUX) && (defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_M1_SECONDORDER)))
    memcpy(c.Rad_Flux_Pred, src.Rad_Flux_Pred, sizeof(c.Rad_Flux_Pred));
#endif
#ifdef RT_SOLVER_EXPLICIT
    memcpy(c.Rad_Kappa, src.Rad_Kappa, sizeof(c.Rad_Kappa));
#ifdef RT_INFRARED
    c.Radiation_Temperature = src.Radiation_Temperature;
    c.Dust_Temperature      = src.Dust_Temperature;
#endif
#endif
#if defined(RT_FLUXLIMITER) && (defined(RT_SOLVER_EXPLICIT) || defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    memcpy(c.Rad_Flux_Limiter, src.Rad_Flux_Limiter, sizeof(c.Rad_Flux_Limiter));
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    c.Rad_Flux_UV  = src.Rad_Flux_UV;
    c.Rad_Flux_EUV = src.Rad_Flux_EUV;
#endif
#ifdef GALSF_SUBGRID_WINDS
    c.DelayTime = src.DelayTime;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
    c.n_e_cell = src.n_e_cell;
    c.T_e_cell = src.T_e_cell;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
    c.E_battery_T2_cell = src.E_battery_T2_cell;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    c.Transport_Dt_Subcycle = src.Transport_Dt_Subcycle;
#endif
}
#ifdef __cplusplus
static constexpr particle_arena::FieldMask transport_restore_full_write_mask(void)
{
    return particle_arena::fields(particle_arena::FG_COLD_ALL);
}
#endif
#endif /* TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL */

/* Slim post-kick/source transport restore delta payload (OTH-01 + OTH-06 Wave 29):
 * Used ONLY when the parked hydro ghost pool's HBM slots survived unclobbered between
 * hydro_force park and transport_subcycle restore (so immutable geometry + ~2.2 KiB
 * Gradients are already exact in HBM). Carries every field mutable by hydro_force post-
 * pre_hydro_force (MaxSignalVel, Face_Area), closing kick (incl. ET, VelPred, EOS, BPred,
 * CR, RT), standalone RT chemistry (Ne), sink feedback, and Transport_Dt_Subcycle. */
#if (defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE) || defined(TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_FULL)) && \
    !defined(METALS_EXACT_PAIRWISE_EXCHANGE) && \
    !(defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES) && (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4))
#define TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_DELTA 1

struct transport_restore_delta_payload {
    decltype(particle_data::Mass) Mass;
#ifdef TURB_DIFF_METALS
    decltype(particle_data::Metallicity) Metallicity;
#endif
    decltype(gas_cell_data::Density) Density;
    decltype(gas_cell_data::Pressure) Pressure;
    decltype(gas_cell_data::VelPred) VelPred;
    decltype(gas_cell_data::MaxSignalVel) MaxSignalVel;
    decltype(gas_cell_data::InternalEnergyPred) InternalEnergyPred;
    decltype(gas_cell_data::Temperature) Temperature;
    decltype(gas_cell_data::Gamma) Gamma;
    decltype(gas_cell_data::MeanMolecularWeight) MeanMolecularWeight;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    decltype(gas_cell_data::u_anchor) u_anchor;
#endif
#ifdef EOS_GENERAL
    decltype(gas_cell_data::SoundSpeed) SoundSpeed;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    decltype(gas_cell_data::MolecularMassFraction) MolecularMassFraction;
#endif
#if defined(COOL_MOLECFRAC_NONEQM) || defined(RT_CHEM_PHOTOION)
    decltype(gas_cell_data::Ne) Ne;
#endif
    decltype(gas_cell_data::Mass) CellMass;
#ifdef MAGNETIC
    decltype(gas_cell_data::BPred) BPred;
#ifdef DIVBCLEANING_DEDNER
    decltype(gas_cell_data::PhiPred) PhiPred;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    decltype(gas_cell_data::Face_Area) Face_Area;
#endif
#endif
#ifdef MHD_NON_IDEAL
    decltype(gas_cell_data::Eta_MHD_OhmicResistivity_Coeff) Eta_MHD_OhmicResistivity_Coeff;
    decltype(gas_cell_data::Eta_MHD_HallEffect_Coeff) Eta_MHD_HallEffect_Coeff;
    decltype(gas_cell_data::Eta_MHD_AmbiPolarDiffusion_Coeff) Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    decltype(gas_cell_data::NonIdealMHDFluxPred) NonIdealMHDFluxPred;
#endif
#ifdef COSMIC_RAY_FLUID
    decltype(gas_cell_data::CosmicRayEnergy) CosmicRayEnergy;
    decltype(gas_cell_data::CosmicRayEnergyPred) CosmicRayEnergyPred;
    decltype(gas_cell_data::CosmicRayDiffusionCoeff) CosmicRayDiffusionCoeff;
    decltype(gas_cell_data::CosmicRayFluxPred) CosmicRayFluxPred;
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    decltype(gas_cell_data::CosmicRayAlfvenEnergyPred) CosmicRayAlfvenEnergyPred;
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
    decltype(gas_cell_data::CosmicRay_Number_in_Bin) CosmicRay_Number_in_Bin;
    decltype(gas_cell_data::Flux_Number_to_Energy_Correction_Factor) Flux_Number_to_Energy_Correction_Factor;
#endif
#endif
#if defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0))
    decltype(gas_cell_data::Rad_E_gamma_Pred) Rad_E_gamma_Pred;
#endif
#if (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_COMPGRAD_ET_IN_NGB_LOOP)) || \
    (defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    decltype(gas_cell_data::ET) ET;
#endif
#if defined(RT_EVOLVE_FLUX) && (defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_M1_SECONDORDER)))
    decltype(gas_cell_data::Rad_Flux_Pred) Rad_Flux_Pred;
#endif
#ifdef RT_SOLVER_EXPLICIT
    decltype(gas_cell_data::Rad_Kappa) Rad_Kappa;
#ifdef RT_INFRARED
    decltype(gas_cell_data::Radiation_Temperature) Radiation_Temperature;
    decltype(gas_cell_data::Dust_Temperature) Dust_Temperature;
#endif
#endif
#if defined(RT_FLUXLIMITER) && (defined(RT_SOLVER_EXPLICIT) || defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    decltype(gas_cell_data::Rad_Flux_Limiter) Rad_Flux_Limiter;
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
    decltype(gas_cell_data::Rad_Flux_UV) Rad_Flux_UV;
    decltype(gas_cell_data::Rad_Flux_EUV) Rad_Flux_EUV;
#endif
#ifdef GALSF_SUBGRID_WINDS
    decltype(gas_cell_data::DelayTime) DelayTime;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
    decltype(gas_cell_data::n_e_cell) n_e_cell;
    decltype(gas_cell_data::T_e_cell) T_e_cell;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
    decltype(gas_cell_data::E_battery_T2_cell) E_battery_T2_cell;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    decltype(gas_cell_data::Transport_Dt_Subcycle) Transport_Dt_Subcycle;
#endif
    decltype(particle_data::Type) Type;
};

template <typename CopyPolicy>
static KOKKOS_INLINE_FUNCTION void transport_restore_delta_pack_with_policy(
    const struct particle_data &p, const struct gas_cell_data *c_ptr,
    bool is_gas, struct transport_restore_delta_payload &dst, const CopyPolicy &cp)
{
    cp.single([&]() {
        dst.Type = p.Type;
        dst.Mass = p.Mass;
        if(is_gas) {
            const struct gas_cell_data &c = *c_ptr;
            dst.Density             = c.Density;
            dst.Pressure            = c.Pressure;
            dst.VelPred             = c.VelPred;
            dst.MaxSignalVel        = c.MaxSignalVel;
            dst.InternalEnergyPred  = c.InternalEnergyPred;
            dst.Temperature         = c.Temperature;
            dst.Gamma               = c.Gamma;
            dst.MeanMolecularWeight = c.MeanMolecularWeight;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
            dst.u_anchor = c.u_anchor;
#endif
#ifdef EOS_GENERAL
            dst.SoundSpeed = c.SoundSpeed;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
            dst.MolecularMassFraction = c.MolecularMassFraction;
#endif
#if defined(COOL_MOLECFRAC_NONEQM) || defined(RT_CHEM_PHOTOION)
            dst.Ne = c.Ne;
#endif
            dst.CellMass = c.Mass;
#ifdef MAGNETIC
            dst.BPred = c.BPred;
#ifdef DIVBCLEANING_DEDNER
            dst.PhiPred = c.PhiPred;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
            dst.Face_Area = c.Face_Area;
#endif
#endif
#ifdef MHD_NON_IDEAL
            dst.Eta_MHD_OhmicResistivity_Coeff   = c.Eta_MHD_OhmicResistivity_Coeff;
            dst.Eta_MHD_HallEffect_Coeff         = c.Eta_MHD_HallEffect_Coeff;
            dst.Eta_MHD_AmbiPolarDiffusion_Coeff = c.Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
            dst.NonIdealMHDFluxPred = c.NonIdealMHDFluxPred;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
            dst.Radiation_Temperature = c.Radiation_Temperature;
            dst.Dust_Temperature      = c.Dust_Temperature;
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
            dst.Rad_Flux_UV  = c.Rad_Flux_UV;
            dst.Rad_Flux_EUV = c.Rad_Flux_EUV;
#endif
#ifdef GALSF_SUBGRID_WINDS
            dst.DelayTime = c.DelayTime;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
            dst.n_e_cell = c.n_e_cell;
            dst.T_e_cell = c.T_e_cell;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
            dst.E_battery_T2_cell = c.E_battery_T2_cell;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            dst.Transport_Dt_Subcycle = c.Transport_Dt_Subcycle;
#endif
        }
    });
#ifdef TURB_DIFF_METALS
    cp.copy_bytes(dst.Metallicity, p.Metallicity, sizeof(dst.Metallicity));
#endif
    if(!is_gas) {return;}
    const struct gas_cell_data &c = *c_ptr;
#ifdef COSMIC_RAY_FLUID
    cp.copy_bytes(dst.CosmicRayEnergy, c.CosmicRayEnergy, sizeof(dst.CosmicRayEnergy));
    cp.copy_bytes(dst.CosmicRayEnergyPred, c.CosmicRayEnergyPred, sizeof(dst.CosmicRayEnergyPred));
    cp.copy_bytes(dst.CosmicRayDiffusionCoeff, c.CosmicRayDiffusionCoeff, sizeof(dst.CosmicRayDiffusionCoeff));
    cp.copy_bytes(dst.CosmicRayFluxPred, c.CosmicRayFluxPred, sizeof(dst.CosmicRayFluxPred));
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    cp.copy_bytes(dst.CosmicRayAlfvenEnergyPred, c.CosmicRayAlfvenEnergyPred, sizeof(dst.CosmicRayAlfvenEnergyPred));
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
    cp.copy_bytes(dst.CosmicRay_Number_in_Bin, c.CosmicRay_Number_in_Bin, sizeof(dst.CosmicRay_Number_in_Bin));
    cp.copy_bytes(dst.Flux_Number_to_Energy_Correction_Factor, c.Flux_Number_to_Energy_Correction_Factor,
                  sizeof(dst.Flux_Number_to_Energy_Correction_Factor));
#endif
#endif
#if defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0))
    cp.copy_bytes(dst.Rad_E_gamma_Pred, c.Rad_E_gamma_Pred, sizeof(dst.Rad_E_gamma_Pred));
#endif
#if (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_COMPGRAD_ET_IN_NGB_LOOP)) || \
    (defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    cp.copy_bytes(dst.ET, c.ET, sizeof(dst.ET));
#endif
#if defined(RT_EVOLVE_FLUX) && (defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_M1_SECONDORDER)))
    cp.copy_bytes(dst.Rad_Flux_Pred, c.Rad_Flux_Pred, sizeof(dst.Rad_Flux_Pred));
#endif
#ifdef RT_SOLVER_EXPLICIT
    cp.copy_bytes(dst.Rad_Kappa, c.Rad_Kappa, sizeof(dst.Rad_Kappa));
#endif
#if defined(RT_FLUXLIMITER) && (defined(RT_SOLVER_EXPLICIT) || defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    cp.copy_bytes(dst.Rad_Flux_Limiter, c.Rad_Flux_Limiter, sizeof(dst.Rad_Flux_Limiter));
#endif
}

template <typename CopyPolicy>
static KOKKOS_INLINE_FUNCTION void transport_restore_delta_unpack_with_policy(
    struct particle_data &p, struct gas_cell_data *c_ptr,
    bool is_gas, integertime ti_current, const struct transport_restore_delta_payload &src,
    const CopyPolicy &cp)
{
    cp.single([&]() {
        p.Type       = src.Type;
        p.Mass       = src.Mass;
        p.Ti_current = ti_current;
        if(is_gas) {
            struct gas_cell_data &c = *c_ptr;
            c.Density             = src.Density;
            c.Pressure            = src.Pressure;
            c.VelPred             = src.VelPred;
            c.MaxSignalVel        = src.MaxSignalVel;
            c.InternalEnergyPred  = src.InternalEnergyPred;
            c.Temperature         = src.Temperature;
            c.Gamma               = src.Gamma;
            c.MeanMolecularWeight = src.MeanMolecularWeight;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
            c.u_anchor = src.u_anchor;
#endif
#ifdef EOS_GENERAL
            c.SoundSpeed = src.SoundSpeed;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
            c.MolecularMassFraction = src.MolecularMassFraction;
#endif
#if defined(COOL_MOLECFRAC_NONEQM) || defined(RT_CHEM_PHOTOION)
            c.Ne = src.Ne;
#endif
            c.Mass = src.CellMass;
#ifdef MAGNETIC
            c.BPred = src.BPred;
#ifdef DIVBCLEANING_DEDNER
            c.PhiPred = src.PhiPred;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
            c.Face_Area = src.Face_Area;
#endif
#endif
#ifdef MHD_NON_IDEAL
            c.Eta_MHD_OhmicResistivity_Coeff   = src.Eta_MHD_OhmicResistivity_Coeff;
            c.Eta_MHD_HallEffect_Coeff         = src.Eta_MHD_HallEffect_Coeff;
            c.Eta_MHD_AmbiPolarDiffusion_Coeff = src.Eta_MHD_AmbiPolarDiffusion_Coeff;
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
            c.NonIdealMHDFluxPred = src.NonIdealMHDFluxPred;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
            c.Radiation_Temperature = src.Radiation_Temperature;
            c.Dust_Temperature      = src.Dust_Temperature;
#endif
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
            c.Rad_Flux_UV  = src.Rad_Flux_UV;
            c.Rad_Flux_EUV = src.Rad_Flux_EUV;
#endif
#ifdef GALSF_SUBGRID_WINDS
            c.DelayTime = src.DelayTime;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
            c.n_e_cell = src.n_e_cell;
            c.T_e_cell = src.T_e_cell;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
            c.E_battery_T2_cell = src.E_battery_T2_cell;
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
            c.Transport_Dt_Subcycle = src.Transport_Dt_Subcycle;
#endif
        }
    });
#ifdef TURB_DIFF_METALS
    cp.copy_bytes(p.Metallicity, src.Metallicity, sizeof(p.Metallicity));
#endif
    if(!is_gas) {return;}
    struct gas_cell_data &c = *c_ptr;
#ifdef COSMIC_RAY_FLUID
    cp.copy_bytes(c.CosmicRayEnergy, src.CosmicRayEnergy, sizeof(c.CosmicRayEnergy));
    cp.copy_bytes(c.CosmicRayEnergyPred, src.CosmicRayEnergyPred, sizeof(c.CosmicRayEnergyPred));
    cp.copy_bytes(c.CosmicRayDiffusionCoeff, src.CosmicRayDiffusionCoeff, sizeof(c.CosmicRayDiffusionCoeff));
    cp.copy_bytes(c.CosmicRayFluxPred, src.CosmicRayFluxPred, sizeof(c.CosmicRayFluxPred));
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    cp.copy_bytes(c.CosmicRayAlfvenEnergyPred, src.CosmicRayAlfvenEnergyPred, sizeof(c.CosmicRayAlfvenEnergyPred));
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
    cp.copy_bytes(c.CosmicRay_Number_in_Bin, src.CosmicRay_Number_in_Bin, sizeof(c.CosmicRay_Number_in_Bin));
    cp.copy_bytes(c.Flux_Number_to_Energy_Correction_Factor, src.Flux_Number_to_Energy_Correction_Factor,
                  sizeof(c.Flux_Number_to_Energy_Correction_Factor));
#endif
#endif
#if defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0))
    cp.copy_bytes(c.Rad_E_gamma_Pred, src.Rad_E_gamma_Pred, sizeof(c.Rad_E_gamma_Pred));
#endif
#if (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_COMPGRAD_ET_IN_NGB_LOOP)) || \
    (defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    cp.copy_bytes(c.ET, src.ET, sizeof(c.ET));
#endif
#if defined(RT_EVOLVE_FLUX) && (defined(RT_SOLVER_EXPLICIT) || (defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0) && defined(RT_M1_SECONDORDER)))
    cp.copy_bytes(c.Rad_Flux_Pred, src.Rad_Flux_Pred, sizeof(c.Rad_Flux_Pred));
#endif
#ifdef RT_SOLVER_EXPLICIT
    cp.copy_bytes(c.Rad_Kappa, src.Rad_Kappa, sizeof(c.Rad_Kappa));
#endif
#if defined(RT_FLUXLIMITER) && (defined(RT_SOLVER_EXPLICIT) || defined(RT_COMPGRAD_EDDINGTON_TENSOR))
    cp.copy_bytes(c.Rad_Flux_Limiter, src.Rad_Flux_Limiter, sizeof(c.Rad_Flux_Limiter));
#endif
}

struct TsubRestoreDeltaHostPolicy {
    template <typename Fn>
    KOKKOS_INLINE_FUNCTION void single(Fn &&fn) const { fn(); }
    KOKKOS_INLINE_FUNCTION void copy_bytes(void *dst, const void *src, size_t n) const { memcpy(dst, src, n); }
};

static KOKKOS_INLINE_FUNCTION void transport_restore_delta_pack_one(
    const struct particle_data *P_arr, const struct gas_cell_data *C_arr,
    int n_gas, int index, struct transport_restore_delta_payload &dst)
{
    memset(&dst, 0, sizeof(dst));
    const struct particle_data &p = P_arr[index];
    const bool is_gas = (p.Type == 0 && index >= 0 && index < n_gas);
    transport_restore_delta_pack_with_policy(p, is_gas ? &C_arr[index] : nullptr, is_gas, dst,
                                             TsubRestoreDeltaHostPolicy{});
}

static KOKKOS_INLINE_FUNCTION void transport_restore_delta_unpack_one(
    struct particle_data *P_arr, struct gas_cell_data *C_arr,
    int max_gas, integertime ti_current, int index, const struct transport_restore_delta_payload &src)
{
    const bool is_gas = (src.Type == 0 && index >= 0 && index < max_gas);
    transport_restore_delta_unpack_with_policy(P_arr[index], is_gas ? &C_arr[index] : nullptr,
                                               is_gas, ti_current, src,
                                               TsubRestoreDeltaHostPolicy{});
}
#ifdef __cplusplus
static constexpr particle_arena::FieldMask transport_restore_delta_write_mask(void)
{
    using namespace particle_arena;
    FieldMask m = fields(FG_GEOM) | fields(FG_TIMEBIN) | fields(FG_HYDRO_PRIM)
                | fields(FG_HYDRO_ACCUM) | fields(FG_THERM_COOL) | fields(FG_RT);
#ifdef MHD_CONSTRAINED_GRADIENT
    m |= fields(FG_GRAD);
#endif
#if defined(MHD_NON_IDEAL) || defined(MHD_NON_IDEAL_EVOLVED_FLUX) || defined(MHD_BATTERY) \
    || defined(GALSF_SUBGRID_WINDS) || defined(EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS) \
    || defined(COOL_MOLECFRAC_NONEQM) || defined(HYDRO_MULTIFLUID)
    m |= fields(FG_COLD_ALL);
#endif
    return m;
}
#endif
#endif /* TRANSPORT_SUBSTEP_COMPACT_GHOST_RESTORE_DELTA */
#endif /* TRANSPORT_SUBCYCLE */

#endif /* HYDRO_PAIR_TYPES_H */
