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

/* Later transport sub-steps can replay cached pair geometry (written on sub-step 0)
 * when every enabled transport consumer reads only those cached pair scalars plus
 * current per-cell transport fields (no kernel.dp, rinv, bhat, or alfven2). */
#if defined(TRANSPORT_SUBCYCLE) && defined(HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN) && \
    !defined(CBE_INTEGRATOR_RADIATION) && \
    !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && \
    !(defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 1)) && \
    !defined(RT_EVOLVE_INTENSITIES) && \
    (!defined(RT_SOLVER_EXPLICIT) || (defined(RT_EVOLVE_ENERGY) && defined(RT_EVOLVE_FLUX) && !defined(RT_M1_SECONDORDER) && defined(RT_ENHANCED_NUMERICAL_DIFFUSION)))
#define HYDRO_PAIR_SUBSTEP_CACHED_GEOM
#endif

/* Compact POD caching frozen pair geometry from transport sub-step 0
 * for the prefix of CSR pairs that execute on later sub-steps (s > 0).
 * Without COSMIC_RAY_FLUID, r and vsig are never read by the cached RT evaluator,
 * so the struct shrinks from 64 B -> 48 B (25% less HBM footprint & pair bandwidth). */
#if !defined(COSMIC_RAY_FLUID)
#define HYDRO_PAIR_SUBSTEP_GEOM_RT_ONLY 1
#endif
struct transport_substep_pair_geom {
    double Face_Area_Vec[3];
    double Face_Area_Norm;   /* 0.0 sentinel: pair skipped or zero face */
    double half_dfvel;       /* 0.5 * fabs(face_vel_i - face_vel_j) */
#ifndef HYDRO_PAIR_SUBSTEP_GEOM_RT_ONLY
    double vsig;             /* kernel.vsig from sub-step 0 Riemann solve */
    double r;                /* kernel.r */
#endif
    double Particle_Size_j;  /* cell size of neighbor j */
};
#ifdef HYDRO_PAIR_SUBSTEP_GEOM_RT_ONLY
static_assert(sizeof(struct transport_substep_pair_geom) == 48,
              "RT-only transport_substep_pair_geom must be 48 bytes");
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

/* ownership of a pair exchange (MFV mass flux, METALS_EXACT_PAIRWISE_EXCHANGE): the endpoint with the shorter step
   applies it to both cells; with equal steps each side applies half; otherwise the other side does it */
#define PAIR_EXCHANGE_I_OWNS(dt_i, dt_j) ((dt_i) < (dt_j))
#define PAIR_EXCHANGE_SPLIT(dt_i, dt_j)  ((dt_i) == (dt_j))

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

#endif /* HYDRO_PAIR_TYPES_H */
