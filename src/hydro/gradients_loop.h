/* hydro/gradients_loop.h — GradientsSpec for the neighbor-loop runner.
 *
 * Ports the legacy GPU walker `gradient_evaluate_gpu` (hydro/density_gpu.cc:
 * 93-279) to the runner Spec contract. Computes per-active gradients
 * (Density / Pressure / Velocity + many conditional fields) via symmetric
 * gas-gas neighbor topology, accumulating into the standard
 * `GasGraddata_out_` struct. Wraps the unchanged inline pair body
 * `gradient_accumulate_neighbor` (hydro/gradient_functions.h:189) — pair
 * physics is byte-for-byte preserved.
 *
 * Broad active row policy matching the legacy GPU walker (Type==0 && Mass>0);
 * narrow GasGrad_isactive gate stays at the neighbor side inside the pair
 * body.
 *
 * Written by Philip F. Hopkins (phopkins@caltech.edu) for GIZMO. */

#ifndef GRADIENTS_LOOP_H
#define GRADIENTS_LOOP_H

/* Kokkos_Core.hpp must precede allvars.h (its macros may conflict with stdlib
 * names). */
#include <Kokkos_Core.hpp>
#include "../declarations/allvars.h"
#include "../declarations/multifluid_helpers.h"
#include "../mesh/neighbor_loop_runner.h"
#include "../mesh/mode_b_local_walker.h"      /* MODE_B_SEARCH_*, MODE_B_RADIUS_* */
#include "gradient_functions.h"               /* Quantities_for_Gradients,
                                                * GasGraddata_in_/out_,
                                                * kernel_GasGrad,
                                                * gradient_accumulate_neighbor,
                                                * GasGrad_isactive_gpu,
                                                * SHOULD_I_USE_SPH_GRADIENTS */
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
#include "../sidm/cbe_integrator_flux_functions.h"
#endif
/* NOTE: caller translation units must include "../mesh/kernel.h" BEFORE
 * this header. kernel.h has no include guards (defines static inline
 * kernel_main / kernel_hinv used by the pair body); double-include triggers
 * redefinition errors. Matches the cellcorrections_loop.h / sink_env1_loop.h
 * convention. gradient_functions.h is similarly include-guard-free for the
 * same reason. */

/* No KOKKOS_INLINE_FUNCTION fallback here — Kokkos_Core.hpp is included
 * unconditionally above. This Spec carries device-callable pair-kernel
 * accessors; misordered includes must compile-fail loudly, not silently
 * resolve to host-only `inline`. Same convention as neighbor_loop_runner.h. */

/* Number of MHD-CG outer iterations (legacy: see hydro/gradients.cc top).
 * Used by hydro_gradient_calc()'s outer loop. */
#if defined(MHD_CONSTRAINED_GRADIENT)
#if (MHD_CONSTRAINED_GRADIENT > 1)
#define NUMBER_OF_GRADIENT_ITERATIONS 3
#else
#define NUMBER_OF_GRADIENT_ITERATIONS 2
#endif
#else
#define NUMBER_OF_GRADIENT_ITERATIONS 1
#endif

/* Compile-time eligibility for the GPU-resident gradients pipeline:
 * keeps writeback, MHD-CG iterations, slope-limiting, conduction/viscosity/
 * turb-diff coefficients, and RT opacity updates on the GPU (Compact HBM on
 * discrete GPUs with device_reads_in_place()==0; zero-copy in-place on
 * coherent GPUs with device_reads_in_place()==1). Excludes only genuinely
 * host-only optional modules so every excluded config runs the untouched
 * host path with zero overhead. */
#if !defined(KERNEL_CRK_FACES) \
 && !(defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && (defined(CHIMES) || defined(COOL_GRACKLE))) \
 && !defined(HYDRO_SPH) && !defined(MHD_BATTERY_MECHANISMS) \
 && !defined(CBE_INTEGRATOR_ON_GAS_MESH) && !defined(SOLID_OWN_VELOCITY_GRADIENT) \
 && !defined(RT_OPACITY_FROM_EXPLICIT_GRAINS) \
 && !defined(GALSF_ISMDUSTCHEM_MODEL) && !defined(NUCLEAR_NETWORK_NEUTRINOS) \
 && !defined(RT_FREEFREE) && !(defined(RADTRANSFER) && defined(GALSF_FB_FIRE_RT_LONGRANGE)) \
 && !defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION) \
 && !defined(SPH_TP12_ARTIFICIAL_RESISTIVITY) \
 && !(defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION == 6)) \
 && !defined(RT_GENERIC_USER_FREQ) \
 && !(defined(RADTRANSFER) && !defined(RT_INFRARED) && defined(COOL_LOW_TEMPERATURES) && !defined(SINGLE_STAR_SINK_DYNAMICS))
#define GIZMO_GRADIENTS_GPU_PIPELINE 1
#else
#define GIZMO_GRADIENTS_GPU_PIPELINE 0
#endif

/* Host-side narrow predicate (defined in gradients_loop.cc; referenced by
 * cellcorrections_loop.h via extern forward-decl). */
int GasGrad_isactive(int i, struct particle_data *pp, struct gas_cell_data *cell);

/* ============================================================================
 * Per-active scratch carried across MHD-CG iterations + into finalization.
 * Migrated from the file-static `temporary_data_topass` in the legacy
 * hydro/gradients.cc (lines 209-240). Named type so GradientsAux can hold a
 * base pointer and apply_active_writeback can scatter into it.
 * ========================================================================== */
struct temporary_data_topass
{
    struct Quantities_for_Gradients Maxima;
    struct Quantities_for_Gradients Minima;
    MyFloat MaxDistance;
#ifdef SOLID_OWN_VELOCITY_GRADIENT
    MyDouble SolidVelocityDifferences[3][3];
    MyDouble SolidSeparationMoments[3][3];
    MyDouble GasNeighbours;
#endif
#if defined(KERNEL_CRK_FACES)
    MyDouble m0;
    MyDouble m1[3];
    MyDouble m2[6];
    MyDouble dm0[3];
    MyDouble dm1[3][3];
    MyDouble dm2[6][3];
#endif
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION==6)
    Vec3<MyFloat> GlassAcc;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    MyDouble FaceDotB;
    MyDouble FaceCrossX[3][3];
    MyDouble BGrad[3][3];
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
    Vec3<MyDouble> PhiGrad;
#endif
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
    Vec3<MyFloat> Gradients_Rad_E_gamma[N_RT_FREQ_BINS];
#endif
#ifdef TURB_DIFF_DYNAMIC
    Vec3<MyDouble> GradVelocity_bar[3];
#endif
#if HYDRO_REGULAR_GRID_STATIC
    unsigned int rg_mask;
    MyDouble rg_drho[3][4];
    MyDouble rg_dP[3][4];
    MyDouble rg_dv[3][3][4];
#ifdef DOGRAD_INTERNAL_ENERGY
    MyDouble rg_du[3][4];
#endif
#ifdef DOGRAD_SOUNDSPEED
    MyDouble rg_dcs[3][4];
#endif
#if defined(MAGNETIC) && !defined(MHD_CONSTRAINED_GRADIENT)
    MyDouble rg_dB[3][3][4];
#endif
#endif
};

/* ============================================================================
 * Per-pair physics types.
 * ========================================================================== */

/* ActiveData = GasGraddata_in_ `local` plus per-active scratch the pair body
 * needs (computed once in load_active so it isn't recomputed per neighbor:
 * Mass sign trick result + kernel_mode + V_i + hinv triplet). Legacy Mass
 * sign convention from density_gpu.cc:144-208 preserved byte-for-byte. */
struct GradientsActiveData
{
    /* Runner Mode B remote walker requires `pos` (Vec3<double>) + `h_search`
     * (double) on ActiveData — peer ranks need geometry without unpacking
     * the rest of the struct. Same shape as cellcorrections / sink_env1. */
    Vec3<double> pos;
    double       h_search;

    struct GasGraddata_in_ local;
    double hinv;
    double hinv3;
    double hinv4;
    double V_i;
    int    sph_gradients_flag_i;
    int    kernel_mode_i;
    bool   enabled;   /* row gate: false for a gas cell driven to Mass<=0 after
                       * the shared row list was frozen (feedback/swallow can
                       * kill a cell mid-corridor). Legacy rebuilt row lists
                       * post-feedback with a Mass>0 filter, so dead rows were
                       * simply ABSENT; this gate reproduces that row-absence
                       * (pair_kernel early-returns, accum stays zero). Struct
                       * member, not a computed local int, so it is safe from
                       * device constant-propagation of gate variables. */
#ifdef HYDRO_MULTIFLUID
    unsigned char FluidType;   /* packed P[i].FluidType — for same_lagrangian_fluid_id() */
#endif
};

/* NeighborData carries the integer index j plus the base P/CellP pointers.
 * gradient_accumulate_neighbor indexes ~30 P[j]/CellP[j] fields by j, so the
 * pair_kernel needs both. Different shape from sink_env1's `*particle_data`
 * because the gradient pair body accesses j by integer throughout. */
struct GradientsNeighborData
{
    int                   j;
    struct particle_data *P;
    struct gas_cell_data *CellP;
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    int *touched_list, *touched_count; /* as in GradientsDeviceContext */
    int touched_cap, n_gas_local;
#endif
};

/* Aux carries the legacy `GasGradDataPasser` base pointer + the current
 * MHD-CG iteration index. apply_active_writeback dispatches on grad_iter to
 * replay either out2particle_GasGrad (iter==0) or out2particle_GasGrad_iter
 * (iter>0). load_active reads grad_iter through DeviceContext below (no
 * access to args from device-side load_active). */
struct GradientsAux
{
    struct temporary_data_topass *passer;    /* sized N_gas (host) */
    int                            grad_iter;
#if GIZMO_GRADIENTS_GPU_PIPELINE
    struct temporary_data_topass *d_passer;  /* device-resident [0..gpu_num_active), nullptr on host path */
    void                         *d_grad_in; /* GradCompactIn* when !gpu_in_place, nullptr otherwise */
    void                         *d_grad_out;/* GradCompactOut* when !gpu_in_place, nullptr otherwise */
    int                           use_gpu_writeback;
    int                           gpu_in_place;
    int                           gpu_num_active;
#endif
};

/* DeviceContext extension: ferries grad_iter from host (args.aux->grad_iter)
 * to device-side load_active. Trivially copyable — runner captures by value
 * into the Kokkos device lambda. populate_device_context body in
 * gradients_loop.cc. No UVM allocation -> no cleanup_device_context. */
struct GradientsDeviceContext : NeighborLoopDeviceContextBase
{
    int grad_iter;
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    int *touched_list, *touched_count; /* the local cells whose pair count left zero in this pass (gradients_loop.cc) */
    int touched_cap, n_gas_local;
#endif
};

/* ============================================================================
 * GradientsSpec — NeighborLoopSpec contract.
 * ========================================================================== */
struct GradientsSpec
{
    static constexpr const char *loop_name = "gradients";
    static constexpr bool writeback_writes_only_own_particle = true;   /* the writeback writes its own P[i]/CellP[i] fields, passer[i] and its own accumulator only (and, with the metal pair count, appends i to the touched list, atomically) */
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    static constexpr ModeBEvalOMP modeb_eval_omp = ModeBEvalOMP::EpsilonAtomic; /* one j-side write: CellP[j].MetalExchangeNumPairs (integer atomic_fetch_add; the first one also appends j to the touched list, whose order has no effect) */
#else
    static constexpr ModeBEvalOMP modeb_eval_omp = ModeBEvalOMP::BitwiseReadonly; /* i-side AccumData only (delegates to gradient_accumulate_neighbor: out-> + local kernel scratch); no j-write, no atomics -> threaded eval bit-identical */
#endif
    static constexpr int  modeb_omp_work_per_active      = 4;    /* symmetric gas walk (~32-64 ngbs/cell) parallelizes from N >= 16 */
    static constexpr bool mode_b_sym_step_cache_producer = true; /* publishes same-step Mode-B symmetric neighbor/export lists for GradientsIterSpec / HydroForceSpec */
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    static constexpr bool mode_b_sym_step_cache_topology_invariant = true; /* the one j-side write (pair count) moves no position or kernel radius */
#endif

    /* Symmetric gas-gas topology (matches gizmo_sym_neighbor_list + the
     * legacy gradient_evaluate_gpu CSR consumer). */
    static constexpr int                     search_mode        = MODE_B_SEARCH_SYMMETRIC;
    static constexpr unsigned int            neighbor_type_mask = (1u << 0);
    static constexpr mode_b_radius_policy_t  radius_policy      = MODE_B_RADIUS_DEFAULT;

    /* Pure i-side accumulate (writes via apply_active_writeback into host
     * CellP[i].Gradients / GasGradDataPasser[i]). Ghost-writeback: see below. */
    static constexpr WritePattern   write_pattern              = WritePattern::ActiveReduceOnly;
    static constexpr SidxCacheKind  sidx_cache_kind            = SidxCacheKind::GasOnly;
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    /* the pair count of the metal exchange is written to the neighbour: Mode A returns the ghosts' counts to their
     * home ranks (bundle in gradients_loop.cc); the hydro force loop's ghost refresh then carries the totals back */
    static constexpr bool           uses_ghost_writeback       = true;
    static constexpr bool           uses_ghost_write_detector  = true;
    static void ghost_writeback_begin     (const struct neighbor_loop_args&, const struct NeighborLoopPlan&);
    static void ghost_writeback_end       (const struct neighbor_loop_args&, const struct NeighborLoopPlan&);
#else
    static constexpr bool           uses_ghost_writeback       = false;
    static constexpr bool           uses_ghost_write_detector  = false;
    static constexpr bool           mode_a_hbm_ro_mirror       = true; /* not with the pair count: the kernel then writes neighbours */
#endif

#ifndef METALS_EXACT_PAIRWISE_EXCHANGE /* with the pair count the kernel writes neighbours, which the audit below does not cover */
    /* run_mode_a may chunk this Spec's per-active staging unconditionally.
     * Audited safe under MHD_CONSTRAINED_GRADIENT as well: apply_active_writeback
     * writes passer[i].BGrad (never CellP[i].Gradients.B) and passer[i].PhiGrad
     * (never CellP[i].Gradients.Phi under MIDPOINT), while gradient_accumulate_neighbor
     * reads only primitives plus CellP[j].Gradients.{B,Phi}. */
    static constexpr bool           mode_a_chunked_active_staging = true;
#endif

    /* Broad active predicate matching legacy GPU walker's row source
     * `gizmo_sym_active_indices` (Type==0 && Mass>0). The narrow filter
     * (GasGrad_isactive: KernelRadius>0, Density>0, DelayTime>0 gates) is
     * applied at the neighbor side inside gradient_accumulate_neighbor via
     * GasGrad_isactive_gpu(j) — same as today. Adding the narrow gate here
     * would silently filter active-i rows the legacy GPU walker processed
     * (directive #5 violation). */
    static bool is_active(int i) {
        if(P[i].Type != 0) return false;
        if(P[i].Mass <= 0) return false;
        return true;
    }

    /* Per-pair physics types */
    using CallScalars   = NlrCommonScalars;
    using ActiveData    = GradientsActiveData;
    using AccumData     = struct GasGraddata_out_;
    using NeighborData  = GradientsNeighborData;
    using Aux           = GradientsAux;

    using ScatterData    = NoScatter;
    using IdentityFields = NoIdentity;
    using IterControl    = NotIterative;
    using DeviceContext  = GradientsDeviceContext;

    /* Per-active host hook: pre-arena search radius. P[i].KernelRadius, widened
     * under TURB_DIFF_DYNAMIC to the Velocity_hat filter's support (gradients_loop.cc). */
#ifdef TURB_DIFF_DYNAMIC
    static double search_radius(const neighbor_loop_args& args, int active_slot, int i);
    /* The filter also admits pairs inside the neighbour's widened radius. */
    static double symmetric_neighbor_radius_scale();
#else
    static constexpr bool search_radius_is_kernel_radius = true;
    static double search_radius(const neighbor_loop_args& /*args*/,
                                 int /*active_slot*/, int i)
    {
        return (double)P[i].KernelRadius;
    }
#endif

    /* Per-call scalars: only the common cosmology block. The pair body reads
     * All.* directly (bare `All.*` is fine under the All-mirror refactor —
     * see feedback_bare_all_in_pair_body_ok.md), so scalars is unused. */
    static CallScalars populate_call_scalars(const neighbor_loop_args& /*args*/)
    {
        return nlr_common_scalars_from_all();
    }

    /* DeviceContext extension hook: copy grad_iter from Aux into ctx.
     * Body in gradients_loop.cc. */
    static void populate_device_context(const neighbor_loop_args& args,
                                         DeviceContext& ctx);

    /* ----- Device hooks ----- */

    KOKKOS_INLINE_FUNCTION
    static void zero_accum(AccumData& accum)
    {
        /* GasGraddata_out_ is POD — byte-zero matches legacy
         * `memset(&out, 0, sizeof(out))` from density_gpu.cc:212. */
        for(size_t b = 0; b < sizeof(accum); b++) ((char*)&accum)[b] = 0;
    }

    /* Build ActiveData per active i. Byte-exact reconstruction of the
     * particle2in-equivalent block at density_gpu.cc:138-227, including the
     * Mass sign trick (negate as flag for SPH gradients), MHD-CG iter>0
     * Mass=0 sentinel (read from ctx.grad_iter), and per-active
     * kernel/mode/V_i precompute. No defensive safety early-outs added —
     * preserves current GPU walker behavior exactly. */
    KOKKOS_INLINE_FUNCTION
    static void load_active_into(ActiveData& active,
                                 const DeviceContext& ctx,
                                 int /*active_slot*/, int i,
                                 double h_search,
                                 const CallScalars& /*scalars*/)
    {
        for(size_t b = 0; b < sizeof(active); b++) ((char*)&active)[b] = 0;

        struct GasGraddata_in_ &local = active.local;
        struct particle_data   *kp    = ctx.P;
        struct gas_cell_data   *kc    = ctx.CellP;

        active.pos      = kp[i].Pos;
        active.h_search = h_search;

        local.Pos          = kp[i].Pos;
        local.KernelRadius = kp[i].KernelRadius;
        local.Mass         = kp[i].Mass;
        if(local.Mass < 0) { local.Mass = 0; }

        /* Dead-row gate (see GradientsActiveData::enabled): also guards the
         * Mass/Density divisions below against a mid-corridor-killed cell. */
        active.enabled = (kp[i].Mass > 0 && kc[i].Density > 0);

        active.sph_gradients_flag_i = SHOULD_I_USE_SPH_GRADIENTS(kc[i].ConditionNumber);
        if(active.sph_gradients_flag_i) { local.Mass *= -1; }

#ifdef MHD_CONSTRAINED_GRADIENT
        if(ctx.grad_iter > 0) {
            if(kc[i].FlagForConstrainedGradients <= 0) { local.Mass = 0; }
        }
#endif

        local.GQuant.Density  = kc[i].Density;
        local.GQuant.Pressure = kc[i].Pressure;
        local.GQuant.Velocity = kc[i].VelPred;
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
        for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
            for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++)
                local.CBE_basis_moments_pred[kb][km] = kc[i].CBE_basis_moments_pred[kb][km];
            for(int kd = 0; kd < 3; kd++)
                local.Gradients_CBE_prev_rho[kb][kd] = kc[i].Gradients_CBE_prev_rho[kb][kd];
        }
#ifdef CBE_INTEGRATOR_RADIATION
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++)
            for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++)
                for(int km=0;km<9;km++)
                    local.CBE_Rad_moments_pred[kf][kb][km]=kc[i].CBE_Rad_moments_pred[kf][kb][km];
#ifdef RT_INFRARED
        for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++)
            local.CBE_Rad_IR_S_pred[kb]=kc[i].CBE_Rad_IR_S_pred[kb];
#endif
#endif
#endif
#ifdef GENERAL_RELATIVITY
        {
            /* GR: the velocity gradients are those of the spatial four-velocity W*v (v = Eulerian velocity); the rest-mass density is reconstructed too */
            const struct gr_metric *gri = &(kc[i].gr);
            Vec3<double> vph = Vphys(kc[i].VelPred, gri);
            double Wlorentz = lorentz_factor(gri->gamma, vph, gri->limiter);
            local.GQuant.Velocity = Wlorentz*vph;
            local.GQuant.RestMassDensity = active.enabled ? gr_get_primitive_density(kc[i].Density, kc[i].VelPred, gri, gri->limiter) : 0;
        }
#endif
#ifdef MAGNETIC
        local.GQuant.B = active.enabled ? (kc[i].BPred * (kc[i].Density / kp[i].Mass)) : Vec3<double>{};
#ifdef DIVBCLEANING_DEDNER
        local.GQuant.Phi = active.enabled ? (kc[i].PhiPred / kp[i].Mass) : 0;
#endif
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
        local.GQuant.InternalEnergy = kc[i].InternalEnergyPred;
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
        local.GQuant.ElectronNumberDensity = kc[i].n_e();
        local.GQuant.ElectronTemperature   = kc[i].T_e();
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
        local.GQuant.E_battery_T2 = kc[i].E_battery_T2_cell;
#endif
#ifdef DOGRAD_SOUNDSPEED
        local.GQuant.SoundSpeed = kc[i].effective_soundspeed();
#endif
        gradient_load_transport_quantities(local.GQuant, i, kc);
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
        for(int k = 0; k < NUM_METAL_SPECIES; k++) {
            local.GQuant.Metallicity[k] = kp[i].Metallicity[k];
        }
#endif
#ifdef TURB_DIFF_DYNAMIC
        local.GQuant.Velocity_bar = kc[i].Velocity_bar;
        local.Norm_hat            = kc[i].Norm_hat;
#ifdef GALSF_SUBGRID_WINDS
        local.DelayTime = kc[i].DelayTime;
#endif
#endif
#ifdef SOLID_OWN_VELOCITY_GRADIENT
        local.CompositionType = kc[i].CompositionType;
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
        local.ConditionNumber = kc[i].ConditionNumber;
        local.NV_T            = kc[i].NV_T;
#ifdef MHD_MODIFIED_GRADIENT
        local.MG_cgcoeff = kc[i].MG_cgcoeff;
        local.MG_piece_token = kc[i].MG_piece_token;
        local.MG_envelope = kc[i].MG_envelope;
#endif
#endif

        if(active.sph_gradients_flag_i) { local.Mass *= -1; }    /* negate as flag */

        /* Per-active kernel triple + V_i + kernel_mode (legacy lines 215-226). */
        double h_i = local.KernelRadius;
        kernel_hinv(h_i, &active.hinv, &active.hinv3, &active.hinv4);
        if(local.Mass < 0) { local.Mass *= -1; }                 /* restore for V_i */
        active.V_i = active.enabled ? (local.Mass / local.GQuant.Density) : 0;
        if(active.sph_gradients_flag_i) { local.Mass *= -1; }    /* re-negate for kernel */

        active.kernel_mode_i = -1;
        if(active.sph_gradients_flag_i) active.kernel_mode_i = 0;
#if defined(HYDRO_SPH) || defined(KERNEL_CRK_FACES) || defined(MHD_CONSTRAINED_GRADIENT)
        active.kernel_mode_i = 0;   /* faces built in this pass read the kernel derivative (ill-conditioned fallback, CRK) */
#endif
#ifdef HYDRO_MULTIFLUID
        active.FluidType = ctx.P[i].FluidType;
#endif
    }

    KOKKOS_INLINE_FUNCTION
    static ActiveData load_active(const DeviceContext& ctx,
                                   int active_slot, int i,
                                   double h_search,
                                   const CallScalars& scalars)
    {
        ActiveData active;
        load_active_into(active, ctx, active_slot, i, h_search, scalars);
        return active;
    }

    KOKKOS_INLINE_FUNCTION
    static NeighborData load_neighbor(const DeviceContext& ctx,
                                       int j,
                                       const IdentitySidecar& /*id*/,
                                       const ActiveData& /*active*/)
    {
        NeighborData nb{j, ctx.P, ctx.CellP};
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
        nb.touched_list = ctx.touched_list; nb.touched_count = ctx.touched_count; nb.touched_cap = ctx.touched_cap; nb.n_gas_local = ctx.n_gas_local;
#endif
        return nb;
    }

    /* The physics — forwards to the unchanged inline pair body. const_cast
     * on &active.local because gradient_accumulate_neighbor takes
     * GasGraddata_in_* non-const (legacy signature) but only reads. */
    KOKKOS_INLINE_FUNCTION
    static bool pair_enabled(const ActiveData& active, const NeighborData& neighbor)
    {
#if defined(HYDRO_MULTIFLUID)
        return active.enabled && same_lagrangian_fluid_id(active.FluidType, neighbor.P[neighbor.j].FluidType);
#else
        (void)neighbor;
        return active.enabled;
#endif
    }

#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
    KOKKOS_INLINE_FUNCTION
    static void accumulate_cbe(const ActiveData& active, const NeighborData& neighbor,
                               const kernel_GasGrad& kernel, AccumData& accum)
    {
        const int j = neighbor.j;
        if(kernel.r > 0 && kernel.r < kernel.h_i && kernel.wk_i != 0
           && neighbor.P[j].Mass > 0 && neighbor.CellP[j].Density > 0) {
            const double V_j = neighbor.P[j].Mass / neighbor.CellP[j].Density;
            double Q_i[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
            double Q_j[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
            cbe_build_flux_frame_Q_from_canonical_moments(active.local.CBE_basis_moments_pred,
                                                           active.V_i, All.cf_a3inv, All.cf_atime, Q_i);
            cbe_build_flux_frame_Q_from_canonical_moments(neighbor.CellP[j].CBE_basis_moments_pred,
                                                           V_j, All.cf_a3inv, All.cf_atime, Q_j);
            int matched[CBE_INTEGRATOR_NBASIS];
            double rho_i_face[CBE_INTEGRATOR_NBASIS], rho_j_face[CBE_INTEGRATOR_NBASIS];
            for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
                double gi = 0, gj = 0;
                for(int kd = 0; kd < 3; kd++) {
                    gi += active.local.Gradients_CBE_prev_rho[kb][kd] * kernel.dp[kd];
                    gj += neighbor.CellP[j].Gradients_CBE_prev_rho[kb][kd] * kernel.dp[kd];
                }
                rho_i_face[kb] = Q_i[kb][0] - 0.5 * gi;
                rho_j_face[kb] = Q_j[kb][0] + 0.5 * gj;
            }
            const double vface[3] = {0, 0, 0};
            cbe_build_pair_matching(Q_i, Q_j, matched, (int *)0, (int *)0,
                                    rho_i_face, rho_j_face, vface);
            const double w = kernel.wk_i * V_j;
            for(int ka = 0; ka < 3; ka++)
                for(int kb2 = 0; kb2 < 3; kb2++)
                    accum.CBE_M[ka][kb2] += w * kernel.dp[ka] * kernel.dp[kb2];
            for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
                double prim_i[CBE_INTEGRATOR_NMOMENTS], prim_j[CBE_INTEGRATOR_NMOMENTS];
                cbe_moments_to_primitives_row(Q_i[kb], prim_i);
                cbe_moments_to_primitives_row(Q_j[matched[kb]], prim_j);
                for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++)
                    for(int kd = 0; kd < 3; kd++)
                        accum.CBE_B[kb][km][kd] += w * (prim_j[km] - prim_i[km]) * (-kernel.dp[kd]);
            }
#ifdef CBE_INTEGRATOR_RADIATION
            for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
                for(int km=0;km<9;km++) {
                    const double qi=active.local.CBE_Rad_moments_pred[kf][kb][km]/active.V_i;
                    const double qj=neighbor.CellP[j].CBE_Rad_moments_pred[kf][kb][km]/V_j;
                    for(int kd=0;kd<3;kd++) accum.CBE_Rad_B[kf][kb][km][kd]
                        +=w*(qj-qi)*(-kernel.dp[kd]);
                }
#ifdef RT_INFRARED
                if(kf==RT_FREQ_BIN_INFRARED) {
                    const double si=active.local.CBE_Rad_IR_S_pred[kb]/active.V_i;
                    const double sj=neighbor.CellP[j].CBE_Rad_IR_S_pred[kb]/V_j;
                    for(int kd=0;kd<3;kd++) accum.CBE_Rad_IR_S_B[kb][kd]
                        +=w*(sj-si)*(-kernel.dp[kd]);
                }
#endif
            }
#endif
        }
    }
#endif

#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    KOKKOS_INLINE_FUNCTION
    static void count_metal_neighbor(const NeighborData& neighbor)
    {
        const int j = neighbor.j;
        if(Kokkos::atomic_fetch_add(&neighbor.CellP[j].MetalExchangeNumPairs, 1) == 0
           && j < neighbor.n_gas_local && neighbor.touched_count) {
            const int slot = Kokkos::atomic_fetch_add(neighbor.touched_count, 1);
            if(slot < neighbor.touched_cap) {neighbor.touched_list[slot] = j;}
        }
    }
#endif

    KOKKOS_INLINE_FUNCTION
    static void pair_kernel(const ActiveData& active, const NeighborData& neighbor,
                            AccumData& accum, NoScatter&, const CallScalars&)
    {
        if(!pair_enabled(active, neighbor)) return;
        kernel_GasGrad kernel;
        kernel.h_i = active.local.KernelRadius;
        [[maybe_unused]] const bool valid = gradient_accumulate_neighbor(const_cast<GasGraddata_in_*>(&active.local),
                                         &accum, &kernel, neighbor.j,
                                         active.sph_gradients_flag_i, active.V_i,
                                         active.hinv, active.hinv3, active.hinv4, active.kernel_mode_i,
                                         neighbor.P, neighbor.CellP);
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
        const bool no_radius = neighbor.P[neighbor.j].KernelRadius <= 0;
        accum.MetalExchangeNumPairs += (int)no_radius + (int)valid;
        if(no_radius || valid) {count_metal_neighbor(neighbor);}
#endif
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
        if(valid) {accumulate_cbe(active, neighbor, kernel, accum);}
#endif
    }

    /* Host writebacks (post-dispatch). Body in gradients_loop.cc: replays
     * out2particle_GasGrad (grad_iter==0) or out2particle_GasGrad_iter
     * (grad_iter>0), keyed on nlr_aux<GradientsSpec>(args)->grad_iter. */
    static void apply_active_writeback(const neighbor_loop_args& args,
                                        int active_slot, int i,
                                        const AccumData& accum);
#if GIZMO_GRADIENTS_GPU_PIPELINE
    static bool device_writeback_enabled(const neighbor_loop_args& args, int num_active);
    static void apply_active_writeback_device(const neighbor_loop_args& args,
                                              const int *d_active_chunk,
                                              int chunk_offset,
                                              int chunk_count,
                                              const AccumData *d_accums,
                                              struct particle_data *P_canon,
                                              struct gas_cell_data *CellP_canon);
#endif

    /* Peer-rank accum merge (Mode B remote). Body in gradients_loop.cc:
     * additive for Gradients[k].*, MAX/MIN for Maxima/Minima, MAX for
     * MaxDistance, additive for everything else. */
    /* ============================================================================
     * merge_accum — peer-rank accum reduction (Mode B remote). Field-by-field
     * additive for Gradients[k].*, MAX/MIN for Maxima/Minima, MAX for
     * MaxDistance, additive for all CRK/face/SPH/AGS accumulators. Must match
     * the merge semantics that the pair body implicitly performs across passes.
     * ========================================================================== */
    enum class GradientJoin { ADD, MIN, MAX };

    template <GradientGroup group, typename Dst, typename Src, typename Visit>
    KOKKOS_INLINE_FUNCTION
    static void visit_accum(Dst& dst, Src& src, int bin, const Visit& visit)
    {
        constexpr bool all = group == GradientGroup::All;
        (void)bin;
#define GRAD_FIELD(g, op, field) GRAD_FIELD_BIN(g, op, field, field)
#define GRAD_FIELD_BIN(g, op, from, to) \
    if constexpr (all || group == GradientGroup::g) { visit(dst.to, src.from, std::integral_constant<GradientJoin, GradientJoin::op>{}); }

#ifdef SOLID_OWN_VELOCITY_GRADIENT
        for(int k = 0; k < 3; k++) { for(int k2 = 0; k2 < 3; k2++) { GRAD_FIELD(Solid, ADD, SolidVelocityDifferences[k][k2]); GRAD_FIELD(Solid, ADD, SolidSeparationMoments[k][k2]); } }
        GRAD_FIELD(Solid, ADD, GasNeighbours);
#endif
        /* Gradients[k].* — additive for every quantity in Quantities_for_Gradients. */
        for(int k = 0; k < 3; k++) {
            GRAD_FIELD(Core, ADD, Gradients[k].Density);
            GRAD_FIELD(Core, ADD, Gradients[k].Pressure);
            for(int j = 0; j < 3; j++) { GRAD_FIELD(Velocity, ADD, Gradients[k].Velocity[j]); }
#ifdef GENERAL_RELATIVITY
            GRAD_FIELD(Thermal, ADD, Gradients[k].RestMassDensity);
#endif
#ifdef MAGNETIC
            for(int j = 0; j < 3; j++) { GRAD_FIELD(Magnetic, ADD, Gradients[k].B[j]); }
#ifdef DIVBCLEANING_DEDNER
            GRAD_FIELD(Phi, ADD, Gradients[k].Phi);
#endif
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
            if constexpr (all || group == GradientGroup::Metals) {
                gradient_visit_bins<all, NUM_METAL_SPECIES, gradient_bin_tile>(bin, [&](int j, int dst_bin) {
                    GRAD_FIELD_BIN(Metals, ADD, Gradients[k].Metallicity[j], Gradients[k].Metallicity[dst_bin]);
                });
            }
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
            if constexpr (all || group == GradientGroup::Radiation) {
                gradient_visit_bins<all, N_RT_FREQ_BINS, 1>(bin, [&](int j, int dst_bin) {
                    GRAD_FIELD_BIN(Radiation, ADD, Gradients[k].Rad_E_gamma[j], Gradients[k].Rad_E_gamma[dst_bin]);
#ifdef RT_COMPGRAD_ET_IN_NGB_LOOP
                    /* SymmetricTensor2 stores 6 unique elements behind [i][j]==[j][i]
                     * aliasing — iterate raw storage to avoid double-adding the
                     * off-diagonals (xy/yz/xz appear via both index orderings). */
                    for(int kd = 0; kd < 6; kd++) { GRAD_FIELD_BIN(Radiation, ADD, Gradients[k].Rad_E_gamma_ET[j].data[kd], Gradients[k].Rad_E_gamma_ET[dst_bin].data[kd]); }
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
                    for(int kd = 0; kd < 3; kd++) { GRAD_FIELD_BIN(Radiation, ADD, Gradients[k].Rad_Flux[j][kd], Gradients[k].Rad_Flux[dst_bin][kd]); }
#endif
                });
            }
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
            GRAD_FIELD(Core, ADD, Gradients[k].InternalEnergy);
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
            GRAD_FIELD(Thermal, ADD, Gradients[k].ElectronNumberDensity);
            GRAD_FIELD(Thermal, ADD, Gradients[k].ElectronTemperature);
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
            for(int j = 0; j < 3; j++) { GRAD_FIELD(Battery, ADD, Gradients[k].E_battery_T2[j]); }
#endif
#ifdef COSMIC_RAY_FLUID
            if constexpr (all || group == GradientGroup::CosmicRays) {
                gradient_visit_bins<all, N_CR_PARTICLE_BINS, gradient_bin_tile>(bin, [&](int j, int dst_bin) {
                    GRAD_FIELD_BIN(CosmicRays, ADD, Gradients[k].CosmicRayPressure[j], Gradients[k].CosmicRayPressure[dst_bin]);
                });
            }
#endif
#ifdef DOGRAD_SOUNDSPEED
            GRAD_FIELD(Thermal, ADD, Gradients[k].SoundSpeed);
#endif
#ifdef TURB_DIFF_DYNAMIC
            for(int j = 0; j < 3; j++) { GRAD_FIELD(Turbulence, ADD, Gradients[k].Velocity_bar[j]); }
#endif
        }

        /* Maxima/Minima — element-wise MAX/MIN. */
        GRAD_FIELD(Core, MAX, Maxima.Density);  GRAD_FIELD(Core, MIN, Minima.Density);
        GRAD_FIELD(Core, MAX, Maxima.Pressure); GRAD_FIELD(Core, MIN, Minima.Pressure);
        for(int j = 0; j < 3; j++) { GRAD_FIELD(Velocity, MAX, Maxima.Velocity[j]); GRAD_FIELD(Velocity, MIN, Minima.Velocity[j]); }
#ifdef GENERAL_RELATIVITY
        GRAD_FIELD(Thermal, MAX, Maxima.RestMassDensity); GRAD_FIELD(Thermal, MIN, Minima.RestMassDensity);
#endif
#ifdef MAGNETIC
        for(int j = 0; j < 3; j++) { GRAD_FIELD(Magnetic, MAX, Maxima.B[j]); GRAD_FIELD(Magnetic, MIN, Minima.B[j]); }
#ifdef DIVBCLEANING_DEDNER
        GRAD_FIELD(Phi, MAX, Maxima.Phi); GRAD_FIELD(Phi, MIN, Minima.Phi);
#endif
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
        if constexpr (all || group == GradientGroup::Metals) {
            gradient_visit_bins<all, NUM_METAL_SPECIES, gradient_bin_tile>(bin, [&](int j, int dst_bin) {
                GRAD_FIELD_BIN(Metals, MAX, Maxima.Metallicity[j], Maxima.Metallicity[dst_bin]);
                GRAD_FIELD_BIN(Metals, MIN, Minima.Metallicity[j], Minima.Metallicity[dst_bin]);
            });
        }
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
        if constexpr (all || group == GradientGroup::Radiation) {
            gradient_visit_bins<all, N_RT_FREQ_BINS, 1>(bin, [&](int j, int dst_bin) {
                GRAD_FIELD_BIN(Radiation, MAX, Maxima.Rad_E_gamma[j], Maxima.Rad_E_gamma[dst_bin]); GRAD_FIELD_BIN(Radiation, MIN, Minima.Rad_E_gamma[j], Minima.Rad_E_gamma[dst_bin]);
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
                for(int kd = 0; kd < 3; kd++) { GRAD_FIELD_BIN(Radiation, MAX, Maxima.Rad_Flux[j][kd], Maxima.Rad_Flux[dst_bin][kd]); GRAD_FIELD_BIN(Radiation, MIN, Minima.Rad_Flux[j][kd], Minima.Rad_Flux[dst_bin][kd]); }
#endif
            });
        }
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
        GRAD_FIELD(Core, MAX, Maxima.InternalEnergy); GRAD_FIELD(Core, MIN, Minima.InternalEnergy);
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
        GRAD_FIELD(Thermal, MAX, Maxima.ElectronNumberDensity); GRAD_FIELD(Thermal, MIN, Minima.ElectronNumberDensity);
        GRAD_FIELD(Thermal, MAX, Maxima.ElectronTemperature);   GRAD_FIELD(Thermal, MIN, Minima.ElectronTemperature);
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
        for(int j = 0; j < 3; j++) { GRAD_FIELD(Battery, MAX, Maxima.E_battery_T2[j]); GRAD_FIELD(Battery, MIN, Minima.E_battery_T2[j]); }
#endif
#ifdef COSMIC_RAY_FLUID
        if constexpr (all || group == GradientGroup::CosmicRays) {
            gradient_visit_bins<all, N_CR_PARTICLE_BINS, gradient_bin_tile>(bin, [&](int j, int dst_bin) {
                GRAD_FIELD_BIN(CosmicRays, MAX, Maxima.CosmicRayPressure[j], Maxima.CosmicRayPressure[dst_bin]);
                GRAD_FIELD_BIN(CosmicRays, MIN, Minima.CosmicRayPressure[j], Minima.CosmicRayPressure[dst_bin]);
            });
        }
#endif
#ifdef DOGRAD_SOUNDSPEED
        GRAD_FIELD(Thermal, MAX, Maxima.SoundSpeed); GRAD_FIELD(Thermal, MIN, Minima.SoundSpeed);
#endif
#ifdef TURB_DIFF_DYNAMIC
        for(int j = 0; j < 3; j++) { GRAD_FIELD(Turbulence, MAX, Maxima.Velocity_bar[j]); GRAD_FIELD(Turbulence, MIN, Minima.Velocity_bar[j]); }
#endif

        GRAD_FIELD(Core, MAX, MaxDistance);
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
        GRAD_FIELD(MetalCount, ADD, MetalExchangeNumPairs);
#endif

#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
        for(int ka = 0; ka < 3; ka++)
            for(int kb = 0; kb < 3; kb++)
                GRAD_FIELD(Cbe, ADD, CBE_M[ka][kb]);
        for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++)
            for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++)
                for(int kd = 0; kd < 3; kd++)
                    GRAD_FIELD(Cbe, ADD, CBE_B[kb][km][kd]);
#ifdef CBE_INTEGRATOR_RADIATION
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++)
            for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++)
                for(int km=0;km<9;km++) for(int kd=0;kd<3;kd++)
                    GRAD_FIELD(Cbe, ADD, CBE_Rad_B[kf][kb][km][kd]);
#ifdef RT_INFRARED
        for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) for(int kd=0;kd<3;kd++)
            GRAD_FIELD(Cbe, ADD, CBE_Rad_IR_S_B[kb][kd]);
#endif
#endif
#endif

#if defined(KERNEL_CRK_FACES)
        GRAD_FIELD(Crk, ADD, m0);
        for(int k = 0; k < 3; k++) {
            GRAD_FIELD(Crk, ADD, m1[k]); GRAD_FIELD(Crk, ADD, dm0[k]);
            for(int kx = 0; kx < 3; kx++) { GRAD_FIELD(Crk, ADD, dm1[k][kx]); }
        }
        for(int k = 0; k < 6; k++) {
            GRAD_FIELD(Crk, ADD, m2[k]);
            for(int kx = 0; kx < 3; kx++) { GRAD_FIELD(Crk, ADD, dm2[k][kx]); }
        }
#endif
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION==6)
        for(int j = 0; j < 3; j++) { GRAD_FIELD(Auxiliary, ADD, GlassAcc[j]); }
#endif
#ifdef HYDRO_SPH
#ifdef MAGNETIC
        for(int j = 0; j < 3; j++) { GRAD_FIELD(Sph, ADD, DtB[j]); }
#ifdef DIVBCLEANING_DEDNER
        GRAD_FIELD(Sph, ADD, divB);
#endif
#endif
        GRAD_FIELD(Auxiliary, ADD, alpha_limiter);
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
        for(int j = 0; j < 3; j++) {
            GRAD_FIELD(Faces, ADD, Face_Area[j]);
            for(int k = 0; k < 3; k++) { GRAD_FIELD(Faces, ADD, FaceCrossX[j][k]); }
        }
        GRAD_FIELD(Faces, ADD, FaceDotB);
#endif
#ifdef TURB_DIFF_DYNAMIC
        for(int j = 0; j < 3; j++) { GRAD_FIELD(Filter, ADD, Velocity_hat[j]); }
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
        GRAD_FIELD(Auxiliary, ADD, AGS_zeta);
#endif
#if HYDRO_REGULAR_GRID_STATIC
        if(src.rg_mask != 0u) {
            for(int d = 0; d < 3; d++) {
                for(int s = 0; s < 4; s++) {
                    const unsigned int bit = (1u << (4 * d + s));
                    if((src.rg_mask & bit) != 0u) {
                        dst.rg_mask |= bit;
                        dst.rg_drho[d][s] = src.rg_drho[d][s];
                        dst.rg_dP[d][s]   = src.rg_dP[d][s];
                        for(int k2 = 0; k2 < 3; k2++) { dst.rg_dv[k2][d][s] = src.rg_dv[k2][d][s]; }
#ifdef DOGRAD_INTERNAL_ENERGY
                        dst.rg_du[d][s]  = src.rg_du[d][s];
#endif
#ifdef DOGRAD_SOUNDSPEED
                        dst.rg_dcs[d][s] = src.rg_dcs[d][s];
#endif
#if defined(MAGNETIC) && !defined(MHD_CONSTRAINED_GRADIENT)
                        for(int k2 = 0; k2 < 3; k2++) { dst.rg_dB[k2][d][s] = src.rg_dB[k2][d][s]; }
#endif
                    }
                }
            }
        }
#endif

#undef GRAD_FIELD
#undef GRAD_FIELD_BIN
    }

    template <GradientJoin op, typename T>
    KOKKOS_INLINE_FUNCTION
    static void join_field(T& dst, T src)
    {
        if constexpr (op == GradientJoin::ADD) dst += src;
        else if constexpr (op == GradientJoin::MAX) { if(src > dst) dst = src; }
        else { if(src < dst) dst = src; }
    }

    KOKKOS_INLINE_FUNCTION
    static void merge_accum(AccumData& dst, const AccumData& src)
    {
        visit_accum<GradientGroup::All>(dst, src, 0, [](auto& d, const auto& s, auto op) {
            join_field<decltype(op)::value>(d, s);
        });
    }

#if defined(KOKKOS_ENABLE_HIP)
    template <bool packed, GradientGroup group>
    KOKKOS_INLINE_FUNCTION
    static void reduce_chunk_group(const ActiveData& active, const NeighborData& neighbor,
                                   kernel_GasGrad& kernel, double r2, double h_j,
                                   double wk_for_grad, const Vec3<double>& wk_xyz, bool valid,
                                   AccumData& row, int lane, int width, int bin = 0)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        AccumData value;
        /* Only the selected fields are initialized and read. Their fixed
         * indices let the compiler scalarize the lane state. */
        visit_accum<group>(row, value, bin, [](auto&, auto& v, auto) { v = 0; });
        if(valid) {
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
            if constexpr (group == GradientGroup::Cbe) {
                accumulate_cbe(active, neighbor, kernel, value);
            } else
#endif
            {
                gradient_accumulate_pair<group>(const_cast<GasGraddata_in_*>(&active.local),
                                                &value, &kernel, neighbor.j, r2, h_j,
                                                active.V_i, active.hinv, wk_for_grad, wk_xyz,
                                                neighbor.P, neighbor.CellP, bin);
            }
        }
        reduce_chunk_fields<packed, group>(row, value, lane, width, bin);
#endif
    }

    template <bool packed, GradientGroup group>
    KOKKOS_INLINE_FUNCTION
    static void reduce_chunk_fields(AccumData& row, AccumData& value, int lane, int width, int bin)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        visit_accum<group>(row, value, bin, [&](auto& dst, auto v, auto op) {
            /* Match the two HIP Kokkos trees, including their opposite
             * shuffle orders. The root is the only consumer. */
            if constexpr (packed) {
                for(int shift = width / 2; shift > 0; shift /= 2) {
                    const auto other = __shfl_down(v, shift, width);
                    if(lane < shift) join_field<decltype(op)::value>(v, other);
                }
            } else {
                for(int shift = 1; shift < width; shift *= 2) {
                    const auto other = __shfl_down(v, shift, width);
                    if(lane + shift < width) join_field<decltype(op)::value>(v, other);
                }
            }
            if(lane == 0) join_field<decltype(op)::value>(dst, v);
        });
#endif
    }

    template <bool packed>
    KOKKOS_INLINE_FUNCTION
    static void reduce_row(const ActiveData& active, const DeviceContext& ctx,
                           const int* neighbors, int len, AccumData& row, int lane, int width)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        if(lane == 0) zero_accum(row);
        if(!active.enabled) return;
        for(int base = 0; base < len; base += width) {
            const bool in_row = lane < len - base;
            const NeighborData neighbor{in_row ? neighbors[base + lane] : 0, ctx.P, ctx.CellP};
            kernel_GasGrad kernel{};
            kernel.h_i = active.local.KernelRadius;
            double r2 = 0, h_j = 0;
            const bool separated = in_row && pair_enabled(active, neighbor) &&
                gradient_pair_separation(active.local.Pos, &kernel, neighbor.j, ctx.P, ctx.CellP, &r2, &h_j);
            const bool valid = separated &&
                gradient_pair_kernels<true>(&kernel, r2, h_j, active.hinv, active.hinv3, active.hinv4, active.kernel_mode_i);

#define GRAD_REDUCE_PAIR(g, weight, xyz, bin) \
    reduce_chunk_group<packed, GradientGroup::g>(active, neighbor, kernel, r2, h_j, weight, xyz, valid, row, lane, width, bin)
#ifdef MHD_CONSTRAINED_GRADIENT
            GRAD_REDUCE_PAIR(Faces, 0., Vec3<double>{}, 0);
#endif
#ifdef TURB_DIFF_DYNAMIC
            AccumData filter;
            filter.Velocity_hat = {};
            if(separated) {
                gradient_accumulate_filter(&active.local, &filter, kernel.h_i, h_j, r2, neighbor.j, ctx.P, ctx.CellP);
            }
            reduce_chunk_fields<packed, GradientGroup::Filter>(row, filter, lane, width, 0);
#endif
            const double wk_for_grad = valid ? gradient_pair_weight(&kernel, active.sph_gradients_flag_i, ctx.P[neighbor.j].Mass) : 0.;
            const Vec3<double> wk_xyz = kernel.dp * (-wk_for_grad);
#define GRAD_REDUCE(g) GRAD_REDUCE_PAIR(g, wk_for_grad, wk_xyz, 0)
#define GRAD_REDUCE_BIN(g) GRAD_REDUCE_PAIR(g, wk_for_grad, wk_xyz, bin)
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
            const bool no_radius = in_row && pair_enabled(active, neighbor) && ctx.P[neighbor.j].KernelRadius <= 0;
            if(no_radius || valid) {count_metal_neighbor(load_neighbor(ctx, neighbor.j, IdentitySidecar{}, active));}
            AccumData metal_count;
            metal_count.MetalExchangeNumPairs = (int)no_radius + (int)valid;
            reduce_chunk_fields<packed, GradientGroup::MetalCount>(row, metal_count, lane, width, 0);
#endif
            GRAD_REDUCE(Core);
            GRAD_REDUCE(Velocity);
#ifdef MAGNETIC
            GRAD_REDUCE(Magnetic);
#ifdef DIVBCLEANING_DEDNER
            GRAD_REDUCE(Phi);
#endif
#endif
#if defined(GENERAL_RELATIVITY) || defined(DOGRAD_SOUNDSPEED) || (defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1))
            GRAD_REDUCE(Thermal);
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
            GRAD_REDUCE(Battery);
#endif
#ifdef TURB_DIFF_DYNAMIC
            GRAD_REDUCE(Turbulence);
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
            for(int bin = 0; bin < NUM_METAL_SPECIES; bin += gradient_bin_tile) { GRAD_REDUCE_BIN(Metals); }
#endif
#ifdef COSMIC_RAY_FLUID
            for(int bin = 0; bin < N_CR_PARTICLE_BINS; bin += gradient_bin_tile) { GRAD_REDUCE_BIN(CosmicRays); }
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
            for(int bin = 0; bin < N_RT_FREQ_BINS; bin++) { GRAD_REDUCE_BIN(Radiation); }
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1) || defined(HYDRO_SPH) || (defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION == 6))
            GRAD_REDUCE(Auxiliary);
#endif
#if defined(HYDRO_SPH) && defined(MAGNETIC)
            GRAD_REDUCE(Sph);
#endif
#ifdef SOLID_OWN_VELOCITY_GRADIENT
            GRAD_REDUCE(Solid);
#endif
#ifdef KERNEL_CRK_FACES
            GRAD_REDUCE(Crk);
#endif
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
            GRAD_REDUCE(Cbe);
#endif
#undef GRAD_REDUCE_BIN
#undef GRAD_REDUCE
#undef GRAD_REDUCE_PAIR
        }
#endif
    }
#endif
};


#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
struct CbeGasGradLimitActive {
    Vec3<double> pos;
    double h_search, V_i;
    double U[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
    double grad[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS][3];
    double prev_rho[CBE_INTEGRATOR_NBASIS][3];
#ifdef CBE_INTEGRATOR_RADIATION
    double rad[N_RT_FREQ_BINS][CBE_INTEGRATOR_NBASIS][9];
    float rad_grad[N_RT_FREQ_BINS][CBE_INTEGRATOR_NBASIS][9][3];
#ifdef RT_INFRARED
    double rad_s[CBE_INTEGRATOR_NBASIS];
    float rad_s_grad[CBE_INTEGRATOR_NBASIS][3];
#endif
#endif
};
struct CbeGasGradLimitNeighbor { int j; struct particle_data *P; struct gas_cell_data *CellP; };
struct CbeGasGradLimitOut {
    double phi[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
#ifdef CBE_INTEGRATOR_RADIATION
    double rad_phi[N_RT_FREQ_BINS][CBE_INTEGRATOR_NBASIS];
#endif
};

struct CbeGasGradLimitSpec {
    static constexpr const char *loop_name = "cbe_gas_grad_limit";
    static constexpr bool writeback_writes_only_own_particle = true;
    static constexpr ModeBEvalOMP modeb_eval_omp = ModeBEvalOMP::BitwiseReadonly;
    static constexpr int search_mode = MODE_B_SEARCH_SYMMETRIC;
    static constexpr unsigned int neighbor_type_mask = 1u;
    static constexpr mode_b_radius_policy_t radius_policy = MODE_B_RADIUS_DEFAULT;
    static constexpr bool accepts_wider_neighbor_list = true;
    static constexpr WritePattern write_pattern = WritePattern::ActiveReduceOnly;
    static constexpr SidxCacheKind sidx_cache_kind = SidxCacheKind::GasOnly;
    static constexpr bool uses_ghost_writeback = false;
    static constexpr bool uses_ghost_write_detector = false;
    using CallScalars = NlrCommonScalars;
    using ActiveData = CbeGasGradLimitActive;
    using AccumData = CbeGasGradLimitOut;
    using NeighborData = CbeGasGradLimitNeighbor;
    using ScatterData = NoScatter;
    using IdentityFields = NoIdentity;
    using IterControl = NotIterative;
    using DeviceContext = NeighborLoopDeviceContextBase;
    static bool is_active(int i) { return P[i].Type == 0 && P[i].Mass > 0; }
    static constexpr bool search_radius_is_kernel_radius = true;
    static double search_radius(const neighbor_loop_args&, int, int i) { return P[i].KernelRadius; }
    static CallScalars populate_call_scalars(const neighbor_loop_args&) { return nlr_common_scalars_from_all(); }
    KOKKOS_INLINE_FUNCTION static void zero_accum(AccumData &a) {
        for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++)
            for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++) a.phi[kb][km] = 1;
#ifdef CBE_INTEGRATOR_RADIATION
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) a.rad_phi[kf][kb]=1;
#endif
    }
    KOKKOS_INLINE_FUNCTION static ActiveData load_active(const DeviceContext &ctx, int, int i,
                                                          double h, const CallScalars&) {
        ActiveData a = {};
        a.pos = ctx.P[i].Pos; a.h_search = h;
        a.V_i = ctx.P[i].Mass / DMAX(ctx.CellP[i].Density, MIN_REAL_NUMBER);
        for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
            for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++) {
                a.U[kb][km] = ctx.CellP[i].CBE_basis_moments_pred[kb][km];
                for(int kd = 0; kd < 3; kd++) a.grad[kb][km][kd] = ctx.CellP[i].Gradients_CBE_basis_moments[kb][km][kd];
            }
            for(int kd = 0; kd < 3; kd++) a.prev_rho[kb][kd] = ctx.CellP[i].Gradients_CBE_prev_rho[kb][kd];
        }
#ifdef CBE_INTEGRATOR_RADIATION
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++)
            for(int km=0;km<9;km++) {
                a.rad[kf][kb][km]=ctx.CellP[i].CBE_Rad_moments_pred[kf][kb][km];
                for(int kd=0;kd<3;kd++) a.rad_grad[kf][kb][km][kd]=ctx.CellP[i].CBE_Rad_gradients[kf][kb][km][kd];
            }
#ifdef RT_INFRARED
        for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
            a.rad_s[kb]=ctx.CellP[i].CBE_Rad_IR_S_pred[kb];
            for(int kd=0;kd<3;kd++) a.rad_s_grad[kb][kd]=ctx.CellP[i].CBE_Rad_IR_S_gradients[kb][kd];
        }
#endif
#endif
        return a;
    }
    KOKKOS_INLINE_FUNCTION static NeighborData load_neighbor(const DeviceContext &ctx, int j,
                                                               const IdentitySidecar&, const ActiveData&) {
        return NeighborData{j, ctx.P, ctx.CellP};
    }
    KOKKOS_INLINE_FUNCTION static void pair_kernel(const ActiveData &a, const NeighborData &n,
                                                    AccumData &out, NoScatter&, const CallScalars &cs) {
        const int j = n.j;
        if(n.P[j].Type != 0 || n.P[j].Mass <= 0 || n.CellP[j].Density <= 0) return;
        Vec3<double> dp = a.pos - n.P[j].Pos; nearest_xyz(dp);
        const double r2 = dp.norm_sq(), h_j = n.P[j].KernelRadius;
        if(!(r2 > 0) || (r2 >= a.h_search*a.h_search && r2 >= h_j*h_j)) return;
        const double V_j = n.P[j].Mass / n.CellP[j].Density;
        double Qi[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
        double Qj[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
        cbe_build_flux_frame_Q_from_canonical_moments(a.U, a.V_i, cs.cf_a3inv, cs.cf_atime, Qi);
        cbe_build_flux_frame_Q_from_canonical_moments(n.CellP[j].CBE_basis_moments_pred, V_j, cs.cf_a3inv, cs.cf_atime, Qj);
        double rhoi[CBE_INTEGRATOR_NBASIS], rhoj[CBE_INTEGRATOR_NBASIS];
        for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
            double gi = 0, gj = 0;
            for(int kd = 0; kd < 3; kd++) { gi += a.prev_rho[kb][kd]*dp[kd]; gj += n.CellP[j].Gradients_CBE_prev_rho[kb][kd]*dp[kd]; }
            rhoi[kb] = Qi[kb][0] - 0.5*gi; rhoj[kb] = Qj[kb][0] + 0.5*gj;
        }
        int matched[CBE_INTEGRATOR_NBASIS]; const double vf[3] = {0,0,0};
        cbe_build_pair_matching(Qi, Qj, matched, (int*)0, (int*)0, rhoi, rhoj, vf);
        const double floor = cbe_rho_active_floor();
        for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
            if(!(Qi[kb][0] > floor)) continue;
            double pi[CBE_INTEGRATOR_NMOMENTS], pj[CBE_INTEGRATOR_NMOMENTS], delta[CBE_INTEGRATOR_NMOMENTS];
            cbe_moments_to_primitives_row(Qi[kb], pi); cbe_moments_to_primitives_row(Qj[matched[kb]], pj);
            for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++) {
                delta[km] = -0.5*(a.grad[kb][km][0]*dp[0] + a.grad[kb][km][1]*dp[1] + a.grad[kb][km][2]*dp[2]);
                const double scale = DMAX(DMAX(fabs(pi[km]), fabs(pj[km])), floor);
                const double opp = (km >= 1 && km <= NUMDIMS) ? CBE_VOPPSIGN : 0.0;
                double phi = cbe_bj_phi_pair_scaled(pj[km]-pi[km], delta[km], scale, opp);
                if(km == 0 && delta[km] < 0) phi = DMIN(phi, DMAX(0.0, (pi[km]-floor)/(-delta[km])));
                out.phi[kb][km] = DMIN(out.phi[kb][km], DMAX(0.0, DMIN(1.0, phi)));
            }
#ifdef CBE_INTEGRATOR_SECONDMOMENT
            double phi_s = 1, Si[3][3], dS[3][3] = {};
            for(int km = CBE_STRESS_BEGIN; km < CBE_STRESS_END; km++) phi_s = DMIN(phi_s, out.phi[kb][km]);
            cbe_basis_T_load_active(pi, Si);
            for(int ka = 0; ka < NUMDIMS; ka++) for(int kc = ka; kc < NUMDIMS; kc++) dS[ka][kc] = dS[kc][ka] = delta[cbe_T_idx(ka,kc)];
            phi_s = cbe_S_psd_phi_bisect(Si, dS, phi_s);
            for(int km = CBE_STRESS_BEGIN; km < CBE_STRESS_END; km++) out.phi[kb][km] = phi_s;
#endif
        }
#ifdef CBE_INTEGRATOR_RADIATION
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
            double phi=out.rad_phi[kf][kb],dq[9],trial[9];
            const double e0=a.rad[kf][kb][0]/a.V_i;
            const double ej0=n.CellP[j].CBE_Rad_moments_pred[kf][kb][0]/V_j;
            const double e_scale=DMAX(DMAX(fabs(e0),fabs(ej0)),MIN_REAL_NUMBER);
            for(int km=0;km<9;km++) {
                dq[km]=-0.5*(a.rad_grad[kf][kb][km][0]*dp[0]+a.rad_grad[kf][kb][km][1]*dp[1]+a.rad_grad[kf][kb][km][2]*dp[2]);
                const double qi=a.rad[kf][kb][km]/a.V_i;
                const double qj=n.CellP[j].CBE_Rad_moments_pred[kf][kb][km]/V_j;
                phi=DMIN(phi,cbe_bj_phi_pair_scaled(qj-qi,dq[km],e_scale,0.0));
            }
            if(dq[0]<0) phi=DMIN(phi,DMAX(0.0,(e0-1.0e-10*DMAX(e0,MIN_REAL_NUMBER))/(-dq[0])));
#ifdef RT_INFRARED
            if(kf==RT_FREQ_BIN_INFRARED) {
                const double s0=a.rad_s[kb]/a.V_i;
                const double ds=-0.5*(a.rad_s_grad[kb][0]*dp[0]+a.rad_s_grad[kb][1]*dp[1]+a.rad_s_grad[kb][2]*dp[2]);
                if(ds<0) phi=DMIN(phi,DMAX(0.0,s0/(-ds)));
            }
#endif
            phi=DMAX(0.0,DMIN(1.0,phi));
            for(int it=0;it<24;it++) {
                for(int km=0;km<9;km++) trial[km]=a.rad[kf][kb][km]+a.V_i*phi*dq[km];
                if(cbe_rad_row_realizable(trial)) break;
                phi*=0.5;
            }
            out.rad_phi[kf][kb]=phi;
        }
#endif
    }
    KOKKOS_INLINE_FUNCTION static void merge_accum(AccumData &d, const AccumData &s) {
        for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++) d.phi[kb][km] = DMIN(d.phi[kb][km], s.phi[kb][km]);
#ifdef CBE_INTEGRATOR_RADIATION
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) d.rad_phi[kf][kb]=DMIN(d.rad_phi[kf][kb],s.rad_phi[kf][kb]);
#endif
    }
    static void apply_active_writeback(const neighbor_loop_args&, int, int i, const AccumData &a);
};
#endif

#ifdef MHD_CONSTRAINED_GRADIENT
/* Slim Spec for the constrained-gradient iterations (grad_iter>0). Identical to
 * GradientsSpec except it accumulates the slim GasGraddata_out_iter_ (FaceDotB +
 * MIDPOINT PhiGrad) instead of the full GasGraddata_out_ — the only fields the
 * iter>0 writeback (out2particle_GasGrad_iter) consumes. This drops the dead
 * ~1968 B reply payload (Mode B) / accumulator traffic (Mode A) on every CG
 * iteration. Physics-preserving: pass output is bitwise-identical (see
 * gradient_accumulate_neighbor_iter). All non-accumulator contract is aliased
 * from GradientsSpec (SSOT); only AccumData + zero/merge/compare/writeback +
 * populate_device_context + the slim pair body differ. Dispatch: grad_iter==0
 * -> GradientsSpec, grad_iter>0 -> GradientsIterSpec (gradients_loop.cc). The
 * runner learns nothing about passes. */
struct GradientsIterSpec
{
    static constexpr const char *loop_name = "gradients";
    static constexpr bool writeback_writes_only_own_particle = true;   /* writes passer[i] only */
    static constexpr ModeBEvalOMP modeb_eval_omp = ModeBEvalOMP::BitwiseReadonly; /* i-side AccumData only; no j-write, no atomics */
    static constexpr int  modeb_omp_work_per_active      = 4;    /* symmetric gas walk (~32-64 ngbs/cell) parallelizes from N >= 16 */
    static constexpr bool mode_b_sym_step_cache_producer = true; /* reuses and retains same-step Mode-B symmetric neighbor/export lists across MHD-CG iters */
    static constexpr bool mode_b_sym_step_cache_consumer = true;

    static constexpr int                     search_mode        = MODE_B_SEARCH_SYMMETRIC;
    static constexpr unsigned int            neighbor_type_mask = (1u << 0);
    static constexpr mode_b_radius_policy_t  radius_policy      = MODE_B_RADIUS_DEFAULT;
    /* gradient_accumulate_neighbor_iter drops every pair with r >= max(h_i, h_j),
     * so a list searched wider (the corridor's under TURB_DIFF_DYNAMIC) is exact. */
    static constexpr bool accepts_wider_neighbor_list = true;
    static constexpr WritePattern   write_pattern              = WritePattern::ActiveReduceOnly;
    static constexpr SidxCacheKind  sidx_cache_kind            = SidxCacheKind::GasOnly;
    static constexpr bool           uses_ghost_writeback       = false;
    static constexpr bool           uses_ghost_write_detector  = false;
    static constexpr bool           mode_a_hbm_ro_mirror       = true;
    static constexpr ModeAHbmMirrorPatch mode_a_hbm_mirror_patch = ModeAHbmMirrorPatch::MhdCgIter;
    /* apply_active_writeback writes only passer[i].FaceDotB (+ passer[i].PhiGrad),
     * disjoint from every CellP[j] field read by gradient_iter_accumulate_neighbor. */
    static constexpr bool           mode_a_chunked_active_staging = true;

    using CallScalars   = NlrCommonScalars;
    using ActiveData    = GradientsActiveData;
    using AccumData     = struct GasGraddata_out_iter_;
    using NeighborData  = GradientsNeighborData;
    using Aux           = GradientsAux;

    using ScatterData    = NoScatter;
    using IdentityFields = NoIdentity;
    using IterControl    = NotIterative;
    using DeviceContext  = GradientsDeviceContext;

    /* ----- Aliased host hooks (SSOT = GradientsSpec) ----- */
    static bool is_active(int i) { return GradientsSpec::is_active(i); }
    /* Ordinary kernel support only: the iteration pass has no Velocity_hat filter,
     * so it never needs GradientsSpec's widened search. */
    static constexpr bool search_radius_is_kernel_radius = true;
    static double search_radius(const neighbor_loop_args& /*args*/, int /*active_slot*/, int i) {
        return (double)P[i].KernelRadius;
    }
    static CallScalars populate_call_scalars(const neighbor_loop_args& args) {
        return GradientsSpec::populate_call_scalars(args);
    }

    /* DeviceContext extension hook: ferry grad_iter (own body, gradients_loop.cc). */
    static void populate_device_context(const neighbor_loop_args& args, DeviceContext& ctx);

    /* ----- Device hooks ----- */
    KOKKOS_INLINE_FUNCTION
    static void zero_accum(AccumData& accum)
    {
        for(size_t b = 0; b < sizeof(accum); b++) ((char*)&accum)[b] = 0;
    }

    KOKKOS_INLINE_FUNCTION
    static ActiveData load_active(const DeviceContext& ctx, int active_slot, int i,
                                   double h_search, const CallScalars& scalars)
    {
        return GradientsSpec::load_active(ctx, active_slot, i, h_search, scalars);
    }

    KOKKOS_INLINE_FUNCTION
    static NeighborData load_neighbor(const DeviceContext& ctx, int j,
                                       const IdentitySidecar& id, const ActiveData& active)
    {
        return GradientsSpec::load_neighbor(ctx, j, id, active);
    }

    /* Slim pair body — forwards to gradient_accumulate_neighbor_iter. */
    KOKKOS_INLINE_FUNCTION
    static void pair_kernel(const ActiveData& active, const NeighborData& neighbor,
                             AccumData& accum, NoScatter& /*scatter*/,
                            const CallScalars& /*cs*/)
    {
        if(!active.enabled) return;
#if defined(HYDRO_MULTIFLUID)
        if (!same_lagrangian_fluid_id(active.FluidType, neighbor.P[neighbor.j].FluidType)) return;
#endif
        struct kernel_GasGrad kernel;
        kernel.h_i = active.local.KernelRadius;
        gradient_accumulate_neighbor_iter(
            const_cast<struct GasGraddata_in_*>(&active.local),
            &accum, &kernel, neighbor.j,
            active.sph_gradients_flag_i, active.V_i,
            active.hinv, active.hinv3, active.hinv4, active.kernel_mode_i,
            neighbor.P, neighbor.CellP);
    }

    /* Slim writeback / merge (own bodies, gradients_loop.cc). */
    static void apply_active_writeback(const neighbor_loop_args& args, int active_slot, int i,
                                        const AccumData& accum);
#if GIZMO_GRADIENTS_GPU_PIPELINE
    static bool device_writeback_enabled(const neighbor_loop_args& args, int num_active);
    static void apply_active_writeback_device(const neighbor_loop_args& args,
                                              const int *d_active_chunk,
                                              int chunk_offset,
                                              int chunk_count,
                                              const AccumData *d_accums,
                                              struct particle_data *P_canon,
                                              struct gas_cell_data *CellP_canon);
#endif
    /* Peer-rank accum merge (Mode B remote): additive, matching GradientsSpec's
     * MERGE_ADD(FaceDotB) + MERGE_ADD(Gradients[k].Phi). */
    KOKKOS_INLINE_FUNCTION
    static void merge_accum(AccumData& dst, const AccumData& src)
    {
        dst.FaceDotB += src.FaceDotB;
#ifdef MHD_CONSTRAINED_GRADIENT_MIDPOINT
        for(int k = 0; k < 3; k++) { dst.PhiGrad[k] += src.PhiGrad[k]; }
#endif
    }
};
#endif /* MHD_CONSTRAINED_GRADIENT */

#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
/* ============================================================================
 * TransportGradientsSpec -- the transported-fields-only gradient pass the
 * transport sub-steps run (TRANSPORT_SUBCYCLE_REFRESH_GRADIENTS) before each
 * sub-step, on the topology the sub-steps share: the cosmic-ray pressure and
 * radiation-energy gradients of the active gas from the current transported
 * values, through the same pair geometry, weights and field differences as
 * GradientsSpec (gradient_accumulate_neighbor_transport), so on the same state
 * its sums equal the main pass's. Every other gradient keeps its value from the
 * step's main pass: the hydro state does not change inside the sub-steps.
 * ========================================================================== */

/* Per-active scratch the writeback fills and the finalization reads (sized to the
 * active rows, indexed by row): the radiation-energy gradient before it is dotted
 * into the Eddington tensor, and the extrema and farthest neighbour the limiter reads. */
struct transport_gradient_passer
{
#ifdef GRADIENT_TRANSPORT_FIELDS_SLOPE_LIMITED
    struct Quantities_for_Transport_Gradients Maxima;
    struct Quantities_for_Transport_Gradients Minima;
    MyFloat MaxDistance;
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
    Vec3<MyFloat> Gradients_Rad_E_gamma[N_RT_FREQ_BINS];
#endif
};

struct TransportGradientsAux
{
    struct transport_gradient_passer *passer;   /* one per active row */
};

struct TransportGradientsActiveData
{
    Vec3<double> pos;          /* runner contract: geometry of the row */
    double       h_search;
    Vec3<MyDouble> Pos;
    struct Quantities_for_Transport_Gradients q;
    MyFloat KernelRadius;
    double hinv, hinv3, hinv4, V_i;
    int    sph_gradients_flag_i, kernel_mode_i;
    bool   enabled;            /* as GradientsActiveData::enabled */
#ifdef HYDRO_MULTIFLUID
    unsigned char FluidType;
#endif
};

struct TransportGradientsSpec
{
    static constexpr const char *loop_name = "transport gradients";
    static constexpr bool writeback_writes_only_own_particle = true;   /* writes its own cell's transported gradients and its row's scratch */
    static constexpr ModeBEvalOMP modeb_eval_omp = ModeBEvalOMP::BitwiseReadonly; /* i-side AccumData only; no j-write, no atomics */
    static constexpr int  modeb_omp_work_per_active      = 4;    /* symmetric gas walk (~32-64 ngbs/cell) parallelizes from N >= 16 */

    static constexpr int                     search_mode        = MODE_B_SEARCH_SYMMETRIC;
    static constexpr unsigned int            neighbor_type_mask = (1u << 0);
    static constexpr mode_b_radius_policy_t  radius_policy      = MODE_B_RADIUS_DEFAULT;
    /* gradient_accumulate_neighbor_transport drops every pair with r >= max(h_i, h_j),
     * so the sub-steps' list (searched with the ghost safety factor) is exact. */
    static constexpr bool accepts_wider_neighbor_list = true;
    static constexpr WritePattern   write_pattern              = WritePattern::ActiveReduceOnly;
    static constexpr SidxCacheKind  sidx_cache_kind            = SidxCacheKind::GasOnly;
    static constexpr bool           uses_ghost_writeback       = false;
    static constexpr bool           uses_ghost_write_detector  = false;
    /* The pair kernel reads only transported values, densities, masses, positions and
     * kernel radii; the writeback writes only gradients and the row scratch. */
    static constexpr bool           mode_a_chunked_active_staging = true;

    using CallScalars   = NlrCommonScalars;
    using ActiveData    = TransportGradientsActiveData;
    using AccumData     = struct GasGraddata_out_transport_;
    using NeighborData  = GradientsNeighborData;
    using Aux           = TransportGradientsAux;

    using ScatterData    = NoScatter;
    using IdentityFields = NoIdentity;
    using IterControl    = NotIterative;
    using DeviceContext  = NeighborLoopDeviceContextBase;

    static bool is_active(int i) { return GradientsSpec::is_active(i); }
    static constexpr bool search_radius_is_kernel_radius = true;
    static double search_radius(const neighbor_loop_args& /*args*/, int /*active_slot*/, int i) {
        return (double)P[i].KernelRadius;
    }
    static CallScalars populate_call_scalars(const neighbor_loop_args& args) {
        return GradientsSpec::populate_call_scalars(args);
    }

    KOKKOS_INLINE_FUNCTION
    static void zero_accum(AccumData& accum)
    {
        for(size_t b = 0; b < sizeof(accum); b++) ((char*)&accum)[b] = 0;
    }

    /* The row's values as GradientsSpec::load_active derives them (mass, volume,
     * kernel triple, gradient-estimator choice). The kernel derivative is needed
     * only by the ill-conditioned fallback: this pass builds no faces. */
    KOKKOS_INLINE_FUNCTION
    static ActiveData load_active(const DeviceContext& ctx, int /*active_slot*/, int i,
                                   double h_search, const CallScalars& /*scalars*/)
    {
        ActiveData active;
        for(size_t b = 0; b < sizeof(active); b++) ((char*)&active)[b] = 0;
        struct particle_data *kp = ctx.P;
        struct gas_cell_data *kc = ctx.CellP;
        active.pos          = kp[i].Pos;
        active.h_search     = h_search;
        active.Pos          = kp[i].Pos;
        active.KernelRadius = kp[i].KernelRadius;
        active.enabled      = (kp[i].Mass > 0 && kc[i].Density > 0);
        MyFloat mass = kp[i].Mass;
        if(mass < 0) { mass = 0; }
        gradient_load_transport_quantities(active.q, i, kc);
        active.sph_gradients_flag_i = SHOULD_I_USE_SPH_GRADIENTS(kc[i].ConditionNumber);
        double h_i = active.KernelRadius;
        kernel_hinv(h_i, &active.hinv, &active.hinv3, &active.hinv4);
        active.V_i = active.enabled ? (mass / (MyDouble) kc[i].Density) : 0;   /* as GradientsSpec: MyFloat mass over the MyDouble density */
        active.kernel_mode_i = active.sph_gradients_flag_i ? 0 : -1;
#ifdef HYDRO_MULTIFLUID
        active.FluidType = kp[i].FluidType;
#endif
        return active;
    }

    KOKKOS_INLINE_FUNCTION
    static NeighborData load_neighbor(const DeviceContext& ctx, int j,
                                       const IdentitySidecar& /*id*/, const ActiveData& /*active*/)
    {
        NeighborData nb{j, ctx.P, ctx.CellP};
        return nb;
    }

    KOKKOS_INLINE_FUNCTION
    static void pair_kernel(const ActiveData& active, const NeighborData& neighbor,
                            AccumData& accum, NoScatter& /*scatter*/, const CallScalars& /*cs*/)
    {
        if(!active.enabled) return;
#if defined(HYDRO_MULTIFLUID)
        if (!same_lagrangian_fluid_id(active.FluidType, neighbor.P[neighbor.j].FluidType)) return;
#endif
        struct kernel_GasGrad kernel;
        kernel.h_i = active.KernelRadius;
        gradient_accumulate_neighbor_transport(active.q, active.Pos, &accum, &kernel, neighbor.j,
                                               active.sph_gradients_flag_i, active.V_i,
                                               active.hinv, active.hinv3, active.hinv4, active.kernel_mode_i,
                                               neighbor.P, neighbor.CellP);
    }

    /* Body in gradients_loop.cc. */
    static void apply_active_writeback(const neighbor_loop_args& args, int active_slot, int i,
                                        const AccumData& accum);

    /* Peer-rank accum merge (Mode B remote): additive sums, MAX/MIN extrema. */
    KOKKOS_INLINE_FUNCTION
    static void merge_accum(AccumData& dst, const AccumData& src)
    {
        for(int k = 0; k < 3; k++) {
#ifdef COSMIC_RAY_FLUID
            for(int j = 0; j < N_CR_PARTICLE_BINS; j++) { dst.Gradients[k].CosmicRayPressure[j] += src.Gradients[k].CosmicRayPressure[j]; }
#endif
#if defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
            for(int j = 0; j < N_RT_FREQ_BINS; j++) {
                dst.Gradients[k].Rad_E_gamma[j] += src.Gradients[k].Rad_E_gamma[j];
#ifdef RT_COMPGRAD_ET_IN_NGB_LOOP
                for(int kd = 0; kd < 6; kd++) { dst.Gradients[k].Rad_E_gamma_ET[j].data[kd] += src.Gradients[k].Rad_E_gamma_ET[j].data[kd]; }
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
                for(int kd = 0; kd < 3; kd++) { dst.Gradients[k].Rad_Flux[j][kd] += src.Gradients[k].Rad_Flux[j][kd]; }
#endif
            }
#endif
        }
#ifdef GRADIENT_TRANSPORT_FIELDS_SLOPE_LIMITED
#define TG_MERGE_EXTREMA(field) do { if(src.Maxima.field > dst.Maxima.field) {dst.Maxima.field = src.Maxima.field;} \
                                     if(src.Minima.field < dst.Minima.field) {dst.Minima.field = src.Minima.field;} } while(0)
#ifdef COSMIC_RAY_FLUID
        for(int j = 0; j < N_CR_PARTICLE_BINS; j++) { TG_MERGE_EXTREMA(CosmicRayPressure[j]); }
#endif
        for(int j = 0; j < N_RT_FREQ_BINS; j++) {
            TG_MERGE_EXTREMA(Rad_E_gamma[j]);
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
            for(int kd = 0; kd < 3; kd++) { TG_MERGE_EXTREMA(Rad_Flux[j][kd]); }
#endif
        }
#undef TG_MERGE_EXTREMA
        if(src.MaxDistance > dst.MaxDistance) { dst.MaxDistance = src.MaxDistance; }
#endif
        (void)dst; (void)src;
    }
};
#endif /* TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS */

#endif /* GRADIENTS_LOOP_H */
