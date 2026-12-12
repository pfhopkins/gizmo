/* density_gpu.cc — GPU-accelerated hydro evaluator via Kokkos.
 *
 * GPU translation unit (Kokkos/nvcc_wrapper). Provides hydro_evaluate_gpu()
 * — Riemann/flux loop.
 *
 * The legacy density_evaluate_gpu / density_gpu_session_* path was retired
 * when density() migrated to the runner template (hydro/density_loop.cc).
 * The legacy gradient_evaluate_gpu walker was retired when gradients moved
 * to the runner Spec contract (GradientsSpec) — gradients now live in
 * hydro/gradients_loop.{h,cc}.
 *
 * Architecture follows the cooling.cc pattern:
 *   - declarations/gpu_all_mirror.h provides static __managed__ AllDeviceMirror
 *     per TU with device-pass `#define All AllDeviceMirror` redirect
 *   - Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE> for device-accessible data
 *   - CPU gather → GPU kernel → CPU scatter
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

/* Standard and Kokkos headers before global_data_all_struct.h
 * (its macros may conflict with stdlib names). */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <Kokkos_Core.hpp>

/* GPU All mirror: per-TU managed pointer to shared UVM allocation. */
#include "../declarations/gpu_all_mirror.h"

#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"
#include "../mesh/kernel.h"
#include "../declarations/multifluid_helpers.h"
#include "../mesh/neighbor_list.h"
#include "../mesh/ghost_writeback.h"
#include "../mesh/sfc_tiles.h"
#include "../mesh/sfc_tiles_functions.h"
#include "../system/gpu_particles_arena.h"
#include "gradient_functions.h"
#include "hydro_structs.h"
#include "../declarations/gpu_numeric_macros.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"
#ifndef HYDRO_SPH
#include "reimann.h"
#endif
/* Define xchange macro names so hydro_functions.h can reference the structs */
#define INPUT_STRUCT_NAME hydro_data_in
#define OUTPUT_STRUCT_NAME hydro_data_out
#include "hydro_functions.h"
#undef INPUT_STRUCT_NAME
#undef OUTPUT_STRUCT_NAME


/* TILE_PERIODIC_X/Y/Z defined in sfc_tiles.h (included via gpu_neighbor_list.h) */

/* Per-TU init function: sets this TU's All_ptr to the shared UVM allocation */


/* ================================================================
   GPU neighbor list construction
   ================================================================
   Strategy:
   - Build tiles + BVH on CPU (recursive, serial — fine for ~100s of tiles)
   - Copy tiles, BVH, pool, active_indices to SharedSpace
   - Pass 1: Kokkos::parallel_for counting neighbors per particle
   - Exclusive prefix scan → CSR offsets
   - Pass 2: Kokkos::parallel_for filling neighbor indices
   ================================================================ */

/* Structs and build/free functions are in mesh/gpu_neighbor_list.h/.cc,
   shared with the symmetric neighbor list build in accel.cc. */
#include "../mesh/gpu_neighbor_list.h"

#ifdef TRANSPORT_SUBCYCLE

/* ================================================================
   Transport sub-step GPU-resident evaluator (core/transport_subcycle.cc)
   ----------------------------------------------------------------
   Single-owner substep-scoped device workspace:
     - Persistent device CSR (d_offsets, d_neighbors, d_active) uploaded once
       per topology and reused across all sub-steps of the step; supports
       non-owning prefix views for TRANSPORT_SUBCYCLE_CELL_LEVELS and
       TransportGradientsSpec.
     - Optional substep-scoped HBM read-only mirror of P/CellP on coherent
       system-memory GPUs, gated by the same active-fraction and pair-density
       criteria as run_mode_a so small/medium active sets stay strictly
       O(N_active) with zero whole-array copies.
     - Team-row-reduced pair kernel accumulating ONLY transport rates into a
       compact TransportSubstepAccum and writing directly to CellP[ii] (plus
       radiation-pressure work / CR streaming-loss restoration), eliminating
       per-substep hydro_data_out staging, D2H copies, host serial scatter,
       host serial zeroing, and redundant no-op wakeup sweeps.
   ================================================================ */

namespace {

struct alignas(16) TsubCopy16 { uint64_t a, b; };

template <typename T>
struct TsubStreamCopyFunctor {
    T       *dst;
    const T *src;
    KOKKOS_INLINE_FUNCTION void operator()(const size_t i) const { dst[i] = src[i]; }
};

static inline void tsub_stream_copy_hbm(void *dst, const void *src, size_t nbytes)
{
    if(nbytes == 0) {return;}
    const uintptr_t align_mask =
        (reinterpret_cast<uintptr_t>(dst) |
         reinterpret_cast<uintptr_t>(src) |
         static_cast<uintptr_t>(nbytes));
    if((align_mask & 15u) == 0u) {
        Kokkos::parallel_for("tsub_hbm_copy16",
            Kokkos::RangePolicy<size_t>(0, nbytes >> 4),
            TsubStreamCopyFunctor<TsubCopy16>{
                static_cast<TsubCopy16 *>(dst),
                static_cast<const TsubCopy16 *>(src)});
    } else if((align_mask & 7u) == 0u) {
        Kokkos::parallel_for("tsub_hbm_copy8",
            Kokkos::RangePolicy<size_t>(0, nbytes >> 3),
            TsubStreamCopyFunctor<uint64_t>{
                static_cast<uint64_t *>(dst),
                static_cast<const uint64_t *>(src)});
    } else {
        Kokkos::parallel_for("tsub_hbm_copy1",
            Kokkos::RangePolicy<size_t>(0, nbytes),
            TsubStreamCopyFunctor<unsigned char>{
                static_cast<unsigned char *>(dst),
                static_cast<const unsigned char *>(src)});
    }
}

struct TransportSubstepAccum {
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
    MyFloat Dt_Rad_E_gamma[N_RT_FREQ_BINS];
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    Vec3<MyFloat> Dt_Rad_Flux[N_RT_FREQ_BINS];
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
    MyFloat Dt_Rad_E_gamma_T_weighted_IR;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_INTENSITIES)
    MyFloat Dt_Rad_Intensity[N_RT_FREQ_BINS][N_RT_INTENSITY_BINS];
#endif
#ifdef COSMIC_RAY_FLUID
    MyDouble DtCosmicRayEnergy[N_CR_PARTICLE_BINS];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
    MyDouble DtCosmicRay_Number_in_Bin[N_CR_PARTICLE_BINS];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    MyDouble DtCosmicRayAlfvenEnergy[N_CR_PARTICLE_BINS][2];
#endif
#endif
    int _nonempty_pad;
};

KOKKOS_INLINE_FUNCTION void tsub_accum_zero(TransportSubstepAccum &a)
{
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {a.Dt_Rad_E_gamma[kf] = 0;}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {a.Dt_Rad_Flux[kf] = {};}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
    a.Dt_Rad_E_gamma_T_weighted_IR = 0;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_INTENSITIES)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++)
        for(int kd = 0; kd < N_RT_INTENSITY_BINS; kd++) {a.Dt_Rad_Intensity[kf][kd] = 0;}
#endif
#ifdef COSMIC_RAY_FLUID
    for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) {
        a.DtCosmicRayEnergy[kb] = 0;
#if defined(CRFLUID_EVOLVE_SPECTRUM)
        a.DtCosmicRay_Number_in_Bin[kb] = 0;
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        a.DtCosmicRayAlfvenEnergy[kb][0] = 0;
        a.DtCosmicRayAlfvenEnergy[kb][1] = 0;
#endif
    }
#endif
    a._nonempty_pad = 0;
}

KOKKOS_INLINE_FUNCTION void tsub_accum_add_out(TransportSubstepAccum &dst, const struct hydro_data_out &src)
{
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {dst.Dt_Rad_E_gamma[kf] += src.Dt_Rad_E_gamma[kf];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {dst.Dt_Rad_Flux[kf] += src.Dt_Rad_Flux[kf];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
    dst.Dt_Rad_E_gamma_T_weighted_IR += src.Dt_Rad_E_gamma_T_weighted_IR;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_INTENSITIES)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++)
        for(int kd = 0; kd < N_RT_INTENSITY_BINS; kd++) {dst.Dt_Rad_Intensity[kf][kd] += src.Dt_Rad_Intensity[kf][kd];}
#endif
#ifdef COSMIC_RAY_FLUID
    for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) {
        dst.DtCosmicRayEnergy[kb] += src.DtCosmicRayEnergy[kb];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
        dst.DtCosmicRay_Number_in_Bin[kb] += src.DtCosmicRay_Number_in_Bin[kb];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        dst.DtCosmicRayAlfvenEnergy[kb][0] += src.DtCosmicRayAlfvenEnergy[kb][0];
        dst.DtCosmicRayAlfvenEnergy[kb][1] += src.DtCosmicRayAlfvenEnergy[kb][1];
#endif
    }
#endif
    (void)dst; (void)src;
}

KOKKOS_INLINE_FUNCTION void tsub_accum_merge(TransportSubstepAccum &dst, const TransportSubstepAccum &src)
{
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {dst.Dt_Rad_E_gamma[kf] += src.Dt_Rad_E_gamma[kf];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {dst.Dt_Rad_Flux[kf] += src.Dt_Rad_Flux[kf];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
    dst.Dt_Rad_E_gamma_T_weighted_IR += src.Dt_Rad_E_gamma_T_weighted_IR;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_INTENSITIES)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++)
        for(int kd = 0; kd < N_RT_INTENSITY_BINS; kd++) {dst.Dt_Rad_Intensity[kf][kd] += src.Dt_Rad_Intensity[kf][kd];}
#endif
#ifdef COSMIC_RAY_FLUID
    for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) {
        dst.DtCosmicRayEnergy[kb] += src.DtCosmicRayEnergy[kb];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
        dst.DtCosmicRay_Number_in_Bin[kb] += src.DtCosmicRay_Number_in_Bin[kb];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        dst.DtCosmicRayAlfvenEnergy[kb][0] += src.DtCosmicRayAlfvenEnergy[kb][0];
        dst.DtCosmicRayAlfvenEnergy[kb][1] += src.DtCosmicRayAlfvenEnergy[kb][1];
#endif
    }
#endif
    (void)dst; (void)src;
}

KOKKOS_INLINE_FUNCTION void tsub_accum_write_cell(struct gas_cell_data &cell, const TransportSubstepAccum &acc)
{
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
        MyFloat val = acc.Dt_Rad_E_gamma[kf];
#ifdef RT_RAD_PRESSURE_FORCES
        val += cell.Dt_Rad_E_gamma_Work[kf];
#endif
        cell.Dt_Rad_E_gamma[kf] = val;
    }
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {cell.Dt_Rad_Flux[kf] = acc.Dt_Rad_Flux[kf];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_INFRARED)
    cell.Dt_Rad_E_gamma_T_weighted_IR = acc.Dt_Rad_E_gamma_T_weighted_IR;
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_INTENSITIES)
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++)
        for(int kd = 0; kd < N_RT_INTENSITY_BINS; kd++) {cell.Dt_Rad_Intensity[kf][kd] = acc.Dt_Rad_Intensity[kf][kd];}
#endif
#ifdef COSMIC_RAY_FLUID
    for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) {
        MyDouble cr_e = acc.DtCosmicRayEnergy[kb];
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
        cr_e += cell.DtCosmicRayEnergy_StreamingLoss[kb];
#endif
        cell.DtCosmicRayEnergy[kb] = cr_e;
#if defined(CRFLUID_EVOLVE_SPECTRUM)
        cell.DtCosmicRay_Number_in_Bin[kb] = acc.DtCosmicRay_Number_in_Bin[kb];
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        cell.DtCosmicRayAlfvenEnergy[kb][0] = acc.DtCosmicRayAlfvenEnergy[kb][0];
        cell.DtCosmicRayAlfvenEnergy[kb][1] = acc.DtCosmicRayAlfvenEnergy[kb][1];
#endif
    }
#endif
    (void)cell; (void)acc;
}

struct TransportAccumReducer {
    using reducer          = TransportAccumReducer;
    using value_type       = TransportSubstepAccum;
    using result_view_type = Kokkos::View<value_type, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    static_assert((sizeof(value_type) % sizeof(int)) == 0,
                  "TransportSubstepAccum must be a whole number of int-sized pieces for device team reduction");

    KOKKOS_INLINE_FUNCTION explicit TransportAccumReducer(value_type &v) : m_value(v) {}
    KOKKOS_INLINE_FUNCTION void join(value_type &dst, const value_type &src) const {tsub_accum_merge(dst, src);}
    KOKKOS_INLINE_FUNCTION void init(value_type &v) const {tsub_accum_zero(v);}
    KOKKOS_INLINE_FUNCTION value_type &reference() const {return m_value;}
    KOKKOS_INLINE_FUNCTION result_view_type view() const {return result_view_type(&m_value);}
    KOKKOS_INLINE_FUNCTION bool references_scalar() const {return true;}
private:
    value_type &m_value;
};

struct TransportSubstepGpuState {
    int64_t *d_offsets       = nullptr;
    int     *d_neighbors     = nullptr;
    int     *d_active        = nullptr;
    int     *d_TimeBinActive = nullptr;
    int     *d_NeedToWakeup  = nullptr;
    size_t   cap_act         = 0;
    size_t   cap_pairs       = 0;
    int      num_active      = 0;
    int64_t  total_pairs     = 0;
    int      valid           = 0;

    struct particle_data *d_P_hbm     = nullptr;
    struct gas_cell_data *d_CellP_hbm = nullptr;
    size_t   hbm_cap_p                = 0;
    size_t   hbm_cap_c                = 0;
    int      hbm_num_total            = 0;
    int      hbm_n_local_gas          = 0;
    int      hbm_num_local            = 0;
    int      hbm_copy_contiguous      = 0;
    int      hbm_p_valid              = 0;
    int      hbm_hole_checked         = 0;
    int      hbm_hole_ok              = 0;
};

static TransportSubstepGpuState g_tsub_gpu;

static void tsub_hbm_release(void)
{
    if(g_tsub_gpu.d_CellP_hbm) {gizmo_gpu_free_device(g_tsub_gpu.d_CellP_hbm); g_tsub_gpu.d_CellP_hbm = nullptr;}
    if(g_tsub_gpu.d_P_hbm)     {gizmo_gpu_free_device(g_tsub_gpu.d_P_hbm);     g_tsub_gpu.d_P_hbm     = nullptr;}
    g_tsub_gpu.hbm_cap_p = 0;
    g_tsub_gpu.hbm_cap_c = 0;
    g_tsub_gpu.hbm_num_total = 0;
    g_tsub_gpu.hbm_n_local_gas = 0;
    g_tsub_gpu.hbm_num_local = 0;
    g_tsub_gpu.hbm_copy_contiguous = 0;
    g_tsub_gpu.hbm_p_valid = 0;
    g_tsub_gpu.hbm_hole_checked = 0;
    g_tsub_gpu.hbm_hole_ok = 0;
}

static void tsub_csr_release(void)
{
    if(g_tsub_gpu.d_offsets)       {gizmo_gpu_free_device(g_tsub_gpu.d_offsets);   g_tsub_gpu.d_offsets   = nullptr;}
    if(g_tsub_gpu.d_neighbors)     {gizmo_gpu_free_device(g_tsub_gpu.d_neighbors); g_tsub_gpu.d_neighbors = nullptr;}
    if(g_tsub_gpu.d_active)        {gizmo_gpu_free_device(g_tsub_gpu.d_active);    g_tsub_gpu.d_active    = nullptr;}
    if(g_tsub_gpu.d_TimeBinActive) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_tsub_gpu.d_TimeBinActive); g_tsub_gpu.d_TimeBinActive = nullptr;}
    if(g_tsub_gpu.d_NeedToWakeup)  {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_tsub_gpu.d_NeedToWakeup);  g_tsub_gpu.d_NeedToWakeup  = nullptr;}
    g_tsub_gpu.cap_act     = 0;
    g_tsub_gpu.cap_pairs   = 0;
    g_tsub_gpu.num_active  = 0;
    g_tsub_gpu.total_pairs = 0;
    g_tsub_gpu.valid       = 0;
}

static int tsub_ensure_csr_uploaded(int full_num_active, const int *active_indices_host,
                                    const int64_t *csr_offsets_host, const int *csr_neighbors_host,
                                    int64_t full_total_pairs)
{
    if(!g_tsub_gpu.d_TimeBinActive) {
        g_tsub_gpu.d_TimeBinActive = (int *) gizmo_gpu_alloc_shared((size_t)TIMEBINS * sizeof(int), "tsub_timebin");
    }
    if(!g_tsub_gpu.d_NeedToWakeup) {
        g_tsub_gpu.d_NeedToWakeup = (int *) gizmo_gpu_alloc_shared(sizeof(int), "tsub_wakeup");
    }
    if(!g_tsub_gpu.d_TimeBinActive || !g_tsub_gpu.d_NeedToWakeup) {return 0;}

    if(g_tsub_gpu.valid && g_tsub_gpu.num_active == full_num_active && g_tsub_gpu.total_pairs == full_total_pairs) {
        return 1;
    }

    const size_t need_act   = (size_t)(full_num_active > 0 ? full_num_active : 1);
    const size_t need_pairs = (size_t)(full_total_pairs > 0 ? full_total_pairs : 1);
    if(need_act > g_tsub_gpu.cap_act || need_pairs > g_tsub_gpu.cap_pairs) {
        if(g_tsub_gpu.d_offsets)   {gizmo_gpu_free_device(g_tsub_gpu.d_offsets);   g_tsub_gpu.d_offsets   = nullptr;}
        if(g_tsub_gpu.d_neighbors) {gizmo_gpu_free_device(g_tsub_gpu.d_neighbors); g_tsub_gpu.d_neighbors = nullptr;}
        if(g_tsub_gpu.d_active)    {gizmo_gpu_free_device(g_tsub_gpu.d_active);    g_tsub_gpu.d_active    = nullptr;}
        g_tsub_gpu.cap_act = g_tsub_gpu.cap_pairs = 0;

        g_tsub_gpu.d_offsets   = (int64_t *) gizmo_gpu_alloc_device((need_act + 1) * sizeof(int64_t), "tsub_csr_offsets");
        g_tsub_gpu.d_neighbors = (int *)     gizmo_gpu_alloc_device(need_pairs * sizeof(int),        "tsub_csr_neighbors");
        g_tsub_gpu.d_active    = (int *)     gizmo_gpu_alloc_device(need_act * sizeof(int),          "tsub_csr_active");
        if(!g_tsub_gpu.d_offsets || !g_tsub_gpu.d_neighbors || !g_tsub_gpu.d_active) {
            tsub_csr_release();
            return 0;
        }
        g_tsub_gpu.cap_act   = need_act;
        g_tsub_gpu.cap_pairs = need_pairs;
    }

    using HostI64 = Kokkos::View<const int64_t *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using DevI64  = Kokkos::View<int64_t *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using HostI32 = Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using DevI32  = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    Kokkos::deep_copy(DevI64(g_tsub_gpu.d_offsets, (size_t)full_num_active + 1),
                      HostI64(csr_offsets_host, (size_t)full_num_active + 1));
    if(full_num_active > 0) {
        Kokkos::deep_copy(DevI32(g_tsub_gpu.d_active, (size_t)full_num_active),
                          HostI32(active_indices_host, (size_t)full_num_active));
    }
    if(full_total_pairs > 0) {
        Kokkos::deep_copy(DevI32(g_tsub_gpu.d_neighbors, (size_t)full_total_pairs),
                          HostI32(csr_neighbors_host, (size_t)full_total_pairs));
    }
    g_tsub_gpu.num_active       = full_num_active;
    g_tsub_gpu.total_pairs      = full_total_pairs;
    g_tsub_gpu.valid            = 1;
    g_tsub_gpu.hbm_p_valid      = 0;
    g_tsub_gpu.hbm_hole_checked = 0;
    g_tsub_gpu.hbm_hole_ok      = 0;
    return 1;
}

KOKKOS_INLINE_FUNCTION void tsub_load_active_in(int ii, int aa,
                                                struct particle_data *kp,
                                                struct gas_cell_data *kc,
                                                const struct transport_level_rows &klevels,
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
                                                const double *ismdc, int ismdc_n,
#endif
                                                struct hydro_data_in &local)
{
    memset(&local, 0, sizeof(local));
    local.Pos = kp[ii].Pos;
    local.Vel = kc[ii].VelPred;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    local.ParticleVel = kc[ii].ParticleVel;
#endif
    local.KernelRadius = kp[ii].KernelRadius;
    local.Mass = kp[ii].Mass;
    local.Density = kc[ii].Density;
    local.Pressure = kc[ii].Pressure;
    local.ConditionNumber = kc[ii].ConditionNumber;
#ifdef MHD_CONSTRAINED_GRADIENT
    if(kc[ii].FlagForConstrainedGradients == 0) {local.ConditionNumber *= -1;}
#endif
    local.FaceClosureError = kc[ii].FaceClosureError;
    local.InternalEnergyPred = kc[ii].InternalEnergyPred;
    local.SoundSpeed = kc[ii].effective_soundspeed();
    local.dt_hydrostep_i = get_particle_timestep_in_physical(ii, kp);
    local.dt_hydrostep_i *= (double)transport_level_span_of_row(klevels, aa);
    local.DrkernNgbFactor = kp[ii].DrkernNgbFactor;
#ifdef EOS_ANEOS
    local.Temperature = kc[ii].Temperature;
#endif
    local.Gradients.Density = kc[ii].Gradients.Density;
    local.Gradients.Pressure = kc[ii].Gradients.Pressure;
    local.Gradients.Velocity = kc[ii].Gradients.Velocity;
    local.NV_T = kc[ii].NV_T;
    local.TimeBin = kp[ii].TimeBin;
#ifdef MAGNETIC
    local.BPred = kc[ii].Bfield();
    local.Gradients.B = kc[ii].Gradients.B;
#ifdef MHD_BATTERY_MECHANISMS
#if (MHD_BATTERY_MECHANISMS & 1)
    local.Gradients.ElectronNumberDensity = kc[ii].Gradients.ElectronNumberDensity;
    local.Gradients.ElectronTemperature = kc[ii].Gradients.ElectronTemperature;
#endif
#endif
#ifdef DIVBCLEANING_DEDNER
    local.PhiPred = kc[ii].PhiPred / kp[ii].Mass;
    local.Gradients.Phi = kc[ii].Gradients.Phi;
#endif
#ifdef MHD_MODIFIED_GRADIENT
    local.MG_cgcoeff = kc[ii].MG_cgcoeff;
    local.MG_piece_token = kc[ii].MG_piece_token;
    local.MG_envelope = kc[ii].MG_envelope;
#endif
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
    local.Gradients.InternalEnergy = kc[ii].Gradients.InternalEnergy;
#endif
#ifdef DOGRAD_SOUNDSPEED
    local.Gradients.SoundSpeed = kc[ii].Gradients.SoundSpeed;
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {local.Metallicity[k] = kp[ii].Metallicity[k];}
#endif
#ifdef COSMIC_RAY_FLUID
    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {local.CosmicRayPressure[k] = Get_Gas_CosmicRayPressure(ii, k, kc);}
#endif
#ifdef CONDUCTION
    local.Kappa_Conduction = kc[ii].Kappa_Conduction;
#endif
#ifdef VISCOSITY
    local.Eta_ShearViscosity = kc[ii].Eta_ShearViscosity;
    local.Zeta_BulkViscosity = kc[ii].Zeta_BulkViscosity;
#endif
#ifdef TURB_DIFFUSION
    local.TD_DiffCoeff = kc[ii].TD_DiffCoeff;
#endif
#if defined(KERNEL_CRK_FACES)
    for(int k = 0; k < 16; k++) {local.Tensor_CRK_Face_Corrections[k] = kc[ii].Tensor_CRK_Face_Corrections[k];}
#endif
#ifdef HYDRO_SPH
    local.DrkernHydroSumFactor = kc[ii].DrkernHydroSumFactor;
#if defined(SPHAV_CD10_VISCOSITY_SWITCH)
    local.alpha = kc[ii].alpha_limiter * kc[ii].alpha;
#else
    local.alpha = kc[ii].alpha_limiter;
#endif
#endif
#ifdef HYDRO_PRESSURE_SPH
    local.EgyWtRho = kc[ii].EgyWtDensity;
#endif
#ifdef MHD_NON_IDEAL
    local.Eta_MHD_OhmicResistivity_Coeff = kc[ii].Eta_MHD_OhmicResistivity_Coeff;
    local.Eta_MHD_HallEffect_Coeff = kc[ii].Eta_MHD_HallEffect_Coeff;
    local.Eta_MHD_AmbiPolarDiffusion_Coeff = kc[ii].Eta_MHD_AmbiPolarDiffusion_Coeff;
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    local.NonIdealMHDFlux = kc[ii].NonIdealMHDFluxPred;
#endif
#endif
#if defined(SPH_TP12_ARTIFICIAL_RESISTIVITY)
    local.Balpha = kc[ii].Balpha;
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {local.Gradients.Metallicity[k] = kc[ii].Gradients.Metallicity[k];}
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
    for(int ki = 0; ki < ismdc_n; ki++) {local.Metallicity[ISMDUSTCHEM_SPECIES_OFFSET_IN_METALLICITY + ki] = ismdc[aa * ismdc_n + ki];}
#endif
#ifdef CHIMES_TURB_DIFF_IONS
    for(int k = 0; k < All.ChimesNumSpecies; k++) {local.ChimesNIons[k] = kc[ii].ChimesNIons[k];}
#endif
#if defined(RT_SOLVER_EXPLICIT) && defined(RT_COMPGRAD_EDDINGTON_TENSOR) && (N_RT_FREQ_BINS > 0)
    for(int k = 0; k < N_RT_FREQ_BINS; k++) {local.Gradients.Rad_E_gamma_ET[k] = kc[ii].Gradients.Rad_E_gamma_ET[k];}
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
        for(int k2 = 0; k2 < 3; k2++) {local.Gradients.Rad_E_gamma_Grad[k][k2] = kc[ii].Gradients.Rad_E_gamma_Grad[k][k2];}
        for(int k2 = 0; k2 < 3; k2++) {for(int k3 = 0; k3 < 3; k3++) {local.Gradients.Rad_Flux_Grad[k][k2][k3] = kc[ii].Gradients.Rad_Flux_Grad[k][k2][k3];}}
    }
#endif
#ifdef RT_SOLVER_EXPLICIT
    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
        local.Rad_E_gamma[k] = kc[ii].Rad_E_gamma_Pred[k];
        local.Rad_Kappa[k] = kc[ii].Rad_Kappa[k];
        local.RT_DiffusionCoeff[k] = rt_diffusion_coefficient(ii, k, kc);
#if defined(RT_EVOLVE_FLUX) || defined(HYDRO_SPH)
        local.ET[k] = kc[ii].ET[k];
#endif
#ifdef RT_EVOLVE_FLUX
        local.Rad_Flux[k] = kc[ii].Rad_Flux_Pred[k];
#endif
#if defined(RT_EVOLVE_INTENSITIES)
        for(int k2 = 0; k2 < N_RT_INTENSITY_BINS; k2++) {local.Rad_Intensity_Pred[k][k2] = kc[ii].Rad_Intensity_Pred[k][k2];}
#endif
    }
#ifdef RT_INFRARED
    local.Radiation_Temperature = kc[ii].Radiation_Temperature;
#endif
#endif
#ifdef COSMIC_RAY_FLUID
    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
        local.CosmicRayDiffusionCoeff[k] = kc[ii].CosmicRayDiffusionCoeff[k];
        local.CosmicRayFlux[k] = kc[ii].CosmicRayFluxPred[k];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        for(int k2 = 0; k2 < 2; k2++) {local.CosmicRayAlfvenEnergy[k][k2] = kc[ii].CosmicRayAlfvenEnergyPred[k][k2];}
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
        local.CR_number_to_energy_ratio[k] = kc[ii].CosmicRay_Number_in_Bin[k] / (kc[ii].CosmicRayEnergy[k] + MIN_REAL_NUMBER);
        local.CR_number_to_energy_ratio[k] *= kc[ii].Flux_Number_to_Energy_Correction_Factor[k];
#endif
    }
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
    local.CompositionType = kc[ii].CompositionType;
#endif
#ifdef EOS_ELASTIC
    for(int k = 0; k < 3; k++) {for(int k2 = 0; k2 < 3; k2++) {local.Elastic_Stress_Tensor[k][k2] = kc[ii].Elastic_Stress_Tensor_Pred[k][k2];}}
    local.RecentYieldMemory = kc[ii].RecentYieldMemory;
#ifdef EOS_ELASTIC_MELT
    local.StrengthFraction = kc[ii].StrengthFractionPred;
#endif
#endif
#if defined(EOS_DAMAGE_POROSITY) && ((EOS_DAMAGE_POROSITY) & 1)
    local.Damage = kc[ii].Damage;
#endif
#ifdef GALSF_SUBGRID_WINDS
    local.DelayTime = kc[ii].DelayTime;
#endif
}

struct TransportTeamKernel {
    using TeamMember = typename Kokkos::TeamPolicy<>::member_type;

    const int64_t        *offsets;
    const int            *neighbors;
    const int            *active;
    struct particle_data *kp_read;
    struct gas_cell_data *kc_read;
    struct particle_data *kp_write;
    struct gas_cell_data *kc_write;
    int                  *kTimeBinActive;
    int                  *kNeedWakeup;
    int                   kmode;
    double               *kvsig;
    struct transport_level_rows klevels;
    WakeupDirtyDeviceView kWakeupDirty;
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
    const double         *ismdc;
    int                   ismdc_n;
#endif

    KOKKOS_INLINE_FUNCTION void operator()(const TeamMember &team) const {
        const int aa = team.league_rank();
        const int ii = active[aa];
        if(kp_read[ii].Type != 0 || kp_read[ii].Mass <= 0) {return;}

        const int64_t start = offsets[aa], end = offsets[aa + 1];
        const int row_len = (end > start) ? (int)(end - start) : 0;
        if(row_len == 0) {
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                TransportSubstepAccum zero_acc;
                tsub_accum_zero(zero_acc);
                tsub_accum_write_cell(kc_write[ii], zero_acc);
            });
            return;
        }

        struct hydro_data_in local;
        tsub_load_active_in(ii, aa, kp_read, kc_read, klevels,
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
                            ismdc, ismdc_n,
#endif
                            local);
        struct kernel_hydra kernel_base;
        memset(&kernel_base, 0, sizeof(kernel_base));
        kernel_base.h_i = local.KernelRadius;
        kernel_base.sound_i = local.SoundSpeed;
        kernel_base.spec_egy_u_i = local.InternalEnergyPred;
#ifdef MAGNETIC
        {
            double fac_magnetic_pressure_loc = 1.0 / All.cf_atime;
            kernel_base.b2_i = local.BPred.norm_sq();
            kernel_base.alfven2_i = kernel_base.b2_i * fac_magnetic_pressure_loc / local.Density;
            kernel_base.alfven2_i = DMIN(kernel_base.alfven2_i, 1000. * kernel_base.sound_i * kernel_base.sound_i);
        }
#endif

        TransportSubstepAccum row_acc;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, row_len),
            [&](int nn, TransportSubstepAccum &lane_acc) {
                const int64_t idx = start + (int64_t)nn;
                const int j = neighbors[idx];
#ifdef HYDRO_MULTIFLUID
                if(!same_lagrangian_fluid_id(kp_read[ii].FluidType, kp_read[j].FluidType)) {return;}
#endif
                struct hydro_data_out out_pair;
                memset(&out_pair, 0, sizeof(out_pair));
                out_pair.MaxSignalVel = kernel_base.sound_i;
                struct kernel_hydra kernel = kernel_base;
                struct Conserved_var_Riemann Fluxes;
                if(kmode == HYDRO_PAIR_SUBSTEP_LATER) {
#ifdef COSMIC_RAY_FLUID
                    for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
                        Fluxes.CosmicRayPressure[k] = 0;
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                        Fluxes.CosmicRayAlfvenEnergy[k][0] = 0;
                        Fluxes.CosmicRayAlfvenEnergy[k][1] = 0;
#endif
                    }
#endif
                } else {
                    memset(&Fluxes, 0, sizeof(Fluxes));
                }
                hydro_accumulate_neighbor(local, out_pair, kernel, Fluxes, j,
                                          local.dt_hydrostep_i, kp_read, kc_read,
                                          kTimeBinActive, kNeedWakeup, kWakeupDirty,
                                          kmode, kvsig ? &kvsig[idx] : nullptr, kp_write);
                tsub_accum_add_out(lane_acc, out_pair);
            },
            TransportAccumReducer(row_acc));

        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            tsub_accum_write_cell(kc_write[ii], row_acc);
        });
    }
};

} /* anonymous namespace */

void transport_subcycle_gpu_invalidate_topology(void)
{
    g_tsub_gpu.valid = 0;
    g_tsub_gpu.hbm_p_valid = 0;
    g_tsub_gpu.hbm_hole_checked = 0;
    g_tsub_gpu.hbm_hole_ok = 0;
    tsub_hbm_release();
}

void transport_subcycle_gpu_release(void)
{
    tsub_hbm_release();
    tsub_csr_release();
}

const struct gpu_neighbor_list_t *transport_subcycle_gpu_device_csr_view(int n_rows, int64_t total_pairs,
                                                                         struct gpu_neighbor_list_t *out)
{
    if(!out || !g_tsub_gpu.valid || n_rows < 0 || n_rows > g_tsub_gpu.num_active ||
       total_pairs < 0 || total_pairs > g_tsub_gpu.total_pairs) {
        return nullptr;
    }
    out->offsets     = g_tsub_gpu.d_offsets;
    out->neighbors   = g_tsub_gpu.d_neighbors;
    out->d_active    = g_tsub_gpu.d_active;
    out->num_active  = n_rows;
    out->total_pairs = total_pairs;
    return out;
}

void transport_subcycle_evaluate_gpu(struct particle_data *P_host, struct gas_cell_data *CellP_host,
                                     int num_total, int *active_indices_host, int num_active, int full_num_active,
                                     int64_t *csr_offsets_host, int *csr_neighbors_host,
                                     int64_t csr_total_pairs, int64_t full_total_pairs,
                                     int substep_mode, double *substep_vsig, struct transport_level_rows levels)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();

    gpu_particles_arena_set_site("density_gpu_hydro");
    gpu_particles_arena_acquire(num_total, P_host, CellP_host);
    struct particle_data *P_gpu = gpu_particles_arena_P();
    struct gas_cell_data *CellP_gpu = gpu_particles_arena_CellP();

    if(!tsub_ensure_csr_uploaded(full_num_active, active_indices_host, csr_offsets_host,
                                 csr_neighbors_host, full_total_pairs)) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "transport_subcycle_evaluate_gpu: could not stage persistent device CSR "
                 "(%d active, %lld pairs); transport sub-step aborted",
                 full_num_active, (long long)full_total_pairs);
        gizmo_request_controlled_stop(7714, msg, __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    if(num_active <= 0) {return;}

#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
    double *d_ismdc = nullptr;
    const int n_ismdc = NUM_ISMDUSTCHEM_PASSIVE_SCALARS;
    if(n_ismdc > 0 && num_active > 0) {
        double *ismdc_host = new double[(size_t)num_active * n_ismdc];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, num_active))
#endif
        for(int aa = 0; aa < num_active; aa++) {
            int ii = active_indices_host[aa];
            for(int ki = 0; ki < n_ismdc; ki++) {
                ismdc_host[(size_t)aa * n_ismdc + ki] =
                    return_ismdustchem_species_of_interest_for_diffusion_and_yields(
                        ii, ISMDUSTCHEM_SPECIES_OFFSET_IN_METALLICITY + ki, 0, CellP_host);
            }
        }
        const size_t d_ismdc_bytes = (size_t)num_active * n_ismdc * sizeof(double);
        d_ismdc = (double *) gizmo_gpu_alloc_shared(d_ismdc_bytes, NULL);
        if(d_ismdc) {memcpy(d_ismdc, ismdc_host, d_ismdc_bytes);}
        delete[] ismdc_host;
        if(!d_ismdc) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "transport_subcycle_evaluate_gpu: could not stage dust-chemistry diffusion "
                     "species (%.1f MB) for %d active particles",
                     (double) d_ismdc_bytes / (1024.0 * 1024.0), num_active);
            gizmo_request_controlled_stop(7714, msg, __FILE__, __LINE__, __FUNCTION__);
            return;
        }
    }
#endif

    memcpy(g_tsub_gpu.d_TimeBinActive, TimeBinActive, (size_t)TIMEBINS * sizeof(int));
    *g_tsub_gpu.d_NeedToWakeup = 0;

    struct particle_data *P_read     = P_gpu;
    struct gas_cell_data *CellP_read = CellP_gpu;

#if defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY
    /* Substep-scoped HBM read-only mirror of P/CellP, gated by the same active-fraction
     * and pair-density rules as run_mode_a so small/medium active sets stay O(N_active). */
    {
        constexpr int       TSUB_HBM_MIN_ACTIVE         = 4096;
        constexpr long long TSUB_HBM_MAX_COPY_RATIO     = 4;
        constexpr int64_t   TSUB_HBM_MIN_PAIRS_PER_COPY = 12;
        if(!gizmo_gpu_default_space_is_host() && P_gpu != nullptr && CellP_gpu != nullptr &&
           num_total > 0 && num_active >= TSUB_HBM_MIN_ACTIVE) {
            const int g_loc = ghost_get_num_local();
            const int num_local = (g_loc > 0 && g_loc <= num_total) ? g_loc : num_total;
            const int n_local_gas = (N_gas > 0) ? ((N_gas < num_local) ? N_gas : num_local) : 0;
            const int n_ghost = num_total - num_local;
            const long long n_gas_copy = (long long)n_local_gas + (long long)n_ghost;
            const size_t bytes_p = (size_t)num_total * sizeof(struct particle_data);
            const size_t bytes_c = (size_t)num_total * sizeof(struct gas_cell_data);
            const size_t need_bytes = bytes_p + bytes_c;

            if(n_gas_copy > 0 &&
               (long long)num_total <= n_gas_copy * 4LL &&
               n_gas_copy <= (long long)num_active * TSUB_HBM_MAX_COPY_RATIO &&
               csr_total_pairs >= (int64_t)n_gas_copy * TSUB_HBM_MIN_PAIRS_PER_COPY) {
                const bool copy_contiguous = (n_local_gas >= num_local) ||
                    ((n_ghost > 0 || num_total <= All.MaxPartGas) &&
                     ((long long)(num_local - n_local_gas) * 10LL <= n_gas_copy));
                if(!g_tsub_gpu.hbm_hole_checked || g_tsub_gpu.hbm_num_total != num_total ||
                   g_tsub_gpu.hbm_n_local_gas != n_local_gas || g_tsub_gpu.hbm_num_local != num_local) {
                    int hole_hit = 0;
                    if(!copy_contiguous) {
                        const int lo = n_local_gas, hi = num_local, ntot = num_total;
                        const int *act_d = g_tsub_gpu.d_active;
                        const int *ngb_d = g_tsub_gpu.d_neighbors;
                        int act_hit = 0, ngb_hit = 0;
                        Kokkos::parallel_reduce("tsub_hbm_check_act", Kokkos::RangePolicy<>(0, full_num_active),
                            KOKKOS_LAMBDA(const int a, int &bad) {
                                const int idx = act_d[a];
                                if(idx < 0 || idx >= ntot || (idx >= lo && idx < hi)) {bad = 1;}
                            }, Kokkos::Max<int>(act_hit));
                        if(act_hit <= 0 && full_total_pairs > 0) {
                            Kokkos::parallel_reduce("tsub_hbm_check_ngb", Kokkos::RangePolicy<int64_t>(0, full_total_pairs),
                                KOKKOS_LAMBDA(const int64_t nn, int &bad) {
                                    const int idx = ngb_d[nn];
                                    if(idx < 0 || idx >= ntot || (idx >= lo && idx < hi)) {bad = 1;}
                                }, Kokkos::Max<int>(ngb_hit));
                        }
                        hole_hit = (act_hit > 0 || ngb_hit > 0) ? 1 : 0;
                    }
                    g_tsub_gpu.hbm_hole_checked    = 1;
                    g_tsub_gpu.hbm_hole_ok         = hole_hit ? 0 : 1;
                    g_tsub_gpu.hbm_copy_contiguous = copy_contiguous ? 1 : 0;
                }
                if(g_tsub_gpu.hbm_hole_ok) {
                    if(g_tsub_gpu.d_P_hbm == nullptr || g_tsub_gpu.d_CellP_hbm == nullptr ||
                       g_tsub_gpu.hbm_cap_p < bytes_p || g_tsub_gpu.hbm_cap_c < bytes_c) {
                        tsub_hbm_release();
                        if(gizmo_device_has_room(need_bytes, 0.75)) {
                            g_tsub_gpu.d_P_hbm = (struct particle_data *) gizmo_gpu_alloc_device(bytes_p, "tsub_p_hbm");
                            g_tsub_gpu.d_CellP_hbm = g_tsub_gpu.d_P_hbm
                                ? (struct gas_cell_data *) gizmo_gpu_alloc_device(bytes_c, "tsub_cellp_hbm")
                                : nullptr;
                            if(g_tsub_gpu.d_P_hbm && g_tsub_gpu.d_CellP_hbm) {
                                g_tsub_gpu.hbm_cap_p = bytes_p;
                                g_tsub_gpu.hbm_cap_c = bytes_c;
                            } else {
                                tsub_hbm_release();
                            }
                        }
                    }
                    if(g_tsub_gpu.d_P_hbm && g_tsub_gpu.d_CellP_hbm) {
                        const bool p_stale = (!g_tsub_gpu.hbm_p_valid ||
                                              g_tsub_gpu.hbm_num_total != num_total ||
                                              g_tsub_gpu.hbm_n_local_gas != n_local_gas ||
                                              g_tsub_gpu.hbm_num_local != num_local);
                        if(g_tsub_gpu.hbm_copy_contiguous) {
                            if(p_stale) {tsub_stream_copy_hbm(g_tsub_gpu.d_P_hbm, P_gpu, bytes_p);}
                            tsub_stream_copy_hbm(g_tsub_gpu.d_CellP_hbm, CellP_gpu, bytes_c);
                        } else {
                            if(n_local_gas > 0) {
                                if(p_stale) {tsub_stream_copy_hbm(g_tsub_gpu.d_P_hbm, P_gpu, (size_t)n_local_gas * sizeof(struct particle_data));}
                                tsub_stream_copy_hbm(g_tsub_gpu.d_CellP_hbm, CellP_gpu, (size_t)n_local_gas * sizeof(struct gas_cell_data));
                            }
                            if(n_ghost > 0) {
                                if(p_stale) {tsub_stream_copy_hbm(g_tsub_gpu.d_P_hbm + num_local, P_gpu + num_local, (size_t)n_ghost * sizeof(struct particle_data));}
                                tsub_stream_copy_hbm(g_tsub_gpu.d_CellP_hbm + num_local, CellP_gpu + num_local, (size_t)n_ghost * sizeof(struct gas_cell_data));
                            }
                        }
                        g_tsub_gpu.hbm_num_total   = num_total;
                        g_tsub_gpu.hbm_n_local_gas = n_local_gas;
                        g_tsub_gpu.hbm_num_local   = num_local;
                        g_tsub_gpu.hbm_p_valid     = 1;
                        P_read     = g_tsub_gpu.d_P_hbm;
                        CellP_read = g_tsub_gpu.d_CellP_hbm;
                    }
                }
            }
        }
    }
#endif

    PRINT_STATUS("  GPU transport sub-step: %d active, %lld pairs", num_active, (long long)csr_total_pairs);

    {
        const int64_t *offsets = g_tsub_gpu.d_offsets;
        const int *neighbors   = g_tsub_gpu.d_neighbors;
        const int *active      = g_tsub_gpu.d_active;
        int *kTimeBinActive    = g_tsub_gpu.d_TimeBinActive;
        int *kNeedWakeup       = g_tsub_gpu.d_NeedToWakeup;
        WakeupDirtyDeviceView kWakeupDirty = wakeup_sidecar_device_view();

        /* Every row writes only CellP[ii].Dt_* rates; transport pair kernels read only
         * *_Pred / primitive fields on CellP[j], so kc_read == kc_write is race-free.
         * Guard team-reduction struct size so large RT_EVOLVE_INTENSITIES builds stay on
         * the flat per-active kernel without exceeding team scratch limits. */
        const bool use_team = (sizeof(TransportSubstepAccum) <= 512u) &&
                              (!gizmo_gpu_default_space_is_host()) &&
                              (csr_total_pairs >= (int64_t)num_active * 8LL);
        if(use_team) {
            const int64_t mean_deg = (num_active > 0) ? (csr_total_pairs / (int64_t)num_active) : 0;
            const int team_width = (mean_deg >= 24) ? 16 : 8;
            TransportTeamKernel fn{
                offsets, neighbors, active,
                P_read, CellP_read, P_gpu, CellP_gpu,
                kTimeBinActive, kNeedWakeup, substep_mode, substep_vsig, levels, kWakeupDirty
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
                , d_ismdc, n_ismdc
#endif
            };
            Kokkos::parallel_for("transport_substep_team",
                                 Kokkos::TeamPolicy<>(num_active, team_width), fn);
        } else {
            struct particle_data *kp_read  = P_read;
            struct gas_cell_data *kc_read  = CellP_read;
            struct particle_data *kp_write = P_gpu;
            struct gas_cell_data *kc_write = CellP_gpu;
            const int kmode = substep_mode;
            double *kvsig = substep_vsig;
            const struct transport_level_rows klevels = levels;
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
            const double *ismdc = d_ismdc;
            const int ismdc_n = n_ismdc;
#endif
            Kokkos::parallel_for("transport_substep_flat", num_active, KOKKOS_LAMBDA(int aa) {
                const int ii = active[aa];
                if(kp_read[ii].Type != 0 || kp_read[ii].Mass <= 0) {return;}

                struct hydro_data_in local;
                tsub_load_active_in(ii, aa, kp_read, kc_read, klevels,
#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
                                    ismdc, ismdc_n,
#endif
                                    local);

                struct hydro_data_out out;
                memset(&out, 0, sizeof(out));
                struct kernel_hydra kernel;
                memset(&kernel, 0, sizeof(kernel));
                struct Conserved_var_Riemann Fluxes;

                kernel.h_i = local.KernelRadius;
                kernel.sound_i = local.SoundSpeed;
                kernel.spec_egy_u_i = local.InternalEnergyPred;
                out.MaxSignalVel = kernel.sound_i;
#ifdef MAGNETIC
                {
                    double fac_magnetic_pressure_loc = 1.0 / All.cf_atime;
                    kernel.b2_i = local.BPred.norm_sq();
                    kernel.alfven2_i = kernel.b2_i * fac_magnetic_pressure_loc / local.Density;
                    kernel.alfven2_i = DMIN(kernel.alfven2_i, 1000. * kernel.sound_i * kernel.sound_i);
                }
#endif
                for(int64_t idx = offsets[aa]; idx < offsets[aa + 1]; idx++) {
                    const int j = neighbors[idx];
#ifdef HYDRO_MULTIFLUID
                    if(!same_lagrangian_fluid_id(kp_read[ii].FluidType, kp_read[j].FluidType)) {continue;}
#endif
                    if(kmode == HYDRO_PAIR_SUBSTEP_LATER) {
#ifdef COSMIC_RAY_FLUID
                        for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {
                            Fluxes.CosmicRayPressure[k] = 0;
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                            Fluxes.CosmicRayAlfvenEnergy[k][0] = 0;
                            Fluxes.CosmicRayAlfvenEnergy[k][1] = 0;
#endif
                        }
#endif
                    } else {
                        memset(&Fluxes, 0, sizeof(Fluxes));
                    }
                    hydro_accumulate_neighbor(local, out, kernel, Fluxes, j,
                                              local.dt_hydrostep_i, kp_read, kc_read,
                                              kTimeBinActive, kNeedWakeup, kWakeupDirty,
                                              kmode, kvsig ? &kvsig[idx] : nullptr, kp_write);
                }

                TransportSubstepAccum acc;
                tsub_accum_zero(acc);
                tsub_accum_add_out(acc, out);
                tsub_accum_write_cell(kc_write[ii], acc);
            });
        }
        Kokkos::fence();
        gizmo_gpu_check_last_error("transport_substep kernel", num_active);
    }

    if(*g_tsub_gpu.d_NeedToWakeup) {NeedToWakeupParticles_local = 1;}

    /* Only sync wakeup back if the arena uses distinct storage from host AND a wakeup occurred. */
    if(substep_mode == HYDRO_PAIR_SUBSTEP_FIRST && P_host != P_gpu && *g_tsub_gpu.d_NeedToWakeup) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, csr_total_pairs))
#endif
        for(int64_t idx = 0; idx < csr_total_pairs; idx++) {
            const int j = csr_neighbors_host[idx];
            P_host[j].wakeup = P_gpu[j].wakeup;
        }
    }

#if defined(GALSF_ISMDUSTCHEM_MODEL) && (defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME)))
    if(d_ismdc) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(d_ismdc);}
#endif
    if(P_host != P_gpu || CellP_host != CellP_gpu) {gpu_particles_arena_invalidate();}
}
#endif /* TRANSPORT_SUBCYCLE */

