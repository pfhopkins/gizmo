/* gpu_force_update.cc
 *
 * GPU replacement for force_update_tree().
 * Propagates per-particle momentum kicks (P[i].dp) through the tree via three
 * GPU-accelerated stages + host-side MPI:
 *
 *   Stage 1  bring current the nodes the kick will touch: the chains above the
 *            kicked elements (claim pass + gpu_device_node_list_bring_current), or every
 *            node (gpu_force_drift_nodes) when the update is a large fraction of
 *            the rank (TreeUpdateFullSweep_ActiveFraction).
 *   Stage 2  gpu_force_kick_kernel      — per-active-particle Father-chain walk;
 *                                         atomic-accumulates dp into Extnodes[no].dp,
 *                                         atomic-maxes vmax, sets NODEHASBEENKICKED,
 *                                         fills UVM DomainList buffer.
 *   Stage 3  force_finish_kick_nodes()  — host MPI Allgatherv and unique-node apply
 *                                         of changed domain nodes.
 *
 * Wave 65A uses device-local direct-father accumulation and bottom-up reduction.
 * The ancestor-scatter stages below remain the legacy route for other placements.
 *
 * RT_SEPARATELY_TRACK_LUMPOS: rt_get_source_luminosity() is not GPU-callable;
 * rt_source_lum_dp is pre-computed on host into a UVM buffer before kernel launch.
 * DM_SCALARFIELD_SCREENING: dp_dm is computed in-kernel (Type != 0 check).
 *
 * DomainList is allocated as SharedSpace (UVM) so the GPU kernel writes and
 * force_finish_kick_nodes reads without copies.  The global DomainList pointer
 * is temporarily redirected to the UVM buffer for the duration of the call.
 *
 * P[i].dp zeroing: the kick kernel zeros Pp[i].dp for every active particle
 * it walks.  The arena is P itself on every build, so no host pass follows.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <cstring>
#include <math.h>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_error_check.h"
#include "../system/tags.h"
#include "../mesh/mode_b_local_walker.h"
#include "../mesh/source_reach_map.h"
#include "../system/gpu_particles_arena.h"
#include "gpu_gravity_tree.h"
#include "gpu_gravtree.h"
#include "gpu_force_update.h"
#include "gpu_topology_finalize.h"      /* gizmo_gpu_place_shared */
#include "../mesh/ghost_writeback.h"   /* ghost_get_num_local: the rank's own element count */
#include "forcetree.h"
#include "pm_highres_region.h"          /* pmforce_is_particle_high_res + compute_force_softening_kernel_radius_P SSOT */
#include "../core/timestep_functions.h"   /* dilation, for the motion bound; particle_radius_growth_rate */
#define GIZMO_GPU_MIRROR_DRIFT_INLINE
#include "gpu_force_update.h"             /* SSOT canonical-mirror drift & receipt helpers */
#undef GIZMO_GPU_MIRROR_DRIFT_INLINE
#define GIZMO_TIMESTEP_CONTROL_DEVICE
#include "../core/timestep_control.h"
#undef GIZMO_TIMESTEP_CONTROL_DEVICE
#include "../domain/domain_cost_functions.h" /* domain_gas_work_weight_core for fused GPU timestep work record */
#include "ags_functions.h"                /* particle_radius_drifts_with_divergence_P */
#include "../mesh/nlr_radius_policy.h"    /* force_hmax_per_type_radius */
#include "../declarations/gpu_dispatch_templates.h"   /* gizmo_gpu_default_space_is_host */
#include "../mesh/gpu_neighbor_list.h"            /* gpu_sidx_drain_async_motion */

#if defined(GIZMO_PM_ROCFFT) && defined(KOKKOS_ENABLE_HIP) && defined(PMGRID)
#include <new>
#include <set>
#include <rocfft/rocfft.h>
namespace { static void pm_rocfft_shutdown(); }
#endif

/* Atomic max for MyFloat via 64-bit CAS (MyFloat = double in GIZMO typedefs). */
static_assert(sizeof(MyFloat) == sizeof(uint64_t),
              "gpu_atomic_max_float: MyFloat must be 64-bit");
/* Atomic max for MyGravFloat, the SoA mirror's type.
 *
 * ⛔ gpu_atomic_max_myfloat below CANNOT be reused on soa->vmax: it static_asserts
 * MyFloat is 64-bit and does a 64-bit CAS, while MyGravFloat is `float` under
 * GRAVITY_MIXED_PRECISION (typedefs.h:46) and `double` otherwise. The
 * mismatch is invisible in the default build and breaks only in that config, which
 * is exactly the kind of trap a single-config test never finds.
 *
 * Kokkos::atomic_max is used where it exists for the type; the CAS loop is the
 * portable fallback and is correct for both widths because it compares in the
 * VALUE domain, not the bit domain (vmax >= 0 always -- it is a running max of
 * |velocity| -- so no negative-float ordering hazard arises). */
KOKKOS_INLINE_FUNCTION static void
gpu_atomic_max_gravfloat(MyGravFloat* addr, MyGravFloat val)
{
    MyGravFloat old = *addr;
    while(val > old) {
        const MyGravFloat prev = Kokkos::atomic_compare_exchange(addr, old, val);
        if(prev == old) {break;}
        old = prev;
    }
}

KOKKOS_INLINE_FUNCTION static void
gpu_atomic_max_myfloat(MyFloat* addr, MyFloat val)
{
    uint64_t val_bits, old_bits;
    memcpy(&val_bits, &val, sizeof(MyFloat));
    MyFloat old = *addr;
    while(val > old) {
        memcpy(&old_bits, &old, sizeof(MyFloat));
        uint64_t prev = Kokkos::atomic_compare_exchange(
            reinterpret_cast<uint64_t*>(addr), old_bits, val_bits);
        if(prev == old_bits) break;
        memcpy(&old, &prev, sizeof(MyFloat));
    }
}

/* Persistent grow-only SharedSpace scratch for gpu_force_update_tree(), avoiding
 * per-call hipMallocManaged/hipFree stream syncs across hundreds of kick steps.
 * Released before Kokkos::finalize() via gpu_force_update_release(). */
static char  *g_force_update_scratch     = NULL;
static size_t g_force_update_scratch_cap = 0;
static char  *g_finish_kick_dev_buf      = NULL;
static size_t g_finish_kick_dev_cap      = 0;
static char  *g_gather_dev_buf           = NULL;
static size_t g_gather_dev_cap           = 0;
static MyFloat *g_hmax_per_type_host_buf = NULL;
static size_t   g_hmax_per_type_host_cap = 0;
static constexpr size_t GIZMO_FORCE_UPDATE_RETAIN_CAP = 32ULL * 1024ULL * 1024ULL;

static int *hmax_reach_stamps = nullptr;
static int hmax_reach_capacity = 0;
static int hmax_reach_stamp = 0;
static bool hmax_tested_reach = false;

/* Canonical-mirror discrete-HBM device-local scratch + pinned-host staging for hmaxupdate
 * and the four *_top_bounds helpers (zero per-call allocs and zero UVM faults on Frontier). */
static constexpr size_t GIZMO_TOP_BOUNDS_RETAIN_CAP = 8ULL * 1024ULL * 1024ULL;
static char *g_hmax_dev_scratch = nullptr;
static size_t g_hmax_dev_scratch_cap = 0;
static int *g_hmax_reach_stamps_dev = nullptr;
static int g_hmax_reach_dev_cap = 0;
static int g_hmax_reach_dev_stamp = 0;
static int *g_hmax_counters_pin = nullptr;
static int *g_hmax_domain_list_pin = nullptr;
static int g_hmax_domain_list_pin_cap = 0;
static unsigned char *g_hmax_reach_flags_pin = nullptr;
static int g_hmax_reach_flags_pin_cap = 0;
static int *g_hmax_domain_list_dev_active = nullptr;
static int g_hmax_domain_list_dev_count = 0;
static bool g_hmax_dev_mode_active = false;
static int g_hmax_dev_in_use = 0;
/* Published only after the bounded claim, raise and pack complete together. */
static constexpr int hmax_tiny_active_cap = 1024;
static constexpr int hmax_fused_claim_active_cap = 65536;
static constexpr int hmax_tiny_record_cap = 2 * hmax_tiny_active_cap;
static DomainHmaxPacked *g_hmax_tiny_records = nullptr;
static DomainHmaxPacked *g_hmax_tiny_receipt = nullptr;
static int g_hmax_tiny_count = 0;
static bool g_hmax_tiny_ready = false;
static int g_hmax_dev_packed_count = 0;
static bool g_hmax_dev_packed_ready = false;
static bool top_bounds_ensure_pin(size_t bytes);


static char *g_top_bounds_dev = nullptr;
static size_t g_top_bounds_dev_cap = 0;
static char *g_top_bounds_pin = nullptr;
static size_t g_top_bounds_pin_cap = 0;
static int *g_top_bounds_changed_dev = nullptr;
static size_t g_top_bounds_changed_cap = 0;
static int *g_top_bounds_cursor_pin = nullptr;
enum class TopBoundsAsyncKind : unsigned char { Hmax = 0, Kick = 1 };
static void *g_top_bounds_async_event = nullptr;
static bool g_top_bounds_async_pending = false;
static const char *g_top_bounds_async_label = nullptr;
static int g_top_bounds_async_count = 0;
static bool g_top_bounds_async_remote_check = false;
static bool g_top_bounds_async_modeb_dirty = false;
static integertime g_top_bounds_async_remote_ti = 0;
static TopBoundsAsyncKind g_top_bounds_async_kind = TopBoundsAsyncKind::Hmax;
static bool top_bounds_arm_async_ex(const Kokkos::DefaultExecutionSpace &exec, const char *label, int count,
                                    bool trim_oversize, bool check_remote_receipt, integertime remote_ti,
                                    bool *armed_async_out, TopBoundsAsyncKind kind);
static bool g_top_bounds_trim_deferred = false;
static void top_bounds_trim_oversize_unfenced(void);
static bool hmax_apply_top_bounds_stock_from_host(const DomainHmaxPacked *host, int count, integertime ti,
                                                  bool no_host_tree, bool allow_async);

struct RemoteHmaxReceipt {
    GpuHmaxTinyGuard drift;
    int raised, raised_overflow;
};
static_assert(alignof(RemoteHmaxReceipt) <= alignof(int) &&
              sizeof(RemoteHmaxReceipt) % sizeof(int) == 0, "remote hmax scratch stores ints");
static RemoteHmaxReceipt *remote_hmax_receipt_pin = nullptr;

struct ForceArenaPhaseGuard {
    particle_arena::DevicePhase phase;
    bool active = false;
    void begin(particle_arena::FieldMask reads, particle_arena::FieldMask writes, const char *site)
    {
        phase = particle_arena::device_begin(reads, writes, site);
        active = true;
    }
    void end()
    {
        if(active) {
            particle_arena::device_end(phase);
            active = false;
        }
    }
    ~ForceArenaPhaseGuard() { end(); }
};

int gpu_force_hmax_reach_changed(int no)
{
    const int offset = no - All.TreeNodeIndexBase;
    return hmax_tested_reach && offset >= 0 && offset < hmax_reach_capacity
        && hmax_reach_stamps && hmax_reach_stamps[offset] == hmax_reach_stamp;
}

int gpu_force_hmax_reach_changed_slot(int slot, int no)
{
    if(g_hmax_dev_mode_active) {
        return hmax_tested_reach && slot >= 0 && slot < g_hmax_domain_list_dev_count
            && g_hmax_reach_flags_pin && g_hmax_reach_flags_pin[slot] != 0;
    }
    return gpu_force_hmax_reach_changed(no);
}

extern "C" void gpu_force_update_hmax_scratch_release(void);
extern "C" void gpu_hmax_gather_release(void);
extern "C" int  gpu_pm_pool_trim_if_idle(void);

extern "C" int gpu_force_update_backend_is_device(void)
{
    return gizmo_gpu_default_space_is_host() ? 0 : 1;
}

/* Wave 65A scratch, owned by this translation unit and released at shutdown.
 * All counters, flags, and floating-point atomics are in device-local memory. */
template<class T> struct ForceKickDeviceBuffer {
    T *data = nullptr;
    size_t cap = 0;

    void release(bool drained = false)
    {
        if(data) {
            if(drained) {gizmo_gpu_free_device_unfenced(data);}
            else {gizmo_gpu_free_device(data);}
        }
        data = nullptr;
        cap = 0;
    }

    bool reserve(size_t count, const char *label)
    {
        if(count <= cap) {return true;}
        release();
        data = static_cast<T *>(gizmo_gpu_alloc_device(count * sizeof(T), label));
        if(!data) {return false;}
        cap = count;
        return true;
    }

    size_t bytes() const {return cap * sizeof(T);}
};

struct ForceKickChildren {
    int slot[8];
    unsigned int epoch;
};

static_assert(std::is_trivially_copyable<ForceKickClaims>::value, "sparse kick receipt must be copyable");

KOKKOS_INLINE_FUNCTION static void gpu_force_modeb_pack_mirror_node(
    ModeBHostNode &dst, const struct gpu_gravity_tree_soa_t &soa, int k)
{
    dst.center[0]  = (double) soa.center[k][0];
    dst.center[1]  = (double) soa.center[k][1];
    dst.center[2]  = (double) soa.center[k][2];
    dst.len        = (double) soa.len[k];
    dst.vmax       = (double) soa.vmax[k];
    dst.ti_current = (long long) soa.node_ti[k];
    dst.nextnode   = soa.nextnode[k];
    dst.sibling    = soa.sibling[k];
    dst.bitflags   = soa.bitflags[k];
    dst.father     = soa.father[k];
    dst.divVmax    = (double) soa.divVmax[k];
    const size_t hb = (size_t) k * 6ULL;
    for(int t = 0; t < 6; ++t) {dst.hmax_per_type[t] = (double) soa.hmax_per_type[hb + (size_t) t];}
    dst.hmax       = (double) soa.hmax[k];
}

static ModeBHostNode *gpu_force_modeb_inline_nodes_if_ready(
    const struct gpu_gravity_tree_soa_t &soa, int base, int &num_nodes_out)
{
    num_nodes_out = 0;
    constexpr bool pin_dev_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
    if constexpr (!pin_dev_ok) {return nullptr;}
    if(gizmo_gpu_default_space_is_host() || !gpu_gravity_tree_mirror_canonical() ||
       !mode_b_host_tree_has_pinned_nodes()) {return nullptr;}
    ModeBHostTreeMutableView mv{};
    if(!mode_b_host_tree_mutable_view_if_ready(&mv) || !mv.nodes ||
       mv.tree_base != base || mv.num_nodes <= 0) {return nullptr;}
    if(!soa.center || !soa.len || !soa.vmax || !soa.node_ti || !soa.nextnode ||
       !soa.sibling || !soa.bitflags || !soa.father || !soa.divVmax ||
       !soa.hmax_per_type || !soa.hmax || !soa.flag ||
       mv.num_nodes > soa.hmax_per_type_cap || mv.num_nodes > gpu_gravity_tree_capacity()) {
        return nullptr;
    }
    num_nodes_out = mv.num_nodes;
    return mv.nodes;
}

struct ForceKickModeB {
    int *counts = nullptr;
    int *full = nullptr;
    ModeBNodeKickPatch *patch = nullptr;
    unsigned char *drifted = nullptr;
    ModeBHostNode *inline_nodes = nullptr;
    int inline_num_nodes = 0;
    bool dynamic_inline = false;

    void copy_counts(const Kokkos::DefaultExecutionSpace &exec, int (&host)[2]) const
    {
        if(!counts) {return;}
        using Raw = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        Kokkos::deep_copy(exec, Kokkos::View<int *, Kokkos::HostSpace, Raw>(host, 2),
                          Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Raw>(counts, 2));
    }

    KOKKOS_INLINE_FUNCTION
    void append(int i, int node, unsigned int flags, MyFloat vmax, bool changed) const
    {
        if(!counts) {return;}
        if(drifted && drifted[i]) {
            full[Kokkos::atomic_fetch_add(&counts[0], 1)] = node;
        } else if(changed) {
            patch[Kokkos::atomic_fetch_add(&counts[1], 1)] = {node, flags, (double)vmax};
        }
    }

    KOKKOS_INLINE_FUNCTION
    void append_mirror(int i, int node, int k, const struct gpu_gravity_tree_soa_t &m,
                       unsigned int flags, MyFloat vmax, bool changed) const
    {
        if(inline_nodes) {
            if(k < 0 || k >= inline_num_nodes) {return;}
            if(drifted && drifted[i]) {
                gpu_force_modeb_pack_mirror_node(inline_nodes[k], m, k);
            } else if(changed) {
                ModeBHostNode &out = inline_nodes[k];
                out.bitflags = flags;
                out.vmax = (double) vmax;
            }
            return;
        }
        append(i, node, flags, vmax, changed);
    }
};

static ForceKickDeviceBuffer<int> kick_work;
static ForceKickDeviceBuffer<ForceKickClaims> kick_claims;
static ForceKickDeviceBuffer<TopNodeKick> kick_payload;
static ForceKickDeviceBuffer<ForceKickChildren> kick_children;
static ForceKickDeviceBuffer<DomainKickPacked> kick_send;
static ForceKickDeviceBuffer<unsigned char> kick_modeb;
#ifdef RT_SEPARATELY_TRACK_LUMPOS
static ForceKickDeviceBuffer<unsigned char> kick_rt;
#endif
static DomainKickPacked *kick_send_host = nullptr;
static size_t kick_send_host_cap = 0;
static long kick_children_generation = -1;
static unsigned int kick_claim_epoch = 0;
static ForceKickClaims *kick_claims_host = nullptr;
static constexpr int kRemoteTreeFusedLimit = 1024;
static constexpr int kModeBInlineNodeLimit = 512;
static constexpr int kDirectSendPinLimit = 2048;
static constexpr int kRemoteTreeReceiptMinLimit = 16384;
static constexpr int kRemoteTreeReceiptMaxLimit = 262144;
static char *remote_tree_input_pin = nullptr;
static int remote_tree_input_cap = 0;
static bool remote_tree_input_in_flight = false;

static bool force_kick_reserve_claims()
{
    if(!kick_claims.reserve(1, "force_kick_claims")) {return false;}
    if(!kick_claims_host) {
        kick_claims_host = static_cast<ForceKickClaims *>(
            gizmo_gpu_alloc_pinned_host(sizeof(ForceKickClaims), "force_kick_claims_host"));
    }
    return kick_claims_host != nullptr;
}

static bool remote_tree_input_ready(int n_need = kRemoteTreeReceiptMinLimit)
{
    if(remote_tree_input_in_flight) {
        gpu_top_bounds_drain_async_ex(false);
    }
    if(remote_tree_input_in_flight || n_need <= 0 || n_need > kRemoteTreeReceiptMaxLimit) {return false;}
    if(!remote_tree_input_pin || remote_tree_input_cap < n_need) {
        const int new_cap = std::min(kRemoteTreeReceiptMaxLimit,
                                     std::max(kRemoteTreeReceiptMinLimit, std::max(n_need, remote_tree_input_cap * 2)));
        const size_t bytes = (size_t)new_cap * std::max(sizeof(DomainKickPacked), sizeof(DomainHmaxPacked));
        char *next = static_cast<char *>(gizmo_gpu_alloc_pinned_host(bytes, "remote_tree_input"));
        if(!next) {return false;}
        if(remote_tree_input_pin) {gizmo_gpu_free_pinned_host(remote_tree_input_pin);}
        remote_tree_input_pin = next;
        remote_tree_input_cap = new_cap;
    }
    return remote_tree_input_pin != nullptr;
}

static void remote_tree_upload(const Kokkos::DefaultExecutionSpace &exec, void *device, size_t bytes)
{
    using Raw = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    remote_tree_input_in_flight = true;
    Kokkos::deep_copy(exec, Kokkos::View<char*, GIZMO_KOKKOS_DEVICE_SPACE, Raw>(static_cast<char *>(device), bytes),
                      Kokkos::View<const char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Raw>(remote_tree_input_pin, bytes));
}
static int kick_children_base = -1, kick_children_n = 0, kick_children_ntop = 0;
static const int *kick_children_father = nullptr;
static constexpr size_t FORCE_KICK_RETAIN_CAP = 64ULL * 1024ULL * 1024ULL;

/* Device work is fenced before the scope exits, including preflight recovery.
 * On a failed recovery fence, defer reclamation to teardown. */
struct ForceKickTrim {
    bool local;
    bool drained = true;

    ~ForceKickTrim()
    {
        if(!drained) {return;}
        if(local) {
            trim(kick_work, FORCE_KICK_RETAIN_CAP);
            trim(kick_payload, FORCE_KICK_RETAIN_CAP);
#ifdef RT_SEPARATELY_TRACK_LUMPOS
            trim(kick_rt, FORCE_KICK_RETAIN_CAP);
#endif
        }
        trim(kick_modeb, FORCE_KICK_RETAIN_CAP);
        trim(kick_send, local ? FORCE_KICK_RETAIN_CAP : GIZMO_FORCE_UPDATE_RETAIN_CAP);
    }

    template<class T> static void trim(ForceKickDeviceBuffer<T> &buf, size_t cap)
    {
        if(buf.bytes() > cap) {
            try {buf.release(/*drained=*/true);} catch(...) {}
        }
    }
};

void gpu_force_kick_trim_children(int n)
{
    if(n <= 0 || kick_children.cap > 2u * (size_t)n) {
        kick_children_generation = -1;
        kick_children.release();
    }
}

static_assert(std::is_trivially_copyable<DomainKickPacked>::value, "MPI kick record must be trivially copyable");

static struct {
    long long gpu_calls, legacy_gpu_calls, host_calls, empty_local_calls, host_lazy_refusals, stage3_gpu_calls;
    long long wave65a_attempts, wave65a_local_applies, sparse_table_miss, fused_local_calls;
#ifdef OTH_W50B_KICK_TRACE
    long long sparse_receipts, sparse_receipt_exports, sparse_receipt_retries;
#endif
    double stage1_s, drift_s, kern_a_s, kern_b_s, kern_c_s, modeb_s, stage3_apply_s, fused_local_s;
    size_t hbm_bytes;
} kick_diag;

int force_update_tree_wave65a_storage(void)
{
    return gpu_force_update_backend_is_device() && !gizmo_gpu_memory_is_host_coherent()
           && gizmo_particle_storage_device_reads_in_place();
}

void gpu_force_update_diag(bool on_gpu, bool legacy_gpu, bool host_lazy_refusal, bool empty_local)
{
    if(ThisTask != 0) {return;}
    kick_diag.gpu_calls += on_gpu;
    kick_diag.legacy_gpu_calls += legacy_gpu;
    if(!on_gpu) {
        if(empty_local) {kick_diag.empty_local_calls++;}
        else {kick_diag.host_calls++;}
    }
    kick_diag.host_lazy_refusals += host_lazy_refusal;
#ifndef OUTPUT_TIMING_BREAKDOWN
    if((kick_diag.gpu_calls + kick_diag.host_calls + kick_diag.empty_local_calls) % 100 != 0) {return;}
#endif
    printf(" ..fut_gpu_diag rank0 gpu_calls=%lld legacy_gpu_calls=%lld host_calls=%lld empty_local_calls=%lld host_lazy_refusals=%lld "
           "wave65a_attempts=%lld wave65a_local_applies=%lld sparse_table_miss=%lld fused_local_calls=%lld "
           "stage1_s=%.6f drift_s=%.6f kern_a_s=%.6f kern_b_s=%.6f kern_c_s=%.6f modeb_s=%.6f fused_local_s=%.6f "
           "stage3_gpu_calls=%lld stage3_apply_s=%.6f req_hbm_mb=%.3f\n",
           kick_diag.gpu_calls, kick_diag.legacy_gpu_calls, kick_diag.host_calls, kick_diag.empty_local_calls,
           kick_diag.host_lazy_refusals,
           kick_diag.wave65a_attempts, kick_diag.wave65a_local_applies, kick_diag.sparse_table_miss,
           kick_diag.fused_local_calls,
           kick_diag.stage1_s, kick_diag.drift_s, kick_diag.kern_a_s, kick_diag.kern_b_s,
           kick_diag.kern_c_s, kick_diag.modeb_s, kick_diag.fused_local_s, kick_diag.stage3_gpu_calls,
           kick_diag.stage3_apply_s, (double)kick_diag.hbm_bytes / 1.e6);
#ifdef OTH_W50B_KICK_TRACE
    printf("[KICK_SPARSE_RECEIPT] rank=%d receipts=%lld exports=%lld overflow_retries=%lld\n",
           ThisTask, kick_diag.sparse_receipts, kick_diag.sparse_receipt_exports, kick_diag.sparse_receipt_retries);
#endif
}

static void force_kick_hbm_high_water()
{
    size_t bytes = kick_work.bytes() + kick_payload.bytes() + kick_children.bytes()
                 + kick_send.bytes() + kick_modeb.bytes() + kick_claims.bytes();
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    bytes += kick_rt.bytes();
#endif
    kick_diag.hbm_bytes = std::max(kick_diag.hbm_bytes, bytes);
}

static bool force_kick_recover(const char *phase)
{
    bool drained = false;
    try {
        Kokkos::fence();
        drained = true;
    } catch(...) {}
    (void) gizmo_gpu_check_last_error(phase, 0, -1, false);
    return drained;
}

/* Async-safe runtime launch check: avoids touching the managed device error sentinel
 * while kernels are still in flight (required on CUDA builds with concurrentManagedAccess == 0). */
extern "C" int gpu_force_kick_peek_launch_error(const char *tag, int n)
{
#if defined(__CUDACC__)
    cudaError_t err = cudaGetLastError();
    if(err != cudaSuccess) {
        printf("[GPU] GPU kernel '%s' launch error (N=%d): runtime='%s'\n", tag, n, cudaGetErrorString(err));
        return 1;
    }
#elif defined(__HIPCC__)
    hipError_t err = hipGetLastError();
    if(err != hipSuccess) {
        printf("[GPU] GPU kernel '%s' launch error (N=%d): runtime='%s'\n", tag, n, hipGetErrorString(err));
        return 1;
    }
#else
    (void)tag; (void)n;
#endif
    return 0;
}

static void force_kick_copy_receipt(const Kokkos::DefaultExecutionSpace &exec,
                                    ForceKickModeB publication, ForceKickClaims *claims)
{
    constexpr bool kick_pin_dev_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
    ForceKickClaims *const host_dst = kick_claims_host;
    if(publication.counts) {
        const bool direct_pin = kick_pin_dev_ok && !gizmo_gpu_memory_is_host_coherent() && host_dst != nullptr;
        Kokkos::parallel_for("gpu_force_kick_pack_receipt_counts", Kokkos::RangePolicy<>(exec, 0, 1),
            KOKKOS_LAMBDA(int) {
                claims->modeb_counts[0] = publication.counts[0];
                claims->modeb_counts[1] = publication.counts[1];
                if(direct_pin) {
                    *host_dst = *claims;
                }
            });
        if(gpu_force_kick_peek_launch_error("gpu_force_kick_pack_receipt_counts", 1)) {
            throw std::runtime_error("kick receipt counter pack failed");
        }
        if(direct_pin) {return;}
    }
    using Raw = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    Kokkos::deep_copy(exec, Kokkos::View<char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Raw>(
                          reinterpret_cast<char *>(kick_claims_host), sizeof(ForceKickClaims)),
                      Kokkos::View<const char*, GIZMO_KOKKOS_DEVICE_SPACE, Raw>(
                          reinterpret_cast<const char *>(claims), sizeof(ForceKickClaims)));
}

using FusedReceiptTeamPolicy = Kokkos::TeamPolicy<Kokkos::LaunchBounds<128, 1>>;
static constexpr int kFusedReceiptTeamSize = 128;
static constexpr int kFusedLocalKickMaxActive = 128;
static constexpr int kFusedLocalHmaxMaxActive = 256;

KOKKOS_INLINE_FUNCTION static ForceKickClaims
force_kick_load_claims_atomic(const ForceKickClaims *src, const int *modeb_counts_dev)
{
    ForceKickClaims out{};
    out.count        = Kokkos::atomic_load(&src->count);
    out.top_count    = Kokkos::atomic_load(&src->top_count);
    out.invalid      = Kokkos::atomic_load(&src->invalid);
    out.overflow     = Kokkos::atomic_load(&src->overflow);
    out.rows         = Kokkos::atomic_load(&src->rows);
    out.validated    = Kokkos::atomic_load(&src->validated);
    out.drifted      = Kokkos::atomic_load(&src->drifted);
    out.drift_failed = Kokkos::atomic_load(&src->drift_failed);
    out.modeb_inline = Kokkos::atomic_load(&src->modeb_inline);
    if(modeb_counts_dev) {
        out.modeb_counts[0] = Kokkos::atomic_load(&modeb_counts_dev[0]);
        out.modeb_counts[1] = Kokkos::atomic_load(&modeb_counts_dev[1]);
    } else {
        out.modeb_counts[0] = 0;
        out.modeb_counts[1] = 0;
    }
    return out;
}

KOKKOS_INLINE_FUNCTION static void
force_kick_publish_claims_atomic(ForceKickClaims *dev_claims, ForceKickClaims *host_dst,
                                 const int *modeb_counts_dev, bool direct_pin)
{
    const ForceKickClaims snap = force_kick_load_claims_atomic(dev_claims, modeb_counts_dev);
    dev_claims->modeb_counts[0] = snap.modeb_counts[0];
    dev_claims->modeb_counts[1] = snap.modeb_counts[1];
    if(direct_pin && host_dst) {
        *host_dst = snap;
    }
}

KOKKOS_INLINE_FUNCTION static void
hmax_publish_counters_atomic(const int *c_dev, int *c_pin, size_t nw, bool direct_pin)
{
    if(direct_pin && c_pin) {
        for(size_t w = 0; w < nw; ++w) {
            c_pin[w] = Kokkos::atomic_load(&c_dev[w]);
        }
    }
}

KOKKOS_INLINE_FUNCTION static void
hmax_publish_remote_receipt_atomic(const RemoteHmaxReceipt *src, RemoteHmaxReceipt *dst, bool direct_pin)
{
    if(direct_pin && dst) {
        RemoteHmaxReceipt snap{};
        snap.drift.count        = Kokkos::atomic_load(&src->drift.count);
        snap.drift.invalid      = Kokkos::atomic_load(&src->drift.invalid);
        snap.drift.overflow     = Kokkos::atomic_load(&src->drift.overflow);
        snap.drift.validated    = Kokkos::atomic_load(&src->drift.validated);
        snap.drift.drifted      = Kokkos::atomic_load(&src->drift.drifted);
        snap.drift.drift_failed = Kokkos::atomic_load(&src->drift.drift_failed);
        snap.raised             = Kokkos::atomic_load(&src->raised);
        snap.raised_overflow    = Kokkos::atomic_load(&src->raised_overflow);
        *dst = snap;
    }
}

static ForceKickModeB force_kick_modeb_prepare(int n, bool drift, bool zero_counts = true,
                                               bool allow_inline = false,
                                               const struct gpu_gravity_tree_soa_t *mirror = nullptr,
                                               int base = 0, bool allow_dynamic_inline = false)
{
    if(!mode_b_host_tree_has_pinned_nodes() || n == 0) {return {};}
    try {
        int inline_num = 0;
        ModeBHostNode *const inline_nodes =
            (allow_inline && mirror && (n <= kModeBInlineNodeLimit || allow_dynamic_inline))
                ? gpu_force_modeb_inline_nodes_if_ready(*mirror, base, inline_num)
                : nullptr;
        if(inline_nodes && n <= kModeBInlineNodeLimit) {
            ForceKickModeB out;
            out.inline_nodes = inline_nodes;
            out.inline_num_nodes = inline_num;
            if(drift) {
                if(!kick_modeb.reserve((size_t)n, "force_kick_modeb")) {
                    mode_b_host_tree_invalidate();
                    return {};
                }
                out.drifted = kick_modeb.data;
            }
            return out;
        }
        const size_t patch_bytes = (size_t)n * sizeof(ModeBNodeKickPatch);
        const size_t index_bytes = sizeof(int) * ((size_t)n + 2);
        if(kick_modeb.reserve(patch_bytes + index_bytes + (drift ? n : 0), "force_kick_modeb")) {
            ForceKickModeB out;
            out.patch = reinterpret_cast<ModeBNodeKickPatch *>(kick_modeb.data);
            out.counts = reinterpret_cast<int *>(kick_modeb.data + patch_bytes);
            out.full = out.counts + 2;
            if(drift) {out.drifted = kick_modeb.data + patch_bytes + index_bytes;}
            if(inline_nodes && allow_dynamic_inline) {
                out.inline_nodes = inline_nodes;
                out.inline_num_nodes = inline_num;
                out.dynamic_inline = true;
            }
            if(zero_counts) {
                using Counters = Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(), Counters(out.counts, 2), 0);
                if(gpu_force_kick_peek_launch_error("force_kick_modeb_prepare", n)) {
                    mode_b_host_tree_invalidate();
                    return {};
                }
            }
            return out;
        }
    } catch(...) {
        (void) force_kick_recover("force_kick_modeb_prepare");
    }
    mode_b_host_tree_invalidate();
    return {};
}

static void force_kick_modeb_publish(ForceKickModeB publication, const int (&counts)[2], bool sweep,
                                     const int *host_list, int n)
{
    try {
        if(!mode_b_host_tree_view_if_ready()) {return;}
        if(!mode_b_host_tree_has_pinned_nodes()) {
            /* the host-copy refresh reads the node arrays, which a retired build has not written */
            if(gpu_gravity_tree_mirror_canonical()) {if(sweep || n > 0) {mode_b_host_tree_invalidate();}}
            else if(sweep) {mode_b_host_tree_refresh_nodes_from_host();}
            else if(host_list) {mode_b_host_tree_sync_nodes(host_list, n);}
            else if(n > 0) {mode_b_host_tree_invalidate();}
        } else if(sweep) {
            mode_b_host_tree_refresh_nodes_from_device(true);
        } else if(publication.inline_nodes) {
            mode_b_host_tree_note_bound_change();
        } else if(publication.counts) {
            mode_b_host_tree_publish_unique_kicks(publication.full, counts[0], publication.patch, counts[1]);
        }
    } catch(...) {
        (void) force_kick_recover("force_kick_modeb_publish");
        mode_b_host_tree_invalidate();
    }
}

KOKKOS_INLINE_FUNCTION static void force_kick_add(TopNodeKick &dst, const TopNodeKick &src)
{
    for(int d = 0; d < 3; d++) {
        dst.dp[d] += src.dp[d];
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        dst.rt_dp[d] += src.rt_dp[d];
#endif
#ifdef DM_SCALARFIELD_SCREENING
        dst.dp_dm[d] += src.dp_dm[d];
#endif
#ifdef SINK_NODE_MOTION_TRACKED
        dst.sink_dp[d] += src.sink_dp[d];
#endif
    }
    if(dst.vmax < src.vmax) {dst.vmax = src.vmax;}
}

KOKKOS_INLINE_FUNCTION static void force_kick_apply_one(
    int i, int no, int slot, const TopNodeKick &kick, NODE *nodes, extNODE *ext,
    MyGravFloat *soa_vmax, unsigned int *soa_flags, integertime ti, ForceKickModeB publication,
    DomainKickPacked *record)
{
    auto &node = nodes[no];
    auto &ex = ext[no];
    for(int d = 0; d < 3; d++) {
        ex.dp[d] += kick.dp[d];
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        ex.rt_source_lum_dp[d] += kick.rt_dp[d];
#endif
#ifdef DM_SCALARFIELD_SCREENING
        ex.dp_dm[d] += kick.dp_dm[d];
#endif
#ifdef SINK_NODE_MOTION_TRACKED
        ex.sink_dp[d] += kick.sink_dp[d];
#endif
    }
    const unsigned int old_flags = node.u.d.bitflags;
    const unsigned int flags = old_flags | (1u << BITFLAG_NODEHASBEENKICKED);
    const bool grew = ex.vmax < kick.vmax;
    if(grew) {ex.vmax = kick.vmax;}
    node.u.d.bitflags = flags;
    ex.Ti_lastkicked = ti;
    if(soa_vmax[slot] < (MyGravFloat)ex.vmax) {soa_vmax[slot] = (MyGravFloat)ex.vmax;}
    soa_flags[slot] = flags;
    publication.append(i, no, flags, ex.vmax, grew || flags != old_flags);
    if(record) {
        record->node = no;
        for(int d = 0; d < 3; d++) {
            record->kick.dp[d] = ex.dp[d];
#ifdef RT_SEPARATELY_TRACK_LUMPOS
            record->kick.rt_dp[d] = ex.rt_source_lum_dp[d];
#endif
#ifdef DM_SCALARFIELD_SCREENING
            record->kick.dp_dm[d] = ex.dp_dm[d];
#endif
#ifdef SINK_NODE_MOTION_TRACKED
            record->kick.sink_dp[d] = ex.sink_dp[d];
#endif
        }
        record->kick.vmax = ex.vmax;
    }
}

/* force_kick_apply_one with the host AoS retired (gpu_gravity_tree_mirror_canonical): the same unique-node
 * apply, in the same order of fields, on the mirror's canonical local state -- pending momenta, vmax at the
 * AoS precision (the retirement requires MyGravFloat == MyFloat), kicked bit, last-kick time -- with no
 * node-array touch.  `k` is the local mirror slot of node `no`. */
KOKKOS_INLINE_FUNCTION static void force_kick_apply_one_mirror(
    int i, int no, int k, const TopNodeKick &kick, const struct gpu_gravity_tree_soa_t &m, integertime ti,
    ForceKickModeB publication, DomainKickPacked *record)
{
    for(int d = 0; d < 3; d++) {
        m.dp[k][d] += kick.dp[d];
#ifdef RT_SEPARATELY_TRACK_LUMPOS
        m.rt_dp[k][d] += kick.rt_dp[d];
#endif
#ifdef DM_SCALARFIELD_SCREENING
        m.dp_dm[k][d] += kick.dp_dm[d];
#endif
#ifdef SINK_NODE_MOTION_TRACKED
        m.sink_dp[k][d] += kick.sink_dp[d];
#endif
    }
    const unsigned int old_flags = m.bitflags[k];
    const unsigned int flags = old_flags | (1u << BITFLAG_NODEHASBEENKICKED);
    const bool grew = m.vmax[k] < (MyGravFloat) kick.vmax;
    if(grew) {m.vmax[k] = (MyGravFloat) kick.vmax;}
    m.bitflags[k] = flags;
    m.ti_lastkicked[k] = ti;
    publication.append_mirror(i, no, k, m, flags, (MyFloat) m.vmax[k], grew || flags != old_flags);
    if(record) {
        record->node = no;
        for(int d = 0; d < 3; d++) {
            record->kick.dp[d] = m.dp[k][d];
#ifdef RT_SEPARATELY_TRACK_LUMPOS
            record->kick.rt_dp[d] = m.rt_dp[k][d];
#endif
#ifdef DM_SCALARFIELD_SCREENING
            record->kick.dp_dm[d] = m.dp_dm[k][d];
#endif
#ifdef SINK_NODE_MOTION_TRACKED
            record->kick.sink_dp[d] = m.sink_dp[k][d];
#endif
        }
        record->kick.vmax = (MyFloat) m.vmax[k];
    }
}

static bool force_kick_device_failure(bool canonical_apply_started, const char *phase)
{
    const bool drained = force_kick_recover(phase);
    if(canonical_apply_started) {
        gizmo_request_controlled_stop(929703, phase, __FILE__, __LINE__, __FUNCTION__);
        mode_b_host_tree_invalidate();
    }
    return drained;
}

/* GPU topology writes monotonically increasing child indices. Enforcing
 * parent < child also proves that every upward chain is acyclic. Validate
 * the eight-slot bound and sort the slots once per standing topology. */
static bool force_kick_prepare_children(int base, int n, int ntop, const int *parents, const NODE *nodes,
                                        const unsigned int *mirror_flags, long generation)
{
    if(kick_children_generation == generation && kick_children_base == base && kick_children_n == n &&
       kick_children_ntop == ntop && kick_children_father == parents) {return true;}
    kick_children_generation = -1;
    gpu_force_kick_trim_children(n);
    if(!kick_children.reserve(n, "force_kick_children")) {return false;}
    auto *children = kick_children.data;
    Kokkos::parallel_for("gpu_force_kick_init_children", n, KOKKOS_LAMBDA(int k) {
        for(int j = 0; j < 8; j++) {children[k].slot[j] = -1;}
        children[k].epoch = 0;
    });
    int invalid = 0;
    Kokkos::parallel_reduce("gpu_force_kick_build_children", n, KOKKOS_LAMBDA(int k, int &bad) {
        const int f = parents[k];
        /* mirror_flags: the host AoS is retired and the mirror's flags and fathers are the canonical ones */
        const bool top = (mirror_flags ? mirror_flags[k] : nodes[base + k].u.d.bitflags) & (1u << BITFLAG_TOPLEVEL);
        if(top != (k < ntop) || (!mirror_flags && f != nodes[base + k].u.d.father) ||
           (k == 0 ? f >= 0 : (f < base || f - base >= k))) {bad |= 1; return;}
        if(k == 0) {return;}
        for(int j = 0; j < 8; j++) {
            if(Kokkos::atomic_compare_exchange(&children[f - base].slot[j], -1, k) == -1) {return;}
        }
        bad |= 1;
    }, Kokkos::BOr<int>(invalid));
    if(gizmo_gpu_check_last_error("gpu_force_kick_build_children", n, -1, false) != 0) {
        throw std::runtime_error("kick child-table build failed");
    }
    if(invalid) {return false;}

    Kokkos::parallel_for("gpu_force_kick_order_children", n, KOKKOS_LAMBDA(int k) {
        auto &c = children[k];
        for(int j = 1; j < 8 && c.slot[j] >= 0; j++) {
            const int child = c.slot[j];
            int i = j;
            for(; i > 0 && c.slot[i - 1] > child; i--) {c.slot[i] = c.slot[i - 1];}
            c.slot[i] = child;
        }
    });
    Kokkos::DefaultExecutionSpace{}.fence("gpu_force_kick_order_children");
    if(gizmo_gpu_check_last_error("gpu_force_kick_order_children", n, -1, false) != 0) {
        throw std::runtime_error("kick child-table ordering failed");
    }
    kick_claim_epoch = 0;
    kick_children_generation = generation;
    kick_children_base = base;
    kick_children_n = n;
    kick_children_ntop = ntop;
    kick_children_father = parents;
    return true;
}

/* Called with the finalized local topology, before its generation is published. */
void gpu_force_kick_prepare_treebuild()
{
    if(!force_update_tree_wave65a_storage()) {return;}
    const auto *soa = gpu_gravity_tree_soa();
    if(!Nodes || !soa || !soa->father || !soa->bitflags || Numnodestree <= 0 ||
       NTopnodes <= 0 || NTopnodes > Numnodestree || Numnodestree > gpu_gravity_tree_capacity()) {return;}
    try {
        force_kick_prepare_children(All.TreeNodeIndexBase, Numnodestree, NTopnodes, soa->father, Nodes,
                                    gpu_gravity_tree_mirror_canonical() ? soa->bitflags : nullptr,
                                    force_treebuild_generation() + 1);
    } catch(...) {
        (void)force_kick_recover("gpu_force_kick_prepare_treebuild");
    }
}

/* Per-element SSOT local kick helpers shared by stock RangePolicy and Wave 79W 1-WG fused kernels. */
KOKKOS_INLINE_FUNCTION static void
kick_claim_ancestor_one(int i, const int *ids, const int *father, const int *parents,
                        ForceKickChildren *children, int *list, int *direct,
                        int np, int base, int n, int ntop, int claim_capacity, int send_capacity,
                        unsigned int epoch, bool receipt, ForceKickClaims *claims)
{
    const int p = ids[i];
    if(p < 0 || p >= np) {Kokkos::atomic_store(&claims->invalid, 1); return;}
    const int f = father[p];
    if(f >= 0) {
        if(f < base || f - base >= n) {Kokkos::atomic_store(&claims->invalid, 1); return;}
        int k = f - base;
        while(Kokkos::atomic_exchange(&children[k].epoch, epoch) != epoch) {
            const int slot = Kokkos::atomic_fetch_add(&claims->count, 1);
            if(slot < claim_capacity) {list[slot] = base + k;}
            else {Kokkos::atomic_store(&claims->overflow, 1);}
            if(k < ntop) {
                const int top_slot = Kokkos::atomic_fetch_add(&claims->top_count, 1);
                if(top_slot < send_capacity) {direct[k] = top_slot;}
                else {Kokkos::atomic_store(&claims->overflow, 1);}
                break;
            }
            k = parents[k] - base;
        }
    }
    if(receipt) {Kokkos::atomic_inc(&claims->rows);}
}

KOKKOS_INLINE_FUNCTION static void
kick_prepare_reduction_one(int i, const int *list, int base, int ntop,
                           const ForceKickChildren *children, const int *touched,
                           bool sparse, unsigned int epoch, TopNodeKick *payload, int *pending)
{
    const int k = list[i] - base;
    payload[k] = {};
    int count = 1;
    for(int j = 0; j < 8; j++) {
        const int child = children[k].slot[j];
        if(child < 0) {break;}
        count += child >= ntop && (sparse ? children[child].epoch == epoch : touched[child]);
    }
    pending[k] = count;
}

KOKKOS_INLINE_FUNCTION static void
kick_accumulate_direct_one(int i, const int *ids, const int *father, int base,
                           const particle_data *particles, const gas_cell_data *cells,
                           const unsigned char *rt, TopNodeKick *payload)
{
    const int p = ids[i];
    const auto dp = particles[p].dp;
    const int f = father[p];
    if(f < 0) {return;}
    auto &dst = payload[f - base];
    const MyFloat vmax = particle_motion_speed_bound(p, particles, cells);
    for(int d = 0; d < 3; d++) {Kokkos::atomic_add(&dst.dp[d], dp[d]);}
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    if(rt[i]) {for(int d = 0; d < 3; d++) {Kokkos::atomic_add(&dst.rt_dp[d], dp[d]);}}
#else
    (void)rt;
#endif
#ifdef DM_SCALARFIELD_SCREENING
    if(particles[p].Type != 0) {for(int d = 0; d < 3; d++) {Kokkos::atomic_add(&dst.dp_dm[d], dp[d]);}}
#endif
#ifdef SINK_NODE_MOTION_TRACKED
    if(particles[p].Type == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES) {
        for(int d = 0; d < 3; d++) {Kokkos::atomic_add(&dst.sink_dp[d], dp[d]);}
    }
#endif
    Kokkos::atomic_max(&dst.vmax, vmax);
}

KOKKOS_INLINE_FUNCTION static void
kick_reduce_bottom_up_one(int i, const int *list, const int *parents, int base, int ntop,
                          const ForceKickChildren *children, const int *touched,
                          bool sparse, unsigned int epoch, TopNodeKick *payload, int *pending)
{
    int k = list[i] - base;
    while(Kokkos::atomic_fetch_sub(&pending[k], 1) == 1) {
        Kokkos::memory_fence();  /* Acquire the payloads published by the children. */
        auto sum = payload[k];
        for(int j = 0; j < 8; j++) {
            const int child = children[k].slot[j];
            if(child < 0) {break;}
            if(child >= ntop && (sparse ? children[child].epoch == epoch : touched[child])) {force_kick_add(sum, payload[child]);}
        }
        payload[k] = sum;
        if(k < ntop) {break;}
        Kokkos::memory_fence();  /* Publish before notifying the parent. */
        k = parents[k] - base;
    }
}

static bool force_update_tree_wave65a(const StepActiveDeviceView *previous, bool allow_receipt,
                                      bool &retry_stock)
{
    const int n = Numnodestree, ntop = NTopnodes, base = All.TreeNodeIndexBase;
    const int np = NumPart;
    const int nactive = previous ? previous->count : step_active_iteration_count();
    const integertime ti = gizmo_host_ti_current();
    const auto *soa = gpu_gravity_tree_soa();
    if(!Nodes || !Extnodes || !Father || !soa || !soa->father || !soa->vmax || !soa->bitflags ||
       n <= 0 || ntop <= 0 || ntop > n || n > gpu_gravity_tree_capacity() ||
       nactive <= 0) {return false;}

    ForceKickTrim trim{true};
    int modeb_counts[2] = {};
    bool canonical_apply_started = false;
    bool receipt = false;
    bool local_ok = false;
    const char *failure = "force kick device preflight failed";
    DomainNumChanged = 0;
    gpu_top_bounds_drain_async_ex(false);
    try {
        const double start = my_second();
        GIZMO_GPU_ENSURE_ALL_FRESH();
        NODE *nodes = Nodes;
        extNODE *ext = Extnodes;
        /* Host AoS retired: the whole update -- drift, apply, wire records -- runs on the mirror's canonical state. */
        const bool in_mirror = gpu_gravity_tree_mirror_canonical();
        const struct gpu_gravity_tree_soa_t mirror = *soa;
        const int *parents = soa->father;
        const int *father = Father;
        auto *particles = gpu_particles_arena_P();
        const auto *cells = gpu_particles_arena_CellP();
        auto *soa_vmax = soa->vmax;
        auto *soa_flags = soa->bitflags;
        const int *ids = previous ? previous->ids : step_active_device_ids();
        const auto fraction = (double)nactive / std::max(1, ghost_get_num_local());
        const bool sparse = nactive <= 512 && fraction < All.TreeUpdateFullSweep_ActiveFraction;
        const int send_capacity = sparse ? std::min(ntop, nactive) : ntop;
        if(!particles || !ids ||
           !kick_work.reserve(4u * (size_t)n, "force_kick_work") ||
           !kick_payload.reserve(n, "force_kick_payload") || !kick_send.reserve(send_capacity, "force_kick_send")) {return false;}
        if((size_t)send_capacity > kick_send_host_cap) {
            if(kick_send_host) {gizmo_gpu_free_pinned_host(kick_send_host);}
            kick_send_host = static_cast<DomainKickPacked *>(
                gizmo_gpu_alloc_pinned_host((size_t)send_capacity * sizeof(DomainKickPacked), "force_kick_send_host"));
            kick_send_host_cap = kick_send_host ? send_capacity : 0;
            if(!kick_send_host) {return false;}
        }

        const long generation = force_treebuild_generation();
        const bool children_ready = kick_children_generation == generation
                                     && kick_children_base == base && kick_children_n == n
                                     && kick_children_ntop == ntop && kick_children_father == parents;
        if(!children_ready) {
            if(sparse) {kick_diag.sparse_table_miss++;}
            if(!force_kick_prepare_children(base, n, ntop, parents, nodes,
                                            in_mirror ? soa->bitflags : nullptr, generation)) {return false;}
        }
        const bool certified = gpu_gravity_tree_nodes_current_at(ti);
        DriftKickTableView sparse_tables{};
#ifndef RT_SEPARATELY_TRACK_LUMPOS
        receipt = allow_receipt && sparse && in_mirror && previous && previous->is_discrete_device() &&
                  children_ready && kick_claim_epoch != UINT_MAX &&
                  mirror.len && mirror.node_ti && mirror.s && mirror.node_vs && mirror.hmax &&
                  gpu_force_kick_prepare_sparse_drift(sparse_tables, certified);
#else
        (void) allow_receipt;
#endif
        /* Scratch budgeted by previous rows. Deeper cuts can retry the stock sparse path. */
        constexpr int nodes_per_row_budget = 48;
        const int claim_capacity = receipt ? std::min(n, nactive * nodes_per_row_budget) : n;
        auto *children = kick_children.data;
        int *direct = kick_work.data;
        int *touched = direct + n;
        int *pending = touched + n;
        int *list = pending + n;
        auto *payload = kick_payload.data;
        int nuniq = 0, nsend = 0;
        unsigned int epoch = 0;
        const Kokkos::DefaultExecutionSpace exec;
        using Raw = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        if(sparse && !force_kick_reserve_claims()) {return false;}
        auto *claims = kick_claims.data;
        ForceArenaPhaseGuard kick_phase;
        const auto begin_kick_phase = [&]() {
            using namespace particle_arena;
            FieldMask kick_reads = fields(FG_GEOM) | fields(FG_TIMEBIN);
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || (defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)) || defined(DILATION_FOR_STELLAR_KINEMATICS_ONLY)
            kick_reads |= fields(FG_COLD_ALL);
#endif
            kick_phase.begin(kick_reads, fields(FG_GEOM), "gpu_force_update_tree_wave65a");
            particles = kick_phase.phase.p;
            cells = kick_phase.phase.cell;
        };
        const bool fused_local = receipt && !gizmo_gpu_default_space_is_host() && nactive <= kFusedLocalKickMaxActive;
        ForceKickModeB publication;
        if(receipt) {
            begin_kick_phase();
            publication = force_kick_modeb_prepare(claim_capacity, !certified, /*zero_counts=*/!fused_local,
                                                   in_mirror, &mirror, base, /*allow_dynamic_inline=*/fused_local);
        }
        if(fused_local) {
            /* receipt already requires kick_claim_epoch != UINT_MAX. */
            epoch = ++kick_claim_epoch;
            constexpr bool kick_pin_dev_ok =
                Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
            const bool direct_pin = kick_pin_dev_ok && !gizmo_gpu_memory_is_host_coherent();
            const bool direct_send_pin = direct_pin && kick_send_host != nullptr;
            DomainKickPacked *const send = direct_send_pin ? kick_send_host : kick_send.data;
            ForceKickClaims *const claims_pin = kick_claims_host;
            const double max_radius = All.MaxKernelRadius;
            const int team_sz = gizmo_gpu_default_space_is_host() ? 1 : kFusedReceiptTeamSize;
            failure = "fused local kick failed";
            canonical_apply_started = true;
            Kokkos::parallel_for("gpu_force_kick_local_fused", FusedReceiptTeamPolicy(exec, 1, team_sz),
                KOKKOS_LAMBDA(const FusedReceiptTeamPolicy::member_type &team) {
                    const int tid = team.team_rank();
                    if(tid == 0) {
                        *claims = {};
                        if(publication.counts) {publication.counts[0] = 0; publication.counts[1] = 0;}
                    }
                    Kokkos::memory_fence();
                    team.team_barrier();

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nactive), [&](int i) {
                        kick_claim_ancestor_one(i, ids, father, parents, children, list, direct,
                                                np, base, n, ntop, claim_capacity, send_capacity,
                                                epoch, true, claims);
                    });
                    Kokkos::memory_fence();
                    team.team_barrier();

                    int go = 0, nuniq_d = 0;
                    if(tid == 0) {
                        const ForceKickClaims snap = force_kick_load_claims_atomic(claims, nullptr);
                        go = snap.claimed(nactive) ? 1 : 0;
                        nuniq_d = snap.count;
                        if(!go) {force_kick_publish_claims_atomic(claims, claims_pin, nullptr, direct_pin);}
                    }
                    team.team_broadcast(go, 0);
                    team.team_broadcast(nuniq_d, 0);
                    if(!go) {return;}

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nuniq_d), [&](int i) {
                        kick_prepare_reduction_one(i, list, base, ntop, children, touched, true, epoch, payload, pending);
                    });
                    Kokkos::memory_fence();
                    team.team_barrier();

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nactive), [&](int i) {
                        kick_accumulate_direct_one(i, ids, father, base, particles, cells, nullptr, payload);
                    });
                    Kokkos::memory_fence();
                    team.team_barrier();

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nuniq_d), [&](int i) {
                        kick_reduce_bottom_up_one(i, list, parents, base, ntop, children, touched, true, epoch, payload, pending);
                    });
                    Kokkos::memory_fence();
                    team.team_barrier();

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nuniq_d), [&](int i) {
                        gpu_force_kick_sparse_validate_one(i, mirror, list, pending, base, n, ti, certified, claims);
                    });
                    Kokkos::memory_fence();
                    team.team_barrier();

                    if(tid == 0) {
                        const ForceKickClaims snap = force_kick_load_claims_atomic(claims, nullptr);
                        go = snap.ready(nactive) ? 1 : 0;
                        if(!go) {force_kick_publish_claims_atomic(claims, claims_pin, nullptr, direct_pin);}
                    }
                    team.team_broadcast(go, 0);
                    if(!go) {return;}

                    if(!certified) {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nuniq_d), [&](int i) {
                            gpu_force_kick_sparse_drift_one(i, mirror, list, base, ti, publication.drifted,
                                                            sparse_tables, max_radius, claims);
                        });
                        Kokkos::memory_fence();
                        team.team_barrier();

                        if(tid == 0) {
                            const ForceKickClaims snap = force_kick_load_claims_atomic(claims, nullptr);
                            go = (!snap.drift_failed && snap.drifted == nuniq_d) ? 1 : 0;
                            if(!go) {force_kick_publish_claims_atomic(claims, claims_pin, nullptr, direct_pin);}
                        }
                        team.team_broadcast(go, 0);
                        if(!go) {return;}
                    }

                    /* Decide ModeB inline vs patch/count using the ACTUAL device-known unique count
                     * nuniq_d (keeping the proven kModeBInlineNodeLimit = 512 PCIe scatter cap while
                     * avoiding false fallbacks when claim_capacity = 48*nactive > 512). */
                    ForceKickModeB pub_apply = publication;
                    if(pub_apply.dynamic_inline) {
                        if(nuniq_d <= kModeBInlineNodeLimit) {
                            if(tid == 0) {Kokkos::atomic_store(&claims->modeb_inline, 1);}
                        } else {
                            pub_apply.inline_nodes = nullptr;
                        }
                    }

                    const int apply_n = (nuniq_d > nactive) ? nuniq_d : nactive;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, apply_n), [&](int i) {
                        if(i < nuniq_d) {
                            const int no = list[i], k = no - base;
                            force_kick_apply_one_mirror(i, no, k, payload[k], mirror, ti, pub_apply,
                                                        k < ntop ? &send[direct[k]] : nullptr);
                        }
                        if(i < nactive) {particles[ids[i]].dp = {};}
                    });
                    Kokkos::memory_fence();
                    team.team_barrier();

                    if(tid == 0) {
                        force_kick_publish_claims_atomic(claims, claims_pin, publication.counts, direct_pin);
                    }
                });
            if(gpu_force_kick_peek_launch_error("gpu_force_kick_local_fused", nactive)) {
                throw std::runtime_error(failure);
            }
            if(!direct_send_pin && send_capacity > 0) {
                const size_t bytes = (size_t)send_capacity * sizeof(DomainKickPacked);
                Kokkos::deep_copy(exec, Kokkos::View<char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Raw>((char *)kick_send_host, bytes),
                                        Kokkos::View<const char*, GIZMO_KOKKOS_DEVICE_SPACE, Raw>((const char *)send, bytes));
            }
            if(!direct_pin) {
                Kokkos::deep_copy(exec, Kokkos::View<char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Raw>(
                                      reinterpret_cast<char *>(kick_claims_host), sizeof(ForceKickClaims)),
                                  Kokkos::View<const char*, GIZMO_KOKKOS_DEVICE_SPACE, Raw>(
                                      reinterpret_cast<const char *>(claims), sizeof(ForceKickClaims)));
            }
            exec.fence("gpu_force_kick_local_fused");
            kick_phase.end();
            if(gizmo_gpu_check_last_error("gpu_force_kick_local_fused", nactive) != 0) {throw std::runtime_error(failure);}
            const auto &completed = *kick_claims_host;
            if(!completed.ready(nactive)) {
                /* Kernel exited before drift/apply; clear canonical_apply_started only when zero mutations occurred. */
                if(completed.drifted == 0 && !completed.drift_failed) {
                    canonical_apply_started = false;
                    retry_stock = completed.overflow && !completed.invalid;
#ifdef OTH_W50B_KICK_TRACE
                    kick_diag.sparse_receipt_retries += retry_stock;
#endif
                    return false;
                }
                throw std::runtime_error("fused local kick exited inconsistently after drift");
            }
            if(completed.drift_failed || (!certified && completed.drifted != completed.count)) {
                throw std::runtime_error("fused local kick drift did not complete");
            }
            nuniq = completed.count;
            nsend = completed.top_count;
            modeb_counts[0] = completed.modeb_counts[0];
            modeb_counts[1] = completed.modeb_counts[1];
#ifdef OTH_W50B_KICK_TRACE
            kick_diag.sparse_receipts++;
            kick_diag.sparse_receipt_exports += nsend;
#endif
            kick_diag.wave65a_local_applies++;
            kick_diag.fused_local_calls++;
            if(nsend > 0) {
                std::sort(kick_send_host, kick_send_host + nsend,
                          [](const auto &a, const auto &b) {return a.node < b.node;});
            }
            DomainNumChanged = nsend;
            local_ok = true;
            const double modeb_start = my_second();
            kick_diag.fused_local_s += timediff(start, modeb_start);
            if(nuniq > 0) {
                ForceKickModeB pub_done = publication;
                if(pub_done.dynamic_inline && !completed.modeb_inline) {
                    pub_done.inline_nodes = nullptr;
                }
                force_kick_modeb_publish(pub_done, modeb_counts, false, nullptr, nuniq);
            }
            if(grav_host_tree_is_active()) {
                grav_host_tree_invalidate();
            }
            kick_diag.modeb_s += timediff(modeb_start, my_second());
        } else {
        if(sparse) {
            if(kick_claim_epoch == UINT_MAX) {
                Kokkos::parallel_for("gpu_force_kick_recycle_epochs", Kokkos::RangePolicy<>(exec, 0, n),
                                     KOKKOS_LAMBDA(int k) {children[k].epoch = 0;});
                kick_claim_epoch = 0;
            }
            epoch = ++kick_claim_epoch;
            const Kokkos::View<char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Raw> host_claims(
                reinterpret_cast<char *>(kick_claims_host), sizeof(ForceKickClaims));
            const Kokkos::View<char*, GIZMO_KOKKOS_DEVICE_SPACE, Raw> device_claims(
                reinterpret_cast<char *>(claims), sizeof(ForceKickClaims));
            /* The same pinned slot supplies the zeros and receives the counters, in stream order. */
            *kick_claims_host = {};
            Kokkos::deep_copy(exec, device_claims, host_claims);
            Kokkos::parallel_for("gpu_force_kick_claim_active_ancestors", Kokkos::RangePolicy<>(exec, 0, nactive),
                                 KOKKOS_LAMBDA(int i) {
                kick_claim_ancestor_one(i, ids, father, parents, children, list, direct,
                                        np, base, n, ntop, claim_capacity, send_capacity,
                                        epoch, receipt, claims);
            });
            if(receipt) {
                if(gpu_force_kick_peek_launch_error("gpu_force_kick_claim_active_ancestors", nactive)) {
                    throw std::runtime_error("sparse kick claim launch failed");
                }
            } else {
                Kokkos::deep_copy(exec, host_claims, device_claims);
                exec.fence("gpu_force_kick_claim_active_ancestors");
                if(gizmo_gpu_check_last_error("gpu_force_kick_claim_active_ancestors", nactive, -1, false) != 0 ||
                   kick_claims_host->invalid || kick_claims_host->overflow) {
                    throw std::runtime_error("invalid active index, direct father or sparse claim extent");
                }
                nuniq = kick_claims_host->count;
                nsend = kick_claims_host->top_count;
            }
        } else {
            Kokkos::parallel_for("gpu_force_kick_reset", n, KOKKOS_LAMBDA(int k) {
                direct[k] = 0;
                touched[k] = 0;
            });
            int invalid = 0;
            Kokkos::parallel_reduce("gpu_force_kick_direct_fathers", nactive, KOKKOS_LAMBDA(int i, int &bad) {
                const int p = ids[i];
                if(p < 0 || p >= np) {bad |= 1; return;}
                const int f = father[p];
                if(f < 0) {return;}
                if(f < base || f - base >= n) {bad |= 1; return;}
                Kokkos::atomic_store(&direct[f - base], 1);
            }, Kokkos::BOr<int>(invalid));
            if(invalid || gizmo_gpu_check_last_error("gpu_force_kick_direct_fathers", nactive, -1, false) != 0) {
                throw std::runtime_error("invalid active index or direct father");
            }

            Kokkos::parallel_for("gpu_force_kick_claim", Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(int k) {
                if(!direct[k]) {return;}
                while(Kokkos::atomic_compare_exchange(&touched[k], 0, 1) == 0) {
                    if(k < ntop) {break;}
                    k = parents[k] - base;
                }
            });
            /* Fuse touched-node compaction + top-node wire-slot assignment into ONE parallel_scan:
             * top-level nodes occupy the dense prefix [0, ntop), so lo32 = nuniq, hi32 = nsend. */
            uint64_t packed_counts = 0;
            Kokkos::parallel_scan("gpu_force_kick_unique_and_top", Kokkos::RangePolicy<>(exec, 0, n),
                KOKKOS_LAMBDA(int k, uint64_t &sum, bool final) {
                    if(touched[k]) {
                        const uint64_t is_top = (k < ntop) ? 1ULL : 0ULL;
                        if(final) {
                            list[(int)(sum & 0xFFFFFFFFULL)] = base + k;
                            if(is_top) {direct[k] = (int)(sum >> 32);}
                        }
                        sum += (is_top << 32) | 1ULL;
                    }
                }, packed_counts);
            nuniq = (int)(packed_counts & 0xFFFFFFFFULL);
            nsend = (int)(packed_counts >> 32);
            if(gizmo_gpu_check_last_error("gpu_force_kick_unique_and_top", n, -1, false) != 0) {throw std::runtime_error("touched discovery failed");}

        }

        const bool sweep = !certified && nuniq > 0 && fraction >= All.TreeUpdateFullSweep_ActiveFraction;

#ifdef RT_SEPARATELY_TRACK_LUMPOS
        {
            using namespace particle_arena;
            wait_host_ready(fields(FG_GEOM) | fields(FG_STELLAR) | fields(FG_RT) | fields(FG_SINK)
                            | fields(FG_THERM_COOL) | fields(FG_COLD_ALL),
                            "gpu_force_update_tree_rt_lumpos");
        }
        step_materialize_active();
        if(ActiveParticleList.size() != (size_t)nactive) {return false;}
        if(!kick_rt.reserve(nactive, "force_kick_rt")) {return false;}
        unsigned char *rt = kick_rt.data;
        std::vector<unsigned char> rt_host;
        try {rt_host.resize(nactive);} catch(const std::bad_alloc &) {return false;}
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(nactive >= 1024)
#endif
        for(int i = 0; i < nactive; i++) {
            double lum[N_RT_FREQ_BINS];
            rt_host[i] = rt_get_source_luminosity(ActiveParticleList[i], -1, lum, P, CellP) != 0;
        }
        gizmo_gpu_copy_to_device(rt, rt_host.data(), nactive);
#endif
        if(!receipt) {
            begin_kick_phase();
            if(!sweep) {
                publication = force_kick_modeb_prepare(nuniq, !certified, /*zero_counts=*/true,
                                                       in_mirror, &mirror, base);
            }
        }
        const int node_limit = receipt ? claim_capacity : nuniq;
        force_kick_hbm_high_water();
        Kokkos::parallel_for("gpu_force_kick_prepare_reduction", Kokkos::RangePolicy<>(exec, 0, node_limit), KOKKOS_LAMBDA(int i) {
            if(receipt && (!claims->claimed(nactive) || i >= claims->count)) {return;}
            kick_prepare_reduction_one(i, list, base, ntop, children, touched, sparse, epoch, payload, pending);
        });
        if(receipt && gpu_force_kick_peek_launch_error("gpu_force_kick_prepare_reduction", node_limit)) {
            throw std::runtime_error("sparse kick reduction preparation launch failed");
        }
        const double a_start = my_second();
        kick_diag.stage1_s += timediff(start, a_start);
        failure = "direct-father kick accumulation failed";
        Kokkos::parallel_for("gpu_force_kick_accumulate_direct", Kokkos::RangePolicy<>(exec, 0, nactive), KOKKOS_LAMBDA(int i) {
            if(receipt && !claims->claimed(nactive)) {return;}
#ifdef RT_SEPARATELY_TRACK_LUMPOS
            kick_accumulate_direct_one(i, ids, father, base, particles, cells, rt, payload);
#else
            kick_accumulate_direct_one(i, ids, father, base, particles, cells, nullptr, payload);
#endif
        });
        if(receipt && gpu_force_kick_peek_launch_error("gpu_force_kick_accumulate_direct", nactive)) {
            throw std::runtime_error(failure);
        }
        const double b_start = my_second();
        kick_diag.kern_a_s += timediff(a_start, b_start);

        failure = "bottom-up kick reduction failed";
        Kokkos::parallel_for("gpu_force_kick_reduce_bottom_up", Kokkos::RangePolicy<>(exec, 0, node_limit), KOKKOS_LAMBDA(int i) {
            if(receipt && (!claims->claimed(nactive) || i >= claims->count)) {return;}
            kick_reduce_bottom_up_one(i, list, parents, base, ntop, children, touched, sparse, epoch, payload, pending);
        });
        // The touched-node validation below waits on this same default stream.
        // A full sweep can mutate the tree before that validation; only touch the
        // managed error sentinel once fenced (async launch check otherwise).
        if(sweep || (!receipt && nuniq == 0)) {
            exec.fence("gpu_force_kick_reduce_bottom_up");
            if(gizmo_gpu_check_last_error("gpu_force_kick_reduce_bottom_up", nuniq, -1, false) != 0) {throw std::runtime_error(failure);}
        } else if(gpu_force_kick_peek_launch_error("gpu_force_kick_reduce_bottom_up", node_limit) != 0) {
            throw std::runtime_error(failure);
        }
        const double drift_start = my_second();
        kick_diag.kern_b_s += timediff(b_start, drift_start);

        /* The read-only reduction is complete. Drift can fold existing kicks, so it
         * marks the commit boundary before its first write to the canonical tree. */
        failure = "force kick drift failed";
        if(sweep && gpu_force_drift_nodes_ex(ti, 0, &canonical_apply_started) != 0) {
            throw std::runtime_error("full sweep failed");
        }
        bool dense_receipt_drift = false;
        if(receipt) {
            if(gpu_force_kick_enqueue_sparse_drift(exec, mirror, list, pending, node_limit, base, n,
                   nactive, ti, publication.drifted, certified, sparse_tables, All.MaxKernelRadius,
                   claims, canonical_apply_started) != 0) {throw std::runtime_error(failure);}
        } else if(!sweep && in_mirror && nuniq > 0 && n <= gpu_gravity_tree_capacity()
                  && mirror.len && mirror.node_ti && mirror.s && mirror.node_vs && mirror.hmax
                  && force_kick_reserve_claims() && gpu_force_kick_prepare_sparse_drift(sparse_tables, certified)) {
            /* Single-stream validate+drift without intermediate parallel_reduce fences;
             * same default exec instance, verified via kick_claims_host at final apply fence. */
            claims = kick_claims.data;
            *kick_claims_host = {};
            kick_claims_host->count = kick_claims_host->rows = nuniq;
            Kokkos::deep_copy(exec, Kokkos::View<char*, GIZMO_KOKKOS_DEVICE_SPACE, Raw>(
                                  reinterpret_cast<char *>(claims), sizeof(ForceKickClaims)),
                              Kokkos::View<const char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Raw>(
                                  reinterpret_cast<const char *>(kick_claims_host), sizeof(ForceKickClaims)));
            if(gpu_force_kick_enqueue_sparse_drift(exec, mirror, list, nullptr, nuniq, base, n,
                   nuniq, ti, publication.drifted, certified, sparse_tables, All.MaxKernelRadius,
                   claims, canonical_apply_started) != 0) {throw std::runtime_error(failure);}
            dense_receipt_drift = true;
        } else if(gpu_device_node_list_bring_current_device(list, nuniq, ti, publication.drifted,
                                                            certified || sweep, canonical_apply_started) != 0) {
            throw std::runtime_error("touched-node drift failed");
        }
        const double c_start = my_second();
        kick_diag.drift_s += timediff(drift_start, c_start);

        failure = "unique-node kick apply or output transfer failed";
        constexpr bool kick_pin_dev_ok =
            Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
        const int send_copy_count = receipt ? send_capacity : nsend;
        /* Restrict direct zero-copy PCIe writes to small send counts (<=2048); above that,
         * write contiguously to HBM and issue one coalesced async deep_copy D2H. */
        const bool direct_send_pin = kick_pin_dev_ok && !gizmo_gpu_memory_is_host_coherent()
            && kick_send_host != nullptr && send_copy_count <= kDirectSendPinLimit;
        DomainKickPacked *const send = direct_send_pin ? kick_send_host : kick_send.data;
        canonical_apply_started = true;
        const int apply_count = std::max(node_limit, nactive);
        const int expected_rows = receipt ? nactive : nuniq;
        Kokkos::parallel_for("gpu_force_kick_apply_pack", Kokkos::RangePolicy<>(exec, 0, apply_count),
                             KOKKOS_LAMBDA(int i) {
            if((receipt || dense_receipt_drift) && (!claims->ready(expected_rows) || claims->drift_failed ||
                           (!certified && claims->drifted != claims->count))) {return;}
            if(i < (receipt ? claims->count : nuniq)) {
                const int no = list[i], k = no - base;
                if(in_mirror) {
                    force_kick_apply_one_mirror(i, no, k, payload[k], mirror, ti, publication, k < ntop ? &send[direct[k]] : nullptr);
                } else {
                    force_kick_apply_one(i, no, k, payload[k], nodes, ext, soa_vmax, soa_flags, ti, publication,
                                         k < ntop ? &send[direct[k]] : nullptr);
                }
            }
            if(i < nactive) {particles[ids[i]].dp = {};}
        });
        if((receipt || dense_receipt_drift) && gpu_force_kick_peek_launch_error("gpu_force_kick_apply_pack", apply_count)) {
            throw std::runtime_error(failure);
        }
        if(!direct_send_pin && send_copy_count > 0) {
            const size_t bytes = (size_t)send_copy_count * sizeof(DomainKickPacked);
            Kokkos::deep_copy(exec, Kokkos::View<char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Raw>((char *)kick_send_host, bytes),
                                    Kokkos::View<const char*, GIZMO_KOKKOS_DEVICE_SPACE, Raw>((const char *)send, bytes));
        }
        if(receipt || dense_receipt_drift) {
            force_kick_copy_receipt(exec, publication, claims);
        } else {
            publication.copy_counts(exec, modeb_counts);
        }
        exec.fence("gpu_force_kick_apply_pack");
        kick_phase.end();
        if(gizmo_gpu_check_last_error("gpu_force_kick_apply_pack", apply_count) != 0) {throw std::runtime_error(failure);}
        if(receipt) {
            const auto &completed = *kick_claims_host;
            if(!completed.ready(nactive)) {
                canonical_apply_started = false;
                retry_stock = completed.overflow && !completed.invalid;
#ifdef OTH_W50B_KICK_TRACE
                kick_diag.sparse_receipt_retries += retry_stock;
#endif
                return false;
            }
            if(completed.drift_failed || (!certified && completed.drifted != completed.count)) {
                throw std::runtime_error("sparse kick drift did not complete");
            }
            nuniq = completed.count;
            nsend = completed.top_count;
            modeb_counts[0] = completed.modeb_counts[0];
            modeb_counts[1] = completed.modeb_counts[1];
#ifdef OTH_W50B_KICK_TRACE
            kick_diag.sparse_receipts++;
            kick_diag.sparse_receipt_exports += nsend;
#endif
        } else if(dense_receipt_drift) {
            const auto &completed = *kick_claims_host;
            if(!completed.ready(nuniq) || completed.drift_failed || (!certified && completed.drifted != nuniq)) {
                throw std::runtime_error("dense kick receipt drift did not complete");
            }
            modeb_counts[0] = completed.modeb_counts[0];
            modeb_counts[1] = completed.modeb_counts[1];
        }
        kick_diag.wave65a_local_applies++;
        if(nsend > 0) {
            /* Match the dense top-node scan's wire order, including where
             * the receiver accumulates contributions from the same rank. */
            if(sparse) {
                std::sort(kick_send_host, kick_send_host + nsend,
                          [](const auto &a, const auto &b) {return a.node < b.node;});
            }
        }
        DomainNumChanged = nsend;
        local_ok = true;
        const double modeb_start = my_second();
        kick_diag.kern_c_s += timediff(c_start, modeb_start);
        if(!receipt || nuniq > 0) {
            force_kick_modeb_publish(publication, modeb_counts, sweep, nullptr, nuniq);
        }
        if(grav_host_tree_is_active()) {
            if(sweep || in_mirror) {grav_host_tree_invalidate();}
            else if(nuniq > 0) {grav_host_tree_sync_nodes_from_device(list, nuniq, nullptr);}
        }
        kick_diag.modeb_s += timediff(modeb_start, my_second());
        } /* !fused_local */
    } catch(const std::exception &e) {
        trim.drained = force_kick_device_failure(canonical_apply_started, e.what());
    } catch(...) {
        trim.drained = force_kick_device_failure(canonical_apply_started, failure);
    }
    if(receipt && !trim.drained && !canonical_apply_started) {
        canonical_apply_started = true;
        gizmo_request_controlled_stop(929703, "sparse kick stream could not drain",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
    if(!canonical_apply_started) {return false;}
    force_finish_kick_nodes(kick_send_host, local_ok);
    return true;
}

bool gpu_force_update_tree_wave65a(const StepActiveDeviceView *previous)
{
    ++kick_diag.wave65a_attempts;
    bool retry_stock = false;
    const bool handled = force_update_tree_wave65a(previous, true, retry_stock);
    return retry_stock ? force_update_tree_wave65a(previous, false, retry_stock) : handled;
}

void gpu_force_update_release(void)
{
    gpu_top_bounds_drain_async();
    gizmo_gpu_stream_event_destroy(g_top_bounds_async_event);
    g_top_bounds_async_event = nullptr;
    Kokkos::fence("gpu_force_update_release_kick");
    remote_tree_input_in_flight = false;
    if(remote_tree_input_pin) {gizmo_gpu_free_pinned_host(remote_tree_input_pin); remote_tree_input_pin = nullptr; remote_tree_input_cap = 0;}
    kick_claims.release();
    if(kick_claims_host) {gizmo_gpu_free_pinned_host(kick_claims_host); kick_claims_host = nullptr;}
    kick_work.release();
    kick_payload.release();
    gpu_force_kick_trim_children(0);
    kick_send.release();
    kick_modeb.release();
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    kick_rt.release();
#endif
    if(kick_send_host) {gizmo_gpu_free_pinned_host(kick_send_host);}
    kick_send_host = nullptr;
    kick_send_host_cap = 0;
    if(g_force_update_scratch) {
        Kokkos::fence();
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_force_update_scratch);
        g_force_update_scratch = NULL;
        g_force_update_scratch_cap = 0;
    }
    if(g_finish_kick_dev_buf) {
        Kokkos::fence();
        gizmo_gpu_free_device(g_finish_kick_dev_buf);
        g_finish_kick_dev_buf = NULL;
        g_finish_kick_dev_cap = 0;
    }
    if(g_gather_dev_buf) {
        Kokkos::fence();
        gizmo_gpu_free_device(g_gather_dev_buf);
        g_gather_dev_buf = NULL;
        g_gather_dev_cap = 0;
    }
    if(g_hmax_per_type_host_buf) {
        free(g_hmax_per_type_host_buf);
        g_hmax_per_type_host_buf = NULL;
        g_hmax_per_type_host_cap = 0;
    }
    gpu_force_update_hmax_scratch_release();
    gpu_hmax_gather_release();
    (void) gpu_pm_pool_trim_if_idle();
#if defined(GIZMO_PM_ROCFFT) && defined(KOKKOS_ENABLE_HIP) && defined(PMGRID)
    pm_rocfft_shutdown();
#endif
}

extern "C" int gpu_force_finish_kick_apply(const int *uniq_host, const struct TopNodeKick *acc_host,
                                           int nuniq, integertime ti_now)
{
    const bool wave65a = force_update_tree_wave65a_storage() && gpu_gravity_tree_valid();
    /* Host AoS retired: the merged top-level kicks go into the canonical mirror at every size, since the host
     * route would first have to materialize the whole tree -- unless host-only was set explicitly
     * (TreeUpdateHostBelowActive = INT_MAX), which the host apply honours by materializing it. */
    const bool in_mirror = gpu_gravity_tree_mirror_canonical();
    if(All.TreeUpdateHostBelowActive == INT_MAX && !(wave65a && g_tree_update_host_below_omitted)) {return 0;}
    if(gizmo_gpu_default_space_is_host() || (nuniq < 2048 && !in_mirror) || nuniq <= 0 || !uniq_host || !acc_host ||
       !Nodes || !Extnodes || !gpu_gravity_tree_valid()) {return 0;}
    const bool certified = gpu_gravity_tree_nodes_current_at(ti_now);
    /* The exact-list repair leaves other dirty claims intact. Preserve legacy
     * routing for other placements when host nodes are already drifting lazily. */
    if(!wave65a && !certified && force_host_lazy_drift_ti() == ti_now) {return 0;}
    const auto *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->vmax || !soa->bitflags) {return 0;}
    ForceKickTrim trim{false};
    int modeb_counts[2] = {};
    bool canonical_apply_started = false;
    bool receipt = false;
    try {
        const double start = my_second();
        /* MPI owns the host copy by now. Reuse the outgoing device allocation
         * for the incoming payload and indices, whose combined stride fits the wire slot. */
        static_assert(sizeof(DomainKickPacked) >= sizeof(TopNodeKick) + sizeof(int));
        if(!kick_send.reserve(nuniq, "force_kick_exchange")) {return 0;}
        const auto mirror = *soa;
        const int base = All.TreeNodeIndexBase, n = Numnodestree;
        DriftKickTableView sparse_tables{};
        receipt = in_mirror && nuniq <= kRemoteTreeReceiptMaxLimit && n > 0 &&
                  n <= gpu_gravity_tree_capacity() && mirror.len && mirror.node_ti &&
                  mirror.s && mirror.node_vs && mirror.hmax &&
                  force_kick_reserve_claims() && remote_tree_input_ready(nuniq) &&
                  gpu_force_kick_prepare_sparse_drift(sparse_tables, certified);
        const bool fused_remote = receipt && nuniq <= kRemoteTreeFusedLimit && !gizmo_gpu_default_space_is_host();
        bool kick_range_ok = false;
        if(receipt && certified && !gizmo_gpu_default_space_is_host() && !grav_host_tree_is_active()) {
            kick_range_ok = true;
            for(int k = 0; k < nuniq; k++) {
                const int no = uniq_host[k];
                if(no < base || no >= base + n) {kick_range_ok = false; break;}
            }
        }
        const ForceKickModeB publication = force_kick_modeb_prepare(nuniq, !certified, /*zero_counts=*/!fused_remote,
                                                                    in_mirror, &mirror, base);
        const bool can_async_kick = receipt && certified && kick_range_ok &&
                                    !gizmo_gpu_default_space_is_host() &&
                                    !gizmo_gpu_memory_is_host_coherent() &&
                                    grav_host_tree_view_if_ready() == nullptr &&
                                    !grav_host_tree_is_active() &&
                                    mode_b_host_tree_view_if_ready() == nullptr;
        force_kick_hbm_high_water();
        auto *raw = reinterpret_cast<unsigned char *>(kick_send.data);
        auto *acc = reinterpret_cast<TopNodeKick *>(raw);
        auto *list = reinterpret_cast<int *>(raw + (size_t)nuniq * sizeof(TopNodeKick));
        const Kokkos::DefaultExecutionSpace exec;
        using Raw = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
        auto *claims = kick_claims.data;
        if(fused_remote) {
            static_assert(sizeof(TopNodeKick) % alignof(int) == 0, "TopNodeKick alignment for packed remote input");
            constexpr bool kick_pin_dev_ok =
                Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
            const bool direct_pin = kick_pin_dev_ok && !gizmo_gpu_memory_is_host_coherent();
            const size_t payload_bytes = (size_t)nuniq * sizeof(TopNodeKick);
            const size_t index_bytes = (size_t)nuniq * sizeof(int);
            memcpy(remote_tree_input_pin, acc_host, payload_bytes);
            memcpy(remote_tree_input_pin + payload_bytes, uniq_host, index_bytes);
            const TopNodeKick *acc_in = nullptr;
            const int *list_in = nullptr;
            if(direct_pin) {
                remote_tree_input_in_flight = true;
                acc_in = reinterpret_cast<const TopNodeKick *>(remote_tree_input_pin);
                list_in = reinterpret_cast<const int *>(remote_tree_input_pin + payload_bytes);
            } else {
                remote_tree_upload(exec, raw, payload_bytes + index_bytes);
                acc_in = acc;
                list_in = list;
            }
            ForceKickClaims *const claims_pin = kick_claims_host;
            const double max_radius = All.MaxKernelRadius;
            const int team_sz = gizmo_gpu_default_space_is_host() ? 1 : kFusedReceiptTeamSize;
            canonical_apply_started = true;
            Kokkos::parallel_for("gpu_force_finish_kick_fused", FusedReceiptTeamPolicy(exec, 1, team_sz),
                KOKKOS_LAMBDA(const FusedReceiptTeamPolicy::member_type &team) {
                    const int tid = team.team_rank();
                    if(tid == 0) {
                        *claims = {};
                        claims->count = nuniq;
                        claims->rows = nuniq;
                        if(publication.counts) {publication.counts[0] = 0; publication.counts[1] = 0;}
                    }
                    Kokkos::memory_fence();
                    team.team_barrier();

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nuniq), [&](int k) {
                        gpu_force_kick_sparse_validate_one(k, mirror, list_in, nullptr, base, n, ti_now, certified, claims);
                    });
                    Kokkos::memory_fence();
                    team.team_barrier();

                    int go = 0;
                    if(tid == 0) {
                        const ForceKickClaims snap = force_kick_load_claims_atomic(claims, nullptr);
                        go = snap.ready(nuniq) ? 1 : 0;
                        if(!go) {force_kick_publish_claims_atomic(claims, claims_pin, nullptr, direct_pin);}
                    }
                    team.team_broadcast(go, 0);
                    if(!go) {return;}

                    if(!certified) {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nuniq), [&](int k) {
                            gpu_force_kick_sparse_drift_one(k, mirror, list_in, base, ti_now, publication.drifted,
                                                            sparse_tables, max_radius, claims);
                        });
                        Kokkos::memory_fence();
                        team.team_barrier();

                        if(tid == 0) {
                            const ForceKickClaims snap = force_kick_load_claims_atomic(claims, nullptr);
                            go = (!snap.drift_failed && snap.drifted == nuniq) ? 1 : 0;
                            if(!go) {force_kick_publish_claims_atomic(claims, claims_pin, nullptr, direct_pin);}
                        }
                        team.team_broadcast(go, 0);
                        if(!go) {return;}
                    }

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nuniq), [&](int k) {
                        const int no = list_in[k];
                        force_kick_apply_one_mirror(k, no, no - base, acc_in[k], mirror, ti_now, publication, nullptr);
                    });
                    Kokkos::memory_fence();
                    team.team_barrier();

                    if(tid == 0) {
                        force_kick_publish_claims_atomic(claims, claims_pin, publication.counts, direct_pin);
                    }
                });
            if(gpu_force_kick_peek_launch_error("gpu_force_finish_kick_fused", nuniq)) {
                throw std::runtime_error("remote fused kick launch failed");
            }
            if(!direct_pin) {
                Kokkos::deep_copy(exec, Kokkos::View<char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Raw>(
                                      reinterpret_cast<char *>(kick_claims_host), sizeof(ForceKickClaims)),
                                  Kokkos::View<const char*, GIZMO_KOKKOS_DEVICE_SPACE, Raw>(
                                      reinterpret_cast<const char *>(claims), sizeof(ForceKickClaims)));
            }
            if(can_async_kick) {
                remote_tree_input_in_flight = true;
                bool armed_async = false;
                const bool arm_ok = top_bounds_arm_async_ex(exec, "gpu_force_finish_kick_fused", nuniq,
                                                            /*trim_oversize=*/false, /*check_remote_receipt=*/true,
                                                            ti_now, &armed_async, TopBoundsAsyncKind::Kick);
                if(armed_async) {
                    g_top_bounds_async_modeb_dirty = false;
                    trim.drained = false;
                    kick_diag.stage3_gpu_calls++;
                    kick_diag.stage3_apply_s += timediff(start, my_second());
                    return canonical_apply_started;
                }
                remote_tree_input_in_flight = false;
                if(!arm_ok) {throw std::runtime_error("remote fused kick failed");}
            } else {
                exec.fence("gpu_force_finish_kick_fused");
                remote_tree_input_in_flight = false;
                if(gizmo_gpu_check_last_error("gpu_force_finish_kick_fused", nuniq) != 0) {
                    throw std::runtime_error("remote fused kick failed");
                }
            }
            const auto &completed = *kick_claims_host;
            if(!completed.ready(nuniq)) {
                if(completed.drifted == 0 && !completed.drift_failed) {
                    return 0;
                }
                throw std::runtime_error("remote fused kick exited inconsistently after drift");
            }
            if(completed.drift_failed || (!certified && completed.drifted != nuniq)) {
                throw std::runtime_error("remote fused kick drift did not complete");
            }
            modeb_counts[0] = completed.modeb_counts[0];
            modeb_counts[1] = completed.modeb_counts[1];
#ifdef OTH_W50C_REMOTE_TRACE
            if(ThisTask == 0) {printf("[REMOTE_KICK_RECEIPT] nodes=%d drifted=%d\n", nuniq, completed.drifted);}
#endif
        } else {
        if(receipt) {
            const size_t payload_bytes = (size_t)nuniq * sizeof(TopNodeKick);
            const size_t index_bytes = (size_t)nuniq * sizeof(int);
            memcpy(remote_tree_input_pin, acc_host, payload_bytes);
            memcpy(remote_tree_input_pin + payload_bytes, uniq_host, index_bytes);
            remote_tree_upload(exec, raw, payload_bytes + index_bytes);
            *kick_claims_host = {};
            kick_claims_host->count = kick_claims_host->rows = nuniq;
            Kokkos::deep_copy(exec, Kokkos::View<char*, GIZMO_KOKKOS_DEVICE_SPACE, Raw>(
                                  reinterpret_cast<char *>(claims), sizeof(ForceKickClaims)),
                              Kokkos::View<const char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Raw>(
                                  reinterpret_cast<const char *>(kick_claims_host), sizeof(ForceKickClaims)));
            if(gpu_force_kick_enqueue_sparse_drift(exec, mirror, list, nullptr, nuniq, base, n,
                   nuniq, ti_now, publication.drifted, certified, sparse_tables, All.MaxKernelRadius,
                   claims, canonical_apply_started) != 0) {throw std::runtime_error("remote kick drift launch failed");}
        } else {
            Kokkos::deep_copy(exec, Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Raw>(list, nuniq),
                              Kokkos::View<const int *, Kokkos::HostSpace, Raw>(uniq_host, nuniq));
            Kokkos::deep_copy(exec, Kokkos::View<TopNodeKick *, GIZMO_KOKKOS_DEVICE_SPACE, Raw>(acc, nuniq),
                              Kokkos::View<const TopNodeKick *, Kokkos::HostSpace, Raw>(acc_host, nuniq));
            if(gpu_device_node_list_bring_current_device(list, nuniq, ti_now, publication.drifted,
                    certified, canonical_apply_started) != 0) {throw std::runtime_error("remote kick drift failed");}
        }
        NODE *nodes = Nodes;
        extNODE *ext = Extnodes;
        auto *soa_vmax = soa->vmax;
        auto *soa_flags = soa->bitflags;
        canonical_apply_started = true;
        Kokkos::parallel_for("gpu_force_finish_kick_apply", Kokkos::RangePolicy<>(exec, 0, nuniq), KOKKOS_LAMBDA(int k) {
            if(receipt && (!claims->ready(nuniq) || claims->drift_failed ||
                           (!certified && claims->drifted != nuniq))) {return;}
            const int no = list[k];
            if(in_mirror) {force_kick_apply_one_mirror(k, no, no - base, acc[k], mirror, ti_now, publication, nullptr);}
            else {force_kick_apply_one(k, no, no - base, acc[k], nodes, ext, soa_vmax, soa_flags, ti_now, publication, nullptr);}
        });
        if(receipt) {
            if(gpu_force_kick_peek_launch_error("gpu_force_finish_kick_apply", nuniq)) {
                throw std::runtime_error("remote kick apply launch failed");
            }
            force_kick_copy_receipt(exec, publication, claims);
        } else {
            publication.copy_counts(exec, modeb_counts);
        }
        if(can_async_kick) {
            remote_tree_input_in_flight = true;
            bool armed_async = false;
            const bool arm_ok = top_bounds_arm_async_ex(exec, "gpu_force_finish_kick_apply", nuniq,
                                                        /*trim_oversize=*/false, /*check_remote_receipt=*/true,
                                                        ti_now, &armed_async, TopBoundsAsyncKind::Kick);
            if(armed_async) {
                g_top_bounds_async_modeb_dirty = false;
                trim.drained = false;
                kick_diag.stage3_gpu_calls++;
                kick_diag.stage3_apply_s += timediff(start, my_second());
                return canonical_apply_started;
            }
            remote_tree_input_in_flight = false;
            if(!arm_ok) {throw std::runtime_error("remote kick apply failed");}
        } else {
            exec.fence("gpu_force_finish_kick_apply");
            if(receipt) {remote_tree_input_in_flight = false;}
            if(gizmo_gpu_check_last_error("gpu_force_finish_kick_apply", nuniq) != 0) {
                throw std::runtime_error("remote kick apply failed");
            }
        }
        if(receipt) {
            const auto &completed = *kick_claims_host;
            if(!completed.ready(nuniq)) {
                if(completed.drifted == 0 && !completed.drift_failed) {
                    return 0;
                }
                throw std::runtime_error("remote kick exited inconsistently after drift");
            }
            if(completed.drift_failed || (!certified && completed.drifted != nuniq)) {
                throw std::runtime_error("remote kick drift did not complete");
            }
            modeb_counts[0] = completed.modeb_counts[0];
            modeb_counts[1] = completed.modeb_counts[1];
#ifdef OTH_W50C_REMOTE_TRACE
            if(ThisTask == 0) {printf("[REMOTE_KICK_RECEIPT] nodes=%d drifted=%d\n", nuniq, completed.drifted);}
#endif
        }
        } /* !fused_remote */
        force_kick_modeb_publish(publication, modeb_counts, false, uniq_host, nuniq);
        if(grav_host_tree_is_active()) {
            if(in_mirror) {grav_host_tree_invalidate();}
            else {grav_host_tree_sync_nodes(uniq_host, nuniq);}
        }
        kick_diag.stage3_gpu_calls++;
        kick_diag.stage3_apply_s += timediff(start, my_second());
    } catch(const std::exception &e) {
        trim.drained = force_kick_device_failure(canonical_apply_started, e.what());
    } catch(...) {
        trim.drained = force_kick_device_failure(canonical_apply_started, "remote kick apply failed");
    }
    if(receipt) {
        if(trim.drained) {remote_tree_input_in_flight = false;}
        else if(!canonical_apply_started) {
            canonical_apply_started = true;
            gizmo_request_controlled_stop(929703, "remote kick input stream could not drain",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
    }
    return canonical_apply_started;
}

/* Raise *addr to val if val is larger; 1 if it did.  The host's atomic_max_double, on the device. */
KOKKOS_INLINE_FUNCTION static int
gpu_atomic_raise_myfloat(MyFloat* addr, MyFloat val)
{
    uint64_t val_bits, old_bits;
    memcpy(&val_bits, &val, sizeof(MyFloat));
    MyFloat old = *addr;
    while(val > old) {
        memcpy(&old_bits, &old, sizeof(MyFloat));
        const uint64_t prev = Kokkos::atomic_compare_exchange(reinterpret_cast<uint64_t*>(addr), old_bits, val_bits);
        if(prev == old_bits) {return 1;}
        memcpy(&old, &prev, sizeof(MyFloat));
    }
    return 0;
}

KOKKOS_INLINE_FUNCTION static int
gpu_atomic_raise_mygravfloat(MyGravFloat *addr, MyGravFloat val)
{
    if constexpr (sizeof(MyGravFloat) == sizeof(uint64_t)) {
        uint64_t val_bits, old_bits;
        memcpy(&val_bits, &val, sizeof(MyGravFloat));
        MyGravFloat old = *addr;
        while(val > old) {
            memcpy(&old_bits, &old, sizeof(MyGravFloat));
            const uint64_t prev = Kokkos::atomic_compare_exchange(reinterpret_cast<uint64_t*>(addr), old_bits, val_bits);
            if(prev == old_bits) {return 1;}
            memcpy(&old, &prev, sizeof(MyGravFloat));
        }
        return 0;
    } else {
        uint32_t val_bits, old_bits;
        memcpy(&val_bits, &val, sizeof(MyGravFloat));
        MyGravFloat old = *addr;
        while(val > old) {
            memcpy(&old_bits, &old, sizeof(MyGravFloat));
            const uint32_t prev = Kokkos::atomic_compare_exchange(reinterpret_cast<uint32_t*>(addr), old_bits, val_bits);
            if(prev == old_bits) {return 1;}
            memcpy(&old, &prev, sizeof(MyGravFloat));
        }
        return 0;
    }
}

/* =========================================================================
 * gpu_force_update_tree — drop-in GPU replacement for force_update_tree().
 * ========================================================================= */
extern "C" void gpu_force_update_tree(void)
{
    if(!gpu_gravity_tree_ensure_host_aos("gpu_force_update_tree")) {
        /* Materialization already requested a controlled stop; drain the collective top-node exchange cleanly. */
        DomainNumChanged = 0;
        force_finish_kick_nodes();
        return;
    }
    GIZMO_GPU_ENSURE_ALL_FRESH();

    PRINT_STATUS("Kick-subroutine will prepare for dynamic update of tree (GPU)");

    GlobFlag++;
    DomainNumChanged = 0;

    /* One shared-space allocation carved into every buffer this call needs, rather
     * than one allocation per buffer: on a unified-memory device each allocation
     * carries page-registration cost, so the count matters more than the size.
     * Sized from the active list before the drift, since the drift only ever
     * shrinks how much of it is used. The widest type is placed first so the
     * following integer regions stay naturally aligned. */
    const int ntop = (NTopleaves > 0) ? NTopleaves : 1;
    const int n_active_cap = (int) ActiveParticleList.size();
    const int n_active_alloc = (n_active_cap > 0) ? n_active_cap : 1;
    const int *resident_active = n_active_cap ? step_active_device_ids() : nullptr;
    const size_t active_alloc = resident_active ? 0 : size_t(n_active_alloc);
    const integertime ti_now = gizmo_host_ti_current();

    /* Stage 1 has two forms.  The kick below touches only the chains of parent nodes above the
     * elements whose kicks it propagates, so only those nodes have to be current before it runs:
     * bringing exactly them current costs O(chains), where sweeping every node costs O(tree) on
     * every call however few elements are active.  The full sweep is still taken when this rank's
     * update is a large fraction of its elements: then the chains reach much of the tree anyway,
     * and a full sweep also certifies the whole tree current for the walks that follow, which
     * otherwise each bring current whatever they open.  The fraction takes the larger of the
     * kicks propagated here (the step just closed) and the coming step's count, because the first
     * sizes this call's work and the second the work of the walks that would use the certificate.
     * A tree already current at this time (built at it, or swept) needs neither.
     *
     * The chain form also brings every top-level node current.  The top tree is shared with the
     * other ranks: after the kick, force_finish_kick_nodes adds their changes to it and drifts
     * each node it touches on the host.  A host drift at this time would mark the step as one in
     * which the host has advanced nodes, which turns the device sweep and the device receiver walk
     * away for the rest of it; with the whole top tree already current, those drifts do nothing. */
    const int tree_current = gpu_gravity_tree_nodes_current_at(ti_now) ? 1 : 0;
    const int n_local_elements = ghost_get_num_local();
    const long long n_update = (n_active_cap > NumForceUpdateAtSyncPoint) ? (long long) n_active_cap : (long long) NumForceUpdateAtSyncPoint;
    const double update_fraction = (double) n_update / (double) ((n_local_elements > 0) ? n_local_elements : 1);
    const int bring_chains_only = (!tree_current && update_fraction < All.TreeUpdateFullSweep_ActiveFraction) ? 1 : 0;
    /* The claim list: each node is claimed at most once, so it can never need more than the
     * local node count; below that it is sized from the active count times a depth that ordinary
     * trees stay under.  That depth is not a bound -- a longer chain overflows the list, which is
     * detected and answered by the full sweep -- so it decides only how often the cheap form is
     * used, never whether the result is right. */
    const size_t claim_depth = 48;
    const int n_top = bring_chains_only ? NTopnodes : 0;
    size_t claim_cap = 0;
    if(bring_chains_only) {
        const size_t by_chains = (size_t) n_active_cap * claim_depth + (size_t) n_top;
        claim_cap = (by_chains < (size_t) Numnodestree) ? by_chains : (size_t) Numnodestree;
    }
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    const size_t rt_bytes = (size_t) n_active_alloc * 3 * sizeof(MyDouble);
#else
    const size_t rt_bytes = 0;
#endif
    /* flags: claim cursor, claim overflow, a kicked node found not current,
     * vmax-raised cursor, vmax-raised overflow; then the claim list, vmax list,
     * and the top-level node indices it starts from. Size vmax_cap independently
     * of bring_chains_only so full-sweep and already-current kicks still record
     * every raised Extnodes[].vmax into ModeBHostTreeView. */
    size_t vmax_cap = 0;
    if(mode_b_host_tree_view_if_ready() != nullptr && Numnodestree > 0) {
        const size_t by_chains = (size_t) n_active_cap * claim_depth + (size_t) NTopnodes;
        vmax_cap = (by_chains < (size_t) Numnodestree) ? by_chains : (size_t) Numnodestree;
        if(vmax_cap == 0) { vmax_cap = 1; }
    }
    const size_t int_bytes = ((size_t) ntop + 1 + active_alloc + 5 + claim_cap + vmax_cap + (size_t) n_top) * sizeof(int);
    const size_t want_bytes = rt_bytes + int_bytes;
    char *scratch_dev = NULL;
    bool scratch_transient = false;
    if(want_bytes <= g_force_update_scratch_cap && g_force_update_scratch != NULL) {
        scratch_dev = g_force_update_scratch;
    } else {
        /* Release any undersized cached buffer before allocating its replacement or an
         * oversized transient buffer so peak HBM never holds both simultaneously. */
        const size_t prev_cap = g_force_update_scratch_cap;
        if(g_force_update_scratch != NULL) {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_force_update_scratch);
            g_force_update_scratch = NULL;
            g_force_update_scratch_cap = 0;
        }
        if(want_bytes <= GIZMO_FORCE_UPDATE_RETAIN_CAP) {
            size_t grow = prev_cap;
            while(grow < want_bytes) { grow = (grow > 0) ? (grow * 2) : want_bytes; }
            if(grow > GIZMO_FORCE_UPDATE_RETAIN_CAP) { grow = GIZMO_FORCE_UPDATE_RETAIN_CAP; }
            char *nb = (char *) gizmo_gpu_alloc_shared(grow, "force_update_scratch");
            if(!nb && grow > want_bytes) {
                grow = want_bytes;
                nb = (char *) gizmo_gpu_alloc_shared(grow, "force_update_scratch");
            }
            if(nb) {
                g_force_update_scratch = nb;
                g_force_update_scratch_cap = grow;
                scratch_dev = nb;
            }
        } else {
            /* Large one-off step above the retain cap: allocate transiently so HBM is not pinned. */
            scratch_dev = (char *) gizmo_gpu_alloc_shared(want_bytes, "force_update_scratch");
            scratch_transient = (scratch_dev != NULL);
        }
    }
    /* Refused scratch is handled the way a failed node drift already is below:
     * this rank reports zero changed nodes and still enters the all-rank
     * exchange, which is legal -- force_finish_kick_nodes only reads
     * DomainList on ranks whose own count is nonzero. */
    const bool scratch_ok = (scratch_dev != NULL);
    if(!scratch_ok) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "tree-force update: could not stage %d active particles and %d domain "
                 "slots (%.1f MB); the tree forces are not refreshed",
                 n_active_cap, ntop, (double)(rt_bytes + int_bytes) / (1024.0 * 1024.0));
        gizmo_request_controlled_stop(7732, msg, __FILE__, __LINE__, __FUNCTION__);
    }
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    MyDouble *rt_lum_dp_dev = (MyDouble *) scratch_dev;
#endif
    /* Offset only a base that exists: advancing a refused (NULL) base is undefined,
     * and a compiler may read it as proof the base is non-NULL and drop the
     * scratch_ok guards below. Refused scratch leaves these NULL, which no path
     * reads -- !scratch_ok forces num_active to 0 and exits through finish_mpi.
     * They are still declared here, ahead of that goto, which may not jump over
     * an initialization. */
    int *domain_list_dev  = scratch_ok ? (int *) (scratch_dev + rt_bytes) : NULL;
    int *domain_count_dev = scratch_ok ? domain_list_dev + ntop : NULL;
    int *active_scratch = scratch_ok ? domain_count_dev + 1 : nullptr;
    const int *active_dev = resident_active ? resident_active : active_scratch;
    int *flags_dev = scratch_ok ? active_scratch + active_alloc : nullptr;
    int *claim_list_dev   = scratch_ok ? flags_dev + 5 : NULL;
    int *vmax_raised_dev  = (scratch_ok && vmax_cap > 0) ? (claim_list_dev + claim_cap) : NULL;
    int *top_nodes_dev    = scratch_ok ? (claim_list_dev + claim_cap + vmax_cap) : NULL;

    if(scratch_ok) {
        domain_count_dev[0] = 0;
        flags_dev[0] = flags_dev[1] = flags_dev[2] = flags_dev[3] = flags_dev[4] = 0;
        DomainList = domain_list_dev;   /* redirect global ptr to UVM buffer */
        /* Copy active-particle index list into its slice of the scratch buffer. */
        if(n_active_cap > 0 && !resident_active) {memcpy(active_scratch, ActiveParticleList.data(), n_active_cap * sizeof(int));}
        if(n_top > 0) {memcpy(top_nodes_dev, TopNodeNodeIndex, n_top * sizeof(int));}
    }

    /* Re-acquire particles arena (invalidated at end of gpu_gravtree_walk_primary).
     * On UVM systems this is a same-pointer re-registration (cheap). */
    gpu_particles_arena_set_site("gpu_force_update_domainlist");
    gpu_particles_arena_acquire(NumPart, P, CellP);

    /* Stage 1: bring the nodes the kick will touch current at Ti_Current -- the kick chains alone,
     * or every node (see the choice above).  Uses an out-of-line host accessor for the host-side
     * Ti_Current read. */
    /* Soft bad-stop on node-drift failure: flag it, then route through the
     * existing num_active<=0 -> finish_mpi path. This keeps the failing rank on
     * the SAME all-rank force_finish_kick_nodes() Allgatherv as its peers
     * (collective-symmetric, no deadlock), skips the update kernel on stale/
     * un-drifted node state, and drains at the next phase-boundary poll -- with
     * NO MPI_Abort. (A direct `goto finish_mpi` from here is ill-formed: it would
     * jump over the t_fut_drift_nodes initialization, which finish_mpi uses.) */
    int drift_rc = 0;
    if(scratch_ok && !tree_current) {
        if(bring_chains_only) {
            /* Claim each chain node once.  The lane that stamps a node first lists it and goes on
             * upward; a lane reaching a node already stamped stops, since the node and everything
             * above it is the stamper's.  The lanes past the active elements each claim one
             * top-level node the same way, so the top tree joins the list without duplicates.  A
             * fresh stamp value, so no earlier use of the flag can read as a claim, and the kick
             * below takes another for its own top-level claims. */
            GlobFlag++;
            const int gclaim = GlobFlag;
            const int claim_cap_i = (int) claim_cap;
            int            *Fa = Father;
            struct NODE    *No = Nodes;
            struct extNODE *Ex = Extnodes;
            int *claim_cursor = flags_dev, *claim_overflow = flags_dev + 1, *claim_list = claim_list_dev;
            const int *act = active_dev, *top = top_nodes_dev;
            const int n_chains = n_active_cap;
            Kokkos::parallel_for("gpu_force_claim_kick_chains", n_active_cap + n_top, KOKKOS_LAMBDA(const int idx) {
                if(idx >= n_chains) {
                    const int no = top[idx - n_chains];
                    if(no < 0 || Kokkos::atomic_exchange(&Ex[no].Flag, gclaim) == gclaim) {return;}
                    const int slot = Kokkos::atomic_fetch_add(claim_cursor, 1);
                    if(slot < claim_cap_i) {claim_list[slot] = no;}
                    else {Kokkos::atomic_store(claim_overflow, 1);}
                    return;
                }
                int no = Fa[act[idx]];
                while(no >= 0) {
                    if(Kokkos::atomic_exchange(&Ex[no].Flag, gclaim) == gclaim) {break;}
                    const int slot = Kokkos::atomic_fetch_add(claim_cursor, 1);
                    if(slot < claim_cap_i) {claim_list[slot] = no;}
                    else {Kokkos::atomic_store(claim_overflow, 1);}
                    if(No[no].u.d.bitflags & (1 << BITFLAG_TOPLEVEL)) {break;}
                    no = No[no].u.d.father;
                }
            });
            Kokkos::fence();
            gizmo_gpu_check_last_error("gpu_force_claim_kick_chains", n_active_cap + n_top);
            /* A chain that outran the list, or a list the drift could not take, is answered by the
               full sweep, which brings every node the list would have and more. */
            if(flags_dev[1] || gpu_device_node_list_bring_current(claim_list_dev, flags_dev[0], All.TreeNodeIndexBase,
                                                           gpu_gravity_tree_capacity(), ti_now) != 0) {
                drift_rc = gpu_force_drift_nodes(ti_now);
            } else if(flags_dev[0] > 0) {
                mode_b_host_tree_sync_nodes_from_device(claim_list_dev, flags_dev[0], claim_list_dev);
            }
        } else {
            drift_rc = gpu_force_drift_nodes(ti_now);
        }
    }
    const bool drift_ok = scratch_ok && (drift_rc == 0);
    if(scratch_ok && !drift_ok) { endrun(929703); }
    double t_fut_drift_nodes = my_second();

    /* same count the scratch was sized from, not a second read of the list */
    const int num_active = drift_ok ? n_active_cap : 0;
    if(num_active <= 0) {
        DomainNumChanged = 0;
        goto finish_mpi;
    }

    {
        struct particle_data *Pp   = gpu_particles_arena_P();
        struct gas_cell_data *Cp   = gpu_particles_arena_CellP();
        int                  *Fa   = Father;    /* UVM pointer */
        struct NODE          *No   = Nodes;     /* UVM shifted pointer */
        struct extNODE       *Ex   = Extnodes;  /* UVM pointer */
        /* The walk's vmax mirror, captured by value for the kernel. Bounded by the
           mirror that EXISTS (MaxNodes + this rank's installed foreign range), not
           by the run-wide index ceiling. */
        struct gpu_gravity_tree_soa_t *soa_u = gpu_gravity_tree_soa();
        MyGravFloat          *soa_vmax   = (soa_u ? soa_u->vmax : NULL);
        const int             tree_base_soa = All.TreeNodeIndexBase;
        const int             soa_vmax_n    = gpu_gravity_tree_capacity();   /* the ALLOCATION, not the index range */
        unsigned int         *soa_bitflags  = (soa_u ? soa_u->bitflags : NULL);
        integertime          *soa_node_ti   = (soa_u ? soa_u->node_ti : NULL);
        int                  *kick_not_current = flags_dev + 2;
        int                  *vmax_raised_cursor = flags_dev + 3;
        int                  *vmax_raised_overflow = flags_dev + 4;
        int                  *vmax_raised_list = vmax_raised_dev;
        const int             vmax_raised_cap_i = (int) vmax_cap;
        const unsigned int    kicked_bit    = (1u << BITFLAG_NODEHASBEENKICKED);
        if(bring_chains_only) {GlobFlag++;}   /* the claim pass used the previous value */
        int                   gflag = GlobFlag;
        integertime           ti_cur = ti_now;   /* captured by value into the device lambda */

#ifdef RT_SEPARATELY_TRACK_LUMPOS
        /* Pre-compute rt_source_lum_dp per active particle on CPU (thread-safe read-only). */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(num_active >= 1024)
#endif
        for(int idx = 0; idx < num_active; idx++) {
            int i = ActiveParticleList[idx];
            double lum[N_RT_FREQ_BINS];
            int active_check = rt_get_source_luminosity(i, -1, lum, P, CellP);
            Vec3<MyDouble> dp_i = P[i].dp;
            Vec3<MyDouble> rt_dp = active_check ? dp_i : Vec3<MyDouble>{};
            rt_lum_dp_dev[idx*3+0] = rt_dp[0];
            rt_lum_dp_dev[idx*3+1] = rt_dp[1];
            rt_lum_dp_dev[idx*3+2] = rt_dp[2];
        }
#endif

        /* Stage 2: GPU kick kernel — per-active-particle Father-chain walk. */
        Kokkos::parallel_for("gpu_force_kick", num_active,
            KOKKOS_LAMBDA(const int idx) {
                const int i = active_dev[idx];

                /* Read and zero P[i].dp (the arena is P itself on every build). */
                Vec3<MyDouble> dp = Pp[i].dp;
                Pp[i].dp = Vec3<MyDouble>{};

                /* How fast this particle can now move, for the ancestors' widening bound. */
                const MyFloat vmax = (MyFloat) particle_motion_speed_bound(i, Pp, Cp);

#ifdef RT_SEPARATELY_TRACK_LUMPOS
                Vec3<MyDouble> rt_dp = { rt_lum_dp_dev[idx*3+0],
                                          rt_lum_dp_dev[idx*3+1],
                                          rt_lum_dp_dev[idx*3+2] };
#endif
#ifdef DM_SCALARFIELD_SCREENING
                Vec3<MyDouble> dp_dm = (Pp[i].Type != 0) ? dp : Vec3<MyDouble>{};
#endif
#ifdef SINK_NODE_MOTION_TRACKED
                /* same predicate as the host mirror in force_kick_node, and the same one the
                   moment builders use to decide what sink_mass/sink_pos sum over */
                Vec3<MyDouble> sink_dp = (Pp[i].Type == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES) ? dp : Vec3<MyDouble>{};
#endif

                /* Walk Father chain, accumulating kicks. */
                int no = Fa[i];
                while(no >= 0) {
                    /* Every node this walk kicks must stand at the kick time, in its canonical copy
                       and in the mirror the device walks read: a kick added to a node behind it
                       would later be folded in over the wrong interval. Stage 1 guarantees it;
                       this is the check that it did. */
                    {
                        const int kk_now = no - tree_base_soa;
                        if(No[no].Ti_current != ti_cur ||
                           !soa_node_ti || kk_now < 0 || kk_now >= soa_vmax_n || soa_node_ti[kk_now] != ti_cur) {
                            Kokkos::atomic_store(kick_not_current, 1);
                            break;
                        }
                    }
                    /* dp accumulation (atomic since multiple particles share ancestors). */
                    for(int k = 0; k < 3; k++) {
                        Kokkos::atomic_add(&Ex[no].dp[k], dp[k]);
                    }
#ifdef RT_SEPARATELY_TRACK_LUMPOS
                    for(int k = 0; k < 3; k++) {
                        Kokkos::atomic_add(&Ex[no].rt_source_lum_dp[k], rt_dp[k]);
                    }
#endif
#ifdef DM_SCALARFIELD_SCREENING
                    for(int k = 0; k < 3; k++) {
                        Kokkos::atomic_add(&Ex[no].dp_dm[k], dp_dm[k]);
                    }
#endif
#ifdef SINK_NODE_MOTION_TRACKED
                    for(int k = 0; k < 3; k++) {
                        Kokkos::atomic_add(&Ex[no].sink_dp[k], sink_dp[k]);
                    }
#endif
                    const int vmax_grew = gpu_atomic_raise_myfloat(&Ex[no].vmax, vmax);
                    if(vmax_grew) {
                        if(vmax_raised_list) {
                            const int vslot = Kokkos::atomic_fetch_add(vmax_raised_cursor, 1);
                            if(vslot < vmax_raised_cap_i) {vmax_raised_list[vslot] = no;}
                            else {Kokkos::atomic_store(vmax_raised_overflow, 1);}
                        } else {
                            Kokkos::atomic_store(vmax_raised_overflow, 1);
                        }
                    }
                    /* The walk's mirror, raised with the AoS. This is the DEVICE kick
                       route; the host route raises it in force_kick_node. Both then
                       reach force_finish_kick_nodes, which raises the merged
                       top-level value. */
                    if(soa_vmax) {
                        const int kk_soa = no - tree_base_soa;
                        if(kk_soa >= 0 && kk_soa < soa_vmax_n) {
                            gpu_atomic_max_gravfloat(&soa_vmax[kk_soa], (MyGravFloat) vmax);
                            /* and that the node holds a pending kick; the bit only rises in this
                               phase, so a node already marked needs no atomic */
                            if(soa_bitflags && !(soa_bitflags[kk_soa] & kicked_bit)) {
                                Kokkos::atomic_fetch_or(&soa_bitflags[kk_soa], kicked_bit);
                            }
                        }
                    }
                    Kokkos::atomic_fetch_or(&No[no].u.d.bitflags,
                                            (unsigned int)(1 << BITFLAG_NODEHASBEENKICKED));
                    Ex[no].Ti_lastkicked = ti_cur;

                    if(No[no].u.d.bitflags & (1 << BITFLAG_TOPLEVEL)) {
                        /* Deduplicate: claim with atomic_exchange on Flag. */
                        int old_flag = Kokkos::atomic_exchange(&Ex[no].Flag, gflag);
                        if(old_flag != gflag) {
                            int slot = Kokkos::atomic_fetch_add(domain_count_dev, 1);
                            if(slot < ntop) { domain_list_dev[slot] = no; }
                        }
                        break;
                    }
                    no = No[no].u.d.father;
                }
            });
        Kokkos::DefaultExecutionSpace{}.fence();
        gizmo_gpu_check_last_error("gpu_force_kick", num_active);
        if(flags_dev[2]) {
            printf("Task=%d gpu_force_update_tree: a node on a kick chain was not current at the kick time; its kick would be folded over the wrong interval\n", ThisTask);
            fflush(stdout);
            endrun(929705);
        }
        if(mode_b_host_tree_view_if_ready() != nullptr) {
            if(flags_dev[4] || !vmax_raised_dev) {
                mode_b_host_tree_refresh_nodes_from_device();
            } else if(flags_dev[3] > 0) {
                /* vmax_raised_dev is a subset of the kicked chains handled immediately below for GravHostTreeView. */
                mode_b_host_tree_sync_nodes_from_device(vmax_raised_dev, flags_dev[3], vmax_raised_dev, false);
            }
        }
        /* GravHostTreeView carries dp[] and bitflags for every kicked node (not only vmax raises). */
        if(grav_host_tree_is_active() && num_active > 0) {
            if(bring_chains_only && !flags_dev[1] && claim_list_dev && flags_dev[0] > 0) {
                grav_host_tree_sync_nodes_from_device(claim_list_dev, flags_dev[0], claim_list_dev);
            } else {
                grav_host_tree_invalidate();
            }
        }

        /* The kernel clamps its writes to the DomainList slice, so a count past
         * that slice would hand the exchange indices it never wrote. One claim
         * per distinct top-level node makes this unreachable; say so loudly
         * rather than pass on a count the buffer does not back. */
        DomainNumChanged = domain_count_dev[0];
        if(DomainNumChanged > ntop) {
            printf("Task=%d gpu_force_update_tree: %d changed top-level nodes exceeds the %d-entry list\n",
                   ThisTask, DomainNumChanged, ntop);
            fflush(stdout);
            DomainNumChanged = ntop;
            endrun(929704);
        }
    }

finish_mpi:
    /* Stage 3: host-side MPI Allgatherv + ancestor apply.
     * force_finish_kick_nodes reads DomainList (now UVM), DomainNumChanged, and
     * writes to Extnodes/Nodes (UVM) — all coherent after Kokkos::fence() above. */
    force_finish_kick_nodes();

    /* Restore global DomainList to NULL; keep retained scratch, free oversized transient ones. */
    DomainList = NULL;
    if(scratch_transient && scratch_dev) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(scratch_dev);}

    PRINT_STATUS(" ..Tree has been updated dynamically (GPU)");

}




/* =========================================================================
 * gpu_force_update_hmax_local -- the local part of force_update_hmax on the device.
 *
 * The host form drifts each active element's chain of parent nodes up to the first node already current, then
 * raises the chain's kernel-length bands (scalar hmax, divVmax, the six per-type bands) while they grow, listing
 * each top-level node reached.  Here the same three steps run on the device, so the host writes none of those
 * node pages between device updates:
 *   1. claim: each chain, up to its first node current at this time, is listed once (a node stamped by another
 *      lane is that lane's from there up) -- the set the host's serial drift visits;
 *   2. the listed nodes brought current by the device drift (gpu_device_node_list_bring_current), the same
 *      per-node arithmetic as the host's force_drift_node;
 *   3. the band raise with atomics, and the changed top-level nodes listed once (an atomic stamp).
 * After the exchange, gpu_force_update_hmax_release publishes the claimed nodes' mirrors again, so they carry the
 * raised bands (local and remote) as the host route's later publication of the nodes it drifted would.
 * The bands are maxima, so the result does not depend on the order the lanes run in; the changed-node list is a
 * set, and every reader of it (the pack, the exchange, the apply) is order-independent.
 * ========================================================================= */
namespace {

void gpu_force_update_safe_free_device(void *ptr)
{
    if(!ptr) {return;}
    try {
        gizmo_gpu_free_device(ptr);
    } catch(...) {
        gizmo_fatal_hard_exit_reviewed(90001020, "gpu_force_update: DeviceBuffer free fence failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
}

using DeviceBuffer = std::unique_ptr<void, decltype(&gpu_force_update_safe_free_device)>;

/* Rank-local scratch failures may fall back. Drain the default execution space
 * before unwinding allocations that a submitted kernel could still reference. */
void scan_recover(const char *site)
{
    try {Kokkos::fence(site);}
    catch(...) {
        gizmo_fatal_hard_exit_reviewed(90009001, site, __FILE__, __LINE__, __FUNCTION__);
    }
}

/* Take a snapshot of the active index list for a rank-local device pass. Callers
 * preflight the combined index and output allocation, and synchronize before releasing it. */
DeviceBuffer scan_active_indices(int count, const char *label)
{
    const size_t bytes = (size_t) count * sizeof(int);
    DeviceBuffer active(gizmo_gpu_alloc_device(bytes, label), gpu_force_update_safe_free_device);
    if(active && !gizmo_gpu_copy_to_device_staged(active.get(), ActiveParticleList.data(), bytes)) {active.reset();}
    return active;
}

KOKKOS_INLINE_FUNCTION GpuHmaxParticle hmax_particle(int i, const particle_data *pp, double max_kernel_radius)
{
    if(!(pp[i].Mass > 0)) {return {0., 0., 0., -1, 0};}
    const int type = pp[i].Type;
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
    const int scalar_eligible = 1;
    const double radius = type == 0 ? pp[i].KernelRadius : pp[i].AGS_KernelRadius;
#else
    const int scalar_eligible = type == 0;
    const double radius = type == 0 ? pp[i].KernelRadius : 0.;
#endif
    return {force_hmax_per_type_radius(pp[i], max_kernel_radius),
            scalar_eligible ? DMIN(radius, max_kernel_radius) : 0.,
            particle_radius_growth_rate(i, pp), type,
            particle_radius_drifts_with_divergence_P(i, pp)};
}

struct ActiveBins {
    uint64_t mask;
    KOKKOS_INLINE_FUNCTION bool operator[](int bin) const {return (mask >> bin) & 1u;}
};

} // namespace

#define GIZMO_TIMESTEP_ASSIGN_DEVICE
#include "../core/timestep_functions.h"
#undef GIZMO_TIMESTEP_ASSIGN_DEVICE

#include "../domain/domain_cost_functions.h"

namespace {

struct TimestepProposalException {
    int slot;
    int id;
};

constexpr int timestep_inline_exception_cap = 32;

struct TimestepDeviceSummary {
    TimestepCommitSummary commit;
    TimestepProposalException inline_exceptions[timestep_inline_exception_cap];
};

struct TimestepProposalOverride {
    TimestepBinEntry proposal;
    int id;
};

TimestepDeviceSummary *timestep_summary_dev = nullptr;
TimestepDeviceSummary *timestep_summary_pin = nullptr;
TimestepProposalOverride *timestep_overrides_dev = nullptr;
size_t timestep_overrides_cap = 0;

} // namespace

static char *acquire_gather_dev_buf(size_t need_bytes, bool &transient, const char *label);

bool gpu_timestep_commit(TimestepCommitSummary &summary, int count, double dt_displacement,
                         integertime min_step, integertime max_step)
{
#ifdef GIZMO_TIMESTEP_DEVICE_SUPPORTED
#ifdef IO_GRADUAL_SNAPSHOT_RESTART
    if(RestartFlag == 2 && All.Ti_Current == 0) {return false;}
#endif
    const double dt_turb_driving =
#if defined(TURB_DRIVING) && !defined(TURB_DRIVING_UPDATE_FORCE_ON_TURBUPDATE)
        1.9 * st_return_dt_between_updates();
#else
        0.0;
#endif
    summary.bins.load_totals();
    if(count == 0) {return true;}
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
    } catch(const std::exception &) {
        return false;
    }
    StepActiveDeviceView active;
    const int *indices = step_borrow_active_device(active) && active.count == count
                       ? active.ids : step_active_device_ids();
    if(!indices) {return false;}
    const size_t bytes = size_t(count) * sizeof(TimestepProposalException);
    bool transient = false;
    char *scratch = acquire_gather_dev_buf(bytes, transient, "step_timestep_exceptions");
    if(!scratch) {return false;}
    auto *exception_slots = reinterpret_cast<TimestepProposalException *>(scratch);
    if(!timestep_summary_dev) {
        timestep_summary_dev = static_cast<TimestepDeviceSummary *>(
            gizmo_gpu_alloc_device(sizeof(TimestepDeviceSummary), "step_timestep_summary_dev"));
    }
    if(!timestep_summary_pin) {
        timestep_summary_pin = static_cast<TimestepDeviceSummary *>(
            gizmo_gpu_alloc_pinned_host(sizeof(TimestepDeviceSummary), "step_timestep_summary_pin"));
    }
    if(!timestep_summary_dev || !timestep_summary_pin) {
        if(transient) {gpu_force_update_safe_free_device(scratch);}
        return false;
    }
    // Reserve the exception buffers before adopting a host-owned bin epoch.
    bool host_bins = false;
    if(!step_prepare_timestep_membership(host_bins)) {
        if(transient) {gpu_force_update_safe_free_device(scratch);}
        return false;
    }
    auto *d_summary = timestep_summary_dev;
    auto *h_summary = timestep_summary_pin;
    h_summary->commit = summary;
    auto *result = &d_summary->commit;
    auto *inline_exceptions = d_summary->inline_exceptions;
    static_assert(TIMEBINS <= 64, "active time bins must fit the device mask");
    ActiveBins active_bins{0};
    for(int bin = 0; bin < TIMEBINS; ++bin) {
        if(TimeBinActive[bin]) {active_bins.mask |= uint64_t(1) << bin;}
    }
#ifdef SUPER_TIMESTEP_DIFFUSION
    const SuperTimestepDenoms super_denoms = make_super_timestep_denoms();
#endif
    using namespace particle_arena;
    constexpr FieldMask sink_reads =
#ifdef GIZMO_TIMESTEP_SINK_DEVICE
        fields(FG_SINK);
#else
        0;
#endif
    const FieldMask reads = fields(FG_GEOM) | fields(FG_HYDRO_PRIM) | fields(FG_HYDRO_ACCUM)
                          | fields(FG_THERM_COOL) | fields(FG_RT) | sink_reads;
    constexpr FieldMask tidal_reads =
#if defined(TIDAL_TIMESTEP_CRITERION) || defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)
        fields(FG_TIDAL);
#else
        0;
#endif
    constexpr FieldMask tidal_writes =
#if defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION) || (defined(TIDAL_TIMESTEP_CRITERION) && defined(ADAPTIVE_TREEFORCE_UPDATE))
        fields(FG_TIDAL);
#else
        0;
#endif
    constexpr FieldMask sink_writes =
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
        fields(FG_SINK);
#else
        0;
#endif
    auto phase = device_begin(reads | tidal_reads, fields(FG_TIMEBIN) | tidal_writes | sink_writes, "step_timestep_propose");
    auto *pp = phase.p;
    auto *cell = phase.cell;
    const integertime now = All.Ti_Current;
    const Kokkos::DefaultExecutionSpace exec;
    using Raw = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    /* Wave 78W: commit every non-exception particle inline inside step_timestep_proposals using a
     * DeviceSpace+Pinned summary (zero SharedSpace HMM faults, zero proposals[] HBM round-trip,
     * zero full-count step_timestep_commit or zoom scan on zero-exception steps). Safety invariant:
     * any failure after step_timestep_proposals launches sets ok=false and triggers the unconditional
     * controlled stop (90001005) below — host fallback never replays after particle writes begin. */
    bool ok = false;
    try {
        Kokkos::deep_copy(exec,
                          Kokkos::View<TimestepCommitSummary*, GIZMO_KOKKOS_DEVICE_SPACE, Raw>(result, 1),
                          Kokkos::View<const TimestepCommitSummary*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Raw>(&h_summary->commit, 1));
        Kokkos::parallel_for("step_timestep_proposals", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int j) {
            const int i = indices[j];
            volatile int host_physics = 0;
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
            host_physics |= pp[i].Type == 3;
#endif
#if defined(SINK_PARTICLES) && !defined(GIZMO_TIMESTEP_SINK_DEVICE)
            host_physics |= pp[i].Type == 5;
#endif
#if (defined(GIZMO_TIMESTEP_STELLAR_AGE) || (defined(GALSF) && !defined(CHIMES))) && !defined(GIZMO_TIMESTEP_STELLAR_AGE_DEVICE)
            host_physics |= is_galsf_stellar_candidate_type(pp[i].Type, All.ComovingIntegrationOn) && pp[i].Mass > 0;
#endif
            // Host accounting uses the previous step's transport limit and
            // dilation. Sample them before proposing, then charge only a
            // successful row so exception replay can record its own work.
            const bool gas = pp[i].Type == 0;
            const float gas_work = gas && !host_physics ? (float)domain_gas_work_weight_core(i, pp, cell) : 0.f;
            double aphys;
            const integertime raw = host_physics ? -1 : timestep_raw_step(i, &aphys, 0, dt_displacement, dt_turb_driving, pp, cell, active_bins.mask
#ifdef SUPER_TIMESTEP_DIFFUSION
                                                                           , super_denoms
#endif
                                                                           );
            if(raw < 0) {
                const int slot = Kokkos::atomic_fetch_add(&result->host_proposals, 1);
                const TimestepProposalException exception{j, i};
                exception_slots[slot] = exception;
                if(slot < timestep_inline_exception_cap) {inline_exceptions[slot] = exception;}
                return;
            }
            if(gas) {
                cell[i].HydroWorkEstimate += gas_work;
                cell[i].MinHydroWorkBin = min_work_bin(cell[i].MinHydroWorkBin, (signed char)pp[i].TimeBin);
            }
#if defined(GALSF) && !defined(CHIMES) && defined(GIZMO_TIMESTEP_STELLAR_AGE_DEVICE)
            else if(is_galsf_stellar_candidate_type(pp[i].Type, All.ComovingIntegrationOn) && pp[i].Mass > 0) {
                const double star_age = evaluate_stellar_age_Gyr_core(i, pp);
                const double weight = (star_age > 0.1) ? 3.125 : ((star_age > 0.035) ? 5.0 : 10.0);
                pp[i].ExtraWorkEstimate += (float)weight;
                pp[i].MinExtraWorkBin = min_work_bin(pp[i].MinExtraWorkBin, (signed char)pp[i].TimeBin);
            }
#endif
            const auto step = timestep_resolve_bin(raw, pp[i].TimeBin, now, active_bins);
            if(step.flags) {Kokkos::atomic_fetch_or(&result->flags, step.flags);}
            step_move_timebin(result->bins, i, step.bin, pp, cell, true);
            pp[i].Ti_begstep += pp[i].dt_step;
            pp[i].dt_step = step.ti;
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
            update_sink_gas_search_schedule(i, pp, now);
#endif
        });
        Kokkos::deep_copy(exec,
                          Kokkos::View<TimestepDeviceSummary*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Raw>(h_summary, 1),
                          Kokkos::View<const TimestepDeviceSummary*, GIZMO_KOKKOS_DEVICE_SPACE, Raw>(d_summary, 1));
        OTH_CONTROL_SITE(TimestepSummaryFence);
        exec.fence("step_timestep_summary");
        ok = !gizmo_gpu_check_last_error("step_timestep_summary", count);
    } catch(...) {
        scan_recover("step_timestep_proposals");
    }
    device_end(phase);

    // These lanes use host-only stellar/sink/zoom criteria or need the timestep failure diagnostic.
    // Non-exception particles were already committed inline above; commit only the n exceptions here.
    if(ok && h_summary->commit.host_proposals) {
        OTH_HOST_ACQ_SITE(TimestepExceptionsHost, true);
        OTH_HOT_DEP_IF(true);
        try {
            const int n_exc = h_summary->commit.host_proposals;
            std::vector<TimestepProposalException> exceptions((size_t)n_exc);
            std::vector<TimestepProposalOverride> overrides((size_t)n_exc);
            if(n_exc <= timestep_inline_exception_cap) {
                std::copy_n(h_summary->inline_exceptions, exceptions.size(), exceptions.begin());
            } else {
                ok = gizmo_gpu_copy_from_device_staged(exceptions.data(), exception_slots,
                                                       exceptions.size() * sizeof(TimestepProposalException));
            }
            if(ok) {
                std::sort(exceptions.begin(), exceptions.end(),
                          [](const auto &a, const auto &b) {return a.slot < b.slot;});
                for(size_t k = 0; k < exceptions.size(); ++k) {
                    const int i = exceptions[k].id;
                    domain_record_step_work(i);
                    overrides[k] = {host_timestep_proposal(i, min_step, max_step), i};
                }
                const int n = int(exceptions.size());
                if(size_t(n) > timestep_overrides_cap || !timestep_overrides_dev) {
                    const size_t grow_n = std::max<size_t>(size_t(n), 32u);
                    auto *fresh = static_cast<TimestepProposalOverride *>(
                        gizmo_gpu_alloc_device(grow_n * sizeof(TimestepProposalOverride), "step_host_timestep_overrides"));
                    if(fresh) {
                        if(timestep_overrides_dev) {gizmo_gpu_free_device_unfenced(timestep_overrides_dev);}
                        timestep_overrides_dev = fresh;
                        timestep_overrides_cap = grow_n;
                    } else {
                        ok = false;
                    }
                }
                TimestepProposalOverride *d_ov = timestep_overrides_dev;
                if(ok) {
                    ok = gizmo_gpu_copy_to_device_staged(d_ov, overrides.data(),
                                                        overrides.size() * sizeof(TimestepProposalOverride));
                }
                if(ok) {
                    auto commit = device_begin(reads, fields(FG_TIMEBIN) | sink_writes, "step_timestep_commit");
                    auto *cp_p = commit.p;
                    auto *cp_cell = commit.cell;
                    try {
                        Kokkos::parallel_for("step_timestep_commit_exceptions", Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(int k) {
                            const auto &entry = d_ov[k];
                            const int i = entry.id;
                            const auto step = entry.proposal;
                            if(step.flags) {Kokkos::atomic_fetch_or(&result->flags, step.flags);}
                            step_move_timebin(result->bins, i, step.bin, cp_p, cp_cell, true);
                            cp_p[i].Ti_begstep += cp_p[i].dt_step;
                            cp_p[i].dt_step = step.ti;
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
                            update_sink_gas_search_schedule(i, cp_p, now);
#endif
                        });
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM
                        /* Invariant: step_timestep_proposals unconditionally sets host_physics |= (Type == 3)
                         * under SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM, so every Type==3 active particle enters
                         * exceptions[] (sorted in exact slot j order). Scan only the n exceptions on device
                         * to read device-canonical Pos/Mass. (Must revert to full-count if Type==3 ever goes device-native.) */
                        Kokkos::parallel_scan("step_timestep_zoom_targets", Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(int k, int &sum, bool final) {
                            const int i = d_ov[k].id;
                            if(cp_p[i].Type == 3 && cp_p[i].Mass > 0) {
                                if(final && sum < SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM) {
                                    result->zoom_ids[sum] = i;
                                    result->zoom_mass[sum] = cp_p[i].Mass;
                                    for(int d = 0; d < 3; ++d) {result->zoom_pos[sum][d] = cp_p[i].Pos[d];}
                                }
                                ++sum;
                            }
                            if(final && k == n - 1) {result->zoom_count = IMIN(sum, SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM);}
                        });
#endif
                        Kokkos::deep_copy(exec,
                                          Kokkos::View<TimestepCommitSummary*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Raw>(&h_summary->commit, 1),
                                          Kokkos::View<const TimestepCommitSummary*, GIZMO_KOKKOS_DEVICE_SPACE, Raw>(result, 1));
                        OTH_CONTROL_SITE(TimestepExceptionsFence);
                        exec.fence("step_timestep_exception_commit");
                        ok = !gizmo_gpu_check_last_error("step_timestep_exception_commit", n);
                    } catch(...) {
                        scan_recover("step_timestep_exception_commit");
                        ok = false;
                    }
                    device_end(commit);
                }
            }
        } catch(...) {
            scan_recover("step_timestep_host_overrides");
            ok = false;
        }
    }
    if(ok) {
        try {
            step_finish_timestep_membership(h_summary->commit.bins.count, host_bins);
            if(!host_bins) {
                if(!step_discrete_particle_storage()) {
                    OTH_CONTROL_SITE(TimestepMembershipFence);
                    Kokkos::DefaultExecutionSpace().fence("step_timestep_membership");
                }
                ok = !gizmo_gpu_check_last_error("step_timestep_membership", count);
            }
        } catch(...) {
            scan_recover("step_timestep_membership");
            ok = false;
        }
    }
    if(ok) {summary = h_summary->commit;}
    else {
        gizmo_request_controlled_stop(90001005, "GPU timestep phase failed after it began writing particles",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
    if(transient) {gpu_force_update_safe_free_device(scratch);}
    return true;
#else
    (void)summary; (void)count; (void)dt_displacement; (void)min_step; (void)max_step;
    return false;
#endif
}

void gpu_timestep_release()
{
    if(timestep_summary_dev || timestep_summary_pin || timestep_overrides_dev) {
        Kokkos::fence("gpu_timestep_release");
    }
    if(timestep_summary_dev) {gizmo_gpu_free_device_unfenced(timestep_summary_dev); timestep_summary_dev = nullptr;}
    if(timestep_summary_pin) {gizmo_gpu_free_pinned_host(timestep_summary_pin); timestep_summary_pin = nullptr;}
    if(timestep_overrides_dev) {gizmo_gpu_free_device_unfenced(timestep_overrides_dev); timestep_overrides_dev = nullptr;}
    timestep_overrides_cap = 0;
}

static char *acquire_gather_dev_buf(size_t need_bytes, bool &transient, const char *label)
{
    transient = false;
    if(need_bytes <= g_gather_dev_cap && g_gather_dev_buf) {
        return g_gather_dev_buf;
    }
    if(!gizmo_device_has_room(need_bytes, 0.5)) {
        return NULL;
    }
    if(need_bytes <= GIZMO_FORCE_UPDATE_RETAIN_CAP) {
        if(g_gather_dev_buf) {
            Kokkos::fence();
            gizmo_gpu_free_device(g_gather_dev_buf);
            g_gather_dev_buf = NULL;
            g_gather_dev_cap = 0;
        }
        char *nb = (char *) gizmo_gpu_alloc_device(need_bytes, label);
        if(nb) {
            g_gather_dev_buf = nb;
            g_gather_dev_cap = need_bytes;
        }
        return nb;
    }
    char *nb = (char *) gizmo_gpu_alloc_device(need_bytes, label);
    transient = (nb != NULL);
    return nb;
}

bool gpu_timestep_zoom_minmax(int count, integertime *ti_min_out, integertime *ti_max_out)
{
#if !defined(FORCE_EQUAL_TIMESTEPS) && defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    if(count <= 0 || !ti_min_out || !ti_max_out || !P) {return false;}
    if(!gpu_domain_takes(count)) {return false;}
    auto active = scan_active_indices(count, "timestep_zoom_act");
    if(!active) {return false;}
    const int *indices = static_cast<const int *>(active.get());
    const particle_data *pp = P;
    integertime lo = TIMEBASE, hi = 0;
    bool ok = false;
    try {
        Kokkos::parallel_reduce("gpu_timestep_zoom_minmax", count,
            KOKKOS_LAMBDA(const int k, integertime &lmin, integertime &lmax) {
                const int iz = indices[k];
                const integertime ts = (pp[iz].Type != 3) ? pp[iz].dt_step : TIMEBASE;
                if(ts < lmin) {lmin = ts;}
                if(ts > lmax) {lmax = ts;}
            }, Kokkos::Min<integertime>(lo), Kokkos::Max<integertime>(hi));
        if(!gizmo_gpu_check_last_error("gpu_timestep_zoom_minmax", count)) {
            ok = true;
        }
    } catch(...) {
        scan_recover("gpu_timestep_zoom_minmax");
        ok = false;
    }
    if(ok) {
        *ti_min_out = lo;
        *ti_max_out = hi;
        return true;
    }
    return false;
#else
    (void) count; (void) ti_min_out; (void) ti_max_out;
    return false;
#endif
}

static int             *g_hmax_gather_idx_dev = NULL;
static int              g_hmax_gather_idx_cap = 0;
static GpuHmaxParticle *g_hmax_gather_out_dev = NULL;
static int              g_hmax_gather_out_cap = 0;
static GpuHmaxParticle *g_hmax_gather_out_pin = NULL;
static int              g_hmax_gather_pin_cap = 0;
static bool             g_hmax_gather_in_use  = false;
static constexpr int    GIZMO_HMAX_GATHER_RETAIN_MAX = 262144;

extern "C" int gpu_hmax_gather_trim_if_idle(void)
{
    if(g_hmax_gather_in_use) {return 0;}
    if(!g_hmax_gather_idx_dev && !g_hmax_gather_out_dev && !g_hmax_gather_out_pin) {return 0;}
    Kokkos::fence("gpu_hmax_gather_trim");
    if(g_hmax_gather_idx_dev) { gizmo_gpu_free_device(g_hmax_gather_idx_dev); g_hmax_gather_idx_dev = NULL; }
    g_hmax_gather_idx_cap = 0;
    if(g_hmax_gather_out_dev) { gizmo_gpu_free_device(g_hmax_gather_out_dev); g_hmax_gather_out_dev = NULL; }
    g_hmax_gather_out_cap = 0;
    if(g_hmax_gather_out_pin) { Kokkos::kokkos_free<GIZMO_KOKKOS_PINNED_HOST_SPACE>(g_hmax_gather_out_pin); g_hmax_gather_out_pin = NULL; }
    g_hmax_gather_pin_cap = 0;
    return 1;
}

extern "C" void gpu_hmax_gather_release(void)
{
    g_hmax_gather_in_use = false;
    (void) gpu_hmax_gather_trim_if_idle();
}

bool gpu_hmax_gather_particles(GpuHmaxParticle *result, int count)
{
    if(!result || count <= 0 || gizmo_gpu_default_space_is_host()) {return false;}
    const struct global_data_all_processes *host_all = gizmo_host_all_ptr();
    const bool hbm_default_hmax =
        (host_all->GPUParticleLoopOffloadMinCount < 0 && host_all->GPUElementOffloadMinCount < 0 && count >= 1024);
    const bool allow = gpu_domain_takes(count) || (step_discrete_particle_storage() && count >= 256)
        || (gizmo_particle_storage_is_device_resident() && hbm_default_hmax);
    if(!allow) {return false;}
    const int *resident_indices = step_active_device_ids();
    const size_t idx_bytes = (size_t) count * sizeof(int);
    const size_t out_bytes = (size_t) count * sizeof(GpuHmaxParticle);
    const bool retain = (!g_hmax_gather_in_use && count <= GIZMO_HMAX_GATHER_RETAIN_MAX);
    const size_t grow_bytes =
        ((!resident_indices && (!retain || count > g_hmax_gather_idx_cap)) ? idx_bytes : 0u) +
        ((!retain || count > g_hmax_gather_out_cap) ? out_bytes : 0u);
    if(grow_bytes > 0 && !gizmo_device_has_room(grow_bytes, 0.5)) {return false;}
    GIZMO_GPU_ENSURE_ALL_FRESH();

    if(!resident_indices && (size_t) count > ActiveParticleList.size()) {return false;}
    int *d_idx = NULL;
    GpuHmaxParticle *d_out = NULL;
    DeviceBuffer tmp_idx(NULL, gpu_force_update_safe_free_device);
    DeviceBuffer tmp_out(NULL, gpu_force_update_safe_free_device);
    struct HmaxGatherGuard {
        bool &flag;
        bool active;
        explicit HmaxGatherGuard(bool &f) : flag(f), active(false) {}
        void engage() { flag = true; active = true; }
        ~HmaxGatherGuard() { if(active) { flag = false; } }
    } gather_guard(g_hmax_gather_in_use);
    if(retain) {
        gather_guard.engage();
        if(!resident_indices && (count > g_hmax_gather_idx_cap || !g_hmax_gather_idx_dev)) {
            if(g_hmax_gather_idx_dev) {
                Kokkos::fence();
                gizmo_gpu_free_device(g_hmax_gather_idx_dev);
                g_hmax_gather_idx_dev = NULL;
                g_hmax_gather_idx_cap = 0;
            }
            const int cap = (count < 1024) ? 1024 : std::min(GIZMO_HMAX_GATHER_RETAIN_MAX, count + (count >> 1));
            g_hmax_gather_idx_dev = (int *) gizmo_gpu_alloc_device((size_t) cap * sizeof(int), "hmax_active_indices");
            if(!g_hmax_gather_idx_dev) {return false;}
            g_hmax_gather_idx_cap = cap;
        }
        if(count > g_hmax_gather_out_cap || !g_hmax_gather_out_dev) {
            if(g_hmax_gather_out_dev) {
                Kokkos::fence();
                gizmo_gpu_free_device(g_hmax_gather_out_dev);
                g_hmax_gather_out_dev = NULL;
                g_hmax_gather_out_cap = 0;
            }
            const int cap = (count < 1024) ? 1024 : std::min(GIZMO_HMAX_GATHER_RETAIN_MAX, count + (count >> 1));
            g_hmax_gather_out_dev = (GpuHmaxParticle *) gizmo_gpu_alloc_device((size_t) cap * sizeof(GpuHmaxParticle), "hmax_particle_inputs");
            if(!g_hmax_gather_out_dev) {return false;}
            g_hmax_gather_out_cap = cap;
        }
        if(count > g_hmax_gather_pin_cap || !g_hmax_gather_out_pin) {
            if(g_hmax_gather_out_pin) {
                Kokkos::fence();
                Kokkos::kokkos_free<GIZMO_KOKKOS_PINNED_HOST_SPACE>(g_hmax_gather_out_pin);
                g_hmax_gather_out_pin = NULL;
                g_hmax_gather_pin_cap = 0;
            }
            const int cap = (count < 1024) ? 1024 : std::min(GIZMO_HMAX_GATHER_RETAIN_MAX, count + (count >> 1));
            try {
                g_hmax_gather_out_pin = (GpuHmaxParticle *) Kokkos::kokkos_malloc<GIZMO_KOKKOS_PINNED_HOST_SPACE>("hmax_particle_pin", (size_t) cap * sizeof(GpuHmaxParticle));
                if(g_hmax_gather_out_pin) {g_hmax_gather_pin_cap = cap;}
            } catch(...) {
                g_hmax_gather_out_pin = NULL;
                g_hmax_gather_pin_cap = 0;
            }
        }
        d_idx = g_hmax_gather_idx_dev;
        d_out = g_hmax_gather_out_dev;
    } else {
        if(!resident_indices) {
            tmp_idx.reset(gizmo_gpu_alloc_device(idx_bytes, "hmax_active_indices"));
            if(!tmp_idx) {return false;}
        }
        tmp_out.reset(gizmo_gpu_alloc_device(out_bytes, "hmax_particle_inputs"));
        if(!tmp_out) {return false;}
        d_idx = static_cast<int *>(tmp_idx.get());
        d_out = static_cast<GpuHmaxParticle *>(tmp_out.get());
    }

    const int *indices = resident_indices ? resident_indices : d_idx;
    GpuHmaxParticle *records = d_out;
    const particle_data *pp = P;
    const double radius = All.MaxKernelRadius;
    const Kokkos::DefaultExecutionSpace exec;
    using Mem = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    try {
        if(!resident_indices) {
            Kokkos::deep_copy(exec,
                              Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Mem>(d_idx, (size_t) count),
                              Kokkos::View<const int *, Kokkos::HostSpace, Mem>(ActiveParticleList.data(), (size_t) count));
        }
        Kokkos::parallel_for("gpu_hmax_pack_inputs", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<int>>(exec, 0, count),
            KOKKOS_LAMBDA(int j) {
                records[j] = hmax_particle(indices[j], pp, radius);
            });
        if(retain && g_hmax_gather_out_pin && g_hmax_gather_pin_cap >= count) {
            Kokkos::deep_copy(exec,
                              Kokkos::View<GpuHmaxParticle *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Mem>(g_hmax_gather_out_pin, (size_t) count),
                              Kokkos::View<const GpuHmaxParticle *, GIZMO_KOKKOS_DEVICE_SPACE, Mem>(d_out, (size_t) count));
            exec.fence("gpu_hmax_pack_inputs");
            if(gizmo_gpu_check_last_error("gpu_hmax_pack_inputs", count)) {return false;}
            std::memcpy(result, g_hmax_gather_out_pin, out_bytes);
            return true;
        }
        exec.fence("gpu_hmax_pack_inputs");
    } catch(...) {
        scan_recover("gpu_hmax_pack_inputs");
        return false;
    }
    return !gizmo_gpu_check_last_error("gpu_hmax_pack_inputs", count)
           && gizmo_gpu_copy_from_device_staged(result, records, out_bytes);
}

bool gpu_source_reach_gather_particles(GpuSourceReachParticle *result, int count, integertime ti_now)
{
    if(!result || count < 256 || !gpu_domain_device_storage_active()) {return false;}
    static constexpr int SRM_CHUNK = 65536;
    const int chunk_cap = (count < SRM_CHUNK) ? count : SRM_CHUNK;
    const size_t need_bytes = (size_t) chunk_cap * sizeof(GpuSourceReachParticle);
    bool transient = false;
    char *dev_buf = acquire_gather_dev_buf(need_bytes, transient, "srm_gather_dev");
    if(!dev_buf) {return false;}
    auto release_if_transient = [&]() {
        if(transient && dev_buf) {gizmo_gpu_free_device(dev_buf); dev_buf = NULL;}
    };
    GpuSourceReachParticle *d_out = (GpuSourceReachParticle *) dev_buf;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const particle_data *pp = P;
    const double max_kernel_radius = (double) All.MaxKernelRadius;
    for(int base = 0; base < count; base += chunk_cap) {
        const int n = (count - base < chunk_cap) ? (count - base) : chunk_cap;
        try {
            Kokkos::parallel_for("gpu_source_reach_pack", n, KOKKOS_LAMBDA(int j) {
                const int p = base + j;
                if(!(pp[p].Mass > 0)) {
                    d_out[j].pos[0] = 0.0;
                    d_out[j].pos[1] = 0.0;
                    d_out[j].pos[2] = 0.0;
                    d_out[j].radius = 0.0;
                    d_out[j].type   = -1;
                    d_out[j].behind = 0;
                } else {
                    d_out[j].pos[0] = (double) pp[p].Pos[0];
                    d_out[j].pos[1] = (double) pp[p].Pos[1];
                    d_out[j].pos[2] = (double) pp[p].Pos[2];
                    d_out[j].radius = force_hmax_per_type_radius(pp[p], max_kernel_radius);
                    d_out[j].type   = pp[p].Type;
                    d_out[j].behind = (pp[p].Ti_current != ti_now) ? 1 : 0;
                }
            });
            Kokkos::DefaultExecutionSpace{}.fence("gpu_source_reach_pack");
        } catch(...) {
            scan_recover("gpu_source_reach_pack");
            release_if_transient();
            return false;
        }
        if(gizmo_gpu_check_last_error("gpu_source_reach_pack", n)
           || !gizmo_gpu_copy_from_device_staged(result + base, d_out, (size_t) n * sizeof(GpuSourceReachParticle))) {
            release_if_transient();
            return false;
        }
    }
    release_if_transient();
    return true;
}

#ifdef RT_SOURCE_INJECTION
namespace {
struct RtSrcCandPair {
    int order;
    int idx;
};
constexpr int RT_SRC_CAND_FAST_PIN_CAP = 4096;
struct RtSourceCandPool {
    RtSrcCandPair *d_fast = nullptr;
    int *d_out = nullptr;
    int *d_cnt = nullptr;
    int *h_cnt_pin = nullptr;
    RtSrcCandPair *h_pairs_pin = nullptr;
    int cap = 0;
    bool hook_registered = false;

    void release() {
        if(d_fast)      {gizmo_gpu_free_device(d_fast); d_fast = nullptr;}
        if(d_out)       {gizmo_gpu_free_device(d_out); d_out = nullptr;}
        if(d_cnt)       {gizmo_gpu_free_device(d_cnt); d_cnt = nullptr;}
        if(h_cnt_pin)   {gizmo_gpu_free_pinned_host(h_cnt_pin); h_cnt_pin = nullptr;}
        if(h_pairs_pin) {gizmo_gpu_free_pinned_host(h_pairs_pin); h_pairs_pin = nullptr;}
        cap = 0;
    }
};
RtSourceCandPool g_rt_src_cand_pool;
constexpr int RT_SRC_CAND_POOL_RETAIN_CAP = 2 * 1024 * 1024;

void release_rt_source_cand_pool()
{
    g_rt_src_cand_pool.release();
}

bool ensure_rt_source_cand_fast_pool()
{
    if(!g_rt_src_cand_pool.hook_registered) {
        try {
            Kokkos::push_finalize_hook(release_rt_source_cand_pool);
            g_rt_src_cand_pool.hook_registered = true;
        } catch(const std::bad_alloc &) {
            return false;
        }
    }
    if(!g_rt_src_cand_pool.d_cnt) {
        g_rt_src_cand_pool.d_cnt = static_cast<int *>(gizmo_gpu_alloc_device(sizeof(int), "rt_src_cand_cnt_d"));
        if(!g_rt_src_cand_pool.d_cnt) {return false;}
    }
    if(!g_rt_src_cand_pool.d_fast) {
        const size_t bytes = (size_t) RT_SRC_CAND_FAST_PIN_CAP * sizeof(RtSrcCandPair);
        if(!gizmo_device_has_room(bytes, 0.5)) {return false;}
        g_rt_src_cand_pool.d_fast = static_cast<RtSrcCandPair *>(gizmo_gpu_alloc_device(bytes, "rt_src_cand_fast_d"));
        if(!g_rt_src_cand_pool.d_fast) {return false;}
    }
    if(!g_rt_src_cand_pool.h_cnt_pin) {
        g_rt_src_cand_pool.h_cnt_pin = static_cast<int *>(gizmo_gpu_alloc_pinned_host(sizeof(int), "rt_src_cand_cnt_h"));
        if(!g_rt_src_cand_pool.h_cnt_pin) {return false;}
    }
    if(!g_rt_src_cand_pool.h_pairs_pin) {
        g_rt_src_cand_pool.h_pairs_pin = static_cast<RtSrcCandPair *>(
            gizmo_gpu_alloc_pinned_host((size_t) RT_SRC_CAND_FAST_PIN_CAP * sizeof(RtSrcCandPair), "rt_src_cand_pairs_h"));
        if(!g_rt_src_cand_pool.h_pairs_pin) {return false;}
    }
    return true;
}

bool ensure_rt_source_cand_pool(int need)
{
    if(need <= 0) {return true;}
    if(!ensure_rt_source_cand_fast_pool()) {return false;}
    if(need > g_rt_src_cand_pool.cap) {
        if(g_rt_src_cand_pool.d_out) {
            gizmo_gpu_free_device(g_rt_src_cand_pool.d_out);
            g_rt_src_cand_pool.d_out = nullptr;
            g_rt_src_cand_pool.cap = 0;
        }
        const int grow = need + (need >> 3);
        const size_t bytes = (size_t) grow * sizeof(int);
        if(!gizmo_device_has_room(bytes, 0.5)) {return false;}
        g_rt_src_cand_pool.d_out = static_cast<int *>(gizmo_gpu_alloc_device(bytes, "rt_source_candidates"));
        if(!g_rt_src_cand_pool.d_out) {return false;}
        g_rt_src_cand_pool.cap = grow;
    }
    return true;
}
KOKKOS_INLINE_FUNCTION int rt_source_cand_eligible(int i, const particle_data *pp)
{
    if(pp[i].Type == 0 || !((RT_SOURCES) & (1 << pp[i].Type))) {return 0;}
    if(pp[i].NumNgb <= 0 || pp[i].KernelRadius <= 0 || pp[i].Mass <= 0 ||
       pp[i].KernelSum_Around_RT_Source <= 0 || !isfinite(pp[i].Mass)) {return 0;}
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    if(pp[i].Type == 5 && !pp[i].do_gas_search_this_timestep) {return 0;}
#endif
    return 1;
}
}

bool gpu_rt_source_candidates(std::vector<int> &candidates)
{
    candidates.clear();
    if(!gizmo_controlled_stop_local_reason()
       && !step_active_has_any_type(((unsigned int)(RT_SOURCES)) & ~1u)) {
        return true;
    }
    if(gizmo_gpu_is_host_backend() || !gizmo_particle_storage_device_reads_in_place() || !P) {return false;}
    StepActiveDeviceView step_active;
    const bool native = step_borrow_active_device(step_active);
    const int count = native ? step_active.count : (int) ActiveParticleList.size();
    if(count <= 0) {return true;}
    const bool allow_discrete = native
        && step_active.is_discrete_device()
        && step_discrete_particle_storage()
        && All.GPUParticleLoopOffloadMinCount != INT_MAX;
    if(!allow_discrete && !gpu_domain_takes(count)) {return false;}

    DeviceBuffer uploaded_active(nullptr, gpu_force_update_safe_free_device);
    const int *indices = nullptr;
    if(native) {
        indices = step_active.ids;
    } else {
        const size_t bytes = (size_t) count * sizeof(int);
        if(!gizmo_device_has_room(bytes, 0.5)) {return false;}
        uploaded_active = scan_active_indices(count, "rt_source_active_indices");
        if(!uploaded_active) {return false;}
        indices = static_cast<const int *>(uploaded_active.get());
    }
    try { GIZMO_GPU_ENSURE_ALL_FRESH(); } catch(...) {return false;}

    struct PoolTrim {
        ~PoolTrim() {
            if(g_rt_src_cand_pool.cap > RT_SRC_CAND_POOL_RETAIN_CAP && g_rt_src_cand_pool.d_out) {
                gizmo_gpu_free_device(g_rt_src_cand_pool.d_out);
                g_rt_src_cand_pool.d_out = nullptr;
                g_rt_src_cand_pool.cap = 0;
            }
        }
    } trim;
    (void) trim;

    using namespace particle_arena;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    FieldMask reads = fields(FG_GEOM) | fields(FG_HYDRO_PRIM);
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    reads |= fields(FG_TIMEBIN);
#endif
    DevicePhase phase = device_begin(reads, 0, "gpu_rt_source_candidates");
    const particle_data *pp = phase.p;
    const Kokkos::DefaultExecutionSpace exec;
    int size = 0;
    bool ok = false;
    try {
        if(ensure_rt_source_cand_fast_pool()) {
            RtSrcCandPair *fast_out = g_rt_src_cand_pool.d_fast;
            int *d_cnt = g_rt_src_cand_pool.d_cnt;
            const int fast_n = std::min(count, RT_SRC_CAND_FAST_PIN_CAP);
            Kokkos::deep_copy(exec, Kokkos::View<int, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(d_cnt), 0);
            /* Single-pass atomic compaction into fixed 32 KiB buffer (order=j, idx=indices[j]);
             * sorting by order on host preserves exact ActiveParticleList order with 1 launch
             * and 1 fence on all steps with <=4096 active RT sources, with zero O(N_active) HBM. */
            Kokkos::parallel_for("gpu_rt_source_candidates", Kokkos::RangePolicy<>(exec, 0, count),
                KOKKOS_LAMBDA(int j) {
                    const int i = indices[j];
                    if(rt_source_cand_eligible(i, pp)) {
                        const int pos = Kokkos::atomic_fetch_add(d_cnt, 1);
                        if(pos < RT_SRC_CAND_FAST_PIN_CAP) {fast_out[pos] = {j, i};}
                    }
                });
            Kokkos::deep_copy(exec,
                Kokkos::View<int, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_rt_src_cand_pool.h_cnt_pin),
                Kokkos::View<const int, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(d_cnt));
            Kokkos::deep_copy(exec,
                Kokkos::View<RtSrcCandPair *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_rt_src_cand_pool.h_pairs_pin, (size_t) fast_n),
                Kokkos::View<const RtSrcCandPair *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(fast_out, (size_t) fast_n));
            exec.fence("gpu_rt_source_candidates");
            size = g_rt_src_cand_pool.h_cnt_pin[0];
            if(!gizmo_gpu_check_last_error("gpu_rt_source_candidates", count)
               && size >= 0 && size <= count) {
                if(size == 0) {
                    ok = true;
                } else if(size <= fast_n) {
                    RtSrcCandPair *hp = g_rt_src_cand_pool.h_pairs_pin;
                    if(size > 1) {
                        std::sort(hp, hp + size, [](const RtSrcCandPair &a, const RtSrcCandPair &b) {
                            return a.order < b.order;
                        });
                    }
                    candidates.resize((size_t) size);
                    for(int k = 0; k < size; ++k) {candidates[(size_t) k] = hp[k].idx;}
                    ok = true;
                } else if(ensure_rt_source_cand_pool(size)) {
                    /* Rare >4096 active RT sources: size overflow buffer to exact `size` (not N_active)
                     * and run stable parallel_scan (zero host sort). */
                    int *selected = g_rt_src_cand_pool.d_out;
                    const int cap_sel = size;
                    Kokkos::parallel_scan("gpu_rt_source_candidates_overflow", Kokkos::RangePolicy<>(exec, 0, count),
                        KOKKOS_LAMBDA(int j, int &offset, bool final) {
                            const int i = indices[j];
                            const int keep = rt_source_cand_eligible(i, pp);
                            if(final) {
                                if(keep && offset < cap_sel) {selected[offset] = i;}
                                if(j == count - 1) {d_cnt[0] = offset + keep;}
                            }
                            offset += keep;
                        });
                    Kokkos::deep_copy(exec,
                        Kokkos::View<int, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_rt_src_cand_pool.h_cnt_pin),
                        Kokkos::View<const int, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(d_cnt));
                    exec.fence("gpu_rt_source_candidates_overflow");
                    if(!gizmo_gpu_check_last_error("gpu_rt_source_candidates_overflow", count)
                       && g_rt_src_cand_pool.h_cnt_pin[0] == size) {
                        candidates.resize((size_t) size);
                        ok = gizmo_gpu_copy_from_device_staged(candidates.data(), selected, (size_t) size * sizeof(int));
                    }
                }
            }
        }
    } catch(...) {
        scan_recover("gpu_rt_source_candidates");
        ok = false;
    }
    device_end(phase);
    if(!ok) {candidates.clear();}
    return ok;
}
#endif

static char  *g_hmax_update_scratch     = NULL;
static size_t g_hmax_update_scratch_cap = 0;

/* Available on GPU backends when GPU_TREE_PASSES_ON_DEVICE is enabled OR when particle storage
 * is device-resident in place (avoiding host Infinity Fabric reads of P[] during force_update_hmax).
 * Both Nodes[]/Extnodes[]/Father (SharedSpace) and the tree SoA + Mode-B host mirror are kept
 * coherent by gpu_force_update_hmax_local(). Never enabled on a host backend. */
extern "C" int gpu_force_update_hmax_available(void)
{
    if(gizmo_gpu_default_space_is_host()) {return 0;}
#if defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE
    return 1;
#else
    return gizmo_particle_storage_device_reads_in_place();
#endif
}

/* Free the persistent hmax scratch buffer (called from gpu_force_update_release at shutdown). */
extern "C" void gpu_force_update_hmax_scratch_release(void)
{
    if(g_hmax_dev_in_use) {return;}
    gpu_top_bounds_drain_async();
    if(g_hmax_update_scratch || g_hmax_dev_scratch || g_hmax_reach_stamps_dev
       || g_top_bounds_dev || g_top_bounds_pin || g_top_bounds_changed_dev) {
        Kokkos::fence();
    }
    if(g_hmax_update_scratch) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_hmax_update_scratch);
        g_hmax_update_scratch = NULL;
    }
    if(hmax_reach_stamps) {gizmo_gpu_free_shared(hmax_reach_stamps); hmax_reach_stamps = nullptr;}
    if(g_hmax_dev_scratch) {gizmo_gpu_free_device_unfenced(g_hmax_dev_scratch); g_hmax_dev_scratch = nullptr;}
    if(g_hmax_reach_stamps_dev) {gizmo_gpu_free_device_unfenced(g_hmax_reach_stamps_dev); g_hmax_reach_stamps_dev = nullptr;}
    if(g_hmax_counters_pin) {gizmo_gpu_free_pinned_host(g_hmax_counters_pin); g_hmax_counters_pin = nullptr;}
    if(g_hmax_tiny_records) {
        gizmo_gpu_free_device_unfenced(g_hmax_tiny_records);
        g_hmax_tiny_records = nullptr;
    }
    if(g_hmax_tiny_receipt) {
        gizmo_gpu_free_pinned_host(g_hmax_tiny_receipt);
        g_hmax_tiny_receipt = nullptr;
    }
    g_hmax_tiny_count = 0;
    g_hmax_tiny_ready = false;
    g_hmax_dev_packed_count = 0;
    g_hmax_dev_packed_ready = false;

    if(g_hmax_domain_list_pin) {gizmo_gpu_free_pinned_host(g_hmax_domain_list_pin); g_hmax_domain_list_pin = nullptr;}
    if(g_hmax_reach_flags_pin) {gizmo_gpu_free_pinned_host(g_hmax_reach_flags_pin); g_hmax_reach_flags_pin = nullptr;}
    if(g_top_bounds_dev) {gizmo_gpu_free_device_unfenced(g_top_bounds_dev); g_top_bounds_dev = nullptr;}
    if(g_top_bounds_pin) {gizmo_gpu_free_pinned_host(g_top_bounds_pin); g_top_bounds_pin = nullptr;}
    if(g_top_bounds_changed_dev) {gizmo_gpu_free_device_unfenced(g_top_bounds_changed_dev); g_top_bounds_changed_dev = nullptr;}
    if(g_top_bounds_cursor_pin) {gizmo_gpu_free_pinned_host(g_top_bounds_cursor_pin); g_top_bounds_cursor_pin = nullptr;}
    if(remote_hmax_receipt_pin) {gizmo_gpu_free_pinned_host(remote_hmax_receipt_pin); remote_hmax_receipt_pin = nullptr;}
    hmax_reach_capacity = 0;
    hmax_tested_reach = false;
    g_hmax_update_scratch_cap = 0;
    g_hmax_dev_scratch_cap = 0;
    g_hmax_reach_dev_cap = 0;
    g_hmax_reach_dev_stamp = 0;
    g_hmax_domain_list_pin_cap = 0;
    g_hmax_reach_flags_pin_cap = 0;
    g_hmax_domain_list_dev_active = nullptr;
    g_hmax_domain_list_dev_count = 0;
    g_hmax_dev_mode_active = false;
    g_top_bounds_dev_cap = 0;
    g_top_bounds_pin_cap = 0;
    g_top_bounds_changed_cap = 0;
}

/* After the exchange: claimed (drifted) nodes were already published by
   gpu_device_node_list_bring_current(), and raised-band nodes (local and remote)
   were added to the node dirty set. Keep the scratch buffer for reuse only up to
   GIZMO_FORCE_UPDATE_RETAIN_CAP so peak full-step buffers are not pinned permanently. */
extern "C" void gpu_force_update_hmax_release(void)
{
    DomainList = NULL;
    g_hmax_tiny_count = 0;
    g_hmax_tiny_ready = false;
    g_hmax_dev_packed_count = 0;
    g_hmax_dev_packed_ready = false;
    g_hmax_domain_list_dev_active = nullptr;
    g_hmax_domain_list_dev_count = 0;
    g_hmax_dev_mode_active = false;
    if(gizmo_controlled_stop_local_reason() == NULL) {
        if(g_hmax_update_scratch_cap > GIZMO_FORCE_UPDATE_RETAIN_CAP
           || g_hmax_dev_scratch_cap > GIZMO_FORCE_UPDATE_RETAIN_CAP) {
            gpu_force_update_hmax_scratch_release();
        } else if(g_top_bounds_dev_cap > GIZMO_TOP_BOUNDS_RETAIN_CAP
                  || g_top_bounds_pin_cap > GIZMO_TOP_BOUNDS_RETAIN_CAP
                  || g_top_bounds_changed_cap * sizeof(int) > GIZMO_TOP_BOUNDS_RETAIN_CAP) {
            gpu_top_bounds_drain_async();
            Kokkos::fence("top_bounds_trim");
            top_bounds_trim_oversize_unfenced();
        }
    }
}

namespace {

struct HostTreeBound {
    int id;
    MyFloat value;
};

int *motion_bound_scratch = nullptr;
size_t motion_bound_capacity = 0;
int *motion_bound_dev = nullptr;
size_t motion_bound_dev_cap = 0;
int *motion_bound_pin = nullptr;
size_t motion_bound_pin_cap = 0;
int *motion_bound_zero_pin = nullptr;
static constexpr int kMotionBoundTopHeadCap = 256;
MotionBoundInlineVal *motion_bound_packed_pin = nullptr;

struct MotionBoundBatch {
    bool open = false;
    bool launched = false;
    bool mirror = false;
    bool dev_mode = false;
    int  top_cap = 0;
    int  changed_cap = 0;
    int  total_launch_count = 0;
};
MotionBoundBatch motion_bound_batch{};

void finish_motion_bound_flush(bool mirror, bool dev_mode, int top_cap, int launch_count, bool *drained,
                               bool status_in_pin_direct = false, bool modeb_synced_inline = false,
                               bool inline_packed_ready = false, int changed_cap = 0)
{
    const Kokkos::DefaultExecutionSpace exec;
    using DevSp = GIZMO_KOKKOS_DEVICE_SPACE;
    using PinSp = GIZMO_KOKKOS_PINNED_HOST_SPACE;
    using Unm   = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    constexpr bool mb_pin_dev_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, PinSp>::accessible;
    bool packed_vals_valid = inline_packed_ready;
    if(dev_mode && !status_in_pin_direct) {
        if constexpr (mb_pin_dev_ok) {
            if(mirror && motion_bound_packed_pin && top_cap > 0) {
                const auto *soa = gpu_gravity_tree_soa();
                if(soa && soa->vmax && NTopnodes > 0) {
                    const auto tree = *soa;
                    const int *d_status = motion_bound_dev;
                    const int *top_in = motion_bound_pin + 4;
                    MotionBoundInlineVal *vals_out = motion_bound_packed_pin;
                    const int base = All.TreeNodeIndexBase;
                    const int ntop_n = NTopnodes;
                    const int max_pack = IMIN(top_cap, kMotionBoundTopHeadCap);
                    Kokkos::parallel_for("step_pack_motion_top_vals",
                        Kokkos::RangePolicy<>(exec, 0, max_pack),
                        KOKKOS_LAMBDA(int kt) {
                            const int n_top = d_status[2];
                            if(kt >= n_top || n_top > max_pack) {return;}
                            const int off = top_in[kt] - base;
                            MotionBoundInlineVal v{};
                            if(off >= 0 && off < ntop_n) {
                                v.vmax = tree.vmax[off];
                                v.divVmax = tree.divVmax ? tree.divVmax[off] : (MyGravFloat)0;
                            }
                            vals_out[kt] = v;
                        });
                    packed_vals_valid = true;
                }
            }
        }
        /* Wave 189 Pillar 2: enqueue async ModeB host-tree sync BEFORE BoundsFence so both
         * kernels drain in the single existing fence (P2-10/P2-11). */
        if(mirror && !modeb_synced_inline && !grav_host_tree_is_active()) {
            const auto *soa = gpu_gravity_tree_soa();
            int mb_num = 0;
            ModeBHostNode *mb_nodes = soa
                ? gpu_force_modeb_inline_nodes_if_ready(*soa, All.TreeNodeIndexBase, mb_num)
                : nullptr;
            int *ch_dev = mb_pin_dev_ok ? (motion_bound_dev + 4) : (motion_bound_dev + 4 + top_cap);
            const int ch_cap = (changed_cap > 0) ? changed_cap : 0;
            if(mb_nodes && ch_cap > 0
               && gpu_mode_b_host_tree_sync_nodes_device_async(mb_nodes, ch_dev, motion_bound_dev,
                                                               ch_cap, motion_bound_dev + 1,
                                                               All.TreeNodeIndexBase, mb_num) == 0) {
                modeb_synced_inline = true;
            }
        }
        const size_t copy_n = mb_pin_dev_ok ? 4u : (4u + (size_t)IMIN(top_cap, kMotionBoundTopHeadCap));
        Kokkos::deep_copy(exec,
            Kokkos::View<int *, PinSp, Unm>(motion_bound_pin, copy_n),
            Kokkos::View<const int *, DevSp, Unm>(motion_bound_dev, copy_n));
    }
    OTH_CONTROL_SITE(BoundsFence);
    exec.fence("step_raise_tree_motion");
    if(drained) {*drained = true;}
    gpu_sidx_drain_async_motion(/*already_fenced=*/true);
    if(gizmo_gpu_check_last_error("step_raise_tree_motion", launch_count)) {
        if(modeb_synced_inline) {mode_b_host_tree_invalidate();}
        return;
    }
    const int *status_h = dev_mode ? motion_bound_pin : motion_bound_scratch;
    int *top_h = dev_mode ? (motion_bound_pin + 4) : (motion_bound_scratch + 4);
    int *changed_dev = dev_mode
        ? (mb_pin_dev_ok ? (motion_bound_dev + 4) : (motion_bound_dev + 4 + top_cap))
        : (motion_bound_scratch + 4 + top_cap);
    if(dev_mode && !mb_pin_dev_ok && status_h[2] > kMotionBoundTopHeadCap) {
        const int n_top_need = IMIN(status_h[2], top_cap);
        if(n_top_need > kMotionBoundTopHeadCap) {
            Kokkos::deep_copy(exec,
                Kokkos::View<int *, PinSp, Unm>(motion_bound_pin + 4 + kMotionBoundTopHeadCap, (size_t)(n_top_need - kMotionBoundTopHeadCap)),
                Kokkos::View<const int *, DevSp, Unm>(motion_bound_dev + 4 + kMotionBoundTopHeadCap, (size_t)(n_top_need - kMotionBoundTopHeadCap)));
            exec.fence("step_raise_tree_motion_top_tail");
        }
    }
    if(status_h[3]) {
        gizmo_request_controlled_stop(7741, "non-finite particle radius growth rate", __FILE__, __LINE__, __FUNCTION__);
    }
    if(status_h[1]) {
        if(!mirror) {gpu_node_dirty_mark_unsafe();}
        mode_b_host_tree_refresh_nodes_from_device();
    } else if(status_h[0]) {
        if(!mirror && gpu_device_node_list_publish(changed_dev, status_h[0], All.TreeNodeIndexBase, gpu_gravity_tree_capacity()) != 0) {
            for(int k = 0; k < status_h[0]; ++k) {gpu_node_dirty_claim(changed_dev[k]);}
        }
        if(modeb_synced_inline) {
            /* Pinned ModeBHostNode entries were written inline post-barrier inside
             * step_raise_tree_motion_small (only enabled when !grav_host_tree_is_active()). */
            mode_b_host_tree_note_bound_change();
        } else {
            mode_b_host_tree_sync_nodes_from_device(changed_dev, status_h[0], mirror ? nullptr : changed_dev);
        }
    }
    const bool top_ovf = (status_h[2] > top_cap);
    const int max_pack = IMIN(top_cap, kMotionBoundTopHeadCap);
    const MotionBoundInlineVal *inline_vals =
        (packed_vals_valid && !top_ovf && status_h[2] > 0 && status_h[2] <= max_pack)
        ? motion_bound_packed_pin : nullptr;
    gravity_publish_motion_leaves(top_h, IMIN(status_h[2], top_cap), status_h[0] != 0, top_ovf, inline_vals);
}

void flush_motion_bound_batch(bool *drained = nullptr)
{
    const bool was_launched = motion_bound_batch.launched;
    const bool mirror = motion_bound_batch.mirror;
    const bool dev_mode = motion_bound_batch.dev_mode;
    const int top_cap = motion_bound_batch.top_cap;
    const int changed_cap = motion_bound_batch.changed_cap;
    const int total_launch = motion_bound_batch.total_launch_count;
    motion_bound_batch = {};
    if(!was_launched || (dev_mode ? (!motion_bound_dev || !motion_bound_pin) : !motion_bound_scratch)) {
        gpu_sidx_drain_async_motion(/*already_fenced=*/false);
        return;
    }
    finish_motion_bound_flush(mirror, dev_mode, top_cap, total_launch, drained, false, false, false, changed_cap);
}

} // namespace

void gpu_step_raise_tree_bounds_begin_batch()
{
    if(motion_bound_batch.launched) {flush_motion_bound_batch(nullptr);}
    motion_bound_batch = {};
    motion_bound_batch.open = true;
}

void gpu_step_raise_tree_bounds_flush_batch(bool &drained)
{
    drained = false;
    flush_motion_bound_batch(&drained);
}

void gpu_step_motion_bound_release()
{
    if(motion_bound_batch.launched || motion_bound_dev) {
        Kokkos::DefaultExecutionSpace().fence("step_motion_bound_release");
    }
    motion_bound_batch = {};
    if(motion_bound_scratch) {gizmo_gpu_free_shared(motion_bound_scratch); motion_bound_scratch = nullptr;}
    motion_bound_capacity = 0;
    if(motion_bound_dev) {gizmo_gpu_free_device_unfenced(motion_bound_dev); motion_bound_dev = nullptr;}
    motion_bound_dev_cap = 0;
    if(motion_bound_pin) {gizmo_gpu_free_pinned_host(motion_bound_pin); motion_bound_pin = nullptr;}
    motion_bound_pin_cap = 0;
    if(motion_bound_zero_pin) {gizmo_gpu_free_pinned_host(motion_bound_zero_pin); motion_bound_zero_pin = nullptr;}
    if(motion_bound_packed_pin) {gizmo_gpu_free_pinned_host(motion_bound_packed_pin); motion_bound_packed_pin = nullptr;}
}

static bool step_raise_tree_bounds(const int *ids, int count, bool raise_velocity, bool host_input, bool *drained = nullptr)
{
    if(!count || !Father || !Nodes || !Extnodes) {return true;}
#ifndef USE_TIMESTEP_DILATION_FOR_ZOOMS
    if(!raise_velocity) {return true;}
#endif
    if(!ids || !gpu_father_is_shared_ptr(Father)) {return false;}
    const bool mirror = gpu_gravity_tree_mirror_canonical();
    if(!mirror && (host_input || gpu_gravity_tree_host_aos_stale())) {return false;}
    const bool can_defer = motion_bound_batch.open && mirror && !host_input;
    const bool dev_mode = mirror && !host_input && !gizmo_gpu_memory_is_host_coherent();
    using DevSp = GIZMO_KOKKOS_DEVICE_SPACE;
    using PinSp = GIZMO_KOKKOS_PINNED_HOST_SPACE;
    using Unm   = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    constexpr bool mb_pin_dev_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, PinSp>::accessible;
    const auto tree = mirror ? *gpu_gravity_tree_soa() : gpu_gravity_tree_soa_t{};
    const int base = All.TreeNodeIndexBase;
    const int top_cap = can_defer ? (2 * IMAX(NTopnodes, 1)) : IMAX(NTopnodes, 1);
    /* 4096-entry floor on non-deferred small batches prevents overflow-triggered full
     * host-tree refreshes when count is tiny and ancestor chains exceed 64 nodes. */
    const int min_changed = can_defer ? (int)std::min<long long>(Numnodestree, std::max<long long>(64LL * count, 65536LL))
                                      : (int)std::min<long long>(Numnodestree, std::max<long long>(64LL * count, 4096LL));
    const int changed_cap = min_changed;
    const size_t scratch_bytes = (size_t(changed_cap) + top_cap + 4) * sizeof(int);
    const size_t host_off = (scratch_bytes + alignof(HostTreeBound) - 1) & ~(size_t(alignof(HostTreeBound)) - 1);
    const size_t want = host_input ? (host_off + size_t(count) * sizeof(HostTreeBound)) / sizeof(int)
                                   : scratch_bytes / sizeof(int);
    const size_t want_dev = mb_pin_dev_ok ? (size_t(changed_cap) + 4) : (size_t(changed_cap) + top_cap + 4);
    const size_t want_pin = size_t(top_cap) + 4;
    /* Flush any in-flight deferred batch before non-deferred use, mirror/mode mismatch, or buffer growth. */
    if(motion_bound_batch.launched) {
        const bool layout_compatible = can_defer
            && motion_bound_batch.mirror == mirror
            && motion_bound_batch.dev_mode == dev_mode
            && motion_bound_batch.top_cap == top_cap
            && (dev_mode ? (want_dev <= motion_bound_dev_cap && want_pin <= motion_bound_pin_cap)
                         : (want <= motion_bound_capacity));
        if(!layout_compatible) {
            const bool reopen = motion_bound_batch.open;
            flush_motion_bound_batch(drained);
            motion_bound_batch.open = reopen;
        }
    }
    if(dev_mode) {
        if(want_dev > motion_bound_dev_cap || !motion_bound_dev) {
            const size_t dev_bytes = want_dev * sizeof(int);
            if(!gizmo_device_has_room(dev_bytes, 0.5)) {return false;}
            auto *fresh = static_cast<int *>(gizmo_gpu_alloc_device(dev_bytes, "step_motion_bound_dev"));
            if(!fresh) {return false;}
            if(motion_bound_dev) {gizmo_gpu_free_device_unfenced(motion_bound_dev);}
            motion_bound_dev = fresh;
            motion_bound_dev_cap = want_dev;
        }
        if(want_pin > motion_bound_pin_cap || !motion_bound_pin) {
            auto *fresh_p = static_cast<int *>(gizmo_gpu_alloc_pinned_host(want_pin * sizeof(int), "step_motion_bound_pin"));
            if(!fresh_p) {return false;}
            if(motion_bound_pin) {gizmo_gpu_free_pinned_host(motion_bound_pin);}
            motion_bound_pin = fresh_p;
            motion_bound_pin_cap = want_pin;
        }
        if(!motion_bound_zero_pin) {
            motion_bound_zero_pin = static_cast<int *>(gizmo_gpu_alloc_pinned_host(4u * sizeof(int), "step_motion_bound_zero_pin"));
            if(motion_bound_zero_pin) {
                motion_bound_zero_pin[0] = motion_bound_zero_pin[1] = motion_bound_zero_pin[2] = motion_bound_zero_pin[3] = 0;
            }
        }
        if constexpr (mb_pin_dev_ok) {
            if(!motion_bound_packed_pin) {
                motion_bound_packed_pin = static_cast<MotionBoundInlineVal *>(
                    gizmo_gpu_alloc_pinned_host((size_t)kMotionBoundTopHeadCap * sizeof(MotionBoundInlineVal),
                                                "step_motion_bound_packed_pin"));
            }
        }
    } else if(want > motion_bound_capacity) {
        if(!gizmo_device_has_room(want * sizeof(int), 0.5)) {return false;}
        auto *fresh = static_cast<int *>(gizmo_gpu_alloc_shared(want * sizeof(int), "step_motion_bound_nodes"));
        if(!fresh) {return false;}
        if(motion_bound_scratch) {gizmo_gpu_free_shared(motion_bound_scratch);}
        motion_bound_scratch = fresh;
        motion_bound_capacity = want;
    }
    const bool append_to_batch = can_defer && motion_bound_batch.launched;
    const int eff_top_cap = append_to_batch ? motion_bound_batch.top_cap : top_cap;
    const int eff_changed_cap = append_to_batch ? std::max(motion_bound_batch.changed_cap, changed_cap) : changed_cap;
    int *status = dev_mode ? motion_bound_dev : motion_bound_scratch;
    const bool use_small_fused = !can_defer && !append_to_batch && dev_mode && mb_pin_dev_ok && !host_input && count <= 256;
    if(!append_to_batch && !use_small_fused) {
        if(dev_mode) {
            if(motion_bound_zero_pin) {
                /* Async 16-byte pinned H2D DMA avoids a hidden Kokkos::deep_copy(..., 0) fill kernel launch. */
                Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
                                  Kokkos::View<int *, DevSp, Unm>(status, 4),
                                  Kokkos::View<const int *, PinSp, Unm>(motion_bound_zero_pin, 4));
            } else {
                Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
                                  Kokkos::View<int *, DevSp, Unm>(status, 4),
                                  0);
            }
        } else if(!host_input) {
            /* Stream-ordered device zero avoids host writes to SharedSpace while an earlier
             * async kick kernel is in flight (CUDA concurrentManagedAccess == 0 safety). */
            Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
                              Kokkos::View<int *, GIZMO_KOKKOS_SHARED_SPACE, Unm>(status, 4),
                              0);
        } else {
            status[0] = status[1] = status[2] = status[3] = 0;
        }
    }
    int *top = dev_mode
        ? (mb_pin_dev_ok ? (motion_bound_pin + 4) : (motion_bound_dev + 4))
        : (status + 4);
    int *changed = dev_mode
        ? (mb_pin_dev_ok ? (motion_bound_dev + 4) : (motion_bound_dev + 4 + eff_top_cap))
        : (status + 4 + eff_top_cap);
    const int stamp = ++GlobFlag, nslots = IMIN(NumPart, All.TreeParticleSlots);
    auto *host_bounds = host_input ? reinterpret_cast<HostTreeBound *>(
        reinterpret_cast<unsigned char *>(status) + host_off) : nullptr;
    int launch_count = count;
    if(host_input) {
        const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
        const int *hfath = (hv && hv->father) ? hv->father : Father;
        const ModeBHostNode *hnodes = (hv && hv->nodes) ? hv->nodes : nullptr;
        const int hbase = hv ? hv->tree_base : 0;
        const int hnum = hnodes ? hv->num_nodes : 0;
        int active_count = 0;
        bool bad_rate = false;
        for(int k = 0; k < count; ++k) {
            const int i = ids[k];
            if(i < 0 || i >= nslots) {continue;}
            if(raise_velocity) {
                const MyFloat speed = (MyFloat)particle_motion_speed_bound(i, P, CellP);
                if(hnodes) {
                    const int no = hfath[i];
                    const int off0 = no - hbase;
                    if(no >= 0 && off0 >= 0 && off0 < hnum && hnodes[off0].vmax >= (double)speed) {continue;}
                }
                host_bounds[active_count++] = {i, speed};
            }
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
            else {
                if(P[i].Mass <= 0 || !particle_radius_drifts_with_divergence_P(i, P)) {continue;}
                const double rate_d = particle_radius_growth_rate(i, P);
                if(!std::isfinite(rate_d)) {bad_rate = true; continue;}
                const MyFloat rate = (MyFloat)rate_d;
                if(hnodes) {
                    const int no = hfath[i];
                    const int off0 = no - hbase;
                    if(no >= 0 && off0 >= 0 && off0 < hnum && hnodes[off0].divVmax >= (double)rate) {continue;}
                }
                host_bounds[active_count++] = {i, rate};
            }
#endif
        }
        if(bad_rate) {
            gizmo_request_controlled_stop(7741, "non-finite particle radius growth rate", __FILE__, __LINE__, __FUNCTION__);
        }
        if(active_count == 0) {return true;}
        launch_count = active_count;
    }
    auto *p = P;
    auto *cell = CellP;
    auto *fathers = Father;
    auto *nodes = Nodes;
    auto *ext = Extnodes;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    if(use_small_fused) {
        using SmallPol = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<256, 1>>;
        using SmallMember = typename SmallPol::member_type;
        using SmallScratch = Kokkos::View<int *, SmallMember::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        int *status_pin_out = motion_bound_pin;
        MotionBoundInlineVal *packed_pin_out = motion_bound_packed_pin;
        const int ntop_n = NTopnodes;
        const int max_pack = IMIN(eff_top_cap, kMotionBoundTopHeadCap);
        int modeb_inline_num = 0;
        ModeBHostNode *const modeb_inline_nodes = (mirror && !grav_host_tree_is_active())
            ? gpu_force_modeb_inline_nodes_if_ready(tree, base, modeb_inline_num) : nullptr;
        SmallPol spol(Kokkos::DefaultExecutionSpace(), 1, 256);
        spol.set_scratch_size(0, Kokkos::PerTeam(SmallScratch::shmem_size(4)));
        Kokkos::parallel_for("step_raise_tree_motion_small", spol, KOKKOS_LAMBDA(const SmallMember &team) {
            SmallScratch s_stat(team.team_scratch(0), 4);
            const int tid = team.team_rank();
            if(tid < 4) {s_stat(tid) = 0;}
            team.team_barrier();
            if(tid < launch_count) {
                const int i = ids[tid];
                if(i >= 0 && i < nslots) {
                    const MyFloat speed = raise_velocity ? (MyFloat)particle_motion_speed_bound(i, p, cell) : 0.;
                    MyFloat growth = 0.;
                    bool raise_growth = false;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
                    if(p[i].Mass > 0 && particle_radius_drifts_with_divergence_P(i, p)) {
                        growth = particle_radius_growth_rate(i, p);
                        raise_growth = isfinite(growth);
                        if(!raise_growth) {Kokkos::atomic_store(&s_stat(3), 1);}
                    }
#endif
                    bool raise_speed = raise_velocity;
                    for(int no = fathers[i]; no >= 0 && (raise_growth || raise_speed); no = tree.father[no - base]) {
                        const int off = no - base;
                        if(raise_growth) {raise_growth = gpu_atomic_raise_mygravfloat(&tree.divVmax[off], growth);}
                        if(raise_speed) {raise_speed = gpu_atomic_raise_mygravfloat(&tree.vmax[off], speed);}
                        if((raise_speed || raise_growth) && Kokkos::atomic_exchange(&tree.flag[off], stamp) != stamp) {
                            const int kc = Kokkos::atomic_fetch_add(&s_stat(0), 1);
                            if(kc < eff_changed_cap) {changed[kc] = no;}
                            else {Kokkos::atomic_store(&s_stat(1), 1);}
                            if(tree.bitflags[off] & (1 << BITFLAG_TOPLEVEL)) {
                                const int kt = Kokkos::atomic_fetch_add(&s_stat(2), 1);
                                if(kt < eff_top_cap) {top[kt] = no;}
                            }
                        }
                    }
                }
            }
            Kokkos::memory_fence();
            team.team_barrier();
            if(modeb_inline_nodes && s_stat(1) == 0) {
                const int n_ch = s_stat(0);
                for(int kc = tid; kc < n_ch; kc += 256) {
                    const int off = changed[kc] - base;
                    if(off >= 0 && off < modeb_inline_num) {
                        gpu_force_modeb_pack_mirror_node(modeb_inline_nodes[off], tree, off);
                    }
                }
            }
            if(packed_pin_out) {
                const int n_top_d = s_stat(2);
                if(n_top_d > 0 && n_top_d <= max_pack && tid < n_top_d) {
                    const int off = top[tid] - base;
                    MotionBoundInlineVal v{};
                    if(off >= 0 && off < ntop_n) {
                        v.vmax = tree.vmax[off];
                        v.divVmax = tree.divVmax ? tree.divVmax[off] : (MyGravFloat)0;
                    }
                    packed_pin_out[tid] = v;
                }
            }
            if(tid < 4) {status_pin_out[tid] = s_stat(tid);}
        });
        finish_motion_bound_flush(mirror, dev_mode, eff_top_cap, launch_count, drained,
                                  /*status_in_pin_direct=*/true, /*modeb_synced_inline=*/(modeb_inline_nodes != nullptr),
                                  /*inline_packed_ready=*/(packed_pin_out != nullptr && NTopnodes > 0));
        return true;
    }
    Kokkos::parallel_for("step_raise_tree_motion", launch_count, KOKKOS_LAMBDA(int k) {
        const int i = host_input ? host_bounds[k].id : ids[k];
        if(i < 0 || i >= nslots) {return;}
        const MyFloat speed = raise_velocity ?
            (host_input ? host_bounds[k].value : (MyFloat)particle_motion_speed_bound(i, p, cell)) : 0.;
        MyFloat growth = 0.;
        bool raise_growth = false;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
        if(host_input ? !raise_velocity : (p[i].Mass > 0 && particle_radius_drifts_with_divergence_P(i, p))) {
            growth = host_input ? host_bounds[k].value : particle_radius_growth_rate(i, p);
            raise_growth = isfinite(growth);
            if(!raise_growth) {Kokkos::atomic_store(status + 3, 1);}
        }
#endif
        bool raise_speed = raise_velocity;
        for(int no = fathers[i]; no >= 0 && (raise_growth || raise_speed); no = mirror ? tree.father[no - base] : nodes[no].u.d.father) {
            const int off = no - base;
            if(raise_growth) {raise_growth = mirror ? gpu_atomic_raise_mygravfloat(&tree.divVmax[off], growth) : gpu_atomic_raise_myfloat(&ext[no].divVmax, growth);}
            if(raise_speed) {raise_speed = mirror ? gpu_atomic_raise_mygravfloat(&tree.vmax[off], speed) : gpu_atomic_raise_myfloat(&ext[no].vmax, speed);}
            if((raise_speed || raise_growth) && Kokkos::atomic_exchange(mirror ? &tree.flag[off] : &ext[no].Flag, stamp) != stamp) {
                const int k = Kokkos::atomic_fetch_add(status, 1);
                if(k < eff_changed_cap) {changed[k] = no;}
                else {Kokkos::atomic_store(status + 1, 1);}
                if((mirror ? tree.bitflags[off] : nodes[no].u.d.bitflags) & (1 << BITFLAG_TOPLEVEL)) {
                    const int t = Kokkos::atomic_fetch_add(status + 2, 1);
                    if(t < eff_top_cap) {top[t] = no;}
                }
            }
        }
    });
    if(can_defer) {
        motion_bound_batch.launched = true;
        motion_bound_batch.mirror = mirror;
        motion_bound_batch.dev_mode = dev_mode;
        motion_bound_batch.top_cap = eff_top_cap;
        motion_bound_batch.changed_cap = eff_changed_cap;
        motion_bound_batch.total_launch_count += launch_count;
        return true;
    }
    finish_motion_bound_flush(mirror, dev_mode, eff_top_cap, launch_count, drained, false, false, false, eff_changed_cap);
    return true;
}

bool gpu_step_raise_tree_bounds(const int *ids, int count, bool raise_velocity)
{
    return step_raise_tree_bounds(ids, count, raise_velocity, false);
}

bool gpu_step_raise_tree_bounds(const int *ids, int count, bool raise_velocity, bool &drained)
{
    drained = false;
    return step_raise_tree_bounds(ids, count, raise_velocity, false, &drained);
}

bool gpu_raise_tree_motion_bounds_from_host(const int *ids, int count)
{
    return step_raise_tree_bounds(ids, count, true, true);
}

#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
bool gpu_raise_tree_radius_growth_from_host(const int *ids, int count)
{
    return step_raise_tree_bounds(ids, count, false, true);
}
#endif

namespace {
constexpr int hmax_tiny_retry_stock = 3;

/* Per-element SSOT helpers shared by stock RangePolicy (gpu_hmax_raise_bands / gpu_hmax_tiny_pack)
 * and Wave 79W 1-WG fused tiny hmax (gpu_hmax_tiny_fused). Preserves volatile qualifiers. */
KOKKOS_INLINE_FUNCTION void
hmax_raise_bands_one(int idx, const int *act, const particle_data *Pp, const int *Fa,
                     const gpu_gravity_tree_soa_t &tree, struct NODE *No, struct extNODE *Ex,
                     bool mirror, int base, int gband, int list_cap, int top_count,
                     double max_kernel_radius, int *raised_cursor, int *raised_overflow,
                     int *raised, int raised_cap_i, int *dcount, int *dlist,
                     int *reach_stamps, int reach_stamp, const SourceReachCoverage &coverage)
{
    const int i = act[idx];
    const GpuHmaxParticle p = hmax_particle(i, Pp, max_kernel_radius);
    if(p.type < 0) {return;}
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
    const int scalar_eligible = 1;
#else
    const volatile int scalar_eligible = (p.type == 0);
#endif
    const volatile int divv_eligible = p.growth_eligible;
    int no = Fa[i];
    while(no >= 0) {
        const int off = no - base;
        /* as the host form: climb only while something grows */
        const int per_type_grew = gpu_atomic_raise_myfloat(mirror ? &tree.hmax_per_type[(size_t)off * 6 + p.type] : &Ex[no].hmax_per_type[p.type], (MyFloat) p.radius);
        int scalar_grew = scalar_eligible ? (mirror ? gpu_atomic_raise_mygravfloat(&tree.hmax[off], p.scalar_radius)
                                                : gpu_atomic_raise_myfloat(&Ex[no].hmax, p.scalar_radius)) : 0;
        if(divv_eligible && (mirror ? gpu_atomic_raise_mygravfloat(&tree.divVmax[off], p.growth)
                                     : gpu_atomic_raise_myfloat(&Ex[no].divVmax, p.growth))) {scalar_grew = 1;}
        if(!(scalar_grew || per_type_grew)) {break;}
        {
            const int slot = Kokkos::atomic_fetch_add(raised_cursor, 1);
            if(slot < raised_cap_i) {raised[slot] = no;}
            else {Kokkos::atomic_store(raised_overflow, 1);}
        }
        if((mirror ? tree.bitflags[off] : No[no].u.d.bitflags) & (1 << BITFLAG_TOPLEVEL)) {
            if(Kokkos::atomic_exchange(mirror ? &tree.flag[off] : &Ex[no].Flag, gband) != gband) {
                const int slot = Kokkos::atomic_fetch_add(dcount, 1);
                if(slot < list_cap) {dlist[slot] = no;}
            }
            break;
        }
        no = mirror ? tree.father[off] : No[no].u.d.father;
    }
    if(reach_stamps) {
        const double covered = i < coverage.count ? (double)coverage.radius[i] : -1.;
        if(covered >= 0 && p.radius <= covered) {return;}
        if(covered >= 0) {
            int invalid = 0;
            const double growth = divv_eligible ? p.growth : 0.;
            const double grown = aggregate_radius_bound(covered, growth * coverage.drift, 1., max_kernel_radius, &invalid);
            if(!invalid && grown >= 0 && p.radius <= grown) {return;}
        }
        int leaf = Fa[i];
        while(leaf >= 0) {
            const int off = leaf - base;
            if((mirror ? tree.bitflags[off] : No[leaf].u.d.bitflags) & (1 << BITFLAG_TOPLEVEL)) {break;}
            leaf = mirror ? tree.father[off] : No[leaf].u.d.father;
        }
        const int offset = leaf - base;
        if(leaf >= 0 && offset >= 0 && offset < top_count) {
            Kokkos::atomic_store(reach_stamps + offset, reach_stamp);
            if(Kokkos::atomic_exchange(mirror ? &tree.flag[offset] : &Ex[leaf].Flag, gband) != gband) {
                const int slot = Kokkos::atomic_fetch_add(dcount, 1);
                if(slot < list_cap) {dlist[slot] = leaf;}
            }
        }
    }
}

KOKKOS_INLINE_FUNCTION void
hmax_tiny_pack_one(int k, const int *dlist, int base, int top_count,
                   const gpu_gravity_tree_soa_t &tree, const int *reach_stamps,
                   int reach_stamp, DomainHmaxPacked *packed)
{
    const int node = dlist[k], off = node - base;
    DomainHmaxPacked record = {};
    record.node = node;
    if(off < 0 || off >= top_count) {packed[k] = record; return;}
    record.reach_map_stale = reach_stamps && Kokkos::atomic_load(reach_stamps + off) == reach_stamp;
    record.hmax = tree.hmax[off];
    record.divVmax = tree.divVmax[off];
    for(int t = 0; t < 6; ++t) {record.hmax_per_type[t] = tree.hmax_per_type[size_t(off) * 6 + t];}
    packed[k] = record;
}

int gpu_force_update_hmax_local_impl(bool allow_tiny)
{
    hmax_tested_reach = false;
    g_hmax_tiny_count = 0;
    g_hmax_tiny_ready = false;
    g_hmax_dev_packed_count = 0;
    g_hmax_dev_packed_ready = false;
    g_hmax_dev_mode_active = false;
    g_hmax_domain_list_dev_active = nullptr;
    g_hmax_domain_list_dev_count = 0;
    if(!P || !Father || !Nodes || !Extnodes || !gpu_father_is_shared_ptr(Father)) {return 1;}
    const bool mirror = gpu_gravity_tree_mirror_canonical();
    const integertime ti_now = gizmo_host_ti_current();
#if !(defined(GPU_TREE_PASSES_ON_DEVICE) && GPU_TREE_PASSES_ON_DEVICE)
    if(!mirror && !gpu_gravity_tree_nodes_current_at(ti_now)) {return 1;}
#endif
    if(!mirror && gpu_gravity_tree_host_aos_stale()) {return 1;}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const auto *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->len || !soa->node_ti || !soa->s || !soa->node_vs || !soa->bitflags || !soa->hmax || !soa->vmax) {return 1;}
    const auto tree = *soa;
    const int base = All.TreeNodeIndexBase;
    StepActiveDeviceView active;
    const bool resident = step_borrow_active_device(active);
    if(!resident) {step_materialize_active();}
    const int n_active = resident ? active.count : (int)ActiveParticleList.size();
    if(n_active == 0) {
        DomainList = nullptr;
        DomainNumChanged = 0;
        return 0;
    }
    const int ntop = (NTopleaves > 0) ? NTopleaves : 1;
    const int *active_dev = resident ? active.ids : step_active_device_ids();
    if(!active_dev) {return 1;}
    const size_t claim_depth = 48;
    size_t claim_cap = (size_t)n_active * claim_depth;
    if(claim_cap > (size_t) Numnodestree) {claim_cap = (size_t) Numnodestree;}
    if(claim_cap < 1) {claim_cap = 1;}
    const auto coverage = source_reach_map_coverage();
    gpu_top_bounds_drain_async();

    struct HmaxUseGuard {
        int &flag;
        explicit HmaxUseGuard(int &f) : flag(f) { flag = 1; }
        ~HmaxUseGuard() { flag = 0; }
    } use_guard(g_hmax_dev_in_use);

    using DevSp = GIZMO_KOKKOS_DEVICE_SPACE;
    using PinSp = GIZMO_KOKKOS_PINNED_HOST_SPACE;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    constexpr bool hmax_pin_dev_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, PinSp>::accessible;
    const int export_cap = static_cast<int>(std::min(size_t(ntop), 2u * size_t(n_active)));
    const bool dev_scratch_mode = mirror && !gizmo_gpu_memory_is_host_coherent();
    bool tiny = allow_tiny && dev_scratch_mode && resident && active.is_discrete_device() &&
        export_cap >= 1 && n_active <= hmax_tiny_active_cap && (!coverage.radius ||
            (g_hmax_reach_stamps_dev && g_hmax_reach_dev_cap >= NTopnodes && g_hmax_reach_dev_stamp < INT_MAX));
    if(tiny) {
        const size_t bytes = hmax_tiny_record_cap * sizeof(DomainHmaxPacked);
        if constexpr (!hmax_pin_dev_ok) {
            if(!g_hmax_tiny_records && gizmo_gpu_let_hbm_fits(bytes) && gizmo_device_has_room(bytes, 0.5)) {
                g_hmax_tiny_records = static_cast<DomainHmaxPacked *>(gizmo_gpu_alloc_device(bytes, "hmax_tiny_records"));
            }
        }
        if((hmax_pin_dev_ok || g_hmax_tiny_records) && !g_hmax_tiny_receipt) {
            g_hmax_tiny_receipt = static_cast<DomainHmaxPacked *>(gizmo_gpu_alloc_pinned_host(bytes, "hmax_tiny_receipt"));
        }
        tiny = (hmax_pin_dev_ok || g_hmax_tiny_records) && g_hmax_tiny_receipt;
    }
    const int list_cap = tiny ? export_cap : ntop;
    /* Canonical-mirror steps up to hmax_fused_claim_active_cap reuse the guarded claim+drift
     * chain so claim, drift, raise, and export packing complete in a single fence. */
    const bool dev_fused_claim = !tiny && allow_tiny && dev_scratch_mode && resident
        && active.is_discrete_device() && !gpu_gravity_tree_nodes_current_at(ti_now)
        && n_active > hmax_tiny_active_cap && n_active <= hmax_fused_claim_active_cap
        && tree.father && tree.ti_lastkicked && tree.flag
        && Numnodestree > 0 && Numnodestree <= gpu_gravity_tree_capacity()
        && (!coverage.radius || (g_hmax_reach_stamps_dev && g_hmax_reach_dev_cap >= NTopnodes
                                 && g_hmax_reach_dev_stamp < INT_MAX));
    const bool use_tiny_guard = tiny || dev_fused_claim;
    /* Distinct claims fit in Numnodestree. Several active rows may each
     * raise the same ancestor, so bound tiny raised entries by path visits. */
    const size_t raised_cap = tiny ? (size_t)n_active * claim_depth : claim_cap;
    constexpr size_t tiny_words = sizeof(GpuHmaxTinyGuard) / sizeof(int);
    static_assert(sizeof(GpuHmaxTinyGuard) == 6 * sizeof(int), "hmax guard packing");
    const size_t counter_words = use_tiny_guard ? 5 + tiny_words : 5;
    GpuHmaxTinyGuard *tiny_status = nullptr;
    const Kokkos::DefaultExecutionSpace exec;

    int *domain_list_dev  = nullptr;
    int *domain_count_dev = nullptr;
    int *flags_dev        = nullptr;
    int *claim_list_dev   = nullptr;
    int *raised_flags_dev = nullptr;
    int *raised_list_dev  = nullptr;
    unsigned char *reach_flags_dev = nullptr;

    DriftKickTableView tiny_tables{};
    const bool tiny_current = tiny ? gpu_gravity_tree_nodes_current_at(ti_now) : false;
    bool tiny_fused = false;
    bool dev_direct_pack = false;

    if(dev_scratch_mode) {
        /* Canonical-mirror discrete-HBM route: all scratch, reach stamps, and counters live
         * in device-local HBM, with pinned host staging ONLY for the 5 scalar counters and
         * the compact changed top-leaf export list. Zero UVM page faults and zero host
         * dereferences of device memory (non-mirror routes remain on SharedSpace below). */
        const size_t int_words = (size_t)list_cap + counter_words + claim_cap + raised_cap;
        const size_t reach_bytes = (size_t)list_cap * sizeof(unsigned char);
        const size_t need_bytes = int_words * sizeof(int) + reach_bytes;
        auto fail_dev_runtime = [&](const char *msg, const char *rec_lbl) -> int {
            try {
                exec.fence(rec_lbl);
            } catch(...) {
                gizmo_fatal_hard_exit_reviewed(929714, msg, __FILE__, __LINE__, __FUNCTION__);
            }
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(929714, msg, __FILE__, __LINE__, __FUNCTION__);
            }
            DomainList = NULL;
            DomainNumChanged = 0;
            return 0;
        };
        auto decline_dev_setup = [&]() -> int {
            if(g_hmax_dev_scratch && g_hmax_dev_scratch_cap > GIZMO_FORCE_UPDATE_RETAIN_CAP) {
                try {
                    exec.fence("hmax_dev_scratch_decline_trim");
                } catch(...) {
                    return fail_dev_runtime("gpu_force_update_hmax_local: decline trim fence failed",
                                            "hmax_dev_scratch_decline_trim_recover");
                }
                gizmo_gpu_free_device_unfenced(g_hmax_dev_scratch);
                g_hmax_dev_scratch = nullptr;
                g_hmax_dev_scratch_cap = 0;
            }
            return 1;
        };
        if(need_bytes > g_hmax_dev_scratch_cap || !g_hmax_dev_scratch) {
            if(!gizmo_gpu_let_hbm_fits(need_bytes) || !gizmo_device_has_room(need_bytes, 0.5)) {return decline_dev_setup();}
            char *fresh = (char *)gizmo_gpu_alloc_device(need_bytes, "hmax_dev_scratch");
            if(!fresh) {return decline_dev_setup();}
            if(g_hmax_dev_scratch) {
                try {
                    exec.fence("hmax_dev_scratch_grow");
                } catch(...) {
                    const int rc = fail_dev_runtime("gpu_force_update_hmax_local: scratch grow fence failed",
                                                    "hmax_dev_scratch_grow_recover");
                    gizmo_gpu_free_device_unfenced(fresh);
                    return rc;
                }
                gizmo_gpu_free_device_unfenced(g_hmax_dev_scratch);
            }
            g_hmax_dev_scratch = fresh;
            g_hmax_dev_scratch_cap = need_bytes;
        }
        if(!g_hmax_counters_pin) {
            g_hmax_counters_pin = (int *)gizmo_gpu_alloc_pinned_host((5 + tiny_words) * sizeof(int), "hmax_counters_pin");
            if(!g_hmax_counters_pin) {return decline_dev_setup();}
        }
        if(list_cap > g_hmax_domain_list_pin_cap || !g_hmax_domain_list_pin) {
            int *fresh = (int *)gizmo_gpu_alloc_pinned_host((size_t)list_cap * sizeof(int), "hmax_domain_list_pin");
            if(!fresh) {return decline_dev_setup();}
            if(g_hmax_domain_list_pin) {gizmo_gpu_free_pinned_host(g_hmax_domain_list_pin);}
            g_hmax_domain_list_pin = fresh;
            g_hmax_domain_list_pin_cap = list_cap;
        }
        if(coverage.radius) {
            if(list_cap > g_hmax_reach_flags_pin_cap || !g_hmax_reach_flags_pin) {
                unsigned char *fresh = (unsigned char *)gizmo_gpu_alloc_pinned_host((size_t)list_cap * sizeof(unsigned char), "hmax_reach_flags_pin");
                if(!fresh) {return decline_dev_setup();}
                if(g_hmax_reach_flags_pin) {gizmo_gpu_free_pinned_host(g_hmax_reach_flags_pin);}
                g_hmax_reach_flags_pin = fresh;
                g_hmax_reach_flags_pin_cap = list_cap;
            }
            if(NTopnodes > g_hmax_reach_dev_cap || !g_hmax_reach_stamps_dev) {
                const size_t st_bytes = (size_t)NTopnodes * sizeof(int);
                if(!gizmo_gpu_let_hbm_fits(st_bytes) || !gizmo_device_has_room(st_bytes, 0.5)) {return decline_dev_setup();}
                int *fresh = (int *)gizmo_gpu_alloc_device(st_bytes, "hmax_reach_stamps_dev");
                if(!fresh) {return decline_dev_setup();}
                if(g_hmax_reach_stamps_dev) {
                    try {
                        exec.fence("hmax_reach_stamps_grow");
                    } catch(...) {
                        const int rc = fail_dev_runtime("gpu_force_update_hmax_local: reach stamps grow fence failed",
                                                        "hmax_reach_stamps_grow_recover");
                        gizmo_gpu_free_device_unfenced(fresh);
                        return rc;
                    }
                    gizmo_gpu_free_device_unfenced(g_hmax_reach_stamps_dev);
                }
                g_hmax_reach_stamps_dev = fresh;
                g_hmax_reach_dev_cap = NTopnodes;
                g_hmax_reach_dev_stamp = 0;
                try {
                    Kokkos::deep_copy(exec, Kokkos::View<int *, DevSp, Unm>(g_hmax_reach_stamps_dev, (size_t)NTopnodes), 0);
                } catch(...) {
                    return fail_dev_runtime("gpu_force_update_hmax_local: reach stamps zero failed",
                                            "hmax_reach_zero_recover");
                }
            }
        }
        int *base_i = reinterpret_cast<int *>(g_hmax_dev_scratch);
        /* Layout: [5 counters: claim_cnt, claim_ovf, domain_cnt, raised_cnt, raised_ovf],
         * domain_list[ntop], claim_list[claim_cap], raised_list[raised_cap], reach_flags[ntop]. */
        flags_dev        = base_i;              /* [0..1] */
        domain_count_dev = base_i + 2;          /* [2] */
        raised_flags_dev = base_i + 3;          /* [3..4] */
        if(use_tiny_guard) {tiny_status = reinterpret_cast<GpuHmaxTinyGuard *>(base_i + 5);}
        domain_list_dev  = base_i + counter_words;
        claim_list_dev   = domain_list_dev + list_cap;
        raised_list_dev  = claim_list_dev + claim_cap;
        reach_flags_dev  = reinterpret_cast<unsigned char *>(raised_list_dev + raised_cap);
        if(tiny && !gizmo_gpu_default_space_is_host() && n_active <= kFusedLocalHmaxMaxActive
           && tree.father && tree.ti_lastkicked && tree.flag
           && Numnodestree > 0 && Numnodestree <= gpu_gravity_tree_capacity()
           && gpu_force_kick_prepare_sparse_drift(tiny_tables, tiny_current)) {
            tiny_fused = true;
        }
        if(!tiny_fused) {
            try {
                Kokkos::deep_copy(exec, Kokkos::View<int *, DevSp, Unm>(flags_dev, counter_words), 0);
            } catch(...) {
                return fail_dev_runtime("gpu_force_update_hmax_local: counter zero failed",
                                        "hmax_counters_zero_recover");
            }
        }
        /* Pre-fence direct pinned packing on device-addressable discrete backends:
         * writes ONLY the actual changed top-leaf records (k < *dcount) directly into
         * g_top_bounds_pin alongside the 3 counters, eliminating gather_reach_flags,
         * 3 D2H copies, and the post-Allgather hmax_pack_top launch + fence.
         * Non-device-addressable backends stay on the exact-count portable path. */
        if constexpr (hmax_pin_dev_ok) {
            if(!tiny && export_cap >= 1) {
                const size_t pack_bytes = (size_t)export_cap * sizeof(DomainHmaxPacked);
                if(pack_bytes <= GIZMO_TOP_BOUNDS_RETAIN_CAP) {
                    if(top_bounds_ensure_pin(pack_bytes)) {
                        dev_direct_pack = true;
                    } else if(gizmo_controlled_stop_local_reason() != NULL) {
                        DomainList = NULL;
                        DomainNumChanged = 0;
                        return 0;
                    }
                }
            }
        }
    } else {
        const size_t int_bytes = ((size_t) ntop + 1 + 2 + claim_cap + 2 + raised_cap) * sizeof(int);
        const size_t need_bytes = int_bytes;
        if(need_bytes > g_hmax_update_scratch_cap || !g_hmax_update_scratch)
        {
            if(g_hmax_update_scratch) {
                try {
                    Kokkos::fence("hmax_shared_scratch_grow");
                } catch(...) {
                    try {
                        Kokkos::fence("hmax_shared_scratch_grow_recover");
                    } catch(...) {
                        gizmo_fatal_hard_exit_reviewed(929714,
                            "gpu_force_update_hmax_local: shared scratch grow recovery fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    if(gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(929714,
                            "gpu_force_update_hmax_local: shared scratch grow fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    DomainList = NULL;
                    DomainNumChanged = 0;
                    return 0;
                }
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_hmax_update_scratch);
                g_hmax_update_scratch = NULL;
                g_hmax_update_scratch_cap = 0;
            }
            if(!gizmo_gpu_memory_is_host_coherent() && !gizmo_device_has_room(need_bytes, 0.5)) {return 1;}
            g_hmax_update_scratch = (char *) gizmo_gpu_alloc_shared(need_bytes, "hmax_update_scratch");
            if(!g_hmax_update_scratch) {return 1;}
            if(gizmo_particle_storage_is_host_resident()) {
                gizmo_gpu_place_shared(g_hmax_update_scratch, need_bytes, /*host*/ 1, "hmax_update_scratch");
            }
            g_hmax_update_scratch_cap = need_bytes;
        }
        char *scratch = g_hmax_update_scratch;
        domain_list_dev  = (int *) scratch;
        domain_count_dev = domain_list_dev + ntop;
        flags_dev        = domain_count_dev + 1;
        claim_list_dev   = flags_dev + 2;
        raised_flags_dev = claim_list_dev + claim_cap;
        raised_list_dev  = raised_flags_dev + 2;
        domain_count_dev[0] = 0;
        flags_dev[0] = flags_dev[1] = 0;
        raised_flags_dev[0] = raised_flags_dev[1] = 0;
        if(coverage.radius && NTopnodes > hmax_reach_capacity) {
            auto *fresh = static_cast<int *>(gizmo_gpu_alloc_shared(size_t(NTopnodes) * sizeof(int), "hmax_reach_leaf_stamps"));
            if(!fresh) {return 1;}
            if(hmax_reach_stamps) {gizmo_gpu_free_shared(hmax_reach_stamps);}
            hmax_reach_stamps = fresh;
            hmax_reach_capacity = NTopnodes;
            memset(hmax_reach_stamps, 0, size_t(NTopnodes) * sizeof(int));
            hmax_reach_stamp = 0;
        }
    }

    ForceArenaPhaseGuard hmax_phase;
    const particle_data *Pp = P;
    if(resident && step_discrete_particle_storage()) {
        using namespace particle_arena;
        hmax_phase.begin(fields(FG_GEOM) | fields(FG_TIMEBIN), 0, "gpu_force_update_hmax");
        Pp = hmax_phase.phase.p;
    } else {
        gpu_particles_arena_set_site("gpu_force_update_hmax");
        gpu_particles_arena_acquire(NumPart, P, CellP);
        Pp = gpu_particles_arena_P();
    }
    int            *Fa = Father;
    struct NODE    *No = Nodes;
    struct extNODE *Ex = Extnodes;
    if(!Pp) {return 1;}

    /* 1-2. claim and bring current any stale ancestor chains (skipped when the tree is already
     * certified current at ti_now, where every node's Ti_current == ti_now and mirror is fresh). */
    DomainList = dev_scratch_mode ? g_hmax_domain_list_pin : domain_list_dev;
    DomainNumChanged = 0;
    int fused_claim_stamp = 0;
    if(tiny_fused) {
        fused_claim_stamp = ++GlobFlag;
    } else if(use_tiny_guard) {
        GlobFlag++;
        try {
            if(!gpu_hmax_enqueue_tiny_claim_drift(exec, active_dev, n_active, Pp, claim_list_dev,
                                                int(claim_cap), int(claim_depth), GlobFlag, ti_now, tiny_status)) {
                exec.fence("hmax_tiny_setup_decline");
                if(gizmo_controlled_stop_local_reason()) {DomainList = nullptr; return 0;}
                return hmax_tiny_retry_stock;
            }
        } catch(...) {
            try {exec.fence("hmax_tiny_claim_recover");}
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(929714, "tiny hmax claim drain failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(929714, "tiny hmax claim launch failed", __FILE__, __LINE__, __FUNCTION__);
            DomainList = nullptr;
            return 0;
        }
    }
    else if(!gpu_gravity_tree_nodes_current_at(ti_now) && n_active > 0)
    {
        GlobFlag++;
        const int gclaim = GlobFlag;
        const int claim_cap_i = (int) claim_cap;
        int claim_count_h = 0, claim_ovf_h = 0;
        {
            int *claim_cursor = flags_dev, *claim_overflow = flags_dev + 1, *claim_list = claim_list_dev;
            const int *act = active_dev;
            const integertime ti = ti_now;
            bool claim_ok = false;
            try {
                Kokkos::parallel_for("gpu_hmax_claim_chains", Kokkos::RangePolicy<>(exec, 0, n_active),
                                     KOKKOS_LAMBDA(const int idx) {
                    const int i = act[idx];
                    if(!(Pp[i].Mass > 0)) {return;}
                    int no = Fa[i];
                    while(no >= 0) {
                        const int off = no - base;
                        if((mirror ? tree.node_ti[off] : No[no].Ti_current) == ti) {break;}
                        if(Kokkos::atomic_exchange(mirror ? &tree.flag[off] : &Ex[no].Flag, gclaim) == gclaim) {break;}
                        const int slot = Kokkos::atomic_fetch_add(claim_cursor, 1);
                        if(slot < claim_cap_i) {claim_list[slot] = no;}
                        else {Kokkos::atomic_store(claim_overflow, 1);}
                        no = mirror ? tree.father[off] : No[no].u.d.father;
                    }
                });
                if(dev_scratch_mode) {
                    Kokkos::deep_copy(exec,
                        Kokkos::View<int *, PinSp, Unm>(g_hmax_counters_pin, 2u),
                        Kokkos::View<const int *, DevSp, Unm>(flags_dev, 2u));
                }
                OTH_CONTROL_SITE(HmaxClaimFence);
                exec.fence("gpu_hmax_claim_chains");
                claim_ok = !gizmo_gpu_check_last_error("gpu_hmax_claim_chains", n_active);
            } catch(...) {
                try { exec.fence("gpu_hmax_claim_chains_recover"); } catch(...) {}
                if(gizmo_controlled_stop_local_reason() == NULL) {
                    gizmo_request_controlled_stop(929714, "gpu_force_update_hmax_local: claim chains threw",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                claim_ok = false;
            }
            if(!claim_ok) {
                if(!mirror) {gpu_node_dirty_mark_unsafe();}
                DomainList = NULL;
                DomainNumChanged = 0;
                return 0;
            }
        }
        claim_count_h = dev_scratch_mode ? g_hmax_counters_pin[0] : flags_dev[0];
        claim_ovf_h   = dev_scratch_mode ? g_hmax_counters_pin[1] : flags_dev[1];
        if(claim_ovf_h) {DomainList = NULL; return GPU_HMAX_CLAIM_OVERFLOW;}
        const int n_claimed = claim_count_h;

        if(n_claimed > 0) {
            if(gpu_device_node_list_bring_current(claim_list_dev, n_claimed, All.TreeNodeIndexBase, gpu_gravity_tree_capacity(), ti_now) == 0) {
                mode_b_host_tree_sync_nodes_from_device(claim_list_dev, n_claimed, mirror ? nullptr : claim_list_dev);
            } else if(gpu_force_drift_nodes(ti_now) != 0) {
                printf("Task=%d force_update_hmax (device): the active chains could not be brought current\n", ThisTask); fflush(stdout);
                endrun(929711);
                return 0;
            }
        }
    }

    /* 3. raise the bands */
    GlobFlag++;
    const int gband = GlobFlag;
    int domain_count_h = 0, raised_count_h = 0, raised_ovf_h = 0;
    int tiny_drifted = 0;
    bool modeb_synced_inline = false;
    {
        const int *act = active_dev;
        int *dlist = domain_list_dev, *dcount = domain_count_dev;
        int *raised_cursor = raised_flags_dev, *raised_overflow = raised_flags_dev + 1, *raised = raised_list_dev;
        const int raised_cap_i = (int) raised_cap;
        int reach_stamp = 0;
        int *reach_stamps = nullptr;
        if(dev_scratch_mode) {
            if(coverage.radius && g_hmax_reach_dev_stamp == INT_MAX) {
                try {
                    Kokkos::deep_copy(exec, Kokkos::View<int *, DevSp, Unm>(g_hmax_reach_stamps_dev, (size_t)g_hmax_reach_dev_cap), 0);
                } catch(...) {
                    try {
                        exec.fence("hmax_reach_wrap_recover");
                    } catch(...) {
                        gizmo_fatal_hard_exit_reviewed(929714,
                            "gpu_force_update_hmax_local: reach wrap recovery fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    if(gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(929714,
                            "gpu_force_update_hmax_local: reach wrap zero failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    DomainList = NULL;
                    DomainNumChanged = 0;
                    return 0;
                }
                g_hmax_reach_dev_stamp = 0;
            }
            hmax_tested_reach = coverage.radius && g_hmax_reach_stamps_dev;
            reach_stamp = hmax_tested_reach ? ++g_hmax_reach_dev_stamp : 0;
            reach_stamps = hmax_tested_reach ? g_hmax_reach_stamps_dev : nullptr;
        } else {
            if(coverage.radius && hmax_reach_stamp == INT_MAX) {
                memset(hmax_reach_stamps, 0, size_t(hmax_reach_capacity) * sizeof(int));
                hmax_reach_stamp = 0;
            }
            hmax_tested_reach = coverage.radius && hmax_reach_stamps;
            reach_stamp = hmax_tested_reach ? ++hmax_reach_stamp : 0;
            reach_stamps = hmax_tested_reach ? hmax_reach_stamps : nullptr;
        }
        const int top_count = NTopnodes;
        const double max_kernel_radius = (double) All.MaxKernelRadius;
        int modeb_inline_num_nodes = 0;
        ModeBHostNode *const modeb_inline_nodes = tiny_fused
            ? gpu_force_modeb_inline_nodes_if_ready(tree, base, modeb_inline_num_nodes)
            : nullptr;
        const int modeb_sync_stamp = modeb_inline_nodes ? ++GlobFlag : 0;
        bool raise_ok = false;
        bool modeb_raised_synced_async = false;
        try {
            if(tiny_fused) {
                /* Wave 79W Pillar 3 + Stage 107A: single-workgroup 1-launch fused tiny hmax
                 * (zero + claim/validate + drift + raise_bands + tiny_pack + inline ModeBHostNode sync
                 * + atomic counter publication). */
                GIZMO_GPU_ENSURE_ALL_FRESH();
                const int claim_cap_i = (int) claim_cap;
                const int claim_depth_i = (int) claim_depth;
                const int nodes_cnt = Numnodestree;
                const int part_cnt = NumPart;
                const int claim_stamp_d = fused_claim_stamp;
                const bool current_d = tiny_current;
                const DriftKickTableView tables_d = tiny_tables;
                int *const claimed_d = claim_list_dev;
                DomainHmaxPacked *const packed = hmax_pin_dev_ok ? g_hmax_tiny_receipt : g_hmax_tiny_records;
                int *const counters_pin = g_hmax_counters_pin;
                int *const counters_dev = flags_dev;
                const size_t n_cwords = counter_words;
                const int team_sz = gizmo_gpu_default_space_is_host() ? 1 : kFusedReceiptTeamSize;
                Kokkos::parallel_for("gpu_hmax_tiny_fused", FusedReceiptTeamPolicy(exec, 1, team_sz),
                    KOKKOS_LAMBDA(const FusedReceiptTeamPolicy::member_type &team) {
                        const int tid = team.team_rank();
                        if(tid == 0) {
                            for(size_t w = 0; w < n_cwords; ++w) {counters_dev[w] = 0;}
                        }
                        Kokkos::memory_fence();
                        team.team_barrier();

                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_active), [&](const int idx) {
                            gpu_hmax_tiny_claim_one(idx, act, Pp, Fa, tree, claimed_d, claim_cap_i, claim_depth_i,
                                                    base, nodes_cnt, part_cnt, claim_stamp_d, ti_now, current_d, tiny_status);
                        });
                        Kokkos::memory_fence();
                        team.team_barrier();

                        int go = 0, n_cl = 0;
                        if(tid == 0) {
                            const int inv = Kokkos::atomic_load(&tiny_status->invalid);
                            const int ovf = Kokkos::atomic_load(&tiny_status->overflow);
                            const int val = Kokkos::atomic_load(&tiny_status->validated);
                            n_cl = Kokkos::atomic_load(&tiny_status->count);
                            go = (!inv && !ovf && val == n_active) ? 1 : 0;
                            if(!go) {hmax_publish_counters_atomic(counters_dev, counters_pin, n_cwords, hmax_pin_dev_ok);}
                        }
                        team.team_broadcast(go, 0);
                        team.team_broadcast(n_cl, 0);
                        if(!go) {return;}

                        if(!current_d && n_cl > 0) {
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_cl), [&](const int idx) {
                                gpu_hmax_claimed_drift_one(idx, claimed_d, tree, base, ti_now, tables_d,
                                                           max_kernel_radius, tiny_status);
                            });
                            Kokkos::memory_fence();
                            team.team_barrier();

                            if(tid == 0) {
                                const int df = Kokkos::atomic_load(&tiny_status->drift_failed);
                                const int dr = Kokkos::atomic_load(&tiny_status->drifted);
                                go = (!df && dr == n_cl) ? 1 : 0;
                                if(!go) {hmax_publish_counters_atomic(counters_dev, counters_pin, n_cwords, hmax_pin_dev_ok);}
                            }
                            team.team_broadcast(go, 0);
                            if(!go) {return;}
                        }

                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_active), [&](const int idx) {
                            hmax_raise_bands_one(idx, act, Pp, Fa, tree, No, Ex, /*mirror=*/true, base, gband,
                                                 list_cap, top_count, max_kernel_radius, raised_cursor, raised_overflow,
                                                 raised, raised_cap_i, dcount, dlist, reach_stamps, reach_stamp, coverage);
                        });
                        Kokkos::memory_fence();
                        team.team_barrier();

                        int rovf_d = 0, n_pack = 0, n_raised_d = 0;
                        if(tid == 0) {
                            rovf_d = Kokkos::atomic_load(raised_overflow);
                            const int dc = Kokkos::atomic_load(dcount);
                            const int rc = Kokkos::atomic_load(raised_cursor);
                            n_pack = (!rovf_d && dc > 0 && dc <= export_cap) ? dc : 0;
                            n_raised_d = (!rovf_d && rc > 0) ? ((rc < raised_cap_i) ? rc : raised_cap_i) : 0;
                        }
                        team.team_broadcast(rovf_d, 0);
                        team.team_broadcast(n_pack, 0);
                        team.team_broadcast(n_raised_d, 0);
                        if(n_pack > 0) {
                            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_pack), [&](const int k) {
                                hmax_tiny_pack_one(k, dlist, base, top_count, tree, reach_stamps, reach_stamp, packed);
                            });
                            Kokkos::memory_fence();
                            team.team_barrier();
                        }
                        if(modeb_inline_nodes && !rovf_d) {
                            if(!current_d && n_cl > 0) {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_cl), [&](const int k) {
                                    const int off = claimed_d[k] - base;
                                    if(off >= 0 && off < modeb_inline_num_nodes &&
                                       Kokkos::atomic_exchange(&tree.flag[off], modeb_sync_stamp) != modeb_sync_stamp) {
                                        gpu_force_modeb_pack_mirror_node(modeb_inline_nodes[off], tree, off);
                                    }
                                });
                                Kokkos::memory_fence();
                                team.team_barrier();
                            }
                            if(n_raised_d > 0) {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_raised_d), [&](const int k) {
                                    const int off = raised[k] - base;
                                    if(off >= 0 && off < modeb_inline_num_nodes &&
                                       Kokkos::atomic_exchange(&tree.flag[off], modeb_sync_stamp) != modeb_sync_stamp) {
                                        gpu_force_modeb_pack_mirror_node(modeb_inline_nodes[off], tree, off);
                                    }
                                });
                                Kokkos::memory_fence();
                                team.team_barrier();
                            }
                        }
                        if(tid == 0) {
                            hmax_publish_counters_atomic(counters_dev, counters_pin, n_cwords, hmax_pin_dev_ok);
                        }
                    });
                if constexpr (!hmax_pin_dev_ok) {
                    Kokkos::deep_copy(exec,
                        Kokkos::View<DomainHmaxPacked *, PinSp, Unm>(g_hmax_tiny_receipt, export_cap),
                        Kokkos::View<const DomainHmaxPacked *, DevSp, Unm>(packed, export_cap));
                    Kokkos::deep_copy(exec,
                        Kokkos::View<int *, PinSp, Unm>(g_hmax_counters_pin, counter_words),
                        Kokkos::View<const int *, DevSp, Unm>(flags_dev, counter_words));
                }
            } else {
            Kokkos::parallel_for("gpu_hmax_raise_bands", Kokkos::RangePolicy<>(exec, 0, n_active),
                                 KOKKOS_LAMBDA(const int idx) {
                if(tiny_status && (tiny_status->invalid || tiny_status->overflow || tiny_status->drift_failed ||
                                   tiny_status->validated != n_active || tiny_status->drifted != tiny_status->count)) {return;}
                hmax_raise_bands_one(idx, act, Pp, Fa, tree, No, Ex, mirror, base, gband,
                                     list_cap, top_count, max_kernel_radius, raised_cursor, raised_overflow,
                                     raised, raised_cap_i, dcount, dlist, reach_stamps, reach_stamp, coverage);
            });
            if(tiny) {
                DomainHmaxPacked *const packed = hmax_pin_dev_ok ? g_hmax_tiny_receipt : g_hmax_tiny_records;
                int *const counters_pin = g_hmax_counters_pin;
                const int *const counters_dev = flags_dev;
                const size_t n_cwords = counter_words;
                Kokkos::parallel_for("gpu_hmax_tiny_pack", Kokkos::RangePolicy<>(exec, 0, export_cap),
                    KOKKOS_LAMBDA(int k) {
                        if constexpr (hmax_pin_dev_ok) {
                            /* Publish all counter_words unconditionally BEFORE any early-return guard
                             * so host validation always sees current invalid/overflow/drift_failed flags. */
                            if(k == 0) {
                                for(size_t w = 0; w < n_cwords; ++w) {counters_pin[w] = counters_dev[w];}
                            }
                        }
                        if(tiny_status->invalid || tiny_status->overflow || tiny_status->drift_failed ||
                           tiny_status->validated != n_active || tiny_status->drifted != tiny_status->count || *raised_overflow || *dcount > export_cap || k >= *dcount) {return;}
                        hmax_tiny_pack_one(k, dlist, base, top_count, tree, reach_stamps, reach_stamp, packed);
                    });
                if constexpr (!hmax_pin_dev_ok) {
                    Kokkos::deep_copy(exec,
                        Kokkos::View<DomainHmaxPacked *, PinSp, Unm>(g_hmax_tiny_receipt, export_cap),
                        Kokkos::View<const DomainHmaxPacked *, DevSp, Unm>(packed, export_cap));
                    Kokkos::deep_copy(exec,
                        Kokkos::View<int *, PinSp, Unm>(g_hmax_counters_pin, counter_words),
                        Kokkos::View<const int *, DevSp, Unm>(flags_dev, counter_words));
                }
            } else if(dev_scratch_mode) {
                if(dev_direct_pack) {
                    DomainHmaxPacked *const packed = reinterpret_cast<DomainHmaxPacked *>(g_top_bounds_pin);
                    int *const counters_pin = g_hmax_counters_pin;
                    const int *const counters_dev = flags_dev;
                    const size_t n_cwords = counter_words;
                    const bool publish_all_cwords = use_tiny_guard;
                    Kokkos::parallel_for("gpu_hmax_dev_pack", Kokkos::RangePolicy<>(exec, 0, export_cap),
                        KOKKOS_LAMBDA(const int k) {
                            if(k == 0) {
                                if(publish_all_cwords) {
                                    for(size_t w = 0; w < n_cwords; ++w) {counters_pin[w] = counters_dev[w];}
                                } else {
                                    for(int w = 0; w < 3; ++w) {counters_pin[2 + w] = counters_dev[2 + w];}
                                }
                            }
                            if(tiny_status && (tiny_status->invalid || tiny_status->overflow || tiny_status->drift_failed ||
                                               tiny_status->validated != n_active || tiny_status->drifted != tiny_status->count)) {return;}
                            const int dc = *dcount;
                            if(dc <= 0 || dc > export_cap || k >= dc) {return;}
                            hmax_tiny_pack_one(k, dlist, base, top_count, tree, reach_stamps, reach_stamp, packed);
                        });
                } else {
                    if(hmax_tested_reach) {
                        Kokkos::parallel_for("gpu_hmax_gather_reach_flags", Kokkos::RangePolicy<>(exec, 0, export_cap),
                            KOKKOS_LAMBDA(const int k) {
                                if(tiny_status && (tiny_status->invalid || tiny_status->overflow || tiny_status->drift_failed ||
                                                   tiny_status->validated != n_active || tiny_status->drifted != tiny_status->count)) {return;}
                                if(k >= *dcount) {return;}
                                const int off = dlist[k] - base;
                                reach_flags_dev[k] = (off >= 0 && off < top_count && reach_stamps[off] == reach_stamp)
                                    ? (unsigned char)1 : (unsigned char)0;
                            });
                        Kokkos::deep_copy(exec,
                            Kokkos::View<unsigned char *, PinSp, Unm>(g_hmax_reach_flags_pin, size_t(export_cap)),
                            Kokkos::View<const unsigned char *, DevSp, Unm>(reach_flags_dev, size_t(export_cap)));
                    }
                    Kokkos::deep_copy(exec,
                        Kokkos::View<int *, PinSp, Unm>(g_hmax_domain_list_pin, size_t(export_cap)),
                        Kokkos::View<const int *, DevSp, Unm>(dlist, size_t(export_cap)));
                    if(use_tiny_guard) {
                        Kokkos::deep_copy(exec,
                            Kokkos::View<int *, PinSp, Unm>(g_hmax_counters_pin, counter_words),
                            Kokkos::View<const int *, DevSp, Unm>(flags_dev, counter_words));
                    } else {
                        Kokkos::deep_copy(exec,
                            Kokkos::View<int *, PinSp, Unm>(g_hmax_counters_pin + 2, 3u),
                            Kokkos::View<const int *, DevSp, Unm>(domain_count_dev, 3u));
                    }
                }
            }
            } /* !tiny_fused */
            if(!tiny_fused && dev_scratch_mode && mirror && !grav_host_tree_is_active()) {
                int mb_num = 0;
                ModeBHostNode *mb_nodes = gpu_force_modeb_inline_nodes_if_ready(tree, base, mb_num);
                if(mb_nodes && (int)raised_cap > 0
                   && gpu_mode_b_host_tree_sync_nodes_device_async(mb_nodes, raised_list_dev, raised_flags_dev,
                                                                   (int)raised_cap, raised_flags_dev + 1,
                                                                   base, mb_num) == 0) {
                    modeb_raised_synced_async = true;
                }
            }
            OTH_CONTROL_SITE(HmaxRaiseFence);
            exec.fence("gpu_hmax_raise_bands");
            raise_ok = !gizmo_gpu_check_last_error("gpu_hmax_raise_bands", n_active);
        } catch(...) {
            try { exec.fence("gpu_hmax_raise_bands_recover"); } catch(...) {}
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(929714, "gpu_force_update_hmax_local: raise bands threw",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            raise_ok = false;
        }
        if(!raise_ok) {
            if(modeb_inline_nodes) {mode_b_host_tree_invalidate();}
            if(!mirror) {gpu_node_dirty_mark_unsafe();}
            DomainList = NULL;
            DomainNumChanged = 0;
            return 0;
        }
        domain_count_h = dev_scratch_mode ? g_hmax_counters_pin[2] : domain_count_dev[0];
        raised_count_h = dev_scratch_mode ? g_hmax_counters_pin[3] : raised_flags_dev[0];
        raised_ovf_h   = dev_scratch_mode ? g_hmax_counters_pin[4] : raised_flags_dev[1];
        if(use_tiny_guard) {
            GpuHmaxTinyGuard ready;
            memcpy(&ready, g_hmax_counters_pin + 5, sizeof(ready));
            if(!ready.invalid && ready.overflow && !gizmo_controlled_stop_local_reason()) {
                DomainList = nullptr;
                return hmax_tiny_retry_stock;
            }
            if(ready.invalid || ready.drift_failed || ready.validated != n_active || ready.drifted != ready.count ||
               (tiny && raised_ovf_h) || gizmo_controlled_stop_local_reason()) {
                if(dev_fused_claim && !tiny && !gizmo_controlled_stop_local_reason()) {
                    /* Medium-N guarded claim/drift falls back cleanly to the stock claim +
                     * full-drift recovery path (raise/pack skipped on failure, stamps scratch-only). */
                    DomainList = nullptr;
                    return hmax_tiny_retry_stock;
                }
                if(modeb_inline_nodes) {mode_b_host_tree_invalidate();}
                if(!gizmo_controlled_stop_local_reason()) {
                    gizmo_request_controlled_stop(929714, "tiny hmax receipt validation failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                DomainList = nullptr;
                return 0;
            }
            tiny_drifted = ready.drifted;
        }
        if(dev_scratch_mode && (domain_count_h < 0 || domain_count_h > export_cap)) {
            if(modeb_inline_nodes) {mode_b_host_tree_invalidate();}
            gizmo_request_controlled_stop(929714, "gpu_force_update_hmax_local: out-of-range top-leaf export count",
                                          __FILE__, __LINE__, __FUNCTION__);
            DomainList = NULL;
            DomainNumChanged = 0;
            return 0;
        }
        if(raise_ok && modeb_raised_synced_async && !raised_ovf_h && raised_count_h > 0 && tiny_drifted == 0) {
            mode_b_host_tree_note_bound_change();
            modeb_synced_inline = true;
        }
        if(tiny_fused && modeb_inline_nodes) {
            modeb_synced_inline = true;
            if(tiny_drifted > 0) {
                mode_b_host_tree_note_bound_change();
                if(grav_host_tree_is_active()) {grav_host_tree_invalidate();}
            } else if(raised_count_h > 0) {
                mode_b_host_tree_note_bound_change();
            }
        }
    }
    hmax_phase.end();
    if(!modeb_synced_inline) {
        if(tiny_drifted > 0) {
            /* The stock claim path publishes drifted geometry to both host
             * walker shadows, including nodes whose hmax bands did not grow. */
            mode_b_host_tree_sync_nodes_from_device(claim_list_dev, tiny_drifted, nullptr);
        }
        const int n_raised = (raised_count_h < (int) raised_cap) ? raised_count_h : (int) raised_cap;
        if(raised_ovf_h) {
            if(!mirror) {gpu_node_dirty_mark_unsafe();}
            mode_b_host_tree_refresh_nodes_from_device();
        } else if(n_raised > 0) {
            if(!mirror && gpu_device_node_list_publish(raised_list_dev, n_raised, All.TreeNodeIndexBase, gpu_gravity_tree_capacity()) != 0) {
                for(int k = 0; k < n_raised; k++) {gpu_node_dirty_claim(raised_list_dev[k]);}
            }
            mode_b_host_tree_sync_nodes_from_device(raised_list_dev, n_raised, mirror ? nullptr : raised_list_dev, false);
        }
    }
    DomainNumChanged = domain_count_h;
    if(DomainNumChanged > ntop)
    {
        printf("Task=%d force_update_hmax (device): %d changed top-level nodes exceeds the %d-entry list\n", ThisTask, DomainNumChanged, ntop);
        fflush(stdout);
        DomainNumChanged = ntop;
        endrun(929713);
    }
    if(tiny) {
        g_hmax_tiny_count = DomainNumChanged;
        g_hmax_tiny_ready = true;
        for(int k = 0; k < g_hmax_tiny_count; ++k) {
            g_hmax_domain_list_pin[k] = g_hmax_tiny_receipt[k].node;
            if(hmax_tested_reach) {g_hmax_reach_flags_pin[k] = g_hmax_tiny_receipt[k].reach_map_stale;}
        }
    } else if(dev_direct_pack) {
        const auto *packed = reinterpret_cast<const DomainHmaxPacked *>(g_top_bounds_pin);
        for(int k = 0; k < DomainNumChanged; ++k) {
            g_hmax_domain_list_pin[k] = packed[k].node;
            if(hmax_tested_reach) {g_hmax_reach_flags_pin[k] = packed[k].reach_map_stale;}
        }
        g_hmax_dev_packed_count = DomainNumChanged;
        g_hmax_dev_packed_ready = true;
    }
    if(dev_scratch_mode) {
        g_hmax_dev_mode_active = true;
        g_hmax_domain_list_dev_active = domain_list_dev;
        g_hmax_domain_list_dev_count = DomainNumChanged;
    }
    return 0;
}


} // namespace

extern "C" int gpu_force_hmax_tiny_receipt_records(void)
{
    return g_hmax_tiny_ready ? g_hmax_tiny_count : -1;
}

extern "C" int gpu_force_update_hmax_local(void)
{
    const int result = gpu_force_update_hmax_local_impl(true);
    return result == hmax_tiny_retry_stock ? gpu_force_update_hmax_local_impl(false) : result;
}

static void top_bounds_trim_oversize_unfenced(void)
{
    /* Invariant: callers MUST guarantee no GPU kernel (tracked or untracked) still reads or writes
     * g_top_bounds_{dev,pin,changed_dev} before invoking this unfenced free. Either an explicit
     * stream fence or a completed g_top_bounds_async_event query must precede this call. */
    if(g_top_bounds_dev && g_top_bounds_dev_cap > GIZMO_TOP_BOUNDS_RETAIN_CAP) {
        gizmo_gpu_free_device_unfenced(g_top_bounds_dev);
        g_top_bounds_dev = nullptr;
        g_top_bounds_dev_cap = 0;
    }
    if(g_top_bounds_pin && g_top_bounds_pin_cap > GIZMO_TOP_BOUNDS_RETAIN_CAP) {
        g_hmax_dev_packed_count = 0;
        g_hmax_dev_packed_ready = false;
        gizmo_gpu_free_pinned_host(g_top_bounds_pin);
        g_top_bounds_pin = nullptr;
        g_top_bounds_pin_cap = 0;
    }
    if(g_top_bounds_changed_dev && g_top_bounds_changed_cap * sizeof(int) > GIZMO_TOP_BOUNDS_RETAIN_CAP) {
        gizmo_gpu_free_device_unfenced(g_top_bounds_changed_dev);
        g_top_bounds_changed_dev = nullptr;
        g_top_bounds_changed_cap = 0;
    }
}

bool gpu_top_bounds_async_is_pending(void)
{
    return __atomic_load_n(&g_top_bounds_async_pending, __ATOMIC_ACQUIRE);
}

void gpu_top_bounds_drain_async_ex(bool already_fenced)
{
    if(!__atomic_load_n(&g_top_bounds_async_pending, __ATOMIC_ACQUIRE)) {
        if(g_top_bounds_trim_deferred && !g_hmax_dev_in_use) {
            top_bounds_trim_oversize_unfenced();
            g_top_bounds_trim_deferred = false;
        }
        return;
    }
    bool drained = already_fenced;
    if(!drained && g_top_bounds_async_event) {
        const int q = gizmo_gpu_stream_event_query(g_top_bounds_async_event);
        if(q == 1) {
            drained = true;
        } else if(q < 0) {
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(929714, "gpu_top_bounds_drain_async: event query failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        }
    }
    if(!drained) {
        try {
            Kokkos::DefaultExecutionSpace().fence("gpu_top_bounds_drain_async");
        } catch(...) {
            try {
                Kokkos::DefaultExecutionSpace().fence("gpu_top_bounds_drain_async_recover");
            } catch(...) {
                gizmo_fatal_hard_exit_reviewed(929714,
                    "gpu_top_bounds_drain_async: recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(929714,
                    "gpu_top_bounds_drain_async: fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
    }
    const char *lbl = g_top_bounds_async_label ? g_top_bounds_async_label : "top_bounds_async";
    const int cnt = g_top_bounds_async_count;
    const bool check_remote = g_top_bounds_async_remote_check;
    const bool modeb_dirty = g_top_bounds_async_modeb_dirty;
    const integertime remote_ti = g_top_bounds_async_remote_ti;
    const TopBoundsAsyncKind async_kind = g_top_bounds_async_kind;
    __atomic_store_n(&g_top_bounds_async_pending, false, __ATOMIC_RELEASE);
    g_top_bounds_async_label = nullptr;
    g_top_bounds_async_count = 0;
    g_top_bounds_async_remote_check = false;
    g_top_bounds_async_modeb_dirty = false;
    g_top_bounds_async_remote_ti = 0;
    g_top_bounds_async_kind = TopBoundsAsyncKind::Hmax;
    if(check_remote) {
        remote_tree_input_in_flight = false;
    }
    const bool gpu_err = (gizmo_gpu_check_last_error(lbl, cnt) != 0);
    if(gpu_err) {
        if(check_remote || modeb_dirty) {mode_b_host_tree_invalidate();}
        if(gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(929714,
                "gpu_top_bounds_drain_async: async top-bounds kernel reported error",
                __FILE__, __LINE__, __FUNCTION__);
        }
    } else if(check_remote && async_kind == TopBoundsAsyncKind::Kick) {
        /* Async certified remote kick receipt check: never reinterpret kick input as hmax records. */
        const bool ok = (kick_claims_host != nullptr) && kick_claims_host->ready(cnt) && !kick_claims_host->drift_failed;
        if(!ok) {
            mode_b_host_tree_invalidate();
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(929703,
                    "gpu_top_bounds_drain_async: async remote kick receipt invalid",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        } else if(modeb_dirty) {
            mode_b_host_tree_note_bound_change();
        }
    } else if(check_remote && remote_hmax_receipt_pin) {
        const auto done = *remote_hmax_receipt_pin;
        const bool bad_validate = (done.drift.invalid || done.drift.overflow || done.drift.validated != cnt);
        if(bad_validate && done.drift.drifted == 0 && !done.drift.drift_failed) {
            /* Lossless synchronous Stock recovery using the preserved remote_tree_input_pin payload.
             * Must run synchronously (allow_async=false) so gpu_top_bounds_drain_async() guarantees
             * g_top_bounds_async_pending == false before returning or trimming oversize buffers. */
            const bool no_host_tree = (mode_b_host_tree_view_if_ready() == nullptr)
                                   && (grav_host_tree_view_if_ready() == nullptr);
            bool recovered = false;
            if(remote_tree_input_pin && cnt > 0 && gpu_gravity_tree_soa() != nullptr && remote_ti == All.Ti_Current) {
                std::vector<DomainHmaxPacked> saved(static_cast<size_t>(cnt));
                memcpy(saved.data(), remote_tree_input_pin, static_cast<size_t>(cnt) * sizeof(DomainHmaxPacked));
                recovered = hmax_apply_top_bounds_stock_from_host(saved.data(), cnt, remote_ti, no_host_tree,
                                                                  /*allow_async=*/false);
            }
            if(!recovered) {
                mode_b_host_tree_invalidate();
                endrun(929713);
            }
        } else if(bad_validate || done.drift.drift_failed || done.drift.drifted != done.drift.count || done.raised_overflow) {
            mode_b_host_tree_invalidate();
            endrun(929713);
        } else if(modeb_dirty) {
            mode_b_host_tree_note_bound_change();
        }
    } else if(modeb_dirty) {
        mode_b_host_tree_note_bound_change();
    }
    if(g_top_bounds_trim_deferred && !g_hmax_dev_in_use
       && !__atomic_load_n(&g_top_bounds_async_pending, __ATOMIC_ACQUIRE)) {
        top_bounds_trim_oversize_unfenced();
        g_top_bounds_trim_deferred = false;
    }
}

void gpu_top_bounds_drain_async(void)
{
    gpu_top_bounds_drain_async_ex(false);
}

static bool top_bounds_is_oversize(void)
{
    return (g_top_bounds_dev_cap > GIZMO_TOP_BOUNDS_RETAIN_CAP)
        || (g_top_bounds_pin_cap > GIZMO_TOP_BOUNDS_RETAIN_CAP)
        || (g_top_bounds_changed_cap * sizeof(int) > GIZMO_TOP_BOUNDS_RETAIN_CAP);
}

static bool top_bounds_arm_async_ex(const Kokkos::DefaultExecutionSpace &exec, const char *label, int count,
                                    bool trim_oversize, bool check_remote_receipt, integertime remote_ti,
                                    bool *armed_async_out = nullptr,
                                    TopBoundsAsyncKind kind = TopBoundsAsyncKind::Hmax)
{
    if(armed_async_out) {*armed_async_out = false;}
    if(__atomic_load_n(&g_top_bounds_async_pending, __ATOMIC_ACQUIRE)) {
        gpu_top_bounds_drain_async_ex(false);
    }
    if(gizmo_gpu_check_launch_error(label, count)) {
        exec.fence("top_bounds_async_err");
        if(trim_oversize) {top_bounds_trim_oversize_unfenced();}
        return false;
    }
    if(!g_top_bounds_async_event) {g_top_bounds_async_event = gizmo_gpu_stream_event_create();}
    if(g_top_bounds_async_event && gizmo_gpu_stream_event_record(g_top_bounds_async_event) == 0) {
        g_top_bounds_async_label = label;
        g_top_bounds_async_count = count;
        g_top_bounds_async_remote_check = check_remote_receipt;
        g_top_bounds_async_remote_ti = check_remote_receipt ? remote_ti : 0;
        g_top_bounds_async_kind = kind;
        __atomic_store_n(&g_top_bounds_async_pending, true, __ATOMIC_RELEASE);
        if(top_bounds_is_oversize()) {g_top_bounds_trim_deferred = true;}
        mode_b_host_tree_note_bound_change();
        if(armed_async_out) {*armed_async_out = true;}
        return true;
    }
    exec.fence("top_bounds_async_fallback");
    const bool err = gizmo_gpu_check_last_error(label, count) != 0;
    mode_b_host_tree_note_bound_change();
    if(trim_oversize) {top_bounds_trim_oversize_unfenced();}
    return !err;
}

static bool top_bounds_arm_async(const Kokkos::DefaultExecutionSpace &exec, const char *label, int count, bool trim_oversize)
{
    return top_bounds_arm_async_ex(exec, label, count, trim_oversize, false, 0, nullptr);
}

static bool top_bounds_ensure_pin(size_t bytes)
{
    gpu_top_bounds_drain_async();
    if(bytes <= g_top_bounds_pin_cap && g_top_bounds_pin) {return true;}
    char *fresh = (char *)gizmo_gpu_alloc_pinned_host(bytes, "top_bounds_pin");
    if(!fresh) {return false;}
    if(g_top_bounds_pin) {
        try {
            Kokkos::DefaultExecutionSpace().fence("top_bounds_pin_grow");
        } catch(...) {
            try {
                Kokkos::DefaultExecutionSpace().fence("top_bounds_pin_grow_recover");
            } catch(...) {
                gizmo_fatal_hard_exit_reviewed(929714,
                    "top_bounds_ensure_pin: grow recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_gpu_free_pinned_host(fresh);
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(929714,
                    "top_bounds_ensure_pin: grow fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            return false;
        }
        gizmo_gpu_free_pinned_host(g_top_bounds_pin);
    }
    g_hmax_dev_packed_count = 0;
    g_hmax_dev_packed_ready = false;
    g_top_bounds_pin = fresh;
    g_top_bounds_pin_cap = bytes;
    return true;
}

static bool top_bounds_ensure_payload(size_t bytes)
{
    gpu_top_bounds_drain_async();
    if(bytes <= g_top_bounds_dev_cap && g_top_bounds_dev) {return true;}
    if(!gizmo_gpu_let_hbm_fits(bytes) || !gizmo_device_has_room(bytes, 0.5)) {return false;}
    char *fresh = (char *)gizmo_gpu_alloc_device(bytes, "top_bounds_dev");
    if(!fresh) {return false;}
    if(g_top_bounds_dev) {
        try {
            Kokkos::DefaultExecutionSpace().fence("top_bounds_dev_grow");
        } catch(...) {
            try {
                Kokkos::DefaultExecutionSpace().fence("top_bounds_dev_grow_recover");
            } catch(...) {
                gizmo_fatal_hard_exit_reviewed(929714,
                    "top_bounds_ensure_payload: grow recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_gpu_free_device_unfenced(fresh);
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(929714,
                    "top_bounds_ensure_payload: grow fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            return false;
        }
        gizmo_gpu_free_device_unfenced(g_top_bounds_dev);
    }
    g_top_bounds_dev = fresh;
    g_top_bounds_dev_cap = bytes;
    return true;
}

static bool top_bounds_ensure_changed(size_t ints)
{
    gpu_top_bounds_drain_async();
    if(!g_top_bounds_cursor_pin) {
        g_top_bounds_cursor_pin = (int *)gizmo_gpu_alloc_pinned_host(sizeof(int), "top_bounds_cursor_pin");
        if(!g_top_bounds_cursor_pin) {return false;}
    }
    if(ints <= g_top_bounds_changed_cap && g_top_bounds_changed_dev) {return true;}
    const size_t bytes = ints * sizeof(int);
    if(!gizmo_gpu_let_hbm_fits(bytes) || !gizmo_device_has_room(bytes, 0.5)) {return false;}
    int *fresh = (int *)gizmo_gpu_alloc_device(bytes, "top_bounds_changed_dev");
    if(!fresh) {return false;}
    if(g_top_bounds_changed_dev) {
        try {
            Kokkos::DefaultExecutionSpace().fence("top_bounds_changed_grow");
        } catch(...) {
            try {
                Kokkos::DefaultExecutionSpace().fence("top_bounds_changed_grow_recover");
            } catch(...) {
                gizmo_fatal_hard_exit_reviewed(929714,
                    "top_bounds_ensure_changed: grow recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_gpu_free_device_unfenced(fresh);
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(929714,
                    "top_bounds_ensure_changed: grow fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            return false;
        }
        gizmo_gpu_free_device_unfenced(g_top_bounds_changed_dev);
    }
    g_top_bounds_changed_dev = fresh;
    g_top_bounds_changed_cap = ints;
    return true;
}

/* Stage only the exchanged top nodes. MPI sees the same records as the host
 * route; the mirror remains authoritative on ranks that have retired AoS. */
bool gpu_hmax_pack_top_bounds(DomainHmaxPacked *host, const int *nodes, int count)
{
    if(!count) {return true;}
    gpu_top_bounds_drain_async();
    if(g_hmax_tiny_ready && host && nodes == g_hmax_domain_list_pin && count == g_hmax_tiny_count) {
        std::copy_n(g_hmax_tiny_receipt, count, host);
        return true;
    }
    if(g_hmax_dev_packed_ready && host && g_top_bounds_pin
       && nodes == g_hmax_domain_list_pin && count == g_hmax_dev_packed_count) {
        std::copy_n(reinterpret_cast<const DomainHmaxPacked *>(g_top_bounds_pin), count, host);
        g_hmax_dev_packed_ready = false;
        return true;
    }
    g_hmax_dev_packed_ready = false;
    struct HmaxUseGuard {
        int &flag;
        explicit HmaxUseGuard(int &f) : flag(f) { flag = 1; }
        ~HmaxUseGuard() { flag = 0; }
    } use_guard(g_hmax_dev_in_use);
    const auto tree = *gpu_gravity_tree_soa();
    const int base = All.TreeNodeIndexBase;
    const size_t bytes = (size_t)count * sizeof(DomainHmaxPacked);
    constexpr bool top_pin_dev_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
    const bool dev_nodes_ready = (g_hmax_dev_mode_active && nodes == g_hmax_domain_list_pin
       && count <= g_hmax_domain_list_dev_count && g_hmax_domain_list_dev_active);
    const bool use_direct_pin = top_pin_dev_ok && !gizmo_gpu_memory_is_host_coherent()
        && dev_nodes_ready && top_bounds_ensure_pin(bytes);
    DomainHmaxPacked *out = nullptr;
    if(use_direct_pin) {
        out = reinterpret_cast<DomainHmaxPacked *>(g_top_bounds_pin);
    } else {
        if(!top_bounds_ensure_payload(bytes)) {return false;}
        out = reinterpret_cast<DomainHmaxPacked *>(g_top_bounds_dev);
    }
    const int *nodes_dev = nodes;
    if(dev_nodes_ready) {
        nodes_dev = g_hmax_domain_list_dev_active;
    } else if(!gizmo_gpu_memory_is_host_coherent()) {
        if(!top_bounds_ensure_changed((size_t)count)) {return false;}
        if(!gizmo_gpu_copy_to_device_staged(g_top_bounds_changed_dev, nodes, (size_t)count * sizeof(int))) {return false;}
        nodes_dev = g_top_bounds_changed_dev;
    }
    const Kokkos::DefaultExecutionSpace exec;
    try {
        Kokkos::parallel_for("hmax_pack_top", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int i) {
            const int node = nodes_dev[i], k = node - base;
            DomainHmaxPacked rec{};
            rec.node = node;
            rec.reach_map_stale = 0;   /* assigned from the host reach map before exchange */
            rec.hmax = tree.hmax[k];
            rec.divVmax = tree.divVmax[k];
            for(int t = 0; t < 6; ++t) {rec.hmax_per_type[t] = tree.hmax_per_type[(size_t)k * 6 + t];}
            out[i] = rec;
        });
        if(use_direct_pin) {
            exec.fence("hmax_pack_top");
            const bool ok = !gizmo_gpu_check_last_error("hmax_pack_top", count);
            if(ok) {memcpy(host, g_top_bounds_pin, bytes);}
            top_bounds_trim_oversize_unfenced();
            return ok;
        }
        const bool copied = gizmo_gpu_copy_from_device_staged(host, out, bytes);
        return copied && !gizmo_gpu_check_last_error("hmax_pack_top", count);
    } catch(...) {
        try {exec.fence("hmax_pack_top_recover"); if(use_direct_pin) {top_bounds_trim_oversize_unfenced();}} catch(...) {}
        return false;
    }
}

KOKKOS_INLINE_FUNCTION static void hmax_raise_remote_record(const DomainHmaxPacked &record,
    const gpu_gravity_tree_soa_t &tree, int base, int ntop, int stamp, int *cursor, int *changed,
    int cap, int *overflow)
{
    if(record.node < base || record.node - base >= ntop) {return;}
    int k = record.node - base;
    if(tree.bitflags[k] & (1u << BITFLAG_DEPENDS_ON_LOCAL_ELEMENT)) {
        const int father = tree.father[k];
        if(father < base) {return;}
        k = father - base;
    }
    for(; k >= 0 && k < ntop;) {
        int grew = gpu_atomic_raise_mygravfloat(&tree.hmax[k], record.hmax);
        grew |= gpu_atomic_raise_mygravfloat(&tree.divVmax[k], record.divVmax);
        for(int t = 0; t < 6; ++t) {
            grew |= gpu_atomic_raise_myfloat(&tree.hmax_per_type[(size_t)k * 6 + t], record.hmax_per_type[t]);
        }
        if(!grew) {break;}
        if(cursor && Kokkos::atomic_exchange(&tree.flag[k], stamp) != stamp) {
            const int slot = Kokkos::atomic_fetch_add(cursor, 1);
            if(slot < cap) {changed[slot] = base + k;}
            else if(overflow) {Kokkos::atomic_store(overflow, 1);}
        }
        const int father = tree.father[k];
        if(father < base) {break;}
        k = father - base;
    }
}

enum class RemoteHmaxApply { Stock, Applied, Failed };

static RemoteHmaxApply hmax_try_remote_receipt(const DomainHmaxPacked *host, int count,
    const gpu_gravity_tree_soa_t &tree, int base, int ntop, integertime ti, bool no_host_tree)
{
    if(count > kRemoteTreeReceiptMaxLimit || !gpu_gravity_tree_mirror_canonical() || ntop <= 0 ||
       ntop > Numnodestree || Numnodestree > gpu_gravity_tree_capacity() || !tree.flag || !tree.father ||
       !tree.node_ti || !tree.ti_lastkicked || !tree.len || !tree.s || !tree.node_vs || !tree.bitflags ||
       !tree.vmax || !tree.hmax || !tree.divVmax || !tree.hmax_per_type || tree.hmax_per_type_cap < ntop) {
        return RemoteHmaxApply::Stock;
    }
    constexpr int depth_budget = 48;
    static_assert(BITS_PER_DIMENSION + 2 <= depth_budget,
                  "top-tree depth (BITS_PER_DIMENSION + 1) must fit within remote hmax depth_budget");
    const bool can_async_receipt = !grav_host_tree_is_active()
        && !gizmo_gpu_default_space_is_host() && !gizmo_gpu_memory_is_host_coherent();
    // Claim and raise lists are distinct subsets of the validated union of these paths.
    const int cap = std::min(ntop, count * depth_budget);
    constexpr size_t status_ints = sizeof(RemoteHmaxReceipt) / sizeof(int);
    const size_t scratch_ints = status_ints + 2 * (size_t)cap;
    const size_t bytes = (size_t)count * sizeof(DomainHmaxPacked);
    const bool certified = gpu_gravity_tree_nodes_current_at(ti);
    const Kokkos::DefaultExecutionSpace exec;
    using Raw = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    using Dev = GIZMO_KOKKOS_DEVICE_SPACE;
    using Pin = GIZMO_KOKKOS_PINNED_HOST_SPACE;
    bool canonical_apply_started = false;
    try {
        DriftKickTableView tables{};
        if(!remote_tree_input_ready(count) || !top_bounds_ensure_payload(bytes) ||
           !top_bounds_ensure_changed(scratch_ints) || !gpu_force_kick_prepare_sparse_drift(tables, certified)) {
            return RemoteHmaxApply::Stock;
        }
        if(!remote_hmax_receipt_pin) {
            remote_hmax_receipt_pin = static_cast<RemoteHmaxReceipt *>(
                gizmo_gpu_alloc_pinned_host(sizeof(RemoteHmaxReceipt), "remote_hmax_receipt"));
            if(!remote_hmax_receipt_pin) {return RemoteHmaxApply::Stock;}
        }
        auto *status = reinterpret_cast<RemoteHmaxReceipt *>(g_top_bounds_changed_dev);
        int *claimed = g_top_bounds_changed_dev + status_ints;
        int *raised = claimed + cap;
        auto *records = reinterpret_cast<const DomainHmaxPacked *>(g_top_bounds_dev);
        const int claim = ++GlobFlag, stamp = ++GlobFlag;
        const bool fused_remote = count <= kRemoteTreeFusedLimit && !gizmo_gpu_default_space_is_host();
        if(fused_remote) {
            GIZMO_GPU_ENSURE_ALL_FRESH();
            int modeb_inline_num_nodes = 0;
            ModeBHostNode *const modeb_inline_nodes =
                gpu_force_modeb_inline_nodes_if_ready(tree, base, modeb_inline_num_nodes);
            const int modeb_sync_stamp = modeb_inline_nodes ? ++GlobFlag : 0;
            constexpr bool hmax_rem_pin_ok =
                Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, Pin>::accessible;
            const bool direct_pin = hmax_rem_pin_ok && !gizmo_gpu_memory_is_host_coherent();
            memcpy(remote_tree_input_pin, host, bytes);
            const DomainHmaxPacked *rec_in = nullptr;
            if(direct_pin) {
                remote_tree_input_in_flight = true;
                rec_in = reinterpret_cast<const DomainHmaxPacked *>(remote_tree_input_pin);
            } else {
                remote_tree_upload(exec, g_top_bounds_dev, bytes);
                rec_in = records;
            }
            RemoteHmaxReceipt *const receipt_pin = remote_hmax_receipt_pin;
            const double max_radius = All.MaxKernelRadius;
            const int team_sz = gizmo_gpu_default_space_is_host() ? 1 : kFusedReceiptTeamSize;
            canonical_apply_started = true;
            Kokkos::parallel_for("gpu_hmax_remote_fused", FusedReceiptTeamPolicy(exec, 1, team_sz),
                KOKKOS_LAMBDA(const FusedReceiptTeamPolicy::member_type &team) {
                    const int tid = team.team_rank();
                    if(tid == 0) {*status = {};}
                    Kokkos::memory_fence();
                    team.team_barrier();

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, count), [&](int i) {
                        gpu_hmax_remote_claim_one(i, rec_in, tree, claimed, cap, depth_budget,
                                                  base, ntop, claim, ti, certified, &status->drift);
                    });
                    Kokkos::memory_fence();
                    team.team_barrier();

                    int go = 0, n_cl = 0;
                    if(tid == 0) {
                        const int inv = Kokkos::atomic_load(&status->drift.invalid);
                        const int ovf = Kokkos::atomic_load(&status->drift.overflow);
                        const int val = Kokkos::atomic_load(&status->drift.validated);
                        n_cl = Kokkos::atomic_load(&status->drift.count);
                        go = (!inv && !ovf && val == count) ? 1 : 0;
                        if(!go) {hmax_publish_remote_receipt_atomic(status, receipt_pin, direct_pin);}
                    }
                    team.team_broadcast(go, 0);
                    team.team_broadcast(n_cl, 0);
                    if(!go) {return;}

                    if(!certified && n_cl > 0) {
                        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_cl), [&](int i) {
                            gpu_hmax_claimed_drift_one(i, claimed, tree, base, ti, tables, max_radius, &status->drift);
                        });
                        Kokkos::memory_fence();
                        team.team_barrier();

                        if(tid == 0) {
                            const int df = Kokkos::atomic_load(&status->drift.drift_failed);
                            const int dr = Kokkos::atomic_load(&status->drift.drifted);
                            go = (!df && dr == n_cl) ? 1 : 0;
                            if(!go) {hmax_publish_remote_receipt_atomic(status, receipt_pin, direct_pin);}
                        }
                        team.team_broadcast(go, 0);
                        if(!go) {return;}
                    }

                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, count), [&](int i) {
                        hmax_raise_remote_record(rec_in[i], tree, base, ntop, stamp,
                                                 &status->raised, raised, cap, &status->raised_overflow);
                    });
                    Kokkos::memory_fence();
                    team.team_barrier();

                    if(modeb_inline_nodes) {
                        int rovf_d = 0, n_r_d = 0;
                        if(tid == 0) {
                            rovf_d = Kokkos::atomic_load(&status->raised_overflow);
                            const int rc = Kokkos::atomic_load(&status->raised);
                            n_r_d = (!rovf_d && rc > 0) ? ((rc < cap) ? rc : cap) : 0;
                        }
                        team.team_broadcast(rovf_d, 0);
                        team.team_broadcast(n_r_d, 0);
                        if(!rovf_d) {
                            if(!certified && n_cl > 0) {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_cl), [&](int k) {
                                    const int off = claimed[k] - base;
                                    if(off >= 0 && off < modeb_inline_num_nodes &&
                                       Kokkos::atomic_exchange(&tree.flag[off], modeb_sync_stamp) != modeb_sync_stamp) {
                                        gpu_force_modeb_pack_mirror_node(modeb_inline_nodes[off], tree, off);
                                    }
                                });
                                Kokkos::memory_fence();
                                team.team_barrier();
                            }
                            if(n_r_d > 0) {
                                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_r_d), [&](int k) {
                                    const int off = raised[k] - base;
                                    if(off >= 0 && off < modeb_inline_num_nodes &&
                                       Kokkos::atomic_exchange(&tree.flag[off], modeb_sync_stamp) != modeb_sync_stamp) {
                                        gpu_force_modeb_pack_mirror_node(modeb_inline_nodes[off], tree, off);
                                    }
                                });
                                Kokkos::memory_fence();
                                team.team_barrier();
                            }
                        }
                    }

                    if(tid == 0) {
                        hmax_publish_remote_receipt_atomic(status, receipt_pin, direct_pin);
                    }
                });
            if(gpu_force_kick_peek_launch_error("gpu_hmax_remote_fused", count)) {
                throw std::runtime_error("remote fused hmax launch failed");
            }
            if(!direct_pin) {
                Kokkos::deep_copy(exec, Kokkos::View<char*, Pin, Raw>(
                                      reinterpret_cast<char *>(remote_hmax_receipt_pin), sizeof(RemoteHmaxReceipt)),
                                  Kokkos::View<const char*, Dev, Raw>(
                                      reinterpret_cast<const char *>(status), sizeof(RemoteHmaxReceipt)));
            }
            const bool async_modeb_ok = (mode_b_host_tree_view_if_ready() == nullptr) || (modeb_inline_nodes != nullptr);
            if(can_async_receipt && async_modeb_ok) {
                remote_tree_input_in_flight = true;
                bool armed_async = false;
                const bool arm_ok = top_bounds_arm_async_ex(exec, "gpu_hmax_remote_fused", count,
                                                            /*trim_oversize=*/true, /*check_remote_receipt=*/true,
                                                            ti, &armed_async);
                if(armed_async) {
                    g_top_bounds_async_modeb_dirty = (modeb_inline_nodes != nullptr);
                    return RemoteHmaxApply::Applied;
                }
                remote_tree_input_in_flight = false;
                if(!arm_ok) {return RemoteHmaxApply::Failed;}
                const auto &done = *remote_hmax_receipt_pin;
                if(done.drift.invalid || done.drift.overflow || done.drift.validated != count) {
                    if(done.drift.drifted == 0 && !done.drift.drift_failed) {return RemoteHmaxApply::Stock;}
                    return RemoteHmaxApply::Failed;
                }
                if(done.drift.drift_failed || done.drift.drifted != done.drift.count || done.raised_overflow) {
                    return RemoteHmaxApply::Failed;
                }
                return RemoteHmaxApply::Applied;
            }
            exec.fence("gpu_hmax_remote_fused");
            remote_tree_input_in_flight = false;
            if(gizmo_gpu_check_last_error("gpu_hmax_remote_fused", count)) {return RemoteHmaxApply::Failed;}
            const auto &done = *remote_hmax_receipt_pin;
            if(done.drift.invalid || done.drift.overflow || done.drift.validated != count) {
                if(done.drift.drifted == 0 && !done.drift.drift_failed) {
                    return RemoteHmaxApply::Stock;
                }
                return RemoteHmaxApply::Failed;
            }
            if(done.drift.drift_failed || done.drift.drifted != done.drift.count || done.raised_overflow) {
                return RemoteHmaxApply::Failed;
            }
            if(modeb_inline_nodes) {
                if(done.drift.count || done.raised) {
                    mode_b_host_tree_note_bound_change();
                    if(grav_host_tree_is_active()) {grav_host_tree_invalidate();}
                }
            } else {
                if(done.drift.count) {mode_b_host_tree_sync_nodes_from_device(claimed, done.drift.count, nullptr);}
                if(done.raised) {mode_b_host_tree_sync_nodes_from_device(raised, done.raised, nullptr);}
            }
#ifdef OTH_W50C_REMOTE_TRACE
            if(ThisTask == 0) {
                printf("[REMOTE_HMAX_RECEIPT] records=%d drifted=%d raised=%d\n",
                       count, done.drift.drifted, done.raised);
            }
#endif
            return RemoteHmaxApply::Applied;
        }
        memcpy(remote_tree_input_pin, host, bytes);
        remote_tree_upload(exec, g_top_bounds_dev, bytes);
        Kokkos::deep_copy(exec, Kokkos::View<int*, Dev, Raw>(g_top_bounds_changed_dev, status_ints), 0);
        if(gpu_hmax_enqueue_remote_claim_drift(exec, tree, records, count, claimed, cap, depth_budget,
               base, ntop, claim, ti, certified, tables, All.MaxKernelRadius, &status->drift,
               canonical_apply_started)) {throw std::runtime_error("remote hmax claim or drift launch failed");}

        canonical_apply_started = true;
        Kokkos::parallel_for("gpu_hmax_remote_raise", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int i) {
            const auto &drift = status->drift;
            if(drift.invalid || drift.overflow || drift.validated != count ||
               drift.drift_failed || drift.drifted != drift.count) {return;}
            hmax_raise_remote_record(records[i], tree, base, ntop, stamp, &status->raised,
                                     raised, cap, &status->raised_overflow);
        });
        if(gpu_force_kick_peek_launch_error("gpu_hmax_remote_raise", count)) {
            throw std::runtime_error("remote hmax raise launch failed");
        }
        Kokkos::deep_copy(exec, Kokkos::View<char*, Pin, Raw>(
                              reinterpret_cast<char *>(remote_hmax_receipt_pin), sizeof(RemoteHmaxReceipt)),
                          Kokkos::View<const char*, Dev, Raw>(
                              reinterpret_cast<const char *>(status), sizeof(RemoteHmaxReceipt)));
        if(can_async_receipt && no_host_tree) {
            remote_tree_input_in_flight = true;
            bool armed_async = false;
            const bool arm_ok = top_bounds_arm_async_ex(exec, "gpu_hmax_remote_receipt", count,
                                                        /*trim_oversize=*/true, /*check_remote_receipt=*/true,
                                                        ti, &armed_async);
            if(armed_async) {return RemoteHmaxApply::Applied;}
            remote_tree_input_in_flight = false;
            if(!arm_ok) {return RemoteHmaxApply::Failed;}
            const auto &done = *remote_hmax_receipt_pin;
            if(done.drift.invalid || done.drift.overflow || done.drift.validated != count) {
                if(done.drift.drifted == 0 && !done.drift.drift_failed) {return RemoteHmaxApply::Stock;}
                return RemoteHmaxApply::Failed;
            }
            if(done.drift.drift_failed || done.drift.drifted != done.drift.count || done.raised_overflow) {
                return RemoteHmaxApply::Failed;
            }
            return RemoteHmaxApply::Applied;
        }
        exec.fence("gpu_hmax_remote_receipt");
        remote_tree_input_in_flight = false;
        if(gizmo_gpu_check_last_error("gpu_hmax_remote_receipt", count)) {return RemoteHmaxApply::Failed;}
        const auto &done = *remote_hmax_receipt_pin;
        if(done.drift.invalid || done.drift.overflow || done.drift.validated != count) {
            if(done.drift.drifted == 0 && !done.drift.drift_failed) {
                return RemoteHmaxApply::Stock;
            }
            return RemoteHmaxApply::Failed;
        }
        if(done.drift.drift_failed || done.drift.drifted != done.drift.count || done.raised_overflow) {
            return RemoteHmaxApply::Failed;
        }
        if(done.drift.count) {mode_b_host_tree_sync_nodes_from_device(claimed, done.drift.count, nullptr);}
        if(done.raised) {mode_b_host_tree_sync_nodes_from_device(raised, done.raised, nullptr);}
#ifdef OTH_W50C_REMOTE_TRACE
        if(ThisTask == 0) {
            printf("[REMOTE_HMAX_RECEIPT] records=%d drifted=%d raised=%d\n",
                   count, done.drift.drifted, done.raised);
        }
#endif
        return RemoteHmaxApply::Applied;
    } catch(...) {
        try {
            exec.fence("gpu_hmax_remote_receipt_recover");
            remote_tree_input_in_flight = false;
        } catch(...) {
            gizmo_request_controlled_stop(929713, "remote hmax input stream could not drain",
                                          __FILE__, __LINE__, __FUNCTION__);
            return RemoteHmaxApply::Failed;
        }
        return canonical_apply_started ? RemoteHmaxApply::Failed : RemoteHmaxApply::Stock;
    }
}

static bool hmax_apply_top_bounds_stock_from_host(const DomainHmaxPacked *host, int count, integertime ti,
                                                  bool no_host_tree, bool allow_async)
{
    const auto *soa = gpu_gravity_tree_soa();
    if(count <= 0 || !host || !soa || remote_tree_input_in_flight) {return false;}
    const auto tree = *soa;
    const int base = All.TreeNodeIndexBase, ntop = NTopnodes;
    const size_t bytes = (size_t)count * sizeof(DomainHmaxPacked);
    using DevSp = GIZMO_KOKKOS_DEVICE_SPACE;
    using PinSp = GIZMO_KOKKOS_PINNED_HOST_SPACE;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    if(!top_bounds_ensure_payload(bytes) || !top_bounds_ensure_changed((size_t)ntop + 1u)) {return false;}
    auto *records = reinterpret_cast<const DomainHmaxPacked *>(g_top_bounds_dev);
    int *cursor = g_top_bounds_changed_dev;
    int *changed = cursor + 1;
    if(!gizmo_gpu_copy_to_device_staged(g_top_bounds_dev, host, bytes)) {return false;}
    const Kokkos::DefaultExecutionSpace exec;
    try {
        if(!gpu_gravity_tree_nodes_current_at(ti)) {
            Kokkos::deep_copy(exec, Kokkos::View<int, DevSp, Unm>(cursor), 0);
            const int claim = ++GlobFlag;
            Kokkos::parallel_for("hmax_claim_top", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int i) {
                int node = records[i].node;
                if(node < base || node - base >= ntop) {return;}
                if(tree.bitflags[node - base] & (1u << BITFLAG_DEPENDS_ON_LOCAL_ELEMENT)) {node = tree.father[node - base];}
                for(; node >= base && node - base < ntop; node = tree.father[node - base]) {
                    const int k = node - base;
                    if(tree.node_ti[k] == ti || Kokkos::atomic_exchange(&tree.flag[k], claim) == claim) {break;}
                    changed[Kokkos::atomic_fetch_add(cursor, 1)] = node;
                }
            });
            Kokkos::deep_copy(exec,
                Kokkos::View<int, PinSp, Unm>(g_top_bounds_cursor_pin),
                Kokkos::View<const int, DevSp, Unm>(cursor));
            exec.fence("hmax_claim_top");
            if(gizmo_gpu_check_last_error("hmax_claim_top", count)) {return false;}
            const int drifted = *g_top_bounds_cursor_pin;
            if(drifted) {
                if(gpu_device_node_list_bring_current(changed, drifted, base, gpu_gravity_tree_capacity(), ti)) {return false;}
                mode_b_host_tree_sync_nodes_from_device(changed, drifted, nullptr);
            }
        }
        if(no_host_tree && !gizmo_gpu_default_space_is_host() && !gizmo_gpu_memory_is_host_coherent()) {
            Kokkos::parallel_for("hmax_raise_top_async", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int i) {
                hmax_raise_remote_record(records[i], tree, base, ntop, 0, nullptr, nullptr, 0, nullptr);
            });
            if(allow_async) {
                return top_bounds_arm_async(exec, "hmax_raise_top_async", count, false);
            }
            exec.fence("hmax_raise_top_stock_sync");
            if(gizmo_gpu_check_last_error("hmax_raise_top_stock_sync", count)) {return false;}
            mode_b_host_tree_note_bound_change();
            return true;
        }
        Kokkos::deep_copy(exec, Kokkos::View<int, DevSp, Unm>(cursor), 0);
        const int stamp = ++GlobFlag;
        Kokkos::parallel_for("hmax_raise_top", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int i) {
            hmax_raise_remote_record(records[i], tree, base, ntop, stamp, cursor, changed, ntop, nullptr);
        });
        Kokkos::deep_copy(exec,
            Kokkos::View<int, PinSp, Unm>(g_top_bounds_cursor_pin),
            Kokkos::View<const int, DevSp, Unm>(cursor));
        exec.fence("hmax_raise_top");
        if(gizmo_gpu_check_last_error("hmax_raise_top", count)) {return false;}
        if(*g_top_bounds_cursor_pin) {mode_b_host_tree_sync_nodes_from_device(changed, *g_top_bounds_cursor_pin, nullptr);}
        return true;
    } catch(...) {
        try {exec.fence("hmax_apply_top_recover");} catch(...) {}
        return false;
    }
}

bool gpu_hmax_apply_top_bounds(const DomainHmaxPacked *host, int count)
{
    if(count == 0) {return true;}
    gpu_top_bounds_drain_async();
    struct HmaxUseGuard {
        int &flag;
        explicit HmaxUseGuard(int &f) : flag(f) { flag = 1; }
        ~HmaxUseGuard() { flag = 0; }
    } use_guard(g_hmax_dev_in_use);
    const auto *soa = gpu_gravity_tree_soa();
    if(count < 0 || !host || !soa || remote_tree_input_in_flight) {return false;}
    const auto tree = *soa;
    const int base = All.TreeNodeIndexBase, ntop = NTopnodes;
    const integertime ti = All.Ti_Current;
    const bool no_host_tree = (mode_b_host_tree_view_if_ready() == nullptr)
                           && (grav_host_tree_view_if_ready() == nullptr);
    int hmax_mb_num = 0;
    ModeBHostNode *hmax_mb_nodes = (!grav_host_tree_is_active())
        ? gpu_force_modeb_inline_nodes_if_ready(tree, base, hmax_mb_num) : nullptr;
    const bool async_host_tree_ok = !grav_host_tree_is_active()
        && ((mode_b_host_tree_view_if_ready() == nullptr) || (hmax_mb_nodes != nullptr));
    const size_t bytes = (size_t)count * sizeof(DomainHmaxPacked);
    using DevSp = GIZMO_KOKKOS_DEVICE_SPACE;
    using PinSp = GIZMO_KOKKOS_PINNED_HOST_SPACE;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    constexpr bool top_pin_dev_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, PinSp>::accessible;
    /* Certified zero-fence async fast path: when all nodes are already current at ti and either
     * no host tree is materialized or ModeB is pinned inline (!grav_host_tree_is_active()), stage
     * records into persistent pinned/device scratch, raise on GPU, and (when ModeB is inline)
     * enqueue stream-ordered async pack over changed[] with no fence (P0-2/P0-4). */
    if(gpu_gravity_tree_mirror_canonical() && gpu_gravity_tree_nodes_current_at(ti)
       && !gizmo_gpu_default_space_is_host() && !gizmo_gpu_memory_is_host_coherent()
       && async_host_tree_ok && ntop > 0 && ntop <= Numnodestree && Numnodestree <= gpu_gravity_tree_capacity()
       && tree.father && tree.bitflags && tree.hmax && tree.divVmax && tree.hmax_per_type
       && tree.hmax_per_type_cap >= ntop && top_pin_dev_ok && top_bounds_ensure_pin(bytes)
       && (!hmax_mb_nodes || top_bounds_ensure_changed((size_t)ntop + 1u))) {
        const Kokkos::DefaultExecutionSpace exec;
        try {
            memcpy(g_top_bounds_pin, host, bytes);
            const DomainHmaxPacked *records = reinterpret_cast<const DomainHmaxPacked *>(g_top_bounds_pin);
            if(bytes > 65536u && top_bounds_ensure_payload(bytes)) {
                Kokkos::deep_copy(exec,
                    Kokkos::View<char *, DevSp, Unm>(g_top_bounds_dev, bytes),
                    Kokkos::View<const char *, PinSp, Unm>(g_top_bounds_pin, bytes));
                records = reinterpret_cast<const DomainHmaxPacked *>(g_top_bounds_dev);
            }
            if(!hmax_mb_nodes) {
                Kokkos::parallel_for("hmax_raise_top_async", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int i) {
                    hmax_raise_remote_record(records[i], tree, base, ntop, 0, nullptr, nullptr, 0, nullptr);
                });
                return top_bounds_arm_async(exec, "hmax_raise_top_async", count, true);
            }
            int *cursor = g_top_bounds_changed_dev;
            int *changed = cursor + 1;
            const int stamp = ++GlobFlag;
            Kokkos::deep_copy(exec, Kokkos::View<int, DevSp, Unm>(cursor), 0);
            Kokkos::parallel_for("hmax_raise_top_async_mb", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int i) {
                hmax_raise_remote_record(records[i], tree, base, ntop, stamp, cursor, changed, ntop, nullptr);
            });
            if(gpu_mode_b_host_tree_sync_nodes_device_async(hmax_mb_nodes, changed, cursor, ntop, nullptr,
                                                            base, hmax_mb_num) == 0) {
                bool armed_async = false;
                const bool arm_ok = top_bounds_arm_async_ex(exec, "hmax_raise_top_async_mb", count, true, false, 0, &armed_async);
                if(armed_async) {g_top_bounds_async_modeb_dirty = true;}
                return arm_ok;
            }
            exec.fence("hmax_raise_top_async_mb_fb");
            if(!gizmo_gpu_check_last_error("hmax_raise_top_async_mb", count)) {
                mode_b_host_tree_invalidate();
                top_bounds_trim_oversize_unfenced();
                return true;
            }
            top_bounds_trim_oversize_unfenced();
            return false;
        } catch(...) {
            try {exec.fence("hmax_raise_top_async_recover"); top_bounds_trim_oversize_unfenced();} catch(...) {}
            return false;
        }
    }
    const auto receipt = hmax_try_remote_receipt(host, count, tree, base, ntop, ti, no_host_tree);
    if(receipt == RemoteHmaxApply::Applied) {return true;}
    if(receipt == RemoteHmaxApply::Failed) {
        mode_b_host_tree_invalidate();
        return false;
    }
    return hmax_apply_top_bounds_stock_from_host(host, count, ti, no_host_tree, /*allow_async=*/true);
}

bool gpu_motion_pack_top_bounds(NodeMotionBound *host, int count)
{
    g_hmax_dev_packed_ready = false;
    if(count <= 0) {return true;}
    gpu_top_bounds_drain_async();
    struct HmaxUseGuard {
        int &flag;
        explicit HmaxUseGuard(int &f) : flag(f) { flag = 1; }
        ~HmaxUseGuard() { flag = 0; }
    } use_guard(g_hmax_dev_in_use);
    const auto tree = *gpu_gravity_tree_soa();
    const int base = All.TreeNodeIndexBase;
    const size_t bytes = (size_t)count * sizeof(NodeMotionBound);
    constexpr bool top_pin_dev_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
    const bool use_direct_pin = top_pin_dev_ok && !gizmo_gpu_memory_is_host_coherent()
        && top_bounds_ensure_pin(bytes);
    NodeMotionBound *records = nullptr;
    if(use_direct_pin) {
        memcpy(g_top_bounds_pin, host, bytes);
        records = reinterpret_cast<NodeMotionBound *>(g_top_bounds_pin);
    } else {
        if(!top_bounds_ensure_payload(bytes)) {return false;}
        records = reinterpret_cast<NodeMotionBound *>(g_top_bounds_dev);
        if(!gizmo_gpu_copy_to_device_staged(records, host, bytes)) {return false;}
    }
    const Kokkos::DefaultExecutionSpace exec;
    try {
        Kokkos::parallel_for("motion_pack_top", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int i) {
            NodeMotionBound r = records[i];
            const int k = r.node - base;
            r.vmax = tree.vmax[k];
            if(r.placed) {
                r.hmax = tree.hmax[k];
                for(int t = 0; t < 6; ++t) {r.hmax_per_type[t] = tree.hmax_per_type[(size_t)k * 6 + t];}
            }
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
            r.divVmax = tree.divVmax[k];
#endif
            records[i] = r;
        });
        if(use_direct_pin) {
            exec.fence("motion_pack_top");
            const bool ok = !gizmo_gpu_check_last_error("motion_pack_top", count);
            if(ok) {memcpy(host, g_top_bounds_pin, bytes);}
            top_bounds_trim_oversize_unfenced();
            return ok;
        }
        const bool copied = gizmo_gpu_copy_from_device_staged(host, records, bytes);
        return copied && !gizmo_gpu_check_last_error("motion_pack_top", count);
    } catch(...) {
        try {exec.fence("motion_pack_top_recover"); if(use_direct_pin) {top_bounds_trim_oversize_unfenced();}} catch(...) {}
        return false;
    }
}

bool gpu_motion_apply_top_bounds(const NodeMotionBound *host, int count)
{
    g_hmax_dev_packed_ready = false;
    if(count <= 0) {return true;}
    gpu_top_bounds_drain_async();
    struct HmaxUseGuard {
        int &flag;
        explicit HmaxUseGuard(int &f) : flag(f) { flag = 1; }
        ~HmaxUseGuard() { flag = 0; }
    } use_guard(g_hmax_dev_in_use);
    const auto tree = *gpu_gravity_tree_soa();
    const int base = All.TreeNodeIndexBase, ntop = NTopnodes;
    const size_t bytes = (size_t)count * sizeof(NodeMotionBound);
    using DevSp = GIZMO_KOKKOS_DEVICE_SPACE;
    using PinSp = GIZMO_KOKKOS_PINNED_HOST_SPACE;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    constexpr bool top_pin_dev_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, PinSp>::accessible;
    int mot_mb_num = 0;
    ModeBHostNode *mot_mb_nodes = (!grav_host_tree_is_active())
        ? gpu_force_modeb_inline_nodes_if_ready(tree, base, mot_mb_num) : nullptr;
    const bool async_host_tree_ok = !grav_host_tree_is_active()
        && ((mode_b_host_tree_view_if_ready() == nullptr) || (mot_mb_nodes != nullptr));
    const Kokkos::DefaultExecutionSpace exec;
    if(async_host_tree_ok && gpu_gravity_tree_mirror_canonical() && !gizmo_gpu_default_space_is_host() && !gizmo_gpu_memory_is_host_coherent()
       && top_pin_dev_ok && top_bounds_ensure_pin(bytes)
       && (!mot_mb_nodes || top_bounds_ensure_changed((size_t)ntop + 1u))) {
        try {
            memcpy(g_top_bounds_pin, host, bytes);
            const NodeMotionBound *records = reinterpret_cast<const NodeMotionBound *>(g_top_bounds_pin);
            if(bytes > 65536u && top_bounds_ensure_payload(bytes)) {
                Kokkos::deep_copy(exec,
                    Kokkos::View<char *, DevSp, Unm>(g_top_bounds_dev, bytes),
                    Kokkos::View<const char *, PinSp, Unm>(g_top_bounds_pin, bytes));
                records = reinterpret_cast<const NodeMotionBound *>(g_top_bounds_dev);
            }
            if(!mot_mb_nodes) {
                Kokkos::parallel_for("motion_raise_top_async", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int i) {
                    const NodeMotionBound r = records[i];
                    int k = r.node - base;
                    if(k < 0 || k >= ntop) {return;}
                    (void)gpu_atomic_raise_myfloat(&tree.len[k], r.cover);
                    for(; k >= 0 && k < ntop; k = tree.father[k] - base) {
                        int grew = gpu_atomic_raise_mygravfloat(&tree.vmax[k], r.vmax);
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
                        grew |= gpu_atomic_raise_mygravfloat(&tree.divVmax[k], r.divVmax);
#endif
                        if(r.placed) {
                            grew |= gpu_atomic_raise_mygravfloat(&tree.hmax[k], r.hmax);
                            for(int t = 0; t < 6; ++t) {
                                grew |= gpu_atomic_raise_myfloat(&tree.hmax_per_type[(size_t)k * 6 + t], r.hmax_per_type[t]);
                            }
                        }
                        if(!grew) {break;}
                    }
                });
                return top_bounds_arm_async(exec, "motion_raise_top_async", count, true);
            }
            int *cursor = g_top_bounds_changed_dev;
            int *changed = cursor + 1;
            const int stamp = ++GlobFlag;
            Kokkos::deep_copy(exec, Kokkos::View<int, DevSp, Unm>(cursor), 0);
            Kokkos::parallel_for("motion_raise_top_async_mb", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int i) {
                const NodeMotionBound r = records[i];
                int k = r.node - base;
                if(k < 0 || k >= ntop) {return;}
                int grew_len = gpu_atomic_raise_myfloat(&tree.len[k], r.cover);
                for(; k >= 0 && k < ntop; k = tree.father[k] - base) {
                    int grew = gpu_atomic_raise_mygravfloat(&tree.vmax[k], r.vmax);
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
                    grew |= gpu_atomic_raise_mygravfloat(&tree.divVmax[k], r.divVmax);
#endif
                    if(r.placed) {
                        grew |= gpu_atomic_raise_mygravfloat(&tree.hmax[k], r.hmax);
                        for(int t = 0; t < 6; ++t) {
                            grew |= gpu_atomic_raise_myfloat(&tree.hmax_per_type[(size_t)k * 6 + t], r.hmax_per_type[t]);
                        }
                    }
                    if((grew || grew_len) && Kokkos::atomic_exchange(&tree.flag[k], stamp) != stamp) {
                        changed[Kokkos::atomic_fetch_add(cursor, 1)] = base + k;
                    }
                    if(!grew) {break;}
                    grew_len = 0;
                }
            });
            if(gpu_mode_b_host_tree_sync_nodes_device_async(mot_mb_nodes, changed, cursor, ntop, nullptr,
                                                            base, mot_mb_num) == 0) {
                bool armed_async = false;
                const bool arm_ok = top_bounds_arm_async_ex(exec, "motion_raise_top_async_mb", count, true, false, 0, &armed_async);
                if(armed_async) {g_top_bounds_async_modeb_dirty = true;}
                return arm_ok;
            }
            exec.fence("motion_raise_top_async_mb_fb");
            if(!gizmo_gpu_check_last_error("motion_raise_top_async_mb", count)) {
                mode_b_host_tree_invalidate();
                top_bounds_trim_oversize_unfenced();
                return true;
            }
            top_bounds_trim_oversize_unfenced();
            return false;
        } catch(...) {
            try {exec.fence("motion_apply_top_async_recover"); top_bounds_trim_oversize_unfenced();} catch(...) {}
            return false;
        }
    }
    if(!top_bounds_ensure_changed((size_t)ntop + 1u)) {return false;}
    const bool use_direct_pin = top_pin_dev_ok && !gizmo_gpu_memory_is_host_coherent()
        && top_bounds_ensure_pin(bytes);
    const NodeMotionBound *records = nullptr;
    if(use_direct_pin) {
        memcpy(g_top_bounds_pin, host, bytes);
        records = reinterpret_cast<const NodeMotionBound *>(g_top_bounds_pin);
    } else {
        if(!top_bounds_ensure_payload(bytes)) {return false;}
        records = reinterpret_cast<const NodeMotionBound *>(g_top_bounds_dev);
        if(!gizmo_gpu_copy_to_device_staged(g_top_bounds_dev, host, bytes)) {return false;}
    }
    int *cursor = g_top_bounds_changed_dev;
    int *changed = cursor + 1;
    const int stamp = ++GlobFlag;
    try {
        Kokkos::deep_copy(exec, Kokkos::View<int, DevSp, Unm>(cursor), 0);
        Kokkos::parallel_for("motion_raise_top", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int i) {
            const NodeMotionBound r = records[i];
            int k = r.node - base;
            if(k < 0 || k >= ntop) {return;}
            int grew_len = gpu_atomic_raise_myfloat(&tree.len[k], r.cover);
            for(; k >= 0 && k < ntop; k = tree.father[k] - base) {
                int grew = gpu_atomic_raise_mygravfloat(&tree.vmax[k], r.vmax);
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
                grew |= gpu_atomic_raise_mygravfloat(&tree.divVmax[k], r.divVmax);
#endif
                if(r.placed) {
                    grew |= gpu_atomic_raise_mygravfloat(&tree.hmax[k], r.hmax);
                    for(int t = 0; t < 6; ++t) {
                        grew |= gpu_atomic_raise_myfloat(&tree.hmax_per_type[(size_t)k * 6 + t], r.hmax_per_type[t]);
                    }
                }
                if((grew || grew_len) && Kokkos::atomic_exchange(&tree.flag[k], stamp) != stamp) {
                    changed[Kokkos::atomic_fetch_add(cursor, 1)] = base + k;
                }
                if(!grew) {break;}
                grew_len = 0;
            }
        });
        Kokkos::deep_copy(exec,
            Kokkos::View<int, PinSp, Unm>(g_top_bounds_cursor_pin),
            Kokkos::View<const int, DevSp, Unm>(cursor));
        exec.fence("motion_raise_top");
        if(gizmo_gpu_check_last_error("motion_raise_top", count)) {
            top_bounds_trim_oversize_unfenced();
            return false;
        }
        if(*g_top_bounds_cursor_pin) {mode_b_host_tree_sync_nodes_from_device(changed, *g_top_bounds_cursor_pin, nullptr);}
        top_bounds_trim_oversize_unfenced();
        return true;
    } catch(...) {
        try {exec.fence("motion_apply_top_recover"); top_bounds_trim_oversize_unfenced();} catch(...) {}
        return false;
    }
}

/* =========================================================================
 * gpu_refresh_hmax_per_type -- the per-type bands of a fresh tree (or a moment refresh) on the device.
 *
 * The host form (force_refresh_hmax_per_type_host) zeroes every local node's six bands, seeds each local element's
 * radius into its parent and takes the maximum bottom-up.  Here: zero, then each element raises its band up its chain
 * of local nodes while it grows -- an element that stops at a node finds a value at least its own there, and the lane
 * that put it there carries it on up -- which gives every node the same maximum over the elements below it (a
 * maximum is exact, whatever the order).  The radius is the shared one, force_hmax_per_type_radius.
 * 0 = done; 1 = not taken (the caller runs the host form; nothing has changed).
 * ========================================================================= */
extern "C" int gpu_refresh_hmax_per_type(int numnodestree)
{
    if(gizmo_gpu_default_space_is_host() || numnodestree <= 0) {return 1;}
    if(gpu_gravity_tree_host_aos_stale()) {return gpu_refresh_hmax_per_type_soa_device_only(numnodestree);}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    gpu_particles_arena_set_site("gpu_refresh_hmax_per_type");
    gpu_particles_arena_acquire(NumPart, P, CellP);
    struct particle_data *Pp = gpu_particles_arena_P();
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    const int *father_soa = (soa && soa->father && gpu_gravity_tree_capacity() >= numnodestree) ? soa->father : NULL;
    MyFloat *hpt_soa = (soa && soa->hmax_per_type && soa->hmax_per_type_cap >= numnodestree) ? soa->hmax_per_type : NULL;
    if(!Pp || !Father || !Extnodes_base || (!father_soa && !Nodes_base)) {return 1;}
    struct NODE    *No = Nodes;
    struct extNODE *Ex = Extnodes;
    struct extNODE *Ex_base = Extnodes_base;
    const int *Fa = Father;
    const int base = All.TreeNodeIndexBase, n_nodes = numnodestree;
    const int nseed = (NumPart < All.TreeParticleSlots) ? NumPart : All.TreeParticleSlots;
    const double max_kernel_radius = (double) All.MaxKernelRadius;
    Kokkos::parallel_for("gpu_hmax_per_type_zero", n_nodes, KOKKOS_LAMBDA(const int k) {
        for(int t = 0; t < 6; t++) {
            Ex_base[k].hmax_per_type[t] = 0;
            if(hpt_soa) {hpt_soa[(size_t)k * 6ULL + (size_t)t] = 0;}
        }
    });
    Kokkos::fence();
    Kokkos::parallel_for("gpu_hmax_per_type_raise", Kokkos::RangePolicy<Kokkos::Schedule<Kokkos::Dynamic>>(0, nseed, Kokkos::ChunkSize(1)),
                         KOKKOS_LAMBDA(const int i) {
        int no = Fa[i];
        if(no < 0 || !(Pp[i].Mass > 0)) {return;}   /* a slot the tree does not hold, or a massless one */
        volatile int t = (int) Pp[i].Type;          /* a gate read from a particle field (nvc++ constant propagation) */
        if(t < 0 || t >= 6) {return;}
        const MyFloat h = (MyFloat) force_hmax_per_type_radius(Pp[i], max_kernel_radius);
        while(no >= base && no < base + n_nodes) {
            if(!gpu_atomic_raise_myfloat(&Ex[no].hmax_per_type[t], h)) {break;}
            if(hpt_soa) {gpu_atomic_raise_myfloat(&hpt_soa[(size_t)(no - base) * 6ULL + (size_t)t], h);}
            no = father_soa ? father_soa[no - base] : No[no].u.d.father;
        }
    });
    Kokkos::fence();
    gizmo_gpu_check_last_error("gpu_hmax_per_type_raise", nseed);
    return 0;
}

extern "C" int gpu_refresh_hmax_per_type_soa_device_only(int numnodestree, int complete)
{
    if(gizmo_gpu_default_space_is_host() || numnodestree <= 0) {return 1;}
    try {GIZMO_GPU_ENSURE_ALL_FRESH();} catch(...) {return 1;}
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    if(!soa || !soa->father || !soa->hmax_per_type || !Father
       || gpu_gravity_tree_capacity() < numnodestree || soa->hmax_per_type_cap < numnodestree) {
        return 1;
    }
    const int n_nodes = numnodestree;
    const size_t elems = (size_t) n_nodes * 6ULL;
    const struct particle_data *Pp = P;
    if(NumPart > 0 && !gizmo_particle_storage_device_reads_in_place()) {
        gpu_particles_arena_set_site("gpu_refresh_hmax_per_type_soa");
        gpu_particles_arena_acquire(NumPart, P, CellP);
        Pp = gpu_particles_arena_P();
        if(!Pp || gizmo_controlled_stop_local_reason()) {return 1;}
    }
    const int *Fa = Father;
    const int *father_soa = soa->father;
    MyFloat *hpt_soa = soa->hmax_per_type;
    const int base = gizmo_host_all_ptr()->TreeNodeIndexBase;
    const int nseed = (NumPart < gizmo_host_all_ptr()->TreeParticleSlots) ? NumPart : gizmo_host_all_ptr()->TreeParticleSlots;
    const double max_kernel_radius = (double) gizmo_host_all_ptr()->MaxKernelRadius;
    try {
        Kokkos::DefaultExecutionSpace ex;
        Kokkos::parallel_for("gpu_hmax_per_type_soa_zero",
                             Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(ex, 0, elems),
                             KOKKOS_LAMBDA(const size_t q) {
            hpt_soa[q] = (MyFloat) 0;
        });
        Kokkos::parallel_for("gpu_hmax_per_type_soa_raise",
                             Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(ex, 0, nseed),
                             KOKKOS_LAMBDA(const int i) {
            int no = Fa[i];
            if(no < 0 || !(Pp[i].Mass > 0)) {return;}
            volatile int t = (int) Pp[i].Type;
            if(t < 0 || t >= 6) {return;}
            const MyFloat h = (MyFloat) force_hmax_per_type_radius(Pp[i], max_kernel_radius);
            while(no >= base && no < base + n_nodes) {
                const int k = no - base;
                if(!gpu_atomic_raise_myfloat(&hpt_soa[(size_t)k * 6ULL + (size_t)t], h)) {break;}
                no = father_soa[k];
            }
        });
        if(complete) {ex.fence("gpu_hmax_per_type_soa");}
    } catch(...) {
        try {Kokkos::fence();} catch(...) {}
        return 1;
    }
    if(gizmo_gpu_check_last_error("gpu_hmax_per_type_soa_raise", nseed) != 0) {return 1;}
    return 0;
}

extern "C" int gpu_refresh_hmax_per_type_soa(int numnodestree)
{
    if(!Extnodes_base) {return 1;}
    if(gpu_refresh_hmax_per_type_soa_device_only(numnodestree) != 0) {return 1;}
    /* Host AoS retired: the mirror's bands are the canonical ones and travel with the AoS when it is materialized. */
    if(gpu_gravity_tree_host_aos_stale()) {return 0;}
    struct gpu_gravity_tree_soa_t *soa = gpu_gravity_tree_soa();
    const int n_nodes = numnodestree;
    const size_t elems = (size_t) n_nodes * 6ULL;
    const size_t bytes = elems * sizeof(MyFloat);
    if(elems > g_hmax_per_type_host_cap || !g_hmax_per_type_host_buf) {
        MyFloat *nb = (MyFloat *) realloc(g_hmax_per_type_host_buf, bytes);
        if(!nb) {return 1;}
        g_hmax_per_type_host_buf = nb;
        g_hmax_per_type_host_cap = elems;
    }
    if(!gizmo_gpu_copy_from_device_staged(g_hmax_per_type_host_buf, soa->hmax_per_type, bytes)) {return 1;}
    const MyFloat *src = g_hmax_per_type_host_buf;
    struct extNODE *Ex_base = Extnodes_base;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, n_nodes))
#endif
    for(int k = 0; k < n_nodes; k++) {
        const size_t b = (size_t) k * 6ULL;
        for(int t = 0; t < 6; t++) {Ex_base[k].hmax_per_type[t] = src[b + (size_t) t];}
    }
    return 0;
}

int gpu_compute_all_force_softening(int mode)
{
    const int n = (mode == 1) ? NumPart : (int) ActiveParticleList.size();
    if(n <= 0) {return 1;}
    if(!gpu_domain_takes(n)) {return 0;}
    try {GIZMO_GPU_ENSURE_ALL_FRESH();} catch(...) {return 0;}

    struct particle_data *pp = P;
    if(mode == 1) {
        try {
            Kokkos::parallel_for("gpu_compute_all_force_softening_all",
                                 Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, n),
                                 KOKKOS_LAMBDA(const int i) {
                                     pp[i].ForceSoftening = compute_force_softening_kernel_radius_P(pp[i]);
                                 });
            Kokkos::DefaultExecutionSpace{}.fence("gpu_compute_all_force_softening_all");
        } catch(...) {
            try {Kokkos::fence();} catch(...) {}
            return 0;
        }
        if(gizmo_gpu_check_last_error("gpu_compute_all_force_softening_all", n) != 0) {return 0;}
        host_walk_shadow_update_device_indices(nullptr, n);
        return 1;
    }

    const size_t bytes = (size_t) n * sizeof(int);
    char *dev_buf = NULL;
    bool transient = false;
    if(bytes <= GIZMO_FORCE_UPDATE_RETAIN_CAP) {
        if(!g_finish_kick_dev_buf || g_finish_kick_dev_cap < bytes) {
            if(g_finish_kick_dev_buf) {
                Kokkos::fence();
                gizmo_gpu_free_device(g_finish_kick_dev_buf);
                g_finish_kick_dev_buf = NULL;
                g_finish_kick_dev_cap = 0;
            }
            if(!gizmo_device_has_room(bytes, 0.5)) {return 0;}
            g_finish_kick_dev_buf = (char *) gizmo_gpu_alloc_device(bytes, "gpu_force_softening_idx");
            if(!g_finish_kick_dev_buf) {return 0;}
            g_finish_kick_dev_cap = bytes;
        }
        dev_buf = g_finish_kick_dev_buf;
    } else {
        if(!gizmo_device_has_room(bytes, 0.5)) {return 0;}
        dev_buf = (char *) gizmo_gpu_alloc_device(bytes, "gpu_force_softening_idx");
        if(!dev_buf) {return 0;}
        transient = true;
    }

    auto cleanup = [&]() {
        if(transient && dev_buf) {
            try {Kokkos::fence();} catch(...) {}
            gizmo_gpu_free_device(dev_buf);
            dev_buf = NULL;
        }
    };

    int *d_idx = (int *) dev_buf;
    if(!gizmo_gpu_copy_to_device_staged(d_idx, ActiveParticleList.data(), bytes)) {
        cleanup();
        return 0;
    }
    try {
        Kokkos::parallel_for("gpu_compute_all_force_softening_active",
                             Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, n),
                             KOKKOS_LAMBDA(const int ii) {
                                 const int i = d_idx[ii];
                                 pp[i].ForceSoftening = compute_force_softening_kernel_radius_P(pp[i]);
                             });
        Kokkos::DefaultExecutionSpace{}.fence("gpu_compute_all_force_softening_active");
    } catch(...) {
        cleanup();
        return 0;
    }
    const bool ok = gizmo_gpu_check_last_error("gpu_compute_all_force_softening_active", n) == 0;
    if(ok) {host_walk_shadow_update_device_indices(d_idx, n);}
    cleanup();
    return ok;
}

/* Distributed non-periodic PM convolution owns its own device storage. */
#if defined(GIZMO_PM_ROCFFT) && defined(KOKKOS_ENABLE_HIP) && defined(PMGRID)
namespace {

using PmFftExec = Kokkos::DefaultExecutionSpace;
using PmFftRange = Kokkos::RangePolicy<PmFftExec>;
static constexpr int PM_ROCFFT_PIPE_RING = 8;

template<class Real>
struct PmFftComplex {
    Real re, im;
};

struct PmFftSlabOwner {
    int first, count;
};

enum PmFftPlan { pm_z_forward, pm_y_forward, pm_x_forward, pm_x_inverse, pm_y_inverse, pm_z_inverse,
                 pm_plan_count };
enum PmFftStage { pm_density_upload, pm_forward_send, pm_forward_recv,
                  pm_reverse_send, pm_reverse_recv, pm_potential_download,
                  pm_forward_local, pm_transposed_local, pm_inverse_local, pm_stage_count };

static inline ptrdiff_t pm_rocfft_active_nx(ptrdiff_t nx, ptrdiff_t x_first, int grid, bool half_grid)
{
    if(!half_grid || nx <= 0) {return nx;}
    const ptrdiff_t half = grid / 2;
    if(x_first >= half) {return 0;}
    return std::min<ptrdiff_t>(nx, half - x_first);
}

struct PmRocfftPool {
    int grid = 0, device = -1;
    ptrdiff_t nx = 0, nx_active = 0, x_first = 0, ny = 0, y_first = 0;
    size_t real_bytes = 0;
    bool direct = false, hybrid_direct = false, half_grid = false, uniform = false, ready = false, in_use = false, slab_resident = false;
    bool recv_pin_inflight = false;
    int x_elements = 0, x_active_elements = 0, y_elements = 0, y_active_elements = 0;  // Counts in MPI real scalars.
    int sparse_count = 0;
    size_t sparse_off_bytes = 0;
    std::vector<int> x_counts, x_displs, y_counts, y_displs;
    std::vector<int> exch_recv_peers, exch_send_peers, exch_done_idx;
    std::vector<MPI_Request> exch_recv_reqs, exch_send_reqs;
    PmFftSlabOwner *y_owners = nullptr;
    void *buf_a = nullptr, *buf_b = nullptr, *work = nullptr;
    void *send_pin = nullptr, *recv_pin = nullptr;
    void *d_sparse_off = nullptr, *d_sparse_val = nullptr, *d_send_multi = nullptr;
    void *d_halo_send = nullptr, *d_halo_recv = nullptr;
    void *h_sparse_pin = nullptr;
    size_t d_sparse_off_cap = 0, d_sparse_val_cap = 0, d_send_multi_cap = 0;
    size_t d_halo_send_cap = 0, d_halo_recv_cap = 0, h_sparse_pin_cap = 0;
    void *green[4] = {};
    uint64_t green_generation[4] = {};
    bool green_current[4] = {};
    rocfft_plan plans[pm_plan_count] = {};
    rocfft_execution_info info = nullptr;
    hipStream_t recv_stream = nullptr;
    hipEvent_t permute_done_event = nullptr, recv_done_event = nullptr;
    hipEvent_t send_ring_events[PM_ROCFFT_PIPE_RING] = {};
    hipEvent_t stage_start[pm_stage_count] = {}, stage_end[pm_stage_count] = {};
};

static constexpr size_t PM_ROCFFT_SPARSE_CAP_BYTES = 128ULL * 1024ULL * 1024ULL;

static PmRocfftPool pm_rocfft;
/* MPI-direct FFT transpose slabs live outside HIP's hipMallocAsync pool and are
 * never freed mid-run so Cray GTL intra-node IPC VA mappings never go stale. */
static char *pm_rocfft_mpi_buf_a = nullptr;
static char *pm_rocfft_mpi_buf_b = nullptr;
static size_t pm_rocfft_mpi_buf_a_cap = 0;
static size_t pm_rocfft_mpi_buf_b_cap = 0;
static bool pm_rocfft_initialized = false;
enum class PmRocfftCacheMode { unchecked, local, memory };
static PmRocfftCacheMode pm_rocfft_cache_mode = PmRocfftCacheMode::unchecked;
// Grid zero denotes an unseeded cache. Pool trims do not touch library state.
static int pm_rocfft_seeded_grid = 0;
static size_t pm_rocfft_seeded_real_bytes = 0;
static bool pm_rocfft_seeded_half_grid = false;

enum PmRocfftInitPhase { pm_init_setup, pm_init_plans, pm_init_bcast, pm_init_pool,
                        pm_init_green, pm_init_phase_count };

static int pm_rocfft_release_pool()
{
    auto &p = pm_rocfft;
    if(p.grid == 0) {return 0;}
    Kokkos::fence("pm_rocfft_release_pool");
    if(p.recv_stream) {(void) hipStreamSynchronize(p.recv_stream);}
    for(auto event : p.stage_start) {if(event) {(void) hipEventDestroy(event);}}
    for(auto event : p.stage_end) {if(event) {(void) hipEventDestroy(event);}}
    if(p.permute_done_event) {(void) hipEventDestroy(p.permute_done_event);}
    if(p.recv_done_event) {(void) hipEventDestroy(p.recv_done_event);}
    for(auto event : p.send_ring_events) {if(event) {(void) hipEventDestroy(event);}}
    if(p.recv_stream) {(void) hipStreamDestroy(p.recv_stream);}
    if(p.info) {rocfft_execution_info_destroy(p.info);}
    for(auto plan : p.plans) {if(plan) {rocfft_plan_destroy(plan);}}
    gizmo_gpu_free_device_unfenced(p.work);
    /* buf_a and buf_b alias pm_rocfft_mpi_buf_{a,b} (GTL-safe MPI-direct slabs)
     * and stay allocated until pm_rocfft_shutdown() so peer IPC caches remain valid. */
    gizmo_gpu_free_device_unfenced(p.y_owners);
    gizmo_gpu_free_device_unfenced(p.d_sparse_off);
    gizmo_gpu_free_device_unfenced(p.d_sparse_val);
    gizmo_gpu_free_device_unfenced(p.d_send_multi);
    gizmo_gpu_free_device_unfenced(p.d_halo_send);
    gizmo_gpu_free_device_unfenced(p.d_halo_recv);
    for(void *spectrum : p.green) {gizmo_gpu_free_device_unfenced(spectrum);}
    if(p.send_pin) {gizmo_gpu_free_pinned_host(p.send_pin);}
    if(p.recv_pin) {gizmo_gpu_free_pinned_host(p.recv_pin);}
    if(p.h_sparse_pin) {gizmo_gpu_free_pinned_host(p.h_sparse_pin);}
    p = {};
    return 1;
}

static void pm_rocfft_shutdown()
{
    pm_rocfft_release_pool();
    if(pm_rocfft_mpi_buf_a) {gizmo_gpu_free_mpi_direct(pm_rocfft_mpi_buf_a); pm_rocfft_mpi_buf_a = nullptr; pm_rocfft_mpi_buf_a_cap = 0;}
    if(pm_rocfft_mpi_buf_b) {gizmo_gpu_free_mpi_direct(pm_rocfft_mpi_buf_b); pm_rocfft_mpi_buf_b = nullptr; pm_rocfft_mpi_buf_b_cap = 0;}
    if(pm_rocfft_initialized) {
        rocfft_cleanup();
        pm_rocfft_initialized = false;
    }
    pm_rocfft_seeded_grid = 0;
    pm_rocfft_seeded_real_bytes = 0;
    pm_rocfft_seeded_half_grid = false;
}

static bool pm_rocfft_setup_library(double &seconds)
{
    if(!pm_rocfft_initialized) {
        const double start = MPI_Wtime();
        pm_rocfft_initialized = rocfft_setup() == rocfft_status_success;
        seconds += MPI_Wtime() - start;
    }
    return pm_rocfft_initialized;
}

static bool pm_rocfft_make_plan(rocfft_plan &plan, rocfft_precision precision,
                                rocfft_transform_type transform, size_t grid, size_t batch,
                                size_t stride, size_t in_dist, size_t out_dist)
{
    if(plan || batch == 0) {return true;}
    const bool r2c = transform == rocfft_transform_type_real_forward;
    const bool c2r = transform == rocfft_transform_type_real_inverse;
    rocfft_plan_description desc = nullptr;
    if(rocfft_plan_description_create(&desc) != rocfft_status_success) {return false;}
    rocfft_plan candidate = nullptr;
    const bool ok = rocfft_plan_description_set_data_layout(
        desc, r2c ? rocfft_array_type_real : c2r ? rocfft_array_type_hermitian_interleaved
                                               : rocfft_array_type_complex_interleaved,
        c2r ? rocfft_array_type_real : r2c ? rocfft_array_type_hermitian_interleaved
                                          : rocfft_array_type_complex_interleaved,
        nullptr, nullptr, 1, &stride, in_dist, 1, &stride, out_dist) == rocfft_status_success
        && rocfft_plan_create(&candidate, rocfft_placement_inplace, transform, precision,
                              1, &grid, batch, desc) == rocfft_status_success;
    rocfft_plan_description_destroy(desc);
    if(ok) {plan = candidate;}
    else if(candidate) {rocfft_plan_destroy(candidate);}
    return ok;
}

static bool pm_rocfft_make_plans(rocfft_plan (&plans)[pm_plan_count], rocfft_precision precision,
                                 size_t grid, size_t z_batch, size_t y_batch, size_t x_batch)
{
    const size_t nz = grid / 2 + 1;
    /* Unit-stride batched Y plans (stride=1, dist=grid, batch=nx_active*nz) match X plans
     * and hit ROCm's precompiled system cache, avoiding ~0.85s rank-0 hiprtc JIT for
     * non-power-of-2 stride=nz (e.g. 513). */
    return pm_rocfft_make_plan(plans[pm_z_forward], precision, rocfft_transform_type_real_forward,
                               grid, z_batch, 1, 2 * nz, nz)
        && pm_rocfft_make_plan(plans[pm_y_forward], precision, rocfft_transform_type_complex_forward,
                               grid, y_batch, 1, grid, grid)
        && pm_rocfft_make_plan(plans[pm_x_forward], precision, rocfft_transform_type_complex_forward,
                               grid, x_batch, 1, grid, grid)
        && pm_rocfft_make_plan(plans[pm_x_inverse], precision, rocfft_transform_type_complex_inverse,
                               grid, x_batch, 1, grid, grid)
        && pm_rocfft_make_plan(plans[pm_y_inverse], precision, rocfft_transform_type_complex_inverse,
                               grid, y_batch, 1, grid, grid)
        && pm_rocfft_make_plan(plans[pm_z_inverse], precision, rocfft_transform_type_real_inverse,
                               grid, z_batch, 1, nz, 2 * nz);
}

static bool pm_rocfft_warm_plans(const GpuPmFftGeometry &g, rocfft_precision precision, bool half_grid, int &variants)
{
    const size_t grid = g.grid, nz = grid / 2 + 1;
    const ptrdiff_t local_nx_act = pm_rocfft_active_nx(g.nx, g.x_first, g.grid, half_grid);
    const size_t local_z_batch = static_cast<size_t>(local_nx_act) * grid;
    const size_t local_y_batch = static_cast<size_t>(local_nx_act) * nz;
    const size_t local_x_batch = static_cast<size_t>(g.ny) * nz;
    std::set<size_t> z_batches, x_batches;
    for(int rank = 0; rank < NTask; ++rank) {
        const ptrdiff_t nx = g.x_counts[rank], ny = g.y_slabs[2 * (size_t) rank];
        if(nx < 0 || nx > g.grid || ny < 0 || ny > g.grid) {return false;}
        const ptrdiff_t nx_act = pm_rocfft_active_nx(nx, g.x_starts[rank], g.grid, half_grid);
        if(nx_act > 0) {z_batches.insert(static_cast<size_t>(nx_act) * grid);}
        if(ny > 0) {x_batches.insert(static_cast<size_t>(ny) * nz);}
    }
    if(!pm_rocfft_make_plans(pm_rocfft.plans, precision, grid, local_z_batch, local_y_batch, local_x_batch)) {
        return false;
    }
    variants = (local_z_batch > 0) + (local_x_batch > 0);
    z_batches.erase(local_z_batch);
    x_batches.erase(local_x_batch);
    for(const auto *batches : {&z_batches, &x_batches}) {
        for(const size_t batch : *batches) {
            rocfft_plan plans[pm_plan_count] = {};
            const bool z = batches == &z_batches;
            const size_t yb = z ? ((batch / grid) * nz) : 0;
            const bool ok = pm_rocfft_make_plans(plans, precision, grid, z ? batch : 0, yb, z ? 0 : batch);
            for(auto plan : plans) {if(plan) {rocfft_plan_destroy(plan);}}
            if(!ok) {return false;}
            ++variants;
        }
    }
    return true;
}

static bool pm_rocfft_setup_pool(const GpuPmFftGeometry &g, size_t real_bytes, int device, bool direct,
                                 bool hybrid_direct, bool half_grid, hipStream_t stream)
{
    auto &p = pm_rocfft;
    p.grid = g.grid;
    p.device = device;
    p.nx = g.nx; p.x_first = g.x_first;
    p.ny = g.ny; p.y_first = g.y_first;
    p.real_bytes = real_bytes;
    p.direct = direct;
    p.hybrid_direct = hybrid_direct;
    p.half_grid = half_grid;
    p.nx_active = pm_rocfft_active_nx(g.nx, g.x_first, g.grid, half_grid);
    const size_t nz = g.grid / 2 + 1;
    const size_t plane_elements = 2 * nz * g.grid;
    const size_t x_limit = half_grid ? static_cast<size_t>(g.grid / 2) : static_cast<size_t>(g.grid);
    p.x_elements = static_cast<int>(plane_elements * static_cast<size_t>(g.nx));
    p.x_active_elements = static_cast<int>(plane_elements * static_cast<size_t>(p.nx_active));
    p.y_elements = static_cast<int>(plane_elements * static_cast<size_t>(g.ny));
    p.y_active_elements = static_cast<int>(2 * nz * x_limit * static_cast<size_t>(g.ny));

    // Rank blocks start at a slab's global offset times the opposite local extent.
    // Under half_grid, only x < grid/2 slabs participate in the forward/reverse wire exchange.
    std::vector<PmFftSlabOwner> owners(2 * (size_t) g.grid);
    p.x_counts.resize(NTask); p.x_displs.resize(NTask);
    p.y_counts.resize(NTask); p.y_displs.resize(NTask);
    p.uniform = !half_grid;
    for(int rank = 0; rank < NTask; ++rank) {
        const ptrdiff_t counts[] = {g.x_counts[rank], g.y_slabs[2 * (size_t) rank]};
        const ptrdiff_t starts[] = {g.x_starts[rank], g.y_slabs[2 * (size_t) rank + 1]};
        for(int axis = 0; axis < 2; ++axis) {
            if(counts[axis] < 0 || counts[axis] > g.grid) {return false;}
            if(counts[axis] == 0) {continue;} // Empty FFTW slabs need no valid start.
            if(starts[axis] < 0 || starts[axis] > g.grid - counts[axis]) {return false;}
            for(ptrdiff_t s = starts[axis]; s < starts[axis] + counts[axis]; ++s) {
                auto &owner = owners[(size_t) axis * g.grid + s];
                if(owner.count) {return false;}
                owner = {static_cast<int>(starts[axis]), static_cast<int>(counts[axis])};
            }
        }
        const ptrdiff_t x_act_r = pm_rocfft_active_nx(counts[0], starts[0], g.grid, half_grid);
        p.x_counts[rank] = static_cast<int>(2 * nz * static_cast<size_t>(p.nx_active) * static_cast<size_t>(counts[1]));
        p.y_counts[rank] = static_cast<int>(2 * nz * static_cast<size_t>(g.ny) * static_cast<size_t>(x_act_r));
        p.x_displs[rank] = p.x_counts[rank] ? static_cast<int>(2 * nz * static_cast<size_t>(p.nx_active) * static_cast<size_t>(starts[1])) : 0;
        p.y_displs[rank] = p.y_counts[rank] ? static_cast<int>(2 * nz * static_cast<size_t>(g.ny) * static_cast<size_t>(starts[0])) : 0;
        p.uniform &= counts[0] == g.nx && counts[1] == g.ny
                  && starts[0] == rank * g.nx && starts[1] == rank * g.ny;
    }
    for(const auto &owner : owners) {if(owner.count == 0) {return false;}}

    size_t work_bytes = 0;
    for(auto plan : p.plans) {
        size_t bytes = 0;
        if(plan && rocfft_plan_get_work_buffer_size(plan, &bytes) != rocfft_status_success) {return false;}
        work_bytes = std::max(work_bytes, bytes);
    }
    if(rocfft_execution_info_create(&p.info) != rocfft_status_success
       || rocfft_execution_info_set_stream(p.info, stream) != rocfft_status_success) {return false;}
    if(work_bytes) {
        p.work = gizmo_gpu_alloc_device(work_bytes, "pm_rocfft_work");
        if(!p.work || rocfft_execution_info_set_work_buffer(p.info, p.work, work_bytes) != rocfft_status_success) {
            return false;
        }
    }
    // Supply valid MPI pointers even on ranks with no local x or y planes.
    // Allocate via gizmo_gpu_grow_mpi_direct() outside HIP's hipMallocAsync pool
    // so Cray GTL GPU-IPC VA caches stay valid across pool trims and PM steps.
    const size_t bytes = std::max(2, std::max(p.x_elements, p.y_elements)) * real_bytes;
    if(!gizmo_gpu_grow_mpi_direct(pm_rocfft_mpi_buf_a, pm_rocfft_mpi_buf_a_cap, bytes, "pm_rocfft_a") ||
       !gizmo_gpu_grow_mpi_direct(pm_rocfft_mpi_buf_b, pm_rocfft_mpi_buf_b_cap, bytes, "pm_rocfft_b")) {
        return false;
    }
    p.buf_a = pm_rocfft_mpi_buf_a;
    p.buf_b = pm_rocfft_mpi_buf_b;
    if(!direct) {
        /* Half-grid pruning halves the pinned wire buffer footprint on active slabs. */
        const size_t wire_bytes = std::max(2, std::max(p.x_active_elements, p.y_active_elements)) * real_bytes;
        p.send_pin = gizmo_gpu_alloc_pinned_host(wire_bytes, "pm_rocfft_send");
        p.recv_pin = gizmo_gpu_alloc_pinned_host(wire_bytes, "pm_rocfft_recv");
        if(!p.send_pin || !p.recv_pin) {return false;}
        if(hipStreamCreateWithFlags(&p.recv_stream, hipStreamNonBlocking) != hipSuccess
           || hipEventCreateWithFlags(&p.permute_done_event, hipEventDisableTiming) != hipSuccess
           || hipEventCreateWithFlags(&p.recv_done_event, hipEventDisableTiming) != hipSuccess) {
            return false;
        }
        for(int k = 0; k < PM_ROCFFT_PIPE_RING; ++k) {
            if(hipEventCreateWithFlags(&p.send_ring_events[k], hipEventDisableTiming) != hipSuccess) {return false;}
        }
    }
    if(ThisTask == 0) {
        for(int i = 0; i < pm_stage_count; ++i) {
            if(direct && i >= pm_forward_send && i <= pm_reverse_recv) {continue;}
            if(hipEventCreate(&p.stage_start[i]) != hipSuccess || hipEventCreate(&p.stage_end[i]) != hipSuccess) {
                return false;
            }
        }
    }
    const size_t owners_bytes = g.grid * sizeof(PmFftSlabOwner);
    p.y_owners = static_cast<PmFftSlabOwner *>(gizmo_gpu_alloc_device(owners_bytes, "pm_rocfft_y_owners"));
    return p.y_owners && hipMemcpy(p.y_owners, owners.data() + g.grid, owners_bytes, hipMemcpyHostToDevice) == hipSuccess;
}

template<class Real>
static bool pm_rocfft_prepare_green(const void *green, int id, uint64_t generation, const PmFftExec &exec)
{
    auto &p = pm_rocfft;
    const size_t bytes = p.y_elements * sizeof(Real);
    if(!p.green[id]) {p.green[id] = gizmo_gpu_alloc_device(bytes, "pm_rocfft_green");}
    if(!p.green[id]) {return false;}
    p.green_current[id] = false;
    if(hipMemcpy(p.buf_a, green, bytes, hipMemcpyHostToDevice) != hipSuccess) {return false;}
    using Complex = PmFftComplex<Real>;
    static_assert(sizeof(Complex) == 2 * sizeof(Real), "rocFFT interleaved complex layout");
    const auto *src = static_cast<const Complex *>(p.buf_a);
    auto *dst = static_cast<Complex *>(p.green[id]);
    const int grid = p.grid, nz = grid / 2 + 1;
    Kokkos::parallel_for("pm_rocfft_green_repack", PmFftRange(exec, 0, p.y_elements / 2),
        KOKKOS_LAMBDA(int i) {
            const int x = i % grid, z = (i / grid) % nz, y = i / (grid * nz);
            dst[i] = src[(y * grid + x) * nz + z]; // FFTW [y][x][kz] -> rocFFT [y][kz][x]
        });
    if(hipStreamSynchronize(exec.hip_stream()) != hipSuccess) {return false;}
    p.green_generation[id] = generation;
    p.green_current[id] = true;
    return true;
}

// Both directions use the same wire layout within a peer block, [x_local][y_local][kz].
// Under half_grid, only [0, nx_active) slabs enter or leave the wire buffer (zero launches on upper ranks).
template<class Real, bool forward>
static void pm_rocfft_x_permute(const PmFftExec &exec)
{
    const auto &p = pm_rocfft;
    if(!p.x_active_elements) {return;}
    using Complex = PmFftComplex<Real>;
    auto *slab = static_cast<Complex *>(p.buf_a);
    auto *wire = static_cast<Complex *>(p.buf_b);
    const auto *y_owners = p.y_owners;
    const int grid = p.grid, nz = grid / 2 + 1, nx_act = static_cast<int>(p.nx_active);
    Kokkos::parallel_for(forward ? "pm_rocfft_x_pack" : "pm_rocfft_x_unpack",
        PmFftRange(exec, 0, p.x_active_elements / 2), KOKKOS_LAMBDA(int i) {
            const int z = i % nz, y = (i / nz) % grid, x = i / (nz * grid);
            const auto owner = y_owners[y];
            const int w = (owner.first * nx_act + x * owner.count + y - owner.first) * nz + z;
            if constexpr(forward) {wire[w] = slab[i];}
            else {slab[i] = wire[w];}
        });
}

template<class Real, bool forward>
static void pm_rocfft_y_permute(const PmFftExec &exec)
{
    const auto &p = pm_rocfft;
    if(!p.y_elements) {return;}
    using Complex = PmFftComplex<Real>;
    auto *slab = static_cast<Complex *>(p.buf_b);
    auto *wire = static_cast<Complex *>(p.buf_a);
    const int grid = p.grid, nz = grid / 2 + 1, ny = static_cast<int>(p.ny);
    const int x_limit = p.half_grid ? (grid / 2) : grid;
    // The receive offset for x_first is x_first*ny*nz, so concatenating the
    // peer blocks gives [x_global][y_local][kz] for x_global in [0, x_limit).
    // On forward unpack under half_grid, x >= x_limit is zero-padded directly in HBM.
    // On inverse pack under half_grid, only x < x_limit tiles are launched.
    constexpr int tile_width = 16, tile_pitch = tile_width + 1;
    using Team = Kokkos::TeamPolicy<PmFftExec>;
    using Member = Team::member_type;
    using Tile = Kokkos::View<Complex *, Member::scratch_memory_space, Kokkos::MemoryUnmanaged>;
    const int x_bound = forward ? grid : x_limit;
    const int x_tiles = (x_bound + tile_width - 1) / tile_width, z_tiles = (nz + tile_width - 1) / tile_width;
    const auto policy = Team(exec, ny * x_tiles * z_tiles, 64)
        .set_scratch_size(0, Kokkos::PerTeam(Tile::shmem_size(tile_width * tile_pitch)));
    Kokkos::parallel_for(forward ? "pm_rocfft_y_unpack" : "pm_rocfft_y_pack",
        policy, KOKKOS_LAMBDA(const Member &team) {
            const int x0 = (team.league_rank() % x_tiles) * tile_width;
            const int z0 = (team.league_rank() / x_tiles % z_tiles) * tile_width;
            const int y = team.league_rank() / (x_tiles * z_tiles);
            const Tile tile(team.team_scratch(0), tile_width * tile_pitch);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, tile_width * tile_width), [&](int i) {
                const int row = i / tile_width, col = i % tile_width;
                const int x = x0 + (forward ? row : col), z = z0 + (forward ? col : row);
                if(x < x_bound && z < nz) {
                    if constexpr(forward) {
                        tile(row * tile_pitch + col) = (x < x_limit) ? wire[(x * ny + y) * nz + z]
                                                                     : Complex{static_cast<Real>(0), static_cast<Real>(0)};
                    } else {
                        tile(row * tile_pitch + col) = slab[(y * nz + z) * grid + x];
                    }
                }
            });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, tile_width * tile_width), [&](int i) {
                const int row = i / tile_width, col = i % tile_width;
                const int x = x0 + (forward ? col : row), z = z0 + (forward ? row : col);
                if(x < x_bound && z < nz) {
                    if constexpr(forward) {slab[(y * nz + z) * grid + x] = tile(col * tile_pitch + row);}
                    else {wire[(x * ny + y) * nz + z] = tile(col * tile_pitch + row);}
                }
            });
        });
}

template<class Real>
static void pm_rocfft_multiply(const PmFftExec &exec, int id)
{
    const auto &p = pm_rocfft;
    if(!p.y_elements) {return;}
    using Complex = PmFftComplex<Real>;
    auto *field = static_cast<Complex *>(p.buf_b);
    const auto *green = static_cast<const Complex *>(p.green[id]);
    Kokkos::parallel_for("pm_rocfft_green_multiply", PmFftRange(exec, 0, p.y_elements / 2),
        KOKKOS_LAMBDA(int i) {
            const auto f = field[i], g = green[i];
            // Frontier's host loop rounds the second product and contracts the first.
            field[i] = {Kokkos::fma(f.re, g.re, -(f.im * g.im)),
                        Kokkos::fma(f.re, g.im, f.im * g.re)};
        });
}

// Once admitted, a rank cannot leave the exchange sequence independently.
static void pm_rocfft_require(bool ok, const char *stage)
{
    if(ok) {return;}
    fprintf(stderr, "PM rocFFT failed on rank %d during %s\n", ThisTask, stage);
    fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, 1);
    abort();
}

static int pm_rocfft_collect(int value, MPI_Op op)
{
    int result = 0;
    pm_rocfft_require(MPI_Allreduce(&value, &result, 1, MPI_INT, op, MPI_COMM_WORLD) == MPI_SUCCESS,
                      "startup agreement");
    return result;
}

static bool pm_rocfft_set_user_env = false;

static void pm_rocfft_restore_cache_env()
{
    if(pm_rocfft_set_user_env) {unsetenv("ROCFFT_RTC_CACHE_PATH"); pm_rocfft_set_user_env = false;}
}

static void pm_rocfft_choose_cache_mode(int device)
{
    // Check once, before our own defaults appear in getenv on later rebuilds.
    if(pm_rocfft_cache_mode != PmRocfftCacheMode::unchecked) {return;}
    pm_rocfft_cache_mode = PmRocfftCacheMode::local;
    if(NTask <= 1) {return;}
    const int user_override = getenv("ROCFFT_RTC_CACHE_PATH") || getenv("ROCFFT_RTC_SYS_CACHE_PATH")
                           || getenv("ROCFFT_RTC_CACHE_READ_DISABLE") || getenv("ROCFFT_RTC_CACHE_WRITE_DISABLE");
    if(pm_rocfft_collect(user_override, MPI_MAX)) {return;}

    // Verify homogeneous GPU architecture before mutating any cache env vars.
    hipDeviceProp_t prop{};
    const bool have_arch = hipGetDeviceProperties(&prop, device) == hipSuccess && prop.gcnArchName[0];
    char leader_arch[sizeof(prop.gcnArchName)] = {};
    if(ThisTask == 0 && have_arch) {memcpy(leader_arch, prop.gcnArchName, sizeof(leader_arch));}
    pm_rocfft_require(MPI_Bcast(leader_arch, sizeof(leader_arch), MPI_CHAR, 0, MPI_COMM_WORLD) == MPI_SUCCESS,
                      "cache architecture agreement");
    const int arch_ok = have_arch && strncmp(leader_arch, prop.gcnArchName, sizeof(leader_arch)) == 0;
    if(!pm_rocfft_collect(arch_ok, MPI_MIN)) {return;}

    // Keep ROCm's precompiled system cache enabled (avoiding ~8s cold hiprtc JIT on rank 0),
    // while using a private :memory: user cache so any kernel missing from the system cache is
    // JIT-compiled once on rank 0 and broadcast to all peers.
    const int user_ok = setenv("ROCFFT_RTC_CACHE_PATH", ":memory:", 0) == 0;
    if(user_ok) {pm_rocfft_set_user_env = true;}
    if(pm_rocfft_collect(user_ok, MPI_MIN)) {
        pm_rocfft_cache_mode = PmRocfftCacheMode::memory;
    } else {
        pm_rocfft_restore_cache_env();
    }
}

static bool pm_rocfft_seed_cache(const GpuPmFftGeometry &g, rocfft_precision precision, bool half_grid,
                                 double *phase, uint64_t &blob_bytes, int &variants)
{
    void *blob = nullptr;
    size_t blob_len = 0;
    bool ok = false;
    if(ThisTask == 0 && pm_rocfft_setup_library(phase[pm_init_setup])) {
        const double start = MPI_Wtime();
        try {
            ok = pm_rocfft_warm_plans(g, precision, half_grid, variants);
        } catch(const std::bad_alloc &) {
            ok = false;
        }
        phase[pm_init_plans] += MPI_Wtime() - start;
        ok = ok && rocfft_cache_serialize(&blob, &blob_len) == rocfft_status_success && blob;
    }
    const std::unique_ptr<void, decltype(&rocfft_cache_buffer_free)> leader_blob(blob, rocfft_cache_buffer_free);
    constexpr size_t cap = std::min<size_t>(64 * 1024 * 1024, INT_MAX);
    uint64_t hdr[2] = {ok ? uint64_t{1} : uint64_t{0}, static_cast<uint64_t>(blob_len)};
    const double start = MPI_Wtime();
    pm_rocfft_require(MPI_Bcast(hdr, 2, MPI_UINT64_T, 0, MPI_COMM_WORLD) == MPI_SUCCESS, "cache header broadcast");
    int alloc_ok = hdr[0] == 1 && hdr[1] > 0 && hdr[1] <= cap;
    std::vector<unsigned char> received;
    if(alloc_ok && ThisTask != 0) {
        try {
            received.resize(static_cast<size_t>(hdr[1]));
        } catch(const std::bad_alloc &) {
            alloc_ok = 0;
        }
    }
    if(!pm_rocfft_collect(alloc_ok, MPI_MIN)) {
        phase[pm_init_bcast] += MPI_Wtime() - start;
        return false;
    }
    blob_bytes = hdr[1];
    void *payload = ThisTask == 0 ? blob : received.data();
    pm_rocfft_require(MPI_Bcast(payload, static_cast<int>(hdr[1]), MPI_BYTE, 0, MPI_COMM_WORLD) == MPI_SUCCESS,
                      "cache payload broadcast");
    phase[pm_init_bcast] += MPI_Wtime() - start;
    if(ThisTask != 0) {
        ok = pm_rocfft_setup_library(phase[pm_init_setup]);
        const double import_start = MPI_Wtime();
        ok = ok && rocfft_cache_deserialize(payload, static_cast<size_t>(hdr[1])) == rocfft_status_success;
        phase[pm_init_bcast] += MPI_Wtime() - import_start;
    }
    return pm_rocfft_collect(ok, MPI_MIN);
}

static void pm_rocfft_execute(PmFftPlan stage, void *buffer)
{
    const auto &p = pm_rocfft;
    if(p.plans[stage]) {
        constexpr const char *labels[pm_plan_count] = {"forward z FFT", "forward y FFT", "forward x FFT",
                                                       "inverse x FFT", "inverse y FFT", "inverse z FFT"};
        pm_rocfft_require(rocfft_execute(p.plans[stage], &buffer, nullptr, p.info) == rocfft_status_success,
                          labels[stage]);
    }
}

static void pm_rocfft_mark(hipEvent_t event, hipStream_t stream)
{
    if(event) {pm_rocfft_require(hipEventRecord(event, stream) == hipSuccess, "timing event");}
}

static void pm_rocfft_copy(PmFftStage stage, void *dst, const void *src, int elements, hipMemcpyKind kind,
                           hipStream_t stream)
{
    if(!elements) {return;}
    const auto &p = pm_rocfft;
    pm_rocfft_mark(p.stage_start[stage], stream);
    pm_rocfft_require(hipMemcpyAsync(dst, src, elements * p.real_bytes, kind, stream) == hipSuccess, "mesh copy");
    pm_rocfft_mark(p.stage_end[stage], stream);
}

static void pm_rocfft_exchange(bool forward, hipStream_t stream, GpuPmFftTimes &times)
{
    auto &p = pm_rocfft;
    char *send = static_cast<char *>(forward ? p.buf_b : p.buf_a);
    char *recv = static_cast<char *>(forward ? p.buf_a : p.buf_b);
    const auto &sc = forward ? p.x_counts : p.y_counts;
    const auto &sd = forward ? p.x_displs : p.y_displs;
    const auto &rc = forward ? p.y_counts : p.x_counts;
    const auto &rd = forward ? p.y_displs : p.x_displs;
    const MPI_Datatype datatype = p.real_bytes == sizeof(double) ? MPI_DOUBLE : MPI_FLOAT;
    const size_t rb = p.real_bytes;

    if(p.direct) {
        pm_rocfft_require(hipStreamSynchronize(stream) == hipSuccess, "before MPI direct transpose");
        const double start = ThisTask == 0 ? MPI_Wtime() : 0;
        const int err = p.uniform
            ? MPI_Alltoall(send, sc[0], datatype, recv, rc[0], datatype, MPI_COMM_WORLD)
            : MPI_Alltoallv(send, sc.data(), sd.data(), datatype,
                            recv, rc.data(), rd.data(), datatype, MPI_COMM_WORLD);
        if(ThisTask == 0) {times.mpi_a2a += MPI_Wtime() - start;}
        pm_rocfft_require(err == MPI_SUCCESS, "MPI direct transpose");
        return;
    }

    char *send_pin = static_cast<char *>(p.send_pin);
    char *recv_pin = static_cast<char *>(p.recv_pin);
    const int tag = forward ? TAG_PM_ROCFFT_FWD : TAG_PM_ROCFFT_REV;

    auto &recv_peers = p.exch_recv_peers;
    auto &send_peers = p.exch_send_peers;
    recv_peers.clear();
    send_peers.clear();
    for(int step = 1; step < NTask; ++step) {
        const int peer = (ThisTask + step) % NTask;
        if(rc[peer] > 0) {recv_peers.push_back(peer);}
        if(sc[peer] > 0) {send_peers.push_back(peer);}
    }
    const int n_recv = static_cast<int>(recv_peers.size());
    const int n_send = static_cast<int>(send_peers.size());
    auto &recv_reqs = p.exch_recv_reqs;
    auto &send_reqs = p.exch_send_reqs;
    recv_reqs.assign(static_cast<size_t>(n_recv), MPI_REQUEST_NULL);
    send_reqs.assign(static_cast<size_t>(n_send), MPI_REQUEST_NULL);

    if(p.hybrid_direct) {
        /* Hybrid Frontier transport: inter-node peers use zero-copy GPU-Direct RDMA directly on
         * mpi_direct buf_a/buf_b; intra-node peers batch into one pinned XPMEM D2H/H2D so
         * Cray MPICH 9.1.0 never invokes intra-node GPU-IPC under MPICH_GPU_IPC_ENABLED=0. */
        const double t_exch0 = ThisTask == 0 ? MPI_Wtime() : 0.0;
        if(p.recv_pin_inflight) {
            const double t_h2d_w0 = ThisTask == 0 ? MPI_Wtime() : 0.0;
            pm_rocfft_require(hipEventSynchronize(p.recv_done_event) == hipSuccess, "wait prior hybrid recv_pin H2D");
            if(ThisTask == 0) {times.h2d += MPI_Wtime() - t_h2d_w0;}
            p.recv_pin_inflight = false;
        }
        /* Queue self-rank HBM D2D and batched intra-node D2H on stream before one sync. */
        if(sc[ThisTask] > 0) {
            pm_rocfft_require(hipMemcpyAsync(recv + static_cast<size_t>(rd[ThisTask]) * rb,
                                             send + static_cast<size_t>(sd[ThisTask]) * rb,
                                             static_cast<size_t>(sc[ThisTask]) * rb,
                                             hipMemcpyDeviceToDevice, stream) == hipSuccess, "hybrid self D2D");
        }
        for(int s = 0; s < n_send; ++s) {
            const int peer = send_peers[s];
            if(gizmo_peer_is_same_node(peer)) {
                pm_rocfft_require(hipMemcpyAsync(send_pin + static_cast<size_t>(sd[peer]) * rb,
                                                 send + static_cast<size_t>(sd[peer]) * rb,
                                                 static_cast<size_t>(sc[peer]) * rb,
                                                 hipMemcpyDeviceToHost, stream) == hipSuccess, "hybrid local D2H");
            }
        }
        /* Wait for preceding permute + batched local D2H (also guarantees recv buffer is free
         * before posting direct GPU-Direct Irecv into recv!). */
        const double t_sync0 = ThisTask == 0 ? MPI_Wtime() : 0.0;
        pm_rocfft_require(hipStreamSynchronize(stream) == hipSuccess, "hybrid pre-MPI sync");
        const double t_d2h_wait = ThisTask == 0 ? (MPI_Wtime() - t_sync0) : 0.0;

        for(int r = 0; r < n_recv; ++r) {
            const int peer = recv_peers[r];
            char *dst = gizmo_peer_is_same_node(peer)
                ? (recv_pin + static_cast<size_t>(rd[peer]) * rb)
                : (recv + static_cast<size_t>(rd[peer]) * rb);
            pm_rocfft_require(MPI_Irecv(dst, rc[peer], datatype, peer, tag, MPI_COMM_WORLD, &recv_reqs[r]) == MPI_SUCCESS,
                              "PM hybrid Irecv");
        }
        for(int s = 0; s < n_send; ++s) {
            const int peer = send_peers[s];
            char *src = gizmo_peer_is_same_node(peer)
                ? (send_pin + static_cast<size_t>(sd[peer]) * rb)
                : (send + static_cast<size_t>(sd[peer]) * rb);
            pm_rocfft_require(MPI_Isend(src, sc[peer], datatype, peer, tag, MPI_COMM_WORLD, &send_reqs[s]) == MPI_SUCCESS,
                              "PM hybrid Isend");
        }
        if(n_recv > 0) {
            pm_rocfft_require(MPI_Waitall(n_recv, recv_reqs.data(), MPI_STATUSES_IGNORE) == MPI_SUCCESS, "PM hybrid Waitall recvs");
        }
        if(n_send > 0) {
            pm_rocfft_require(MPI_Waitall(n_send, send_reqs.data(), MPI_STATUSES_IGNORE) == MPI_SUCCESS, "PM hybrid Waitall sends");
        }
        bool any_local_recv = false;
        for(int r = 0; r < n_recv; ++r) {
            const int peer = recv_peers[r];
            if(gizmo_peer_is_same_node(peer)) {
                pm_rocfft_require(hipMemcpyAsync(recv + static_cast<size_t>(rd[peer]) * rb,
                                                 recv_pin + static_cast<size_t>(rd[peer]) * rb,
                                                 static_cast<size_t>(rc[peer]) * rb,
                                                 hipMemcpyHostToDevice, stream) == hipSuccess, "hybrid local H2D");
                any_local_recv = true;
            }
        }
        if(any_local_recv) {
            pm_rocfft_require(hipEventRecord(p.recv_done_event, stream) == hipSuccess, "hybrid record recv H2D");
            p.recv_pin_inflight = true;
        }
        if(ThisTask == 0) {
            const double total_exch = MPI_Wtime() - t_exch0;
            times.d2h += t_d2h_wait;
            times.mpi_a2a += std::max(0.0, total_exch - t_d2h_wait);
        }
        return;
    }

    /* Pipelined pinned-host exchange with self-rank D2D bypass:
     *   - Wait for any prior recv_pin H2D before posting new MPI_Irecv into recv_pin.
     *   - Order p.recv_stream after stream's preceding permute via permute_done_event
     *     so incoming H2D never overwrites buf_a/buf_b while the permute still reads it. */
    const double t_exch0 = ThisTask == 0 ? MPI_Wtime() : 0.0;
    double t_d2h_wait = 0.0;
    if(p.recv_pin_inflight) {
        const double t_h2d_w0 = ThisTask == 0 ? MPI_Wtime() : 0.0;
        pm_rocfft_require(hipEventSynchronize(p.recv_done_event) == hipSuccess, "wait prior recv_pin H2D");
        if(ThisTask == 0) {times.h2d += MPI_Wtime() - t_h2d_w0;}
        p.recv_pin_inflight = false;
    }
    pm_rocfft_require(hipEventRecord(p.permute_done_event, stream) == hipSuccess, "record permute done");
    pm_rocfft_require(hipStreamWaitEvent(p.recv_stream, p.permute_done_event, 0) == hipSuccess,
                      "recv_stream wait permute");

    /* Self-rank D2D bypass: keeps self-slab strictly inside HBM (zero PCIe/MPI traffic). */
    if(sc[ThisTask] > 0) {
        pm_rocfft_require(hipMemcpyAsync(recv + static_cast<size_t>(rd[ThisTask]) * rb,
                                         send + static_cast<size_t>(sd[ThisTask]) * rb,
                                         static_cast<size_t>(sc[ThisTask]) * rb,
                                         hipMemcpyDeviceToDevice, stream) == hipSuccess, "self D2D transpose");
    }

    auto &done_indices = p.exch_done_idx;
    done_indices.resize(static_cast<size_t>(std::max(1, n_recv)));

    for(int r = 0; r < n_recv; ++r) {
        const int peer = recv_peers[r];
        pm_rocfft_require(MPI_Irecv(recv_pin + static_cast<size_t>(rd[peer]) * rb, rc[peer], datatype,
                                    peer, tag, MPI_COMM_WORLD, &recv_reqs[r]) == MPI_SUCCESS, "PM Irecv");
    }

    int recvs_remaining = n_recv;
    auto drain_arrived_recvs = [&]() {
        if(recvs_remaining <= 0) {return;}
        int outcount = 0;
        pm_rocfft_require(MPI_Testsome(n_recv, recv_reqs.data(), &outcount, done_indices.data(),
                                       MPI_STATUSES_IGNORE) == MPI_SUCCESS, "PM Testsome");
        if(outcount > 0 && outcount != MPI_UNDEFINED) {
            for(int k = 0; k < outcount; ++k) {
                const int peer = recv_peers[done_indices[k]];
                pm_rocfft_require(hipMemcpyAsync(recv + static_cast<size_t>(rd[peer]) * rb,
                                                 recv_pin + static_cast<size_t>(rd[peer]) * rb,
                                                 static_cast<size_t>(rc[peer]) * rb,
                                                 hipMemcpyHostToDevice, p.recv_stream) == hipSuccess, "PM pipelined H2D");
                p.recv_pin_inflight = true;
                --recvs_remaining;
            }
        }
    };

    /* Sliding-window D2H -> MPI_Isend pipeline over K=PM_ROCFFT_PIPE_RING reusable events. */
    int head = 0, tail = 0;
    while(tail < n_send) {
        while(head < n_send && (head - tail) < PM_ROCFFT_PIPE_RING) {
            const int peer = send_peers[head];
            pm_rocfft_require(hipMemcpyAsync(send_pin + static_cast<size_t>(sd[peer]) * rb,
                                             send + static_cast<size_t>(sd[peer]) * rb,
                                             static_cast<size_t>(sc[peer]) * rb,
                                             hipMemcpyDeviceToHost, stream) == hipSuccess, "PM pipelined D2H");
            pm_rocfft_require(hipEventRecord(p.send_ring_events[head % PM_ROCFFT_PIPE_RING], stream) == hipSuccess,
                              "PM record send event");
            ++head;
        }
        const int peer = send_peers[tail];
        const double t_dw0 = ThisTask == 0 ? MPI_Wtime() : 0.0;
        pm_rocfft_require(hipEventSynchronize(p.send_ring_events[tail % PM_ROCFFT_PIPE_RING]) == hipSuccess,
                          "PM wait send D2H");
        if(ThisTask == 0) {t_d2h_wait += MPI_Wtime() - t_dw0;}
        pm_rocfft_require(MPI_Isend(send_pin + static_cast<size_t>(sd[peer]) * rb, sc[peer], datatype,
                                    peer, tag, MPI_COMM_WORLD, &send_reqs[tail]) == MPI_SUCCESS, "PM Isend");
        drain_arrived_recvs();
        ++tail;
    }

    while(recvs_remaining > 0) {
        int idx = MPI_UNDEFINED;
        pm_rocfft_require(MPI_Waitany(n_recv, recv_reqs.data(), &idx, MPI_STATUS_IGNORE) == MPI_SUCCESS, "PM Waitany");
        if(idx == MPI_UNDEFINED) {break;}
        const int peer = recv_peers[idx];
        pm_rocfft_require(hipMemcpyAsync(recv + static_cast<size_t>(rd[peer]) * rb,
                                         recv_pin + static_cast<size_t>(rd[peer]) * rb,
                                         static_cast<size_t>(rc[peer]) * rb,
                                         hipMemcpyHostToDevice, p.recv_stream) == hipSuccess, "PM pipelined H2D");
        p.recv_pin_inflight = true;
        --recvs_remaining;
    }

    if(n_send > 0) {
        pm_rocfft_require(MPI_Waitall(n_send, send_reqs.data(), MPI_STATUSES_IGNORE) == MPI_SUCCESS, "PM Waitall sends");
    }
    if(p.recv_pin_inflight) {
        pm_rocfft_require(hipEventRecord(p.recv_done_event, p.recv_stream) == hipSuccess, "record recv H2D done");
        pm_rocfft_require(hipStreamWaitEvent(stream, p.recv_done_event, 0) == hipSuccess, "stream wait recv H2D");
    }
    if(ThisTask == 0) {
        const double total_exch = MPI_Wtime() - t_exch0;
        times.d2h += t_d2h_wait;
        times.mpi_a2a += std::max(0.0, total_exch - t_d2h_wait);
    }
}

static bool pm_rocfft_grow_dev(void *&ptr, size_t &cap, size_t need, const char *label)
{
    if(need == 0) {return true;}
    if(need > PM_ROCFFT_SPARSE_CAP_BYTES) {return false;}
    if(ptr && cap >= need) {return true;}
    const size_t target = std::min(PM_ROCFFT_SPARSE_CAP_BYTES, std::max(need, need + (need >> 2)));
    if(ptr) {
        Kokkos::fence("pm_rocfft_grow_dev");
        gizmo_gpu_free_device_unfenced(ptr);
        ptr = nullptr;
        cap = 0;
    }
    size_t alloc_bytes = target;
    void *fresh = gizmo_gpu_alloc_device(target, label);
    if(!fresh && target > need) {
        alloc_bytes = need;
        fresh = gizmo_gpu_alloc_device(need, label);
    }
    if(!fresh) {return false;}
    ptr = fresh;
    cap = alloc_bytes;
    return true;
}

static bool pm_rocfft_grow_pin(void *&ptr, size_t &cap, size_t need, const char *label)
{
    if(need == 0) {return true;}
    if(need > PM_ROCFFT_SPARSE_CAP_BYTES) {return false;}
    if(ptr && cap >= need) {return true;}
    const size_t target = std::min(PM_ROCFFT_SPARSE_CAP_BYTES, std::max(need, need + (need >> 2)));
    if(ptr) {
        Kokkos::fence("pm_rocfft_grow_pin");
        gizmo_gpu_free_pinned_host(ptr);
        ptr = nullptr;
        cap = 0;
    }
    size_t alloc_bytes = target;
    void *fresh = gizmo_gpu_alloc_pinned_host(target, label);
    if(!fresh && target > need) {
        alloc_bytes = need;
        fresh = gizmo_gpu_alloc_pinned_host(need, label);
    }
    if(!fresh) {return false;}
    ptr = fresh;
    cap = alloc_bytes;
    return true;
}

template<class Real, class OffT>
static void pm_rocfft_scatter_sparse_device(const PmFftExec &exec, const int *recv_counts,
                                            const int *recv_displs, int ptask, int total_recv)
{
    const auto &p = pm_rocfft;
    auto *slab = static_cast<Real *>(p.buf_a);
    const auto *d_off = static_cast<const OffT *>(p.d_sparse_off);
    const auto *d_val = static_cast<const Real *>(p.d_sparse_val);
    const size_t x_elems = static_cast<size_t>(p.x_active_elements);
    if(NTask <= 1) {
        if(total_recv <= 0) {return;}
        Kokkos::parallel_for("pm_rocfft_scatter_sparse_1r", PmFftRange(exec, 0, total_recv),
            KOKKOS_LAMBDA(int k) {
                const size_t idx = static_cast<size_t>(d_off[k]);
                if(idx < x_elems) {slab[idx] += d_val[k];}
            });
        return;
    }
    const int nlevels = 1 << ptask;
    for(int level = 0; level < nlevels; ++level) {
        const int recvTask = ThisTask ^ level;
        if(recvTask < NTask && recv_counts[recvTask] > 0) {
            const int disp = recv_displs[recvTask];
            const int cnt = recv_counts[recvTask];
            Kokkos::parallel_for("pm_rocfft_scatter_sparse_peer", PmFftRange(exec, 0, cnt),
                KOKKOS_LAMBDA(int k) {
                    const size_t idx = static_cast<size_t>(d_off[disp + k]);
                    if(idx < x_elems) {slab[idx] += d_val[disp + k];}
                });
        }
    }
}

template<class Real, class OffT>
static void pm_rocfft_gather_sparse_device(const PmFftExec &exec, int total_recv)
{
    const auto &p = pm_rocfft;
    if(total_recv <= 0) {return;}
    const auto *slab = static_cast<const Real *>(p.buf_a);
    const auto *d_off = static_cast<const OffT *>(p.d_sparse_off);
    auto *d_val = static_cast<Real *>(p.d_sparse_val);
    const size_t x_elems = static_cast<size_t>(p.x_elements);
    Kokkos::parallel_for("pm_rocfft_gather_sparse", PmFftRange(exec, 0, total_recv),
        KOKKOS_LAMBDA(int k) {
            const size_t idx = static_cast<size_t>(d_off[k]);
            d_val[k] = (idx < x_elems) ? slab[idx] : static_cast<Real>(0);
        });
}

template<class Real, class OffT>
static void pm_rocfft_eval_stencil_device(const PmFftExec &exec, int eval_mode,
                                          const int halo_slot_to_recv_idx[4], int total_recv,
                                          double fac, double diag_prefac, double offdiag_prefac)
{
    const auto &p = pm_rocfft;
    if(total_recv <= 0) {return;}
    const auto *pot_grid = static_cast<const Real *>(p.buf_a);
    const auto *halo_base = static_cast<const Real *>(p.d_halo_recv);
    const auto *d_off = static_cast<const OffT *>(p.d_sparse_off);
    auto *out_all = static_cast<Real *>(p.d_send_multi);
    const int grid = p.grid;
    const int grid2 = 2 * (grid / 2 + 1);
    const int half = grid / 2;
    const int nx = static_cast<int>(p.nx);
    const size_t half_slab_elems = static_cast<size_t>(half) * static_cast<size_t>(half);
    const int stride = (eval_mode == GPU_PM_EVAL_FUSED9) ? 9 : ((eval_mode == GPU_PM_EVAL_TIDAL6) ? 6 : 3);
    const int hs0 = halo_slot_to_recv_idx[0];
    const int hs1 = halo_slot_to_recv_idx[1];
    const int hs2 = halo_slot_to_recv_idx[2];
    const int hs3 = halo_slot_to_recv_idx[3];

    Kokkos::parallel_for("pm_rocfft_eval_stencil", PmFftRange(exec, 0, total_recv),
        KOKKOS_LAMBDA(int k) {
            const uint64_t off = static_cast<uint64_t>(d_off[k]);
            const int z = static_cast<int>(off % static_cast<uint64_t>(grid2));
            const uint64_t tmp = off / static_cast<uint64_t>(grid2);
            const int y = static_cast<int>(tmp % static_cast<uint64_t>(grid));
            const int lx = static_cast<int>(tmp / static_cast<uint64_t>(grid));

            auto pot = [&](int dx, int yy, int zz) -> Real {
                const int lxn = lx + dx;
                if(lxn >= 0 && lxn < nx) {
                    return pot_grid[static_cast<size_t>(grid2)
                                    * (static_cast<size_t>(grid) * static_cast<size_t>(lxn) + static_cast<size_t>(yy))
                                    + static_cast<size_t>(zz)];
                }
                const int ridx = (lxn == -2) ? hs0 : (lxn == -1) ? hs1 : (lxn == nx) ? hs2 : hs3;
                return halo_base[static_cast<size_t>(ridx) * half_slab_elems
                                 + static_cast<size_t>(yy) * static_cast<size_t>(half)
                                 + static_cast<size_t>(zz)];
            };

            Real *out = out_all + static_cast<size_t>(k) * static_cast<size_t>(stride);
            int c = 0;
            if(eval_mode == GPU_PM_EVAL_FORCE3 || eval_mode == GPU_PM_EVAL_FUSED9) {
                out[0] = pm_nonperiodic_stencil_force4_t(pot(-1, y, z), pot(1, y, z), pot(-2, y, z), pot(2, y, z), fac);
                out[1] = pm_nonperiodic_stencil_force4_t(pot(0, y - 1, z), pot(0, y + 1, z), pot(0, y - 2, z), pot(0, y + 2, z), fac);
                out[2] = pm_nonperiodic_stencil_force4_t(pot(0, y, z - 1), pot(0, y, z + 1), pot(0, y, z - 2), pot(0, y, z + 2), fac);
                c = 3;
            }
            if(eval_mode == GPU_PM_EVAL_TIDAL6 || eval_mode == GPU_PM_EVAL_FUSED9) {
                const Real p0 = pot(0, y, z);
                out[c + 0] = pm_nonperiodic_stencil_tidal_diag_t(pot(-1, y, z), pot(1, y, z), p0, diag_prefac);
                out[c + 1] = pm_nonperiodic_stencil_tidal_offdiag_t(pot(-1, y - 1, z), pot(1, y + 1, z),
                                                                    pot(1, y - 1, z), pot(-1, y + 1, z), offdiag_prefac);
                out[c + 2] = pm_nonperiodic_stencil_tidal_offdiag_t(pot(-1, y, z - 1), pot(1, y, z + 1),
                                                                    pot(-1, y, z + 1), pot(1, y, z - 1), offdiag_prefac);
                out[c + 3] = pm_nonperiodic_stencil_tidal_diag_t(pot(0, y - 1, z), pot(0, y + 1, z), p0, diag_prefac);
                out[c + 4] = pm_nonperiodic_stencil_tidal_offdiag_t(pot(0, y - 1, z - 1), pot(0, y + 1, z + 1),
                                                                    pot(0, y - 1, z + 1), pot(0, y + 1, z - 1), offdiag_prefac);
                out[c + 5] = pm_nonperiodic_stencil_tidal_diag_t(pot(0, y, z - 1), pot(0, y, z + 1), p0, diag_prefac);
            }
        });
}

template<class Real, bool ToContigY>
static void pm_rocfft_yz_transpose(const PmFftExec &exec)
{
    const auto &p = pm_rocfft;
    if(p.nx_active <= 0) {return;}
    using Complex = PmFftComplex<Real>;
    using TeamPolicy = Kokkos::TeamPolicy<PmFftExec>;
    using Scratch = Kokkos::View<Complex *, typename PmFftExec::scratch_memory_space, Kokkos::MemoryUnmanaged>;
    constexpr int tile_width = 16;
    constexpr int tile_pitch = tile_width + 1;
    const int grid = p.grid;
    const int nz = grid / 2 + 1;
    const int nx_act = static_cast<int>(p.nx_active);
    const int y_tiles = (grid + tile_width - 1) / tile_width;
    const int z_tiles = (nz + tile_width - 1) / tile_width;
    const int n_teams = nx_act * y_tiles * z_tiles;
    auto *slab_yz = static_cast<Complex *>(p.buf_a);
    auto *slab_zy = static_cast<Complex *>(p.buf_b);
    const size_t shmem = Scratch::shmem_size(tile_width * tile_pitch);
    Kokkos::parallel_for(ToContigY ? "pm_rocfft_yz_to_contig_y" : "pm_rocfft_yz_from_contig_y",
        TeamPolicy(exec, n_teams, tile_width * tile_width).set_scratch_size(0, Kokkos::PerTeam(shmem)),
        KOKKOS_LAMBDA(const typename TeamPolicy::member_type &team) {
            Scratch tile(team.team_scratch(0), tile_width * tile_pitch);
            const int l = team.league_rank();
            const int tz = l % z_tiles;
            const int ty = (l / z_tiles) % y_tiles;
            const int x  = l / (z_tiles * y_tiles);
            const int y0 = ty * tile_width, z0 = tz * tile_width;
            const int y_base = x * grid, z_base = x * nz;
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, tile_width * tile_width), [&](int i) {
                const int row = i / tile_width, col = i % tile_width;
                const int y = y0 + (ToContigY ? row : col);
                const int z = z0 + (ToContigY ? col : row);
                if(y < grid && z < nz) {
                    if constexpr(ToContigY) {
                        tile(row * tile_pitch + col) = slab_yz[static_cast<size_t>(y_base + y) * nz + z];
                    } else {
                        tile(row * tile_pitch + col) = slab_zy[static_cast<size_t>(z_base + z) * grid + y];
                    }
                }
            });
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, tile_width * tile_width), [&](int i) {
                const int row = i / tile_width, col = i % tile_width;
                const int y = y0 + (ToContigY ? col : row);
                const int z = z0 + (ToContigY ? row : col);
                if(y < grid && z < nz) {
                    if constexpr(ToContigY) {
                        slab_zy[static_cast<size_t>(z_base + z) * grid + y] = tile(col * tile_pitch + row);
                    } else {
                        slab_yz[static_cast<size_t>(y_base + y) * nz + z] = tile(col * tile_pitch + row);
                    }
                }
            });
        });
}

template<class Real>
static void pm_rocfft_run_core(void *density, int id, const PmFftExec &exec, GpuPmFftTimes &times,
                               bool do_upload, bool do_download, bool have_upload_event = false)
{
    auto &p = pm_rocfft;
    const auto stream = exec.hip_stream();
    if(do_upload) {
        pm_rocfft_copy(pm_density_upload, p.buf_a, density, p.x_active_elements, hipMemcpyHostToDevice, stream);
    }
    if(p.x_active_elements > 0) {
        pm_rocfft_mark(p.stage_start[pm_forward_local], stream);
        // The separable Y-Z transform keeps the same unnormalized scaling and padded slab layout.
        // Transpose [x,y,z] -> [x,z,y] into free buf_b for one batched unit-stride Y FFT.
        pm_rocfft_execute(pm_z_forward, p.buf_a);
        pm_rocfft_yz_transpose<Real, true>(exec);
        pm_rocfft_execute(pm_y_forward, p.buf_b);
        pm_rocfft_yz_transpose<Real, false>(exec);
        pm_rocfft_x_permute<Real, true>(exec);
        pm_rocfft_mark(p.stage_end[pm_forward_local], stream);
    }
    pm_rocfft_exchange(true, stream, times);
    pm_rocfft_mark(p.stage_start[pm_transposed_local], stream);
    pm_rocfft_y_permute<Real, true>(exec);
    pm_rocfft_execute(pm_x_forward, p.buf_b);
    pm_rocfft_multiply<Real>(exec, id);
    pm_rocfft_execute(pm_x_inverse, p.buf_b);
    pm_rocfft_y_permute<Real, false>(exec);
    pm_rocfft_mark(p.stage_end[pm_transposed_local], stream);
    pm_rocfft_exchange(false, stream, times);
    // Reverse exchange receives into B, the x-side wire buffer.
    if(p.x_active_elements > 0) {
        pm_rocfft_mark(p.stage_start[pm_inverse_local], stream);
        pm_rocfft_x_permute<Real, false>(exec);
        pm_rocfft_yz_transpose<Real, true>(exec);
        pm_rocfft_execute(pm_y_inverse, p.buf_b);
        pm_rocfft_yz_transpose<Real, false>(exec);
        pm_rocfft_execute(pm_z_inverse, p.buf_a);
        pm_rocfft_mark(p.stage_end[pm_inverse_local], stream);
    }
    if(do_download) {
        pm_rocfft_copy(pm_potential_download, density, p.buf_a, p.x_active_elements, hipMemcpyDeviceToHost, stream);
    }
    pm_rocfft_require(hipStreamSynchronize(stream) == hipSuccess,
                      do_download ? "potential download" : "inverse slab complete");
    p.recv_pin_inflight = false;
    if(ThisTask == 0) {
        /* Pipelined !direct exchange does not record pm_forward/reverse send/recv HIP events (timed in times.mpi_a2a). */
        const bool active[pm_stage_count] = {(do_upload && p.x_active_elements > 0) || have_upload_event,
                                             false, false, false, false,
                                             do_download && p.x_active_elements > 0,
                                             p.x_active_elements > 0, p.y_elements > 0, p.x_active_elements > 0};
        for(int i = 0; i < pm_stage_count; ++i) {
            if(!active[i] || !p.stage_start[i]) {continue;}
            float ms = 0;
            pm_rocfft_require(hipEventElapsedTime(&ms, p.stage_start[i], p.stage_end[i]) == hipSuccess, "stage timing");
            if(i >= pm_forward_local) {times.fft_kern += 0.001 * ms;}
            else if(i == pm_density_upload || i == pm_forward_recv || i == pm_reverse_recv) {times.h2d += 0.001 * ms;}
            else {times.d2h += 0.001 * ms;}
        }
    }
}

/* Collective setup & Green's function preparation shared by legacy host-slab and sparse device-slab paths.
 * Ordering invariant: prepare_green runs HERE using buf_a as temporary scratch BEFORE any density is
 * placed into buf_a. On return == 1, p.in_use is true on every rank. */
static int pm_rocfft_ensure_ready(const GpuPmFftGeometry &g, const void *green, size_t real_bytes,
                                  int id, uint64_t generation, const PmFftExec &exec, GpuPmFftTimes &times)
{
    auto &p = pm_rocfft;
#if defined(CRAY_MPICH_VERSION)
    /* Cray MPICH 9.1.0 GTL GPU-IPC Alltoall triggers intermittent S291 HSA faults on intra-node
     * device FFT slabs; use hybrid inter-node GPU-Direct RDMA + intra-node pinned XPMEM staging
     * whenever GPU-Direct is enabled, falling back to full pinned staging otherwise. */
    const bool direct = false;
    const bool hybrid_direct = (gizmo_mpi_gpu_direct_enabled() != 0 && gizmo_use_intranode_xpmem_pin() != 0);
#else
    const bool direct = gizmo_mpi_gpu_direct_enabled() != 0;
    const bool hybrid_direct = false;
#endif
    times = {};
    const double start = ThisTask == 0 ? MPI_Wtime() : 0;
    double phase[pm_init_phase_count] = {};
    auto prepare_green = [&]() {
        if(!p.y_elements || (p.green_current[id] && p.green_generation[id] == generation)) {return true;}
        const double green_start = MPI_Wtime();
        const bool ok = real_bytes == sizeof(double) ? pm_rocfft_prepare_green<double>(green, id, generation, exec)
                                                    : pm_rocfft_prepare_green<float>(green, id, generation, exec);
        phase[pm_init_green] += MPI_Wtime() - green_start;
        return ok;
    };

    int device = -1, ready = 0;
    const bool half_grid = (g.half_grid_nonperiodic != 0) && (g.grid >= 2) && ((g.grid & 1) == 0);
    const bool eligible = g.grid > 0 && g.x_counts && g.x_starts && g.y_slabs && id >= 0 && id < 4
                       && (real_bytes == sizeof(float) || real_bytes == sizeof(double))
                       && !gizmo_gpu_default_space_is_host() && hipGetDevice(&device) == hipSuccess;
    const bool pool_matches = eligible && p.ready && p.grid == g.grid && p.device == device
                           && p.real_bytes == real_bytes && p.direct == direct && p.hybrid_direct == hybrid_direct && p.half_grid == half_grid
                           && p.nx == g.nx && p.x_first == g.x_first && p.ny == g.ny && p.y_first == g.y_first;
    try {
        if(pool_matches) {
            p.in_use = true;
            ready = prepare_green();
        }
    } catch(...) {
        ready = 0;
    }
    // Pool trims can be rank-local. Only the collective decision can enter cache setup.
    int ready_all = pm_rocfft_collect(ready, MPI_MIN);
    if(ready_all && ThisTask == 0 && phase[pm_init_green] > 0.0) {
        times.setup_s += phase[pm_init_green];
    }
    if(!ready_all) {
        uint64_t blob_bytes = 0;
        int variants = 0;
        const size_t nz = g.grid / 2 + 1;
        const size_t plane_elements = 2 * nz * g.grid;
        const bool can_build = eligible && g.nx >= 0 && g.nx <= g.grid && g.ny >= 0 && g.ny <= g.grid
                            && plane_elements <= INT_MAX && plane_elements * std::max(g.nx, g.ny) <= INT_MAX;
        if(pm_rocfft_collect(can_build && (!pool_matches || ready), MPI_MIN)) {
            if(!pool_matches) {
                pm_rocfft_release_pool();
                p.grid = g.grid;   // Make plans from leader warmup visible to pool cleanup.
                p.in_use = true;  // The allocator may ask the PM pool to trim under pressure.
            }
            pm_rocfft_choose_cache_mode(device);
            const rocfft_precision precision = real_bytes == sizeof(double) ? rocfft_precision_double : rocfft_precision_single;
            if(pm_rocfft_cache_mode == PmRocfftCacheMode::memory
               && (pm_rocfft_seeded_grid != g.grid || pm_rocfft_seeded_real_bytes != real_bytes
                   || pm_rocfft_seeded_half_grid != half_grid)) {
                const bool seeded = pm_rocfft_seed_cache(g, precision, half_grid, phase, blob_bytes, variants);
                if(seeded) {
                    pm_rocfft_seeded_grid = g.grid;
                    pm_rocfft_seeded_real_bytes = real_bytes;
                    pm_rocfft_seeded_half_grid = half_grid;
                } else {
                    // Restore packaged ROCm system cache access before local fallback planning.
                    if(!pool_matches && pm_rocfft_initialized) {
                        pm_rocfft_release_pool();
                        p.grid = g.grid;
                        p.in_use = true;
                        (void) rocfft_cleanup();
                        pm_rocfft_initialized = false;
                        pm_rocfft_seeded_grid = 0;
                        pm_rocfft_seeded_real_bytes = 0;
                        pm_rocfft_seeded_half_grid = false;
                    }
                    pm_rocfft_restore_cache_env();
                    pm_rocfft_cache_mode = PmRocfftCacheMode::local;
                }
            }
            if(!pool_matches) {
                try {
                    if(pm_rocfft_setup_library(phase[pm_init_setup])) {
                        const double plans_start = MPI_Wtime();
                        const ptrdiff_t nx_act = pm_rocfft_active_nx(g.nx, g.x_first, g.grid, half_grid);
                        const bool plans_ok = pm_rocfft_make_plans(p.plans, precision, g.grid,
                                                                  static_cast<size_t>(nx_act) * (size_t) g.grid,
                                                                  static_cast<size_t>(nx_act) * nz, g.ny * nz);
                        phase[pm_init_plans] += MPI_Wtime() - plans_start;
                        if(plans_ok) {
                            const double pool_start = MPI_Wtime();
                            p.ready = pm_rocfft_setup_pool(g, real_bytes, device, direct, hybrid_direct, half_grid, exec.hip_stream());
                            phase[pm_init_pool] += MPI_Wtime() - pool_start;
                            if(p.ready) {ready = prepare_green();}
                        }
                    }
                } catch(...) {
                    ready = 0;
                }
            }
        } else {
            ready = 0;
        }
        if(!ready) {
            (void) hipStreamSynchronize(exec.hip_stream());
            (void) hipGetLastError();
        }
        ready_all = pm_rocfft_collect(ready, MPI_MIN);
        if(ThisTask == 0) {times.setup_s += MPI_Wtime() - start;}
        if(!ready_all) {
            pm_rocfft_release_pool();
            return 0;
        }
        double max_phase[pm_init_phase_count] = {};
        pm_rocfft_require(MPI_Reduce(phase, max_phase, pm_init_phase_count, MPI_DOUBLE, MPI_MAX, 0,
                                     MPI_COMM_WORLD) == MPI_SUCCESS, "setup timing");
        if(ThisTask == 0) {
            const int seeded = pm_rocfft_seeded_grid == g.grid && pm_rocfft_seeded_real_bytes == real_bytes
                            && pm_rocfft_seeded_half_grid == half_grid;
            printf("..pm_rocfft_init (rank max s): setup=%.3f plans=%.3f bcast=%.3f pool=%.3f green=%.3f | seeded=%d blob_B=%llu variants=%d\n",
                   max_phase[pm_init_setup], max_phase[pm_init_plans], max_phase[pm_init_bcast],
                   max_phase[pm_init_pool], max_phase[pm_init_green], seeded,
                   static_cast<unsigned long long>(blob_bytes), variants);
        }
    }
    return 1;
}

} // namespace

int gpu_pm_nonperiodic_rocfft_available() {return 1;}

int gpu_pm_nonperiodic_convolve_rocfft(const GpuPmFftGeometry &g, void *density, const void *green,
                                      size_t real_bytes, int id, uint64_t generation, GpuPmFftTimes &times)
{
    auto &p = pm_rocfft;
    const PmFftExec exec;
    if(!pm_rocfft_ensure_ready(g, green, real_bytes, id, generation, exec, times)) {return 0;}
    try {
        if(real_bytes == sizeof(double)) {pm_rocfft_run_core<double>(density, id, exec, times, true, true);}
        else {pm_rocfft_run_core<float>(density, id, exec, times, true, true);}
    } catch(...) {
        pm_rocfft_require(false, "device kernels");
    }
    p.slab_resident = false;
    p.in_use = false;
    return 1;
}

int gpu_pm_nonperiodic_rocfft_convolve_sparse(const GpuPmFftGeometry &g,
                                              const void *import_slab_off, size_t offset_bytes,
                                              const void *import_buf, int total_recv,
                                              const int *recv_counts, const int *recv_displs, int ptask,
                                              const void *green, size_t real_bytes,
                                              int kernel_id, uint64_t generation, GpuPmFftTimes &times)
{
    auto &p = pm_rocfft;
    const PmFftExec exec;
    if(!pm_rocfft_ensure_ready(g, green, real_bytes, kernel_id, generation, exec, times)) {return 0;}

    /* Ordering invariant: pm_rocfft_ensure_ready already ran prepare_green (which uses buf_a as scratch).
     * Now reserve sparse device+pinned staging collectively before touching buf_a. */
    const bool valid_args = (total_recv >= 0)
        && (offset_bytes == sizeof(uint32_t) || offset_bytes == sizeof(uint64_t))
        && (total_recv == 0 || (import_slab_off && import_buf))
        && (NTask <= 1 || (recv_counts && recv_displs && ptask >= 0 && ptask < 30));
    const size_t off_bytes = valid_args ? static_cast<size_t>(total_recv) * offset_bytes : 0;
    const size_t val_bytes = valid_args ? static_cast<size_t>(total_recv) * real_bytes : 0;
    const size_t off_aligned = (off_bytes + 15ULL) & ~15ULL;
    const size_t pin_need = off_aligned + val_bytes;
    int sparse_ok = valid_args
        && pm_rocfft_grow_dev(p.d_sparse_off, p.d_sparse_off_cap, off_bytes, "pm_rocfft_sp_off")
        && pm_rocfft_grow_dev(p.d_sparse_val, p.d_sparse_val_cap, val_bytes, "pm_rocfft_sp_val")
        && pm_rocfft_grow_pin(p.h_sparse_pin, p.h_sparse_pin_cap, pin_need, "pm_rocfft_sp_pin") ? 1 : 0;
    if(!pm_rocfft_collect(sparse_ok, MPI_MIN)) {
        p.slab_resident = false;
        p.in_use = false;
        return 0;
    }

    try {
        const auto stream = exec.hip_stream();
        const bool track_sparse_evt = (ThisTask == 0 && p.stage_start[pm_density_upload] && p.stage_end[pm_density_upload]);
        if(track_sparse_evt) {pm_rocfft_mark(p.stage_start[pm_density_upload], stream);}
        if(p.x_active_elements > 0) {
            pm_rocfft_require(hipMemsetAsync(p.buf_a, 0, static_cast<size_t>(p.x_active_elements) * p.real_bytes, stream) == hipSuccess,
                              "sparse density slab zero");
        }
        if(total_recv > 0) {
            char *pin_base = static_cast<char *>(p.h_sparse_pin);
            memcpy(pin_base, import_slab_off, off_bytes);
            memcpy(pin_base + off_aligned, import_buf, val_bytes);
            pm_rocfft_require(hipMemcpyAsync(p.d_sparse_off, pin_base, off_bytes, hipMemcpyHostToDevice, stream) == hipSuccess,
                              "sparse offset upload");
            pm_rocfft_require(hipMemcpyAsync(p.d_sparse_val, pin_base + off_aligned, val_bytes, hipMemcpyHostToDevice, stream) == hipSuccess,
                              "sparse value upload");
        }
        if(total_recv > 0) {
            if(real_bytes == sizeof(double)) {
                if(offset_bytes == sizeof(uint32_t)) {
                    pm_rocfft_scatter_sparse_device<double, uint32_t>(exec, recv_counts, recv_displs, ptask, total_recv);
                } else {
                    pm_rocfft_scatter_sparse_device<double, uint64_t>(exec, recv_counts, recv_displs, ptask, total_recv);
                }
            } else {
                if(offset_bytes == sizeof(uint32_t)) {
                    pm_rocfft_scatter_sparse_device<float, uint32_t>(exec, recv_counts, recv_displs, ptask, total_recv);
                } else {
                    pm_rocfft_scatter_sparse_device<float, uint64_t>(exec, recv_counts, recv_displs, ptask, total_recv);
                }
            }
        }
        if(track_sparse_evt) {pm_rocfft_mark(p.stage_end[pm_density_upload], stream);}

        if(real_bytes == sizeof(double)) {pm_rocfft_run_core<double>(nullptr, kernel_id, exec, times, false, false, track_sparse_evt);}
        else {pm_rocfft_run_core<float>(nullptr, kernel_id, exec, times, false, false, track_sparse_evt);}
    } catch(...) {
        pm_rocfft_require(false, "sparse convolve device kernels");
    }

    p.sparse_count = total_recv;
    p.sparse_off_bytes = offset_bytes;
    p.slab_resident = true;
    /* Keep p.in_use = true until gpu_pm_nonperiodic_rocfft_release_slab() so pool trims cannot reclaim buf_a. */
    return 1;
}

int gpu_pm_nonperiodic_rocfft_reserve_eval(int n_owned_packed, int n_recv_slots, int total_recv, int stride)
{
    auto &p = pm_rocfft;
    if(!p.slab_resident || !p.ready || total_recv < 0 || total_recv != p.sparse_count || stride <= 0) {return 0;}
    const size_t half = static_cast<size_t>(p.grid / 2);
    const size_t half_slab_bytes = half * half * p.real_bytes;
    const size_t hsend_bytes = (n_owned_packed > 0) ? static_cast<size_t>(n_owned_packed) * half_slab_bytes : 0;
    const size_t hrecv_bytes = (n_recv_slots > 0) ? static_cast<size_t>(n_recv_slots) * half_slab_bytes : 0;
    const size_t sm_bytes = (total_recv > 0) ? static_cast<size_t>(total_recv) * static_cast<size_t>(stride) * p.real_bytes : 0;
    const size_t pin_need = std::max(sm_bytes, std::max(hsend_bytes, hrecv_bytes));
    return pm_rocfft_grow_dev(p.d_halo_send, p.d_halo_send_cap, hsend_bytes, "pm_rocfft_hsend")
        && pm_rocfft_grow_dev(p.d_halo_recv, p.d_halo_recv_cap, hrecv_bytes, "pm_rocfft_hrecv")
        && pm_rocfft_grow_dev(p.d_send_multi, p.d_send_multi_cap, sm_bytes, "pm_rocfft_smulti")
        && pm_rocfft_grow_pin(p.h_sparse_pin, p.h_sparse_pin_cap, pin_need, "pm_rocfft_sp_pin") ? 1 : 0;
}

int gpu_pm_nonperiodic_rocfft_gather_sparse(void *out_buf, int total_recv, GpuPmFftTimes &times)
{
    auto &p = pm_rocfft;
    if(!p.slab_resident || !p.ready || total_recv != p.sparse_count) {return 0;}
    if(total_recv == 0) {return 1;}
    if(!out_buf) {return 0;}
    const size_t val_bytes = static_cast<size_t>(total_recv) * p.real_bytes;
    const PmFftExec exec;
    const auto stream = exec.hip_stream();
    const double t0 = (ThisTask == 0) ? MPI_Wtime() : 0.0;
    if(p.real_bytes == sizeof(double)) {
        if(p.sparse_off_bytes == sizeof(uint32_t)) {pm_rocfft_gather_sparse_device<double, uint32_t>(exec, total_recv);}
        else {pm_rocfft_gather_sparse_device<double, uint64_t>(exec, total_recv);}
    } else {
        if(p.sparse_off_bytes == sizeof(uint32_t)) {pm_rocfft_gather_sparse_device<float, uint32_t>(exec, total_recv);}
        else {pm_rocfft_gather_sparse_device<float, uint64_t>(exec, total_recv);}
    }
    pm_rocfft_require(hipMemcpyAsync(p.h_sparse_pin, p.d_sparse_val, val_bytes, hipMemcpyDeviceToHost, stream) == hipSuccess,
                      "sparse potential gather D2H");
    pm_rocfft_require(hipStreamSynchronize(stream) == hipSuccess, "sparse potential gather sync");
    memcpy(out_buf, p.h_sparse_pin, val_bytes);
    if(ThisTask == 0) {times.d2h += MPI_Wtime() - t0;}
    return 1;
}

int gpu_pm_nonperiodic_rocfft_pack_halos(const int *owned_slab_lx, int n_owned_packed,
                                         void *halo_send_buf, GpuPmFftTimes &times,
                                         bool dst_is_pinned)
{
    auto &p = pm_rocfft;
    if(!p.slab_resident || !p.ready) {return 0;}
    if(n_owned_packed <= 0) {return 1;}
    if(!owned_slab_lx || !halo_send_buf) {return 0;}
    const int grid = p.grid;
    const int grid2 = 2 * (grid / 2 + 1);
    const int half = grid / 2;
    const size_t half_slab_elems = static_cast<size_t>(half) * static_cast<size_t>(half);
    const size_t total_elems = static_cast<size_t>(n_owned_packed) * half_slab_elems;
    const size_t total_bytes = total_elems * p.real_bytes;
    if(total_bytes > p.d_halo_send_cap || (!dst_is_pinned && total_bytes > p.h_sparse_pin_cap)) {return 0;}

    const PmFftExec exec;
    const auto stream = exec.hip_stream();
    const double t0 = (ThisTask == 0) ? MPI_Wtime() : 0.0;
    for(int pslot = 0; pslot < n_owned_packed; ++pslot) {
        const int lx = owned_slab_lx[pslot];
        const size_t dst_off = static_cast<size_t>(pslot) * half_slab_elems;
        if(p.real_bytes == sizeof(double)) {
            const auto *src_slab = static_cast<const double *>(p.buf_a) + static_cast<size_t>(lx) * static_cast<size_t>(grid) * static_cast<size_t>(grid2);
            auto *dst = static_cast<double *>(p.d_halo_send) + dst_off;
            Kokkos::parallel_for("pm_rocfft_pack_halo_f64", PmFftRange(exec, 0, static_cast<int>(half_slab_elems)),
                KOKKOS_LAMBDA(int idx) {
                    const int y = idx / half;
                    const int z = idx - y * half;
                    dst[idx] = src_slab[static_cast<size_t>(y) * static_cast<size_t>(grid2) + static_cast<size_t>(z)];
                });
        } else {
            const auto *src_slab = static_cast<const float *>(p.buf_a) + static_cast<size_t>(lx) * static_cast<size_t>(grid) * static_cast<size_t>(grid2);
            auto *dst = static_cast<float *>(p.d_halo_send) + dst_off;
            Kokkos::parallel_for("pm_rocfft_pack_halo_f32", PmFftRange(exec, 0, static_cast<int>(half_slab_elems)),
                KOKKOS_LAMBDA(int idx) {
                    const int y = idx / half;
                    const int z = idx - y * half;
                    dst[idx] = src_slab[static_cast<size_t>(y) * static_cast<size_t>(grid2) + static_cast<size_t>(z)];
                });
        }
    }
    if(dst_is_pinned) {
        pm_rocfft_require(hipMemcpyAsync(halo_send_buf, p.d_halo_send, total_bytes, hipMemcpyDeviceToHost, stream) == hipSuccess,
                          "halo pack D2H direct");
        pm_rocfft_require(hipStreamSynchronize(stream) == hipSuccess, "halo pack sync");
    } else {
        pm_rocfft_require(hipMemcpyAsync(p.h_sparse_pin, p.d_halo_send, total_bytes, hipMemcpyDeviceToHost, stream) == hipSuccess,
                          "halo pack D2H");
        pm_rocfft_require(hipStreamSynchronize(stream) == hipSuccess, "halo pack sync");
        memcpy(halo_send_buf, p.h_sparse_pin, total_bytes);
    }
    if(ThisTask == 0) {times.d2h += MPI_Wtime() - t0;}
    return 1;
}

int gpu_pm_nonperiodic_rocfft_eval_stencil(int eval_mode,
                                           const int halo_slot_to_recv_idx[4], int n_recv_slots,
                                           const void *halo_recv_buf, int total_recv,
                                           double fac, double diag_prefac, double offdiag_prefac,
                                           void *send_multi_out, GpuPmFftTimes &times,
                                           bool halo_is_pinned, bool send_is_pinned)
{
    auto &p = pm_rocfft;
    if(!p.slab_resident || !p.ready || total_recv != p.sparse_count) {return 0;}
    if(total_recv <= 0) {return 1;}
    if(!send_multi_out) {return 0;}
    const int stride = (eval_mode == GPU_PM_EVAL_FUSED9) ? 9 : ((eval_mode == GPU_PM_EVAL_TIDAL6) ? 6 : 3);
    const size_t half = static_cast<size_t>(p.grid / 2);
    const size_t hrecv_bytes = (n_recv_slots > 0) ? static_cast<size_t>(n_recv_slots) * half * half * p.real_bytes : 0;
    const size_t sm_bytes = static_cast<size_t>(total_recv) * static_cast<size_t>(stride) * p.real_bytes;
    const size_t pin_need = std::max(halo_is_pinned ? 0u : hrecv_bytes, send_is_pinned ? 0u : sm_bytes);
    if(hrecv_bytes > p.d_halo_recv_cap || sm_bytes > p.d_send_multi_cap
       || pin_need > p.h_sparse_pin_cap) {return 0;}

    const PmFftExec exec;
    const auto stream = exec.hip_stream();
    if(n_recv_slots > 0) {
        const double t_h0 = (ThisTask == 0) ? MPI_Wtime() : 0.0;
        if(halo_is_pinned) {
            pm_rocfft_require(hipMemcpyAsync(p.d_halo_recv, halo_recv_buf, hrecv_bytes, hipMemcpyHostToDevice, stream) == hipSuccess,
                              "halo recv H2D direct");
        } else {
            memcpy(p.h_sparse_pin, halo_recv_buf, hrecv_bytes);
            pm_rocfft_require(hipMemcpyAsync(p.d_halo_recv, p.h_sparse_pin, hrecv_bytes, hipMemcpyHostToDevice, stream) == hipSuccess,
                              "halo recv H2D");
        }
        /* Stream order on `stream` guarantees H2D finishes before the stencil kernel and D2H below. */
        if(ThisTask == 0) {times.h2d += MPI_Wtime() - t_h0;}
    }

    const double t_k0 = (ThisTask == 0) ? MPI_Wtime() : 0.0;
    if(p.real_bytes == sizeof(double)) {
        if(p.sparse_off_bytes == sizeof(uint32_t)) {
            pm_rocfft_eval_stencil_device<double, uint32_t>(exec, eval_mode, halo_slot_to_recv_idx, total_recv,
                                                            fac, diag_prefac, offdiag_prefac);
        } else {
            pm_rocfft_eval_stencil_device<double, uint64_t>(exec, eval_mode, halo_slot_to_recv_idx, total_recv,
                                                            fac, diag_prefac, offdiag_prefac);
        }
    } else {
        if(p.sparse_off_bytes == sizeof(uint32_t)) {
            pm_rocfft_eval_stencil_device<float, uint32_t>(exec, eval_mode, halo_slot_to_recv_idx, total_recv,
                                                           fac, diag_prefac, offdiag_prefac);
        } else {
            pm_rocfft_eval_stencil_device<float, uint64_t>(exec, eval_mode, halo_slot_to_recv_idx, total_recv,
                                                           fac, diag_prefac, offdiag_prefac);
        }
    }
    if(send_is_pinned) {
        pm_rocfft_require(hipMemcpyAsync(send_multi_out, p.d_send_multi, sm_bytes, hipMemcpyDeviceToHost, stream) == hipSuccess,
                          "stencil send_multi D2H direct");
        pm_rocfft_require(hipStreamSynchronize(stream) == hipSuccess, "stencil send_multi sync");
    } else {
        pm_rocfft_require(hipMemcpyAsync(p.h_sparse_pin, p.d_send_multi, sm_bytes, hipMemcpyDeviceToHost, stream) == hipSuccess,
                          "stencil send_multi D2H");
        pm_rocfft_require(hipStreamSynchronize(stream) == hipSuccess, "stencil send_multi sync");
        memcpy(send_multi_out, p.h_sparse_pin, sm_bytes);
    }
    if(ThisTask == 0) {times.d2h += MPI_Wtime() - t_k0;}
    return 1;
}

int gpu_pm_nonperiodic_rocfft_download_slab(void *dst_rhogrid, GpuPmFftTimes &times)
{
    auto &p = pm_rocfft;
    if(!p.slab_resident || !p.ready || !dst_rhogrid) {return 0;}
    if(p.x_active_elements > 0) {
        const PmFftExec exec;
        const auto stream = exec.hip_stream();
        const double t0 = (ThisTask == 0) ? MPI_Wtime() : 0.0;
        pm_rocfft_require(hipMemcpyAsync(dst_rhogrid, p.buf_a, static_cast<size_t>(p.x_active_elements) * p.real_bytes,
                                         hipMemcpyDeviceToHost, stream) == hipSuccess, "slab fallback download");
        pm_rocfft_require(hipStreamSynchronize(stream) == hipSuccess, "slab fallback download sync");
        if(ThisTask == 0) {times.d2h += MPI_Wtime() - t0;}
    }
    return 1;
}

void gpu_pm_nonperiodic_rocfft_release_slab()
{
    auto &p = pm_rocfft;
    p.slab_resident = false;
    p.sparse_count = 0;
    p.in_use = false;
}
#else
int gpu_pm_nonperiodic_rocfft_available() {return 0;}

int gpu_pm_nonperiodic_convolve_rocfft(const GpuPmFftGeometry &, void *, const void *,
                                      size_t, int, uint64_t, GpuPmFftTimes &) {return 0;}

int gpu_pm_nonperiodic_rocfft_convolve_sparse(const GpuPmFftGeometry &, const void *, size_t,
                                              const void *, int, const int *, const int *, int,
                                              const void *, size_t, int, uint64_t, GpuPmFftTimes &) {return 0;}
int gpu_pm_nonperiodic_rocfft_reserve_eval(int, int, int, int) {return 0;}
int gpu_pm_nonperiodic_rocfft_gather_sparse(void *, int, GpuPmFftTimes &) {return 0;}
int gpu_pm_nonperiodic_rocfft_pack_halos(const int *, int, void *, GpuPmFftTimes &, bool) {return 0;}
int gpu_pm_nonperiodic_rocfft_eval_stencil(int, const int[4], int, const void *, int,
                                           double, double, double, void *, GpuPmFftTimes &, bool, bool) {return 0;}
int gpu_pm_nonperiodic_rocfft_download_slab(void *, GpuPmFftTimes &) {return 0;}
void gpu_pm_nonperiodic_rocfft_release_slab() {}
#endif

#if defined(PMGRID)
/* Avoid pulling <fftw3-mpi.h> into device-compiled TUs (hipcc/nvcc lack FFTW_INCL);
 * match gravity/myfftw3.h's fftw_real type definition directly. */
#ifdef DOUBLEPRECISION_FFTW
using pm_fftw_real = double;
#else
using pm_fftw_real = float;
#endif
#ifndef fftw_real
#define fftw_real pm_fftw_real
#endif

namespace {

struct PmMeshGeometry {
    int grid, grnr;
    double scale, boxsize, lower[3], upper[3];
    int low[3], width[3], wrap[3];

    KOKKOS_INLINE_FUNCTION bool particle(const particle_data &p, int cell[3], double frac[3], bool deposit) const
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        for(int d = 0; d < 3; ++d) {
            MyDouble x = p.Pos[d];
            double scaled;
            if(grnr < 0) {
                /* WRAP_POSITION_UNIFORM_BOX with the same MyDouble assignment as periodic PM. */
                double wrapped = x;
                while(wrapped >= boxsize) {wrapped -= boxsize;}
                while(wrapped < 0) {wrapped += boxsize;}
                x = wrapped;
                /* Periodic to_slab_fac is MyFloat, so preserve the original multiply's type. */
                scaled = (MyFloat) scale * x;
            } else {
                if(x < lower[d] || x >= upper[d]) {return false;}
                scaled = scale * (x - lower[d]);
            }
            if(!(scaled >= 0 && scaled <= grid)) {return false;}
            const int raw = (int) scaled;
            cell[d] = (grnr < 0 && raw == grid) ? 0 : raw;
            /* The periodic deposit subtracts the wrapped index; readout subtracts the raw one. */
            frac[d] = scaled - (deposit ? cell[d] : raw);
        }
        return true;
    }

    KOKKOS_INLINE_FUNCTION int corner(const int cell[3], int c) const
    {
        int offset = 0;
        for(int d = 0; d < 3; ++d) {
            const int x = cell[d] + ((c >> (2 - d)) & 1);
            const int j = (wrap[d] && x == grid) ? 0 : x - low[d] + wrap[d];
            offset = offset * width[d] + j;
        }
        return offset;
    }
};

struct PmCellExtent {
    using value_type = int[];
    const unsigned int value_count = 8;
    PmMeshGeometry geom;
    const particle_data *pp;

    KOKKOS_INLINE_FUNCTION void init(value_type v) const
    {
        for(int d = 0; d < 6; ++d) {v[d] = INT_MAX;}
        v[6] = v[7] = 0;
    }
    KOKKOS_INLINE_FUNCTION void join(value_type a, const value_type b) const
    {
        for(int d = 0; d < 6; ++d) {if(b[d] < a[d]) {a[d] = b[d];}}
        a[6] += b[6];
        a[7] |= b[7];
    }
    KOKKOS_INLINE_FUNCTION void operator()(int i, value_type v) const
    {
        int cell[3];
        double frac[3];
        if(!geom.particle(pp[i], cell, frac, true)) {
            if(geom.grnr < 0) {v[7] = 1;}
            return;
        }
        for(int d = 0; d < 3; ++d) {
            if(cell[d] < v[d]) {v[d] = cell[d];}
            if(-cell[d] < v[d + 3]) {v[d + 3] = -cell[d];}
        }
        ++v[6];
    }
};

struct PmRegionExtent {
    using value_type = double[];
    const unsigned int value_count = 12;
    const particle_data *pp;

    KOKKOS_INLINE_FUNCTION void init(value_type v) const
    {
        for(int j = 0; j < 12; ++j) {v[j] = 1.e36;}
    }
    KOKKOS_INLINE_FUNCTION void join(value_type a, const value_type b) const
    {
        for(int j = 0; j < 12; ++j) {if(b[j] < a[j]) {a[j] = b[j];}}
    }
    KOKKOS_INLINE_FUNCTION void operator()(int i, value_type v) const
    {
        int nreg = 1;
#ifdef PM_PLACEHIGHRESREGION
        if((1 << pp[i].Type) & PM_PLACEHIGHRESREGION) {nreg = 2;}
#endif
        for(int r = 0; r < nreg; ++r) {
            for(int d = 0; d < 3; ++d) {
                const double x = pp[i].Pos[d];
                if(x < v[6*r + d]) {v[6*r + d] = x;}
                if(-x < v[6*r + d + 3]) {v[6*r + d + 3] = -x;}
            }
        }
    }
};

using PmExec = Kokkos::DefaultExecutionSpace;
using PmSpace = PmExec::memory_space;

template<class T>
using PmDeviceView = Kokkos::View<T *, PmSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

template<class T>
using PmHostView = Kokkos::View<T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

template <class T>
KOKKOS_INLINE_FUNCTION void pm_add_readout(T &particle_value, double field_value)
{
#if defined(__CUDA_ARCH__)
    particle_value = __dadd_rn(particle_value, field_value);
#else
    particle_value += field_value;
#endif
}

/* Note: CIC density deposit accumulates in double (native hardware FP64 atomicAdd on both
 * AMD gfx90a and NVIDIA sm_100, eliminating software float CAS livelock on dense zoom cores)
 * and narrows to fftw_real at compaction time. */

struct GpuPmPool {
    void  *workspace = nullptr;
    size_t workspace_cap = 0;
    void  *field = nullptr;
    size_t field_cap = 0;
    void  *hot_ids = nullptr;
    size_t hot_ids_cap = 0;
    void  *host_idx = nullptr;
    size_t host_idx_cap = 0;
    bool   host_idx_pinned = false;
    void  *host_rho = nullptr;
    size_t host_rho_cap = 0;
    bool   host_rho_pinned = false;
    void  *batched_halo_send = nullptr;
    size_t batched_halo_send_cap = 0;
    bool   batched_halo_send_pinned = false;
    void  *batched_halo_recv = nullptr;
    size_t batched_halo_recv_cap = 0;
    bool   batched_halo_recv_pinned = false;
    void  *batched_send_multi = nullptr;
    size_t batched_send_multi_cap = 0;
    bool   batched_send_multi_pinned = false;
    void  *batched_recv_multi = nullptr;
    size_t batched_recv_multi_cap = 0;
    bool   batched_recv_multi_pinned = false;
    bool   batched_in_use = false;
    bool   in_use = false;
};

static GpuPmPool g_pm_pool;
static constexpr size_t GIZMO_PM_DEV_WORK_RETAIN_CAP  = 512ULL * 1024ULL * 1024ULL;
static constexpr size_t GIZMO_PM_DEV_FIELD_RETAIN_CAP = 128ULL * 1024ULL * 1024ULL;
static constexpr size_t GIZMO_PM_DEV_HOT_RETAIN_CAP   = 16ULL * 1024ULL * 1024ULL;
static constexpr size_t GIZMO_PM_HOST_RETAIN_CAP      = 128ULL * 1024ULL * 1024ULL;
static double g_pm_prep_phase[6] = {0, 0, 0, 0, 0, 0}; /* ext, dep, sort, d2h, exp, alloc */

static inline size_t pm_align16(size_t n) {return (n + 15ULL) & ~15ULL;}

static inline bool pm_checked_mul(size_t a, size_t b, size_t *out)
{
    if(a != 0 && b > SIZE_MAX / a) {return false;}
    *out = a * b;
    return true;
}

static inline bool pm_checked_add(size_t a, size_t b, size_t *out)
{
    if(b > SIZE_MAX - a) {return false;}
    *out = a + b;
    return true;
}

static void pm_free_host_buf(void *ptr, bool pinned)
{
    if(!ptr) {return;}
    if(pinned) {gizmo_gpu_free_pinned_host(ptr);}
    else {free(ptr);}
}

static void *pm_acquire_dev_buf(bool use_pool, void *&pool_ptr, size_t &pool_cap, size_t retain_cap,
                                size_t need, const char *label, bool &owns_out)
{
    owns_out = false;
    if(need == 0) {return nullptr;}
    if(use_pool && pool_ptr && pool_cap >= need) {return pool_ptr;}
    if(use_pool && need <= retain_cap) {
        if(pool_ptr) {
            gizmo_gpu_free_device(pool_ptr);
            pool_ptr = nullptr;
            pool_cap = 0;
        }
        void *p = gizmo_gpu_alloc_device(need, label);
        if(p) {
            pool_ptr = p;
            pool_cap = need;
            return p;
        }
        return nullptr;
    }
    void *p = gizmo_gpu_alloc_device(need, label);
    if(p) {owns_out = true;}
    return p;
}

static void *pm_acquire_host_buf(bool use_pool, void *&pool_ptr, size_t &pool_cap, bool &pool_pinned,
                                 size_t need, const char *label, bool &owns_out, bool &pinned_out)
{
    owns_out = false;
    pinned_out = false;
    if(need == 0) {return nullptr;}
    if(use_pool && pool_ptr && pool_cap >= need) {
        pinned_out = pool_pinned;
        return pool_ptr;
    }
    const bool allow_pin = !gizmo_gpu_default_space_is_host() && (need <= GIZMO_PM_HOST_RETAIN_CAP);
    if(use_pool && need <= GIZMO_PM_HOST_RETAIN_CAP) {
        if(pool_ptr) {
            pm_free_host_buf(pool_ptr, pool_pinned);
            pool_ptr = nullptr;
            pool_cap = 0;
            pool_pinned = false;
        }
        void *p = allow_pin ? gizmo_gpu_alloc_pinned_host(need, label) : nullptr;
        bool pin = (p != nullptr);
        if(!p) {p = malloc(need);}
        if(p) {
            pool_ptr = p;
            pool_cap = need;
            pool_pinned = pin;
            pinned_out = pin;
            return p;
        }
        return nullptr;
    }
    void *p = allow_pin ? gizmo_gpu_alloc_pinned_host(need, label) : nullptr;
    bool pin = (p != nullptr);
    if(!p) {p = malloc(need);}
    if(p) {
        owns_out = true;
        pinned_out = pin;
    }
    return p;
}

template <class KeyT>
struct PmSparsePair {
    KeyT key;
    int  corner;
};

KOKKOS_INLINE_FUNCTION static int pm_sparse_corner_id(uint64_t packed)
{
    return (int) (packed & 0xFFFFFFFFull);
}

template <class KeyT>
KOKKOS_INLINE_FUNCTION static int pm_sparse_corner_id(const PmSparsePair<KeyT> &item)
{
    return item.corner;
}

template <class KeyT>
static PmSparsePair<KeyT> *pm_sparse_radix_sort(PmSparsePair<KeyT> *a, PmSparsePair<KeyT> *b,
                                                int *hist, int n, int key_bits)
{
    constexpr int kTile = 256;
    const int n_tiles = (n + kTile - 1) / kTile;
    const int n_hist = 16 * n_tiles;
    PmSparsePair<KeyT> *src = a;
    PmSparsePair<KeyT> *dst = b;
    for(int shift = 0; shift < key_bits; shift += 4) {
        Kokkos::parallel_for("gpu_pm_radix_hist", Kokkos::RangePolicy<PmExec>(0, n_tiles),
            KOKKOS_LAMBDA(int t) {
                int c[16];
                for(int d = 0; d < 16; ++d) {c[d] = 0;}
                const int lo = t * kTile;
                const int hi = (lo + kTile < n) ? (lo + kTile) : n;
                for(int k = lo; k < hi; ++k) {
                    const int dig = (int)((src[k].key >> shift) & (KeyT) 15u);
                    ++c[dig];
                }
                for(int d = 0; d < 16; ++d) {hist[d * n_tiles + t] = c[d];}
            });
        Kokkos::parallel_scan("gpu_pm_radix_scan", Kokkos::RangePolicy<PmExec>(0, n_hist),
            KOKKOS_LAMBDA(int idx, int &sum, bool final) {
                const int v = hist[idx];
                if(final) {hist[idx] = sum;}
                sum += v;
            });
        Kokkos::parallel_for("gpu_pm_radix_place", Kokkos::RangePolicy<PmExec>(0, n_tiles),
            KOKKOS_LAMBDA(int t) {
                int off[16];
                for(int d = 0; d < 16; ++d) {off[d] = hist[d * n_tiles + t];}
                const int lo = t * kTile;
                const int hi = (lo + kTile < n) ? (lo + kTile) : n;
                for(int k = lo; k < hi; ++k) {
                    const PmSparsePair<KeyT> item = src[k];
                    const int dig = (int)((item.key >> shift) & (KeyT) 15u);
                    dst[off[dig]++] = item;
                }
            });
        PmSparsePair<KeyT> *tmp = src;
        src = dst;
        dst = tmp;
    }
    return src;
}

static constexpr int pm_sparse_hot_threshold = 128;

template <class PairT>
static void pm_sparse_deposit_team(const PmMeshGeometry &geom, const particle_data *pp,
                                   const int *valid_pid, const PairT *sorted, const int *seg_start,
                                   double *rho, int count, int *hot_ids)
{
    if(count <= 0) {return;}
    int n_hot = 0;
    Kokkos::parallel_reduce("gpu_pm_sparse_deposit_fast", Kokkos::RangePolicy<PmExec>(0, count),
        KOKKOS_LAMBDA(int u, int &hot_cnt) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            const int begin = seg_start[u];
            const int end = seg_start[u + 1];
            if(end - begin > pm_sparse_hot_threshold) {
                ++hot_cnt;
                return;
            }
            double sum = 0.0;
            for(int k = begin; k < end; ++k) {
                const int corner_id = pm_sparse_corner_id(sorted[k]);
                const int p = corner_id >> 3;
                const int c = corner_id & 7;
                const int i = valid_pid ? valid_pid[p] : p;
                const double mass = pp[i].GravitatingMass();
                if(mass > 0.0) {
                    int cell[3];
                    double f[3];
                    geom.particle(pp[i], cell, f, true);
                    sum += mass * ((c & 4) ? f[0] : 1.0 - f[0])
                                * ((c & 2) ? f[1] : 1.0 - f[1])
                                * ((c & 1) ? f[2] : 1.0 - f[2]);
                }
            }
            rho[u] = sum;
        }, n_hot);

    if(n_hot <= 0) {return;}

    Kokkos::parallel_scan("gpu_pm_sparse_collect_hot", Kokkos::RangePolicy<PmExec>(0, count),
        KOKKOS_LAMBDA(int u, int &idx, bool final) {
            const bool is_hot = (seg_start[u + 1] - seg_start[u] > pm_sparse_hot_threshold);
            if(final && is_hot) {hot_ids[idx] = u;}
            if(is_hot) {++idx;}
        });

    constexpr int kTeamSize = 256;
    using PmTeamPolicy = Kokkos::TeamPolicy<PmExec>;
    using PmMember = PmTeamPolicy::member_type;
    const size_t team_scratch_bytes =
        Kokkos::View<double *, PmExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>::shmem_size(kTeamSize);
    PmTeamPolicy team_pol(n_hot, kTeamSize);
    team_pol.set_scratch_size(0, Kokkos::PerTeam(team_scratch_bytes));
    Kokkos::parallel_for("gpu_pm_sparse_deposit_hot", team_pol, KOKKOS_LAMBDA(const PmMember &team) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        Kokkos::View<double *, PmExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            partial(team.team_scratch(0), kTeamSize);
        const int r = team.team_rank();
        const int u = hot_ids[team.league_rank()];
        const int64_t begin = seg_start[u];
        const int64_t end = seg_start[u + 1];
        double sum = 0.0;
        for(int64_t k = begin + (int64_t) r; k < end; k += (int64_t) kTeamSize) {
            const int corner_id = pm_sparse_corner_id(sorted[k]);
            const int p = corner_id >> 3;
            const int c = corner_id & 7;
            const int i = valid_pid ? valid_pid[p] : p;
            const double mass = pp[i].GravitatingMass();
            if(mass > 0.0) {
                int cell[3];
                double f[3];
                geom.particle(pp[i], cell, f, true);
                sum += mass * ((c & 4) ? f[0] : 1.0 - f[0])
                            * ((c & 2) ? f[1] : 1.0 - f[1])
                            * ((c & 1) ? f[2] : 1.0 - f[2]);
            }
        }
        partial(r) = sum;
        team.team_barrier();
        for(int stride = kTeamSize >> 1; stride > 1; stride >>= 1) {
            if(r < stride) {partial(r) += partial(r + stride);}
            team.team_barrier();
        }
        if(r == 0) {rho[u] = partial(0) + partial(1);}
    });
}

/* Fast sparse builder for grid <= 1625 (32-bit cell key in upper 32 bits, 32-bit corner ID
 * in lower 32 bits initialized strictly ascending 0..M-1). Uses Kokkos::sort (proven
 * exact order; Stage 166 begin_bit=32 rocprim radix sort produced unsorted gidx on CAAR rank 18). */
static int pm_sparse_build_mesh_packed64(const PmMeshGeometry &geom, const particle_data *pp,
                                         int n_valid, int *valid_pid, int *sparse_corner_map,
                                         int *seg_start,
                                         uint64_t *packed, uint64_t *gidx_dev,
                                         uint64_t **sorted_out, uint64_t **gidx_dev_out)
{
    const int M = n_valid * 8;
    const uint64_t grid_u = (uint64_t) geom.grid;
    const uint64_t pitch  = 2ULL * (grid_u / 2ULL + 1ULL);

    Kokkos::parallel_for("gpu_pm_sparse_emit64", Kokkos::RangePolicy<PmExec>(0, n_valid),
        KOKKOS_LAMBDA(int p) {
            const int i = valid_pid ? valid_pid[p] : p;
            int cell[3];
            double f[3];
            geom.particle(pp[i], cell, f, true);
            for(int c = 0; c < 8; ++c) {
                int ax = cell[0] + ((c >> 2) & 1);
                int ay = cell[1] + ((c >> 1) & 1);
                int az = cell[2] + (c & 1);
                if(geom.grnr < 0) {
                    if(ax == geom.grid) {ax = 0;}
                    if(ay == geom.grid) {ay = 0;}
                    if(az == geom.grid) {az = 0;}
                }
                const uint64_t key = ((uint64_t) ax * grid_u + (uint64_t) ay) * grid_u + (uint64_t) az;
                const uint32_t corner_id = (uint32_t)((p << 3) | c);
                packed[corner_id] = (key << 32) | (uint64_t) corner_id;
            }
        });

    uint64_t *sorted_packed = packed;
    uint64_t *out_gidx = gidx_dev;
    Kokkos::sort(PmExec(), PmDeviceView<uint64_t>(packed, (size_t) M));

    int count = 0;
    Kokkos::parallel_scan("gpu_pm_sparse_dedup64", Kokkos::RangePolicy<PmExec>(0, M),
        KOKKOS_LAMBDA(int k, int &sum, bool final) {
            const uint64_t pk = sorted_packed[k];
            const uint64_t key = pk >> 32;
            const bool is_head = (k == 0) || (key != (sorted_packed[k - 1] >> 32));
            if(is_head) {++sum;}
            if(final) {
                const int cid = sum - 1;
                if(k == M - 1) {seg_start[sum] = M;}
                sparse_corner_map[(int)(pk & 0xFFFFFFFFull)] = cid;
                if(is_head) {
                    seg_start[cid] = k;
                    const uint64_t az  = key % grid_u;
                    const uint64_t tmp = key / grid_u;
                    const uint64_t ay  = tmp % grid_u;
                    const uint64_t ax  = tmp / grid_u;
                    out_gidx[cid] = pitch * (grid_u * ax + ay) + az;
                }
            }
        }, count);
    *sorted_out = sorted_packed;
    *gidx_dev_out = out_gidx;
    return count;
}

template <class KeyT>
static int pm_sparse_build_mesh(const PmMeshGeometry &geom, const particle_data *pp,
                                int n_valid, int *valid_pid, int *sparse_corner_map,
                                int *seg_start,
                                PmSparsePair<KeyT> *pairs_a, PmSparsePair<KeyT> *pairs_b, int *hist,
                                PmSparsePair<KeyT> **sorted_out, uint64_t **gidx_dev_out)
{
    const int M = n_valid * 8;
    const uint64_t grid_u = (uint64_t) geom.grid;
    const uint64_t pitch  = 2ULL * (grid_u / 2ULL + 1ULL);
    const uint64_t max_key = grid_u * grid_u * grid_u - 1ULL;
    int key_bits = 1;
    while(key_bits < 64 && (max_key >> key_bits) != 0ULL) {++key_bits;}

    Kokkos::parallel_for("gpu_pm_sparse_emit", Kokkos::RangePolicy<PmExec>(0, n_valid),
        KOKKOS_LAMBDA(int p) {
            const int i = valid_pid ? valid_pid[p] : p;
            int cell[3];
            double f[3];
            geom.particle(pp[i], cell, f, true);
            for(int c = 0; c < 8; ++c) {
                int ax = cell[0] + ((c >> 2) & 1);
                int ay = cell[1] + ((c >> 1) & 1);
                int az = cell[2] + (c & 1);
                if(geom.grnr < 0) {
                    if(ax == geom.grid) {ax = 0;}
                    if(ay == geom.grid) {ay = 0;}
                    if(az == geom.grid) {az = 0;}
                }
                const KeyT key = (KeyT)(((uint64_t) ax * grid_u + (uint64_t) ay) * grid_u + (uint64_t) az);
                const int corner_id = (p << 3) | c;
                pairs_a[corner_id] = {key, corner_id};
            }
        });
    PmSparsePair<KeyT> *sorted = pm_sparse_radix_sort<KeyT>(pairs_a, pairs_b, hist, M, key_bits);
    PmSparsePair<KeyT> *other  = (sorted == pairs_a) ? pairs_b : pairs_a;
    uint64_t *gidx_dev = reinterpret_cast<uint64_t *>(other);

    int count = 0;
    Kokkos::parallel_scan("gpu_pm_sparse_dedup", Kokkos::RangePolicy<PmExec>(0, M),
        KOKKOS_LAMBDA(int k, int &sum, bool final) {
            const bool is_head = (k == 0) || (sorted[k].key != sorted[k - 1].key);
            if(is_head) {++sum;}
            if(final) {
                const int cid = sum - 1;
                if(k == M - 1) {seg_start[sum] = M;}
                sparse_corner_map[sorted[k].corner] = cid;
                if(is_head) {
                    seg_start[cid] = k;
                    const uint64_t key = (uint64_t) sorted[k].key;
                    const uint64_t az  = key % grid_u;
                    const uint64_t tmp = key / grid_u;
                    const uint64_t ay  = tmp % grid_u;
                    const uint64_t ax  = tmp / grid_u;
                    gidx_dev[cid] = pitch * (grid_u * ax + ay) + az;
                }
            }
        }, count);
    *sorted_out = sorted;
    *gidx_dev_out = gidx_dev;
    return count;
}

} // namespace

extern "C" void gpu_pm_prep_timers_get(double out[6])
{
    for(int i = 0; i < 6; ++i) {out[i] = g_pm_prep_phase[i];}
}

extern "C" int gpu_pm_pool_trim_if_idle(void)
{
    int trimmed = 0;
#if defined(GIZMO_PM_ROCFFT) && defined(KOKKOS_ENABLE_HIP)
    if(!pm_rocfft.in_use) {trimmed = pm_rocfft_release_pool();}
#endif
    if(!g_pm_pool.batched_in_use) {
        if(g_pm_pool.batched_halo_send) {
            pm_free_host_buf(g_pm_pool.batched_halo_send, g_pm_pool.batched_halo_send_pinned);
            g_pm_pool.batched_halo_send = nullptr; g_pm_pool.batched_halo_send_cap = 0; g_pm_pool.batched_halo_send_pinned = false;
            trimmed = 1;
        }
        if(g_pm_pool.batched_halo_recv) {
            pm_free_host_buf(g_pm_pool.batched_halo_recv, g_pm_pool.batched_halo_recv_pinned);
            g_pm_pool.batched_halo_recv = nullptr; g_pm_pool.batched_halo_recv_cap = 0; g_pm_pool.batched_halo_recv_pinned = false;
            trimmed = 1;
        }
        if(g_pm_pool.batched_send_multi) {
            pm_free_host_buf(g_pm_pool.batched_send_multi, g_pm_pool.batched_send_multi_pinned);
            g_pm_pool.batched_send_multi = nullptr; g_pm_pool.batched_send_multi_cap = 0; g_pm_pool.batched_send_multi_pinned = false;
            trimmed = 1;
        }
        if(g_pm_pool.batched_recv_multi) {
            pm_free_host_buf(g_pm_pool.batched_recv_multi, g_pm_pool.batched_recv_multi_pinned);
            g_pm_pool.batched_recv_multi = nullptr; g_pm_pool.batched_recv_multi_cap = 0; g_pm_pool.batched_recv_multi_pinned = false;
            trimmed = 1;
        }
    }
    if(g_pm_pool.in_use) {return trimmed;}
    if(g_pm_pool.workspace || g_pm_pool.field || g_pm_pool.hot_ids) {
        Kokkos::fence("gpu_pm_pool_trim");
        if(g_pm_pool.workspace) {gizmo_gpu_free_device(g_pm_pool.workspace); g_pm_pool.workspace = nullptr; g_pm_pool.workspace_cap = 0; trimmed = 1;}
        if(g_pm_pool.field)     {gizmo_gpu_free_device(g_pm_pool.field);     g_pm_pool.field     = nullptr; g_pm_pool.field_cap     = 0; trimmed = 1;}
        if(g_pm_pool.hot_ids)   {gizmo_gpu_free_device(g_pm_pool.hot_ids);   g_pm_pool.hot_ids   = nullptr; g_pm_pool.hot_ids_cap   = 0; trimmed = 1;}
    }
    if(g_pm_pool.host_idx) {
        pm_free_host_buf(g_pm_pool.host_idx, g_pm_pool.host_idx_pinned);
        g_pm_pool.host_idx = nullptr; g_pm_pool.host_idx_cap = 0; g_pm_pool.host_idx_pinned = false;
        trimmed = 1;
    }
    if(g_pm_pool.host_rho) {
        pm_free_host_buf(g_pm_pool.host_rho, g_pm_pool.host_rho_pinned);
        g_pm_pool.host_rho = nullptr; g_pm_pool.host_rho_cap = 0; g_pm_pool.host_rho_pinned = false;
        trimmed = 1;
    }
    return trimmed;
}

bool gpu_pm_batched_host_acquire(size_t halo_send_bytes, size_t halo_recv_bytes,
                                 size_t send_multi_bytes, size_t recv_multi_bytes,
                                 GpuPmBatchedHostBufs &out)
{
    out = {};
    if(g_pm_pool.batched_in_use) {return false;}
    constexpr size_t kBatchedPinRetainCap = 256ULL * 1024ULL * 1024ULL;
    const size_t total_req = halo_send_bytes + halo_recv_bytes + send_multi_bytes + recv_multi_bytes;
    if(total_req > kBatchedPinRetainCap) {return false;}
    g_pm_pool.batched_in_use = true;
    out.leased = true;
    auto grow_slot = [](void *&pool_ptr, size_t &pool_cap, bool &pool_pin,
                        size_t bytes, const char *label, void *&dst, bool &dst_pin) -> bool {
        if(bytes == 0) {dst = nullptr; dst_pin = false; return true;}
        if(pool_ptr && pool_cap >= bytes) {dst = pool_ptr; dst_pin = pool_pin; return true;}
        if(pool_ptr) {
            pm_free_host_buf(pool_ptr, pool_pin);
            pool_ptr = nullptr; pool_cap = 0; pool_pin = false;
        }
        bool pinned = false;
        void *p = nullptr;
        if(!gizmo_gpu_default_space_is_host()) {
            p = gizmo_gpu_alloc_pinned_host(bytes, label);
            if(p) {pinned = true;}
        }
        if(!p) {p = malloc(bytes);}
        if(!p) {return false;}
        pool_ptr = p; pool_cap = bytes; pool_pin = pinned;
        dst = p; dst_pin = pinned;
        return true;
    };
    if(!grow_slot(g_pm_pool.batched_halo_send, g_pm_pool.batched_halo_send_cap, g_pm_pool.batched_halo_send_pinned,
                  halo_send_bytes, "pm_b_hsend", out.halo_send, out.halo_send_pin) ||
       !grow_slot(g_pm_pool.batched_halo_recv, g_pm_pool.batched_halo_recv_cap, g_pm_pool.batched_halo_recv_pinned,
                  halo_recv_bytes, "pm_b_hrecv", out.halo_recv, out.halo_recv_pin) ||
       !grow_slot(g_pm_pool.batched_send_multi, g_pm_pool.batched_send_multi_cap, g_pm_pool.batched_send_multi_pinned,
                  send_multi_bytes, "pm_b_smulti", out.send_multi, out.send_multi_pin) ||
       !grow_slot(g_pm_pool.batched_recv_multi, g_pm_pool.batched_recv_multi_cap, g_pm_pool.batched_recv_multi_pinned,
                  recv_multi_bytes, "pm_b_rmulti", out.recv_multi, out.recv_multi_pin)) {
        g_pm_pool.batched_in_use = false;
        out = {};
        return false;
    }
    return true;
}

void gpu_pm_batched_host_release(GpuPmBatchedHostBufs &bufs)
{
    if(bufs.leased) {
        g_pm_pool.batched_in_use = false;
    }
    bufs = {};
}

struct GpuPmMesh {
    PmMeshGeometry geom{};
    bool uses_pool = false;
    bool sparse_mode = false;
    void *workspace = nullptr;
    bool owns_workspace = false;
    void *field = nullptr;
    bool owns_field = false;
    void *hot_ids = nullptr;
    bool owns_hot_ids = false;
    uint64_t *host_idx = nullptr;
    bool owns_host_idx = false;
    bool host_idx_pinned = false;
    fftw_real *host_rho = nullptr;
    bool owns_host_rho = false;
    bool host_rho_pinned = false;
    int *map = nullptr;                 /* dense: cell -> 1-based compact id */
    int *sparse_corner_map = nullptr;   /* sparse: (p<<3)|c -> 0-based compact id */
    int *valid_pid = nullptr;           /* sparse: compact valid particle indices when n_valid < NumPart */
    int n_valid = 0;
    int count = 0;

    ~GpuPmMesh()
    {
        if(owns_workspace || owns_field || owns_hot_ids) {
            try {Kokkos::fence("gpu_pm_mesh_release");} catch(...) {}
        }
        if(owns_field && field)         {gizmo_gpu_free_device(field);}
        if(owns_workspace && workspace) {gizmo_gpu_free_device(workspace);}
        if(owns_hot_ids && hot_ids)     {gizmo_gpu_free_device(hot_ids);}
        if(owns_host_idx && host_idx)   {pm_free_host_buf(host_idx, host_idx_pinned);}
        if(owns_host_rho && host_rho)   {pm_free_host_buf(host_rho, host_rho_pinned);}
        if(uses_pool)                   {g_pm_pool.in_use = false;}
    }
};

int gpu_pm_region_extent(double xmin[2][3], double xmax[2][3])
{
    if(!gpu_domain_takes(NumPart)) {return 0;}
    double v[12];
    try {
        Kokkos::parallel_reduce("gpu_pm_region_extent", Kokkos::RangePolicy<PmExec>(0, NumPart),
                                PmRegionExtent{12, P}, PmHostView<double>(v, 12));
    } catch(...) {
        scan_recover("gpu_pm_region_extent");
        return 0;
    }
    if(gizmo_gpu_check_last_error("gpu_pm_region_extent", NumPart)) {return 0;}
    for(int r = 0; r < 2; ++r) {
        for(int d = 0; d < 3; ++d) {xmin[r][d] = v[6*r+d]; xmax[r][d] = -v[6*r+d+3];}
    }
    return 1;
}

int gpu_pm_check_bounds(int grnr, long *count, int *first)
{
    if(!gpu_domain_takes(NumPart)) {return 0;}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    particle_data *pp = P;
    try {
        Kokkos::parallel_reduce("gpu_pm_bounds", Kokkos::RangePolicy<PmExec>(0, NumPart),
            KOKKOS_LAMBDA(int i, long &bad, int &index) {
#ifdef PM_PLACEHIGHRESREGION
                if(grnr == 1 && !pmforce_is_particle_high_res(pp[i].Type, pp[i].Pos)) {return;}
#endif
                for(int d = 0; d < 3; ++d) {
                    const double x = pp[i].Pos[d];
                    if(x < All.Xmintot[grnr][d] || x > All.Xmaxtot[grnr][d]) {
                        ++bad;
                        if(i < index) {index = i;}
                        break;
                    }
                }
            }, Kokkos::Sum<long>(*count), Kokkos::Min<int>(*first));
    } catch(...) {
        scan_recover("gpu_pm_bounds");
        return 0;
    }
    return !gizmo_gpu_check_last_error("gpu_pm_bounds", NumPart);
}

/* The mesh cell map stays in HBM (dense bbox for compact ranks, sparse radix-sorted corner map
 * for wide outer-halo ranks). Only touched cell global indices and densities cross to the host.
 * Host FFTW/MPI returns the same compact cell order for each readout field. */
GpuPmMesh *gpu_pm_mesh_prepare(int grid, int grnr, double scale, int components)
{
    if(!gpu_domain_takes(NumPart) || NumPart <= 0 || NumPart > INT_MAX / 8 || grid <= 0 || components <= 0) {return nullptr;}
    PmMeshGeometry geom{};
    geom.grid = grid;
    geom.grnr = grnr;
    geom.scale = scale;
    geom.boxsize = All.BoxSize;
    if(grnr >= 0) {
        for(int d = 0; d < 3; ++d) {
            geom.lower[d] = All.Corner[grnr][d];
            geom.upper[d] = All.UpperCorner[grnr][d];
        }
    }
    std::unique_ptr<GpuPmMesh> mesh(new(std::nothrow) GpuPmMesh);
    if(!mesh) {return nullptr;}
    /* Acquire persistent pool lease BEFORE any device allocation so OOM retry hooks cannot trim
     * the buffers currently leased by this call. RAII ~GpuPmMesh always releases the lease. */
    if(!g_pm_pool.in_use) {
        g_pm_pool.in_use = true;
        mesh->uses_pool = true;
    }
    const particle_data *pp = P;
    try {
        const double ext_start = my_second();
        int extent[8];
        Kokkos::parallel_reduce("gpu_pm_cell_extent", Kokkos::RangePolicy<PmExec>(0, NumPart),
                                PmCellExtent{8, geom, pp}, PmHostView<int>(extent, 8));
        if(gizmo_gpu_check_last_error("gpu_pm_cell_extent", NumPart) || extent[7] || extent[6] <= 0) {return nullptr;}
        /* The host's serial CIC deposit has a fixed particle order. */
        if(!gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, extent[6])) {return nullptr;}

        const int n_valid = extent[6];
        constexpr long long max_dense_cells = 8388608;
        long long volume = 1;
        bool dense_fits = true;
        for(int d = 0; d < 3; ++d) {
            const int high = -extent[d + 3];
            geom.low[d] = extent[d];
            if(grnr >= 0 && high + 1 >= grid) {return nullptr;}
            geom.wrap[d] = (grnr < 0 && high + 1 == grid);
            /* On a wrap, put cell zero first so compact indices are in FFT slab order.
             * If the interval already starts at zero, represent each cell only once. */
            if(geom.wrap[d] && geom.low[d] == 0) {geom.low[d] = 1;}
            geom.width[d] = high + 2 - geom.low[d];
            if(geom.width[d] <= 0 || volume > max_dense_cells / geom.width[d]) {dense_fits = false;}
            else {volume *= geom.width[d];}
        }
        /* Packed keys fit through grid 1625. Use segmented deposit on substantial zoom
         * ranks even when their compact boxes would otherwise admit dense FP64 atomics. */
        constexpr int max_packed_grid = 1625;
        const bool use_packed_keys = grid <= max_packed_grid;
        if((grnr >= 0 && n_valid >= 16384 && use_packed_keys) ||
           (volume > 262144LL && volume > 2LL * n_valid)) {dense_fits = false;}
        g_pm_prep_phase[0] += my_second() - ext_start;

        int count = 0;
        uint64_t *gidx_dev = nullptr;
        fftw_real *compact = nullptr;

        const double dep_start = my_second();
        double sort_dt = 0.0;
        if(dense_fits) {
            const int nmesh = (int) volume;
            size_t work_bytes = 0, field_bound = 0, need_new = 0;
            if(!pm_checked_mul((size_t) nmesh, sizeof(double) + 2 * sizeof(int), &work_bytes) ||
               !pm_checked_mul((size_t) nmesh, (size_t) components * sizeof(fftw_real), &field_bound)) {return nullptr;}
            const size_t work_add  = (mesh->uses_pool && g_pm_pool.workspace && g_pm_pool.workspace_cap >= work_bytes) ? 0 : work_bytes;
            const size_t field_add = (mesh->uses_pool && g_pm_pool.field && g_pm_pool.field_cap >= field_bound) ? 0 : field_bound;
            if(!pm_checked_add(work_add, field_add, &need_new)) {return nullptr;}
            if(need_new > 0 && !gizmo_device_has_room(need_new, 0.5)) {return nullptr;}
            mesh->workspace = pm_acquire_dev_buf(mesh->uses_pool, g_pm_pool.workspace, g_pm_pool.workspace_cap,
                                                 GIZMO_PM_DEV_WORK_RETAIN_CAP, work_bytes, "pm_cic_mesh", mesh->owns_workspace);
            if(!mesh->workspace) {return nullptr;}
            auto *rho = static_cast<double *>(mesh->workspace);
            int *map = reinterpret_cast<int *>(rho + nmesh);
            int *slots = map + nmesh;
            Kokkos::parallel_for("gpu_pm_zero", Kokkos::RangePolicy<PmExec>(0, nmesh),
                                 KOKKOS_LAMBDA(int j) {rho[j] = 0.0; map[j] = 0;});
            /* Team-coalesced CIC deposit: Peano-ordered zoom particles cluster heavily into a few
             * central PM cells. Combine matching-cell particles in team scratch (256x atomic reduction)
             * and flush once per team via native FP64 atomic_add; straddling particles use direct FP64
             * atomic_add without software CAS livelock. */
            constexpr int kTeamSize = 256;
            const int nteams = (NumPart + kTeamSize - 1) / kTeamSize;
            using PmTeamPolicy = Kokkos::TeamPolicy<PmExec>;
            using PmMember = PmTeamPolicy::member_type;
            const size_t team_scratch_bytes =
                Kokkos::View<double *, PmExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>::shmem_size(8)
              + Kokkos::View<int *, PmExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>::shmem_size(10);
            PmTeamPolicy team_pol(nteams, kTeamSize);
            team_pol.set_scratch_size(0, Kokkos::PerTeam(team_scratch_bytes));
            const int npart_local = NumPart;
            Kokkos::parallel_for("gpu_pm_deposit", team_pol, KOKKOS_LAMBDA(const PmMember &team) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                Kokkos::View<double *, PmExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                    s_sum(team.team_scratch(0), 8);
                Kokkos::View<int *, PmExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
                    s_meta(team.team_scratch(0), 10); /* [0]=base_slot, [1]=any_fast, [2..9]=corners */
                const int r = team.team_rank();
                const int i = team.league_rank() * kTeamSize + r;
                if(r < 8) {s_sum(r) = 0.0;}
                if(r == 0) {s_meta(0) = -1; s_meta(1) = 0;}
                team.team_barrier();

                int cell[3] = {0, 0, 0};
                double f[3] = {0.0, 0.0, 0.0};
                const bool valid = (i < npart_local) && geom.particle(pp[i], cell, f, true);
                const int base_slot = valid ? geom.corner(cell, 0) : -1;
                const double mass = valid ? pp[i].GravitatingMass() : 0.0;

                if(r == 0 && valid) {
                    s_meta(0) = base_slot;
                    for(int c = 0; c < 8; ++c) {s_meta(2 + c) = geom.corner(cell, c);}
                }
                team.team_barrier();

                const int team_base = s_meta(0);
                if(valid) {
                    if(team_base >= 0 && base_slot == team_base) {
                        if(r == 0) {s_meta(1) = 1;}
                        if(mass > 0.0) {
                            for(int c = 0; c < 8; ++c) {
                                const double term = mass * ((c & 4) ? f[0] : 1.0 - f[0])
                                                         * ((c & 2) ? f[1] : 1.0 - f[1])
                                                         * ((c & 1) ? f[2] : 1.0 - f[2]);
                                Kokkos::atomic_add(&s_sum(c), term);
                            }
                        }
                    } else {
                        for(int c = 0; c < 8; ++c) {
                            const int j = geom.corner(cell, c);
                            if(!Kokkos::atomic_load(map + j)) {Kokkos::atomic_store(map + j, 1);}
                            if(mass <= 0.0) {continue;}
                            const double term = mass * ((c & 4) ? f[0] : 1.0 - f[0])
                                                     * ((c & 2) ? f[1] : 1.0 - f[1])
                                                     * ((c & 1) ? f[2] : 1.0 - f[2]);
                            Kokkos::atomic_add(rho + j, term);
                        }
                    }
                }
                team.team_barrier();

                if(r < 8 && s_meta(1)) {
                    const int j = s_meta(2 + r);
                    if(!Kokkos::atomic_load(map + j)) {Kokkos::atomic_store(map + j, 1);}
                    const double val = s_sum(r);
                    if(val != 0.0) {Kokkos::atomic_add(rho + j, val);}
                }
            });
            Kokkos::parallel_scan("gpu_pm_compact_cells", Kokkos::RangePolicy<PmExec>(0, nmesh),
                KOKKOS_LAMBDA(int j, int &sum, bool final) {
                    if(map[j]) {
                        if(final) {map[j] = sum + 1; slots[sum] = j;}
                        ++sum;
                    }
                }, count);
            if(gizmo_gpu_check_last_error("gpu_pm_deposit", NumPart) || count <= 0) {return nullptr;}
            size_t field_bytes = 0;
            if(!pm_checked_mul((size_t) count, (size_t) components * sizeof(fftw_real), &field_bytes)) {return nullptr;}
            mesh->field = pm_acquire_dev_buf(mesh->uses_pool, g_pm_pool.field, g_pm_pool.field_cap,
                                             GIZMO_PM_DEV_FIELD_RETAIN_CAP, field_bytes, "pm_cic_field", mesh->owns_field);
            if(!mesh->field) {return nullptr;}
            compact = static_cast<fftw_real *>(mesh->field);
            Kokkos::parallel_for("gpu_pm_compact_density", Kokkos::RangePolicy<PmExec>(0, count),
                                 KOKKOS_LAMBDA(int j) {compact[j] = (fftw_real) rho[slots[j]];});
            /* rho[] is dead once compact[] is populated; reuse its 8-byte slots for GPU globalindex encode. */
            gidx_dev = reinterpret_cast<uint64_t *>(rho);
            const uint64_t pitch = 2ULL * ((uint64_t) geom.grid / 2ULL + 1ULL);
            Kokkos::parallel_for("gpu_pm_encode_gidx", Kokkos::RangePolicy<PmExec>(0, count),
                KOKKOS_LAMBDA(int j) {
                    int slot = slots[j];
                    int axis[3];
                    for(int d = 2; d >= 0; --d) {
                        const int rel = slot % geom.width[d];
                        slot /= geom.width[d];
                        axis[d] = (geom.wrap[d] && rel == 0) ? 0 : geom.low[d] + rel - geom.wrap[d];
                    }
                    gidx_dev[j] = pitch * ((uint64_t) geom.grid * (uint64_t) axis[0] + (uint64_t) axis[1]) + (uint64_t) axis[2];
                });
            mesh->map = map;
            mesh->sparse_mode = false;
        } else {
            /* Sparse GPU mode covers wide boxes and clustered zoom ranks. */
            if(n_valid > INT_MAX / 8 || (uint64_t) grid > 65535ULL) {return nullptr;}
            const size_t M = (size_t) n_valid * 8u;
            size_t cmap_bytes = 0, pid_bytes = 0, seg_bytes = 0, rho_bytes = 0;
            size_t pair_bytes = 0, hist_bytes = 0, sort_extra = 0;
            size_t off_pid = 0, off_seg = 0, off_rho = 0, off_pa = 0, off_pb = 0, off_hist = 0;
            size_t work_bytes = 0, field_bound = 0, need_new = 0;
            if(!pm_checked_mul(M, sizeof(int), &cmap_bytes)) {return nullptr;}
            if(n_valid < NumPart && !pm_checked_mul((size_t) n_valid, sizeof(int), &pid_bytes)) {return nullptr;}
            if(!pm_checked_mul(M + 1u, sizeof(int), &seg_bytes) ||
               !pm_checked_mul(M, sizeof(double), &rho_bytes)) {return nullptr;}
            if(use_packed_keys) {
                if(!pm_checked_mul(M, sizeof(uint64_t), &pair_bytes)) {return nullptr;}
                if(!pm_checked_mul(2u, pair_bytes, &sort_extra)) {return nullptr;} /* Kokkos::sort internal temp */
            } else {
                const size_t n_tiles = (M + 255u) / 256u;
                size_t n_hist = 0;
                if(!pm_checked_mul(16u, n_tiles, &n_hist) || n_hist > (size_t) INT_MAX) {return nullptr;}
                if(!pm_checked_mul(M, sizeof(PmSparsePair<uint64_t>), &pair_bytes) ||
                   !pm_checked_mul(n_hist, sizeof(int), &hist_bytes)) {return nullptr;}
            }
            off_pid = pm_align16(cmap_bytes);
            if(!pm_checked_add(off_pid, pm_align16(pid_bytes), &off_seg) ||
               !pm_checked_add(off_seg, pm_align16(seg_bytes), &off_rho) ||
               !pm_checked_add(off_rho, pm_align16(rho_bytes), &off_pa)) {return nullptr;}
            if(!pm_checked_add(off_pa, pm_align16(pair_bytes), &off_pb)) {return nullptr;}
            if(!pm_checked_add(off_pb, pm_align16(pair_bytes), &off_hist)) {return nullptr;}
            if(!pm_checked_add(off_hist, pm_align16(hist_bytes), &work_bytes)) {return nullptr;}
            if(!pm_checked_mul(M, (size_t) components * sizeof(fftw_real), &field_bound)) {return nullptr;}
            /* Each hot segment consumes at least threshold + 1 distinct corners. */
            size_t hot_bytes = 0;
            if(!pm_checked_mul(M / (pm_sparse_hot_threshold + 1), sizeof(int), &hot_bytes)) {return nullptr;}
            const size_t work_add  = (mesh->uses_pool && g_pm_pool.workspace && g_pm_pool.workspace_cap >= work_bytes) ? 0 : work_bytes;
            const size_t field_add = (mesh->uses_pool && g_pm_pool.field && g_pm_pool.field_cap >= field_bound) ? 0 : field_bound;
            const size_t hot_add = (mesh->uses_pool && g_pm_pool.hot_ids && g_pm_pool.hot_ids_cap >= hot_bytes) ? 0 : hot_bytes;
            if(!pm_checked_add(work_add, field_add, &need_new)) {return nullptr;}
            if(!pm_checked_add(need_new, hot_add, &need_new)) {return nullptr;}
            if(!pm_checked_add(need_new, sort_extra, &need_new)) {return nullptr;}
            if(need_new > 0 && !gizmo_device_has_room(need_new, 0.5)) {return nullptr;}
            mesh->workspace = pm_acquire_dev_buf(mesh->uses_pool, g_pm_pool.workspace, g_pm_pool.workspace_cap,
                                                 GIZMO_PM_DEV_WORK_RETAIN_CAP, work_bytes, "pm_cic_sparse", mesh->owns_workspace);
            if(!mesh->workspace) {return nullptr;}
            mesh->hot_ids = pm_acquire_dev_buf(mesh->uses_pool, g_pm_pool.hot_ids, g_pm_pool.hot_ids_cap,
                                              GIZMO_PM_DEV_HOT_RETAIN_CAP, hot_bytes, "pm_sparse_hot_ids", mesh->owns_hot_ids);
            if(hot_bytes && !mesh->hot_ids) {return nullptr;}
            int *hot_ids = static_cast<int *>(mesh->hot_ids);
            char *base = static_cast<char *>(mesh->workspace);
            int *sparse_cmap = reinterpret_cast<int *>(base);
            int *valid_pid = (n_valid < NumPart) ? reinterpret_cast<int *>(base + off_pid) : nullptr;
            int *seg_start = reinterpret_cast<int *>(base + off_seg);
            double *rho = reinterpret_cast<double *>(base + off_rho);
            int *hist = reinterpret_cast<int *>(base + off_hist);

            if(valid_pid) {
                int chk_valid = 0;
                Kokkos::parallel_scan("gpu_pm_sparse_valid_pid", Kokkos::RangePolicy<PmExec>(0, NumPart),
                    KOKKOS_LAMBDA(int i, int &sum, bool final) {
                        int cell[3];
                        double f[3];
                        if(geom.particle(pp[i], cell, f, true)) {
                            if(final) {valid_pid[sum] = i;}
                            ++sum;
                        }
                    }, chk_valid);
                if(gizmo_gpu_check_last_error("gpu_pm_sparse_valid_pid", NumPart) || chk_valid != n_valid) {return nullptr;}
            }

            const double sort_start = my_second();
            if(use_packed_keys) {
                auto *packed = reinterpret_cast<uint64_t *>(base + off_pa);
                auto *alt_gidx = reinterpret_cast<uint64_t *>(base + off_pb);
                uint64_t *sorted_packed = packed;
                count = pm_sparse_build_mesh_packed64(
                    geom, pp, n_valid, valid_pid, sparse_cmap, seg_start,
                    packed, alt_gidx, &sorted_packed, &gidx_dev);
                sort_dt = my_second() - sort_start;
                if(count < 0) {return nullptr;}
                pm_sparse_deposit_team(geom, pp, valid_pid, sorted_packed, seg_start, rho, count, hot_ids);
            } else {
                PmSparsePair<uint64_t> *sorted = nullptr;
                count = pm_sparse_build_mesh<uint64_t>(
                    geom, pp, n_valid, valid_pid, sparse_cmap, seg_start,
                    reinterpret_cast<PmSparsePair<uint64_t> *>(base + off_pa),
                    reinterpret_cast<PmSparsePair<uint64_t> *>(base + off_pb),
                    hist, &sorted, &gidx_dev);
                sort_dt = my_second() - sort_start;
                pm_sparse_deposit_team(geom, pp, valid_pid, sorted, seg_start, rho, count, hot_ids);
            }
            g_pm_prep_phase[2] += sort_dt;
            if(gizmo_gpu_check_last_error("gpu_pm_sparse_deposit", n_valid) || count <= 0) {return nullptr;}
            size_t field_bytes = 0;
            if(!pm_checked_mul((size_t) count, (size_t) components * sizeof(fftw_real), &field_bytes)) {return nullptr;}
            mesh->field = pm_acquire_dev_buf(mesh->uses_pool, g_pm_pool.field, g_pm_pool.field_cap,
                                             GIZMO_PM_DEV_FIELD_RETAIN_CAP, field_bytes, "pm_cic_field", mesh->owns_field);
            if(!mesh->field) {return nullptr;}
            compact = static_cast<fftw_real *>(mesh->field);
            Kokkos::parallel_for("gpu_pm_sparse_compact_density", Kokkos::RangePolicy<PmExec>(0, count),
                                 KOKKOS_LAMBDA(int j) {compact[j] = (fftw_real) rho[j];});
            mesh->sparse_corner_map = sparse_cmap;
            mesh->valid_pid = valid_pid;
            mesh->n_valid = n_valid;
            mesh->sparse_mode = true;
        }
        g_pm_prep_phase[1] += (my_second() - dep_start) - sort_dt;

        const size_t idx_bytes = (size_t) count * sizeof(uint64_t);
        const size_t rho_bytes = (size_t) count * sizeof(fftw_real);
        const double alloc_start = my_second();
        mesh->host_idx = static_cast<uint64_t *>(
            pm_acquire_host_buf(mesh->uses_pool, g_pm_pool.host_idx, g_pm_pool.host_idx_cap, g_pm_pool.host_idx_pinned,
                                idx_bytes, "pm_cic_hidx", mesh->owns_host_idx, mesh->host_idx_pinned));
        mesh->host_rho = static_cast<fftw_real *>(
            pm_acquire_host_buf(mesh->uses_pool, g_pm_pool.host_rho, g_pm_pool.host_rho_cap, g_pm_pool.host_rho_pinned,
                                rho_bytes, "pm_cic_hrho", mesh->owns_host_rho, mesh->host_rho_pinned));
        g_pm_prep_phase[5] += my_second() - alloc_start;
        if(!mesh->host_idx || !mesh->host_rho) {
            scan_recover("gpu_pm_host_alloc_fail");
            return nullptr;
        }

        /* The copy synchronization also drains any pending hot-cell and compaction work. */
        const double d2h_start = my_second();
        if(mesh->host_idx_pinned && mesh->host_rho_pinned) {
            const PmExec exec;
            Kokkos::deep_copy(exec, PmHostView<uint64_t>(mesh->host_idx, (size_t) count),
                              PmDeviceView<uint64_t>(gidx_dev, (size_t) count));
            Kokkos::deep_copy(exec, PmHostView<fftw_real>(mesh->host_rho, (size_t) count),
                              PmDeviceView<fftw_real>(compact, (size_t) count));
            exec.fence("gpu_pm_prepare_d2h");
            if(gizmo_gpu_check_last_error("gpu_pm_prepare_d2h", count)) {return nullptr;}
        } else {
            Kokkos::DefaultExecutionSpace{}.fence("gpu_pm_compact_density");
            if(gizmo_gpu_check_last_error("gpu_pm_compact_density", count)) {return nullptr;}
            if(!gizmo_gpu_copy_from_device_staged(mesh->host_idx, gidx_dev, idx_bytes) ||
               !gizmo_gpu_copy_from_device_staged(mesh->host_rho, compact, rho_bytes)) {return nullptr;}
        }
        g_pm_prep_phase[3] += my_second() - d2h_start;
        mesh->geom = geom;
        mesh->count = count;
    } catch(...) {
        scan_recover("gpu_pm_prepare_fallback");
        return nullptr;
    }
    return mesh.release();
}

int gpu_pm_mesh_count(const GpuPmMesh *mesh) {return mesh->count;}

void gpu_pm_mesh_export(const GpuPmMesh *mesh, void *indices, size_t index_bytes, void *density,
                        const int *slab_to_task, int *first, int *count)
{
    const double export_start = my_second();
    const PmMeshGeometry &g = mesh->geom;
    const int n = mesh->count;
    const uint64_t *hidx = mesh->host_idx;
    const fftw_real *hrho = mesh->host_rho;
    memset(first, 0, (size_t) NTask * sizeof(int));
    memset(count, 0, (size_t) NTask * sizeof(int));
    if(n <= 0) {return;}

    const bool threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n) != 0;
    if(index_bytes == sizeof(unsigned int)) {
        auto *out = static_cast<unsigned int *>(indices);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
        for(int j = 0; j < n; ++j) {out[j] = (unsigned int) hidx[j];}
    } else {
        auto *out = static_cast<long long *>(indices);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
        for(int j = 0; j < n; ++j) {out[j] = (long long) hidx[j];}
    }
    {
        auto *dout = static_cast<fftw_real *>(density);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(threaded)
#endif
        for(int j = 0; j < n; ++j) {dout[j] = hrho[j];}
    }

    /* hidx[] is strictly ascending in FFT globalindex = pitch * (grid * slab + y) + z, so
     * finding each slab's range via binary search takes O(grid * log(n)) (~20k comparisons). */
    const uint64_t pitch = 2ULL * ((uint64_t) g.grid / 2ULL + 1ULL);
    const uint64_t slab_stride = (uint64_t) g.grid * pitch;
    int lo = 0;
    while(lo < n) {
        const int s = (int)(hidx[lo] / slab_stride);
        const uint64_t next_slab_key = (uint64_t)(s + 1) * slab_stride;
        const int hi = (int)(std::lower_bound(hidx + lo, hidx + n, next_slab_key) - hidx);
        const int task = slab_to_task[s];
        if(count[task] == 0) {first[task] = lo;}
        count[task] += (hi - lo);
        lo = hi;
    }
    g_pm_prep_phase[4] += my_second() - export_start;
}

void gpu_pm_mesh_readout(const GpuPmMesh *mesh, const void *field, int ncomp, int first_component,
                         double factor, double periodic_potential_factor, bool field_is_pinned)
{
    auto *values = static_cast<fftw_real *>(mesh->field);
    const size_t n_elems = (size_t) mesh->count * (size_t) ncomp;
    if(field_is_pinned && n_elems > 0) {
        Kokkos::deep_copy(PmExec(), PmDeviceView<fftw_real>(values, n_elems),
                          PmHostView<const fftw_real>(static_cast<const fftw_real *>(field), n_elems));
    } else {
        if(!gizmo_gpu_copy_to_device_staged(values, field, n_elems * sizeof(fftw_real))) {return;}
    }
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const PmMeshGeometry geom = mesh->geom;
    const int *map = mesh->map;
    const int *sparse_cmap = mesh->sparse_corner_map;
    const int *valid_pid = mesh->valid_pid;
    const bool sparse_mode = mesh->sparse_mode;
    const int n_iter = sparse_mode ? mesh->n_valid : NumPart;
    particle_data *pp = P;
    try {
        Kokkos::parallel_for("gpu_pm_readout", Kokkos::RangePolicy<PmExec>(0, n_iter), KOKKOS_LAMBDA(int idx) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            const int i = (sparse_mode && valid_pid) ? valid_pid[idx] : idx;
            int cell[3];
            double f[3];
            if(!geom.particle(pp[i], cell, f, false)) {return;}
#ifdef PM_PLACEHIGHRESREGION
            if(geom.grnr == 1 && !pmforce_is_particle_high_res(pp[i].Type, pp[i].Pos)) {return;}
#endif
            const size_t sparse_base = (size_t) idx * 8u;
            for(int d = 0; d < ncomp; ++d) {
                double v = 0;
                for(int c = 0; c < 8; ++c) {
                    const int cid = sparse_mode ? sparse_cmap[sparse_base + (size_t) c]
                                                : (map[geom.corner(cell, c)] - 1);
                    const double term = values[(size_t) cid * (size_t) ncomp + (size_t) d]
                        * ((c & 4) ? f[0] : 1.0 - f[0])
                        * ((c & 2) ? f[1] : 1.0 - f[1])
                        * ((c & 1) ? f[2] : 1.0 - f[2]);
#if defined(__CUDA_ARCH__)
                    v = c == 0 ? term : __dadd_rn(v, term);
#else
                    v = c == 0 ? term : v + term;
#endif
                }
                const int comp = first_component + d;
#ifdef EVALPOTENTIAL
                if(comp < 0) {
                    double pot = v * factor;
                    if(geom.grnr < 0) {pot *= periodic_potential_factor;}
                    pm_add_readout(pp[i].PM_Potential, pot);
                    continue;
                }
#endif
                if(comp < 3) {
                    pm_add_readout(pp[i].GravPM[comp], v);
                }
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                else {
                    const double tidal = geom.grnr < 0 ? factor * v : v;
                    switch(comp) {
                      case 3: pm_add_readout(pp[i].tidal_tensorpsPM[0][0], tidal); break;
                      case 4: pm_add_readout(pp[i].tidal_tensorpsPM[0][1], tidal); break;
                      case 5: pm_add_readout(pp[i].tidal_tensorpsPM[0][2], tidal); break;
                      case 6: pm_add_readout(pp[i].tidal_tensorpsPM[1][1], tidal); break;
                      case 7: pm_add_readout(pp[i].tidal_tensorpsPM[1][2], tidal); break;
                      case 8: pm_add_readout(pp[i].tidal_tensorpsPM[2][2], tidal); break;
                    }
                }
#endif
            }
        });
        Kokkos::DefaultExecutionSpace{}.fence("gpu_pm_readout");
        gizmo_gpu_check_last_error("gpu_pm_readout", n_iter);
    } catch(...) {
        scan_recover("gpu_pm_readout");
        gizmo_request_controlled_stop(90009001, "GPU PM field readout failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
}

void gpu_pm_mesh_release(GpuPmMesh *mesh) {delete mesh;}

int gpu_pm_reset_fields(void)
{
    if(!gpu_domain_takes(NumPart)) {return 0;}
    particle_data *pp = P;
    try {
        Kokkos::parallel_for("gpu_pm_reset_fields", Kokkos::RangePolicy<PmExec>(0, NumPart),
            KOKKOS_LAMBDA(int i) {
                pp[i].GravPM = {};
#ifdef EVALPOTENTIAL
                pp[i].PM_Potential = 0;
#endif
#ifdef COMPUTE_TIDAL_TENSOR_IN_GRAVTREE
                for(int k1 = 0; k1 < 3; ++k1) {
                    for(int k2 = 0; k2 < 3; ++k2) {pp[i].tidal_tensorpsPM[k1][k2] = 0;}
                }
#endif
            });
        Kokkos::DefaultExecutionSpace{}.fence("gpu_pm_reset_fields");
    } catch(...) {
        scan_recover("gpu_pm_reset_fields");
        return 0;
    }
    return !gizmo_gpu_check_last_error("gpu_pm_reset_fields", NumPart);
}

int gpu_pm_add_background_accel(double fac)
{
    if(fac == 0.0) {return 1;}
    if(!gpu_domain_takes(NumPart)) {return 0;}
    particle_data *pp = P;
    try {
        Kokkos::parallel_for("gpu_pm_bg_accel", Kokkos::RangePolicy<PmExec>(0, NumPart),
            KOKKOS_LAMBDA(int i) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                for(int d = 0; d < 3; ++d) {
                    const double add = fac * pp[i].Pos[d];
#if defined(__CUDA_ARCH__)
                    pp[i].GravPM[d] = __dadd_rn(pp[i].GravPM[d], add);
#else
                    pp[i].GravPM[d] = pp[i].GravPM[d] + add;
#endif
                }
            });
        Kokkos::DefaultExecutionSpace{}.fence("gpu_pm_bg_accel");
    } catch(...) {
        scan_recover("gpu_pm_bg_accel");
        return 0;
    }
    return !gizmo_gpu_check_last_error("gpu_pm_bg_accel", NumPart);
}
#else
extern "C" int gpu_pm_pool_trim_if_idle(void) {return 0;}
bool gpu_pm_batched_host_acquire(size_t, size_t, size_t, size_t, GpuPmBatchedHostBufs &out) {out = {}; return false;}
void gpu_pm_batched_host_release(GpuPmBatchedHostBufs &bufs) {bufs = {};}
#endif

int gpu_gravaccel_set_zeros(const int *active_list, int n_active)
{
#if defined(SELFGRAVITY_OFF) || defined(RT_SELFGRAVITY_OFF)
    if(n_active <= 0) {return 1;}
    if(!P) {return 0;}
    StepActiveDeviceView active;
    const bool borrowed = (active_list == nullptr || active_list == ActiveParticleList.data())
                        && step_borrow_active_device(active) && active.count == n_active && active.ids != nullptr;
    if(!borrowed && !active_list) {return 0;}
    if(!gizmo_particle_storage_is_device_resident()
       || (!(step_discrete_particle_storage() && n_active >= 256)
           && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) n_active))) {
        return 0;
    }
    int *staged_ids = borrowed ? nullptr : (int *)gizmo_gpu_alloc_device(
        (size_t)n_active * sizeof(int), "gravaccel_zero_act");
    const int *d_act = borrowed ? active.ids : staged_ids;
    if(!d_act) {return 0;}
    const Kokkos::DefaultExecutionSpace exec;
    struct particle_data *kp = P;
    bool ok = false;
    try {
        GIZMO_GPU_ENSURE_ALL_FRESH();
        if(staged_ids) {Kokkos::deep_copy(exec,
                          Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(staged_ids, (size_t) n_active),
                          Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(active_list, (size_t) n_active));}
        Kokkos::parallel_for("gpu_gravaccel_set_zeros", Kokkos::RangePolicy<>(exec, 0, n_active),
                             KOKKOS_LAMBDA(const int k) {
            const int i = d_act[k];
            kp[i].GravAccel = {};
#if defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE)
            for(int t = 0; t < 6; t++) {kp[i].tidal_tensorps.data[t] = 0;}
#endif
#if defined(SELFGRAVITY_OFF)
#ifdef COMPUTE_JERK_IN_GRAVTREE
            kp[i].GravJerk = {};
#endif
#if defined(EVALPOTENTIAL) || defined(COMPUTE_POTENTIAL_ENERGY) || defined(OUTPUT_POTENTIAL)
            kp[i].Potential = 0;
#endif
#endif
        });
        exec.fence("gpu_gravaccel_set_zeros");
        if(!gizmo_gpu_check_last_error("gpu_gravaccel_set_zeros", n_active, 0)) {
            ok = true;
        }
    } catch(const std::exception &) {
        try { exec.fence("gpu_gravaccel_set_zeros_err"); }
        catch(const std::exception &) {}
        ok = false;
    }
    if(staged_ids) {gizmo_gpu_free_device(staged_ids);}
    return ok ? 1 : 0;
#else
    (void)active_list; (void)n_active;
    return 0;
#endif
}

int gpu_gravaccel_special_nuclear_zoom(const int *active_list, int n_active)
{
#ifdef SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES
    if(n_active <= 0) {return 1;}
    if(!P) {return 0;}
    StepActiveDeviceView active;
    const bool borrowed = (active_list == nullptr || active_list == ActiveParticleList.data())
                        && step_borrow_active_device(active) && active.count == n_active && active.ids != nullptr;
    if(!borrowed && !active_list) {return 0;}
    if(!gizmo_particle_storage_is_device_resident()
       || (!(borrowed && step_discrete_particle_storage())
           && !gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long) n_active))) {
        return 0;
    }
    const unsigned char *d_frz = nullptr;
#if !defined(SELFGRAVITY_OFF) && !defined(RT_SELFGRAVITY_OFF)
#ifdef HERMITE_INTEGRATION
    if(HermiteOnlyFlag) {return 0;}
#endif
#if !defined(GRAVACCEL_RETAINED_ON_SKIPPED_WALK) && defined(ADAPTIVE_TREEFORCE_UPDATE)
    int dev_frz_n = 0;
    d_frz = borrowed ? gpu_gravtree_borrow_frozen_device(active, &dev_frz_n) : nullptr;
    if(!d_frz || dev_frz_n < n_active) {return 0;}
#endif
#endif
    double mspecial_tot = 0.0;
    for(int k = 0; k < SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM; k++) {
        mspecial_tot += All.Mass_of_SpecialParticle[k];
    }
    if(mspecial_tot <= 0.0) {return 1;}

    int *staged_ids = borrowed ? nullptr : (int *)gizmo_gpu_alloc_device(
        (size_t)n_active * sizeof(int), "gravaccel_nzoom_act");
    const int *d_act = borrowed ? active.ids : staged_ids;
    if(!d_act) {return 0;}
    const Kokkos::DefaultExecutionSpace exec;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    struct particle_data *kp = P;
    bool launched = false;
    bool ok = false;
    int clipped_any = 0;
    try {
        if(staged_ids) {Kokkos::deep_copy(exec,
                          Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(staged_ids, (size_t) n_active),
                          Kokkos::View<const int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(active_list, (size_t) n_active));}
        launched = true;
        Kokkos::parallel_reduce("gpu_gravaccel_special_nuclear_zoom", Kokkos::RangePolicy<>(exec, 0, n_active),
                                KOKKOS_LAMBDA(const int ii, int &clipped_loc) {
            const int i = d_act[ii];
#if defined(SELFGRAVITY_OFF) || defined(RT_SELFGRAVITY_OFF)
            const int adds_to_frz = 1;
#else
            const int adds_to_frz = (d_frz == nullptr || d_frz[ii] != 0u) ? 1 : 0;
#endif
            for(int j = 0; j < SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM; j++) {
                const Vec3<double> dp = (kp[i].Pos - All.SpecialParticle_Position_ForRefinement[j]) * All.cf_atime;
                const double r2 = dp.norm_sq();
                const double r  = sqrt(r2);
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES <= 1)
                const double r_cut = 0.2 * All.HubbleParam;
                if(r > r_cut) {
                    const double x = r / r_cut;
                    const double tau = pow(All.cf_atime / 0.18437477681344028, -3.);
                    const double m0 = 0.19 * (pow(x, 1.15) - 1.) / (1. + pow(x / 300., 0.8)) + (1.4e-8 * tau) * (pow(x, 3.) - 1.);
#if defined(SELFGRAVITY_OFF) || defined(RT_SELFGRAVITY_OFF)
                    const int adds_to = 1;
#else
                    const int adds_to = (kp[i].Mass > 0 && adds_to_frz) ? 1 : 0;
#endif
                    if(adds_to) {kp[i].GravAccel += dp * (-All.G * m0 / (r2 * r * All.cf_a2inv));}
                    if(r > 2. * r_cut) {kp[i].Mass = 0; clipped_loc = 1;}
                }
#else
                double r_cut = 0.1 / UNIT_LENGTH_IN_PC;
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 3)
                r_cut = 2.e16 / UNIT_LENGTH_IN_PC;
#endif
#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4)
                r_cut = 20. / UNIT_LENGTH_IN_PC;
#endif
                if(r > r_cut) {kp[i].Mass = 0; clipped_loc = 1;}
                if((kp[i].Type != 3) && kp[i].Mass > 0 && r > 0 && adds_to_frz) {
                    const double rG = 2. * All.G * All.Mass_of_SpecialParticle[j] / (C_LIGHT_CODE * C_LIGHT_CODE);
                    const double fac_0 = -All.G * All.Mass_of_SpecialParticle[j] / (r2 * r * All.cf_a2inv);
                    const double x = r / rG - 1.;
                    const double fac = fac_0 * (1. + 2. * x) / (x * x);
                    if(x > 0) {kp[i].GravAccel += dp * fac;}
                }
#endif
            }
        }, Kokkos::BOr<int>(clipped_any));
        if(!gizmo_gpu_check_last_error("gpu_gravaccel_special_nuclear_zoom", n_active, 0)) {
            ok = true;
        }
    } catch(const std::exception &) {
        try { exec.fence("gpu_gravaccel_special_nuclear_zoom_err"); }
        catch(const std::exception &) {}
        ok = false;
    }
    if(ok) {
        if(clipped_any) {step_note_active_mass_mutation();}
        host_walk_shadow_update_device_indices(d_act, n_active);
    }
    if(staged_ids) {gizmo_gpu_free_device_unfenced(staged_ids);}
    if(!ok && launched) {
        gizmo_request_controlled_stop(90009001, "gpu_gravaccel_special_nuclear_zoom: kernel failed after launch",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    return ok ? 1 : 0;
#else
    (void)active_list; (void)n_active;
    return 0;
#endif
}
