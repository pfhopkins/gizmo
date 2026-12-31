/* ghost_writeback.cc — reverse communication of ghost particle modifications.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <new>
#include <algorithm>
#include <vector>
#include <string>
#include <climits>
#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/gpu_error_check.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/wakeup_sidecar.h"
#include "ghost_writeback.h"
#include "../gravity/forcetree.h"
#include "../core/transport_subcycle.h"
#include "gpu_neighbor_list.h"   /* the motion-target set the apply loop marks into */
#include "../system/gpu_particles_arena.h"
#include "../system/mpi_alltoallv_typed.h"
#include "mode_b_p2p_transport.h"

static inline void ghost_writeback_mark_tsub_mirror(const void *record)
{
#ifdef TRANSPORT_SUBCYCLE
    /* Every transport writeback record begins with its owning local index. */
    tsub_hbm_mirror_mark_dirty(*(const int *)record);
#else
    (void)record;
#endif
}


/* ============================================================================
 * Generic ghost-writeback scaffold (bundle-level exchange).
 *
 * begin_bundle: per-callback snapshot when num_ghosts>0; exactly-once
 *               arena_invalidate when num_ghosts>0. Strict no-op when
 *               n_callbacks==0 (no snapshot, no invalidate, no MPI, no
 *               cleanup).
 *
 * end_bundle:   exactly-once register_writeback (always, when bundle
 *               non-empty); BUNDLE-LEVEL single-pass count + pack +
 *               ONE Alltoall + ONE Alltoallv + apply (NTask>1 only);
 *               per-callback cleanup; exactly-once arena_invalidate
 *               (NTask>1 only). Strict no-op when n_callbacks==0.
 *
 * MPI-call invariant: total MPI calls per non-trivial end_bundle is O(1)
 * in the number of callbacks, NOT O(n_callbacks). All callbacks in a bundle
 * share one Alltoall (count exchange) and one gizmo_mpi_alltoallv_typed
 * (data exchange); the receiver demultiplexes by canonical callback order.
 * This makes it safe to put dozens-to-hundreds of writeback fields in one
 * Spec's manifest (mechFB, chemistry, etc.) without ballooning MPI cost.
 *
 * Per-rank send-buffer layout (rank-major, callback-minor):
 *
 *     [rank 0 segment][rank 1 segment]...[rank NTask-1 segment]
 *
 *     each rank-t segment = concatenation in canonical bundle order:
 *       [ cb0 records to t | cb1 records to t | ... | cb(N-1) records to t ]
 *
 * Both sender and receiver derive offsets from the per-callback per-rank
 * count matrix (exchanged by the count Alltoall). Canonical bundle order
 * is identical across ranks because every rank assembles the same
 * manifest; the per-process bundle pointer addresses differ but the
 * ordered list of callbacks they describe is the same.
 *
 * Mode B paths (local + remote): bundle hooks are NOT called by the runner
 * — j-side writes happen on the rank that owns j (Mode B local: same rank
 * as walker; Mode B remote: peer rank running the walker on its own pool),
 * so no reverse-comm is needed. The runner's nlr_path_uses_imported_ghosts
 * predicate gates the begin_bundle/end_bundle calls to Mode A only.
 *
 * Legacy invalidation timing preserved (with zero-record short-circuit):
 *   begin: arena_invalidate only when num_ghosts > 0
 *   end:   arena_invalidate when NTask > 1 and at least one rank sends a record
 *   end:   register_writeback always (when bundle non-empty)
 * ========================================================================== */

namespace {

using HydroReverseExec = Kokkos::DefaultExecutionSpace;
template<class T> using HydroReverseBuffer = Kokkos::View<T *, GIZMO_KOKKOS_DEVICE_SPACE>;
template<class T> using HydroReverseSlice = Kokkos::View<T *, GIZMO_KOKKOS_DEVICE_SPACE,
                                                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
template<class T> using HydroReverseHost = Kokkos::View<T *, Kokkos::HostSpace,
                                                        Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(METALS_EXACT_PAIRWISE_EXCHANGE)
constexpr int hydro_reverse_callbacks = 2;
#else
constexpr int hydro_reverse_callbacks = 1;
#endif
struct HydroReverseRecord {
    int owner;
    int wake;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    MyDouble mass;
#elif defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    decltype(CellP[0].Dyield) metals;
#endif
};
struct HydroReversePeer {
    int first_ghost;
    int ghost_count;
    int count[hydro_reverse_callbacks];
    int offset[hydro_reverse_callbacks];
};
struct HydroReverseHeader {
    int count[hydro_reverse_callbacks];
};
constexpr int hydro_reverse_small_max = 1024;
constexpr size_t hydro_reverse_r2_host_max_bytes = 128ULL * 1024ULL;
constexpr int hydro_reverse_inline_cap = (sizeof(HydroReverseRecord) <= 16)
    ? (256 / (int)sizeof(HydroReverseRecord)) : 0;
struct HydroReverseInlineMsg {
    int count[hydro_reverse_callbacks];
    int inline_n;
#if !defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    HydroReverseRecord rec[hydro_reverse_inline_cap > 0 ? hydro_reverse_inline_cap : 1];
#endif
};

struct HydroReverseCallState {
    bool fast_no_allreduce = false;
    bool ns_fast_packed = false;
    int base = 0;
    int n_peers = 0;
    int ns = 0;
    int n_req = 0;
    int n_compact[hydro_reverse_callbacks]{};
    long long n_touched_ll = 0;
    long long total_touched = 0;
    unsigned long long epoch = 0;
    double t_enter = 0.0;
    double t_post = 0.0;
    const int *ranks = nullptr;
    const std::vector<int> *fast_cb_start = nullptr;
    bool suppress_apply = false;
};

struct HydroReverseBuffers {
    HydroReverseBuffer<unsigned int> seen;
    HydroReverseBuffer<int> touched, counter, owner, bad_flag;
    HydroReverseBuffer<int> compact[hydro_reverse_callbacks];
    HydroReverseBuffer<HydroReversePeer> peers;
    HydroReverseBuffer<uint64_t> order;
    HydroReverseBuffer<HydroReverseRecord> stage_send, stage_recv;   // multi-round window staging only
    std::vector<HydroReverseRecord> host_send, host_recv, host_recv_small;
    std::vector<int> schedule;
    unsigned long long epoch = 0;
    unsigned int generation = 0;
    bool active = false;
    std::vector<HydroReversePeer> send_peers, recv_peers;
    std::vector<HydroReverseInlineMsg> send_inline, recv_inline;
    std::vector<MPI_Request> requests;
    std::vector<MPI_Status> statuses;
    std::vector<int> host_rows;          // a small exchange's touched rows, counted per peer on the host
    Kokkos::View<uint64_t *, GIZMO_KOKKOS_PINNED_HOST_SPACE> pinned_keys;
    Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE> pin_meta;
    Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE> pin_send_g;
    Kokkos::View<HydroReverseRecord *, GIZMO_KOKKOS_PINNED_HOST_SPACE> pin_send_rec;
    Kokkos::View<HydroReverseRecord *, GIZMO_KOKKOS_PINNED_HOST_SPACE> pin_recv_rec;
    Kokkos::View<HydroReverseRecord *, GIZMO_KOKKOS_PINNED_HOST_SPACE> pin_r2_send;
    Kokkos::View<HydroReverseRecord *, GIZMO_KOKKOS_PINNED_HOST_SPACE> pin_r2_recv;
    Kokkos::View<HydroReverseRecord *, GIZMO_KOKKOS_PINNED_HOST_SPACE> pin_xpmem_send;
    Kokkos::View<HydroReverseRecord *, GIZMO_KOKKOS_PINNED_HOST_SPACE> pin_xpmem_recv;
    Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE> pin_motion_rows;
    Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE> pin_run_off;
    Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE> pin_bad_flag;
};
HydroReverseBuffers hydro_reverse;
long long hydro_reverse_skip_hits = 0;
#ifdef OTH_P0_SCOREBOARD
struct HydroReverseSplitDiag {
    long long calls = 0;
    long long inline_full = 0;
    long long round2 = 0;
    double extract_s = 0.0;
    double r1_s = 0.0;
    double r2_s = 0.0;
    double commit_s = 0.0;
};
HydroReverseSplitDiag hydro_reverse_diag;
#endif
/* Up to this many rows, a sort or per-peer count is done on the host: a device sort or count kernel
   costs several launches and fences, which on a step with a few active cells exceed the work. */
constexpr int hydro_reverse_host_rows = 4096;
constexpr int hydro_reverse_count_tag = 27696;
constexpr int hydro_reverse_payload_tag = 27697;
static_assert(hydro_reverse_payload_tag <= 32767, "hydro reverse MPI tag exceeds the portable range");

constexpr particle_arena::FieldMask hydro_reverse_fields()
{
    using namespace particle_arena;
    return fields(FG_TIMEBIN)
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(METALS_EXACT_PAIRWISE_EXCHANGE)
        | fields(FG_HYDRO_ACCUM)
#endif
        ;
}

void hydro_reverse_require(bool success, const char *message)
{
    if(!success) {
        gizmo_fatal_hard_exit_reviewed(90009004, message, __FILE__, __LINE__, __FUNCTION__);
    }
}

template<class T>
void hydro_reverse_reserve(HydroReverseBuffer<T> &buffer, int n, const char *label)
{
    if(buffer.extent(0) < (size_t)n) {
        buffer = HydroReverseBuffer<T>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), n);
    }
}

KOKKOS_INLINE_FUNCTION int hydro_reverse_lower_bound(const int *ids, int n, int key)
{
    int lo = 0, hi = n;
    while(lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if(ids[mid] < key) {lo = mid + 1;} else {hi = mid;}
    }
    return lo;
}

int hydro_reverse_prefix(std::vector<HydroReversePeer> &peers)
{
    int total = 0;
    for(auto &peer : peers) {
        for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
            const int n = peer.count[cb];
            hydro_reverse_require(n >= 0 && n <= peer.ghost_count && n <= INT_MAX - total
                                  && (size_t)n <= INT_MAX / sizeof(HydroReverseRecord),
                                  "hydro reverse record count is out of bounds");
            peer.offset[cb] = total;
            total += n;
        }
    }
    return total;
}

} // namespace

long long nlr_reverse_skip_hits() {return hydro_reverse_skip_hits;}

void ghost_writeback_hydro_device_begin() try
{
    auto &wire = hydro_reverse;
    hydro_reverse_require(!wire.active, "hydro reverse exchange already active");
    wire.active = true;
    const auto epoch = ghost_provenance_epoch();
    const int n = ghost_get_num_ghosts();
    if(n == 0) {wire.epoch = epoch; return;}
    const auto exec = HydroReverseExec();
    if(wire.seen.extent(0) < (size_t)n) {
        wire.seen = HydroReverseBuffer<unsigned int>("hydro_reverse_seen", n);
        hydro_reverse_reserve(wire.touched, n, "hydro_reverse_touched");
    }
    if(++wire.generation == 0) {
        Kokkos::deep_copy(exec, wire.seen, 0u);
        ++wire.generation;
    }
    hydro_reverse_reserve(wire.counter, 1, "hydro_reverse_counter");
    Kokkos::deep_copy(exec, wire.counter, 0);
    if(wire.epoch != epoch || wire.owner.extent(0) < (size_t)n) {
        hydro_reverse_reserve(wire.owner, n, "hydro_reverse_provenance");
        /* An import that delivered its owner indices on the device (OTH-06 D3) publishes them there:
           a device copy instead of a host upload. */
        if(const int *device_home = ghost_get_home_index_device()) {
            Kokkos::deep_copy(exec, HydroReverseSlice<int>(wire.owner.data(), n),
                              Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(device_home, n));
        } else {
            hydro_reverse_require(gizmo_gpu_copy_to_device_staged(wire.owner.data(), ghost_get_home_index(),
                                                                (size_t)n * sizeof(int)),
                                  "hydro reverse could not publish owner provenance");
        }
        wire.epoch = epoch;
    }
    const int base = ghost_get_num_local();
    auto phase = particle_arena::device_begin(0, hydro_reverse_fields(), "hydro_reverse_zero");
    auto *p = phase.p;
    [[maybe_unused]] auto *cell = phase.cell;
    Kokkos::parallel_for("hydro_reverse_zero", Kokkos::RangePolicy<>(exec, 0, n), KOKKOS_LAMBDA(int g) {
        p[base + g].wakeup = 0;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        cell[base + g].dMass = 0;
#elif defined(METALS_EXACT_PAIRWISE_EXCHANGE)
        for(int k = 0; k < NUM_METAL_SPECIES; ++k) {cell[base + g].Dyield[k] = 0;}
#endif
    });
    particle_arena::device_end(phase);
} catch(...) {
    gizmo_fatal_hard_exit_reviewed(90009004, "hydro reverse prezero failed",
                                   __FILE__, __LINE__, __FUNCTION__);
}

bool ghost_writeback_hydro_device_is_active(void)
{
    return hydro_reverse.active;
}

HydroGhostTouches ghost_writeback_hydro_device_view()
{
    const auto &wire = hydro_reverse;
    if(!wire.active || !ghost_get_num_ghosts()) {return {};}
    return {wire.seen.data(), wire.touched.data(), wire.counter.data(),
            ghost_get_num_local(), ghost_get_num_ghosts(), wire.generation};
}

static void ghost_writeback_hydro_device_complete(const HydroReverseCallState &st,
                                                  particle_arena::DevicePhase *phase_ptr,
                                                  bool *phase_open_ptr)
{
    auto &wire = hydro_reverse;
    const auto exec = HydroReverseExec();
    const bool can_pin_small = !gizmo_gpu_is_host_backend()
        && Kokkos::SpaceAccessibility<HydroReverseExec, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
    const int base = st.base;
    const int n_peers = st.n_peers;
    const int ns = st.ns;
    const int n_req_r1 = st.n_req;
    const long long n_touched_ll = st.n_touched_ll;
    const long long total_touched = st.total_touched;
    const bool fast_no_allreduce = st.fast_no_allreduce;
    const bool ns_fast_packed = st.ns_fast_packed;
    const int *ranks = st.ranks;
    const auto &fast_cb_start = *st.fast_cb_start;
#ifdef OTH_P0_SCOREBOARD
    const double t_enter = st.t_enter;
    const double t_post = st.t_post;
#endif
    auto close_phase = [&]() {
        if(phase_open_ptr && *phase_open_ptr && phase_ptr) {
            particle_arena::device_end(*phase_ptr);
            *phase_open_ptr = false;
        }
    };

    constexpr size_t record_bytes = sizeof(HydroReverseRecord);
    constexpr int window_records = GIZMO_LET_WINDOW_BYTES / record_bytes;
    constexpr int inline_msg_bytes = (int)sizeof(HydroReverseInlineMsg);
    auto *requests = wire.requests.data();
    auto *statuses = wire.statuses.data();
    hydro_reverse_require(MPI_Waitall(n_req_r1, requests, statuses) == MPI_SUCCESS, "hydro reverse count exchange failed");
    for(int peer = 0; peer < n_peers; ++peer) {
        int bytes = 0;
        hydro_reverse_require(MPI_Get_count(&statuses[peer], MPI_BYTE, &bytes) == MPI_SUCCESS
                              && statuses[peer].MPI_SOURCE == ranks[peer]
                              && statuses[peer].MPI_TAG == hydro_reverse_count_tag
                              && bytes == inline_msg_bytes,
                              "hydro reverse invalid header length");
        std::copy_n(wire.recv_inline[peer].count, hydro_reverse_callbacks, wire.recv_peers[peer].count);
    }
    const int nr = hydro_reverse_prefix(wire.recv_peers);
    hydro_reverse_require((long long)ns == n_touched_ll, "hydro reverse lost touched ghosts");
    int ns_rem = 0, nr_rem = 0;
    bool any_inline_recv = false;
    for(int peer = 0; peer < n_peers; ++peer) {
        int s_tot = 0, r_tot = 0;
        for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
            s_tot += wire.send_peers[peer].count[cb];
            r_tot += wire.recv_peers[peer].count[cb];
        }
        const int r_inl = wire.recv_inline[peer].inline_n;
        hydro_reverse_require(r_inl == 0
                              || (fast_no_allreduce && hydro_reverse_inline_cap > 0
                                  && r_inl == r_tot && r_inl <= hydro_reverse_inline_cap),
                              "hydro reverse invalid inline count");
        if(wire.send_inline[peer].inline_n == 0) {ns_rem += s_tot;}
        if(r_inl == 0) {nr_rem += r_tot;}
        else {any_inline_recv = true;}
    }
#ifdef OTH_P0_SCOREBOARD
    const double t_r2_start = (ThisTask == 0) ? MPI_Wtime() : 0.0;
#endif

    int sliced = 0;
    if(!fast_no_allreduce && total_touched > window_records) {
        const int local_sliced = std::max(ns, nr) > window_records;
        hydro_reverse_require(MPI_Allreduce(&local_sliced, &sliced, 1, MPI_INT, MPI_LOR,
                                            MPI_COMM_WORLD) == MPI_SUCCESS,
                              "hydro reverse window size reduction failed");
    }
    if((fast_no_allreduce && ns == 0 && nr == 0) || (!n_peers && !sliced)) {
        close_phase();
#ifdef OTH_P0_SCOREBOARD
        if(ThisTask == 0) {
            ++hydro_reverse_diag.calls;
            ++hydro_reverse_diag.inline_full;
            hydro_reverse_diag.extract_s += t_post - t_enter;
            hydro_reverse_diag.r1_s += t_r2_start - t_post;
            if(hydro_reverse_diag.calls % 1000LL == 0LL) {
                printf("..hydro_rev_split (rank0, calls=%lld): inline_full=%lld round2=%lld extract_s=%.6f r1_s=%.6f r2_s=%.6f commit_s=%.6f\n",
                       hydro_reverse_diag.calls, hydro_reverse_diag.inline_full, hydro_reverse_diag.round2,
                       hydro_reverse_diag.extract_s, hydro_reverse_diag.r1_s,
                       hydro_reverse_diag.r2_s, hydro_reverse_diag.commit_s);
            }
        }
#endif
        return;
    }

    const bool skip_round2 = (fast_no_allreduce && !sliced && ns_rem == 0 && nr_rem == 0);
    GizmoLetMpiWindows windows = {};
    const bool on_window = n_peers && gizmo_gpu_let_mpi_windows(&windows) != 0;
    const bool staged_rounds = sliced || !on_window;
    const bool r2_send_host = !skip_round2 && !sliced && ns_rem > 0
        && (size_t)ns * record_bytes <= hydro_reverse_r2_host_max_bytes;
    const bool r2_recv_host = !skip_round2 && !sliced && nr_rem > 0
        && (size_t)nr * record_bytes <= hydro_reverse_r2_host_max_bytes;
    bool r2_send_pin = false, r2_recv_pin = false;
    bool xpmem_send_pin = false, xpmem_recv_pin = false;
    std::vector<int> xpmem_send_off, xpmem_recv_off;
    int xpmem_send_tot = 0, xpmem_recv_tot = 0;
    if(!skip_round2 && !sliced) {
        const size_t r2_fixed_cap = hydro_reverse_r2_host_max_bytes / record_bytes;
        if(r2_send_host && ns > 0 && (size_t)ns <= r2_fixed_cap) {
            try {
                /* Allocate once at fixed cap (never hipHostFree an MPI-registered pinned buffer mid-run). */
                if(wire.pin_r2_send.extent(0) == 0) {
                    wire.pin_r2_send = decltype(wire.pin_r2_send)(
                        Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_pin_r2_send"), r2_fixed_cap);
                }
                r2_send_pin = (wire.pin_r2_send.extent(0) >= (size_t)ns);
            } catch(const std::exception &) {
                r2_send_pin = false;
            }
        }
        if(r2_recv_host && nr > 0 && (size_t)nr <= r2_fixed_cap) {
            try {
                if(wire.pin_r2_recv.extent(0) == 0) {
                    wire.pin_r2_recv = decltype(wire.pin_r2_recv)(
                        Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_pin_r2_recv"), r2_fixed_cap);
                }
                r2_recv_pin = (wire.pin_r2_recv.extent(0) >= (size_t)nr);
            } catch(const std::exception &) {
                r2_recv_pin = false;
            }
        }
        if(on_window && gizmo_use_intranode_xpmem_pin()) {
            constexpr size_t hydro_reverse_xpmem_max_bytes = 8ULL * 1024ULL * 1024ULL;
            const size_t xpmem_cap_from_bytes = hydro_reverse_xpmem_max_bytes / record_bytes;
            const size_t xpmem_fixed_cap = (window_records > 0)
                ? std::min((size_t)window_records, xpmem_cap_from_bytes) : 0;
            if(!r2_send_host && ns_rem > 0 && xpmem_fixed_cap > 0) {
                xpmem_send_off.assign((size_t)n_peers, -1);
                for(int peer = 0; peer < n_peers; ++peer) {
                    if(wire.send_inline[peer].inline_n > 0 || !gizmo_peer_is_same_node(ranks[peer])) {continue;}
                    int pt = 0;
                    for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {pt += wire.send_peers[peer].count[cb];}
                    if(pt > 0) {
                        xpmem_send_off[(size_t)peer] = xpmem_send_tot;
                        xpmem_send_tot += pt;
                    }
                }
                if(xpmem_send_tot > 0 && (size_t)xpmem_send_tot <= xpmem_fixed_cap) {
                    try {
                        if(wire.pin_xpmem_send.extent(0) == 0) {
                            wire.pin_xpmem_send = decltype(wire.pin_xpmem_send)(
                                Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_pin_xpmem_send"),
                                xpmem_fixed_cap);
                        }
                        xpmem_send_pin = (wire.pin_xpmem_send.extent(0) >= (size_t)xpmem_send_tot);
                    } catch(const std::exception &) {
                        xpmem_send_pin = false;
                    }
                }
            }
            if(!r2_recv_host && nr_rem > 0 && xpmem_fixed_cap > 0) {
                xpmem_recv_off.assign((size_t)n_peers, -1);
                for(int peer = 0; peer < n_peers; ++peer) {
                    if(wire.recv_inline[peer].inline_n > 0 || !gizmo_peer_is_same_node(ranks[peer])) {continue;}
                    int pt = 0;
                    for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {pt += wire.recv_peers[peer].count[cb];}
                    if(pt > 0) {
                        xpmem_recv_off[(size_t)peer] = xpmem_recv_tot;
                        xpmem_recv_tot += pt;
                    }
                }
                if(xpmem_recv_tot > 0 && (size_t)xpmem_recv_tot <= xpmem_fixed_cap) {
                    try {
                        if(wire.pin_xpmem_recv.extent(0) == 0) {
                            wire.pin_xpmem_recv = decltype(wire.pin_xpmem_recv)(
                                Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_pin_xpmem_recv"),
                                xpmem_fixed_cap);
                        }
                        xpmem_recv_pin = (wire.pin_xpmem_recv.extent(0) >= (size_t)xpmem_recv_tot);
                    } catch(const std::exception &) {
                        xpmem_recv_pin = false;
                    }
                }
            }
        }
    }
    char *send_base = nullptr, *recv_base = nullptr;
    int payload_rounds = 0;

    if(!skip_round2) {
        bool gpu_packed = false;
        if(ns_rem > 0) {
            if(ns_fast_packed) {
                HydroReverseRecord *hsend_ptr = nullptr;
                if(r2_send_pin) {
                    hsend_ptr = wire.pin_r2_send.data();
                } else {
                    wire.host_send.resize(ns);
                    hsend_ptr = wire.host_send.data();
                }
                for(int peer = 0; peer < n_peers; ++peer) {
                    if(wire.send_inline[peer].inline_n > 0) {continue;}
                    for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
                        const int cnt = wire.send_peers[peer].count[cb];
                        if(cnt > 0) {
                            const int src_at = fast_cb_start[(size_t)peer * hydro_reverse_callbacks + cb];
                            std::copy_n(wire.pin_send_rec.data() + src_at, cnt,
                                        hsend_ptr + wire.send_peers[peer].offset[cb]);
                        }
                    }
                }
                if(!r2_send_host) {
                    if(staged_rounds) {
                        hydro_reverse_reserve(wire.stage_send, ns, "hydro_reverse_stage_send");
                        send_base = reinterpret_cast<char *>(wire.stage_send.data());
                    } else {
                        send_base = reinterpret_cast<char *>(windows.send[0]);
                    }
                    hydro_reverse_require(gizmo_gpu_copy_to_device_staged(send_base, hsend_ptr,
                                                                          (size_t)ns * record_bytes),
                                          "hydro reverse fast-packed tail upload failed");
                    if(xpmem_send_pin) {
                        for(int peer = 0; peer < n_peers; ++peer) {
                            const int xoff = xpmem_send_off[(size_t)peer];
                            if(xoff < 0) {continue;}
                            int pt = 0;
                            for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {pt += wire.send_peers[peer].count[cb];}
                            std::copy_n(hsend_ptr + wire.send_peers[peer].offset[0], pt,
                                        wire.pin_xpmem_send.data() + xoff);
                        }
                    }
                }
            } else {
                hydro_reverse_require(phase_ptr != nullptr && phase_open_ptr != nullptr && *phase_open_ptr,
                                      "hydro reverse missing open phase for sync pack");
                const auto *p = phase_ptr->p;
                [[maybe_unused]] const auto *cell = phase_ptr->cell;
                if(staged_rounds) {
                    hydro_reverse_reserve(wire.stage_send, ns, "hydro_reverse_stage_send");
                    send_base = reinterpret_cast<char *>(wire.stage_send.data());
                } else {
                    send_base = reinterpret_cast<char *>(windows.send[0]);
                }
                auto host_peers = HydroReverseHost<HydroReversePeer>(wire.send_peers.data(), n_peers);
                hydro_reverse_reserve(wire.peers, n_peers, "hydro_reverse_peer_layout");
                auto device_peers = HydroReverseSlice<HydroReversePeer>(wire.peers.data(), n_peers);
                Kokkos::deep_copy(exec, device_peers, host_peers);
                auto *send = reinterpret_cast<HydroReverseRecord *>(send_base);
                const int *owners = wire.owner.data();
                for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
                    const int n = st.n_compact[cb];
                    if(!n) {continue;}
                    const int *rows = wire.compact[cb].data();
                    Kokkos::parallel_for("hydro_reverse_pack", Kokkos::RangePolicy<>(exec, 0, n),
                        KOKKOS_LAMBDA(int k) {
                            const int g = rows[k];
                            int lo = 0, hi = n_peers;
                            while(lo < hi) {
                                const int mid = lo + (hi - lo) / 2;
                                const auto &range = device_peers[mid];
                                if(range.first_ghost + range.ghost_count <= g) {lo = mid + 1;} else {hi = mid;}
                            }
                            const auto &range = device_peers[lo];
                            const int i = range.offset[cb] + k - hydro_reverse_lower_bound(rows, n, range.first_ghost);
                            HydroReverseRecord record{};
                            record.owner = owners[g];
                            if(cb == 0) {record.wake = p[base + g].wakeup;}
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                            if(cb == 1) {record.mass = cell[base + g].dMass;}
#elif defined(METALS_EXACT_PAIRWISE_EXCHANGE)
                            if(cb == 1) {
                                for(int m = 0; m < NUM_METAL_SPECIES; ++m) {record.metals[m] = cell[base + g].Dyield[m];}
                            }
#endif
                            send[i] = record;
                        });
                }
                gpu_packed = true;
            }
        }
        /* Enqueue async D2H into persistent pinned host buffers before the single payload fence
         * so small Round-2 sends and single-round intra-node XPMEM sends avoid a second fence. */
        if(gpu_packed && r2_send_pin && ns_rem > 0) {
            Kokkos::deep_copy(exec,
                Kokkos::subview(wire.pin_r2_send, std::make_pair(size_t(0), (size_t)ns)),
                HydroReverseSlice<const HydroReverseRecord>(reinterpret_cast<const HydroReverseRecord *>(send_base), ns));
        } else if(gpu_packed && xpmem_send_pin && ns_rem > 0) {
            const auto *sptr = reinterpret_cast<const HydroReverseRecord *>(send_base);
            for(int peer = 0; peer < n_peers; ++peer) {
                const int xoff = xpmem_send_off[(size_t)peer];
                if(xoff < 0) {continue;}
                int pt = 0;
                for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {pt += wire.send_peers[peer].count[cb];}
                const int off = wire.send_peers[peer].offset[0];
                Kokkos::deep_copy(exec,
                    Kokkos::subview(wire.pin_xpmem_send, std::make_pair((size_t)xoff, (size_t)(xoff + pt))),
                    HydroReverseSlice<const HydroReverseRecord>(sptr + off, pt));
            }
        }
        /* Payload packed, and no earlier phase's kernel still reads a receive window, before MPI. */
        if(gpu_packed || (nr_rem > 0 && on_window && !r2_recv_host)) {
            exec.fence("hydro reverse payload ready");
        }
        close_phase();
        if(gpu_packed && r2_send_host && !r2_send_pin && ns_rem > 0) {
            wire.host_send.resize(ns);
            hydro_reverse_require(gizmo_gpu_copy_from_device_staged(wire.host_send.data(), send_base,
                                                                    (size_t)ns * record_bytes),
                                  "hydro reverse small round-2 send D2H failed");
        }
        if(nr_rem > 0) {
            if(r2_recv_host) {
                if(!r2_recv_pin) {wire.host_recv.resize(nr);}
            } else if(staged_rounds) {
                hydro_reverse_reserve(wire.stage_recv, nr, "hydro_reverse_stage_recv");
                recv_base = reinterpret_cast<char *>(wire.stage_recv.data());
            } else {
                recv_base = reinterpret_cast<char *>(windows.recv[0]);
            }
        }
        int *pending = nullptr, *offered = nullptr, *send_counts = nullptr, *recv_counts = nullptr;
        int *send_first = nullptr, *recv_first = nullptr;
        if(sliced) {
            wire.schedule.assign(4 * (size_t)NTask + 2 * (size_t)n_peers, 0);
            pending = wire.schedule.data();
            offered = pending + NTask;
            send_counts = offered + NTask;
            recv_counts = send_counts + NTask;
            send_first = recv_counts + NTask;
            recv_first = send_first + n_peers;
            for(int peer = 0; peer < n_peers; ++peer) {
                for(int n : wire.send_peers[peer].count) {pending[ranks[peer]] += n;}
            }
        }
        if(!on_window && !r2_send_host) {
            wire.host_send.resize(std::min(ns, window_records));
        }
        if(!on_window && !r2_recv_host) {
            wire.host_recv.resize(std::min(nr, window_records));
        }
        for(int parity = 0, more = 1; more; parity ^= 1) {
            more = 0;
            if(sliced) {
                more = gizmo_peer_window_step(NTask, window_records, window_records, pending, offered,
                                              send_counts, recv_counts) == PeerWindowStep::More;
            }
            char *send_win = r2_send_pin ? reinterpret_cast<char *>(wire.pin_r2_send.data())
                : ((r2_send_host || !on_window) ? reinterpret_cast<char *>(wire.host_send.data())
                                                : reinterpret_cast<char *>(windows.send[parity]));
            char *recv_win = r2_recv_pin ? reinterpret_cast<char *>(wire.pin_r2_recv.data())
                : ((r2_recv_host || !on_window) ? reinterpret_cast<char *>(wire.host_recv.data())
                                                : reinterpret_cast<char *>(windows.recv[parity]));
            /* A peer's callbacks form one ordered run. Intersect the accepted
             * peer span with each callback and scatter into the original layout. */
            auto stream_slice = [&](int peer, int cb, bool sending, int &first, int &n, int &at, size_t &cursor) {
                const auto &range = sending ? wire.send_peers[peer] : wire.recv_peers[peer];
                const int inl = sending ? wire.send_inline[peer].inline_n : wire.recv_inline[peer].inline_n;
                if(inl > 0) {first = 0; n = 0; at = 0; return;}
                const int count = range.count[cb], offset = range.offset[cb];
                first = 0;
                n = count;
                if(sliced) {
                    const int start = sending ? send_first[peer] : recv_first[peer];
                    const int allowed = sending ? send_counts[ranks[peer]] : recv_counts[ranks[peer]];
                    const int cb_start = offset - range.offset[0];
                    first = std::clamp(start - cb_start, 0, count);
                    const int last = std::clamp(start + allowed - cb_start, 0, count);
                    n = last - first;
                }
                if(!staged_rounds || (sending ? r2_send_host : r2_recv_host)) {at = offset; return;}
                at = (int)cursor;
                cursor += (size_t)n;
                hydro_reverse_require(cursor <= (size_t)window_records, "hydro reverse window round overflows");
            };
            if(staged_rounds && !r2_send_host) {
                size_t out = 0;
                for(int peer = 0; peer < n_peers; ++peer) {
                    const auto &send = wire.send_peers[peer];
                    for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
                        int first, n, at;
                        stream_slice(peer, cb, true, first, n, at, out);
                        if(n <= 0) {continue;}
                        const auto *src = wire.stage_send.data() + send.offset[cb] + first;
                        auto *dst = reinterpret_cast<HydroReverseRecord *>(send_win) + at;
                        if(on_window) {
                            Kokkos::deep_copy(exec, HydroReverseSlice<HydroReverseRecord>(dst, n),
                                              HydroReverseSlice<const HydroReverseRecord>(src, n));
                        } else {
                            hydro_reverse_require(gizmo_gpu_copy_from_device_staged(dst, src, (size_t)n * record_bytes),
                                                  "hydro reverse staging send failed");
                        }
                    }
                }
                if(on_window && out) {exec.fence("hydro reverse window round ready");}
            }
            int n_req = 0;
            size_t in = 0, out = 0;
            for(int peer = 0; peer < n_peers; ++peer) {
                const int rx_off = xpmem_recv_pin ? xpmem_recv_off[(size_t)peer] : -1;
                const int rx_base_off = wire.recv_peers[peer].offset[0];
                for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
                    int first, n, at;
                    stream_slice(peer, cb, false, first, n, at, in);
                    if(n <= 0) {continue;}
                    char *rbuf_ptr = (rx_off >= 0)
                        ? reinterpret_cast<char *>(wire.pin_xpmem_recv.data() + rx_off + (at - rx_base_off))
                        : (recv_win + (size_t)at * record_bytes);
                    hydro_reverse_require(MPI_Irecv(rbuf_ptr,
                                                    n * (int)record_bytes, MPI_BYTE, ranks[peer],
                                                    hydro_reverse_payload_tag, MPI_COMM_WORLD, &requests[n_req++]) == MPI_SUCCESS,
                                          "hydro reverse device receive failed");
                }
            }
            const int n_recv_req = n_req;
            for(int peer = 0; peer < n_peers; ++peer) {
                const int sx_off = xpmem_send_pin ? xpmem_send_off[(size_t)peer] : -1;
                const int sx_base_off = wire.send_peers[peer].offset[0];
                for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
                    int first, n, at;
                    stream_slice(peer, cb, true, first, n, at, out);
                    if(n <= 0) {continue;}
                    char *sbuf_ptr = (sx_off >= 0)
                        ? reinterpret_cast<char *>(wire.pin_xpmem_send.data() + sx_off + (at - sx_base_off))
                        : (send_win + (size_t)at * record_bytes);
                    hydro_reverse_require(MPI_Isend(sbuf_ptr,
                                                    n * (int)record_bytes, MPI_BYTE, ranks[peer],
                                                    hydro_reverse_payload_tag, MPI_COMM_WORLD, &requests[n_req++]) == MPI_SUCCESS,
                                          "hydro reverse device send failed");
                }
            }
            hydro_reverse_require(MPI_Waitall(n_req, requests, statuses) == MPI_SUCCESS, "hydro reverse payload exchange failed");
            int q = 0;
            size_t back = 0;
            for(int peer = 0; peer < n_peers; ++peer) {
                const auto &receive = wire.recv_peers[peer];
                for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
                    int first, n, at;
                    stream_slice(peer, cb, false, first, n, at, back);
                    if(n <= 0) {continue;}
                    int bytes = 0;
                    hydro_reverse_require(q < n_recv_req && MPI_Get_count(&statuses[q], MPI_BYTE, &bytes) == MPI_SUCCESS
                                          && statuses[q].MPI_SOURCE == ranks[peer] && statuses[q].MPI_TAG == hydro_reverse_payload_tag
                                          && bytes == n * (int)record_bytes, "hydro reverse invalid payload length");
                    ++q;
                    if(staged_rounds && !r2_recv_host) {
                        auto *dst = wire.stage_recv.data() + receive.offset[cb] + first;
                        const auto *src = reinterpret_cast<const HydroReverseRecord *>(recv_win) + at;
                        if(on_window) {
                            Kokkos::deep_copy(exec, HydroReverseSlice<HydroReverseRecord>(dst, n),
                                              HydroReverseSlice<const HydroReverseRecord>(src, n));
                        } else {
                            hydro_reverse_require(gizmo_gpu_copy_to_device_staged(dst, src, (size_t)n * record_bytes),
                                                  "hydro reverse staging receive failed");
                        }
                    }
                }
            }
            if(xpmem_recv_pin && !st.suppress_apply && recv_base) {
                auto *d_recv = reinterpret_cast<HydroReverseRecord *>(recv_base);
                for(int peer = 0; peer < n_peers; ++peer) {
                    const int rx_off = xpmem_recv_off[(size_t)peer];
                    if(rx_off < 0) {continue;}
                    int pt = 0;
                    for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {pt += wire.recv_peers[peer].count[cb];}
                    const int off = wire.recv_peers[peer].offset[0];
                    Kokkos::deep_copy(exec,
                        HydroReverseSlice<HydroReverseRecord>(d_recv + off, pt),
                        Kokkos::subview(wire.pin_xpmem_recv, std::make_pair((size_t)rx_off, (size_t)(rx_off + pt))));
                }
            }
            if(on_window && staged_rounds && !r2_recv_host && back) {exec.fence("hydro reverse window round drained");}
            if(n_req) {++payload_rounds;}
            if(sliced) {
                for(int peer = 0; peer < n_peers; ++peer) {
                    send_first[peer] += send_counts[ranks[peer]];
                    recv_first[peer] += recv_counts[ranks[peer]];
                }
            }
        }
    } else {
        close_phase();
    }
#ifdef OTH_P0_SCOREBOARD
    const double t_commit_start = (ThisTask == 0) ? MPI_Wtime() : 0.0;
#endif
    const long long hbm_win_bytes = (!skip_round2 && !r2_send_host && on_window)
        ? (long long)ns_rem * (long long)record_bytes : 0LL;
    if(n_peers) {
        const int rev_win_mode = skip_round2 ? 2 : ((on_window && !r2_send_host && !r2_recv_host) ? 1 : 0);
        ghost_exchange_note_reverse_window(rev_win_mode, payload_rounds, hbm_win_bytes);
    }
    /* Multi-round staging is transient: not held in HBM between exchanges. */
    if(staged_rounds) {wire.stage_send = {};}

    bool received_wakeups = false;
    for(int peer = 0; peer < n_peers; ++peer) {received_wakeups |= wire.recv_peers[peer].count[0] > 0;}

    auto finish_diag = [&]() {
#ifdef OTH_P0_SCOREBOARD
        if(ThisTask == 0) {
            const double t_end = MPI_Wtime();
            ++hydro_reverse_diag.calls;
            if(skip_round2) {++hydro_reverse_diag.inline_full;} else {++hydro_reverse_diag.round2;}
            hydro_reverse_diag.extract_s += t_post - t_enter;
            hydro_reverse_diag.r1_s += t_r2_start - t_post;
            hydro_reverse_diag.r2_s += t_commit_start - t_r2_start;
            hydro_reverse_diag.commit_s += t_end - t_commit_start;
            if(hydro_reverse_diag.calls % 1000LL == 0LL) {
                printf("..hydro_rev_split (rank0, calls=%lld): inline_full=%lld round2=%lld extract_s=%.6f r1_s=%.6f r2_s=%.6f commit_s=%.6f\n",
                       hydro_reverse_diag.calls, hydro_reverse_diag.inline_full, hydro_reverse_diag.round2,
                       hydro_reverse_diag.extract_s, hydro_reverse_diag.r1_s,
                       hydro_reverse_diag.r2_s, hydro_reverse_diag.commit_s);
            }
        }
#endif
    };

    if(nr == 0 || st.suppress_apply) {wire.stage_recv = {}; finish_diag(); return;}

    const bool all_recv_on_host = !sliced && (nr_rem == 0 || r2_recv_host);
    bool small_host_commit = all_recv_on_host && can_pin_small && nr <= hydro_reverse_small_max;
    if(small_host_commit) {
        try {
            if(wire.pinned_keys.extent(0) < (size_t)nr) {
                wire.pinned_keys = decltype(wire.pinned_keys)(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_host_keys"), nr);
            }
            if(wire.pin_recv_rec.extent(0) < (size_t)hydro_reverse_small_max) {
                wire.pin_recv_rec = decltype(wire.pin_recv_rec)(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_pin_recv_rec"),
                    hydro_reverse_small_max);
            }
            if(wire.pin_motion_rows.extent(0) < (size_t)hydro_reverse_small_max) {
                wire.pin_motion_rows = decltype(wire.pin_motion_rows)(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_pin_motion"),
                    hydro_reverse_small_max);
            }
            if(wire.pin_run_off.extent(0) < (size_t)(hydro_reverse_small_max + 1)) {
                wire.pin_run_off = decltype(wire.pin_run_off)(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_pin_run_off"),
                    hydro_reverse_small_max + 1);
            }
            if(wire.pin_bad_flag.extent(0) < 1) {
                wire.pin_bad_flag = decltype(wire.pin_bad_flag)(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_pin_bad"), 1);
            }
            hydro_reverse_reserve(wire.bad_flag, 1, "hydro_reverse_bad_flag");
        } catch(const std::exception &) {
            small_host_commit = false;
        }
    }

    if(small_host_commit) {
        wire.host_recv_small.resize(nr);
        const HydroReverseRecord *rsrc_small = r2_recv_pin ? wire.pin_r2_recv.data() : wire.host_recv.data();
        for(int peer = 0; peer < n_peers; ++peer) {
            int peer_tot = 0;
            for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {peer_tot += wire.recv_peers[peer].count[cb];}
            if(peer_tot <= 0) {continue;}
            const int off = wire.recv_peers[peer].offset[0];
#if !defined(METALS_EXACT_PAIRWISE_EXCHANGE)
            if(wire.recv_inline[peer].inline_n > 0) {
                std::copy_n(wire.recv_inline[peer].rec, peer_tot, wire.host_recv_small.data() + off);
            } else
#endif
            {
                std::copy_n(rsrc_small + off, peer_tot, wire.host_recv_small.data() + off);
            }
        }
        const int owner_gas_end = N_gas;
        hydro_reverse_require(st.epoch == ghost_provenance_epoch(), "hydro reverse invalid epoch");
        uint64_t *keys = wire.pinned_keys.data();
        for(int r = 0; r < nr; ++r) {
            const int owner = wire.host_recv_small[r].owner;
            hydro_reverse_require(owner >= 0 && owner < base && owner < owner_gas_end && wire.host_recv_small[r].wake >= 0,
                                  "hydro reverse invalid owner or wake");
            keys[r] = (uint64_t(owner) << 32) | uint32_t(r);
        }
        if(nr > 1) {std::sort(keys, keys + nr);}
        int n_motion = 0;
        for(int r = 0; r < nr; ++r) {
            const int owner = int(keys[r] >> 32);
            wire.pin_recv_rec[r] = wire.host_recv_small[uint32_t(keys[r])];
            if(r == 0 || owner != wire.pin_motion_rows[n_motion - 1]) {
                wire.pin_run_off[n_motion] = r;
                wire.pin_motion_rows[n_motion] = owner;
                ++n_motion;
            }
        }
        wire.pin_run_off[n_motion] = nr;
        hydro_reverse_require(n_motion >= 1 && n_motion <= nr, "hydro reverse motion count is invalid");

        constexpr bool pin_bad_dev_ok =
            Kokkos::SpaceAccessibility<HydroReverseExec, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
        int *d_bad = nullptr;
        if constexpr (pin_bad_dev_ok) {
            /* Safe to clear on host: previous commit fenced before returning. Plain store on device
             * (portable over PCIe without system-scope atomics); every fault lane stores 1. */
            wire.pin_bad_flag[0] = 0;
            d_bad = wire.pin_bad_flag.data();
        } else {
            Kokkos::deep_copy(exec, wire.bad_flag, 0);
            d_bad = wire.bad_flag.data();
        }
        const HydroReverseRecord *pin_recs = wire.pin_recv_rec.data();
        const int *pin_owners = wire.pin_motion_rows.data();
        const int *pin_off = wire.pin_run_off.data();
        GIZMO_GPU_ENSURE_ALL_FRESH();
        auto commit = particle_arena::device_begin(particle_arena::fields(particle_arena::FG_GEOM),
                                                   hydro_reverse_fields(), "hydro_reverse_commit_small");
        auto *owner_p = commit.p;
        [[maybe_unused]] auto *owner_cell = commit.cell;
        const auto wakeups = wakeup_sidecar_device_view();
        Kokkos::parallel_for("hydro_reverse_commit_small", Kokkos::RangePolicy<>(exec, 0, n_motion),
            KOKKOS_LAMBDA(int u) {
                const int owner = pin_owners[u];
                if(owner_p[owner].Type != 0) {
                    if constexpr (pin_bad_dev_ok) {*d_bad = 1;}
                    else {Kokkos::atomic_store(d_bad, 1);}
                    return;
                }
                int wake = owner_p[owner].wakeup;
                bool publish_wake = false;
                const int k0 = pin_off[u], k1 = pin_off[u + 1];
                for(int k = k0; k < k1; ++k) {
                    const auto &record = pin_recs[k];
                    if(record.wake) {
                        wake = wake > record.wake ? wake : record.wake;
                        publish_wake = true;
                    }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                    else {owner_cell[owner].dMass += record.mass;}
#elif defined(METALS_EXACT_PAIRWISE_EXCHANGE)
                    else {
                        for(int m = 0; m < NUM_METAL_SPECIES; ++m) {owner_cell[owner].Dyield[m] += record.metals[m];}
                    }
#endif
                }
                if(publish_wake) {
                    owner_p[owner].wakeup = wake;
                    wakeup_sidecar_mark_device(wakeups, owner);
                }
            });
        particle_arena::device_end(commit);
        hydro_reverse_require(gizmo_gpu_check_launch_error("hydro_reverse_commit_small", n_motion) == 0,
                              "hydro reverse small owner commit launch failed");
        if constexpr (!pin_bad_dev_ok) {
            Kokkos::deep_copy(exec, Kokkos::subview(wire.pin_bad_flag, std::make_pair(size_t(0), size_t(1))),
                              HydroReverseSlice<int>(d_bad, 1));
        }
        /* hydro_reverse_commit_small only mutates wakeup / dMass / Dyield (never Pos/Vel/Mass/
         * KernelRadius/Ti_current); process_wakeups() raises tree bounds/sidx after waking.
         * Fence once before checking pin_bad_flag and releasing/reusing pinned/stage buffers. */
        exec.fence("hydro reverse owner commit complete");
        hydro_reverse_require(gizmo_gpu_check_last_error("hydro_reverse_commit_small", n_motion, 0) == 0,
                              "hydro reverse small owner commit failed");
        hydro_reverse_require(wire.pin_bad_flag[0] == 0, "hydro reverse invalid owner type");
        if(received_wakeups) {NeedToWakeupParticles_local = 1;}
        if(staged_rounds) {wire.stage_recv = {};}
        finish_diag();
        return;
    }

    /* Large-receive or non-pinned-accessible fallback: materialize all received records in recv_base. */
    if(!recv_base) {
        if(!on_window || nr > window_records) {
            hydro_reverse_reserve(wire.stage_recv, nr, "hydro_reverse_stage_recv");
            recv_base = reinterpret_cast<char *>(wire.stage_recv.data());
        } else {
            recv_base = reinterpret_cast<char *>(windows.recv[0]);
        }
    }
    if(all_recv_on_host) {
        if(r2_recv_pin && !any_inline_recv) {
            Kokkos::deep_copy(exec,
                HydroReverseSlice<HydroReverseRecord>(reinterpret_cast<HydroReverseRecord *>(recv_base), nr),
                Kokkos::subview(wire.pin_r2_recv, std::make_pair(size_t(0), (size_t)nr)));
        } else {
            wire.host_recv_small.resize(nr);
            const HydroReverseRecord *rsrc = r2_recv_pin ? wire.pin_r2_recv.data() : wire.host_recv.data();
            for(int peer = 0; peer < n_peers; ++peer) {
                int peer_tot = 0;
                for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {peer_tot += wire.recv_peers[peer].count[cb];}
                if(peer_tot <= 0) {continue;}
                const int off = wire.recv_peers[peer].offset[0];
#if !defined(METALS_EXACT_PAIRWISE_EXCHANGE)
                if(wire.recv_inline[peer].inline_n > 0) {
                    std::copy_n(wire.recv_inline[peer].rec, peer_tot, wire.host_recv_small.data() + off);
                } else
#endif
                {
                    std::copy_n(rsrc + off, peer_tot, wire.host_recv_small.data() + off);
                }
            }
            hydro_reverse_require(gizmo_gpu_copy_to_device_staged(recv_base, wire.host_recv_small.data(),
                                                                  (size_t)nr * record_bytes),
                                  "hydro reverse host-assembled receive upload failed");
        }
    } else if(any_inline_recv) {
#if !defined(METALS_EXACT_PAIRWISE_EXCHANGE)
        for(int peer = 0; peer < n_peers; ++peer) {
            const int inl = wire.recv_inline[peer].inline_n;
            if(inl <= 0) {continue;}
            const int off = wire.recv_peers[peer].offset[0];
            hydro_reverse_require(gizmo_gpu_copy_to_device_staged(recv_base + (size_t)off * record_bytes,
                                                                  wire.recv_inline[peer].rec,
                                                                  (size_t)inl * record_bytes),
                                  "hydro reverse inline receive upload failed");
        }
#endif
    }

    // Small receives use the same host sort as before. The validation reduction publishes
    // the pinned keys to the host, and the commit reads the sorted keys in place.
    bool host_sort = nr > 1 && nr <= hydro_reverse_host_rows &&
        Kokkos::SpaceAccessibility<HydroReverseExec, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
    if(host_sort && wire.pinned_keys.extent(0) < (size_t)nr) {
        try {
            wire.pinned_keys = decltype(wire.pinned_keys)(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_host_keys"), nr);
        } catch(const std::exception &) {
            host_sort = false;
        }
    }
    if(!host_sort) {hydro_reverse_reserve(wire.order, nr, "hydro_reverse_owner_order");}
    auto *keys = host_sort ? wire.pinned_keys.data() : wire.order.data();
    const auto *records = reinterpret_cast<const HydroReverseRecord *>(recv_base);
    int bad_owner = 0;
    const int owner_gas_end = N_gas;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto validation = particle_arena::device_begin(particle_arena::fields(particle_arena::FG_GEOM), 0, "hydro_reverse_validate");
    const auto *owner_particles = validation.p;
    Kokkos::parallel_reduce("hydro_reverse_validate", Kokkos::RangePolicy<>(exec, 0, nr),
        KOKKOS_LAMBDA(int r, int &bad) {
            const int owner = records[r].owner;
            if(owner < 0 || owner >= base || owner >= owner_gas_end || owner_particles[owner].Type != 0 || records[r].wake < 0) {bad++; return;}
            keys[r] = (uint64_t(owner) << 32) | uint32_t(r);
        }, bad_owner);
    particle_arena::device_end(validation);
    hydro_reverse_require(!bad_owner && st.epoch == ghost_provenance_epoch(), "hydro reverse invalid owner or epoch");
    if(host_sort) {
        std::sort(keys, keys + nr);
    } else if(nr > 1) {
        Kokkos::sort(exec, HydroReverseSlice<uint64_t>(keys, nr));
    }

    /* hydro_reverse_commit only mutates wakeup / dMass / Dyield (never Pos/Vel/Mass/
     * KernelRadius/Ti_current); process_wakeups() raises tree bounds/sidx after waking. */
    auto commit = particle_arena::device_begin(0, hydro_reverse_fields(), "hydro_reverse_commit");
    auto *owner_p = commit.p;
    [[maybe_unused]] auto *owner_cell = commit.cell;
    const auto wakeups = wakeup_sidecar_device_view();
    Kokkos::parallel_for("hydro_reverse_commit", Kokkos::RangePolicy<>(exec, 0, nr), KOKKOS_LAMBDA(int r) {
        const int owner = keys[r] >> 32;
        if(r && (keys[r - 1] >> 32) == uint64_t(owner)) {return;}
        int wake = owner_p[owner].wakeup;
        bool publish_wake = false;
        for(int k = r; k < nr && (keys[k] >> 32) == uint64_t(owner); ++k) {
            const auto &record = records[uint32_t(keys[k])];
            if(record.wake) {
                wake = wake > record.wake ? wake : record.wake;
                publish_wake = true;
            }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            else {owner_cell[owner].dMass += record.mass;}
#elif defined(METALS_EXACT_PAIRWISE_EXCHANGE)
            else {
                for(int m = 0; m < NUM_METAL_SPECIES; ++m) {owner_cell[owner].Dyield[m] += record.metals[m];}
            }
#endif
        }
        if(publish_wake) {
            owner_p[owner].wakeup = wake;
            wakeup_sidecar_mark_device(wakeups, owner);
        }
    });
    particle_arena::device_end(commit);
    exec.fence("hydro reverse owner commit complete");
    hydro_reverse_require(gizmo_gpu_check_last_error("hydro_reverse_commit", nr, 0) == 0,
                          "hydro reverse owner commit launch failed");
    if(received_wakeups) {NeedToWakeupParticles_local = 1;}
    if(staged_rounds) {wire.stage_recv = {};}
    finish_diag();
}

void ghost_writeback_hydro_device_end(bool extract_wakeups,
                                      void (*on_r1_posted)(void *),
                                      void *on_r1_ctx,
                                      const int *d_need_wakeup,
                                      int *need_wakeup_out,
                                      bool (*on_fenced)(void *),
                                      void *on_fenced_ctx) try
{
    auto &wire = hydro_reverse;
    hydro_reverse_require(wire.active, "hydro reverse exchange was not opened");
    wire.active = false;
    ghost_write_detector_register_writeback();
    if(NTask <= 1) {
        if(on_fenced) {
            HydroReverseExec().fence("hydro reverse on_fenced");
            if(!on_fenced(on_fenced_ctx)) {
                if(!gizmo_controlled_stop_local_reason()) {
                    gizmo_request_controlled_stop(90009004,
                        "hydro reverse on_fenced callback reported failure",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                if(need_wakeup_out) {*need_wakeup_out = 0;}
                return;
            }
        }
        if(d_need_wakeup && need_wakeup_out) {
            int nw_val = 1;
            if(!gizmo_gpu_copy_from_device_staged(&nw_val, d_need_wakeup, sizeof(int))) {nw_val = 1;}
            *need_wakeup_out = nw_val;
        }
        return;
    }
#ifdef OTH_P0_SCOREBOARD
    const double t_enter = (ThisTask == 0) ? MPI_Wtime() : 0.0;
#endif
    const int *ranks = nullptr, *forward_send = nullptr, *forward_recv = nullptr;
    int n_peers = 0;
    hydro_reverse_require(ghost_wb_peer_topology(&ranks, &n_peers, &forward_send, &forward_recv),
                          "hydro reverse peer map is unavailable");

    const auto exec = HydroReverseExec();
    const int base = ghost_get_num_local(), n_ghost = ghost_get_num_ghosts();
    hydro_reverse_require(n_peers || !n_ghost, "hydro reverse zero-peer rank has ghosts");
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    constexpr bool mass_callback = true;
#else
    constexpr bool mass_callback = false;
#endif
    const bool can_pin_small = !gizmo_gpu_is_host_backend()
        && Kokkos::SpaceAccessibility<HydroReverseExec, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;

    /* With no callback to extract there is nothing to read back or scan. */
    int n_seen = 0;
    int n_compact[hydro_reverse_callbacks]{};
    particle_arena::DevicePhase phase{};
    bool phase_open = false;
    bool ns_fast_packed = false;
    bool used_small_extract = false;
    bool need_wakeup_read = false;
    bool on_fenced_invoked = false;
    bool on_fenced_ok = true;
    auto close_phase = [&]() {
        if(phase_open) {
            particle_arena::device_end(phase);
            phase_open = false;
        }
    };
    auto invoke_on_fenced_once = [&]() {
        if(!on_fenced || on_fenced_invoked) {return;}
        on_fenced_invoked = true;
        on_fenced_ok = on_fenced(on_fenced_ctx);
        if(!on_fenced_ok) {
            if(!gizmo_controlled_stop_local_reason()) {
                gizmo_request_controlled_stop(90009004,
                    "hydro reverse on_fenced callback reported failure",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            close_phase();
            n_seen = 0;
            for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {n_compact[cb] = 0;}
            ns_fast_packed = true;
            used_small_extract = true;
            need_wakeup_read = true;
            if(need_wakeup_out) {*need_wakeup_out = 0;}
        }
    };

#if (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)) && !defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    if(can_pin_small && n_ghost && (extract_wakeups || mass_callback || d_need_wakeup != nullptr)) {
        hydro_reverse_require(wire.epoch == ghost_provenance_epoch(),
                              "hydro reverse provenance epoch mismatch");
        bool small_extract_ready = true;
        try {
            if(wire.pin_meta.extent(0) < 5) {
                wire.pin_meta = decltype(wire.pin_meta)(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_pin_meta"), 5);
            }
            if(wire.pin_send_g.extent(0) < (size_t)(2 * hydro_reverse_small_max)) {
                wire.pin_send_g = decltype(wire.pin_send_g)(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_pin_send_g"),
                    2 * hydro_reverse_small_max);
            }
            if(wire.pin_send_rec.extent(0) < (size_t)(2 * hydro_reverse_small_max)) {
                wire.pin_send_rec = decltype(wire.pin_send_rec)(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing, "hydro_reverse_pin_send_rec"),
                    2 * hydro_reverse_small_max);
            }
        } catch(const std::exception &) {
            small_extract_ready = false;
        }
        if(small_extract_ready) {
        phase = particle_arena::device_begin(hydro_reverse_fields(), 0, "hydro_reverse_pack");
        phase_open = true;
        const auto *p = phase.p;
        [[maybe_unused]] const auto *cell = phase.cell;
        const bool host_extract_wakeups = extract_wakeups;
        const int *d_nw = d_need_wakeup;
        const unsigned int generation = wire.generation;
        const unsigned int *seen = wire.seen.data();
        const int *touched = wire.touched.data();
        const int *d_counter = wire.counter.data();
        const int *owners = wire.owner.data();
        int *pin_meta = wire.pin_meta.data();
        int *pin_g = wire.pin_send_g.data();
        HydroReverseRecord *pin_rec = wire.pin_send_rec.data();

        bool small_launched = false;
        try {
        using ScratchInt = Kokkos::View<int *, HydroReverseExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        const size_t shmem = ScratchInt::shmem_size(hydro_reverse_small_max) * 3 + ScratchInt::shmem_size(3);
        const auto policy = Kokkos::TeamPolicy<HydroReverseExec>(exec, 1, 256)
                                .set_scratch_size(0, Kokkos::PerTeam(shmem));
        Kokkos::parallel_for("hydro_reverse_extract_small", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<HydroReverseExec>::member_type &team) {
                ScratchInt s_g(team.team_scratch(0), hydro_reverse_small_max);
                ScratchInt s_p0(team.team_scratch(0), hydro_reverse_small_max);
                ScratchInt s_p1(team.team_scratch(0), hydro_reverse_small_max);
                ScratchInt s_n(team.team_scratch(0), 3);
                const int tid = team.team_rank();
                if(tid == 0) {
                    const int nw_loc = d_nw ? ((*d_nw != 0) ? 1 : 0) : (host_extract_wakeups ? 1 : 0);
                    s_n(0) = *d_counter;
                    s_n(1) = 0;
                    s_n(2) = nw_loc;
                    /* Write pin_meta[4] unconditionally BEFORE any early return so host always reads
                     * the exact device wakeup flag regardless of status (0/1/2/3). */
                    pin_meta[4] = nw_loc;
                }
                team.team_barrier();
                const int ns_loc = s_n(0);
                const bool wakeups = (s_n(2) != 0);
                if(ns_loc < 0 || ns_loc > n_ghost) {
                    if(tid == 0) {pin_meta[0] = ns_loc; pin_meta[1] = 0; pin_meta[2] = 0; pin_meta[3] = 3;}
                    return;
                }
                if(ns_loc == 0 || (!wakeups && !mass_callback)) {
                    if(tid == 0) {pin_meta[0] = 0; pin_meta[1] = 0; pin_meta[2] = 0; pin_meta[3] = 0;}
                    return;
                }
                if(ns_loc > hydro_reverse_small_max) {
                    if(tid == 0) {pin_meta[0] = ns_loc; pin_meta[1] = 0; pin_meta[2] = 0; pin_meta[3] = 2;}
                    return;
                }
                int pow2 = 1;
                while(pow2 < ns_loc) {pow2 <<= 1;}
                for(int idx = tid; idx < pow2; idx += 256) {
                    s_g(idx) = (idx < ns_loc) ? touched[idx] : INT_MAX;
                }
                team.team_barrier();
                if(pow2 > 1) {
                    for(int k = 2; k <= pow2; k <<= 1) {
                        for(int j = k >> 1; j > 0; j >>= 1) {
                            for(int idx = tid; idx < pow2; idx += 256) {
                                const int ixj = idx ^ j;
                                if(ixj > idx) {
                                    const bool asc = ((idx & k) == 0);
                                    const int a = s_g(idx), b = s_g(ixj);
                                    if((asc && a > b) || (!asc && a < b)) {
                                        s_g(idx) = b; s_g(ixj) = a;
                                    }
                                }
                            }
                            team.team_barrier();
                        }
                    }
                }
                for(int idx = tid; idx < pow2; idx += 256) {
                    int f0 = 0, f1 = 0;
                    if(idx < ns_loc) {
                        const int g = s_g(idx);
                        if(g < 0 || g >= n_ghost) {
                            Kokkos::atomic_or(&s_n(1), 1);
                        } else {
                            if(wakeups && seen[g] == generation && p[base + g].wakeup > 0) {f0 = 1;}
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                            if(cell[base + g].dMass != 0) {f1 = 1;}
#endif
                        }
                    }
                    s_p0(idx) = f0;
                    s_p1(idx) = f1;
                }
                team.team_barrier();
                int tot0 = s_p0(0), tot1 = s_p1(0);
                if(pow2 > 1) {
                    for(int step = 1; step < pow2; step <<= 1) {
                        for(int t = tid; t < (pow2 >> 1); t += 256) {
                            const int idx = ((t + 1) * (step << 1)) - 1;
                            if(idx < pow2) {
                                s_p0(idx) += s_p0(idx - step);
                                s_p1(idx) += s_p1(idx - step);
                            }
                        }
                        team.team_barrier();
                    }
                    tot0 = s_p0(pow2 - 1);
                    tot1 = s_p1(pow2 - 1);
                    team.team_barrier();
                    if(tid == 0) {s_p0(pow2 - 1) = 0; s_p1(pow2 - 1) = 0;}
                    team.team_barrier();
                    for(int step = pow2 >> 1; step >= 1; step >>= 1) {
                        for(int t = tid; t < (pow2 >> 1); t += 256) {
                            const int idx = ((t + 1) * (step << 1)) - 1;
                            if(idx < pow2) {
                                const int a0 = s_p0(idx - step); s_p0(idx - step) = s_p0(idx); s_p0(idx) += a0;
                                const int a1 = s_p1(idx - step); s_p1(idx - step) = s_p1(idx); s_p1(idx) += a1;
                            }
                        }
                        team.team_barrier();
                    }
                } else {
                    team.team_barrier();
                    if(tid == 0) {s_p0(0) = 0; s_p1(0) = 0;}
                    team.team_barrier();
                }
                if(s_n(1) == 0) {
                    for(int idx = tid; idx < ns_loc; idx += 256) {
                        const int g = s_g(idx);
                        if(wakeups && seen[g] == generation && p[base + g].wakeup > 0) {
                            const int pos = s_p0(idx);
                            HydroReverseRecord rec{};
                            rec.owner = owners[g];
                            rec.wake = p[base + g].wakeup;
                            pin_g[pos] = g;
                            pin_rec[pos] = rec;
                        }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                        if(cell[base + g].dMass != 0) {
                            const int pos = tot0 + s_p1(idx);
                            HydroReverseRecord rec{};
                            rec.owner = owners[g];
                            rec.mass = cell[base + g].dMass;
                            pin_g[pos] = g;
                            pin_rec[pos] = rec;
                        }
#endif
                    }
                }
                team.team_barrier();
                if(tid == 0) {
                    pin_meta[0] = ns_loc;
                    pin_meta[1] = tot0;
                    pin_meta[2] = tot1;
                    pin_meta[3] = s_n(1) ? 3 : 1;
                }
            });
        exec.fence("hydro reverse extract ready");
        small_launched = true;
        } catch(const std::exception &) {
            exec.fence("hydro reverse extract fallback");
            close_phase();
            invoke_on_fenced_once();
        }
        if(small_launched) {
            invoke_on_fenced_once();
            if(!on_fenced_ok) {
                /* Consume any latched extract-kernel sentinel in this TU so it does not
                 * leak into an unrelated later check; controlled stop is already raised. */
                (void)gizmo_gpu_check_last_error("hydro_reverse_extract_small", 1, 0);
            }
        }
        if(small_launched && on_fenced_ok) {
            hydro_reverse_require(gizmo_gpu_check_last_error("hydro_reverse_extract_small", 1, 0) == 0,
                                  "hydro reverse small extract failed");
            if(d_need_wakeup) {
                const int nw_val = wire.pin_meta[4];
                if(need_wakeup_out) {*need_wakeup_out = nw_val;}
                extract_wakeups = (nw_val != 0);
                need_wakeup_read = true;
            }
            const int status = wire.pin_meta[3];
            n_seen = wire.pin_meta[0];
            hydro_reverse_require(status != 3 && n_seen >= 0 && n_seen <= n_ghost,
                                  "hydro reverse invalid touched ghost list");
            used_small_extract = true;
            if(status == 0) {
                ns_fast_packed = true;
                close_phase();
            } else if(status == 1) {
                n_compact[0] = wire.pin_meta[1];
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                n_compact[1] = wire.pin_meta[2];
#endif
                ns_fast_packed = true;
                close_phase();
            }
        }
        }
    }
#endif

    if(on_fenced && !on_fenced_invoked) {
        exec.fence("hydro reverse on_fenced");
        invoke_on_fenced_once();
    }

    if(d_need_wakeup && !need_wakeup_read) {
        int nw_val = 1;
        if(!gizmo_gpu_copy_from_device_staged(&nw_val, d_need_wakeup, sizeof(int))) {nw_val = 1;}
        if(need_wakeup_out) {*need_wakeup_out = nw_val;}
        extract_wakeups = (nw_val != 0);
        need_wakeup_read = true;
    }

    if(!used_small_extract && n_ghost && (extract_wakeups || mass_callback)) {
        hydro_reverse_require(wire.epoch == ghost_provenance_epoch()
                              && gizmo_gpu_copy_from_device_staged(&n_seen, wire.counter.data(), sizeof(int))
                              && n_seen >= 0 && n_seen <= n_ghost,
                              "hydro reverse invalid touched ghost list");
    }
    if(!ns_fast_packed) {
        /* A sparse touched list is sorted and scanned in O(n_seen); a dense one is filtered by one scan of the
           ghost range's generation stamps, which yields the same ascending order without a sort. */
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
        /* Metal changes may target an inactive ghost without a wakeup stamp. */
        const bool sparse = false;
        const int scan_capacity = n_ghost;
#else
        const bool sparse = (long long)n_seen * 8 <= n_ghost;
        const int scan_capacity = n_seen;
#endif
        if(sparse && n_seen > 1) {Kokkos::sort(exec, HydroReverseSlice<int>(wire.touched.data(), n_seen));}
        if(scan_capacity) {
            if(!phase_open) {
                phase = particle_arena::device_begin(hydro_reverse_fields(), 0, "hydro_reverse_pack");
                phase_open = true;
            }
            const auto *p = phase.p;
            [[maybe_unused]] const auto *cell = phase.cell;
            /* Callback 0 counts in the low word of the running sum, callback 1 in the high word; each
               callback's rows are a subset of the scan, so scan_capacity bounds each compact buffer. */
            const bool wakeups = extract_wakeups;
            const unsigned int generation = wire.generation;
            const unsigned int *seen = wire.seen.data();
            const int *ids = wire.touched.data();
            if(wakeups) {hydro_reverse_reserve(wire.compact[0], scan_capacity, "hydro_reverse_compact");}
            int *compact0 = wakeups ? wire.compact[0].data() : nullptr;
            [[maybe_unused]] int *compact1 = nullptr;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(METALS_EXACT_PAIRWISE_EXCHANGE)
            hydro_reverse_reserve(wire.compact[1], scan_capacity, "hydro_reverse_compact");
            compact1 = wire.compact[1].data();
#endif
            long long total = 0;
            Kokkos::parallel_scan("hydro_reverse_compact", Kokkos::RangePolicy<>(exec, 0, sparse ? n_seen : n_ghost),
                KOKKOS_LAMBDA(int k, long long &sum, bool final) {
                    const int g = sparse ? ids[k] : k;
#ifndef METALS_EXACT_PAIRWISE_EXCHANGE
                    if(!sparse && seen[g] != generation) {return;}
#endif
                    if(wakeups && seen[g] == generation && p[base + g].wakeup > 0) {
                        if(final) {compact0[(int)(sum & 0xffffffffLL)] = g;}
                        sum += 1;
                    }
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(METALS_EXACT_PAIRWISE_EXCHANGE)
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                    const bool changed = cell[base + g].dMass != 0;
#else
                    bool changed = false;
                    for(int m = 0; m < NUM_METAL_SPECIES; ++m) {changed |= cell[base + g].Dyield[m] != 0;}
#endif
                    if(changed) {
                        if(final) {compact1[(int)(sum >> 32)] = g;}
                        sum += 1LL << 32;
                    }
#endif
                }, total);
            n_compact[0] = (int)(total & 0xffffffffLL);
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) || defined(METALS_EXACT_PAIRWISE_EXCHANGE)
            n_compact[1] = (int)(total >> 32);
#endif
        } else {
            close_phase();
        }
    }
    long long n_touched_ll = 0;
    for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {n_touched_ll += n_compact[cb];}
    hydro_reverse_require(n_touched_ll <= INT_MAX, "hydro reverse touched rows overflow");
    const int n_touched = (int)n_touched_ll;

    /* Every rank votes once unless the ghost import probe already proved every rank's
       total forward send/recv slots fit comfortably in one GPU-direct reverse window
       (fast_no_allreduce): in that common case, isolated ranks return with zero MPI and
       active peers exchange exact sparse counts P2P with zero MPI_COMM_WORLD collective. */
    constexpr size_t record_bytes = sizeof(HydroReverseRecord);
    constexpr int window_records = GIZMO_LET_WINDOW_BYTES / record_bytes;
    const long long max_wb_slots = ghost_wb_max_rank_slots();
    const bool fast_no_allreduce = (max_wb_slots >= 0
                                    && max_wb_slots * (long long)hydro_reverse_callbacks <= (long long)window_records);
    long long total_touched = 0;
    if(fast_no_allreduce) {
        if(!n_peers) {
            close_phase();
            if(ThisTask == 0) {
                ++hydro_reverse_skip_hits;
#ifdef OTH_P0_SCOREBOARD
                ++hydro_reverse_diag.calls;
                ++hydro_reverse_diag.inline_full;
                hydro_reverse_diag.extract_s += MPI_Wtime() - t_enter;
#endif
            }
            return;
        }
    } else {
        hydro_reverse_require(MPI_Allreduce(&n_touched_ll, &total_touched, 1, MPI_LONG_LONG_INT, MPI_SUM,
                                            MPI_COMM_WORLD) == MPI_SUCCESS,
                              "hydro reverse touched count reduction failed");
        if(total_touched == 0) {
            close_phase();
            if(ThisTask == 0) {
                ++hydro_reverse_skip_hits;
#ifdef OTH_P0_SCOREBOARD
                ++hydro_reverse_diag.calls;
                ++hydro_reverse_diag.inline_full;
                hydro_reverse_diag.extract_s += MPI_Wtime() - t_enter;
#endif
            }
            return;
        }
    }

    wire.send_peers.assign(n_peers, {});
    wire.recv_peers.assign(n_peers, {});
    wire.requests.resize(2 * (size_t)n_peers * hydro_reverse_callbacks);
    wire.statuses.resize(wire.requests.size());
    int first_ghost = 0;
    for(int peer = 0; peer < n_peers; ++peer) {
        const int rank = ranks[peer];
        hydro_reverse_require(!forward_recv[rank] || ghost_get_wb_recv_disp()[rank] == first_ghost,
                              "hydro reverse ghost provenance is not in peer order");
        wire.send_peers[peer].first_ghost = first_ghost;
        first_ghost += forward_recv[rank];
        wire.send_peers[peer].ghost_count = forward_recv[rank];
        wire.recv_peers[peer].ghost_count = forward_send[rank];
    }
    hydro_reverse_require(first_ghost == n_ghost, "hydro reverse ghost count changed");
    std::vector<int> fast_cb_start;
    if(ns_fast_packed && n_touched) {
        fast_cb_start.assign((size_t)n_peers * hydro_reverse_callbacks, 0);
        int at = 0;
        for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
            const int *first_row = wire.pin_send_g.data() + at;
            const int *end_row = first_row + n_compact[cb];
            for(int peer = 0; peer < n_peers; ++peer) {
                auto &range = wire.send_peers[peer];
                const int *lo = std::lower_bound(first_row, end_row, range.first_ghost);
                const int *hi = std::lower_bound(first_row, end_row, range.first_ghost + range.ghost_count);
                range.count[cb] = int(hi - lo);
                fast_cb_start[(size_t)peer * hydro_reverse_callbacks + cb] = at + int(lo - first_row);
            }
            at += n_compact[cb];
        }
    } else if(n_touched && n_touched <= hydro_reverse_host_rows) {
        /* A few rows: read them back and count each peer's range on the host (one copy and fence
           instead of an upload, a count kernel per callback and a download). */
        auto &rows = wire.host_rows;
        rows.resize(n_touched);
        int at = 0;
        for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
            if(!n_compact[cb]) {continue;}
            Kokkos::deep_copy(exec, HydroReverseHost<int>(rows.data() + at, n_compact[cb]),
                              HydroReverseSlice<int>(wire.compact[cb].data(), n_compact[cb]));
            at += n_compact[cb];
        }
        exec.fence("hydro reverse rows ready");
        at = 0;
        for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
            const int *first_row = rows.data() + at, *end_row = first_row + n_compact[cb];
            for(auto &range : wire.send_peers) {
                range.count[cb] = int(std::lower_bound(first_row, end_row, range.first_ghost + range.ghost_count)
                                      - std::lower_bound(first_row, end_row, range.first_ghost));
            }
            at += n_compact[cb];
        }
    } else if(n_touched) {
        auto host_peers = HydroReverseHost<HydroReversePeer>(wire.send_peers.data(), n_peers);
        hydro_reverse_reserve(wire.peers, n_peers, "hydro_reverse_peer_layout");
        auto device_peers = HydroReverseSlice<HydroReversePeer>(wire.peers.data(), n_peers);
        Kokkos::deep_copy(exec, device_peers, host_peers);
        for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
            const int n = n_compact[cb];
            if(!n) {continue;}
            const int *rows = wire.compact[cb].data();
            Kokkos::parallel_for("hydro_reverse_peer_counts", Kokkos::RangePolicy<>(exec, 0, n_peers),
                KOKKOS_LAMBDA(int peer) {
                    auto &range = device_peers[peer];
                    const int first = hydro_reverse_lower_bound(rows, n, range.first_ghost);
                    const int last = hydro_reverse_lower_bound(rows, n, range.first_ghost + range.ghost_count);
                    range.count[cb] = last - first;
                });
        }
        Kokkos::deep_copy(exec, host_peers, device_peers);
        exec.fence("hydro reverse counts ready");
    }
    const int ns = hydro_reverse_prefix(wire.send_peers);
    hydro_reverse_require((long long)ns == n_touched_ll, "hydro reverse lost touched ghosts");

    /* Exchange exact sparse counts (and all-or-nothing inline records per peer on fast_no_allreduce)
       before deciding whether any peer needs a Round-2 payload message. */
    wire.send_inline.assign(n_peers, {});
    wire.recv_inline.assign(n_peers, {});
    for(int peer = 0; peer < n_peers; ++peer) {
        std::copy_n(wire.send_peers[peer].count, hydro_reverse_callbacks, wire.send_inline[peer].count);
        int peer_tot = 0;
        for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {peer_tot += wire.send_peers[peer].count[cb];}
#if !defined(METALS_EXACT_PAIRWISE_EXCHANGE)
        if(fast_no_allreduce && ns_fast_packed && hydro_reverse_inline_cap > 0
           && peer_tot > 0 && peer_tot <= hydro_reverse_inline_cap) {
            wire.send_inline[peer].inline_n = peer_tot;
            int out = 0;
            for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {
                const int cnt = wire.send_peers[peer].count[cb];
                if(cnt > 0) {
                    const int src_at = fast_cb_start[(size_t)peer * hydro_reverse_callbacks + cb];
                    std::copy_n(wire.pin_send_rec.data() + src_at, cnt, wire.send_inline[peer].rec + out);
                    out += cnt;
                }
            }
        }
#else
        (void)peer_tot;
#endif
    }

    HydroReverseCallState st{};
    st.fast_no_allreduce = fast_no_allreduce;
    st.ns_fast_packed = ns_fast_packed;
    st.base = base;
    st.n_peers = n_peers;
    st.ns = ns;
    st.n_touched_ll = n_touched_ll;
    st.total_touched = total_touched;
    st.epoch = wire.epoch;
#ifdef OTH_P0_SCOREBOARD
    st.t_enter = t_enter;
#endif
    for(int cb = 0; cb < hydro_reverse_callbacks; ++cb) {st.n_compact[cb] = n_compact[cb];}
    st.ranks = ranks;
    st.fast_cb_start = &fast_cb_start;
    st.suppress_apply = !on_fenced_ok;

    constexpr int inline_msg_bytes = (int)sizeof(HydroReverseInlineMsg);
    int n_req = 0;
    auto *requests = wire.requests.data();
    for(int peer = 0; peer < n_peers; ++peer) {
        hydro_reverse_require(MPI_Irecv(&wire.recv_inline[peer], inline_msg_bytes, MPI_BYTE, ranks[peer],
                                        hydro_reverse_count_tag, MPI_COMM_WORLD, &requests[n_req++]) == MPI_SUCCESS,
                              "hydro reverse count receive failed");
    }
    for(int peer = 0; peer < n_peers; ++peer) {
        hydro_reverse_require(MPI_Isend(&wire.send_inline[peer], inline_msg_bytes, MPI_BYTE, ranks[peer],
                                        hydro_reverse_count_tag, MPI_COMM_WORLD, &requests[n_req++]) == MPI_SUCCESS,
                              "hydro reverse count send failed");
    }
    st.n_req = n_req;
#ifdef OTH_P0_SCOREBOARD
    st.t_post = (ThisTask == 0) ? MPI_Wtime() : 0.0;
#endif
    /* Overlap caller-provided GPU work (e.g. hydro_force_final_gpu on strictly disjoint
     * field groups) with Round-1 MPI_Waitall once all peer Isend/Irecv calls are posted and
     * no arena phase is open in this routine. */
    if(on_fenced_ok && on_r1_posted && n_req > 0 && !phase_open) {
        on_r1_posted(on_r1_ctx);
    }
    ghost_writeback_hydro_device_complete(st, &phase, &phase_open);
} catch(...) {
    gizmo_fatal_hard_exit_reviewed(90009004, "hydro reverse device exchange failed",
                                   __FILE__, __LINE__, __FUNCTION__);
}

void ghost_writeback_hydro_device_release()
{
    auto &wire = hydro_reverse;
    hydro_reverse_require(!wire.active, "cannot release an active hydro reverse exchange");
    wire = {};
}

void ghost_writeback_begin_bundle(const struct ghost_writeback_bundle *bundle)
{
    if (!bundle || bundle->n_callbacks == 0) return;  /* strict no-op */
    int num_ghosts = ghost_get_num_ghosts();
    int num_local  = ghost_get_num_local();
    if (num_ghosts <= 0) return;                       /* legacy gate */
    for (int c = 0; c < bundle->n_callbacks; c++) {
        const ghost_writeback_callback *cb = bundle->callbacks[c];
        cb->snapshot(cb->ctx, num_ghosts, num_local);
    }
    gpu_particles_arena_invalidate();
}

void ghost_writeback_begin_wakeup_prezeroed_gpu(void)
{
    /* Drain any prior async transport-substep wakeup writeback before starting a new one.
     * Ghost wakeup zeroing updates FG_TIMEBIN under scoped device_begin / note_host_write
     * in hydro_substep_zero_ghost_wakeup_gpu(); no global arena invalidation is needed. */
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
}

namespace {
struct WakeupWire { int home_idx; int val; };
static constexpr int kWakeupInlineCap = 16;
struct WakeupInlineEnv {
    int count;
    WakeupWire recs[kWakeupInlineCap];
};
static_assert(std::is_trivially_copyable<WakeupInlineEnv>::value, "WakeupInlineEnv must be trivially copyable for MPI");
struct WakeupPrezeroedScratch {
    std::vector<int> host_nz_g;
    std::vector<int> host_nz_w;
    std::vector<int> host_nz_home;
    std::vector<int> p_send_cnt;
    std::vector<int> p_recv_cnt;
    std::vector<WakeupInlineEnv> send_env;
    std::vector<WakeupInlineEnv> recv_env;
    std::vector<int> nz_peer;
    std::vector<MPI_Request> reqs;
    std::vector<MPI_Status> statuses;
    std::vector<int> sdisp;
    std::vector<int> rdisp;
    std::vector<int> cur;
    std::vector<WakeupWire> sbuf;
    std::vector<WakeupWire> rbuf;
    std::vector<int> ridx;
    std::vector<int> rval;
    bool in_use = false;

    void trim() {
        if (in_use) return;
        std::vector<int>().swap(host_nz_g);
        std::vector<int>().swap(host_nz_w);
        std::vector<int>().swap(host_nz_home);
        std::vector<int>().swap(p_send_cnt);
        std::vector<int>().swap(p_recv_cnt);
        std::vector<WakeupInlineEnv>().swap(send_env);
        std::vector<WakeupInlineEnv>().swap(recv_env);
        std::vector<int>().swap(nz_peer);
        std::vector<MPI_Request>().swap(reqs);
        std::vector<MPI_Status>().swap(statuses);
        std::vector<int>().swap(sdisp);
        std::vector<int>().swap(rdisp);
        std::vector<int>().swap(cur);
        std::vector<WakeupWire>().swap(sbuf);
        std::vector<WakeupWire>().swap(rbuf);
        std::vector<int>().swap(ridx);
        std::vector<int>().swap(rval);
    }
    void trim_oversized(size_t max_bytes) {
        if (in_use) return;
        auto shrink_if = [max_bytes](auto &v) {
            using Vec = std::decay_t<decltype(v)>;
            if (v.capacity() * sizeof(typename Vec::value_type) > max_bytes) {
                Vec().swap(v);
            }
        };
        shrink_if(host_nz_g); shrink_if(host_nz_w); shrink_if(host_nz_home);
        shrink_if(p_send_cnt); shrink_if(p_recv_cnt);
        shrink_if(send_env); shrink_if(recv_env);
        shrink_if(nz_peer);
        shrink_if(reqs); shrink_if(statuses);
        shrink_if(sdisp); shrink_if(rdisp); shrink_if(cur);
        shrink_if(sbuf); shrink_if(rbuf); shrink_if(ridx); shrink_if(rval);
    }
};
WakeupPrezeroedScratch g_wakeup_prezeroed_scratch;

/* Non-copyable state for in-flight async transport-substep wakeup writeback.
 * Owns dedicated MPI buffers so buffers never relocate after posting and never
 * collide with synchronous wakeup scratch or idle trims. */
struct AsyncWakeupState {
    AsyncWakeupState() = default;
    AsyncWakeupState(const AsyncWakeupState &) = delete;
    AsyncWakeupState &operator=(const AsyncWakeupState &) = delete;

    bool active = false;
    bool want_status = false;
    bool status_req_pending = false;
    int  scan_on_host = 0;
    int  motion_armed = 0;
    int  tag_cnt = 0;
    int  tag_dat = 0;
    int  n_wb_peers = 0;
    int  n_req_r1 = 0;
    int  n_req_ovf_send = 0;
    long long local_records_sent = 0;
    long long global_records = 0;
    const char *loop_name = nullptr;
    MPI_Request status_req = MPI_REQUEST_NULL;

    std::vector<int> wb_peers;
    std::vector<int> p_send_cnt;
    std::vector<int> p_recv_cnt;
    std::vector<int> sdisp;
    std::vector<int> rdisp;
    std::vector<int> cur;
    std::vector<WakeupInlineEnv> send_env;
    std::vector<WakeupInlineEnv> recv_env;
    std::vector<WakeupWire> sbuf;
    std::vector<WakeupWire> rbuf;
    std::vector<int> ridx;
    std::vector<int> rval;
    std::vector<MPI_Request> reqs;
    std::vector<MPI_Status> statuses;
    std::vector<MPI_Request> reqs_ovf_send;
    std::vector<MPI_Status> statuses_ovf_send;

    void trim_if_idle() {
        if (active) return;
        std::vector<int>().swap(wb_peers);
        std::vector<int>().swap(p_send_cnt);
        std::vector<int>().swap(p_recv_cnt);
        std::vector<int>().swap(sdisp);
        std::vector<int>().swap(rdisp);
        std::vector<int>().swap(cur);
        std::vector<WakeupInlineEnv>().swap(send_env);
        std::vector<WakeupInlineEnv>().swap(recv_env);
        std::vector<WakeupWire>().swap(sbuf);
        std::vector<WakeupWire>().swap(rbuf);
        std::vector<int>().swap(ridx);
        std::vector<int>().swap(rval);
        std::vector<MPI_Request>().swap(reqs);
        std::vector<MPI_Status>().swap(statuses);
        std::vector<MPI_Request>().swap(reqs_ovf_send);
        std::vector<MPI_Status>().swap(statuses_ovf_send);
    }
};
AsyncWakeupState g_async_wakeup_state;

static void wakeup_apply_received_scoped(const int *ridx, const int *rval, int total_recv,
                                         int scan_on_host, int motion_armed)
{
    if (total_recv <= 0) {return;}
    constexpr int kWakeupHostDirectMax = 256;
    bool applied_on_gpu = false;
    if (!(scan_on_host && total_recv < kWakeupHostDirectMax)) {
        applied_on_gpu = (gpu_domain_apply_home_wakeups(ridx, rval, total_recv) != 0);
    }
    if (!applied_on_gpu) {
        particle_arena::wait_host_ready(particle_arena::fields(particle_arena::FG_TIMEBIN),
                                        "ghost_wakeup_apply_host");
        for (int r = 0; r < total_recv; r++) {
            const int hi = ridx[r];
            if (rval[r] > P[hi].wakeup) {P[hi].wakeup = rval[r];}
            wakeup_sidecar_mark(hi);
        }
        particle_arena::note_host_write(particle_arena::fields(particle_arena::FG_TIMEBIN));
    }
    NeedToWakeupParticles_local = 1;
    if (motion_armed) {
        for (int r = 0; r < total_recv; r++) {gx_motion_target_mark_host(ridx[r]);}
    }
}
} // namespace

void ghost_wakeup_scratch_trim_if_idle(void)
{
    g_wakeup_prezeroed_scratch.trim();
    g_async_wakeup_state.trim_if_idle();
}

void ghost_writeback_end_wakeup_prezeroed_gpu(const char *loop_name, int skip_local_scan, int scan_on_host)
{
    ghost_write_detector_register_writeback();
    if (NTask <= 1) return;

    static constexpr size_t kWakeupScratchRetainCapBytes = (size_t)4 << 20;
    struct ScratchGuard {
        WakeupPrezeroedScratch *s;
        explicit ScratchGuard(WakeupPrezeroedScratch *p) : s(p) { s->in_use = true; }
        ~ScratchGuard() {
            s->in_use = false;
            s->trim_oversized(kWakeupScratchRetainCapBytes);
        }
    } scratch_guard(&g_wakeup_prezeroed_scratch);
    auto &wk = g_wakeup_prezeroed_scratch;

    const int num_ghosts = ghost_get_num_ghosts();
    const int num_local  = ghost_get_num_local();

    /* Extract the same sparse payload on the backend that ran the fluxes when host is requested. */
    int *nz_g = nullptr, *nz_w = nullptr, *nz_home = nullptr;
    int n_nz = 0;
    wk.host_nz_g.clear();
    wk.host_nz_w.clear();
    wk.host_nz_home.clear();
    if (!skip_local_scan && num_ghosts > 0) {
        const int *d_home_idx = ghost_get_home_index_device();
        auto reserve_wk = [](void *ctx, int count, int need_home, int **g_out, int **w_out, int **home_out) -> int {
            auto *s = static_cast<WakeupPrezeroedScratch *>(ctx);
            try {
                s->host_nz_g.resize((size_t) count);
                s->host_nz_w.resize((size_t) count);
                if (need_home) {
                    s->host_nz_home.resize((size_t) count);
                } else {
                    s->host_nz_home.clear();
                }
            } catch (const std::bad_alloc &) {
                s->host_nz_g.clear();
                s->host_nz_w.clear();
                s->host_nz_home.clear();
                return 0;
            }
            *g_out = s->host_nz_g.data();
            *w_out = s->host_nz_w.data();
            *home_out = need_home ? s->host_nz_home.data() : nullptr;
            return 1;
        };
        if (!scan_on_host && gpu_domain_extract_ghost_wakeups_into(num_local, num_ghosts, d_home_idx, 1,
                                                                   reserve_wk, &wk, &n_nz)) {
            nz_g = n_nz > 0 ? wk.host_nz_g.data() : nullptr;
            nz_w = n_nz > 0 ? wk.host_nz_w.data() : nullptr;
            nz_home = (n_nz > 0 && !wk.host_nz_home.empty()) ? wk.host_nz_home.data() : nullptr;
        } else {
            wk.host_nz_g.clear();
            wk.host_nz_w.clear();
            wk.host_nz_home.clear();
            hydro_substep_wakeup_zero_drain_if_pending();
            particle_arena::wait_host_ready(particle_arena::fields(particle_arena::FG_TIMEBIN),
                                            "ghost_wakeup_scan_host");
            for (int g = 0; g < num_ghosts; g++) {
                const int w = P[num_local + g].wakeup;
                if (w > 0) {
                    wk.host_nz_g.push_back(g);
                    wk.host_nz_w.push_back(w);
                }
            }
            nz_g = wk.host_nz_g.data();
            nz_w = wk.host_nz_w.data();
            nz_home = nullptr;
            n_nz = (int) wk.host_nz_g.size();
        }
    }
    auto free_nz = [&]() {
        nz_g = nullptr; nz_w = nullptr; nz_home = nullptr;
    };

    const int *wb_peers = nullptr, *fwd_send_cnt = nullptr, *fwd_recv_cnt = nullptr;
    int n_wb_peers = 0;
    long long local_records_sent = 0;

    if (ghost_wb_peer_topology(&wb_peers, &n_wb_peers, &fwd_send_cnt, &fwd_recv_cnt)) {
        static unsigned int wb_w_seq = 0;
        const int tag_cnt = 27600 + (int)((wb_w_seq & 31u) * 2u);
        const int tag_dat = tag_cnt + 1;
        wb_w_seq++;

        if (n_wb_peers == 0) {
            free_nz();
            if (loop_name != nullptr && PRINT_STATUS_THIS_STEP) {
                long long global_records = 0;
                MPI_Reduce(&local_records_sent, &global_records, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
                if (global_records > 0) {
                    PRINT_STATUS("  Ghost writeback (%s): %lld records exchanged (global, sent==received)",
                                 loop_name, global_records);
                }
            }
            return;
        }

        auto find_peer_slot = [wb_peers, n_wb_peers](int rank) -> int {
            int lo = 0, hi = n_wb_peers - 1;
            while (lo <= hi) {
                int mid = lo + ((hi - lo) >> 1);
                int v = wb_peers[mid];
                if (v == rank) return mid;
                if (v < rank) lo = mid + 1; else hi = mid - 1;
            }
            return -1;
        };

        try {
            wk.p_send_cnt.assign((size_t)n_wb_peers, 0);
            wk.p_recv_cnt.assign((size_t)n_wb_peers, 0);
            wk.send_env.assign((size_t)n_wb_peers, WakeupInlineEnv{});
            wk.recv_env.resize((size_t)n_wb_peers);
            wk.nz_peer.assign((size_t)n_nz, -1);
            wk.reqs.resize((size_t)2 * (size_t)n_wb_peers);
            wk.statuses.resize((size_t)2 * (size_t)n_wb_peers);
            wk.sdisp.assign((size_t)n_wb_peers, 0);
            wk.rdisp.assign((size_t)n_wb_peers, 0);
        } catch (const std::bad_alloc &) {
            free_nz();
            gizmo_fatal_hard_exit_reviewed(90009004, "ghost wakeup writeback: scratch metadata allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        for (int p = 0; p < n_wb_peers; p++) {
            wk.recv_env[(size_t)p].count = 0;
        }
        int *home_index = nullptr;
        if (n_nz > 0) {
            const int *recv_disp = ghost_get_wb_recv_disp();
            if (!nz_home) {
                home_index = ghost_get_home_index();
                if (!home_index) {
                    free_nz();
                    gizmo_fatal_hard_exit_reviewed(90009004, "ghost wakeup writeback: owner index map unavailable",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
            }
            int *home_rank = recv_disp ? nullptr : ghost_get_home_rank();
            if (!recv_disp && !home_rank) {
                free_nz();
                gizmo_fatal_hard_exit_reviewed(90009004, "ghost wakeup writeback: owner rank map unavailable",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            auto find_owner_peer_slot = [&](int g) -> int {
                if (recv_disp) {
                    /* Forward receive slots are strictly contiguous in ascending peer rank order. */
                    int lo = 0, hi = n_wb_peers - 1;
                    while (lo <= hi) {
                        const int mid = lo + ((hi - lo) >> 1);
                        const int rank = wb_peers[mid];
                        const int cnt = fwd_recv_cnt[rank];
                        const int start = recv_disp[rank];
                        if (g < start) { hi = mid - 1; }
                        else if (g >= start + cnt) { lo = mid + 1; }
                        else { return (rank != ThisTask && cnt > 0) ? mid : -1; }
                    }
                    return -1;
                }
                const int r = home_rank[g];
                if (r == ThisTask || r < 0 || r >= NTask) { return -1; }
                return find_peer_slot(r);
            };
            for (int k = 0; k < n_nz; k++) {
                const int g = nz_g[k];
                const int p = find_owner_peer_slot(g);
                if (p >= 0) {
                    const int slot_in_peer = wk.p_send_cnt[(size_t)p]++;
                    const int owner_idx = nz_home ? nz_home[k] : home_index[g];
                    if (slot_in_peer < kWakeupInlineCap) {
                        wk.send_env[(size_t)p].recs[slot_in_peer] = {owner_idx, nz_w[k]};
                    } else {
                        wk.nz_peer[(size_t)k] = p;
                    }
                }
            }
            for (int p = 0; p < n_wb_peers; p++) {
                wk.send_env[(size_t)p].count = wk.p_send_cnt[(size_t)p];
            }
        }

        int n_req = 0;
        for (int p = 0; p < n_wb_peers; p++) {
            const int t = wb_peers[p];
            if (fwd_send_cnt[t] > 0) {
                MPI_Irecv(&wk.recv_env[(size_t)p], (int)sizeof(WakeupInlineEnv), MPI_BYTE, t, tag_cnt,
                          MPI_COMM_WORLD, &wk.reqs[(size_t)n_req++]);
            }
            if (fwd_recv_cnt[t] > 0) {
                MPI_Isend(&wk.send_env[(size_t)p], (int)sizeof(WakeupInlineEnv), MPI_BYTE, t, tag_cnt,
                          MPI_COMM_WORLD, &wk.reqs[(size_t)n_req++]);
            }
        }
        if (n_req > 0) { MPI_Waitall(n_req, wk.reqs.data(), wk.statuses.data()); }

        int total_send = 0, total_recv = 0;
        int total_ovf_send = 0, total_ovf_recv = 0;
        for (int p = 0; p < n_wb_peers; p++) {
            const int sc = wk.p_send_cnt[(size_t)p];
            const int rc = wk.recv_env[(size_t)p].count;
            wk.p_recv_cnt[(size_t)p] = rc;
            total_send += sc;
            total_recv += rc;
            wk.sdisp[(size_t)p] = total_ovf_send;
            if (sc > kWakeupInlineCap) { total_ovf_send += (sc - kWakeupInlineCap); }
            wk.rdisp[(size_t)p] = total_ovf_recv;
            if (rc > kWakeupInlineCap) { total_ovf_recv += (rc - kWakeupInlineCap); }
        }
        local_records_sent = (long long) total_send;

        try {
            if (total_ovf_send > 0) {
                wk.sbuf.resize((size_t)total_ovf_send);
                wk.cur.assign(wk.sdisp.begin(), wk.sdisp.end());
            }
            if (total_ovf_recv > 0) {
                wk.rbuf.resize((size_t)total_ovf_recv);
            }
            if (total_recv > 0) {
                wk.ridx.resize((size_t)total_recv);
                wk.rval.resize((size_t)total_recv);
            }
        } catch (const std::bad_alloc &) {
            free_nz();
            gizmo_fatal_hard_exit_reviewed(90009004, "ghost wakeup writeback: payload scratch allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        if (total_ovf_send > 0) {
            for (int k = 0; k < n_nz; k++) {
                const int p = wk.nz_peer[(size_t)k];
                if (p < 0) continue;
                const int dst = wk.cur[(size_t)p]++;
                const int owner_idx = nz_home ? nz_home[k] : home_index[nz_g[k]];
                wk.sbuf[(size_t)dst] = {owner_idx, nz_w[k]};
            }
        }
        free_nz();

        if (total_ovf_send > 0 || total_ovf_recv > 0) {
            n_req = 0;
            for (int p = 0; p < n_wb_peers; p++) {
                const int rc = wk.p_recv_cnt[(size_t)p];
                const int sc = wk.p_send_cnt[(size_t)p];
                if (rc > kWakeupInlineCap) {
                    MPI_Irecv(&wk.rbuf[(size_t)wk.rdisp[(size_t)p]], (rc - kWakeupInlineCap) * (int)sizeof(WakeupWire),
                              MPI_BYTE, wb_peers[p], tag_dat, MPI_COMM_WORLD, &wk.reqs[(size_t)n_req++]);
                }
                if (sc > kWakeupInlineCap) {
                    MPI_Isend(&wk.sbuf[(size_t)wk.sdisp[(size_t)p]], (sc - kWakeupInlineCap) * (int)sizeof(WakeupWire),
                              MPI_BYTE, wb_peers[p], tag_dat, MPI_COMM_WORLD, &wk.reqs[(size_t)n_req++]);
                }
            }
            if (n_req > 0) { MPI_Waitall(n_req, wk.reqs.data(), wk.statuses.data()); }
        }

        if (total_recv > 0) {
            int rpos = 0;
            for (int p = 0; p < n_wb_peers; p++) {
                const int rc = wk.p_recv_cnt[(size_t)p];
                if (rc <= 0) continue;
                const int n_in = (rc < kWakeupInlineCap) ? rc : kWakeupInlineCap;
                for (int q = 0; q < n_in; q++) {
                    wk.ridx[(size_t)rpos] = wk.recv_env[(size_t)p].recs[q].home_idx;
                    wk.rval[(size_t)rpos] = wk.recv_env[(size_t)p].recs[q].val;
                    rpos++;
                }
                if (rc > kWakeupInlineCap) {
                    const int n_ovf = rc - kWakeupInlineCap;
                    const int base = wk.rdisp[(size_t)p];
                    for (int q = 0; q < n_ovf; q++) {
                        wk.ridx[(size_t)rpos] = wk.rbuf[(size_t)(base + q)].home_idx;
                        wk.rval[(size_t)rpos] = wk.rbuf[(size_t)(base + q)].val;
                        rpos++;
                    }
                }
            }
            wakeup_apply_received_scoped(wk.ridx.data(), wk.rval.data(), total_recv,
                                         scan_on_host, gx_motion_target_armed());
        }
        if (loop_name != nullptr && PRINT_STATUS_THIS_STEP) {
            long long global_records = 0;
            MPI_Reduce(&local_records_sent, &global_records, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
            if (global_records > 0) {
                PRINT_STATUS("  Ghost writeback (%s): %lld records exchanged (global, sent==received)",
                             loop_name, global_records);
            }
        }
        return;
    }

    /* Fallback dense Alltoall/Alltoallv if peer topology is unavailable. */
    std::vector<int> sc((size_t)NTask, 0), rc((size_t)NTask, 0);
    int *dense_home_rank = nullptr;
    if (n_nz > 0) {
        dense_home_rank = ghost_get_home_rank();
        if (!dense_home_rank) {
            free_nz();
            gizmo_fatal_hard_exit_reviewed(90009004, "ghost wakeup writeback (dense): owner rank map unavailable",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        for (int k = 0; k < n_nz; k++) {
            const int r = dense_home_rank[nz_g[k]];
            if (r != ThisTask && r >= 0 && r < NTask) { sc[(size_t)r]++; }
        }
    }
    MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, MPI_COMM_WORLD);
    std::vector<int> sd((size_t)NTask, 0), rd((size_t)NTask, 0);
    int total_send = 0, total_recv = 0;
    for (int r = 0; r < NTask; r++) {
        sd[(size_t)r] = total_send; total_send += sc[(size_t)r];
        rd[(size_t)r] = total_recv; total_recv += rc[(size_t)r];
    }
    local_records_sent = (long long) total_send;
    std::vector<WakeupWire> sbuf((size_t)total_send), rbuf((size_t)total_recv);
    if (total_send > 0) {
        int *dense_home_index = nz_home ? nullptr : ghost_get_home_index();
        if (!nz_home && !dense_home_index) {
            free_nz();
            gizmo_fatal_hard_exit_reviewed(90009004, "ghost wakeup writeback (dense): owner index map unavailable",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        std::vector<int> cur = sd;
        for (int k = 0; k < n_nz; k++) {
            const int r = dense_home_rank[nz_g[k]];
            if (r != ThisTask && r >= 0 && r < NTask) {
                const int owner_idx = nz_home ? nz_home[k] : dense_home_index[nz_g[k]];
                sbuf[(size_t)(cur[(size_t)r]++)] = {owner_idx, nz_w[k]};
            }
        }
    }
    free_nz();
    gizmo_mpi_alltoallv_typed(sbuf.data(), sc.data(), sd.data(),
                              rbuf.data(), rc.data(), rd.data(),
                              sizeof(WakeupWire), MPI_COMM_WORLD);
    if (total_recv > 0) {
        std::vector<int> ridx((size_t)total_recv), rval((size_t)total_recv);
        for (int r = 0; r < total_recv; r++) {
            ridx[(size_t)r] = rbuf[(size_t)r].home_idx;
            rval[(size_t)r] = rbuf[(size_t)r].val;
        }
        wakeup_apply_received_scoped(ridx.data(), rval.data(), total_recv,
                                     scan_on_host, gx_motion_target_armed());
    }
    if (loop_name != nullptr && PRINT_STATUS_THIS_STEP) {
        long long global_records = 0;
        MPI_Reduce(&local_records_sent, &global_records, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        if (global_records > 0) {
            PRINT_STATUS("  Ghost writeback (%s): %lld records exchanged (global, sent==received)",
                         loop_name, global_records);
        }
    }
}

void ghost_writeback_finish_wakeup_prezeroed_gpu_async(void)
{
    auto &as = g_async_wakeup_state;
    if (!as.active) {return;}

    if (as.n_req_r1 > 0) {
        MPI_Waitall(as.n_req_r1, as.reqs.data(), as.statuses.data());
    }

    int total_recv = 0;
    int total_ovf_send = 0, total_ovf_recv = 0;
    for (int p = 0; p < as.n_wb_peers; p++) {
        const int sc = as.p_send_cnt[(size_t)p];
        const int rc = as.recv_env[(size_t)p].count;
        as.p_recv_cnt[(size_t)p] = rc;
        total_recv += rc;
        if (sc > kWakeupInlineCap) { total_ovf_send += (sc - kWakeupInlineCap); }
        as.rdisp[(size_t)p] = total_ovf_recv;
        if (rc > kWakeupInlineCap) { total_ovf_recv += (rc - kWakeupInlineCap); }
    }

    try {
        if (total_ovf_recv > 0) { as.rbuf.resize((size_t)total_ovf_recv); }
        if (total_recv > 0) {
            as.ridx.resize((size_t)total_recv);
            as.rval.resize((size_t)total_recv);
        }
    } catch (const std::bad_alloc &) {
        as.active = false;
        gizmo_fatal_hard_exit_reviewed(90009004, "ghost wakeup async finish: payload scratch allocation failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }

    if (total_ovf_recv > 0) {
        int n_req = 0;
        for (int p = 0; p < as.n_wb_peers; p++) {
            const int rc = as.p_recv_cnt[(size_t)p];
            if (rc > kWakeupInlineCap) {
                MPI_Irecv(&as.rbuf[(size_t)as.rdisp[(size_t)p]], (rc - kWakeupInlineCap) * (int)sizeof(WakeupWire),
                          MPI_BYTE, as.wb_peers[(size_t)p], as.tag_dat, MPI_COMM_WORLD, &as.reqs[(size_t)n_req++]);
            }
        }
        if (n_req > 0) { MPI_Waitall(n_req, as.reqs.data(), as.statuses.data()); }
    }
    if (as.n_req_ovf_send > 0) {
        MPI_Waitall(as.n_req_ovf_send, as.reqs_ovf_send.data(), as.statuses_ovf_send.data());
        as.n_req_ovf_send = 0;
    }

    if (total_recv > 0) {
        int rpos = 0;
        for (int p = 0; p < as.n_wb_peers; p++) {
            const int rc = as.p_recv_cnt[(size_t)p];
            if (rc <= 0) continue;
            const int n_in = (rc < kWakeupInlineCap) ? rc : kWakeupInlineCap;
            for (int q = 0; q < n_in; q++) {
                as.ridx[(size_t)rpos] = as.recv_env[(size_t)p].recs[q].home_idx;
                as.rval[(size_t)rpos] = as.recv_env[(size_t)p].recs[q].val;
                rpos++;
            }
            if (rc > kWakeupInlineCap) {
                const int n_ovf = rc - kWakeupInlineCap;
                const int base = as.rdisp[(size_t)p];
                for (int q = 0; q < n_ovf; q++) {
                    as.ridx[(size_t)rpos] = as.rbuf[(size_t)(base + q)].home_idx;
                    as.rval[(size_t)rpos] = as.rbuf[(size_t)(base + q)].val;
                    rpos++;
                }
            }
        }
        wakeup_apply_received_scoped(as.ridx.data(), as.rval.data(), total_recv,
                                     as.scan_on_host, as.motion_armed || gx_motion_target_armed());
    }

    if (as.status_req_pending) {
        MPI_Wait(&as.status_req, MPI_STATUS_IGNORE);
        as.status_req_pending = false;
        if (as.want_status && as.loop_name != nullptr && as.global_records > 0) {
            PRINT_STATUS("  Ghost writeback (%s): %lld records exchanged (global, sent==received)",
                         as.loop_name, as.global_records);
        }
    }
    as.active = false;
}

void ghost_writeback_begin_wakeup_prezeroed_gpu_async(const char *loop_name, int skip_local_scan, int scan_on_host)
{
    /* Drain any prior pending async exchange before reusing AsyncWakeupState. */
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
    if (NTask <= 1) {
        ghost_write_detector_register_writeback();
        return;
    }

    const int *wb_peers = nullptr, *fwd_send_cnt = nullptr, *fwd_recv_cnt = nullptr;
    int n_wb_peers = 0;
    if (!ghost_wb_peer_topology(&wb_peers, &n_wb_peers, &fwd_send_cnt, &fwd_recv_cnt)) {
        /* Dense Alltoall fallback is rank-uniform and stays synchronous. */
        ghost_writeback_end_wakeup_prezeroed_gpu(loop_name, skip_local_scan, scan_on_host);
        return;
    }

    ghost_write_detector_register_writeback();
    /* Only one async wakeup exchange can ever be in flight (begin drains any prior one) and
     * MPI point-to-point between any (src, dst) is non-overtaking, so a fixed dedicated tag
     * pair cannot drift across ranks. */
    static constexpr int tag_cnt = 27700;
    static constexpr int tag_dat = 27701;

    auto &as = g_async_wakeup_state;
    as.active = false;
    as.want_status = (loop_name != nullptr && PRINT_STATUS_THIS_STEP);
    as.status_req_pending = false;
    as.scan_on_host = scan_on_host;
    as.motion_armed = gx_motion_target_armed();
    as.tag_cnt = tag_cnt;
    as.tag_dat = tag_dat;
    as.n_wb_peers = n_wb_peers;
    as.n_req_r1 = 0;
    as.n_req_ovf_send = 0;
    as.local_records_sent = 0;
    as.global_records = 0;
    as.loop_name = loop_name;
    as.status_req = MPI_REQUEST_NULL;

    if (n_wb_peers == 0) {
        if (as.want_status) {
            MPI_Ireduce(&as.local_records_sent, &as.global_records, 1, MPI_LONG_LONG, MPI_SUM, 0,
                        MPI_COMM_WORLD, &as.status_req);
            as.status_req_pending = true;
            as.active = true;
        }
        return;
    }

    static constexpr size_t kWakeupScratchRetainCapBytes = (size_t)4 << 20;
    struct ScratchGuard {
        WakeupPrezeroedScratch *s;
        explicit ScratchGuard(WakeupPrezeroedScratch *p) : s(p) { s->in_use = true; }
        ~ScratchGuard() {
            s->in_use = false;
            s->trim_oversized(kWakeupScratchRetainCapBytes);
        }
    } scratch_guard(&g_wakeup_prezeroed_scratch);
    auto &wk = g_wakeup_prezeroed_scratch;

    const int num_ghosts = ghost_get_num_ghosts();
    const int num_local  = ghost_get_num_local();
    int *nz_g = nullptr, *nz_w = nullptr, *nz_home = nullptr;
    int n_nz = 0;
    wk.host_nz_g.clear();
    wk.host_nz_w.clear();
    wk.host_nz_home.clear();
    if (!skip_local_scan && num_ghosts > 0) {
        const int *d_home_idx = ghost_get_home_index_device();
        auto reserve_wk = [](void *ctx, int count, int need_home, int **g_out, int **w_out, int **home_out) -> int {
            auto *s = static_cast<WakeupPrezeroedScratch *>(ctx);
            try {
                s->host_nz_g.resize((size_t) count);
                s->host_nz_w.resize((size_t) count);
                if (need_home) { s->host_nz_home.resize((size_t) count); }
                else { s->host_nz_home.clear(); }
            } catch (const std::bad_alloc &) {
                s->host_nz_g.clear(); s->host_nz_w.clear(); s->host_nz_home.clear();
                return 0;
            }
            *g_out = s->host_nz_g.data();
            *w_out = s->host_nz_w.data();
            *home_out = need_home ? s->host_nz_home.data() : nullptr;
            return 1;
        };
        if (!scan_on_host && gpu_domain_extract_ghost_wakeups_into(num_local, num_ghosts, d_home_idx, 1,
                                                                   reserve_wk, &wk, &n_nz)) {
            nz_g = n_nz > 0 ? wk.host_nz_g.data() : nullptr;
            nz_w = n_nz > 0 ? wk.host_nz_w.data() : nullptr;
            nz_home = (n_nz > 0 && !wk.host_nz_home.empty()) ? wk.host_nz_home.data() : nullptr;
        } else {
            wk.host_nz_g.clear(); wk.host_nz_w.clear(); wk.host_nz_home.clear();
            hydro_substep_wakeup_zero_drain_if_pending();
            particle_arena::wait_host_ready(particle_arena::fields(particle_arena::FG_TIMEBIN),
                                            "ghost_wakeup_scan_host_async");
            for (int g = 0; g < num_ghosts; g++) {
                const int w = P[num_local + g].wakeup;
                if (w > 0) {
                    wk.host_nz_g.push_back(g);
                    wk.host_nz_w.push_back(w);
                }
            }
            nz_g = wk.host_nz_g.data();
            nz_w = wk.host_nz_w.data();
            nz_home = nullptr;
            n_nz = (int) wk.host_nz_g.size();
        }
    }

    auto find_peer_slot = [wb_peers, n_wb_peers](int rank) -> int {
        int lo = 0, hi = n_wb_peers - 1;
        while (lo <= hi) {
            int mid = lo + ((hi - lo) >> 1);
            int v = wb_peers[mid];
            if (v == rank) return mid;
            if (v < rank) lo = mid + 1; else hi = mid - 1;
        }
        return -1;
    };

    try {
        as.wb_peers.assign(wb_peers, wb_peers + n_wb_peers);
        as.p_send_cnt.assign((size_t)n_wb_peers, 0);
        as.p_recv_cnt.assign((size_t)n_wb_peers, 0);
        as.sdisp.assign((size_t)n_wb_peers, 0);
        as.rdisp.assign((size_t)n_wb_peers, 0);
        as.send_env.assign((size_t)n_wb_peers, WakeupInlineEnv{});
        as.recv_env.resize((size_t)n_wb_peers);
        as.reqs.resize((size_t)2 * (size_t)n_wb_peers);
        as.statuses.resize((size_t)2 * (size_t)n_wb_peers);
        wk.nz_peer.assign((size_t)n_nz, -1);
    } catch (const std::bad_alloc &) {
        gizmo_fatal_hard_exit_reviewed(90009004, "ghost wakeup async begin: metadata allocation failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
    for (int p = 0; p < n_wb_peers; p++) { as.recv_env[(size_t)p].count = 0; }

    int *home_index = nullptr;
    if (n_nz > 0) {
        const int *recv_disp = ghost_get_wb_recv_disp();
        if (!nz_home) {
            home_index = ghost_get_home_index();
            if (!home_index) {
                gizmo_fatal_hard_exit_reviewed(90009004, "ghost wakeup async begin: owner index map unavailable",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        }
        int *home_rank = recv_disp ? nullptr : ghost_get_home_rank();
        if (!recv_disp && !home_rank) {
            gizmo_fatal_hard_exit_reviewed(90009004, "ghost wakeup async begin: owner rank map unavailable",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        auto find_owner_peer_slot = [&](int g) -> int {
            if (recv_disp) {
                int lo = 0, hi = n_wb_peers - 1;
                while (lo <= hi) {
                    const int mid = lo + ((hi - lo) >> 1);
                    const int rank = wb_peers[mid];
                    const int cnt = fwd_recv_cnt[rank];
                    const int start = recv_disp[rank];
                    if (g < start) { hi = mid - 1; }
                    else if (g >= start + cnt) { lo = mid + 1; }
                    else { return (rank != ThisTask && cnt > 0) ? mid : -1; }
                }
                return -1;
            }
            const int r = home_rank[g];
            if (r == ThisTask || r < 0 || r >= NTask) { return -1; }
            return find_peer_slot(r);
        };
        for (int k = 0; k < n_nz; k++) {
            const int g = nz_g[k];
            const int p = find_owner_peer_slot(g);
            if (p >= 0) {
                const int slot_in_peer = as.p_send_cnt[(size_t)p]++;
                const int owner_idx = nz_home ? nz_home[k] : home_index[g];
                if (slot_in_peer < kWakeupInlineCap) {
                    as.send_env[(size_t)p].recs[slot_in_peer] = {owner_idx, nz_w[k]};
                } else {
                    wk.nz_peer[(size_t)k] = p;
                }
            }
        }
        for (int p = 0; p < n_wb_peers; p++) {
            as.send_env[(size_t)p].count = as.p_send_cnt[(size_t)p];
        }
    }

    int total_send = 0, total_ovf_send = 0;
    for (int p = 0; p < n_wb_peers; p++) {
        const int sc = as.p_send_cnt[(size_t)p];
        total_send += sc;
        as.sdisp[(size_t)p] = total_ovf_send;
        if (sc > kWakeupInlineCap) { total_ovf_send += (sc - kWakeupInlineCap); }
    }
    as.local_records_sent = (long long) total_send;

    /* Pre-pack overflow send payload now while nz_g/nz_home/home_index are live, and post
     * overflow MPI_Isends immediately in begin so finish() never depends on peers calling finish(). */
    int n_ovf_send = 0;
    if (total_ovf_send > 0) {
        try {
            as.sbuf.resize((size_t)total_ovf_send);
            as.cur.assign(as.sdisp.begin(), as.sdisp.end());
            as.reqs_ovf_send.resize((size_t)n_wb_peers);
            as.statuses_ovf_send.resize((size_t)n_wb_peers);
        } catch (const std::bad_alloc &) {
            gizmo_fatal_hard_exit_reviewed(90009004, "ghost wakeup async begin: overflow send alloc failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        for (int k = 0; k < n_nz; k++) {
            const int p = wk.nz_peer[(size_t)k];
            if (p < 0) continue;
            const int dst = as.cur[(size_t)p]++;
            const int owner_idx = nz_home ? nz_home[k] : home_index[nz_g[k]];
            as.sbuf[(size_t)dst] = {owner_idx, nz_w[k]};
        }
        for (int p = 0; p < n_wb_peers; p++) {
            const int sc = as.p_send_cnt[(size_t)p];
            if (sc > kWakeupInlineCap) {
                MPI_Isend(&as.sbuf[(size_t)as.sdisp[(size_t)p]], (sc - kWakeupInlineCap) * (int)sizeof(WakeupWire),
                          MPI_BYTE, as.wb_peers[(size_t)p], tag_dat, MPI_COMM_WORLD,
                          &as.reqs_ovf_send[(size_t)n_ovf_send++]);
            }
        }
    }
    as.n_req_ovf_send = n_ovf_send;

    /* Post non-blocking Round-1 P2P and optional non-blocking status MPI_Ireduce
     * after all buffers are in their final storage. */
    int n_req = 0;
    for (int p = 0; p < n_wb_peers; p++) {
        const int t = as.wb_peers[(size_t)p];
        if (fwd_send_cnt[t] > 0) {
            MPI_Irecv(&as.recv_env[(size_t)p], (int)sizeof(WakeupInlineEnv), MPI_BYTE, t, tag_cnt,
                      MPI_COMM_WORLD, &as.reqs[(size_t)n_req++]);
        }
        if (fwd_recv_cnt[t] > 0) {
            MPI_Isend(&as.send_env[(size_t)p], (int)sizeof(WakeupInlineEnv), MPI_BYTE, t, tag_cnt,
                      MPI_COMM_WORLD, &as.reqs[(size_t)n_req++]);
        }
    }
    as.n_req_r1 = n_req;
    if (as.want_status) {
        MPI_Ireduce(&as.local_records_sent, &as.global_records, 1, MPI_LONG_LONG, MPI_SUM, 0,
                    MPI_COMM_WORLD, &as.status_req);
        as.status_req_pending = true;
    }
    as.active = true;
}

void ghost_writeback_end_bundle(const struct ghost_writeback_bundle *bundle)
{
    ghost_writeback_end_bundle_ex(bundle, 0);
}

void ghost_writeback_end_bundle_ex(const struct ghost_writeback_bundle *bundle, int skip_local_scan)
{
    if (!bundle || bundle->n_callbacks == 0) return;  /* strict no-op */

    /* Always register the writeback when the bundle is non-empty, even on
     * the NTask<=1 short-circuit, so the ghost-write detector counts it. */
    ghost_write_detector_register_writeback();

    int num_ghosts = ghost_get_num_ghosts();
    int num_local  = ghost_get_num_local();
    const int N = bundle->n_callbacks;

    if (NTask <= 1) {
        /* No reverse-comm needed; still let each callback free its snap. */
        for (int c = 0; c < N; c++) {
            const ghost_writeback_callback *cb = bundle->callbacks[c];
            cb->cleanup(cb->ctx);
        }
        return;  /* NO arena_invalidate on NTask<=1 (matches legacy). */
    }

    int *home_rank  = ghost_get_home_rank();
    int *home_index = ghost_get_home_index();
    (void)home_index;  /* used by callbacks; some need it indirectly */

    /* ---- ZERO-ALLREDUCE SPARSE PEER-SCOPED FAST PATH ----
     * Because ghost pool creation/park/restore/cleanup are strictly collective across
     * MPI_COMM_WORLD, ghost_wb_peer_topology() returns the same active/inactive answer on
     * every rank. Reverse writeback can ONLY travel from B -> A when fwd_recv_cnt[A] > 0 on B
     * (equivalently fwd_send_cnt[B] > 0 on A). Using exact peer P2P eliminates BOTH
     * MPI_Allreduce calls, the dense N*NTask MPI_Alltoall, and all O(NTask) allocations/loops. */
    const int *wb_peers = nullptr, *fwd_send_cnt = nullptr, *fwd_recv_cnt = nullptr;
    int n_wb_peers = 0;
    if (ghost_wb_peer_topology(&wb_peers, &n_wb_peers, &fwd_send_cnt, &fwd_recv_cnt)) {
        static unsigned int wb_p2p_seq = 0;
        const int tag_cnt = 27528 + (int)((wb_p2p_seq & 31u) * 2u);
        const int tag_dat = tag_cnt + 1;
        wb_p2p_seq++;

        auto find_peer_slot = [wb_peers, n_wb_peers](int rank) -> int {
            int lo = 0, hi = n_wb_peers - 1;
            while (lo <= hi) {
                int mid = lo + ((hi - lo) >> 1);
                int v = wb_peers[mid];
                if (v == rank) return mid;
                if (v < rank) lo = mid + 1; else hi = mid - 1;
            }
            return -1;
        };

        long long local_records_sent = 0;
        if (n_wb_peers == 0) {
            for (int c = 0; c < N; c++) { bundle->callbacks[c]->cleanup(bundle->callbacks[c]->ctx); }
            if (bundle->loop_name != nullptr && PRINT_STATUS_THIS_STEP) {
                long long global_records = 0;
                MPI_Reduce(&local_records_sent, &global_records, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
                if (global_records > 0) {
                    PRINT_STATUS("  Ghost writeback (%s): %lld records exchanged (global, sent==received)",
                                 bundle->loop_name, global_records);
                }
            }
            return;
        }

        struct WritebackPeerHit { int g; int c; int p; };
        std::vector<std::vector<WritebackPeerHit>> p_thread_hits;
        std::vector<int> p_send_cnt, p_recv_cnt, p_send_bytes, p_recv_bytes;
        std::vector<size_t> p_send_disp, p_recv_disp, p_cb_off;
        std::vector<MPI_Request> reqs;
        std::vector<MPI_Status> statuses;
        try {
            p_send_cnt.assign((size_t)n_wb_peers * (size_t)N, 0);
            p_recv_cnt.assign((size_t)n_wb_peers * (size_t)N, 0);
            p_send_bytes.assign((size_t)n_wb_peers, 0);
            p_recv_bytes.assign((size_t)n_wb_peers, 0);
            p_send_disp.assign((size_t)n_wb_peers, 0);
            p_recv_disp.assign((size_t)n_wb_peers, 0);
            p_cb_off.assign((size_t)n_wb_peers * (size_t)N, 0);
            reqs.resize((size_t)2 * (size_t)n_wb_peers);
            statuses.resize((size_t)2 * (size_t)n_wb_peers);
        } catch (const std::bad_alloc &) {
            for (int c = 0; c < N; c++) { bundle->callbacks[c]->cleanup(bundle->callbacks[c]->ctx); }
            gizmo_fatal_hard_exit_reviewed(7741,
                "REVIEWED_HARD_MID_PROTOCOL: ghost_writeback P2P metadata OOM",
                __FILE__, __LINE__, __FUNCTION__);
        }
        bool p_compact = (skip_local_scan != 0);
        int send_layout_ok = 1;

        if (!skip_local_scan && num_ghosts > 0) {
#ifdef _OPENMP
            const int use_omp_p = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long)num_ghosts);
#else
            const int use_omp_p = 0;
#endif
            if (use_omp_p) {
#ifdef _OPENMP
                const int max_thr = omp_get_max_threads();
                int actual_nthr = 0;
                int omp_oom = 0;
                int bad_peer = 0;
                try {
                    p_thread_hits.resize((size_t)max_thr);
                    std::vector<std::vector<int>> t_cnt((size_t)max_thr, std::vector<int>((size_t)n_wb_peers * (size_t)N, 0));
#pragma omp parallel num_threads(max_thr) reduction(|:omp_oom, bad_peer)
                    {
                        const int tid = omp_get_thread_num();
                        const int nt  = omp_get_num_threads();
                        if (tid == 0) { actual_nthr = nt; }
                        const int g0 = (int)(((long long)tid * num_ghosts) / nt);
                        const int g1 = (int)(((long long)(tid + 1) * num_ghosts) / nt);
                        int *lc = t_cnt[(size_t)tid].data();
                        auto &lh = p_thread_hits[(size_t)tid];
                        int last_r = -1, last_p = -1;
                        try {
                            for (int g = g0; g < g1; g++) {
                                const int r = home_rank[g];
                                const int p = (r == last_r) ? last_p : find_peer_slot(r);
                                last_r = r; last_p = p;
                                if (p < 0) { bad_peer |= 1; break; }
                                for (int c = 0; c < N; c++) {
                                    if (bundle->callbacks[c]->delta_for_ghost(bundle->callbacks[c]->ctx, g, num_local)) {
                                        lc[(size_t)p * (size_t)N + (size_t)c]++;
                                        lh.push_back({g, c, p});
                                    }
                                }
                            }
                        } catch (const std::bad_alloc &) {
                            omp_oom = 1;
                            lh.clear();
                        }
                    }
                    if (bad_peer) {
                        send_layout_ok = 0;
                        p_thread_hits.clear();
                    } else if (!omp_oom && actual_nthr > 0 && actual_nthr <= max_thr) {
                        p_thread_hits.resize((size_t)actual_nthr);
                        for (int tid = 0; tid < actual_nthr; tid++) {
                            const int *lc = t_cnt[(size_t)tid].data();
                            for (size_t k = 0; k < p_send_cnt.size(); k++) {
                                p_send_cnt[k] += lc[k];
                                local_records_sent += lc[k];
                            }
                        }
                        p_compact = true;
                    } else {
                        p_thread_hits.clear();
                        std::fill(p_send_cnt.begin(), p_send_cnt.end(), 0);
                        local_records_sent = 0;
                    }
                } catch (const std::bad_alloc &) {
                    p_thread_hits.clear();
                    std::fill(p_send_cnt.begin(), p_send_cnt.end(), 0);
                    local_records_sent = 0;
                }
#endif
            }
            if (!p_compact && send_layout_ok) {
                try {
                    p_thread_hits.resize(1);
                    auto &lh = p_thread_hits[0];
                    int last_r = -1, last_p = -1;
                    for (int g = 0; g < num_ghosts; g++) {
                        const int r = home_rank[g];
                        const int p = (r == last_r) ? last_p : find_peer_slot(r);
                        last_r = r; last_p = p;
                        if (p < 0) { send_layout_ok = 0; break; }
                        for (int c = 0; c < N; c++) {
                            if (bundle->callbacks[c]->delta_for_ghost(bundle->callbacks[c]->ctx, g, num_local)) {
                                p_send_cnt[(size_t)p * (size_t)N + (size_t)c]++;
                                local_records_sent++;
                                lh.push_back({g, c, p});
                            }
                        }
                    }
                    if (send_layout_ok) { p_compact = true; }
                } catch (const std::bad_alloc &) {
                    p_thread_hits.clear();
                    std::fill(p_send_cnt.begin(), p_send_cnt.end(), 0);
                    local_records_sent = 0;
                    int last_r = -1, last_p = -1;
                    for (int g = 0; g < num_ghosts; g++) {
                        const int r = home_rank[g];
                        const int p = (r == last_r) ? last_p : find_peer_slot(r);
                        last_r = r; last_p = p;
                        if (p < 0) { send_layout_ok = 0; break; }
                        for (int c = 0; c < N; c++) {
                            if (bundle->callbacks[c]->delta_for_ghost(bundle->callbacks[c]->ctx, g, num_local)) {
                                p_send_cnt[(size_t)p * (size_t)N + (size_t)c]++;
                                local_records_sent++;
                            }
                        }
                    }
                }
            }
        }

        size_t total_send_bytes = 0;
        for (int p = 0; p < n_wb_peers && send_layout_ok; p++) {
            size_t running = 0;
            for (int c = 0; c < N; c++) {
                const size_t ds = bundle->callbacks[c]->delta_size;
                const size_t cnt = (size_t)p_send_cnt[(size_t)p * (size_t)N + (size_t)c];
                if (ds > 0 && cnt > ((size_t)INT_MAX - running) / ds) { send_layout_ok = 0; break; }
                p_cb_off[(size_t)p * (size_t)N + (size_t)c] = running;
                running += cnt * ds;
            }
            if (!send_layout_ok || running > (size_t)INT_MAX - total_send_bytes) { send_layout_ok = 0; break; }
            p_send_bytes[(size_t)p] = (int)running;
            p_send_disp[(size_t)p] = total_send_bytes;
            total_send_bytes += running;
        }

        char *send_buf = (send_layout_ok && total_send_bytes > 0) ? (char *)malloc(total_send_bytes) : NULL;
        if (send_layout_ok && total_send_bytes > 0 && !send_buf) { send_layout_ok = 0; }
        if (!send_layout_ok) {
            for (int p = 0; p < n_wb_peers; p++) { p_send_cnt[(size_t)p * (size_t)N] = -1; }
        }

        /* Round 1: sparse P2P count exchange over active peers ONLY (0 Allreduce, 0 Alltoall). */
        int n_req = 0;
        for (int p = 0; p < n_wb_peers; p++) {
            const int t = wb_peers[p];
            if (fwd_send_cnt[t] > 0) {
                MPI_Irecv(&p_recv_cnt[(size_t)p * (size_t)N], N, MPI_INT, t, tag_cnt, MPI_COMM_WORLD, &reqs[(size_t)n_req++]);
            }
        }
        for (int p = 0; p < n_wb_peers; p++) {
            const int t = wb_peers[p];
            if (fwd_recv_cnt[t] > 0) {
                MPI_Isend(&p_send_cnt[(size_t)p * (size_t)N], N, MPI_INT, t, tag_cnt, MPI_COMM_WORLD, &reqs[(size_t)n_req++]);
            }
        }
        if (n_req > 0) { MPI_Waitall(n_req, reqs.data(), statuses.data()); }

        int peer_aborted = 0;
        int recv_layout_ok = 1;
        size_t total_recv_bytes = 0;
        for (int p = 0; p < n_wb_peers; p++) {
            if (p_recv_cnt[(size_t)p * (size_t)N] < 0) { peer_aborted = 1; break; }
            size_t running = 0;
            for (int c = 0; c < N; c++) {
                const size_t ds = bundle->callbacks[c]->delta_size;
                const size_t cnt = (size_t)p_recv_cnt[(size_t)p * (size_t)N + (size_t)c];
                if (ds > 0 && cnt > ((size_t)INT_MAX - running) / ds) { recv_layout_ok = 0; break; }
                running += cnt * ds;
            }
            if (!recv_layout_ok || running > (size_t)INT_MAX - total_recv_bytes) { recv_layout_ok = 0; break; }
            p_recv_bytes[(size_t)p] = (int)running;
            p_recv_disp[(size_t)p] = total_recv_bytes;
            total_recv_bytes += running;
        }
        char *recv_buf = (!peer_aborted && recv_layout_ok && total_recv_bytes > 0) ? (char *)malloc(total_recv_bytes) : NULL;
        if (!peer_aborted && recv_layout_ok && total_recv_bytes > 0 && !recv_buf) { recv_layout_ok = 0; }

        if (!send_layout_ok || peer_aborted || !recv_layout_ok) {
            free(recv_buf); free(send_buf);
            p_thread_hits.clear();
            for (int c = 0; c < N; c++) { bundle->callbacks[c]->cleanup(bundle->callbacks[c]->ctx); }
            gizmo_fatal_hard_exit_reviewed(7741,
                "REVIEWED_HARD_MID_PROTOCOL: ghost_writeback P2P layout overflow or OOM",
                __FILE__, __LINE__, __FUNCTION__);
        }

        if (total_send_bytes > 0 || total_recv_bytes > 0) {
            /* Pack only non-empty sends */
            if (total_send_bytes > 0) {
                std::vector<int> p_prog;
                try {
                    p_prog.assign((size_t)n_wb_peers * (size_t)N, 0);
                } catch (const std::bad_alloc &) {
                    free(recv_buf); free(send_buf);
                    p_thread_hits.clear();
                    for (int c = 0; c < N; c++) { bundle->callbacks[c]->cleanup(bundle->callbacks[c]->ctx); }
                    gizmo_fatal_hard_exit_reviewed(7741,
                        "REVIEWED_HARD_MID_PROTOCOL: ghost_writeback P2P pack progress OOM",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                if (p_compact) {
                    for (size_t th = 0; th < p_thread_hits.size(); th++) {
                        const auto &hits = p_thread_hits[th];
                        for (size_t hi = 0; hi < hits.size(); hi++) {
                            const int g = hits[hi].g, c = hits[hi].c, p = hits[hi].p;
                            const ghost_writeback_callback *cb = bundle->callbacks[c];
                            const int idx_p = p_prog[(size_t)p * (size_t)N + (size_t)c]++;
                            const size_t offset = p_send_disp[(size_t)p] + p_cb_off[(size_t)p * (size_t)N + (size_t)c] + (size_t)idx_p * cb->delta_size;
                            cb->pack_delta(cb->ctx, g, num_local, send_buf + offset);
                        }
                    }
                } else {
                    int last_r = -1, last_p = -1;
                    for (int g = 0; g < num_ghosts; g++) {
                        const int r = home_rank[g];
                        const int p = (r == last_r) ? last_p : find_peer_slot(r);
                        last_r = r; last_p = p;
                        if (p < 0) continue;
                        for (int c = 0; c < N; c++) {
                            const ghost_writeback_callback *cb = bundle->callbacks[c];
                            if (cb->delta_for_ghost(cb->ctx, g, num_local)) {
                                const int idx_p = p_prog[(size_t)p * (size_t)N + (size_t)c]++;
                                const size_t offset = p_send_disp[(size_t)p] + p_cb_off[(size_t)p * (size_t)N + (size_t)c] + (size_t)idx_p * cb->delta_size;
                                cb->pack_delta(cb->ctx, g, num_local, send_buf + offset);
                            }
                        }
                    }
                }
            }
            p_thread_hits.clear();

            /* Round 2: sparse P2P payload exchange ONLY for non-zero peer segments. */
            n_req = 0;
            for (int p = 0; p < n_wb_peers; p++) {
                if (p_recv_bytes[(size_t)p] > 0) {
                    MPI_Irecv(recv_buf + p_recv_disp[(size_t)p], p_recv_bytes[(size_t)p], MPI_BYTE,
                              wb_peers[p], tag_dat, MPI_COMM_WORLD, &reqs[(size_t)n_req++]);
                }
            }
            for (int p = 0; p < n_wb_peers; p++) {
                if (p_send_bytes[(size_t)p] > 0) {
                    MPI_Isend(send_buf + p_send_disp[(size_t)p], p_send_bytes[(size_t)p], MPI_BYTE,
                              wb_peers[p], tag_dat, MPI_COMM_WORLD, &reqs[(size_t)n_req++]);
                }
            }
            if (n_req > 0) { MPI_Waitall(n_req, reqs.data(), statuses.data()); }

            /* Canonical ascending-rank apply loop (wb_peers is sorted ascending). */
            if (total_recv_bytes > 0) {
                for (int p = 0; p < n_wb_peers; p++) {
                    if (p_recv_bytes[(size_t)p] == 0) continue;
                    size_t cb_base = p_recv_disp[(size_t)p];
                    for (int c = 0; c < N; c++) {
                        const ghost_writeback_callback *cb = bundle->callbacks[c];
                        const size_t ds = cb->delta_size;
                        const int n_records = p_recv_cnt[(size_t)p * (size_t)N + (size_t)c];
                        for (int r = 0; r < n_records; r++) {
                            const void *rec = recv_buf + cb_base + (size_t)r * ds;
                            cb->apply_delta(cb->ctx, rec);
                            ghost_writeback_mark_tsub_mirror(rec);
                            if (gx_motion_target_armed()) { gx_motion_target_mark_host(*(const int *)rec); }
                        }
                        cb_base += (size_t)n_records * ds;
                    }
                }
                gpu_particles_arena_invalidate();
            }
        }
        free(recv_buf); free(send_buf);
        for (int c = 0; c < N; c++) { bundle->callbacks[c]->cleanup(bundle->callbacks[c]->ctx); }

        if (bundle->loop_name != nullptr && PRINT_STATUS_THIS_STEP) {
            long long global_records = 0;
            MPI_Reduce(&local_records_sent, &global_records, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
            if (global_records > 0) {
                PRINT_STATUS("  Ghost writeback (%s): %lld records exchanged (global, sent==received)",
                             bundle->loop_name, global_records);
            }
        }
        return;
    }

    /* ---- Per-callback per-rank count matrix.
     * send_count[c * NTask + t] = number of cb-c records to send to rank t.
     * Checked collectively in the single send-layout vote below so no extra
     * global synchronization is added on the successful writeback path. */
    int *send_count = (int *) calloc((size_t)N * NTask, sizeof(int));

    /* ---- SINGLE COUNT + RECORD PASS over ghosts.
     * Recording compact (g, c) hits avoids calling delta_for_ghost a second time
     * and avoids scanning untouched ghosts during pack. When num_ghosts is large,
     * partition [0, num_ghosts) into explicit contiguous per-thread ranges so
     * concatenating thread-local hit lists preserves exact ascending (g, c) order
     * (bit-for-bit identical MPI wire layout). Any allocation failure inside an
     * OpenMP thread is caught in-region and falls back cleanly to the serial pass. */
    struct WritebackHit { int g; int c; };
    std::vector<std::vector<WritebackHit>> thread_hits;
    bool have_compact_hits = (skip_local_scan != 0);

#ifdef _OPENMP
    const int use_omp = (!skip_local_scan && send_count != NULL && num_ghosts > 0
                         && gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) num_ghosts));
#else
    const int use_omp = 0;
#endif
    if (use_omp) {
#ifdef _OPENMP
        const int nthr = omp_get_max_threads();
        int actual_nthr = 0;
        int oom = 0;
        std::vector<std::vector<int>> t_counts;
        try {
            thread_hits.resize((size_t) nthr);
            t_counts.resize((size_t) nthr);
            for (int th = 0; th < nthr; th++) {t_counts[(size_t) th].assign((size_t) N * (size_t) NTask, 0);}
        } catch (const std::bad_alloc &) {
            oom = 1;
        }
        if (!oom) {
#pragma omp parallel num_threads(nthr)
            {
                const int tid = omp_get_thread_num();
                const int nact = omp_get_num_threads();
                if (tid == 0) {actual_nthr = nact;}
                if (tid < nthr) {
                    const int g_lo = (int)(((long long) tid * (long long) num_ghosts) / (long long) nact);
                    const int g_hi = (int)(((long long) (tid + 1) * (long long) num_ghosts) / (long long) nact);
                    auto &my_hits = thread_hits[(size_t) tid];
                    int *my_cnt = t_counts[(size_t) tid].data();
                    for (int g = g_lo; g < g_hi; g++) {
                        if (__atomic_load_n(&oom, __ATOMIC_RELAXED)) {break;}
                        const int t = home_rank[g];
                        for (int c = 0; c < N; c++) {
                            const ghost_writeback_callback *cb = bundle->callbacks[c];
                            if (cb->delta_for_ghost(cb->ctx, g, num_local)) {
                                my_cnt[c * NTask + t]++;
                                try {
                                    my_hits.push_back(WritebackHit{g, c});
                                } catch (const std::bad_alloc &) {
                                    __atomic_store_n(&oom, 1, __ATOMIC_RELAXED);
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    __atomic_store_n(&oom, 1, __ATOMIC_RELAXED);
                }
            }
            if (!oom && actual_nthr > 0 && actual_nthr <= nthr) {
                thread_hits.resize((size_t) actual_nthr);
                for (int th = 0; th < actual_nthr; th++) {
                    const int *tc = t_counts[(size_t) th].data();
                    for (int k = 0; k < N * NTask; k++) {send_count[k] += tc[k];}
                }
                have_compact_hits = true;
            } else {
                thread_hits.clear();
            }
        }
#endif
    }
    if (send_count && !have_compact_hits && num_ghosts > 0) {
        try {
            thread_hits.resize(1);
            auto &hits = thread_hits[0];
            for (int g = 0; g < num_ghosts; g++) {
                const int t = home_rank[g];
                for (int c = 0; c < N; c++) {
                    const ghost_writeback_callback *cb = bundle->callbacks[c];
                    if (cb->delta_for_ghost(cb->ctx, g, num_local)) {
                        send_count[c * NTask + t]++;
                        hits.push_back(WritebackHit{g, c});
                    }
                }
            }
            have_compact_hits = true;
        } catch (const std::bad_alloc &) {
            thread_hits.clear();
            memset(send_count, 0, (size_t) N * (size_t) NTask * sizeof(int));
            for (int g = 0; g < num_ghosts; g++) {
                const int t = home_rank[g];
                for (int c = 0; c < N; c++) {
                    const ghost_writeback_callback *cb = bundle->callbacks[c];
                    if (cb->delta_for_ghost(cb->ctx, g, num_local)) {
                        send_count[c * NTask + t]++;
                    }
                }
            }
        }
    }

    /* Local record count = total records this rank will send. Captured here
     * (before send_count is freed below) for the optional rank-0 traffic
     * print after the apply pass. Global SUM == global received (matter
     * conservation in the alltoallv), so one MPI_Reduce gives both numbers. */
    long long local_records_sent = 0;
    if (send_count) {
        for (int c = 0; c < N; c++) {
            for (int t = 0; t < NTask; t++) {
                local_records_sent += send_count[c * NTask + t];
            }
        }
    }

    /* ---- Per-rank send byte counts, displacements, and count-exchange buffers
     * (all checked collectively in one MPI_Allreduce so the happy path pays zero
     * extra global synchronizations). */
    int *send_bytes     = send_count ? (int *) calloc(NTask, sizeof(int)) : NULL;
    int *send_byte_disp = send_count ? (int *) malloc(NTask * sizeof(int)) : NULL;
    size_t *cb_off      = send_count ? (size_t *) calloc((size_t)N * NTask, sizeof(size_t)) : NULL;
    int *alltoall_send  = send_count ? (int *) malloc((size_t)NTask * N * sizeof(int)) : NULL;
    int *alltoall_recv  = send_count ? (int *) malloc((size_t)NTask * N * sizeof(int)) : NULL;
    int *recv_count     = send_count ? (int *) calloc((size_t)N * NTask, sizeof(int)) : NULL;
    int send_layout_ok  = (send_count && send_bytes && send_byte_disp && cb_off
                           && alltoall_send && alltoall_recv && recv_count) ? 1 : 0;
    size_t total_send_bytes = 0;
    if (send_layout_ok) {
        for (int t = 0; t < NTask; t++) {
            size_t running = 0;
            for (int c = 0; c < N; c++) {
                const size_t ds = bundle->callbacks[c]->delta_size;
                const size_t cnt = (size_t)send_count[c * NTask + t];
                if (ds > 0 && cnt > ((size_t)INT_MAX - running) / ds) {send_layout_ok = 0; break;}
                cb_off[c * NTask + t] = running;
                running += cnt * ds;
            }
            if (!send_layout_ok || running > (size_t)INT_MAX - total_send_bytes) {send_layout_ok = 0; break;}
            send_bytes[t] = (int)running;
            send_byte_disp[t] = (int)total_send_bytes;
            total_send_bytes += running;
        }
    }
    char *send_buf = send_layout_ok ? (char *) malloc(total_send_bytes > 0 ? total_send_bytes : 1) : NULL;
    int *pack_progress = send_layout_ok ? (int *) calloc((size_t)N * NTask, sizeof(int)) : NULL;
    if (!send_buf || !pack_progress) {send_layout_ok = 0;}
    {
        int wb_flags_local[2]  = {send_layout_ok ? 0 : 1, (local_records_sent > 0) ? 1 : 0};
        int wb_flags_global[2] = {0, 0};
        MPI_Allreduce(wb_flags_local, wb_flags_global, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (wb_flags_global[0]) {
            if (!send_layout_ok) {
                fprintf(stderr, "ghost_writeback_end_bundle: rank %d send/count layout overflow or OOM (total_send_bytes=%zu)\n",
                        ThisTask, total_send_bytes);
                fflush(stderr);
            }
            free(pack_progress); free(send_buf); free(recv_count); free(alltoall_recv); free(alltoall_send);
            free(cb_off); free(send_byte_disp); free(send_bytes); free(send_count);
            thread_hits.clear(); thread_hits.shrink_to_fit();
            endrun(7741);
            gizmo_exit_bad_stop_if_requested("ghost_writeback:send_layout");
            return;
        }
        if (!wb_flags_global[1]) {
            /* Zero ghost modifications on every rank: skip Alltoall, 2nd Allreduce,
             * Alltoallv, apply pass, arena_invalidate, and status MPI_Reduce. */
            free(pack_progress); free(send_buf); free(recv_count); free(alltoall_recv); free(alltoall_send);
            free(cb_off); free(send_byte_disp); free(send_bytes); free(send_count);
            thread_hits.clear(); thread_hits.shrink_to_fit();
            for (int c = 0; c < N; c++) {
                const ghost_writeback_callback *cb = bundle->callbacks[c];
                cb->cleanup(cb->ctx);
            }
            return;
        }
    }

    /* ---- SINGLE PACK PASS over recorded hits (or full scan fallback on OOM).
     * Per-(c, t) progress counters track how many cb-c records have already been
     * packed for rank t inside its segment. */
    if (have_compact_hits) {
        for (size_t th = 0; th < thread_hits.size(); th++) {
            const auto &hits = thread_hits[th];
            for (size_t hi = 0; hi < hits.size(); hi++) {
                const int g = hits[hi].g;
                const int c = hits[hi].c;
                const int t = home_rank[g];
                const ghost_writeback_callback *cb = bundle->callbacks[c];
                const size_t ds = cb->delta_size;
                const int p = pack_progress[c * NTask + t]++;
                const size_t offset = (size_t)send_byte_disp[t]
                                    + cb_off[c * NTask + t]
                                    + (size_t)p * ds;
                cb->pack_delta(cb->ctx, g, num_local, send_buf + offset);
            }
        }
    } else {
        for (int g = 0; g < num_ghosts; g++) {
            int t = home_rank[g];
            for (int c = 0; c < N; c++) {
                const ghost_writeback_callback *cb = bundle->callbacks[c];
                if (cb->delta_for_ghost(cb->ctx, g, num_local)) {
                    const size_t ds = cb->delta_size;
                    int p = pack_progress[c * NTask + t]++;
                    size_t offset = (size_t)send_byte_disp[t]
                                  + cb_off[c * NTask + t]
                                  + (size_t)p * ds;
                    cb->pack_delta(cb->ctx, g, num_local, send_buf + offset);
                }
            }
        }
    }
    /* Release per-thread hit lists before allocating receive buffers. */
    thread_hits.clear();
    thread_hits.shrink_to_fit();
    free(pack_progress);
    free(cb_off);

    /* ---- ONE MPI_Alltoall on the count matrix (buffers already allocated and
     * collectively verified above). Each rank sends N integers (one per callback)
     * to every other rank; receiver gets the per-cb counts arriving FROM each rank. */
    for (int t = 0; t < NTask; t++) {
        for (int c = 0; c < N; c++) {
            alltoall_send[t * N + c] = send_count[c * NTask + t];
        }
    }
    MPI_Alltoall(alltoall_send, N, MPI_INT, alltoall_recv, N, MPI_INT, MPI_COMM_WORLD);
    /* Untranspose to recv_count[c * NTask + t] = # cb-c records arriving from rank t. */
    for (int t = 0; t < NTask; t++) {
        for (int c = 0; c < N; c++) {
            recv_count[c * NTask + t] = alltoall_recv[t * N + c];
        }
    }
    free(alltoall_send); free(alltoall_recv);

    /* ---- Per-rank recv byte counts and displacements (checked in size_t against INT_MAX). */
    int *recv_bytes     = (int *) calloc(NTask, sizeof(int));
    int *recv_byte_disp = (int *) malloc(NTask * sizeof(int));
    int recv_layout_ok = (recv_count && recv_bytes && recv_byte_disp) ? 1 : 0;
    size_t total_recv_bytes = 0;
    if (recv_layout_ok) {
        for (int t = 0; t < NTask; t++) {
            size_t running = 0;
            for (int c = 0; c < N; c++) {
                const size_t ds = bundle->callbacks[c]->delta_size;
                const size_t cnt = (size_t)recv_count[c * NTask + t];
                if (ds > 0 && cnt > ((size_t)INT_MAX - running) / ds) {recv_layout_ok = 0; break;}
                running += cnt * ds;
            }
            if (!recv_layout_ok || running > (size_t)INT_MAX - total_recv_bytes) {recv_layout_ok = 0; break;}
            recv_bytes[t] = (int)running;
            recv_byte_disp[t] = (int)total_recv_bytes;
            total_recv_bytes += running;
        }
    }
    char *recv_buf = recv_layout_ok ? (char *) malloc(total_recv_bytes > 0 ? total_recv_bytes : 1) : NULL;
    if (!recv_buf) {recv_layout_ok = 0;}
    {
        int recv_ok_all = 0;
        MPI_Allreduce(&recv_layout_ok, &recv_ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if (!recv_ok_all) {
            if (!recv_layout_ok) {
                fprintf(stderr, "ghost_writeback_end_bundle: rank %d recv byte layout overflow or OOM (total_recv_bytes=%zu)\n",
                        ThisTask, total_recv_bytes);
                fflush(stderr);
            }
            free(recv_buf); free(recv_byte_disp); free(recv_bytes); free(recv_count);
            free(send_buf); free(send_bytes); free(send_byte_disp); free(send_count);
            endrun(7741);
            gizmo_exit_bad_stop_if_requested("ghost_writeback:recv_layout");
            return;
        }
    }

    /* ---- ONE sparse P2P Alltoallv on the byte stream (size = 1). */
    gizmo_mpi_alltoallv_p2p(send_buf, send_bytes, send_byte_disp,
                            recv_buf, recv_bytes, recv_byte_disp,
                            1, MPI_COMM_WORLD);
    free(send_buf); free(send_bytes); free(send_byte_disp); free(send_count);

    /* ---- SINGLE APPLY PASS over received bytes. For each rank-t segment
     * (in canonical rank order), demultiplex by callback in canonical
     * bundle order using the per-cb-per-rank recv_count. */
    for (int t = 0; t < NTask; t++) {
        size_t cb_base = (size_t)recv_byte_disp[t];
        for (int c = 0; c < N; c++) {
            const ghost_writeback_callback *cb = bundle->callbacks[c];
            const size_t ds = cb->delta_size;
            int n_records = recv_count[c * NTask + t];
            for (int r = 0; r < n_records; r++) {
                const void *rec = recv_buf + cb_base + (size_t)r * ds;
                cb->apply_delta(cb->ctx, rec);
                ghost_writeback_mark_tsub_mirror(rec);
                /* A loop that changes its neighbours' velocities has the runner
                 * arm the motion-target set for its writeback: the owner this
                 * delta landed on is then a particle whose bound must be raised.
                 * Every delta record begins with its home index (the callbacks'
                 * contract, ghost_writeback.h). */
                if(gx_motion_target_armed()) {gx_motion_target_mark_host(*(const int *)rec);}
            }
            cb_base += (size_t)n_records * ds;
        }
    }

    free(recv_buf); free(recv_bytes); free(recv_byte_disp); free(recv_count);

    /* Invalidate arena before per-callback cleanup so device-side cleanup hooks
     * (e.g., S2 velocity-bound refresh) never observe stale pre-writeback Vel. */
    gpu_particles_arena_invalidate();
    for (int c = 0; c < N; c++) {
        const ghost_writeback_callback *cb = bundle->callbacks[c];
        cb->cleanup(cb->ctx);
    }

    /* Rank-0 traffic print, on status steps only (the reduction exists only to feed it, and the
     * gate is the same on every task). Bundles without a loop_name stay silent. The record count
     * is summed over tasks so rank 0 reports total traffic, not just its own share. */
    if (bundle->loop_name != nullptr && PRINT_STATUS_THIS_STEP) {
        long long global_records = 0;
        MPI_Reduce(&local_records_sent, &global_records, 1, MPI_LONG_LONG,
                   MPI_SUM, 0, MPI_COMM_WORLD);
        if (global_records > 0) {
            PRINT_STATUS("  Ghost writeback (%s): %lld records exchanged (global, sent==received)",
                         bundle->loop_name, global_records);
        }
    }
}



/* --- AGSForce variant (RETIRED) -----------------------------------------
 * The standalone ghost_writeback_{zero_,}agsforce path was retired when
 * AgsForceSpec migrated to the generic ghost_writeback bundle scaffold
 * (PARTICLE_ADD_VEC3 on Vel/dp, PARTICLE_ADD on NInteractions, PARTICLE_MAX
 * on wakeup) wired up directly in gravity/ags_force_loop.cc. Deleted once
 * migrated; no callers remained. */




/* --- SwallowTime variant (RETIRED) --------------------------------------
 * The ghost_writeback_{zero_,}swallowtime compatibility wrappers were
 * retired once SinkEnv1Spec migrated to the generic bundle scaffold:
 * sinks/sink_env1_loop.cc reverse-communicates SwallowTime via a
 * PARTICLE_MIN(particle_data::SwallowTime) manifest op. No callers
 * remained; the singleton-bundle wrappers and their ghost_writeback_ops.h
 * include were deleted with them. */


/* ThermalFB snapshot-based ghost_writeback_thermalfb / ghost_writeback_zero_thermalfb
 * retired; replaced by generic bundle in thermal_fb_loop.cc. */




/* --- MechFB variant (RETIRED) -------------------------------------------
 * The ghost_writeback_mechfb compatibility wrapper was retired once the
 * legacy galaxy_sf/mechanical_fb_gpu.cc evaluator was deleted: MechFBSpec
 * in galaxy_sf/mechfb_loop.cc owns the per-gas MechFBGasDelta reverse-comm
 * via its mechfb_writeback_detail custom generic-bundle callback. No
 * callers remained. */


    /* --- Grain backreaction variant (RETIRED) --------------------------------
     * The ghost_writeback_{zero_,}grainbackrx compatibility wrappers were
     * retired once GrainBackrxSpec migrated to the generic bundle scaffold:
     * solids/grain_physics_loop.cc reverse-communicates the grain_backrx
     * j-writes (Vel/VelPred/dp + Grain_AccelTimeMin min-update, plus the
     * GRAIN_EVOLUTION COND/SUBL fields) via the generic ghost-writeback
     * bundle. The multifluid GRAIN_FLUID-gate removal is captured upstream
     * via DO_FLUID_ALTSPECIES_DRAG_CALCULATION on grain_physics_loop.{cc,h}. */



/* RadFBRP variant retired.
 * RadFBRPSpec in galaxy_sf/radfb_rp_loop.{h,cc} now owns the j-side
 * reverse-comm via the generic ghost-writeback bundle (PARTICLE_ADD_VEC3
 * on Vel/dp + GAS_ADD_VEC3 on VelPred). */

/* RT source injection variant retired.
 * RtSrcInjectionSpec in
 * radiation/rt_source_injection_loop.{h,cc} now owns the j-side
 * reverse-comm via the generic ghost-writeback bundle. Three new
 * generic ops added at the same time to mesh/ghost_writeback_ops.h
 * (GAS_ADD_ARRAY, GAS_ADD_2D, GAS_ADD_VEC3_ARRAY) cover the field
 * shapes the legacy bespoke snapshot-diff handled: Rad_Je / Rad_E_gamma /
 * Rad_E_gamma_Pred (gas-side 1D), Rad_Intensity[/Pred] (gas-side 2D),
 * Rad_Flux[/Pred] (gas-side array-of-Vec3). */


/* --- Ghost-write detector (debug builds only) ----------------------------- */

#ifdef GIZMO_GPU_ARENA_DEBUG

static struct particle_data *gwd_P_snap = NULL;
static struct gas_cell_data *gwd_CellP_snap = NULL;
static int gwd_n_snap = 0;
static int gwd_local_at_snap = 0;
static int gwd_wb_count_at_snap = 0;
static int gwd_wb_count = 0;
static const char *gwd_kernel = "(none)";
static int gwd_active = 0;

void ghost_write_detector_register_writeback(void) { gwd_wb_count++; }

/* Re-snapshot ghost P/CellP at the current state. Called by gpu_ngb_list_build
 * after its lazy-drift loop updates Ti_current + Pos on touched ghost slots —
 * those updates are NOT a "kernel write" the detector should flag (they're
 * caller-side predicted-state setup), so we move the comparison baseline to
 * the post-drift state. The remaining detector window (kernel + scatter) then
 * catches any genuine kernel-side writes that need a writeback.
 *
 * CellP may be NULL when this fires for a DM/sidm/CBE-only run with no gas
 * particles allocated (AgsDensity opted into the detector via the default
 * runner hook, and AgsDensity is the first detector
 * client that can run with CellP unallocated). Skip the CellP snapshot in
 * that case; the gwd_CellP_snap pointer stays NULL from begin(). */
void ghost_write_detector_resnapshot_after_lazy_drift(void)
{
    if(!gwd_active) return;
    if(gwd_n_snap <= 0) return;
    int local = ghost_get_num_local();
    int n = ghost_get_num_ghosts();
    /* If layout changed mid-window we already can't compare — leave the
     * snapshot alone; the original alarm logic handles it. */
    if(local != gwd_local_at_snap || n != gwd_n_snap) return;
    memcpy(gwd_P_snap,    P     + local, n * sizeof(struct particle_data));
    if(CellP != NULL && gwd_CellP_snap != NULL) {
        memcpy(gwd_CellP_snap, CellP + local, n * sizeof(struct gas_cell_data));
    }
}

void ghost_write_detector_begin(const char *kernel_name)
{
    if(NTask <= 1) return;
    int n = ghost_get_num_ghosts();
    if(n <= 0) return;
    int local = ghost_get_num_local();
    if(gwd_active) {
        /* Nested begin without an end — programmer error. */
        fprintf(stderr, "[ghost_write_detector] nested begin('%s') while '%s' still active\n",
                kernel_name ? kernel_name : "(null)", gwd_kernel);
        endrun(91234);
    }
    /* new[], not malloc: particle_data is over-aligned (32 bytes) and malloc
     * cannot honour that. These cross function boundaries, so the LIFO arena is
     * not an option; new[] aligns an over-aligned type on its own. */
    gwd_P_snap = new struct particle_data[n];
    memcpy(gwd_P_snap, P + local, n * sizeof(struct particle_data));
    /* CellP=NULL guard: DM-only / sidm-only / CBE-only runs have no gas
     * particles and no CellP backing. The detector was added via the
     * default runner hook for AgsDensity, which is the first
     * detector client that can fire with CellP unallocated. Leave
     * gwd_CellP_snap=NULL in that case; end() skips the CellP memcmp. */
    if(CellP != NULL) {
        gwd_CellP_snap = new struct gas_cell_data[n];
        memcpy(gwd_CellP_snap, CellP + local, n * sizeof(struct gas_cell_data));
    } else {
        gwd_CellP_snap = NULL;
    }
    gwd_n_snap = n;
    gwd_local_at_snap = local;
    gwd_wb_count_at_snap = gwd_wb_count;
    gwd_kernel = kernel_name ? kernel_name : "(unnamed)";
    gwd_active = 1;
}

void ghost_write_detector_end(void)
{
    if(!gwd_active) return;
    int wb_ran = (gwd_wb_count > gwd_wb_count_at_snap);
    if(!wb_ran) {
        /* Use the local count captured at begin(); if it changed, ghost layout
         * was rebuilt mid-window — treat as a write-detection failure. */
        int local_now = ghost_get_num_local();
        int n_now = ghost_get_num_ghosts();
        int n_diff = 0, first_diff = -1;
        if(local_now == gwd_local_at_snap && n_now == gwd_n_snap) {
            /* CellP comparison skipped when CellP wasn't allocated at begin()
             * (DM/sidm/CBE-only runs); the gwd_CellP_snap pointer is NULL
             * in that case and there is nothing to diff. */
            int cellp_ok = (CellP != NULL && gwd_CellP_snap != NULL);
            for(int g = 0; g < gwd_n_snap; g++) {
                int p_diff = (memcmp(&P[gwd_local_at_snap + g], &gwd_P_snap[g], sizeof(struct particle_data)) != 0);
                int c_diff = cellp_ok &&
                             (memcmp(&CellP[gwd_local_at_snap + g], &gwd_CellP_snap[g], sizeof(struct gas_cell_data)) != 0);
                if(p_diff || c_diff) { n_diff++; if(first_diff < 0) first_diff = g; }
            }
        } else {
            n_diff = -1; /* layout changed — can't compare */
        }
        if(n_diff != 0) {
            fprintf(stderr, "[ghost_write_detector] kernel '%s' modified ghost particles "
                    "but no ghost_writeback_* was called.\n"
                    "  ghost_count_at_begin=%d, local_at_begin=%d, ghost_count_now=%d, local_now=%d, "
                    "first_differing_ghost_index=%d, n_diff=%d\n"
                    "  → either add a ghost_writeback call, or confirm this kernel is read-only on j.\n",
                    gwd_kernel, gwd_n_snap, gwd_local_at_snap, n_now, local_now,
                    first_diff, n_diff);
            /* Byte-level diff for the first differing slot — narrows down
             * which struct field the kernel mutated. */
            if(first_diff >= 0) {
                const unsigned char *cur_P = (const unsigned char *) &P[gwd_local_at_snap + first_diff];
                const unsigned char *snap_P = (const unsigned char *) &gwd_P_snap[first_diff];
                size_t sz = sizeof(struct particle_data);
                size_t first_byte = (size_t)-1, last_byte = 0, diff_bytes = 0;
                for(size_t b = 0; b < sz; b++) {
                    if(cur_P[b] != snap_P[b]) {
                        if(first_byte == (size_t)-1) first_byte = b;
                        last_byte = b; diff_bytes++;
                    }
                }
                fprintf(stderr, "  P[]: diff at bytes [%zu..%zu], %zu bytes total within sizeof(particle_data)=%zu\n",
                        first_byte, last_byte, diff_bytes, sz);
                if(first_byte != (size_t)-1) {
                    fprintf(stderr, "  P[].first_byte = 0x%02x → 0x%02x (snap → now)\n",
                            snap_P[first_byte], cur_P[first_byte]);
                }
                if(CellP != NULL && gwd_CellP_snap != NULL) {
                    const unsigned char *cur_C = (const unsigned char *) &CellP[gwd_local_at_snap + first_diff];
                    const unsigned char *snap_C = (const unsigned char *) &gwd_CellP_snap[first_diff];
                    size_t sc = sizeof(struct gas_cell_data);
                    size_t first_byteC = (size_t)-1, last_byteC = 0, diff_bytesC = 0;
                    for(size_t b = 0; b < sc; b++) {
                        if(cur_C[b] != snap_C[b]) {
                            if(first_byteC == (size_t)-1) first_byteC = b;
                            last_byteC = b; diff_bytesC++;
                        }
                    }
                    fprintf(stderr, "  CellP[]: diff at bytes [%zu..%zu], %zu bytes total within sizeof(gas_cell_data)=%zu\n",
                            first_byteC, last_byteC, diff_bytesC, sc);
                }
            }
            endrun(91234);
        }
    }
    delete[] gwd_P_snap;     gwd_P_snap = NULL;
    delete[] gwd_CellP_snap; gwd_CellP_snap = NULL;
    gwd_n_snap = 0;
    gwd_active = 0;
}

#endif /* GIZMO_GPU_ARENA_DEBUG */
