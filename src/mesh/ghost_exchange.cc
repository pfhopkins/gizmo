/*! \file ghost_exchange.cc
 *  \brief Ghost particle exchange for GPU-ready neighbor finding.
 *
 *  Replaces the pseudo-particle export mechanism with an upfront "import-the-neighbors"
 *  pattern: before any neighbor loop, exchange boundary particles between MPI ranks so
 *  that all neighbors are local. Subsequent kernels iterate over local + ghost particles
 *  without secondary MPI phases.
 *
 *  Ghost particles are appended to P[] and CellP[] arrays at indices >= NumPart_before_ghost.
 *  After all neighbor operations complete, ghost_exchange_cleanup() resets NumPart/N_gas.
 *
 *  This file was written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 *
 *  KNOWN LIMITATIONS (to be optimized):
 *  - Sends full P[i]/CellP[i] structs per ghost (~2-5 KB/particle). Should use compact
 *    struct with only fields needed by the active kernel set (~200 bytes).
 *  - O(NTopleaves^2) overlap check between local and remote leaves. Should use spatial
 *    sorting or tree-based pruning for simulations with many top-level leaves.
 *  - Global MPI_Allreduce on need_leaf (NTopleaves ints). Could use point-to-point for
 *    sparse communication patterns.
 *  - Per-task routing is approximate: uses MPI_Allreduce(MPI_MAX) on need_leaf, so a leaf
 *    requested by ANY task is sent to ALL requesting tasks. Per-task leaf request lists
 *    would reduce traffic.
 */

#include <mpi.h>
#include <memory>
#include <mutex>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cmath>
#include <limits.h>
#include <stdint.h>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../declarations/lifecycle_counters.h"
#include "../core/proto.h"
#include "../declarations/gpu_error_check.h"
#include "../core/timestep_control.h"
#include "../gravity/gpu_gravity_tree.h"
#include "../system/gpu_particles_arena.h"
#include "../system/mpi_alltoallv_typed.h"
#include "mode_b_p2p_transport.h"
#include "gpu_neighbor_list.h" /* gpu_sidx_ghost_pool_cleanup */
#include "sfc_tiles.h"           /* build_sfc_supply_pool, sfc_tile_t, tile_bvh_node_t */
#include "neighbor_list.h"       /* NGB_SEARCH_ONEWAY, NGB_SEARCH_SYMMETRIC */
#include "ghost_exchange_functions.h" /* gx_pair_accept_wrap_and_test: shared accept, wraps via the canonical macros */
#include "ghost_writeback.h"     /* ghost_get_num_local (bounded fine-tree walk) */
#include "ghost_exchange_spec.h"
#include "../hydro/hydro_corridor.h"
#include "mode_b_local_walker.h"

extern int gizmo_gpu_stream_event_record_on_exec(void *ev_ptr, const Kokkos::DefaultExecutionSpace &space);
#include "source_reach_map.h"   /* demand gate: a flood seen here requests the map */
#ifdef _OPENMP
#include <omp.h>                 /* threaded sender export + receiver walk below */
#endif

/*
 * ============================================================================
 * COMPACT GHOST STRUCT FIELD REQUIREMENTS (for future optimization)
 *
 * Currently sends full P[i] + CellP[i] structs. When optimizing, the minimum
 * fields needed per kernel are:
 *
 * ALL kernels need from P: Pos[3], Mass, Type, KernelRadius, NumNgb, TimeBin
 *
 * density_evaluate additionally needs:
 *   P: Vel[3]
 *   CellP: VelPred[3], InternalEnergyPred, Density
 *   + #ifdef MAGNETIC: CellP.BPred[3]
 *   + #ifdef COSMIC_RAY_FLUID: CellP.CosmicRayEnergyPred[N_CR_PARTICLE_BINS]
 *   + #ifdef RADTRANSFER: CellP.Rad_E_gamma[N_RT_FREQ_BINS], Rad_E_gamma_Pred
 *
 * hydro_gradient_calc additionally needs:
 *   All of density fields, plus:
 *   CellP: Pressure, MaxSignalVel
 *
 * hydro_force_evaluate additionally needs:
 *   All of gradient fields, plus:
 *   CellP: DtInternalEnergy, HydroAccel[3], SoundSpeed, Gradients
 *   P: GravAccel[3]
 *   + #ifdef DIVBCLEANING_DEDNER: CellP.PhiPred
 *   + all MHD/RT/CR evolved quantities
 * ============================================================================
 */

/* saved state for cleanup */
static int NumPart_before_ghost = -1;
static int N_gas_before_ghost = -1;
static int NumGhostParticles = 0;
struct GxCorridorDiag {
    long long calls = 0, recv_gpu_ok = 0, recv_gpu_dec_small = 0;
    long long recv_gpu_dec_undrift = 0, recv_gpu_dec_other = 0;
    long long gpu_sender_ok = 0, gpu_sender_declined = 0, gpu_sender_fb_q = 0, vol_aborts = 0;
    long long sender_declines[GX_SENDER_DECLINE_COUNT] = {};
    long long fb3_indexed_rows = 0;
    long long fb3_reasons[4] = {};
    long long hybrid_direct_ok = 0;
    long long preflight_accepted = 0, preflight_declined = 0;
    long long preflight_receive_only = 0, preflight_discarded_build = 0, preflight_reused_declined = 0;
    long long preflight_live_pool = 0, preflight_no_backing = 0, preflight_query_shape = 0, preflight_query_build = 0;
    long long sender_captured_envelopes = 0, sender_capture_overflows = 0;
    long long gpu_sender_flat_ok = 0;
    long long fullrec_win_ok = 0, fullrec_rounds = 0, lazy_prov_skips = 0;
    double forward_s = 0, reverse_s = 0;
    long long sender_retry = 0, sender_retry_reach = 0;
    double sender_walk = 0, env_mpi = 0, recv_gpu = 0, recv_host_walk = 0;
    double accept_rows = 0, payload_mpi = 0;
    double query_build = 0, supply_cache = 0, walk_pro = 0, env_prep = 0;
    double post_disc = 0, post_pay = 0;
    long long refresh_device_send = 0, refresh_device_recv = 0;
    long long refresh_host_send = 0, refresh_host_recv = 0;
    long long refresh_payload_copy = 0;
    /* OTH-06 D3: import payload on the fixed GPU-direct windows, home_idx piggyback, reverse windows,
       device undrift, and the per-caller split (0 corridor "hydro_*", 1 explicit-query runner/feedback,
       2 legacy ActiveParticleList scan). */
    long long win_ok = 0, win_rounds = 0, win_host_rounds = 0, win_bytes = 0, win_xpmem_bytes = 0, home_piggy = 0;
    long long rev_win_ok = 0, rev_inline_ok = 0, rev_win_rounds = 0, rev_fallback = 0, rev_win_bytes = 0;
    long long recv_gpu_undrift_dev = 0;
    long long env_agreed_ok = 0, env_pin_recv_ok = 0;
    long long caller_calls[3] = {0, 0, 0}, caller_bytes[3] = {0, 0, 0};
    double caller_s[3] = {0, 0, 0};
};
static GxCorridorDiag g_gx_corridor_diag;

/* Request-driven corridor transaction scratch.  These buffers are rank-local and
 * are reused only after the preceding transaction has completed.  Keeping their
 * capacity is important on large ranks: the old call-local malloc/calloc pattern
 * repeatedly faulted and returned the same MPI-sized pages.  The cap is trimmed
 * as a whole, so an unusual burst cannot permanently retain an unbounded arena. */
struct GxCorridorScratch {
    std::vector<int> sc, sd, rc, rd, envelope_peer;
    struct EnvelopeBuffer {
        std::unique_ptr<gx_export_envelope_t[]> data;
        size_t capacity = 0;
        gx_export_envelope_t *reserve(size_t n) {
            if(n > capacity) {
                data.reset(new gx_export_envelope_t[n]);
                capacity = n;
            }
            return data.get();
        }
    };
    EnvelopeBuffer sendbuf, recvbuf;
    std::vector<int> rd_sc, rd_rc, rd_sd, rd_rd;
    std::vector<int> env_hdr_s, env_hdr_r;   /* {count, admission/window bound} per peer */
    size_t bytes() const {
        size_t n = (sc.capacity()+sd.capacity()+rc.capacity()+rd.capacity()+envelope_peer.capacity()
                    +rd_sc.capacity()+rd_rc.capacity()+rd_sd.capacity()+rd_rd.capacity()) * sizeof(int);
        n += (sendbuf.capacity+recvbuf.capacity) * sizeof(gx_export_envelope_t);
        return n;
    }
    void trim_if_large() {
        if(bytes() <= 128ULL * 1024ULL * 1024ULL) return;
        std::vector<int>().swap(sc); std::vector<int>().swap(sd);
        std::vector<int>().swap(rc); std::vector<int>().swap(rd);
        std::vector<int>().swap(envelope_peer);
        sendbuf = {}; recvbuf = {};
    }
};
static GxCorridorScratch g_gx_corridor_scratch;

static void gx_corridor_diag_report()
{
    const GxCorridorDiag &d = g_gx_corridor_diag;
    if(d.calls % 100 != 0) {return;}
    const double local_times[4] = {d.sender_walk, d.env_prep, d.recv_gpu, d.post_pay};
    const long long local_counts[5] = {d.gpu_sender_ok, d.gpu_sender_declined, d.gpu_sender_fb_q, d.vol_aborts, d.gpu_sender_flat_ok};
    const long long local_wire[5] = {d.refresh_device_send, d.refresh_device_recv,
        d.refresh_host_send, d.refresh_host_recv, d.refresh_payload_copy};
    long long sum_wire[5], max_wire[5];
    const long long local_sender[] = {d.sender_declines[GX_SENDER_SETUP], d.sender_declines[GX_SENDER_TREE_VIEW],
        d.sender_declines[GX_SENDER_TREE_TIME], d.sender_declines[GX_SENDER_REACH],
        d.sender_declines[GX_SENDER_REACH_UPLOAD], d.sender_declines[GX_SENDER_FLAT],
        d.sender_retry, d.sender_retry_reach,
        d.sender_captured_envelopes, d.sender_capture_overflows,
        d.fb3_reasons[0], d.fb3_reasons[1], d.fb3_reasons[2], d.fb3_reasons[3],
        d.hybrid_direct_ok, d.preflight_receive_only, d.preflight_discarded_build, d.preflight_reused_declined,
        d.preflight_live_pool, d.preflight_no_backing, d.preflight_query_shape, d.preflight_query_build};
    long long global_sender[sizeof(local_sender) / sizeof(local_sender[0])] = {};
    double sum_times[4], max_times[4];
    long long max_counts[5];
    MPI_Reduce(local_times, sum_times, 4, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_times, max_times, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_counts, max_counts, 5, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_sender, global_sender, (int)(sizeof(local_sender) / sizeof(local_sender[0])),
               MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
#ifdef OTH_P0_SCOREBOARD
    MPI_Reduce(local_wire, sum_wire, 5, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_wire, max_wire, 5, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
#else
    (void)local_wire; (void)sum_wire; (void)max_wire;
#endif
    if(ThisTask != 0) {return;}
#ifdef OTH_P0_SCOREBOARD
    printf("..gi_corridor_refresh_bytes (cumulative rank mean/max): device_send=%.1f/%lld device_recv=%.1f/%lld "
           "host_send=%.1f/%lld host_recv=%.1f/%lld payload_copy=%.1f/%lld\n",
           (double)sum_wire[0] / NTask, max_wire[0], (double)sum_wire[1] / NTask, max_wire[1],
           (double)sum_wire[2] / NTask, max_wire[2], (double)sum_wire[3] / NTask, max_wire[3],
           (double)sum_wire[4] / NTask, max_wire[4]);
#endif
    printf("..gi_corridor split (rank0, cum s, calls=%lld): sender_walk=%.6f env_mpi=%.6f recv_gpu=%.6f recv_host_walk=%.6f accept_rows=%.6f payload_mpi=%.6f recv_gpu_ok=%lld recv_gpu_dec_small=%lld recv_gpu_dec_undrift=%lld recv_gpu_dec_other=%lld\n",
           g_gx_corridor_diag.calls,
           g_gx_corridor_diag.sender_walk, g_gx_corridor_diag.env_mpi,
           g_gx_corridor_diag.recv_gpu, g_gx_corridor_diag.recv_host_walk,
           g_gx_corridor_diag.accept_rows, g_gx_corridor_diag.payload_mpi,
           g_gx_corridor_diag.recv_gpu_ok, g_gx_corridor_diag.recv_gpu_dec_small,
           g_gx_corridor_diag.recv_gpu_dec_undrift, g_gx_corridor_diag.recv_gpu_dec_other);
    printf("..gi_corridor_extra (rank0, cum s, calls=%lld): query=%.2f supply=%.2f walk_pro=%.2f env_prep=%.2f post_disc=%.2f post_pay=%.2f\n",
           g_gx_corridor_diag.calls, g_gx_corridor_diag.query_build, g_gx_corridor_diag.supply_cache,
           g_gx_corridor_diag.walk_pro, g_gx_corridor_diag.env_prep, g_gx_corridor_diag.post_disc,
           g_gx_corridor_diag.post_pay);
    long long rch_ok = 0, rch_sfb = 0, rch_ovf = 0, rch_2p = 0;
    gx_device_receiver_chain_stats(&rch_ok, &rch_sfb, &rch_ovf, &rch_2p);
    printf("..gi_corridor_d3 (rank0 cum): win_ok=%lld win_rounds=%lld win_host_rounds=%lld win_GB=%.3f xpmem_GB=%.3f home_piggy=%lld "
           "rev_win_ok=%lld rev_inline_ok=%lld rev_win_rounds=%lld rev_fallback=%lld rev_win_GB=%.3f recv_gpu_undrift_dev=%lld "
           "recv_ch[ok/sfb/ovf/nochain]=%lld/%lld/%lld/%lld "
           "caller[corridor/explicit/legacy] calls=%lld/%lld/%lld s=%.3f/%.3f/%.3f payload_GB=%.3f/%.3f/%.3f\n",
           d.win_ok, d.win_rounds, d.win_host_rounds, (double)d.win_bytes * 1e-9, (double)d.win_xpmem_bytes * 1e-9, d.home_piggy,
           d.rev_win_ok, d.rev_inline_ok, d.rev_win_rounds, d.rev_fallback, (double)d.rev_win_bytes * 1e-9, d.recv_gpu_undrift_dev,
           rch_ok, rch_sfb, rch_ovf, rch_2p,
           d.caller_calls[0], d.caller_calls[1], d.caller_calls[2], d.caller_s[0], d.caller_s[1], d.caller_s[2],
           (double)d.caller_bytes[0] * 1e-9, (double)d.caller_bytes[1] * 1e-9, (double)d.caller_bytes[2] * 1e-9);
    printf("..gi_corridor_win (rank0 cum): fullrec_win_ok=%lld fullrec_rounds=%lld lazy_prov_skips=%lld "
           "forward_s=%.6f reverse_payload_s=%.6f env_agreed=%lld env_pin_recv=%lld\n",
           d.fullrec_win_ok, d.fullrec_rounds, d.lazy_prov_skips, d.forward_s, d.reverse_s,
           d.env_agreed_ok, d.env_pin_recv_ok);
    printf("..gi_corridor_skew (cum s rank0/mean/max, counts rank0/max, calls=%lld): "
           "sender_walk=%.6f/%.6f/%.6f env_prep=%.6f/%.6f/%.6f recv_gpu=%.6f/%.6f/%.6f post_pay=%.6f/%.6f/%.6f "
           "gpu_sender_ok=%lld/%lld gpu_sender_declined=%lld/%lld gpu_sender_fb_q=%lld/%lld vol_aborts=%lld/%lld gpu_sender_flat_ok=%lld/%lld\n",
           d.calls, local_times[0], sum_times[0] / NTask, max_times[0],
           local_times[1], sum_times[1] / NTask, max_times[1],
           local_times[2], sum_times[2] / NTask, max_times[2],
           local_times[3], sum_times[3] / NTask, max_times[3],
           local_counts[0], max_counts[0], local_counts[1], max_counts[1],
           local_counts[2], max_counts[2], local_counts[3], max_counts[3], local_counts[4], max_counts[4]);
    printf("..gi_corridor_sender (cumulative, rank sum except fb3_indexed_rows rank0): setup=%lld tree_view=%lld tree_time=%lld "
           "reach=%lld reach_upload=%lld flat=%lld retry_rows=%lld retry_reach_rows=%lld fb3_indexed_rows=%lld "
           "fb3_r[noslot/badspan/norev/lin]=%lld/%lld/%lld/%lld hybrid_direct_ok=%lld "
           "captured_envelopes=%lld capture_overflows=%lld\n",
           global_sender[0], global_sender[1], global_sender[2], global_sender[3],
           global_sender[4], global_sender[5], global_sender[6], global_sender[7], d.fb3_indexed_rows,
           global_sender[10], global_sender[11], global_sender[12], global_sender[13], global_sender[14],
           global_sender[8], global_sender[9]);
    printf("..gi_corridor_preflight (cum): accepted=%lld declined=%lld receive_only_rank_steps=%lld "
           "discarded_query_builds=%lld reused_after_decline=%lld "
           "declined_rank_steps[pool/backing/shape/build]=%lld/%lld/%lld/%lld\n",
           d.preflight_accepted, d.preflight_declined, global_sender[15], global_sender[16], global_sender[17],
           global_sender[18], global_sender[19], global_sender[20], global_sender[21]);
    fflush(stdout);
}
/* The largest ghost import this rank has completed, over the epoch running now and the one before
 * it.  The capacity a rank needs is set by its worst import, not its most recent one, and ghost
 * demand is strongly uneven between ranks, so this is kept per rank and is the measured term the
 * epoch sizing asks for.  Two epochs rather than one because a single quiet epoch would otherwise
 * be enough to justify releasing storage that the next one immediately asks for again, and paying
 * two migrations to save memory for one epoch is a poor trade.  Neither value is carried across a
 * restart: a restored capacity is already whatever the run had grown to, and the sizing refuses to
 * lower it until it has observed an import. */
static int GhostEpochHighWater = 0;
static int GhostPreviousEpochHighWater = 0;

/* Ghost provenance map: for each ghost particle, the home MPI rank and index.
   Used by ghost_writeback to reverse-communicate j-particle modifications.
   Allocated with malloc (not mymalloc) to avoid stack ordering issues. */
static std::mutex g_home_materialize_mutex;
static int *ghost_home_rank_map = NULL;     /* [NumGhostParticles] home MPI rank */
static int *ghost_home_index_map = NULL;    /* [NumGhostParticles] home P[]/CellP[] index */
static int *ghost_wb_recv_count = NULL;     /* [NTask] ghosts received from each rank */
static int *ghost_wb_recv_disp = NULL;      /* [NTask] displacement by source rank */
static int *ghost_wb_send_count = NULL;     /* [NTask] ghosts we sent to each rank */
static int *ghost_wb_send_disp = NULL;      /* [NTask] displacement for what each rank got from us */

/* Send-side provenance for ghost_refresh_values(): the ordered list of LOCAL
   indices this rank exported at the last import (grouped by ghost_wb_send_*),
   so a value-only refresh can re-pack current owner P/CellP without re-running
   discovery. Preserved unconditionally at import (ownership taken from the
   per-import send_home_idx buffer), freed in ghost_exchange_cleanup(). The actual
   refresh guard is (non-NULL ghost_send_home_idx) + (send/recv totals match the
   live pool): a non-NULL pointer implies "an import happened and no cleanup since"
   (cleanup NULLs it). The monotonic epoch below counts completed imports; it has
   two consumers: (a) the refresh diagnostic harness asserts a value-refresh does
   NO reimport (epoch unchanged) while a full cleanup+reimport bumps it; (b) the
   hydro corridor records the epoch its published CSR was built from and permits
   the value-refresh fast path ONLY on an epoch match — a live pool from some
   OTHER import could pass the count checks by coincidence while the CSR still
   indexes the old slot layout. */
typedef struct {
    int *ht;
    uint32_t ht_mask;
    int *sorted;
    int n_sorted;
    int built;
    int failed;
} ghost_send_set_t;

static constexpr int GHOST_SEND_HT_MAX_PROBE = 64;
static constexpr size_t GHOST_SEND_SET_MAX_BYTES = 32ULL * 1024ULL * 1024ULL;

static void ghost_send_set_free(ghost_send_set_t *s)
{
    if(s->ht)     { free(s->ht);     s->ht = NULL; }
    if(s->sorted) { free(s->sorted); s->sorted = NULL; }
    s->ht_mask = 0u;
    s->n_sorted = 0;
    s->built = 0;
    s->failed = 0;
}

static void ghost_send_set_build(ghost_send_set_t *s, const int *send_idx, int n_send)
{
    ghost_send_set_free(s);
    s->built = 1;
    if(!send_idx || n_send <= 0) {return;}
    size_t ht_sz = 16;
    int ht_fits = 1;
    while(ht_sz < (size_t) n_send * 2ULL) {
        if(ht_sz > (GHOST_SEND_SET_MAX_BYTES / sizeof(int)) / 2ULL) {
            ht_fits = 0;
            break;
        }
        ht_sz <<= 1;
    }
    if(ht_fits && ht_sz * sizeof(int) <= GHOST_SEND_SET_MAX_BYTES) {
        int *ht = (int *) malloc(ht_sz * sizeof(int));
        if(ht) {
            for(size_t k = 0; k < ht_sz; k++) {ht[k] = -1;}
            const uint32_t mask = (uint32_t) (ht_sz - 1);
            int probe_exceeded = 0;
            for(int q = 0; q < n_send; q++) {
                const int v = send_idx[q];
                if(v < 0) {continue;}
                uint32_t h = gizmo_hash_slot_u32(v) & mask;
                int probes = 0;
                while(ht[h] != -1) {
                    if(ht[h] == v) {break;}
                    if(++probes >= GHOST_SEND_HT_MAX_PROBE) {probe_exceeded = 1; break;}
                    h = (h + 1u) & mask;
                }
                if(probe_exceeded) {break;}
                ht[h] = v;
            }
            if(!probe_exceeded) {
                s->ht = ht;
                s->ht_mask = mask;
                return;
            }
            free(ht);
        }
    }
    /* Hash exceeded cap, failed allocation, or exceeded probe limit: fall back to
     * an independently capped sorted unique array (handles up to GHOST_SEND_SET_MAX_BYTES / 4 entries). */
    if((size_t) n_send * sizeof(int) > GHOST_SEND_SET_MAX_BYTES) {
        s->failed = 1;
        return;
    }
    int *sorted = (int *) malloc((size_t) n_send * sizeof(int));
    if(!sorted) {
        s->failed = 1;
        return;
    }
    int n_u = 0;
    for(int q = 0; q < n_send; q++) {
        if(send_idx[q] >= 0) {sorted[n_u++] = send_idx[q];}
    }
    std::sort(sorted, sorted + n_u);
    n_u = (int) (std::unique(sorted, sorted + n_u) - sorted);
    s->sorted = sorted;
    s->n_sorted = n_u;
}

static int *g_ghost_send_home_dev = nullptr;
static int *ghost_send_home_idx = NULL;     /* [ghost_send_home_count] exported local indices, send order */
static int  ghost_send_home_count = 0;      /* == total_send at last import */
static ghost_send_set_t ghost_send_home_set = {NULL, 0u, NULL, 0, 0, 0}; /* lazy O(n_exported) membership set for compact HBM transport */
static unsigned long long g_ghost_provenance_epoch = 0; /* import counter (see above) */
static bool g_ghost_forward_stop_poll_deferred = false;
static void ghost_active_peers_clear(void);
static void ghost_active_peers_rebuild_from_counts(void);

/* Persistent supply-pool cache for the request-driven ghost exchange.  Within
 * a step the local pool [0..NumPart_local) is stable across the several
 * ghost_exchange calls a step makes, so deriving membership once and reusing it
 * saves N-1 scans of P[] per step.
 *
 * Membership only: which particles are eligible supply, and the reverse map
 * from a particle to its pool slot.  Nothing position-dependent is cached --
 * the routed producer reads live positions -- so the entry stays valid as the
 * particles move, and is keyed on the supply-identity epoch that every event
 * changing pool membership already bumps.  NumPart and the eligible type mask
 * are checked at use time as a defensive cross-check.
 *
 * Allocated with plain malloc/free: the entry outlives the function frame, which
 * would violate the mymalloc stack's LIFO ordering. */

/* Membership/order epoch for the supply pool.  Rank-local and compared only for
 * equality: it answers "is the pool I cached still the same set, in the same
 * order?", nothing more.  Bumped ONLY where particles are created, eliminated,
 * or moved between slots (rearrange_particle_sequence); NEVER by drift, h, or a
 * radius policy, none of which can change membership.  64-bit so wraparound is
 * not a case anyone has to reason about. */
static long long g_supply_identity_epoch = 0;

extern "C" void ghost_exchange_supply_identity_changed(const char *reason)
{
    if(reason && strcmp(reason, "rearrange_particle_sequence") == 0) {particle_arena::layout_changed(reason);}
    ghost_s2_invalidate(reason);
    g_supply_identity_epoch++;
}

/* Gas cells leaving the gas set without leaving their slots (a sink swallowing them zeroes
 * their mass; they are compacted away later).  Rank-local, bumped by the rank that knows. */
static long long g_gas_eligibility_epoch = 0;
extern "C" void ghost_exchange_gas_eligibility_changed(const char *reason)
{
    (void)reason;
    g_gas_eligibility_epoch++;
}
extern "C" void ghost_exchange_topology_stamp(long long *identity_epoch, long long *eligibility_epoch)
{
    *identity_epoch = g_supply_identity_epoch;
    *eligibility_epoch = g_gas_eligibility_epoch;
}

struct ghost_local_tree_cache_t {
    int valid;
    int NumPart_when_built;
    /* Identity generation this entry's pool/j_to_pool were built against. */
    long long identity_epoch_when_built;
    unsigned int eligible_type_mask_when_built;
    int num_pool;
    int *pool;                     /* [num_pool] malloc */
    int *j_to_pool;                /* [NumPart_when_built] malloc, j -> pool_pos or -1 */
    unsigned char *mark;           /* [num_pool] calloc, the send set's per-peer dedup marker;
                                      all zero between calls */
    uint64_t build_seq;            /* monotonically increasing sequence for device j_to_pool caching */
};
/* Membership only: type mask + positive mass, so an entry stays valid as the
 * particles move.  The routed producer reads live positions for everything
 * position-dependent, which is why no geometry is cached beside this. */
static struct ghost_local_tree_cache_t g_glt_cache = {
    .valid = 0,
    .NumPart_when_built = -1,
    .identity_epoch_when_built = -1,
    .eligible_type_mask_when_built = GHOST_TYPE_ALL,
    .num_pool = 0,
    .pool = NULL,
    .j_to_pool = NULL,
    .mark = NULL,
    .build_seq = 0,
};
static uint64_t g_glt_cache_seq_counter = 0;

/* gx_policy_scaled_h — SSOT supply-side reach inside ghost_exchange.cc.
 *
 * The j-side reach this call searches with, for one particle, under the spec's
 * radius policy and scale.  Used by the routed producer on both sides of the
 * exchange, so sender and receiver agree on how far a supply particle reaches.
 *
 * Compile-flag gating on AGS_KernelRadius lives in nlr_radius_policy.h's
 * wrapper; never replicate the `#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE`
 * here. */
static inline double gx_policy_scaled_h(int j,
                                        const HostWalkShadowParticle *leaf,
                                        mode_b_radius_policy_t radius_policy,
                                        double j_radius_scale,
                                        double safety_factor)
{
    return (leaf ? host_walk_shadow_symmetric_radius(*leaf, radius_policy)
                 : nlr_particle_symmetric_radius(P[j], radius_policy)) * j_radius_scale * safety_factor;
}

/* Diagnostic counters. */
static long g_glt_cache_hits = 0;
static long g_glt_cache_misses = 0;

static void glt_cache_free(void)
{
    if(g_glt_cache.pool)      { free(g_glt_cache.pool);      g_glt_cache.pool = NULL; }
    if(g_glt_cache.j_to_pool) { free(g_glt_cache.j_to_pool); g_glt_cache.j_to_pool = NULL; }
    if(g_glt_cache.mark)      { free(g_glt_cache.mark);      g_glt_cache.mark = NULL; }
    g_glt_cache.valid = 0;
    g_glt_cache.NumPart_when_built = -1;
    g_glt_cache.identity_epoch_when_built = -1;
    g_glt_cache.eligible_type_mask_when_built = GHOST_TYPE_ALL;
    g_glt_cache.num_pool = 0;
    g_glt_cache.build_seq = 0;
}

/* The send set: which local pool slots this rank sends to which peer.
 *
 * The receiver walks hand it the slots they accept, peer by peer in ascending
 * order, a peer possibly over several calls.  It keeps each (peer, slot) once,
 * and when a peer is finished sorts that peer's slots, so the set reads out in
 * send order -- destination rank ascending, then pool index ascending -- with
 * no pass over the pool.  Work and memory are proportional to what is sent, not
 * to NTask x num_pool, which on a step sending a handful of particles is the
 * difference between reading a few slots and reading hundreds of millions.
 *
 * Duplicates are caught by a marker over the pool that is set for the peer being
 * filled and cleared again when that peer is finished, so it only ever holds one
 * peer's slots and is all zero between calls.  It is kept with the pool cache and
 * never cleared wholesale: clearing it per call would touch the whole pool on
 * every call, however little is sent.
 *
 * Emission never communicates, so ranks may emit in different numbers of calls
 * and from different receiver backends.  A failure is rank-local until the caller
 * agrees it across ranks. */
struct ghost_send_set {
    int  *slots;              /* unique matches, each peer's run contiguous */
    long  capacity, used;
    long *start;              /* [NTask] where peer t's run begins in slots */
    int  *count;              /* [NTask] how many slots peer t is sent */
    int   ntask_allocated;
    unsigned char *mark;      /* [num_pool] owned by the pool cache */
    int   num_pool;
    long  marks_outstanding;  /* marks set and not yet cleared; zero between calls */
    int   peer;               /* peer being filled, -1 when none is */
    int   last_peer;          /* highest peer begun this call, -1 before the first */
    int   failed;
    const int *j_to_pool;     /* [npart_bound] local particle -> pool slot, negative when not in the pool */
    int   npart_bound;
};
static std::unordered_set<int> g_sparse_peer_slots;
static void gx_clear_sparse_peer()
{
    if(g_sparse_peer_slots.bucket_count() > 4096) {std::unordered_set<int>().swap(g_sparse_peer_slots);}
    else {g_sparse_peer_slots.clear();}
}
static struct ghost_send_set g_send_set = {NULL, 0, 0, NULL, NULL, 0, NULL, 0, 0, -1, -1, 0, NULL, 0};

bool gx_send_set_can_decline(const struct ghost_send_set *send_set)
{
    return send_set->used == 0 && send_set->peer < 0;
}

/* Sort the finished peer's run into pool order and clear its marks.
 * When a peer exports a dense fraction of the supply pool (>= 1/16 of num_pool)
 * and host threading is worthwhile, scan the live marker in parallel via
 * GizmoOrderedSelection to materialize the exact same ascending pool-index run
 * in O(num_pool / nthreads) without a serial O(n log n) sort, then clear the
 * marker in parallel. Sparse and tiny-N peers stay strictly O(n log n) + O(n)
 * so we never touch the full marker array on small steps. */
static void gx_send_set_finish_peer(struct ghost_send_set *s)
{
    if(s->peer < 0) {return;}
    int *run = s->slots + s->start[s->peer];
    const int n = s->count[s->peer];
    if(n <= 0) {
        s->peer = -1;
        return;
    }
    if(!s->mark) {
        std::sort(run, run + n);
        gx_clear_sparse_peer();
        s->peer = -1;
        return;
    }
    int used_dense_scan = 0;
    if(s->num_pool > 0 && n >= s->num_pool / 16 &&
       gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)s->num_pool)) {
        try {
            const unsigned char *mark = s->mark;
            auto is_marked = [mark](long p) { return mark[p] != 0; };
            GizmoOrderedSelection sel;
            const long n_marked = sel.count((long)s->num_pool, HOST_THREAD_BOOKKEEPING, is_marked);
            if(n_marked == (long)n) {
                sel.fill(is_marked, [run](long p, long out) {
                    run[out] = (int)p;
                    return false;
                });
                unsigned char *mark_mut = s->mark;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for(int p = 0; p < s->num_pool; p++) {mark_mut[p] = 0;}
                used_dense_scan = 1;
            }
        } catch(const std::bad_alloc &) {
            used_dense_scan = 0;
        }
    }
    if(!used_dense_scan) {
        std::sort(run, run + n);
        unsigned char *mark_mut = s->mark;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)n))
#endif
        for(int k = 0; k < n; k++) {mark_mut[run[k]] = 0;}
    }
    s->marks_outstanding -= n;
    s->peer = -1;
}

/* Clear whatever marks the unfinished peer holds and drop the output.  Finished
 * peers have cleared their own marks already, so this restores the all-zero
 * marker whenever it is called. */
static void gx_send_set_abandon(struct ghost_send_set *s)
{
    if(s->peer >= 0) {
        if(s->mark) {
            for(long k = s->start[s->peer]; k < s->used; k++) {s->mark[s->slots[k]] = 0;}
            s->marks_outstanding -= s->count[s->peer];
        } else {
            gx_clear_sparse_peer();
        }
        s->peer = -1;
    }
    free(s->slots);
    s->slots = NULL;
    s->capacity = s->used = 0;
    s->failed = 1;
}

/* Returns 0, or nonzero with the set failed and nothing to abandon but its output. */
static int gx_send_set_begin(struct ghost_send_set *s, unsigned char *mark, int num_pool,
                             const int *j_to_pool, int npart_bound)
{
    s->failed = 1;
    s->peer = -1;
    s->last_peer = -1;
    s->used = 0;
    if(s->marks_outstanding != 0 || s->slots != NULL) {
        printf("ERROR: ghost send set on task %d was not left clean by the previous call: %ld marks "
               "still set, output buffer %s\n", ThisTask, s->marks_outstanding,
               s->slots ? "never taken or dropped" : "released");
        fflush(stdout);
        gizmo_request_controlled_stop(7735, "ghost_exchange: send set not clear at the start of a call",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    if(s->ntask_allocated < NTask) {
        free(s->start); free(s->count);
        s->start = (long *) malloc((size_t)NTask * sizeof(long));
        s->count = (int *)  malloc((size_t)NTask * sizeof(int));
        if(!s->start || !s->count) {
            free(s->start); free(s->count);
            s->start = NULL; s->count = NULL; s->ntask_allocated = 0;
            return 1;
        }
        s->ntask_allocated = NTask;
    }
    for(int t = 0; t < NTask; t++) {s->start[t] = 0; s->count[t] = 0;}
    s->capacity = 256;
    s->slots = (int *) malloc((size_t)s->capacity * sizeof(int));
    if(!s->slots) {s->capacity = 0; return 1;}
    s->mark = mark;
    s->num_pool = num_pool;
    s->j_to_pool = j_to_pool;
    s->npart_bound = npart_bound;
    s->failed = 0;
    return 0;
}

static int gx_send_set_grow(struct ghost_send_set *s)
{
    if(s->capacity > LONG_MAX / 2) {return 1;}
    const long new_capacity = 2 * s->capacity;
    if((unsigned long)new_capacity > (unsigned long)(SIZE_MAX / sizeof(int))) {return 1;}
    int *grown = (int *) realloc(s->slots, (size_t)new_capacity * sizeof(int));
    if(!grown) {return 1;}
    s->slots = grown;
    s->capacity = new_capacity;
    return 0;
}

int gx_send_set_emit(struct ghost_send_set *s, int peer, const int *slots, int n)
{
    if(s->failed) {return 1;}
    /* A peer out of range, arriving out of order or a second time, or a slot
     * outside the pool, can only come from a broken receiver: its slots would be
     * sent out of order or split, or written outside the marker, which outlives
     * the call.  Stop rather than build on it. */
    int bad = (peer < 0 || peer >= NTask || n < 0 || (peer != s->peer && peer <= s->last_peer));
    for(int k = 0; k < n && !bad; k++) {bad = ((unsigned)slots[k] >= (unsigned)s->num_pool);}
    if(bad) {
        printf("ERROR: ghost send set on task %d was handed %d slots for peer %d after peer %d (pool %d); "
               "peers must arrive in ascending order, each in one run, with slots inside the pool\n",
               ThisTask, n, peer, s->last_peer, s->num_pool);
        fflush(stdout);
        gizmo_request_controlled_stop(7734, "ghost_exchange: send set handed an invalid emission",
                                      __FILE__, __LINE__, __FUNCTION__);
        s->failed = 1;
        return 1;
    }
    if(peer != s->peer) {
        gx_send_set_finish_peer(s);
        s->peer = peer;
        s->last_peer = peer;
        s->start[peer] = s->used;
    }
    for(int k = 0; k < n; k++) {
        const int p = slots[k];
        if(s->mark) {
            if(s->mark[p]) {continue;}
        } else {
            try {
                if(!g_sparse_peer_slots.insert(p).second) {continue;}
            } catch(const std::bad_alloc &) {
                s->failed = 1;
                return 1;
            }
        }
        if(s->used == s->capacity && gx_send_set_grow(s) != 0) {s->failed = 1; return 1;}
        if(s->mark) {
            s->mark[p] = 1;
            s->marks_outstanding++;
        }
        s->slots[s->used++] = p;
        s->count[peer]++;
    }
    return 0;
}


/*!
 * \brief Main ghost exchange routine. Call before neighbor operations.
 *
 * For each remote top-level leaf whose bounding region overlaps any local
 * particle's search sphere, imports all particles from that leaf.
 * Ghost particles are appended to P[]/CellP[] starting at NumPart.
 *
 * After all neighbor operations, call ghost_exchange_cleanup() to remove ghosts.
 *
 * safety_factor: multiplier on search_radius for the overlap criterion.
 *   1.0 = normal (previous-step hmax is accurate).
 *   >1.0 = inflate search radius to account for h-growth during density iteration
 *          (e.g. 2.0 on first timestep when densities are just guesses).
 */
static inline int ghost_type_passes(int ptype, unsigned int mask)
{
    return (ptype >= 0 && ptype < 6 && (mask & (1u << (unsigned)ptype)) != 0u) ? 1 : 0;
}

/* Forward decls. */
/* Result of a single-backend ghost-exchange discovery attempt. The dispatcher
 * (ghost_exchange_impl) owns admission policy: a tile attempt that cannot fit
 * particle slots, or whose counts overflow the int MPI transport representation,
 * returns WITHOUT materialising ghosts (clean rollback), and the dispatcher
 * falls back to exact request-driven discovery. */
enum ghost_exchange_result {
    GHOST_EXCHANGE_COMPLETED = 0,
    GHOST_EXCHANGE_PARTICLE_CAPACITY_EXCEEDED,
    GHOST_EXCHANGE_COUNT_RANGE_EXCEEDED
};

struct GxPreparedCompactQueries {
    const gx_query_t *device_queries = nullptr;
    int count = 0;
    double build_seconds = 0;
    long long global_count = -1;
};

static ghost_exchange_result ghost_exchange_request_driven_impl(const struct ghost_exchange_spec_t *spec,
                                                                const struct ghost_compact_record *import_rec = NULL,
                                                                bool all_gas = false,
                                                                const GxPreparedCompactQueries *prepared = nullptr,
                                                                bool defer_forward_stop_poll = false);

/* Every spec uses the walk-export routed producer (sender fine-tree export +
 * bounded receiver walk).  Kept as a named predicate because the two search
 * modes reach that conclusion for different reasons, recorded here.
 *
 * ONEWAY: its reach is the query's own radius, which the sender knows exactly,
 * so routing needs nothing from the supply side.  The traversal AND export
 * opener are both R_open = h_q (mode_b_local_walker.cc, the R_open branch and
 * the topleaf export re-test), and the accept ignores h_j entirely
 * (ghost_exchange_functions.h gx_pair_accept_wrap_and_test, ONEWAY branch).
 * Query h already carries the spec safety factor, so a widened query cannot
 * outgrow the opener.  KEEP THOSE THREE IN STEP: if ONEWAY accept ever gains an
 * h_j term, or the opener stops using h_q, this must be re-derived.
 *
 * SYMMETRIC: the supply-side reach is bounded by the per-type node band the
 * sender opener walks against.  The band is seeded from the conservative union
 * of every radius source a leaf policy can select
 * (force_hmax_per_type_particle_radius, MODE_B_RADIUS_ALL_SOURCES), so it
 * dominates any radius_policy a spec can declare -- which is why this is a
 * property of the BAND, not of the loop.  A new radius-policy bit therefore
 * extends that union; it never needs a per-loop claim here.  A safety factor
 * above 1 (TURB_DIFF_DYNAMIC) is not a disqualifier either: both walks scale
 * the j-side reach they search with by the spec's safety factor, so their reach
 * equals the accept's at any safety.
 * Rank-uniform -- search_mode is a spec constant, identical on every rank, so
 * this never splits ranks across a collective. */
[[maybe_unused]] static inline int gx_walk_export_eligible(const struct ghost_exchange_spec_t *spec)
{
    return spec != NULL;
}

static void ghost_exchange_impl(const struct ghost_exchange_spec_t *spec,
                                const struct ghost_compact_record *import_rec = NULL, bool all_gas = false,
                                const GxPreparedCompactQueries *prepared = nullptr,
                                bool defer_forward_stop_poll = false)
{
    /* Tiny-N corridor counter: increments on API entry, before any
     * dispatch. Mode B paths in run_neighbor_loop must NOT enter this
     * function. Counts even single-rank early-out cases by design. See
     * declarations/lifecycle_counters.h. */
    g_ghost_import_counter++;
    /* Any intervening ghost import may overwrite the ghost tail slots P[NumPart..];
     * fail-closed mark any parked pool's tail slots as clobbered. */
    ghost_pool_note_parked_mutation(1, 0);

    /* Every request is answered by request-driven discovery, whatever its search
     * mode: ONEWAY opens on the query's own radius, SYMMETRIC on the per-type
     * node band that bounds any radius policy.  Neither is a property of a
     * specific loop, so there is nothing here to key on. */
    ghost_exchange_request_driven_impl(spec, import_rec, all_gas, prepared, defer_forward_stop_poll);
}

/* Public entry for new-style callers that build their own spec literal at
 * the call site (mech_fb_v1 onward). The literal IS the single source of
 * truth for that loop's physics — to flip mode / supply_mask / query list,
 * edit the literal at the caller. Dispatch keys only on spec fields
 * (explicit query list, or search_mode == NGB_SEARCH_ONEWAY). */
extern "C" void ghost_exchange_run(const struct ghost_exchange_spec_t *spec)
{
    ghost_exchange_impl(spec);
}

extern "C" void ghost_exchange_nlr_prepared(const ghost_exchange_spec_t *spec,
    const ghost_compact_record *record, const gx_query_t *device_queries,
    int local_count, long long global_count, double build_seconds)
{
    const GxPreparedCompactQueries prepared{device_queries, local_count, build_seconds, global_count};
    ghost_exchange_impl(spec, record, false, &prepared);
}

static inline int ghost_particle_slots_fit(long long required)
{
    if(required > (long long)All.MaxPart) {return 0;}
    if(All.TotN_gas > 0 && required > (long long)All.MaxPartGas) {return 0;}
    return 1;
}

KOKKOS_INLINE_FUNCTION
static bool gx_send_slot_has_gas(const particle_data *particles, int slot, int gas_count)
{
    return particles[slot].Type == 0 && slot < gas_count;
}

/* SSOT for "what a send slot contains": one exported particle's P (+ gas CellP,
   zeroed for non-gas). Used by BOTH import pack loops and ghost_refresh_values()
   so the refresh cannot drift from import. src_P/src_CellP are the value source
   (production import + refresh pass P/CellP; the refresh harness passes a copy). */
static inline void gx_pack_send_slot(const struct particle_data *src_P,
                                     const struct gas_cell_data *src_CellP,
                                     int j,
                                     struct particle_data *dst_P,
                                     struct gas_cell_data *dst_CellP)
{
    *dst_P = src_P[j];
    if(gx_send_slot_has_gas(src_P, j, N_gas)) *dst_CellP = src_CellP[j];
    else                                memset(dst_CellP, 0, sizeof(struct gas_cell_data));
}

/* Time every particle in the live ghost pool is current to, or -1 when there is
 * no live certified pool. Set once per import/refresh, after every exported slot
 * has been advanced to that time, and cleared wherever the pool it describes
 * stops existing.
 *
 * Consumers compare it against the time they need rather than trusting it
 * outright, so a stale or cleared stamp costs a per-particle check and never a
 * wrong answer. Nothing can corrupt it in the other direction, because no path
 * moves a particle backwards -- drift_particle refuses that outright. */
static integertime g_ghost_pool_current_ti = -1;
// A same-time restore has to refresh payload values, but can retain the
// proof that the owners named by the parked send list have already drifted.
static integertime g_restored_send_slots_ti = -1;
integertime ghost_pool_current_ti(void) { return g_ghost_pool_current_ti; }

/* Advance every particle about to be exported to the current time, so nothing
 * goes on the wire behind the time its receiver will read it at.
 *
 * A ghost shipped behind the current time has to be advanced again by every rank
 * that receives it, in neighbour-list order, inside the barrier-sensitive part of
 * the dispatch -- work the owner can do once, in pool order, here. It also lets a
 * receiver rely on the pool's currency instead of re-deriving it per particle,
 * and it is a prerequisite for ever shipping a compact ghost record: the fields
 * the drift needs are exactly the ones a compaction would drop.
 *
 * Threaded, because the drift is real per-particle work -- it runs the implicit
 * thermochemistry solve through set_eos_pressure. That requires each particle be
 * visited exactly once: a particle exported to several ranks appears once per
 * destination, and two threads testing its Ti_current before either writes would
 * advance it twice. Establishing the distinct set first is what keeps the
 * parallel pass safe, at one stamp compare per slot; the stamp is
 * generation-counted so it never needs clearing between calls. */
/* Returns 0 when every exported slot stands at t_now, nonzero when the drift that
 * would have advanced them did not complete -- see drift_particles_batch. The pool
 * stamp the callers publish rests on this having succeeded on EVERY rank, so a
 * caller that stamps regardless would assert a currency the pool does not have,
 * and the scan that would notice is the one the stamp suppresses. */
/* The distinct particles behind a time, gathered from one or more index lists and
 * then drifted together: begin, add each list, drift.  The batch drift threads over
 * the particles it is handed, so each must appear once -- two threads advancing the
 * same particle would drift it twice.  The stamp is generation-counted, so it never
 * needs clearing between calls, and it is sized once to the particle count.
 *
 * The work list holds only the particles actually behind, so it is both the drift
 * list and the h-dirty list.  drift_particle rescales KernelRadius, so a mark is owed
 * for a particle that moved -- but marking every listed particle would drive the
 * dirty tracker toward a full-pool refresh on the many steps where nothing was
 * behind.
 *
 * begin and add return nonzero when their storage cannot grow; nothing has been
 * drifted then, and a controlled stop is requested, because the particles these
 * lists hold would otherwise be used behind the current time. */
static std::vector<unsigned int> gx_behind_seen;
static unsigned int gx_behind_seen_gen = 0;
static std::vector<int> gx_behind_list;

static int gx_drift_distinct_storage_failed(void)
{
    printf("ghost_exchange: task %d could not grow the list of particles to drift\n", ThisTask);
    fflush(stdout);
    gizmo_request_controlled_stop(7739, "ghost_exchange: could not allocate the drift work list",
                                  __FILE__, __LINE__, __FUNCTION__);
    return 1;
}

static int gx_drift_distinct_begin(void)
{
    try {
        if(gx_behind_seen.size() < (size_t)NumPart) {gx_behind_seen.assign((size_t)NumPart, 0u);}
    } catch(const std::bad_alloc &) {return gx_drift_distinct_storage_failed();}
    if(++gx_behind_seen_gen == 0u) {std::fill(gx_behind_seen.begin(), gx_behind_seen.end(), 0u); gx_behind_seen_gen = 1u;}
    gx_behind_list.clear();
    return 0;
}

static int gx_drift_distinct_add(const int *idx, int n, integertime t_now)
{
    int shadow_n = 0;
    const auto *walk_shadow = host_walk_shadow_ptr(&shadow_n);
    try {
        for(int k = 0; k < n; k++) {
            const int j = idx[k];
            if(j < 0 || j >= NumPart) {continue;}
            const auto *leaf = host_walk_shadow_mode_b_leaf(walk_shadow, shadow_n, j);
            if((leaf ? leaf->Ti_current : P[j].Ti_current) == t_now) {continue;}
            if(gx_behind_seen[(size_t)j] == gx_behind_seen_gen) {continue;}
            gx_behind_seen[(size_t)j] = gx_behind_seen_gen;
            gx_behind_list.push_back(j);
        }
    } catch(const std::bad_alloc &) {return gx_drift_distinct_storage_failed();}
    return 0;
}

/* Returns 0 when every gathered particle stands at t_now, nonzero when the drift that
 * would have advanced them did not complete -- see drift_particles_batch. */
static int gx_drift_distinct_to_time(integertime t_now)
{
    if(gx_behind_list.empty()) {return 0;}
    const int n_behind = (int)gx_behind_list.size();
    const int *behind_idx = gx_behind_list.data();
    const int drift_status = drift_particles_batch(behind_idx, n_behind, t_now);
    gizmo_mark_lazy_drift_dirty_indices(behind_idx, n_behind);
    return drift_status;
}

static int gx_certify_send_list_current(const int *home_idx, int n_slots, integertime t_now)
{
    if(!home_idx || n_slots <= 0) {return 0;}
    if(gizmo_full_drift_ti() == t_now) {return 0;}
    int any_behind = 1;
    if(gizmo_gpu_send_list_any_behind(home_idx, n_slots, t_now, &any_behind) && any_behind == 0) {return 0;}
    if(gx_drift_distinct_begin() != 0 || gx_drift_distinct_add(home_idx, n_slots, t_now) != 0) {return 1;}
    return gx_drift_distinct_to_time(t_now);
}

/* The receiver's half of discovery, shared by both backends.  A backend walks its
 * envelopes and records, per envelope, the local particles that may be neighbours
 * once drifted to the current time -- a superset, because a particle it did not
 * drift may have moved since its position was stored.  This settles each row:
 * drift the distinct candidates of the whole batch to the current time, keep
 * exactly those the query accepts at their current position and radius, and hand
 * their pool slots to the send set.  Accepting on stored positions instead would
 * both miss particles that moved into reach and send ones that moved out of it.
 *
 * Nothing is emitted unless every candidate was drifted: storage that cannot grow,
 * or a drift that did not complete, fails the batch before its first emission.
 * Rows must arrive with peers in ascending order (the send set's contract), each with
 * candidate storage of its own: a row's candidates are compacted in place, so no second
 * buffer is needed, and rows are compacted at the same time on different threads.  The accept
 * pass runs on all threads; the emission pass after it stays in row order. */
int gx_send_set_accept_rows(struct ghost_send_set *s, struct gx_candidate_row *rows, long n_rows,
                            int search_mode, mode_b_radius_policy_t radius_policy,
                            double j_radius_scale, double safety_factor)
{
    if(s->failed) {return 1;}
    const integertime t_now = All.Ti_Current;
    /* The pool is reused only while it was built over exactly this particle set, and holds every
       particle of positive mass; a candidate the walks could return is therefore always in it.  One
       that is not, or a map of another size, means the cache is stale or the walk is malformed, and
       dropping the candidate would silently narrow the answer -- so the run stops instead. */
    if(s->npart_bound != NumPart) {
        printf("ghost_exchange: task %d supply map covers %d particles, the rank holds %d\n", ThisTask, s->npart_bound, NumPart);
        fflush(stdout);
        gizmo_request_controlled_stop(7738, "ghost_exchange: receiver supply map does not match the particle set",
                                      __FILE__, __LINE__, __FUNCTION__);
        s->failed = 1;
        return 1;
    }

    int shadow_n = 0;
    const auto *walk_shadow = host_walk_shadow_ptr(&shadow_n);

    /* Every candidate must be a particle of this set with a supply-pool slot (above).  The rows are tested on all
       threads; only a failure rescans them in order, so the message names the first bad candidate. */
    const int rows_threaded = gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, n_rows);
    int any_outside = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) reduction(|:any_outside) if(rows_threaded)
#endif
    for(long r = 0; r < n_rows; r++) {
        const struct gx_candidate_row *row = &rows[r];
        for(int c = 0; c < row->count; c++) {
            const int j = row->local_index[c];
            const int pp = (j >= 0 && j < NumPart) ? (s->j_to_pool ? s->j_to_pool[j] : j) : -1;
            if(pp < 0 || pp >= s->num_pool) {any_outside = 1;}
        }
    }
    for(long r = 0; any_outside && r < n_rows; r++) {
        const struct gx_candidate_row *row = &rows[r];
        for(int c = 0; c < row->count; c++) {
            const int j = row->local_index[c];
            const int pp = (j >= 0 && j < NumPart) ? (s->j_to_pool ? s->j_to_pool[j] : j) : -1;
            if(pp < 0 || pp >= s->num_pool) {
                printf("ghost_exchange: task %d receiver candidate %d (of 0..%d) has no supply-pool slot\n", ThisTask, j, NumPart - 1);
                fflush(stdout);
                gizmo_request_controlled_stop(7738, "ghost_exchange: receiver candidate outside the supply pool",
                                              __FILE__, __LINE__, __FUNCTION__);
                s->failed = 1;
                return 1;
            }
        }
    }

    if(!s->mark && gizmo_full_drift_ti() != t_now) {
        gx_behind_list.clear();
        try {
            for(long r = 0; r < n_rows; r++) {
                for(int k = 0; k < rows[r].count; k++) {
                    const int j = rows[r].local_index[k];
                    if(P[j].Ti_current != t_now) {gx_behind_list.push_back(j);}
                }
            }
        } catch(const std::bad_alloc &) {s->failed = 1; return gx_drift_distinct_storage_failed();}
        std::sort(gx_behind_list.begin(), gx_behind_list.end());
        gx_behind_list.erase(std::unique(gx_behind_list.begin(), gx_behind_list.end()), gx_behind_list.end());
        if(gx_drift_distinct_to_time(t_now) != 0) {s->failed = 1; return 1;}
    } else if(gizmo_full_drift_ti() != t_now) {
        if(gx_drift_distinct_begin() != 0) {s->failed = 1; return 1;}
#ifdef _OPENMP
        int par_drift_done = 0;
        if(rows_threaded && n_rows >= 256) {
            const int nthr_d = omp_get_max_threads();
            std::vector<std::vector<int>> tbehind;
            int tb_ok = 1;
            try {tbehind.resize((size_t)(nthr_d > 0 ? nthr_d : 1));}
            catch(const std::bad_alloc &) {tb_ok = 0;}
            if(tb_ok) {
                unsigned int *seen = gx_behind_seen.data();
                const unsigned int gen = gx_behind_seen_gen;
                int alloc_fail = 0;
#pragma omp parallel for schedule(dynamic, 64)
                for(long r = 0; r < n_rows; r++) {
                    if(__atomic_load_n(&alloc_fail, __ATOMIC_RELAXED)) {continue;}
                    const int tid = omp_get_thread_num();
                    std::vector<int> &mine = tbehind[(size_t)tid];
                    const int *idx = rows[r].local_index;
                    const int cnt = rows[r].count;
                    for(int k = 0; k < cnt; k++) {
                        const int j = idx[k];
                        if(j < 0 || j >= NumPart) {continue;}
                        const auto *leaf = host_walk_shadow_mode_b_leaf(walk_shadow, shadow_n, j);
                        if((leaf ? leaf->Ti_current : P[j].Ti_current) == t_now) {continue;}
                        if(__atomic_load_n(&seen[(size_t)j], __ATOMIC_RELAXED) == gen) {continue;}
                        if(__atomic_exchange_n(&seen[(size_t)j], gen, __ATOMIC_RELAXED) != gen) {
                            try {mine.push_back(j);} catch(const std::bad_alloc &) {__atomic_store_n(&alloc_fail, 1, __ATOMIC_RELAXED); break;}
                        }
                    }
                }
                if(alloc_fail) {gx_drift_distinct_storage_failed(); s->failed = 1; return 1;}
                try {
                    size_t total_b = 0;
                    for(const auto &v : tbehind) {total_b += v.size();}
                    gx_behind_list.reserve(total_b);
                    for(const auto &v : tbehind) {gx_behind_list.insert(gx_behind_list.end(), v.begin(), v.end());}
                } catch(const std::bad_alloc &) {gx_drift_distinct_storage_failed(); s->failed = 1; return 1;}
                par_drift_done = 1;
            }
        }
        if(!par_drift_done)
#endif
        {
            for(long r = 0; r < n_rows; r++) {
                if(gx_drift_distinct_add(rows[r].local_index, rows[r].count, t_now) != 0) {s->failed = 1; return 1;}
            }
        }
        if(gx_drift_distinct_to_time(t_now) != 0) {s->failed = 1; return 1;}
        walk_shadow = host_walk_shadow_ptr(&shadow_n);
    }

    /* Exact acceptance at current positions; accepted pool slots replace the
     * candidates at the front of each row.  Mass is tested again because the drift
     * can remove a particle (an outflow boundary zeroes it).  Reach comes from THIS caller's spec, not
     * from whatever policy the cached pool happened to be built under: pool
     * membership is reused across differing radius policies, and only the tile/BVH/
     * compact geometry may use the build-time policy, because its leaf h was baked
     * with it.  Each row compacts only its own list, so the rows are accepted on all threads. */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) if(rows_threaded)
#endif
    for(long r = 0; r < n_rows; r++) {
        struct gx_candidate_row *row = &rows[r];
        const struct gx_export_envelope_t *e = row->envelope;
        int n_accepted = 0;
        for(int c = 0; c < row->count; c++) {
            const int j = row->local_index[c];
            const auto *leaf = host_walk_shadow_mode_b_leaf(walk_shadow, shadow_n, j, radius_policy);
            if(leaf && leaf->Ti_current != t_now) {leaf = nullptr;}
            if(!((leaf ? leaf->Mass : P[j].Mass) > 0)) {continue;}
            const double hj = gx_policy_scaled_h(j, leaf, radius_policy, j_radius_scale, safety_factor);
            if(gx_pair_accept_wrap_and_test(e->pos[0] - (leaf ? leaf->Pos[0] : (double)P[j].Pos[0]),
                                            e->pos[1] - (leaf ? leaf->Pos[1] : (double)P[j].Pos[1]),
                                            e->pos[2] - (leaf ? leaf->Pos[2] : (double)P[j].Pos[2]),
                                            e->h, hj, search_mode)) {
                row->local_index[n_accepted++] = s->j_to_pool ? s->j_to_pool[j] : j;
            }
        }
        row->count = n_accepted;
    }

    /* Emit accepted slots per peer. When threaded with clean initial send_set state (s->peer < 0),
     * deduplicate each peer's rows across ALL OpenMP threads using atomic byte-marking into
     * s->mark[] plus per-thread unique touched lists (O(unique <= num_pool) scratch, no raw-hit cap,
     * parallel even for 1-3 peers on fat ranks). Closed peers clear their own marks immediately;
     * the final peer keeps its marks set with s->peer open and s->marks_outstanding exact so a
     * batched caller continuing that peer via serial gx_send_set_emit sees the identical invariant.
     * Any out-of-range slot or allocation failure rolls back the current peer's marks cleanly and
     * delegates from that peer onward to serial gx_send_set_emit (exact error reporting/fallback). */
    long serial_from = 0;
#ifdef _OPENMP
    if(rows_threaded && n_rows >= 256 && s->peer < 0 && s->num_pool > 0 && s->mark) {
        struct PeerRun { int peer; long r0, r1; };
        std::vector<PeerRun> pruns;
        int order_ok = 1;
        int prev_peer = s->last_peer;
        try {
            for(long r = 0; r < n_rows; r++) {
                if(rows[r].count < 0) {order_ok = 0; break;}
                if(rows[r].count == 0) {continue;}
                const int p = rows[r].peer;
                if(p < 0 || p >= NTask) {order_ok = 0; break;}
                if(!pruns.empty() && pruns.back().peer == p) {
                    pruns.back().r1 = r + 1;
                } else {
                    if(p <= prev_peer) {order_ok = 0; break;}
                    prev_peer = p;
                    pruns.push_back({p, r, r + 1});
                }
            }
        } catch(const std::bad_alloc &) {order_ok = 0;}
        const int n_peers = (int)pruns.size();
        if(order_ok && n_peers >= 1) {
            const int n_workers = omp_get_max_threads() > 0 ? omp_get_max_threads() : 1;
            std::vector<std::vector<int>> t_touched;
            std::vector<long> t_off;
            int prep_ok = 1;
            try {
                t_touched.resize((size_t)n_workers);
                t_off.assign((size_t)n_workers + 1, 0);
            } catch(const std::bad_alloc &) {prep_ok = 0;}
            if(prep_ok) {
                unsigned char *const mark = s->mark;
                const unsigned int pool_u = (unsigned int)s->num_pool;
                int all_done = 1;
                for(int pi = 0; pi < n_peers; pi++) {
                    const int peer = pruns[(size_t)pi].peer;
                    const long r0 = pruns[(size_t)pi].r0;
                    const long r1 = pruns[(size_t)pi].r1;
                    const int is_last_peer = (pi == n_peers - 1) ? 1 : 0;
                    for(int t = 0; t < n_workers; t++) {t_touched[(size_t)t].clear();}
                    int any_err = 0;
#pragma omp parallel for schedule(dynamic, 64) num_threads(n_workers)
                    for(long r = r0; r < r1; r++) {
                        if(__atomic_load_n(&any_err, __ATOMIC_RELAXED)) {continue;}
                        const int cnt = rows[r].count;
                        if(cnt <= 0) {continue;}
                        const int *sl = rows[r].local_index;
                        const int tid = omp_get_thread_num();
                        std::vector<int> &mine = t_touched[(size_t)tid];
                        for(int k = 0; k < cnt; k++) {
                            const int slot = sl[k];
                            if((unsigned int)slot >= pool_u) {
                                __atomic_store_n(&any_err, 1, __ATOMIC_RELAXED);
                                break;
                            }
                            if(__atomic_load_n(&mark[slot], __ATOMIC_RELAXED) == 0) {
                                if(__atomic_exchange_n(&mark[slot], (unsigned char)1, __ATOMIC_RELAXED) == 0) {
                                    try {mine.push_back(slot);}
                                    catch(const std::bad_alloc &) {
                                        __atomic_store_n(&mark[slot], (unsigned char)0, __ATOMIC_RELAXED);
                                        __atomic_store_n(&any_err, 2, __ATOMIC_RELAXED);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    long peer_total = 0;
                    for(int t = 0; t < n_workers; t++) {
                        t_off[(size_t)t] = peer_total;
                        peer_total += (long)t_touched[(size_t)t].size();
                    }
                    t_off[(size_t)n_workers] = peer_total;

                    auto clear_peer_marks = [&]() {
#pragma omp parallel for schedule(static) num_threads(n_workers) if(peer_total >= 4096)
                        for(int t = 0; t < n_workers; t++) {
                            const std::vector<int> &v = t_touched[(size_t)t];
                            const size_t vn = v.size();
                            for(size_t q = 0; q < vn; q++) {mark[v[q]] = 0;}
                        }
                    };

                    if(any_err) {
                        clear_peer_marks();
                        serial_from = r0;
                        all_done = 0;
                        break;
                    }
                    int cap_ok = 1;
                    while(s->used + peer_total > s->capacity) {
                        if(gx_send_set_grow(s) != 0) {cap_ok = 0; break;}
                    }
                    if(!cap_ok) {
                        clear_peer_marks();
                        s->failed = 1;
                        return 1;
                    }
                    const long base_used = s->used;
                    if(peer_total > 0) {
#pragma omp parallel for schedule(static) num_threads(n_workers) if(peer_total >= 4096)
                        for(int t = 0; t < n_workers; t++) {
                            const std::vector<int> &v = t_touched[(size_t)t];
                            if(!v.empty()) {
                                memcpy(s->slots + base_used + t_off[(size_t)t], v.data(), v.size() * sizeof(int));
                            }
                        }
                        if(peer_total > 1) {
                            std::sort(s->slots + base_used, s->slots + base_used + peer_total);
                        }
                    }
                    s->start[peer] = base_used;
                    s->count[peer] = (int)peer_total;
                    s->used = base_used + peer_total;
                    s->last_peer = peer;
                    if(is_last_peer) {
                        s->peer = peer;
                        s->marks_outstanding = peer_total;
                    } else {
                        clear_peer_marks();
                    }
                }
                if(all_done) {serial_from = n_rows;}
            }
        }
    }
#endif
    for(long r = serial_from; r < n_rows; r++) {
        if(rows[r].count > 0 &&
           gx_send_set_emit(s, rows[r].peer, rows[r].local_index, rows[r].count) != 0) {return 1;}
    }
    return 0;
}

/* Forward import owns this wire pool. */
static constexpr size_t GX_PLAN_HOST_STAGE_MAX_BYTES = 128ULL * 1024ULL;
/* Synchronous plan refreshes with pre-allocated pinned host wire buffers (<=64 MiB)
 * stage up to 4 MiB directly via pinned DMA on discrete GPUs, avoiding MPICH
 * IPC=0 intra-node NIC loopback on medium CR/transport ghost payloads without
 * touching async GPU-direct RT overlap. Double-buffered small receive slots
 * (pin_buf) allocate 4 MiB once on first use (<=8 MiB per wire). When intra-node
 * pinned-XPMEM hybrid transport is active, dedicated fixed-address pinned pools
 * add bounded per-rank pinned host memory allocated lazily on first eligible use
 * (0 extra HBM, freed at shutdown): forward <= 2*64 MiB, corridor <= 3*32 MiB,
 * stride <= 3*16 MiB (<= 272 MiB/rank across ghost highways). */
static constexpr size_t GX_PLAN_SYNC_PINNED_STAGE_MAX_BYTES = 4ULL * 1024ULL * 1024ULL;
static constexpr size_t GX_PLAN_FORWARD_XPMEM_CAP_BYTES     = (size_t)GIZMO_LET_WINDOW_BYTES;
static constexpr size_t GX_PLAN_CORRIDOR_XPMEM_CAP_BYTES    = 32ULL * 1024ULL * 1024ULL;
static constexpr size_t GX_PLAN_STRIDE_XPMEM_CAP_BYTES      = 16ULL * 1024ULL * 1024ULL;

struct GxHybridCopyRun {
    size_t dev_off;
    size_t pin_off;
    size_t bytes;
};

static inline void gx_hybrid_append_run(std::vector<GxHybridCopyRun> &runs,
                                        size_t dev_off, size_t pin_off, size_t bytes)
{
    if(bytes == 0) {return;}
    if(!runs.empty()) {
        auto &last = runs.back();
        if(last.dev_off + last.bytes == dev_off && last.pin_off + last.bytes == pin_off) {
            last.bytes += bytes;
            return;
        }
    }
    runs.push_back({dev_off, pin_off, bytes});
}

template<class ExecSpace>
static inline void gx_hybrid_copy_d2h(const ExecSpace &exec, char *pin_buf, const char *dev_buf,
                                      const std::vector<GxHybridCopyRun> &runs)
{
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    for(const auto &r : runs) {
        if(r.bytes == 0) {continue;}
        Kokkos::deep_copy(exec,
            Kokkos::View<char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(pin_buf + r.pin_off, r.bytes),
            Kokkos::View<const char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(dev_buf + r.dev_off, r.bytes));
    }
}

template<class ExecSpace>
static inline void gx_hybrid_copy_h2d(const ExecSpace &exec, char *dev_buf, const char *pin_buf,
                                      const std::vector<GxHybridCopyRun> &runs)
{
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    for(const auto &r : runs) {
        if(r.bytes == 0) {continue;}
        Kokkos::deep_copy(exec,
            Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(dev_buf + r.dev_off, r.bytes),
            Kokkos::View<const char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(pin_buf + r.pin_off, r.bytes));
    }
}

struct GxMpiBuffers {
    char *d_send_buf = nullptr;
    size_t d_send_cap = 0;
    char *d_recv_buf = nullptr;
    size_t d_recv_cap = 0;
    int *d_send_slots = nullptr;
    size_t d_send_slots_cap = 0;
    int *d_recv_slots = nullptr;
    size_t d_recv_slots_cap = 0;
    char *pin_send_buf = nullptr;
    size_t pin_send_cap = 0;
    char *pin_recv_buf = nullptr;
    size_t pin_recv_cap = 0;
    char *pin_xpmem_send = nullptr;
    size_t pin_xpmem_send_cap = 0;
    char *pin_xpmem_recv = nullptr;
    size_t pin_xpmem_recv_cap = 0;
    void *unpack_done_event = nullptr;
};
static GxMpiBuffers g_forward_mpi_bufs;
static GxMpiBuffers g_forward_coherent_bufs;
static int g_ghost_mpi_buffers_in_use = 0;

static int gx_ensure_pin_fixed(char *&buf, size_t &cap, size_t need, size_t alloc_cap, const char *label)
{
    if(need == 0 || need > alloc_cap) {return 0;}
    if(buf) {return (cap >= need) ? 1 : 0;} /* never hipHostFree an MPI-registered pinned slot mid-run */
    char *nb = (char *)gizmo_gpu_alloc_pinned_host(alloc_cap, label);
    if(!nb) {return 0;}
    buf = nb;
    cap = alloc_cap;
    return 1;
}

static int gx_ensure_pin_small(char *&buf, size_t &cap, size_t need, const char *label)
{
    if(need == 0 || need > GX_PLAN_HOST_STAGE_MAX_BYTES) {return 0;}
    if(buf && cap >= need) {return 1;}
    char *nb = (char *)gizmo_gpu_alloc_pinned_host(GX_PLAN_HOST_STAGE_MAX_BYTES, label);
    if(!nb) {return 0;}
    if(buf) {gizmo_gpu_free_pinned_host(buf);}
    buf = nb;
    cap = GX_PLAN_HOST_STAGE_MAX_BYTES;
    return 1;
}

static int gx_ensure_pin_recv_slot(char *&buf, size_t &cap, size_t need, const char *label)
{
    return gx_ensure_pin_fixed(buf, cap, need, GX_PLAN_SYNC_PINNED_STAGE_MAX_BYTES, label);
}

static int gx_ensure_dev_slots(int *&buf, size_t &cap_bytes, size_t need_bytes, const char *label)
{
    if(need_bytes == 0) {return 1;}
    if(buf && cap_bytes >= need_bytes) {return 1;}
    if(!gizmo_device_has_room(need_bytes, 0.5)) {return 0;}
    int *nb = (int *) gizmo_gpu_alloc_device(need_bytes, label);
    if(!nb) {return 0;}
    if(buf) {
        try { gizmo_gpu_fence_device(); }
        catch(...) {
            try { gizmo_gpu_fence_device(); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gx_ensure_dev_slots: recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(90009001, "gx_ensure_dev_slots: device fence failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_gpu_free_device_unfenced(nb);
            return 0;
        }
        gizmo_gpu_free_device_unfenced(buf);
    }
    buf = nb;
    cap_bytes = need_bytes;
    return 1;
}

static int gx_coherent_grow(char *&buf, size_t &cap, size_t need, const char *label)
{
    if(need == 0 || (buf && cap >= need)) {return 1;}
    if(!gizmo_device_has_room(need, 0.5)) {return 0;}
    if(buf) {try {gizmo_gpu_fence_device();} catch(...) {return 0;} gizmo_gpu_free_device_unfenced(buf); buf = nullptr; cap = 0;}
    buf = (char *)gizmo_gpu_alloc_device(need, label); cap = buf ? need : 0;
    return buf != nullptr;
}

struct GxMpiBufferUse {
    GxMpiBufferUse() {++g_ghost_mpi_buffers_in_use;}
    ~GxMpiBufferUse() {--g_ghost_mpi_buffers_in_use;}
};

/* OTH-06 D3 compact-import wire.  Every slot is [record bytes | int home_idx | zero pad] at an
   8-byte stride, identical on the host-staged and GPU-direct paths, so mixed peers interoperate and
   the owner index never needs an exchange of its own.  The GPU-direct side moves through the fixed
   64 MiB x 2 GizmoLetMpiWindows (phase-exclusive with LET/domain; no grow_mpi_direct), in rounds
   sized by the payload probe so every rank's round fits one window in each direction. */
static constexpr size_t gx_home_wire_bytes(size_t rec_bytes) {return (rec_bytes + sizeof(int32_t) + 7) & ~(size_t)7;}

static size_t gx_import_window_bytes(size_t wire_bytes, size_t chunk_bytes, bool full_record)
{
    return full_record ? std::min((size_t)GIZMO_LET_WINDOW_BYTES, std::max(wire_bytes, chunk_bytes))
                       : (size_t)GIZMO_LET_WINDOW_BYTES;
}

static thread_local bool g_gx_pack_fence_deferred = false;
static thread_local ghost_deferred_pack_finish_fn g_gx_deferred_pack_fn = nullptr;
static thread_local int g_gx_deferred_pack_n = 0;

struct GxPackFenceDeferScope {
    bool prev;
    explicit GxPackFenceDeferScope(bool enable) : prev(g_gx_pack_fence_deferred) {
        if(enable) {
            g_gx_deferred_pack_fn = nullptr;
            g_gx_deferred_pack_n = 0;
        }
        g_gx_pack_fence_deferred = enable;
    }
    ~GxPackFenceDeferScope() {g_gx_pack_fence_deferred = prev;}
};

int ghost_pack_fence_deferred(void)
{
    return g_gx_pack_fence_deferred ? 1 : 0;
}

void ghost_pack_note_deferred_launch(ghost_deferred_pack_finish_fn finish_fn, int n)
{
    g_gx_deferred_pack_fn = finish_fn;
    g_gx_deferred_pack_n = n;
}

/* Complete a deferred device pack after the caller's stream fence/drain.
 * Every callback that defers its fence registers a TU-local finish function so
 * gizmo_gpu_check_last_error inspects that translation unit's device sentinel;
 * synchronous callbacks (or n<=0 early returns) leave fn==nullptr and succeed cleanly. */
static int gx_pack_finish_deferred_after_fence(void)
{
    ghost_deferred_pack_finish_fn fn = g_gx_deferred_pack_fn;
    const int n = g_gx_deferred_pack_n;
    g_gx_deferred_pack_fn = nullptr;
    g_gx_deferred_pack_n = 0;
    if(fn != nullptr) {return (fn(n) == 0) ? 1 : 0;}
    return 1;
}

static int gx_pack_hook_fence_safe(void)
{
    try {
        gizmo_gpu_fence_device();
        ghost_plan_device_recv_fenced();
        return 1;
    } catch(...) {
        try { gizmo_gpu_fence_device(); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "gx_pack_hook_fence_safe: recovery fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "gx_pack_hook_fence_safe: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        ghost_plan_device_recv_fenced();
        if(gizmo_controlled_stop_local_reason() == nullptr) {
            gizmo_request_controlled_stop(90009001, "gx_pack_hook_fence_safe: device fence failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
}

/* Invoke optional per-call forward pack-completion hook once after actual default-exec
 * completion and BEFORE gx_pack_finish_deferred_after_fence(), MPI send, or unpack.
 * Never retains rec.on_pack_fenced_ctx past this call. On RepackQueued, calls
 * restage_and_fence() at most once before running the replay pack's deferred checker.
 * Returns true if ready to proceed to send/unpack; false if caller must abort/stop. */
template <typename RestageFn>
static bool gx_invoke_pack_completion_hook(const struct ghost_compact_record &rec,
                                           const int *d_slots, char *d_buf, int n, size_t rb,
                                           RestageFn &&restage_and_fence)
{
    if(rec.on_pack_fenced == nullptr) {
        return gx_pack_finish_deferred_after_fence() != 0
            && gizmo_controlled_stop_local_reason() == nullptr;
    }
    const ghost_deferred_pack_finish_fn orig_fn = g_gx_deferred_pack_fn;
    const int orig_n = g_gx_deferred_pack_n;
    ghost_pack_completion_t outcome = ghost_pack_completion_t::Stopped;
    try {
        const GxPackFenceDeferScope defer_replay(true);
        outcome = rec.on_pack_fenced(rec.on_pack_fenced_ctx, d_slots, d_buf, n, rb);
    } catch(...) {
        (void)gx_pack_hook_fence_safe();
        (void)gx_pack_finish_deferred_after_fence();
        if(orig_fn != nullptr) {
            (void)orig_fn(orig_n);
        }
        if(gizmo_controlled_stop_local_reason() == nullptr) {
            gizmo_request_controlled_stop(90009004,
                "gx_invoke_pack_completion_hook: callback threw exception",
                __FILE__, __LINE__, __FUNCTION__);
        }
        return false;
    }
    if(outcome == ghost_pack_completion_t::Ready) {
        if(g_gx_deferred_pack_fn != nullptr) {
            /* Protocol violation: Ready must not queue an unfenced replay pack. */
            (void)gx_pack_hook_fence_safe();
            (void)gx_pack_finish_deferred_after_fence();
            if(orig_fn != nullptr) {(void)orig_fn(orig_n);}
            if(gizmo_controlled_stop_local_reason() == nullptr) {
                gizmo_request_controlled_stop(90009004,
                    "gx_invoke_pack_completion_hook: Ready callback queued unexpected deferred pack",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            return false;
        }
        g_gx_deferred_pack_fn = orig_fn;
        g_gx_deferred_pack_n = orig_n;
        if(gx_pack_finish_deferred_after_fence() == 0
           || gizmo_controlled_stop_local_reason() != nullptr) {
            if(gizmo_controlled_stop_local_reason() == nullptr) {
                gizmo_request_controlled_stop(90009004,
                    "gx_invoke_pack_completion_hook: pack reported device error",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            return false;
        }
        return true;
    }
    if(outcome == ghost_pack_completion_t::RepackQueued) {
        if(!restage_and_fence()) {
            (void)gx_pack_finish_deferred_after_fence();
            if(orig_fn != nullptr) {(void)orig_fn(orig_n);}
            if(gizmo_controlled_stop_local_reason() == nullptr) {
                gizmo_request_controlled_stop(90009004,
                    "gx_invoke_pack_completion_hook: restage after RepackQueued failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            return false;
        }
        if(g_gx_deferred_pack_fn == nullptr && orig_fn != nullptr) {
            g_gx_deferred_pack_fn = orig_fn;
            g_gx_deferred_pack_n = orig_n;
        }
        if(gx_pack_finish_deferred_after_fence() == 0
           || gizmo_controlled_stop_local_reason() != nullptr) {
            if(gizmo_controlled_stop_local_reason() == nullptr) {
                gizmo_request_controlled_stop(90009004,
                    "gx_invoke_pack_completion_hook: replay pack reported device error",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            return false;
        }
        return true;
    }
    if(g_gx_deferred_pack_fn != nullptr) {
        (void)gx_pack_hook_fence_safe();
        (void)gx_pack_finish_deferred_after_fence();
    }
    if(orig_fn != nullptr) {
        (void)orig_fn(orig_n);
    }
    if(gizmo_controlled_stop_local_reason() == nullptr) {
        gizmo_request_controlled_stop(90009004,
            "gx_invoke_pack_completion_hook: caller requested controlled stop",
            __FILE__, __LINE__, __FUNCTION__);
    }
    return false;
}

static bool gx_settle_pack_hook_host_boundary(const struct ghost_compact_record &rec, size_t rb)
{
    if(rec.on_pack_fenced == nullptr) {return true;}
    if(!gx_pack_hook_fence_safe()) {return false;}
    auto fence_only = []() -> bool {
        return gx_pack_hook_fence_safe() != 0;
    };
    return gx_invoke_pack_completion_hook(rec, nullptr, nullptr, 0, rb, fence_only);
}

bool ghost_pack_settle_host_boundary(const struct ghost_compact_record *rec)
{
    if(rec == nullptr || rec->on_pack_fenced == nullptr) {return true;}
    return gx_settle_pack_hook_host_boundary(*rec, rec->bytes);
}

namespace {
constexpr size_t gx_full_cell_off = sizeof(particle_data);
constexpr size_t gx_full_home_off = sizeof(particle_data) + sizeof(gas_cell_data);
static_assert(sizeof(int) == sizeof(int32_t), "ghost wire owner must have 32 bits");
static_assert(gx_home_wire_bytes(gx_full_home_off) <= GIZMO_LET_WINDOW_BYTES,
              "a full ghost record must fit inside one fixed window");

/* Byte copies keep the wire independent of either AoS alignment. The gas-cell
 * predicate is the same as gx_pack_send_slot, including the zero non-gas cell. */
KOKKOS_INLINE_FUNCTION
void gx_full_pack(const particle_data *p, const gas_cell_data *cell, int ngas, int j, char *dst)
{
    memcpy(dst, p + j, sizeof(*p));
    if(gx_send_slot_has_gas(p, j, ngas)) {memcpy(dst + gx_full_cell_off, cell + j, sizeof(*cell));}
    else {memset(dst + gx_full_cell_off, 0, sizeof(*cell));}
}

KOKKOS_INLINE_FUNCTION
void gx_full_unpack(particle_data *p, gas_cell_data *cell, int j, const char *src)
{
    memcpy(p + j, src, sizeof(*p));
    memcpy(cell + j, src + gx_full_cell_off, sizeof(*cell));
}

static int gx_full_pack_finish_deferred(int n)
{
    return gizmo_gpu_check_last_error("gx_full_pack", n, 0);
}

void gx_full_pack_host(int j, char *dst) {gx_full_pack(P, CellP, N_gas, j, dst);}
void gx_full_unpack_host(int j, const char *src) {gx_full_unpack(P, CellP, j, src);}

int gx_full_pack_device(const int *slots, char *buf, int n, size_t stride)
{
    if(n == 0) {return stride == gx_home_wire_bytes(gx_full_home_off);}
    using namespace particle_arena;
    using Exec = Kokkos::DefaultExecutionSpace;
    auto phase = device_begin(fields(FG_COLD_ALL), 0, "gx_full_pack");
    const auto *p = phase.p;
    const auto *cell = phase.cell;
    const int ngas = N_gas, nlocal = NumPart;
    constexpr size_t p_bytes = sizeof(particle_data);
    constexpr size_t c_bytes = sizeof(gas_cell_data);
    constexpr size_t p_words = p_bytes / sizeof(uint32_t);
    constexpr size_t c_words = c_bytes / sizeof(uint32_t);
    constexpr size_t tot_words = gx_full_home_off / sizeof(uint32_t);
    try {
        const Exec exec;
#if defined(KOKKOS_ENABLE_HIP)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 64);
#elif defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(exec, n, 128);
#else
        const Kokkos::TeamPolicy<Exec> policy(exec, n, Kokkos::AUTO);
#endif
        Kokkos::parallel_for("gx_full_pack", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                const int j = slots[k];
                unsigned char *dst = reinterpret_cast<unsigned char *>(buf) + (size_t)k * stride;
                if(j >= 0 && j < nlocal) {
                    const unsigned char *psrc = reinterpret_cast<const unsigned char *>(p + j);
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, p_words), [&](size_t w) {
                        uint32_t val;
                        memcpy(&val, psrc + w * sizeof(uint32_t), sizeof(uint32_t));
                        memcpy(dst + w * sizeof(uint32_t), &val, sizeof(uint32_t));
                    });
                    const bool has_gas = gx_send_slot_has_gas(p, j, ngas);
                    const unsigned char *csrc = has_gas ? reinterpret_cast<const unsigned char *>(cell + j) : nullptr;
                    unsigned char *cdst = dst + gx_full_cell_off;
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, c_words), [&](size_t w) {
                        uint32_t val = 0;
                        if(csrc) {memcpy(&val, csrc + w * sizeof(uint32_t), sizeof(uint32_t));}
                        memcpy(cdst + w * sizeof(uint32_t), &val, sizeof(uint32_t));
                    });
                    if(p_bytes % sizeof(uint32_t) != 0 || c_bytes % sizeof(uint32_t) != 0) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            if(p_bytes % sizeof(uint32_t) != 0) {
                                memcpy(dst + p_words * sizeof(uint32_t), psrc + p_words * sizeof(uint32_t), p_bytes % sizeof(uint32_t));
                            }
                            if(c_bytes % sizeof(uint32_t) != 0) {
                                if(csrc) {memcpy(cdst + c_words * sizeof(uint32_t), csrc + c_words * sizeof(uint32_t), c_bytes % sizeof(uint32_t));}
                                else {memset(cdst + c_words * sizeof(uint32_t), 0, c_bytes % sizeof(uint32_t));}
                            }
                        });
                    }
                } else {
                    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, tot_words), [&](size_t w) {
                        const uint32_t z = 0;
                        memcpy(dst + w * sizeof(uint32_t), &z, sizeof(uint32_t));
                    });
                    if(gx_full_home_off % sizeof(uint32_t) != 0) {
                        Kokkos::single(Kokkos::PerTeam(team), [&]() {
                            memset(dst + tot_words * sizeof(uint32_t), 0, gx_full_home_off % sizeof(uint32_t));
                        });
                    }
                }
            });
        device_end(phase);
        if(ghost_pack_fence_deferred()) {
            if(gizmo_gpu_check_launch_error("gx_full_pack", n)) {
                try {exec.fence("gx_full_pack_launch_err");}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003, "full-record ghost pack launch-error fence failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                return -1;
            }
            ghost_pack_note_deferred_launch(gx_full_pack_finish_deferred, n);
            return 1;
        }
        exec.fence("gx_full_pack_ready");
    } catch(...) {
        if(phase.p) {device_end(phase);}
        try {gizmo_gpu_fence_device();}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "full-record ghost pack cleanup fence failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        return -1;
    }
    return gizmo_gpu_check_last_error("gx_full_pack", n, 0) == 0 ? 1 : -1;
}

int gx_full_unpack_device(const int *slots, const char *buf, int n, size_t stride, const int *, int)
{
    if(n <= 0) {return stride == gx_home_wire_bytes(gx_full_home_off);}
    using namespace particle_arena;
    using Exec = Kokkos::DefaultExecutionSpace;
    auto phase = device_begin(0, fields(FG_COLD_ALL), "gx_full_unpack");
    auto *p = phase.p;
    auto *cell = phase.cell;
    constexpr size_t p_bytes = sizeof(particle_data);
    constexpr size_t c_bytes = sizeof(gas_cell_data);
    constexpr size_t p_words = p_bytes / sizeof(uint32_t);
    constexpr size_t c_words = c_bytes / sizeof(uint32_t);
    try {
#if defined(KOKKOS_ENABLE_HIP)
        const Kokkos::TeamPolicy<Exec> policy(n, 64);
#elif defined(KOKKOS_ENABLE_CUDA)
        const Kokkos::TeamPolicy<Exec> policy(n, 128);
#else
        const Kokkos::TeamPolicy<Exec> policy(n, Kokkos::AUTO);
#endif
        Kokkos::parallel_for("gx_full_unpack", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const int k = team.league_rank();
                const int j = slots[k];
                const unsigned char *src = reinterpret_cast<const unsigned char *>(buf) + (size_t)k * stride;
                unsigned char *pdst = reinterpret_cast<unsigned char *>(p + j);
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, p_words), [&](size_t w) {
                    uint32_t val;
                    memcpy(&val, src + w * sizeof(uint32_t), sizeof(uint32_t));
                    memcpy(pdst + w * sizeof(uint32_t), &val, sizeof(uint32_t));
                });
                const unsigned char *csrc = src + gx_full_cell_off;
                unsigned char *cdst = reinterpret_cast<unsigned char *>(cell + j);
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, c_words), [&](size_t w) {
                    uint32_t val;
                    memcpy(&val, csrc + w * sizeof(uint32_t), sizeof(uint32_t));
                    memcpy(cdst + w * sizeof(uint32_t), &val, sizeof(uint32_t));
                });
                if(p_bytes % sizeof(uint32_t) != 0 || c_bytes % sizeof(uint32_t) != 0) {
                    Kokkos::single(Kokkos::PerTeam(team), [&]() {
                        if(p_bytes % sizeof(uint32_t) != 0) {
                            memcpy(pdst + p_words * sizeof(uint32_t), src + p_words * sizeof(uint32_t), p_bytes % sizeof(uint32_t));
                        }
                        if(c_bytes % sizeof(uint32_t) != 0) {
                            memcpy(cdst + c_words * sizeof(uint32_t), csrc + c_words * sizeof(uint32_t), c_bytes % sizeof(uint32_t));
                        }
                    });
                }
            });
        device_end(phase);
    } catch(...) {
        if(phase.p) {device_end(phase);}
        return -1;
    }
    return gizmo_gpu_check_last_error("gx_full_unpack", n) == 0 ? 1 : -1;
}

const ghost_compact_record gx_full_import_record = {
    gx_full_home_off, gx_full_pack_host, gx_full_unpack_host, nullptr, nullptr,
    gx_full_pack_device, gx_full_unpack_device, true
};
}

/* Compact forward transport follows the particle placement. On ATS, use the
   host codec and host MPI for both the import and the following refresh. */
static bool gx_compact_hydro_host_transport(const ghost_compact_record *rec)
{
    return rec && rec->native_hydro && rec != &gx_full_import_record
        && gizmo_particle_storage_is_host_resident();
}

/* The owner index of every received ghost, on the device, for the reverse writeback. Valid only
   while g_ghost_home_dev_epoch equals the provenance epoch of the live pool. */
static int *g_ghost_home_dev = nullptr;
static size_t g_ghost_home_dev_cap = 0;
static unsigned long long g_ghost_home_dev_epoch = 0;
static int g_ghost_home_dev_complete = 0;   /* set by the last import's transport */
static int *g_gx_home_bad_dev = nullptr;
static int *g_gx_home_bad_pin = nullptr;

/* Home tail of n device-packed slots.  Launched before pack_device, whose fence completes both.  A
   source slot outside the sender's particles [0, n_local) goes out as INT_MIN, which the receiver's
   provenance scan rejects (its record is zeroed by the packer), so it can never become an owner. */
static void gx_wire_home_tail_write(char *d_buf, const int *d_slots, int n, size_t rb, size_t off, int n_local)
{
    const bool pad = (rb >= off + 2 * sizeof(int));
    Kokkos::parallel_for("gx_wire_home_tail", Kokkos::RangePolicy<>(0, n), KOKKOS_LAMBDA(int k) {
        const int s = d_slots[k];
        const int tail[2] = {(s >= 0 && s < n_local) ? s : INT_MIN, 0};
        memcpy(d_buf + (size_t)k * rb + off, tail, pad ? 2 * sizeof(int) : sizeof(int));
    });
}

/* Scatter the received home tails to their pool positions (asynchronous, same queue as the unpack). */
static void gx_wire_home_extract(const char *d_rbuf, const int *d_recv_slots, int n, size_t rb, size_t off,
                                 int slot_base, int *d_home, int n_home, int *d_bad)
{
    Kokkos::parallel_for("gx_wire_home_extract", Kokkos::RangePolicy<>(0, n), KOKKOS_LAMBDA(int k) {
        const int pos = d_recv_slots[k] - slot_base;
        int h;
        memcpy(&h, d_rbuf + (size_t)k * rb + off, sizeof(int));
        if(pos >= 0 && pos < n_home) {
            d_home[pos] = h;
            if(h < 0 && d_bad) {Kokkos::atomic_store(d_bad, 1);}
        } else if(d_bad) {
            Kokkos::atomic_store(d_bad, 1);
        }
    });
}

static void gx_fill_int_device(int *d, int n, int value)
{
    Kokkos::parallel_for("gx_home_sentinel", Kokkos::RangePolicy<>(0, n), KOKKOS_LAMBDA(int k) {d[k] = value;});
}

namespace {
struct GxSlotSlice {int source, target, count;};

bool gx_upload_slot_slices(const std::vector<GxSlotSlice> &slices, const int *source, int *target)
{
    using Exec = Kokkos::DefaultExecutionSpace;
    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    if(slices.empty()) {return true;}
    using Bytes = Kokkos::View<unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE>;
    Bytes storage;
    try {
        const Exec exec;
        const size_t bytes = slices.size() * sizeof(GxSlotSlice);
        storage = Bytes(Kokkos::view_alloc(Kokkos::WithoutInitializing, "gx_forward_slices"), bytes);
        Kokkos::deep_copy(exec, storage, Kokkos::View<const unsigned char *, Kokkos::HostSpace, Unm>(
                              reinterpret_cast<const unsigned char *>(slices.data()), bytes));
        const auto *dev = reinterpret_cast<const GxSlotSlice *>(storage.data());
        Kokkos::parallel_for("gx_forward_slot_slices", Kokkos::TeamPolicy<Exec>(exec, (int)slices.size(), Kokkos::AUTO),
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<Exec>::member_type &team) {
                const auto slice = dev[team.league_rank()];
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, slice.count), [&](int k) {
                    target[slice.target + k] = source ? source[slice.source + k] : slice.source + k;
                });
            });
        exec.fence("gx_forward_slices_ready");
    } catch(...) {
        try {gizmo_gpu_fence_device();}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "ghost slot gather cleanup fence failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        return false;
    }
    return gizmo_gpu_check_last_error("gx_forward_slot_slices", (int)slices.size()) == 0;
}

int *gx_copy_send_slots(const int *device, int n)
{
    if(!device) {return nullptr;}
    const size_t bytes = (size_t)n * sizeof(int);
    int *host = (int *)malloc((size_t)std::max(n, 1) * sizeof(int));
    if(host && !gizmo_gpu_copy_from_device_staged(host, device, bytes)) {
        free(host);
        host = nullptr;
    }
    return host;
}

bool gx_materialize_send_slots()
{
    if(!g_ghost_send_home_dev) {return true;}
    if(!ghost_send_home_idx) {ghost_send_home_idx = gx_copy_send_slots(g_ghost_send_home_dev, ghost_send_home_count);}
    return ghost_send_home_idx != nullptr;
}

static long long g_ghost_wb_max_rank_slots = -1;

static unsigned char *g_ghost_send_home_dev_bmp = nullptr;
static int            g_ghost_send_home_dev_bmp_cap = 0;
static int            g_ghost_send_home_dev_bmp_span = 0;
static unsigned long long g_ghost_send_home_dev_bmp_epoch = 0;

void gx_invalidate_send_home_bitmap()
{
    g_ghost_send_home_dev_bmp_epoch = 0;
    g_ghost_send_home_dev_bmp_span = 0;
}

void gx_release_send_slots_device()
{
    gx_invalidate_send_home_bitmap();
    if(g_ghost_send_home_dev) {
        gx_recv_release_send_slots(g_ghost_send_home_dev);
        g_ghost_send_home_dev = nullptr;
    }
}
}

/* SSOT for the forward particle+cell transport: pack the exported slots and carry
   them with two typed Alltoallv calls (P always; CellP only when gas exists
   globally) with element-unit counts. Used by BOTH import impls (materialising
   ghosts at &P[NumPart]) and ghost_refresh_values() (overwriting existing ghost
   slots at &P[NumPart_before_ghost]). ghost_refresh_values_compact() passes a
   compact record instead: one Alltoallv of rec->bytes per slot, always received into
   staging and unpacked by the record into the existing ghost slots. Verbose per-impl
   diagnostics stay at the call sites; only the pack and the transport are factored here.

   The payload is carried in rounds rather than staged whole. A crowded step exports
   a large multiple of a rank's own particles -- a near-all-active FIF step asked for
   1110 MB of particle_data + gas_cell_data at once, more than the whole working pool
   -- and staging that in one piece made this transport something that has to fit,
   which is exactly what the pool is not sized for: it counts only what cannot be
   broken up, and expects everything else to take more rounds when there is less room
   (see arena_megabytes_from_tenants). Rounds put this transport back under that rule,
   so a bigger pool buys fewer rounds and never decides whether the step works.

   A round carries, for every peer, the next slice of that peer's run. Both ends
   apply the same rule to the same per-peer counts, which were exchanged before this
   is called, so each rank already knows what it will receive in each round and no
   further count exchange is needed. Slices land at their final offsets, so the
   delivered pool is identical to what a single round produced. */
/* When a 1-round compact GPU-direct corridor defers its stop poll to
 * ghost_corridor_plan_build(), defer unpack_done_event sync + 4-byte owner-error
 * check past stream-ordered ngb_build & corridor_plan_prepare_async so the GPU
 * pipeline never stalls between unpack and ngb_build. */
static GxMpiBuffers *g_deferred_unpack_owner = nullptr;
static bool g_deferred_unpack_check_home_bad = false;

static void gx_drain_deferred_unpack_event(void)
{
    GxMpiBuffers *owner = __atomic_exchange_n(&g_deferred_unpack_owner, nullptr, __ATOMIC_ACQ_REL);
    if(!owner) {return;}
    const bool check_bad = g_deferred_unpack_check_home_bad;
    g_deferred_unpack_check_home_bad = false;
    if(g_ghost_mpi_buffers_in_use > 0) {--g_ghost_mpi_buffers_in_use;}
    if(!owner->unpack_done_event || gizmo_gpu_stream_event_sync(owner->unpack_done_event) != 0) {
        try { gizmo_gpu_fence_device(); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "ghost import: deferred unpack cleanup fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        if(owner->unpack_done_event) {
            gizmo_gpu_stream_event_destroy(owner->unpack_done_event);
            owner->unpack_done_event = nullptr;
        }
        if(gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(90009001,
                "gx_pack_and_forward_particle_exchange: deferred device unpack event failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        return;
    }
    if(check_bad && g_gx_home_bad_pin && *g_gx_home_bad_pin != 0) {
        printf("ghost_exchange: task %d received ghost slots without a valid owner index\n", ThisTask);
        fflush(stdout);
        if(gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(90009001,
                "gx_pack_and_forward_particle_exchange: import provenance incomplete",
                __FILE__, __LINE__, __FUNCTION__);
        }
    }
    if(gizmo_gpu_check_last_error("gx_validate_import_owners", 0) != 0
       && gizmo_controlled_stop_local_reason() == NULL) {
        gizmo_request_controlled_stop(90009001,
            "gx_pack_and_forward_particle_exchange: deferred device unpack error",
            __FILE__, __LINE__, __FUNCTION__);
    }
}

static int gx_pack_and_forward_particle_exchange(const int *send_home_idx,
                                                 const int *send_count, const int *send_disp,
                                                 struct particle_data *dst_P,
                                                 struct gas_cell_data *dst_CellP,
                                                 const int *recv_count, const int *recv_disp,
                                                 const struct ghost_compact_record *rec,
                                                 const int *recv_target_slots = NULL,
                                                 int agreed_one_round = 0,
                                                 int host_pack_prepared = 0,
                                                 int **recv_home_idx_out = NULL,
                                                 int *unpacked_on_device_out = NULL,
                                                 const char *fold_stop_poll_site = NULL,
                                                 int inline_home_wire = 0,
                                                 const int *device_send_home = nullptr,
                                                 bool defer_unpack_sync = false)
{
    gx_drain_deferred_unpack_event();
    const GxMpiBufferUse wire_use;
    if(unpacked_on_device_out) {*unpacked_on_device_out = 0;}
    /* rec, when given, carries only a compact record per slot (a value refresh or compact
       corridor import). With inline_home_wire (the compact import mode, never a per-rank
       condition), each wire slot carries the sender's int home_idx after the record
       (gx_home_wire_bytes) into recv_home_idx_out, so payload and provenance travel in one
       exchange and are validated together before this returns.  A rank whose provenance array
       is missing votes a stop in the payload probe, before any message is posted.
       fold_stop_poll_site: the caller's controlled-stop poll rides in the payload probe below
       (one collective instead of two); a stop drains there on every rank together. */
    const int piggyback_home = (rec != NULL && inline_home_wire) ? 1 : 0;
    const bool full_record = (rec == &gx_full_import_record);
    const bool host_compact = gx_compact_hydro_host_transport(rec);
    bool all_window = true;
    std::unique_ptr<int, decltype(&free)> staged_send_home(nullptr, &free);
    const long long total_send_slots = device_send_home
        ? (long long)send_disp[NTask - 1] + send_count[NTask - 1] : 0;
    const bool home_out_missing = piggyback_home && recv_home_idx_out == NULL;
    int *recv_home_host = nullptr;
    const int sender_locals = NumPart;   /* the exported slots' range: ghosts are appended past it */
    const size_t rec_wire_bytes = rec ? (piggyback_home ? gx_home_wire_bytes(rec->bytes) : rec->bytes) : 0;
    const size_t home_off = rec ? rec->bytes : 0;
    const size_t slot_bytes = rec ? rec_wire_bytes : sizeof(struct particle_data) + sizeof(struct gas_cell_data);
    bool all_rounds_unpacked_on_device = (rec != NULL);
    bool local_exchange_ok = true;
    if(piggyback_home) {g_ghost_home_dev_complete = 0;}
    long long total_recv_slots = 0;
    if(piggyback_home) {for(int t = 0; t < NTask; t++) {total_recv_slots += recv_count[t];}}
    /* The import's fixed GPU-direct windows: decided locally (the wire format is the same either way),
       before the probe so the agreed round size can respect them. */
    GizmoLetMpiWindows win = {};
    bool win_capable = false;
    bool dev_home_fast_check = false;
    bool dev_home_sentinel_skipped = false;
    long long dev_home_written_slots = 0;
    long long host_home_written_slots = 0;
    if(!host_compact && piggyback_home && !home_out_missing && gizmo_controlled_stop_local_reason() == NULL && NTask > 1
       && rec->pack_device != nullptr && rec->unpack_device != nullptr
       && rec->unpack_batch == nullptr && (rec->native_hydro || rec->prepare_host_pack == nullptr)
       && gizmo_particle_storage_device_reads_in_place() != 0
       && gizmo_gpu_is_host_backend() == 0
       && (rec->native_hydro || gizmo_gpu_memory_is_host_coherent() == 0)
       && gizmo_mpi_gpu_direct_enabled() != 0
       && total_recv_slots <= INT_MAX
       && (!full_record || (GizmoRanksPerGpu > 0 && (size_t)total_recv_slots * sizeof(int) <=
                             (32u << 20) / (size_t)GizmoRanksPerGpu))
       && gizmo_gpu_let_mpi_windows(&win) != 0) {
        win_capable = true;
        /* Owner indices land in this device array. When recv_target_slots is NULL, each round
         * covers disjoint peer slices partitioning [0, total_recv_slots), so gx_wire_home_extract
         * validates owner >= 0 and slot bounds directly into g_gx_home_bad_dev without launching
         * gx_fill_int_device or a trailing parallel_reduce fence. */
        if(total_recv_slots > 0) {
            if(!gx_ensure_dev_slots(g_ghost_home_dev, g_ghost_home_dev_cap, (size_t)total_recv_slots * sizeof(int),
                                    "gx_ghost_home_dev")) {
                win_capable = false;
            } else {
                if(!recv_target_slots) {
                    if(!g_gx_home_bad_dev) {
                        g_gx_home_bad_dev = (int *)gizmo_gpu_alloc_device(sizeof(int), "gx_home_bad_dev");
                    }
                    if(!g_gx_home_bad_pin) {
                        g_gx_home_bad_pin = (int *)gizmo_gpu_alloc_pinned_host(sizeof(int), "gx_home_bad_pin");
                    }
                }
                if(!recv_target_slots && g_gx_home_bad_dev && g_gx_home_bad_pin) {
                    try {
                        using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                        Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
                            Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(g_gx_home_bad_dev, 1), 0);
                        dev_home_fast_check = true;
                        dev_home_sentinel_skipped = true;
                    } catch(...) {
                        dev_home_fast_check = false;
                    }
                }
                if(!dev_home_fast_check) {
                    try {gx_fill_int_device(g_ghost_home_dev, (int)total_recv_slots, INT_MIN);}
                    catch(...) {
                        gizmo_request_controlled_stop(90009001, "ghost exchange: device owner initialization failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                        win_capable = false;
                    }
                }
            }
        }
    }
    bool any_dev_home_round = false, any_host_home_round = false, win_fenced = false;
    std::vector<unsigned char> host_home_set;
    const auto begin_host_home = [&]() {
        if(piggyback_home && !any_host_home_round) {
            any_host_home_round = true;
            recv_home_host = (int *)malloc((size_t)total_recv_slots * sizeof(int));
            if(!recv_home_host) {
                local_exchange_ok = false;
                gizmo_request_controlled_stop(90009004, "ghost exchange: host owner index allocation failed",
                                              __FILE__, __LINE__, __FUNCTION__);
                return;
            }
            std::fill_n(recv_home_host, (size_t)total_recv_slots, INT_MIN);
            *recv_home_idx_out = recv_home_host;
            if(dev_home_sentinel_skipped) {
                try {host_home_set.assign((size_t)total_recv_slots, 0);}
                catch(const std::bad_alloc &) {
                    local_exchange_ok = false;
                    gizmo_request_controlled_stop(90009004, "ghost exchange: host owner mask allocation failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
            }
        }
    };
    if(!host_pack_prepared && rec && rec->prepare_host_pack) {
        if(gizmo_controlled_stop_local_reason() == NULL) {rec->prepare_host_pack();}
        int stop_local = (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0;
        int stop_any = 0;
        MPI_Allreduce(&stop_local, &stop_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(stop_any) {
            if(!stop_local) {
                gizmo_request_controlled_stop(90009004, "gx_pack_and_forward_particle_exchange: peer aborted host pack prep",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            return 0;
        }
    }
    /* Where the particle storage is CUDA managed memory, MPI does not write it directly: each round is received
       into host staging and copied in (gizmo_particle_storage_needs_staged_mpi_receive).  Elsewhere the round is
       received in place, as it always was. */
    const int recv_staged = rec ? 1 : gizmo_particle_storage_needs_staged_mpi_receive();
    const int recv_cellp = !rec && recv_staged && (All.TotN_gas > 0);
    const int staging_blocks = (rec ? 1 : 2) + (recv_staged ? 1 : 0) + (recv_cellp ? 1 : 0) + 4 + (recv_staged ? 1 : 0);

    int slots_per_peer = INT_MAX;
    int send_window_slots = 0, recv_window_slots = 0;
    bool window_greedy = false;
    long long tightest_free = 0;
    int rounds = 1;
    long long heaviest_rank_bytes = 0;
    size_t staging_bytes = 0;
    int short_local = 0, short_any = 0;
    /* Pre-probe async pack state: when single-round GPU-direct import pack is locally eligible,
     * launch pack_device + same-node D2H + recv-iota BEFORE MPI_Allreduce(probe_mine) so GPU
     * work overlaps the global barrier. Shared staging vectors are reused directly in Round 0. */
    static std::vector<int> s_fwd_pin_sdisp, s_fwd_pin_rdisp;
    static std::vector<GxHybridCopyRun> s_fwd_send_runs, s_fwd_recv_runs;
    bool prepack_in_flight = false;
    bool prepack_stage_send_pin = false;
    bool prepack_hybrid_send_pin = false;
    size_t prepack_hybrid_send_bytes = 0;
    bool prepack_recv_iota_done = false;
    int prepack_recv_base = 0;
    long long prepack_carried_send = 0;
    long long prepack_carried_recv = 0;
    auto drain_prepack_discard = [&]() {
        if(!prepack_in_flight && !prepack_recv_iota_done) {return;}
        const bool had_pack = prepack_in_flight;
        prepack_in_flight = false;
        prepack_stage_send_pin = false;
        prepack_hybrid_send_pin = false;
        prepack_hybrid_send_bytes = 0;
        prepack_recv_iota_done = false;
        try {
            Kokkos::DefaultExecutionSpace{}.fence("gx_fwd_prepack_discard");
        } catch(...) {
            try {gizmo_gpu_fence_device();}
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gx_pack_and_forward_particle_exchange: prepack discard fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        win_fenced = true;
        if(had_pack) {(void)gx_pack_finish_deferred_after_fence();}
    };
    struct PrepackDiscardGuard {
        decltype(drain_prepack_discard) &fn;
        ~PrepackDiscardGuard() {fn();}
    } prepack_guard{drain_prepack_discard};
    if(!(agreed_one_round && rec != NULL && !piggyback_home)) {
    /* Fast-path exact 1-round check using each rank's actual sparse neighbor counts
       (send_count/recv_count), rather than assuming every rank talks to all NTask peers
       simultaneously.  Only when at least one rank cannot fit 1 round with headroom do
       we fall back to the multi-round per-peer slice calculation (sized by actual active
       peer count, not NTask).  This drops sparse exchanges on large NTask from O(NTask)
       rounds to 1 round and saves an extra MPI_Allreduce on the common 1-round path. */
    long long longest_run = 0, carried_send = 0, carried_recv = 0;
    int active_send_peers = 0, active_recv_peers = 0;
    bool send_disp_compact = true, recv_disp_compact = true;
    for(int t = 0; t < NTask; t++) {
        if(send_count[t] > longest_run) {longest_run = send_count[t];}
        if(recv_count[t] > longest_run) {longest_run = recv_count[t];}
        if(send_count[t] > 0) {
            if(send_disp[t] != carried_send) {send_disp_compact = false;}
            carried_send += send_count[t];
            active_send_peers++;
        }
        if(recv_count[t] > 0) {
            if(recv_disp[t] != carried_recv) {recv_disp_compact = false;}
            carried_recv += recv_count[t];
            active_recv_peers++;
        }
    }
    auto compute_staging_bytes = [&](long long s_slots_raw, long long r_slots_raw) -> size_t {
        const size_t s_slots = (size_t) (s_slots_raw > 0 ? s_slots_raw : 1);
        size_t bytes = rec ? gizmo_mymalloc_rounded_size(s_slots * rec_wire_bytes)
                           : gizmo_mymalloc_rounded_size(s_slots * sizeof(struct particle_data))
                             + gizmo_mymalloc_rounded_size(s_slots * sizeof(struct gas_cell_data));
        /* the per-peer count and offset arrays (four, five when staged) are taken before the round's buffers */
        bytes += (size_t) (4 + (recv_staged ? 1 : 0)) * gizmo_mymalloc_rounded_size((size_t) NTask * sizeof(int));
        if(recv_staged) {
            const size_t r_slots = (size_t) (r_slots_raw > 0 ? r_slots_raw : 1);
            if(rec) {bytes += gizmo_mymalloc_rounded_size(r_slots * rec_wire_bytes);}
            else {bytes += gizmo_mymalloc_rounded_size(r_slots * sizeof(struct particle_data));}
            if(recv_cellp) {bytes += gizmo_mymalloc_rounded_size(r_slots * sizeof(struct gas_cell_data));}
        }
        return bytes;
    };

    const size_t one_round_bytes = compute_staging_bytes(carried_send, carried_recv);
    /* Require 50% headroom against FreeBytes so callers still holding working arrays never
       exhaust the pool on a 1-round attempt; tight ranks fall back cleanly to multi-round. */
    const long long one_round_tight = (gizmo_alloc_fits_this_rank(one_round_bytes, staging_blocks)
                                       && (long long) one_round_bytes <= (long long) FreeBytes / 2) ? 0 : 1;
    const size_t window_bytes = gx_import_window_bytes(rec_wire_bytes, full_record ? comm_chunk_bytes() : 0, full_record);
    const int window_slots = piggyback_home ? (int)(window_bytes / rec_wire_bytes) : 0;
    const long long wire_slots = piggyback_home ? std::max(carried_send, carried_recv) : carried_send;
    if(home_out_missing && gizmo_controlled_stop_local_reason() == NULL) {
        gizmo_request_controlled_stop(90009004, "gx_pack_and_forward_particle_exchange: no memory for the import provenance",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
    /* Overlap single-round GPU-direct import pack + same-node D2H + recv-iota underneath
     * MPI_Allreduce(probe_mine). Uses the exact Round-0 gpu_direct_elig + pinned/hybrid rules. */
    const bool prepack_elig = (rec != nullptr && piggyback_home && win_capable && !host_compact
        && local_exchange_ok && !home_out_missing && gizmo_controlled_stop_local_reason() == NULL
        && one_round_tight == 0 && send_count[ThisTask] == 0 && recv_count[ThisTask] == 0
        && device_send_home != nullptr && send_disp_compact && carried_send > 0
        && carried_send == total_send_slots && carried_send <= INT_MAX
        && (size_t)carried_send * rec_wire_bytes <= (size_t)GIZMO_LET_WINDOW_BYTES
        && (rec->native_hydro || gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, carried_send + carried_recv))
        && rec->pack_device(nullptr, nullptr, 0, rec_wire_bytes) != 0);
    if(prepack_elig) {
        const size_t rb = rec_wire_bytes;
        const size_t sbytes = (size_t)carried_send * rb;
        char *const d_sbuf_pre = (char *)win.send[0];
        const bool discrete_pin_pre = !gizmo_gpu_memory_is_host_coherent() && !gizmo_gpu_is_host_backend();
        bool stage_pre = discrete_pin_pre && sbytes <= GX_PLAN_HOST_STAGE_MAX_BYTES
            && gx_ensure_pin_small(g_forward_mpi_bufs.pin_send_buf, g_forward_mpi_bufs.pin_send_cap,
                                   sbytes, "gx_fwd_pin_send") != 0;
        bool hybrid_pre = false;
        size_t hybrid_pre_bytes = 0;
        if(discrete_pin_pre && !stage_pre && gizmo_use_intranode_xpmem_pin()) {
            try {
                s_fwd_pin_sdisp.assign((size_t)NTask, -1);
                s_fwd_send_runs.clear();
                int pin_slots = 0;
                for(int t = 0; t < NTask; ++t) {
                    const int sc = send_count[t];
                    if(sc <= 0 || !gizmo_peer_is_same_node(t)) {continue;}
                    s_fwd_pin_sdisp[(size_t)t] = pin_slots;
                    gx_hybrid_append_run(s_fwd_send_runs, (size_t)send_disp[t] * rb,
                                         (size_t)pin_slots * rb, (size_t)sc * rb);
                    pin_slots += sc;
                }
                const size_t sb = (size_t)pin_slots * rb;
                if(sb > 0 && sb <= GX_PLAN_FORWARD_XPMEM_CAP_BYTES
                   && gx_ensure_pin_fixed(g_forward_mpi_bufs.pin_xpmem_send,
                                          g_forward_mpi_bufs.pin_xpmem_send_cap,
                                          sb, GX_PLAN_FORWARD_XPMEM_CAP_BYTES, "gx_fwd_xpmem_send") != 0) {
                    hybrid_pre = true;
                    hybrid_pre_bytes = sb;
                }
            } catch(...) {hybrid_pre = false;}
        }
        const bool can_pre_iota = (carried_recv > 0 && carried_recv <= INT_MAX && recv_target_slots == NULL
            && recv_disp_compact && (size_t)carried_recv * rb <= (size_t)GIZMO_LET_WINDOW_BYTES
            && rec->unpack_device(nullptr, nullptr, 0, rb, nullptr, -1) != 0
            && gx_ensure_dev_slots(g_forward_mpi_bufs.d_recv_slots, g_forward_mpi_bufs.d_recv_slots_cap,
                                   (size_t)carried_recv * sizeof(int), "gx_fwd_dev_ridx"));
        int pack_rc = -1;
        bool pack_fenced_recover = false;
        try {
            const bool inline_tail = rec->pack_writes_home_tail && (rb >= home_off + sizeof(int));
            if(!inline_tail) {
                gx_wire_home_tail_write(d_sbuf_pre, const_cast<int *>(device_send_home),
                                        (int)carried_send, rb, home_off, sender_locals);
            }
            const GxPackFenceDeferScope defer_fence(true);
            pack_rc = rec->pack_device(const_cast<int *>(device_send_home), d_sbuf_pre, (int)carried_send, rb);
            if(pack_rc > 0) {
                const Kokkos::DefaultExecutionSpace exec;
                using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                if(stage_pre) {
                    Kokkos::deep_copy(exec,
                        Kokkos::View<char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_forward_mpi_bufs.pin_send_buf, sbytes),
                        Kokkos::View<const char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(d_sbuf_pre, sbytes));
                } else if(hybrid_pre) {
                    gx_hybrid_copy_d2h(exec, g_forward_mpi_bufs.pin_xpmem_send, d_sbuf_pre, s_fwd_send_runs);
                }
                prepack_in_flight = true;
                prepack_stage_send_pin = stage_pre;
                prepack_hybrid_send_pin = hybrid_pre;
                prepack_hybrid_send_bytes = hybrid_pre_bytes;
                prepack_carried_send = carried_send;
                /* Overlap recv slot iota on the same stream (d_recv_slots already reserved before pack). */
                if(can_pre_iota) {
                    const int pre_base = (int)(dst_P - P);
                    if(gizmo_gpu_fill_iota(g_forward_mpi_bufs.d_recv_slots, (int)carried_recv,
                                           pre_base, /*fence=*/false) != 0) {
                        prepack_recv_iota_done = true;
                        prepack_recv_base = pre_base;
                        prepack_carried_recv = carried_recv;
                    }
                }
            }
        } catch(...) {
            try {gizmo_gpu_fence_device();}
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gx_pack_and_forward_particle_exchange: prepack recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            pack_fenced_recover = true;
            win_fenced = true;
            (void)gx_pack_finish_deferred_after_fence();
            prepack_in_flight = false;
            prepack_recv_iota_done = false;
            pack_rc = -1;
        }
        if(pack_rc <= 0 && !pack_fenced_recover && g_gx_deferred_pack_fn != nullptr) {
            try {gizmo_gpu_fence_device();}
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gx_pack_and_forward_particle_exchange: prepack decline drain failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            win_fenced = true;
            (void)gx_pack_finish_deferred_after_fence();
        }
        if(pack_rc < 0) {
            local_exchange_ok = false;
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009001,
                    "gx_pack_and_forward_particle_exchange: pre-probe device pack failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
    }
    const long long stop_local = (home_out_missing
                                  || (fold_stop_poll_site && gizmo_controlled_stop_local_reason() != NULL)) ? 1 : 0;
    long long probe_mine[6] = {longest_run, wire_slots * (long long)slot_bytes, one_round_tight,
                               -((long long)FreeBytes), win_capable, stop_local};
    long long probe_most[6] = {0, 0, 0, 0, 0, 0};
    MPI_Allreduce(probe_mine, probe_most, 6, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    if(probe_most[5] != 0) {
        drain_prepack_discard();
        /* The caller's poll, folded: every rank sees the same flag and drains together. */
        gizmo_exit_bad_stop_if_requested(fold_stop_poll_site ? fold_stop_poll_site : "ghost_exchange:forward_probe");
        return 0;
    }
    if(piggyback_home && slot_bytes > 0) {
        g_ghost_wb_max_rank_slots = (probe_most[0] == 0) ? 0LL : (probe_most[1] / (long long)slot_bytes);
    }
    if(probe_most[0] == 0) {drain_prepack_discard(); return 1;}   /* nothing to send or receive on any rank */
    window_greedy = (probe_most[4] || full_record) && window_slots > 0
        && (probe_most[1] > (long long)window_bytes || probe_most[2] != 0);
    send_window_slots = recv_window_slots = window_slots;
    heaviest_rank_bytes = probe_most[1];
    tightest_free       = -probe_most[3];

    if(probe_most[2] == 0) {
        /* Every rank fits the entire exchange in a single round with headroom. */
        slots_per_peer = INT_MAX;
        rounds         = 1;
        staging_bytes  = one_round_bytes;
        short_local    = 0;
        short_any      = 0;
    } else {
        drain_prepack_discard();
        /* Multi-round fallback: budget slots_per_peer against actual active peers (not NTask),
           then verify the resulting first round fits on every rank. */
        const int active_peers = (active_send_peers > active_recv_peers) ? active_send_peers : active_recv_peers;
        const size_t per_peer = slot_bytes * (size_t) ((active_peers > 0) ? active_peers : 1);
        long long affordable = (per_peer > 0) ? (long long) (((size_t) FreeBytes / (recv_staged ? 4 : 2)) / per_peer) : 1;
        if(affordable < 1) {affordable = 1;}
        if(affordable > INT_MAX) {affordable = INT_MAX;}
        long long least_affordable = 1;
        MPI_Allreduce(&affordable, &least_affordable, 1, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
        slots_per_peer = (least_affordable > 0) ? (int) least_affordable : 1;

        long long first_round = 0, first_recv_round = 0;
        for(int t = 0; t < NTask; t++) {
            first_round += (send_count[t] < slots_per_peer) ? send_count[t] : slots_per_peer;
            first_recv_round += (recv_count[t] < slots_per_peer) ? recv_count[t] : slots_per_peer;
        }
        staging_bytes = compute_staging_bytes(first_round, first_recv_round);
        /* Preserve the host fallback's proven per-direction staging bound on
         * memory-tight calls, including on ranks without GPU-direct windows. */
        if(window_greedy) {
            send_window_slots = (int)std::max(1LL, std::min<long long>(window_slots, first_round));
            recv_window_slots = (int)std::max(1LL, std::min<long long>(window_slots, first_recv_round));
        }
        short_local = gizmo_alloc_fits_this_rank(staging_bytes, staging_blocks) ? 0 : 1;
        int short_max = 0;
        MPI_Allreduce(&short_local, &short_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        short_any = (short_max != 0);
        rounds = (int) ((probe_most[0] + slots_per_peer - 1) / slots_per_peer);
        if(rounds < 1) {rounds = 1;}
    }
    if(short_any)
    {
        if(short_local) {
            /* Two different shortages reach here: not enough bytes free, or no room
               left in the arena's table of live blocks. Say which, because raising
               the pool answers the first and does nothing at all for the second. */
            if((long long) staging_bytes > (long long) FreeBytes) {
                printf("Ghost exchange: rank %d needs %g MB to carry one round of exported particles but "
                       "has %g MB of working memory left. Raise Working_Mem_Pool_Per_Task_in_MB, or spread "
                       "the run over more ranks. Stopping.\n",
                       ThisTask, (double) staging_bytes / (1024.0 * 1024.0),
                       (double) FreeBytes / (1024.0 * 1024.0));
            } else {
                printf("Ghost exchange: rank %d cannot take the %d staging buffers for one round: the "
                       "working memory has %g MB free, so this is not a shortage of memory but of its "
                       "table of live blocks. Something above is holding an unusual number of "
                       "allocations. Stopping.\n",
                       ThisTask, staging_blocks, (double) FreeBytes / (1024.0 * 1024.0));
            }
            fflush(stdout);
        }
        gizmo_request_controlled_stop(7727,
            "ghost_exchange: not enough working memory to carry one round of the exported particles",
            __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ghost_exchange:forward_round");
        return 0;
    }
    }

    /* Say how the exchange was split, on a change of round count or once the load
       has grown by a quarter since the last word -- the same gating the tree's own
       transport report uses, so a run that never needs a second round says this once
       and a run growing toward one shows it coming. */
    if(ThisTask == 0 && !rec)   /* compact refreshes are a small fraction of an import's load: not reported */
    {
        static int last_rounds_reported = -1;
        static long long last_heaviest_reported = 0;
        if(rounds != last_rounds_reported ||
           heaviest_rank_bytes > last_heaviest_reported + last_heaviest_reported / 4)
        {
            last_rounds_reported    = rounds;
            last_heaviest_reported  = heaviest_rank_bytes;
            printf("Ghost exchange: %d round(s); heaviest rank carries %g MB, working memory free on the "
                   "tightest rank %g MB\n",
                   rounds, (double) heaviest_rank_bytes / (1024.0 * 1024.0),
                   (double) tightest_free / (1024.0 * 1024.0));
            fflush(stdout);
        }
    }

    static std::vector<int> window_schedule;
    if(window_greedy || rounds != 1) {drain_prepack_discard();}
    if(window_greedy) {
        try {window_schedule.resize(3 * (size_t)NTask);}
        catch(const std::bad_alloc &) {
            gizmo_request_controlled_stop(90009004, "ghost exchange: no host memory for the window schedule",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_exit_bad_stop_if_requested("ghost_exchange:forward_schedule");
        if(gizmo_controlled_stop_local_reason() != nullptr) {return 0;}
    }
    int *round_send_count = (int *) mymalloc("gx_fwd_sc", NTask * sizeof(int));
    int *round_send_disp  = (int *) mymalloc("gx_fwd_sd", NTask * sizeof(int));
    int *round_recv_count = (int *) mymalloc("gx_fwd_rc", NTask * sizeof(int));
    int *round_recv_disp  = (int *) mymalloc("gx_fwd_rd", NTask * sizeof(int));
    int *staged_disp      = recv_staged ? (int *) mymalloc("gx_fwd_rsd", NTask * sizeof(int)) : NULL;
    bool unpack_event_pending = false;
    GxMpiBuffers *unpack_event_owner = nullptr;

    int *schedule = window_greedy ? window_schedule.data() : nullptr;
    int *pending = schedule, *offers = schedule ? schedule + NTask : nullptr;
    int *recv_taken = offers ? offers + NTask : nullptr;
    if(window_greedy) {
        std::copy_n(send_count, NTask, pending);
        std::fill_n(recv_taken, NTask, 0);
    }
    bool more = true;
    for(long long r = 0; window_greedy ? more : r < rounds; ++r)
    {
        /* A device unpack writes the persistent receive buffer's destinations asynchronously.
         * Drain that work only before the next round can reuse d_rbuf. */
        if(unpack_event_pending) {
            unpack_event_pending = false;
            if(!unpack_event_owner || !unpack_event_owner->unpack_done_event
               || gizmo_gpu_stream_event_sync(unpack_event_owner->unpack_done_event) != 0) {
                /* Event sync failed: drain device unconditionally before allowing any buffer reuse,
                 * mark the exchange failed (disabling device-unpack completion), and request controlled stop. */
                try { gizmo_gpu_fence_device(); }
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "gx_pack_and_forward_particle_exchange: unpack event recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                if(unpack_event_owner && unpack_event_owner->unpack_done_event) {
                    gizmo_gpu_stream_event_destroy(unpack_event_owner->unpack_done_event);
                    unpack_event_owner->unpack_done_event = nullptr;
                }
                local_exchange_ok = false;
                all_rounds_unpacked_on_device = false;
                gizmo_request_controlled_stop(90009001,
                    "gx_pack_and_forward_particle_exchange: device unpack event failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        const int taken = window_greedy ? 0 : (int)(r * slots_per_peer);
        if(window_greedy) {
            const auto step = gizmo_peer_window_step(NTask, send_window_slots, recv_window_slots, pending, offers,
                round_send_count, round_recv_count, !local_exchange_ok || gizmo_controlled_stop_local_reason() != nullptr);
            if(step == PeerWindowStep::Stopped) {local_exchange_ok = false; break;}
            more = step == PeerWindowStep::More;
        }
        int staged = 0;
        for(int t = 0; t < NTask; t++)
        {
            const int s = window_greedy ? round_send_count[t] : std::clamp(send_count[t] - taken, 0, slots_per_peer);
            const int v = window_greedy ? round_recv_count[t] : std::clamp(recv_count[t] - taken, 0, slots_per_peer);
            const int recv_first = window_greedy ? recv_taken[t] : taken;
            if(window_greedy) {recv_taken[t] += v;}
            round_send_count[t] = s;
            round_send_disp[t]  = staged;
            staged += s;
            round_recv_count[t] = v;
            /* Straight into the slot this peer's run occupies in the delivered pool,
               so nothing has to be moved afterwards and the result does not depend
               on which round carried it. A peer whose run is already finished keeps
               its run's own start, which is always a real offset: an empty slice must
               still name somewhere inside the buffer, because the transport may form
               the address before it notices the count is zero. */
            round_recv_disp[t]  = (v > 0) ? (recv_disp[t] + recv_first) : recv_disp[t];
        }

        auto send_first = [&](int t) {
            return window_greedy ? send_count[t] - pending[t] - round_send_count[t] : taken;
        };
        const size_t staging_slots = (size_t) (staged > 0 ? staged : 1);
        if(rec) {
            const size_t rb = rec_wire_bytes;
            const int slot_base = (int) (dst_P - P);   /* the delivered pool's first slot in P/CellP */
            int staged_total = 0;
            for(int t = 0; t < NTask; t++) {staged_disp[t] = staged_total; staged_total += round_recv_count[t];}

            /* Optional per-rank GPU-direct compact forward exchange (zero host-IF round-trip).  The wire
             * stride is the same on host-staged and GPU-direct peers (rec->bytes for a refresh, the
             * home-carrying gx_home_wire_bytes for an import), so either side may stage on the host. */
            const bool gpu_direct_elig = (!host_compact && local_exchange_ok && rec->pack_device != nullptr && rec->unpack_device != nullptr
                && rec->unpack_batch == nullptr && (rec->native_hydro || rec->prepare_host_pack == nullptr)
                && gizmo_particle_storage_device_reads_in_place() != 0
                && gizmo_gpu_is_host_backend() == 0
                && (rec->native_hydro || gizmo_gpu_memory_is_host_coherent() == 0)
                && gizmo_mpi_gpu_direct_enabled() != 0
                && (!piggyback_home || win_capable)
                && round_send_count[ThisTask] == 0 && round_recv_count[ThisTask] == 0
                && (rec->native_hydro || gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long)staged + (long long)staged_total)));
            /* An import moves only through the fixed windows: a round that does not fit one stages on the host. */
            const bool win_send_fits = !gpu_direct_elig || !piggyback_home || (size_t)staged * rb <= (size_t)GIZMO_LET_WINDOW_BYTES;
            const bool win_recv_fits = !gpu_direct_elig || !piggyback_home || (size_t)staged_total * rb <= (size_t)GIZMO_LET_WINDOW_BYTES;

            const bool gpu_host_stage_elig = (!host_compact && local_exchange_ok && !gpu_direct_elig && rec->pack_device != nullptr && rec->unpack_device != nullptr
                && rec->unpack_batch == nullptr && rec->prepare_host_pack == nullptr
                && gizmo_particle_storage_device_reads_in_place() != 0
                && gizmo_gpu_is_host_backend() == 0
                && gizmo_gpu_memory_is_host_coherent() != 0
                && round_send_count[ThisTask] == 0 && round_recv_count[ThisTask] == 0
                && ((long long)staged + (long long)staged_total) >= 512);

            bool use_dev_send = ((gpu_direct_elig || gpu_host_stage_elig) && staged > 0 && win_send_fits
                                 && rec->pack_device(nullptr, nullptr, 0, rb) != 0);
            bool use_dev_recv = ((gpu_direct_elig || gpu_host_stage_elig) && staged_total > 0 && win_recv_fits
                                 && rec->unpack_device(nullptr, nullptr, 0, rb, nullptr, -1) != 0);
            bool pack_aborted = false;
            const GxMpiBufferUse wire_use;
            GxMpiBuffers *const wire_bufs = gpu_host_stage_elig ? &g_forward_coherent_bufs : &g_forward_mpi_bufs;

            char *d_sbuf = nullptr, *d_rbuf = nullptr;
            int *d_send_slots = nullptr, *d_recv_slots = nullptr;
            std::vector<int> h_send_slots;
            std::vector<int> h_recv_slots;
            gizmo_gpu_copy_region slot_uploads[2];
            int n_slot_uploads = 0;
            bool device_unpack_launched = false;

            if(use_dev_send) {
                const size_t sbytes = (size_t)staged * rb;
                const size_t sidx_b = (size_t)staged * sizeof(int);
                if(piggyback_home && gpu_direct_elig) {
                    d_sbuf = (char *)win.send[r & 1];
                    if(device_send_home && staged == total_send_slots) {
                        d_send_slots = const_cast<int *>(device_send_home);
                    } else if(gx_ensure_dev_slots(g_forward_mpi_bufs.d_send_slots, g_forward_mpi_bufs.d_send_slots_cap,
                                                  sidx_b, "gx_fwd_dev_sidx")) {
                        d_send_slots = g_forward_mpi_bufs.d_send_slots;
                    }
                } else {
                    const size_t rbytes = (size_t)staged_total * rb;
                    const size_t ridx_b = (size_t)staged_total * sizeof(int);
                    const size_t fresh_s = sbytes > wire_bufs->d_send_cap ? sbytes : 0;
                    const size_t fresh_r = rbytes > wire_bufs->d_recv_cap ? rbytes : 0;
                    const size_t fresh_sidx = sidx_b > wire_bufs->d_send_slots_cap ? sidx_b : 0;
                    const size_t fresh_ridx = ridx_b > wire_bufs->d_recv_slots_cap ? ridx_b : 0;
                    const size_t need_r_est = use_dev_recv ? fresh_r + fresh_ridx : 0;
                    if(gizmo_device_has_room(fresh_s + fresh_sidx + need_r_est, 0.5)
                       && (gpu_host_stage_elig ? gx_coherent_grow(wire_bufs->d_send_buf, wire_bufs->d_send_cap, sbytes, "gx_fwd_coherent_sbuf")
                                               : gizmo_gpu_grow_mpi_direct(wire_bufs->d_send_buf, wire_bufs->d_send_cap, sbytes, "gx_fwd_dev_sbuf"))) {
                        d_sbuf       = wire_bufs->d_send_buf;
                        if(gx_ensure_dev_slots(wire_bufs->d_send_slots, wire_bufs->d_send_slots_cap, sidx_b, "gx_fwd_dev_sidx")) {
                            d_send_slots = wire_bufs->d_send_slots;
                        }
                    }
                }
                if(!d_sbuf || !d_send_slots) {
                    use_dev_send = false;
                } else if(device_send_home) {
                    if(staged != total_send_slots) {
                        try {
                            std::vector<GxSlotSlice> slices;
                            for(int t = 0; t < NTask; ++t) {
                                if(round_send_count[t] > 0) {
                                    slices.push_back({send_disp[t] + send_first(t), round_send_disp[t], round_send_count[t]});
                                }
                            }
                            use_dev_send = gx_upload_slot_slices(slices, device_send_home, d_send_slots);
                        } catch(const std::bad_alloc &) {
                            use_dev_send = false;
                        }
                    }
                } else {
                    bool flat_ok = true;
                    try { h_send_slots.resize((size_t)staged); }
                    catch(const std::bad_alloc &) { flat_ok = false; }
                    if(flat_ok) {
                        for(int t = 0; t < NTask; t++) {
                            if(round_send_count[t] <= 0) {continue;}
                            memcpy(h_send_slots.data() + round_send_disp[t],
                                   send_home_idx + send_disp[t] + send_first(t),
                                   (size_t)round_send_count[t] * sizeof(int));
                        }
                    }
                    if(!flat_ok) {
                        use_dev_send = false;
                    } else {
                        slot_uploads[n_slot_uploads++] = {d_send_slots, h_send_slots.data(), sidx_b};
                    }
                }
            }

            if(use_dev_recv) {
                const size_t rbytes = (size_t)staged_total * rb;
                const size_t ridx_b = (size_t)staged_total * sizeof(int);
                if(piggyback_home && gpu_direct_elig) {
                    if(gx_ensure_dev_slots(g_forward_mpi_bufs.d_recv_slots, g_forward_mpi_bufs.d_recv_slots_cap,
                                           ridx_b, "gx_fwd_dev_ridx")) {
                        d_rbuf       = (char *)win.recv[r & 1];
                        d_recv_slots = g_forward_mpi_bufs.d_recv_slots;
                    }
                } else {
                    const size_t fresh_r = rbytes > wire_bufs->d_recv_cap ? rbytes : 0;
                    const size_t fresh_ridx = ridx_b > wire_bufs->d_recv_slots_cap ? ridx_b : 0;
                    if(gizmo_device_has_room(fresh_r + fresh_ridx, 0.5)
                       && (gpu_host_stage_elig ? gx_coherent_grow(wire_bufs->d_recv_buf, wire_bufs->d_recv_cap, rbytes, "gx_fwd_coherent_rbuf")
                                               : gizmo_gpu_grow_mpi_direct(wire_bufs->d_recv_buf, wire_bufs->d_recv_cap, rbytes, "gx_fwd_dev_rbuf"))) {
                        d_rbuf       = wire_bufs->d_recv_buf;
                        if(gx_ensure_dev_slots(wire_bufs->d_recv_slots, wire_bufs->d_recv_slots_cap, ridx_b, "gx_fwd_dev_ridx")) {
                            d_recv_slots = wire_bufs->d_recv_slots;
                        }
                    }
                }
                if(!d_rbuf || !d_recv_slots) {
                    use_dev_recv = false;
                } else {
                    bool contig_ok = (recv_target_slots == NULL);
                    if(contig_ok) {
                        for(int t = 0; t < NTask; t++) {
                            if(round_recv_count[t] > 0 && staged_disp[t] != round_recv_disp[t]) {
                                contig_ok = false;
                                break;
                            }
                        }
                    }
                    bool rslots_ok = false;
                    if(r == 0 && prepack_recv_iota_done && contig_ok
                       && slot_base == prepack_recv_base
                       && (long long)staged_total == prepack_carried_recv
                       && d_recv_slots == g_forward_mpi_bufs.d_recv_slots) {
                        prepack_recv_iota_done = false;
                        rslots_ok = true;
                    } else if(contig_ok) {
                        /* Only same-stream device unpack/home kernels read d_recv_slots;
                         * host fallback computes slot_base + dst_h directly. */
                        rslots_ok = (gizmo_gpu_fill_iota(d_recv_slots, staged_total, slot_base, /*fence=*/false) != 0);
                    } else if(piggyback_home && !recv_target_slots && NTask <= (1 << 16)) {
                        try {
                            std::vector<GxSlotSlice> slices;
                            for(int t = 0; t < NTask; ++t) {
                                if(round_recv_count[t] > 0) {
                                    slices.push_back({slot_base + round_recv_disp[t], staged_disp[t], round_recv_count[t]});
                                }
                            }
                            rslots_ok = gx_upload_slot_slices(slices, nullptr, d_recv_slots);
                        } catch(const std::bad_alloc &) {}
                    } else {
                        bool alloc_r = true;
                        try { h_recv_slots.resize((size_t)staged_total); }
                        catch(const std::bad_alloc &) { alloc_r = false; }
                        if(alloc_r) {
                            for(int t = 0; t < NTask; t++) {
                                if(round_recv_count[t] <= 0) {continue;}
                                int *dst_s = h_recv_slots.data() + staged_disp[t];
                                if(recv_target_slots) {
                                    memcpy(dst_s, recv_target_slots + round_recv_disp[t],
                                           (size_t)round_recv_count[t] * sizeof(int));
                                } else {
                                    const int b = slot_base + round_recv_disp[t];
                                    for(int k = 0; k < round_recv_count[t]; k++) {dst_s[k] = b + k;}
                                }
                            }
                            if(alloc_r) {
                                slot_uploads[n_slot_uploads++] = {d_recv_slots, h_recv_slots.data(), ridx_b};
                                rslots_ok = true;
                            }
                        }
                    }
                    if(!rslots_ok) {
                        use_dev_recv = false;
                    } else {
                        (void)rec->unpack_device(nullptr, nullptr, -2, rb, nullptr, -1);
                        if(gizmo_controlled_stop_local_reason() != NULL) {
                            use_dev_recv = false;
                            local_exchange_ok = false;
                        }
                    }
                }
            }

            if(n_slot_uploads > 0 && !gizmo_gpu_copy_to_device_staged_batch(slot_uploads, n_slot_uploads)) {
                if(use_dev_send) {use_dev_send = false;}
                if(use_dev_recv) {use_dev_recv = false;}
            }
            const bool use_prepack = (r == 0 && prepack_in_flight && gpu_direct_elig && !gpu_host_stage_elig
                && use_dev_send && piggyback_home && (long long)staged == prepack_carried_send
                && d_sbuf == (char *)win.send[0]);
            if(prepack_in_flight && !use_prepack) {drain_prepack_discard();}
            /* Small-payload pinned-host MPI staging on discrete GPU (MPICH_GPU_IPC_ENABLED=0):
             * keeps pack/unpack at full HBM bandwidth while moving <=128 KiB MPI traffic off
             * GTL copy-staging onto host shared-memory MPI. Reserve pinned storage BEFORE any
             * deferred pack launch so pack + D2H share one fence on the default stream. */
            const bool discrete_pin_mpi = gpu_direct_elig && !gizmo_gpu_memory_is_host_coherent()
                && !gizmo_gpu_is_host_backend();
            bool stage_send_pin = use_prepack ? prepack_stage_send_pin
                : (discrete_pin_mpi && use_dev_send && staged > 0
                   && (size_t)staged * rb <= GX_PLAN_HOST_STAGE_MAX_BYTES
                   && gx_ensure_pin_small(g_forward_mpi_bufs.pin_send_buf, g_forward_mpi_bufs.pin_send_cap,
                                          (size_t)staged * rb, "gx_fwd_pin_send") != 0);
            bool stage_recv_pin = discrete_pin_mpi && use_dev_recv && staged_total > 0
                && (size_t)staged_total * rb <= GX_PLAN_HOST_STAGE_MAX_BYTES
                && gx_ensure_pin_small(g_forward_mpi_bufs.pin_recv_buf, g_forward_mpi_bufs.pin_recv_cap,
                                       (size_t)staged_total * rb, "gx_fwd_pin_recv") != 0;
            /* Hybrid intra-node pinned-XPMEM + inter-node GPUDirect RDMA for >128 KiB forward rounds.
             * Reserve fixed-address pinned windows BEFORE pack_device launches so hipHostMalloc never
             * disrupts GxPackFenceDeferScope. */
            bool hybrid_send_pin = use_prepack ? prepack_hybrid_send_pin : false;
            bool hybrid_recv_pin = false;
            size_t hybrid_send_bytes = use_prepack ? prepack_hybrid_send_bytes : 0;
            if(discrete_pin_mpi && !gpu_host_stage_elig && gizmo_use_intranode_xpmem_pin()) {
                if(!use_prepack && use_dev_send && !stage_send_pin && staged > 0) {
                    try {
                        s_fwd_pin_sdisp.assign((size_t)NTask, -1);
                        s_fwd_send_runs.clear();
                        int pin_slots = 0;
                        for(int t = 0; t < NTask; ++t) {
                            const int sc = round_send_count[t];
                            if(sc <= 0 || !gizmo_peer_is_same_node(t)) {continue;}
                            s_fwd_pin_sdisp[(size_t)t] = pin_slots;
                            gx_hybrid_append_run(s_fwd_send_runs, (size_t)round_send_disp[t] * rb,
                                                 (size_t)pin_slots * rb, (size_t)sc * rb);
                            pin_slots += sc;
                        }
                        const size_t sb = (size_t)pin_slots * rb;
                        if(sb > 0 && sb <= GX_PLAN_FORWARD_XPMEM_CAP_BYTES
                           && gx_ensure_pin_fixed(g_forward_mpi_bufs.pin_xpmem_send,
                                                  g_forward_mpi_bufs.pin_xpmem_send_cap,
                                                  sb, GX_PLAN_FORWARD_XPMEM_CAP_BYTES, "gx_fwd_xpmem_send") != 0) {
                            hybrid_send_pin = true;
                            hybrid_send_bytes = sb;
                        }
                    } catch(...) {hybrid_send_pin = false;}
                }
                if(use_dev_recv && !stage_recv_pin && staged_total > 0) {
                    try {
                        s_fwd_pin_rdisp.assign((size_t)NTask, -1);
                        s_fwd_recv_runs.clear();
                        int pin_slots = 0;
                        for(int t = 0; t < NTask; ++t) {
                            const int rc = round_recv_count[t];
                            if(rc <= 0 || !gizmo_peer_is_same_node(t)) {continue;}
                            s_fwd_pin_rdisp[(size_t)t] = pin_slots;
                            gx_hybrid_append_run(s_fwd_recv_runs, (size_t)staged_disp[t] * rb,
                                                 (size_t)pin_slots * rb, (size_t)rc * rb);
                            pin_slots += rc;
                        }
                        const size_t rbytes = (size_t)pin_slots * rb;
                        if(rbytes > 0 && rbytes <= GX_PLAN_FORWARD_XPMEM_CAP_BYTES
                           && gx_ensure_pin_fixed(g_forward_mpi_bufs.pin_xpmem_recv,
                                                  g_forward_mpi_bufs.pin_xpmem_recv_cap,
                                                  rbytes, GX_PLAN_FORWARD_XPMEM_CAP_BYTES, "gx_fwd_xpmem_recv") != 0) {
                            hybrid_recv_pin = true;
                        }
                    } catch(...) {hybrid_recv_pin = false;}
                }
            }
            if(use_prepack) {
                /* Pack + optional same-node D2H were launched before MPI_Allreduce(probe_mine);
                 * fence once and harvest deferred pack error check without re-packing. */
                prepack_in_flight = false;
                prepack_stage_send_pin = false;
                prepack_hybrid_send_pin = false;
                prepack_hybrid_send_bytes = 0;
                try {
                    Kokkos::DefaultExecutionSpace{}.fence("gx_fwd_prepack_ready");
                    win_fenced = true;
                    if(!gx_pack_finish_deferred_after_fence() || gizmo_controlled_stop_local_reason() != NULL) {
                        stage_send_pin = false;
                        hybrid_send_pin = false;
                        use_dev_send = false;
                        pack_aborted = true;
                        local_exchange_ok = false;
                        if(gizmo_controlled_stop_local_reason() == NULL) {
                            gizmo_request_controlled_stop(90009001,
                                "gx_pack_and_forward_particle_exchange: pre-probe deferred device pack failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                    }
                } catch(...) {
                    try {gizmo_gpu_fence_device();}
                    catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "gx_pack_and_forward_particle_exchange: pre-probe fence recovery failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    win_fenced = true;
                    (void)gx_pack_finish_deferred_after_fence();
                    stage_send_pin = false;
                    hybrid_send_pin = false;
                    use_dev_send = false;
                    pack_aborted = true;
                    local_exchange_ok = false;
                    if(gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(90009001,
                            "gx_pack_and_forward_particle_exchange: pre-probe pack fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                }
            } else if(use_dev_send) {
                /* The home tail goes in first; either pack_device's own fence (unstaged) or
                 * gx_fwd_pin_send_ready (deferred pinned/hybrid send) completes both before MPI. */
                const bool defer_fwd_pack_fence = (stage_send_pin || hybrid_send_pin);
                int pack_rc = -1;
                bool pack_fenced_recover = false;
                try {
                    const bool inline_tail_in_pack = piggyback_home && rec->pack_writes_home_tail
                        && (rb >= home_off + sizeof(int));
                    if(piggyback_home && !inline_tail_in_pack) {
                        gx_wire_home_tail_write(d_sbuf, d_send_slots, staged, rb, home_off, sender_locals);
                    }
                    const GxPackFenceDeferScope defer_fence(defer_fwd_pack_fence);
                    pack_rc = rec->pack_device(d_send_slots, d_sbuf, staged, rb);
                } catch(...) {
                    try {gizmo_gpu_fence_device();}
                    catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003, "ghost import: pack recovery fence failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                    pack_fenced_recover = true;
                    win_fenced = true;
                    (void)gx_pack_finish_deferred_after_fence();
                }
                if(pack_rc < 0) {
                    if(!pack_fenced_recover && (defer_fwd_pack_fence || g_gx_deferred_pack_fn != nullptr)) {
                        try {gizmo_gpu_fence_device();}
                        catch(...) {
                            gizmo_fatal_hard_exit_reviewed(90009003, "ghost import: failed deferred pack drain failed",
                                                          __FILE__, __LINE__, __FUNCTION__);
                        }
                        win_fenced = true;
                        (void)gx_pack_finish_deferred_after_fence();
                    }
                    stage_send_pin = false;
                    hybrid_send_pin = false;
                    use_dev_send = false;
                    pack_aborted = true;
                    local_exchange_ok = false;
                    if(gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(90009001,
                            "gx_pack_and_forward_particle_exchange: device pack failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                } else if(pack_rc == 0) {
                    if(!pack_fenced_recover && g_gx_deferred_pack_fn != nullptr) {
                        try {gizmo_gpu_fence_device();}
                        catch(...) {
                            gizmo_fatal_hard_exit_reviewed(90009003, "ghost import: declined deferred pack drain failed",
                                                          __FILE__, __LINE__, __FUNCTION__);
                        }
                        win_fenced = true;
                        (void)gx_pack_finish_deferred_after_fence();
                    }
                    stage_send_pin = false;
                    hybrid_send_pin = false;
                    use_dev_send = false;
                } else if(!defer_fwd_pack_fence) {
                    win_fenced = true;
                }
            }
            if(!use_prepack && (stage_send_pin || hybrid_send_pin)) {
                try {
                    const Kokkos::DefaultExecutionSpace exec;
                    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                    if(stage_send_pin) {
                        Kokkos::deep_copy(exec,
                            Kokkos::View<char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_forward_mpi_bufs.pin_send_buf, (size_t)staged * rb),
                            Kokkos::View<const char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(d_sbuf, (size_t)staged * rb));
                    } else {
                        gx_hybrid_copy_d2h(exec, g_forward_mpi_bufs.pin_xpmem_send, d_sbuf, s_fwd_send_runs);
                    }
                    exec.fence("gx_fwd_pin_send_ready");
                    win_fenced = true;
                    if(!gx_pack_finish_deferred_after_fence() || gizmo_controlled_stop_local_reason() != NULL) {
                        stage_send_pin = false;
                        hybrid_send_pin = false;
                        use_dev_send = false;
                        pack_aborted = true;
                        local_exchange_ok = false;
                        if(gizmo_controlled_stop_local_reason() == NULL) {
                            gizmo_request_controlled_stop(90009001,
                                "gx_pack_and_forward_particle_exchange: deferred device pack failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                    }
                } catch(...) {
                    try {gizmo_gpu_fence_device();}
                    catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "gx_pack_and_forward_particle_exchange: pinned send staging recovery fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    win_fenced = true;
                    (void)gx_pack_finish_deferred_after_fence();
                    stage_send_pin = false;
                    hybrid_send_pin = false;
                    use_dev_send = false;
                    pack_aborted = true;
                    local_exchange_ok = false;
                    if(gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(90009001,
                            "gx_pack_and_forward_particle_exchange: pinned send staging failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                }
            }
            /* A receive window may still be read by an earlier phase's kernel: drain once before posting into it.
             * When stage_recv_pin is true (!hybrid_recv_pin), MPI_Irecv writes into pin_recv_buf (already synced
             * by unpack_done_event), and the subsequent H2D deep_copy into d_rbuf is default-stream ordered. */
            if(piggyback_home && use_dev_recv && !stage_recv_pin && !win_fenced) {
                Kokkos::DefaultExecutionSpace{}.fence("gx_import_window_recv_ready");
                win_fenced = true;
            }

            char *send_rec = nullptr;
            char *recv_rec = nullptr;
            if(!use_dev_send || gpu_host_stage_elig) {
                send_rec = (char *) mymalloc("gx_fwd_sR", staging_slots * rb);
                if(staged > 0 && !send_home_idx && device_send_home && local_exchange_ok) {
                    staged_send_home.reset(gx_copy_send_slots(device_send_home, (int)total_send_slots));
                    send_home_idx = staged_send_home.get();
                    if(!send_home_idx) {
                        local_exchange_ok = false;
                        gizmo_request_controlled_stop(90009004, "ghost exchange: device send list staging failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                }
                if(gpu_host_stage_elig && use_dev_send) {
                    if(!gizmo_gpu_copy_from_device_staged(send_rec, d_sbuf, (size_t)staged * rb)) {
                        use_dev_send = false; pack_aborted = true; local_exchange_ok = false;
                        memset(send_rec, 0, staging_slots * rb);
                        if(piggyback_home) {
                            const int invalid_owner = INT_MIN;
                            for(size_t k = 0; k < staging_slots; ++k) {
                                memcpy(send_rec + k * rb + home_off, &invalid_owner, sizeof(int));
                            }
                        }
                        if(gizmo_controlled_stop_local_reason() == NULL) {gizmo_request_controlled_stop(90009001, "gx_pack_and_forward_particle_exchange: coherent staging copy failed", __FILE__, __LINE__, __FUNCTION__);}
                    }
                } else if(pack_aborted || !local_exchange_ok) {
                    memset(send_rec, 0, staging_slots * rb);
                    if(piggyback_home) {
                        const int invalid_owner = INT_MIN;
                        for(size_t k = 0; k < staging_slots; ++k) {
                            memcpy(send_rec + k * rb + home_off, &invalid_owner, sizeof(int));
                        }
                    }
                } else if(staged > 0) {
#ifdef _OPENMP
#pragma omp parallel if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, staged))
#endif
                    for(int t = 0; t < NTask; t++)
                    {
                        if(round_send_count[t] <= 0) {continue;}
                        const int *home = send_home_idx + send_disp[t] + send_first(t);
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                        for(int k = 0; k < round_send_count[t]; k++)
                        {
                            const int j = home[k];
                            char *dst = send_rec + (size_t) (round_send_disp[t] + k) * rb;
                            if(piggyback_home) {
                                const int owner = (j >= 0 && j < sender_locals) ? j : INT_MIN;
                                memset(dst + home_off, 0, rb - home_off);
                                memcpy(dst + home_off, &owner, sizeof(int));
                            }
                            if(j < 0 || j >= sender_locals) {memset(dst, 0, rec->bytes); continue;}
                            rec->pack(j, dst);
                        }
                    }
                }
            }
            if(!use_dev_recv || gpu_host_stage_elig) {
                recv_rec = (char *) mymalloc("gx_fwd_rR", (size_t) (staged_total > 0 ? staged_total : 1) * rb);
            }

            const void *fwd_pri_send = (gpu_direct_elig && use_dev_send)
                ? (const void *)(stage_send_pin ? g_forward_mpi_bufs.pin_send_buf : d_sbuf)
                : (const void *)send_rec;
            void *fwd_pri_recv = (gpu_direct_elig && use_dev_recv)
                ? (void *)(stage_recv_pin ? g_forward_mpi_bufs.pin_recv_buf : d_rbuf)
                : (void *)recv_rec;
            if(hybrid_send_pin || hybrid_recv_pin) {
                gizmo_mpi_alltoallv_p2p_hybrid(
                    fwd_pri_send, round_send_count, round_send_disp,
                    hybrid_send_pin ? (const void *)g_forward_mpi_bufs.pin_xpmem_send : NULL,
                    hybrid_send_pin ? s_fwd_pin_sdisp.data() : NULL,
                    fwd_pri_recv, round_recv_count, staged_disp,
                    hybrid_recv_pin ? (void *)g_forward_mpi_bufs.pin_xpmem_recv : NULL,
                    hybrid_recv_pin ? s_fwd_pin_rdisp.data() : NULL,
                    rb, MPI_COMM_WORLD);
            } else {
                gizmo_mpi_alltoallv_p2p(fwd_pri_send, round_send_count, round_send_disp,
                                        fwd_pri_recv, round_recv_count, staged_disp, rb, MPI_COMM_WORLD);
            }
            if(piggyback_home) {
                const bool round_hbm_send = gpu_direct_elig && use_dev_send && !stage_send_pin;
                const bool round_hbm_recv = gpu_direct_elig && use_dev_recv && !stage_recv_pin;
                if(!gpu_direct_elig && (staged > 0 || staged_total > 0)) {all_window = false;}
                if(gpu_direct_elig && (use_dev_send || use_dev_recv)) {
                    g_gx_corridor_diag.win_rounds++;
                    if(full_record) {g_gx_corridor_diag.fullrec_rounds++;}
                }
                if((staged > 0 && !use_dev_send) || (staged_total > 0 && !use_dev_recv)) {all_window = false;}
                if((staged > 0 && !round_hbm_send) || (staged_total > 0 && !round_hbm_recv)) {g_gx_corridor_diag.win_host_rounds++;}
                if(round_hbm_send) {
                    const long long hbm_b = (long long)staged * (long long)rb
                        - (hybrid_send_pin ? (long long)hybrid_send_bytes : 0LL);
                    if(hbm_b > 0) {g_gx_corridor_diag.win_bytes += hbm_b;}
                }
                if(hybrid_send_pin) {g_gx_corridor_diag.win_xpmem_bytes += (long long)hybrid_send_bytes;}
            }

            bool pin_recv_h2d_submitted = false;
            if(use_dev_recv) {
                if(staged_total > 0) {
                    if(gpu_host_stage_elig && !gizmo_gpu_copy_to_device_staged(d_rbuf, recv_rec, (size_t)staged_total * rb)) {
                        use_dev_recv = false; all_rounds_unpacked_on_device = false; local_exchange_ok = false;
                        if(gizmo_controlled_stop_local_reason() == NULL) {gizmo_request_controlled_stop(90009001, "gx_pack_and_forward_particle_exchange: coherent receive staging copy failed", __FILE__, __LINE__, __FUNCTION__);}
                    } else if(stage_recv_pin || hybrid_recv_pin) {
                        /* Async H2D into d_rbuf on the default stream; tracked via unpack_done_event
                         * independently of the unpack callback return code. */
                        try {
                            const Kokkos::DefaultExecutionSpace exec;
                            using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                            if(stage_recv_pin) {
                                Kokkos::deep_copy(exec,
                                    Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(d_rbuf, (size_t)staged_total * rb),
                                    Kokkos::View<const char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_forward_mpi_bufs.pin_recv_buf, (size_t)staged_total * rb));
                            } else {
                                gx_hybrid_copy_h2d(exec, d_rbuf, g_forward_mpi_bufs.pin_xpmem_recv, s_fwd_recv_runs);
                            }
                            pin_recv_h2d_submitted = true;
                        } catch(...) {
                            try {gizmo_gpu_fence_device();}
                            catch(...) {
                                gizmo_fatal_hard_exit_reviewed(90009003,
                                    "gx_pack_and_forward_particle_exchange: pinned H2D recovery fence failed",
                                    __FILE__, __LINE__, __FUNCTION__);
                            }
                            use_dev_recv = false; all_rounds_unpacked_on_device = false; local_exchange_ok = false;
                            if(gizmo_controlled_stop_local_reason() == NULL) {gizmo_request_controlled_stop(90009001, "gx_pack_and_forward_particle_exchange: pinned H2D staging copy failed", __FILE__, __LINE__, __FUNCTION__);}
                        }
                    }
                }
                if(use_dev_recv && staged_total > 0) {
                    /* First-touch bulk prefetch of newly-reached ghost tail slots prevents
                     * 4-KiB demand XNACK page-fault storms on ROCm xnack+ (for BOTH compact
                     * and full-record device unpacks!) after host tail zeroing. */
                    if(!recv_target_slots && slot_base >= 0) {
                        static const void *s_pref_p = nullptr;
                        static const void *s_pref_c = nullptr;
                        static int s_pref_hw = 0;
                        if(s_pref_p != (const void *)P || s_pref_c != (const void *)CellP) {
                            s_pref_p = (const void *)P;
                            s_pref_c = (const void *)CellP;
                            s_pref_hw = 0;
                        }
                        int max_end = slot_base;
                        for(int t = 0; t < NTask; t++) {
                            if(round_recv_count[t] <= 0) {continue;}
                            const int e = slot_base + round_recv_disp[t] + round_recv_count[t];
                            if(e > max_end) {max_end = e;}
                        }
                        if(max_end > s_pref_hw) {
                            const int pref_lo = (s_pref_hw > slot_base) ? s_pref_hw : slot_base;
                            if(max_end > pref_lo) {
                                gpu_particles_arena_prefetch_range_to_device(pref_lo, max_end - pref_lo, 1);
                            }
                            s_pref_hw = max_end;
                        }
                    }
                    int unp_rc = -1;
                    try {
                        unp_rc = rec->unpack_device(d_recv_slots, d_rbuf, staged_total, rb, nullptr, -1);
                        if(unp_rc > 0 && piggyback_home && gpu_direct_elig) {
                            /* Same queue as unpack, and covered by the same receive-window event. */
                            gx_wire_home_extract(d_rbuf, d_recv_slots, staged_total, rb, home_off, slot_base,
                                                 g_ghost_home_dev, (int)total_recv_slots,
                                                 dev_home_fast_check ? g_gx_home_bad_dev : nullptr);
                            dev_home_written_slots += staged_total;
                            any_dev_home_round = true;
                        } else if(unp_rc > 0 && piggyback_home) {
                            begin_host_home();
                            for(int t = 0; t < NTask; t++) {
                                for(int k = 0; k < round_recv_count[t]; k++) {
                                    const char *wire_record = recv_rec + (size_t)(staged_disp[t] + k) * rb;
                                    const int dst_h = round_recv_disp[t] + k;
                                    if(recv_home_host) {memcpy(&recv_home_host[dst_h], wire_record + home_off, sizeof(int));}
                                    if(!host_home_set.empty()) {host_home_set[(size_t)dst_h] = 1;}
                                }
                            }
                            host_home_written_slots += staged_total;
                        }
                    } catch(...) {
                        unp_rc = -1;
                    }
                    /* A callback may have launched before reporting an error or stop. */
                    device_unpack_launched = (unp_rc != 0);
                    if(unp_rc < 0) {
                        all_rounds_unpacked_on_device = false;
                        local_exchange_ok = false;
                        if(gizmo_controlled_stop_local_reason() == NULL) {
                            gizmo_request_controlled_stop(90009001,
                                "gx_pack_and_forward_particle_exchange: device unpack failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                    } else if(unp_rc == 0 && rec->native_hydro) {
                        local_exchange_ok = false;
                        all_rounds_unpacked_on_device = false;
                        gizmo_request_controlled_stop(90009001, "native corridor receive declined device unpack",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    } else if(unp_rc == 0) {
                        if(pin_recv_h2d_submitted) {
                            try {Kokkos::DefaultExecutionSpace().fence("gx_fwd_pin_recv_fb");}
                            catch(...) {
                                gizmo_fatal_hard_exit_reviewed(90009003,
                                    "gx_pack_and_forward_particle_exchange: pinned H2D fallback fence failed",
                                    __FILE__, __LINE__, __FUNCTION__);
                            }
                            pin_recv_h2d_submitted = false;
                        }
                        all_rounds_unpacked_on_device = false;
                        begin_host_home();
                        const char *fb_buf = recv_rec ? recv_rec : (stage_recv_pin ? g_forward_mpi_bufs.pin_recv_buf : nullptr);
                        bool fallback_ready = (fb_buf != nullptr);
                        if(!fallback_ready) {
                            recv_rec = (char *) mymalloc("gx_fwd_rR_fb", (size_t)staged_total * rb);
                            fallback_ready = gizmo_gpu_copy_from_device_staged(recv_rec, d_rbuf, (size_t)staged_total * rb) != 0;
                            fb_buf = recv_rec;
                        }
                        if(fallback_ready) {
#ifdef _OPENMP
#pragma omp parallel if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, staged_total))
#endif
                            for(int t = 0; t < NTask; t++)
                            {
                                if(round_recv_count[t] <= 0) {continue;}
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                                for(int k = 0; k < round_recv_count[t]; k++)
                                {
                                    const char *src = fb_buf + (size_t) (staged_disp[t] + k) * rb;
                                    const int dst_h = round_recv_disp[t] + k;
                                    if(recv_home_host) {memcpy(&recv_home_host[dst_h], src + home_off, sizeof(int));}
                                    if(!host_home_set.empty()) {host_home_set[(size_t)dst_h] = 1;}
                                    const int dst_slot = recv_target_slots ? recv_target_slots[dst_h]
                                                                           : (slot_base + dst_h);
                                    rec->unpack(dst_slot, src);
                                }
                            }
                            if(staged_total > 0 && rec->write_field_mask) {particle_arena::note_host_write(rec->write_field_mask);}
                            if(piggyback_home) {host_home_written_slots += staged_total;}
                        } else {
                            local_exchange_ok = false;
                            gizmo_request_controlled_stop(90009001,
                                "gx_pack_and_forward_particle_exchange: D2H fallback failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                    } else if(gizmo_controlled_stop_local_reason() != NULL) {
                        all_rounds_unpacked_on_device = false;
                        local_exchange_ok = false;
                    }
                }
            } else {
                const char *hb = recv_rec ? recv_rec : (stage_recv_pin ? g_forward_mpi_bufs.pin_recv_buf : nullptr);
                if(staged_total > 0) {all_rounds_unpacked_on_device = false;}
                if(staged_total > 0 && hb != nullptr && local_exchange_ok) {
                    begin_host_home();
#ifdef _OPENMP
#pragma omp parallel if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, staged_total))
#endif
                    for(int t = 0; t < NTask; t++)
                    {
                        if(round_recv_count[t] <= 0) {continue;}
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
                        for(int k = 0; k < round_recv_count[t]; k++)
                        {
                            const char *src = hb + (size_t) (staged_disp[t] + k) * rb;
                            const int dst_h = round_recv_disp[t] + k;
                            if(recv_home_host) {memcpy(&recv_home_host[dst_h], src + home_off, sizeof(int));}
                            if(!host_home_set.empty()) {host_home_set[(size_t)dst_h] = 1;}
                            const int dst_slot = recv_target_slots ? recv_target_slots[dst_h]
                                                                   : (slot_base + dst_h);
                            rec->unpack(dst_slot, src);
                        }
                    }
                    if(staged_total > 0 && rec->write_field_mask) {particle_arena::note_host_write(rec->write_field_mask);}
                    if(piggyback_home) {host_home_written_slots += staged_total;}
                }
            }

            if(recv_rec) {myfree(recv_rec);}
            if(send_rec) {myfree(send_rec);}
            /* Keep the unpack (and any async pinned H2D) completion tracked until the receive buffer is reused. */
            if(device_unpack_launched || pin_recv_h2d_submitted) {
                if(device_unpack_launched && dev_home_fast_check && any_dev_home_round) {
                    try {
                        using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                        Kokkos::deep_copy(Kokkos::DefaultExecutionSpace(),
                            Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_gx_home_bad_pin, 1),
                            Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(g_gx_home_bad_dev, 1));
                    } catch(...) {
                        dev_home_fast_check = false;
                    }
                }
                if(!gizmo_gpu_is_host_backend() && wire_bufs) {
                    if(!wire_bufs->unpack_done_event) {wire_bufs->unpack_done_event = gizmo_gpu_stream_event_create();}
                    if(wire_bufs->unpack_done_event && gizmo_gpu_stream_event_record(wire_bufs->unpack_done_event) == 0) {
                        unpack_event_pending = true;
                        unpack_event_owner = wire_bufs;
                    } else {
                        if(wire_bufs->unpack_done_event) {
                            gizmo_gpu_stream_event_destroy(wire_bufs->unpack_done_event);
                            wire_bufs->unpack_done_event = nullptr;
                        }
                        try { gizmo_gpu_fence_device(); }
                        catch(...) {
                            gizmo_fatal_hard_exit_reviewed(90009003,
                                "gx_pack_and_forward_particle_exchange: device cleanup fence failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        all_rounds_unpacked_on_device = false;
                    }
                } else {
                    try { gizmo_gpu_fence_device(); }
                    catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "gx_pack_and_forward_particle_exchange: device cleanup fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                }
            }
            continue;
        }
        struct particle_data *send_P = (struct particle_data *) mymalloc("gx_fwd_sP",
            staging_slots * sizeof(struct particle_data));
        struct gas_cell_data *send_CellP = (struct gas_cell_data *) mymalloc("gx_fwd_sC",
            staging_slots * sizeof(struct gas_cell_data));

        /* Each slot is an independent copy into its own staging row, so every peer's run is shared out over the threads. */
#ifdef _OPENMP
#pragma omp parallel if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, staged))
#endif
        for(int t = 0; t < NTask; t++)
        {
            /* Only step into the list for a peer this round still has slots for:
               a run that finished in an earlier round would address past its end. */
            if(round_send_count[t] <= 0) {continue;}
            const int *home = send_home_idx + send_disp[t] + send_first(t);
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for(int k = 0; k < round_send_count[t]; k++)
            {
                const int j = home[k];
                const int off = round_send_disp[t] + k;
                /* A run that stopped early on its own guard leaves its remaining slots
                   unclaimed. Send them as zeros: the receiver counts them but no home
                   particle stands behind them, and staging is reused between rounds,
                   so carrying them as they lie would put stale bytes on the wire. */
                if(j < 0) {
                    memset(&send_P[off], 0, sizeof(struct particle_data));
                    memset(&send_CellP[off], 0, sizeof(struct gas_cell_data));
                    continue;
                }
                gx_pack_send_slot(P, CellP, j, &send_P[off], &send_CellP[off]);
            }
        }

        /* CellP is only exchanged when the simulation has any gas particles globally. With
           TotN_gas==0 (N-body / DM-only runs) CellP is allocated to size 0, so writing
           to dst_CellP would dereference out of bounds -- and no gas ghost can exist
           if no gas exists anywhere. */
        if(!recv_staged) {
            gizmo_mpi_alltoallv_p2p(send_P, round_send_count, round_send_disp,
                                    dst_P, round_recv_count, round_recv_disp,
                                    sizeof(struct particle_data), MPI_COMM_WORLD);
            if(All.TotN_gas > 0) {
                gizmo_mpi_alltoallv_p2p(send_CellP, round_send_count, round_send_disp,
                                        dst_CellP, round_recv_count, round_recv_disp,
                                        sizeof(struct gas_cell_data), MPI_COMM_WORLD);
            }
        } else {
            /* The round lands packed in host staging, one run per peer, and each run is copied to the slots
               its peer's run occupies in the delivered pool. */
            int staged_total = 0;
            for(int t = 0; t < NTask; t++) {staged_disp[t] = staged_total; staged_total += round_recv_count[t];}
            const size_t staged_slots = (size_t) (staged_total > 0 ? staged_total : 1);
            struct particle_data *recv_P = (struct particle_data *) mymalloc("gx_fwd_rP",
                staged_slots * sizeof(struct particle_data));
            struct gas_cell_data *recv_CellP = recv_cellp ? (struct gas_cell_data *) mymalloc("gx_fwd_rC",
                staged_slots * sizeof(struct gas_cell_data)) : NULL;
            gizmo_mpi_alltoallv_p2p(send_P, round_send_count, round_send_disp,
                                    recv_P, round_recv_count, staged_disp,
                                    sizeof(struct particle_data), MPI_COMM_WORLD);
            if(recv_cellp) {
                gizmo_mpi_alltoallv_p2p(send_CellP, round_send_count, round_send_disp,
                                        recv_CellP, round_recv_count, staged_disp,
                                        sizeof(struct gas_cell_data), MPI_COMM_WORLD);
            }
            /* Each thread copies its own contiguous share of every peer's run. */
#ifdef _OPENMP
#pragma omp parallel if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, staged_total))
#endif
            {
#ifdef _OPENMP
                const long n_shares = omp_get_num_threads(), share = omp_get_thread_num();
#else
                const long n_shares = 1, share = 0;
#endif
                for(int t = 0; t < NTask; t++) {
                    if(round_recv_count[t] <= 0) {continue;}
                    const long first = (round_recv_count[t] * share) / n_shares, last = (round_recv_count[t] * (share + 1)) / n_shares;
                    if(last <= first) {continue;}
                    memcpy(&dst_P[round_recv_disp[t] + first], &recv_P[staged_disp[t] + first], (size_t) (last - first) * sizeof(struct particle_data));
                    if(recv_cellp) {
                        memcpy(&dst_CellP[round_recv_disp[t] + first], &recv_CellP[staged_disp[t] + first], (size_t) (last - first) * sizeof(struct gas_cell_data));
                    }
                }
            }
            if(recv_CellP) {myfree(recv_CellP);}
            myfree(recv_P);
        }

        myfree(send_CellP);
        myfree(send_P);
    }

    if(staged_disp) {myfree(staged_disp);}
    const bool can_defer_unpack_sync = defer_unpack_sync && unpack_event_pending
        && unpack_event_owner && unpack_event_owner->unpack_done_event
        && local_exchange_ok && piggyback_home && total_recv_slots > 0
        && any_dev_home_round && !any_host_home_round
        && dev_home_fast_check && dev_home_written_slots == total_recv_slots
        && !gizmo_gpu_memory_is_host_coherent();
    if(can_defer_unpack_sync) {
        g_deferred_unpack_check_home_bad = true;
        ++g_ghost_mpi_buffers_in_use;
        __atomic_store_n(&g_deferred_unpack_owner, unpack_event_owner, __ATOMIC_RELEASE);
        unpack_event_pending = false;
    } else if(unpack_event_pending) {
        unpack_event_pending = false;
        if(!unpack_event_owner || !unpack_event_owner->unpack_done_event
           || gizmo_gpu_stream_event_sync(unpack_event_owner->unpack_done_event) != 0) {
            try {gizmo_gpu_fence_device();}
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003, "ghost import: final device cleanup fence failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            if(unpack_event_owner && unpack_event_owner->unpack_done_event) {
                gizmo_gpu_stream_event_destroy(unpack_event_owner->unpack_done_event);
                unpack_event_owner->unpack_done_event = nullptr;
            }
            local_exchange_ok = false;
            all_rounds_unpacked_on_device = false;
        }
    }
    myfree(round_recv_disp);
    myfree(round_recv_count);
    myfree(round_send_disp);
    myfree(round_send_count);
    if(piggyback_home && total_recv_slots > 0) {
        /* Provenance is validated together with the payload, before the caller publishes the pool:
           every received slot must carry an owner index, wherever its round was unpacked. */
        if(any_dev_home_round && any_host_home_round && local_exchange_ok) {
            /* Merge a mixed import in small slices so a fallback does not
             * allocate another full host provenance map. */
            constexpr int chunk = 32768;
            try {
                std::vector<int> home((size_t)std::min<long long>(chunk, total_recv_slots));
                for(long long base = 0; base < total_recv_slots; base += chunk) {
                    const int n = (int)std::min<long long>(chunk, total_recv_slots - base);
                    if(!gizmo_gpu_copy_from_device_staged(home.data(), g_ghost_home_dev + base, (size_t)n * sizeof(int))) {
                        local_exchange_ok = false;
                        break;
                    }
                    for(int k = 0; k < n; ++k) {
                        const bool from_dev = !host_home_set.empty() ? (host_home_set[(size_t)(base + k)] == 0)
                                                                     : (recv_home_host[base + k] == INT_MIN);
                        if(from_dev) {recv_home_host[base + k] = home[k];}
                    }
                }
            } catch(const std::bad_alloc &) {
                local_exchange_ok = false;
            }
        }
        long long holes = 0;
        if(can_defer_unpack_sync) {
            /* Deferred to gx_drain_deferred_unpack_event() before ghost_corridor_plan_build() vote. */
            holes = 0;
        } else if(local_exchange_ok && any_dev_home_round && !any_host_home_round) {
            if(dev_home_fast_check && dev_home_written_slots == total_recv_slots) {
                /* Every slot in [0, total_recv_slots) was covered disjointly and unpack_done_event
                 * has already synced both gx_wire_home_extract and the 4-byte bad-owner readback. */
                holes = (*g_gx_home_bad_pin != 0) ? 1 : 0;
                local_exchange_ok = gizmo_gpu_check_last_error("gx_validate_import_owners", (int)total_recv_slots) == 0;
            } else if(dev_home_sentinel_skipped) {
                /* Fast sentinel skip cannot fall back to a sign-only scan on unsentinelized HBM. */
                holes = 1;
            } else {
                const int *owners = g_ghost_home_dev;
                try {
                    Kokkos::parallel_reduce("gx_validate_import_owners",
                        Kokkos::RangePolicy<>(0, (int)total_recv_slots), KOKKOS_LAMBDA(int i, long long &bad) {
                            bad += owners[i] < 0;
                        }, holes);
                    local_exchange_ok = gizmo_gpu_check_last_error("gx_validate_import_owners", (int)total_recv_slots) == 0;
                } catch(...) {
                    local_exchange_ok = false;
                }
            }
        } else if(local_exchange_ok && any_host_home_round) {
            if(dev_home_sentinel_skipped && any_dev_home_round
               && (!dev_home_fast_check || dev_home_written_slots + host_home_written_slots != total_recv_slots
                   || *g_gx_home_bad_pin != 0)) {
                holes = 1;
            } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:holes) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, total_recv_slots))
#endif
                for(long long i = 0; i < total_recv_slots; i++) {holes += recv_home_host[i] < 0;}
            }
        } else if(local_exchange_ok) {
            holes = total_recv_slots;
        }
        if(holes != 0 || !local_exchange_ok) {
            if(local_exchange_ok) {
                printf("ghost_exchange: task %d received %lld ghost slots without a valid owner index\n", ThisTask, holes);
                fflush(stdout);
            }
            local_exchange_ok = false;
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009001, "gx_pack_and_forward_particle_exchange: import provenance incomplete",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        }
        g_ghost_home_dev_complete = (local_exchange_ok && any_dev_home_round && !any_host_home_round) ? 1 : 0;
        if(g_ghost_home_dev_complete) {g_gx_corridor_diag.win_ok++;}
    }
    if(piggyback_home && local_exchange_ok) {g_gx_corridor_diag.home_piggy++;}
    if(full_record && win_capable && all_window && local_exchange_ok) {g_gx_corridor_diag.fullrec_win_ok++;}
    if(unpacked_on_device_out) {*unpacked_on_device_out = (all_rounds_unpacked_on_device && local_exchange_ok) ? 1 : 0;}
    return local_exchange_ok ? 1 : 0;
}

/* struct gx_query_t is declared in core/proto.h (shared with GPU query builder in hydro/density_gpu.cc). */

/* gx_export_envelope_t (the sender->supply wire record) is declared in
 * mesh/neighbor_list.h: the device receiver traversal compiles in another
 * translation unit and consumes the same records. */

/* Walk-export routed producer — the discovery path for every spec that passes
 * gx_walk_export_eligible().  Sender: per local query mode_b_walk_and_export -> per-peer
 * NodeList -> fixed-size envelopes -> Alltoallv.  Receiver: mode_b_walk_from_start_nodes
 * (resume from the exported NodeList) -> gx_pair_accept_wrap_and_test (the ghost-exchange SSOT predicate)
 * -> the send set (which local pool slots go to which peer), which Steps 4-6 install from.
 * MODE-GENERIC (search_mode is passed through): this is the install target for both search
 * modes, so ONEWAY and SYMMETRIC discover on ONE substrate rather than two.
 *
 * COLLECTIVE-SAFE (C MPI buffers): every C allocation preceding a collective — the index
 * arrays before the Alltoall, the envelope buffers before the Alltoallv, the send set's growth
 * — is Allreduce-checked, so a NULL on ANY rank makes ALL ranks return the same status and
 * ranks never diverge across a collective.  NOT covered: the C++ containers
 * (ModeBExportSink, the per-peer envelope vectors) throw std::bad_alloc rank-locally rather
 * than returning NULL, so an allocation failure there aborts that rank instead of returning
 * a uniform status.  On GX_WALK_EXPORT_OK the send set is finished and holds the result; on
 * any other status it holds nothing and its marker is clear.
 *
 * THREADING (host): the sender-query loop and the received-envelope walk are both
 * `omp parallel for` — per-thread export sink and per-thread send buffers on the sender,
 * pre-sized per-envelope candidate slots on the receiver, so each thread writes only its own
 * index.  The walker's lazy node drift is the one shared mutation, each node drifted under its own lock
 * (tree_node_bring_current).  The candidates' drift is threaded over distinct particles
 * (gx_send_set_accept_rows), and so is the accept, each row compacting only its own list;
 * merge and send-set emission run serially, which keeps the resulting SET order-independent
 * and therefore deterministic across thread counts.
 *
 * MEMORY SHAPE: the threaded receiver materializes one candidate list per received envelope
 * before the accept pass.  That is bounded by the exported envelope volume, which is
 * measured sparse; a pathologically clustered geometry with very large tot_r would grow it,
 * so it is a known scaling watch-point rather than a fixed bound. */
/* RECEIVER_FAIL: some rank's receiver could not build its send set -- it could not
 * grow, or it met a state that has already requested its own stop, printed by the
 * rank that met it. */
enum { GX_WALK_EXPORT_OK = 0, GX_WALK_EXPORT_UNAVAILABLE = 1, GX_WALK_EXPORT_ALLOC_FAIL = 2,
       GX_WALK_EXPORT_RECEIVER_FAIL = 3 };
static constexpr int GX_FUSED_CTRL_MAX_TASKS = 256;

struct gx_walk_export_result {
    int *device_send_slots;
    int status;   /* a GX_WALK_EXPORT_* value, uniform across ranks */
    bool has_fused_recv_count;
    int fused_recv_count[GX_FUSED_CTRL_MAX_TASKS];
};

// The GPU receiver uses this dense slot map on large receives. The host
// receiver can use particle indices directly, whose order is the pool order.
static bool gx_prepare_dense_supply_pool()
{
    if(g_glt_cache.valid && g_glt_cache.NumPart_when_built == NumPart
       && g_glt_cache.identity_epoch_when_built == g_supply_identity_epoch) {
        g_glt_cache_hits++;
        return true;
    }
    g_glt_cache_misses++;
    if(g_glt_cache.valid) glt_cache_free();

    /* Reverse map j -> pool_pos (-1 if j is not in this build's pool). */
    size_t sz_jtop = (size_t)(NumPart > 0 ? NumPart : 1) * sizeof(int);
    int   *c_jtop  = (int *) malloc(sz_jtop);
    /* Where P[] lives in discrete device memory, the pool and the map are selected there: the host
     * selection reads Type and Mass of every particle record across the host-device link, twice,
     * and runs on every step whose decomposition changed the supply identity -- the large steps.
     * Same pool, same order, same map (gizmo_gpu_build_supply_pool); a decline builds on the host. */
    int   *c_pool  = NULL;
    int tmp_num_pool = (c_jtop && NumPart > 0)
        ? gizmo_gpu_build_supply_pool(NumPart, (int)GHOST_TYPE_ALL, &c_pool, c_jtop) : -1;
    const int pool_built_on_device = (tmp_num_pool >= 0);
    /* Copy the mymalloc selection into storage owned by the cache. */
    int *tmp_pool = NULL;
    if(!pool_built_on_device && c_jtop) {
        tmp_num_pool = build_sfc_supply_pool(P, NumPart, (int)GHOST_TYPE_ALL, &tmp_pool);
        c_pool = (int *) malloc((size_t)(tmp_num_pool > 0 ? tmp_num_pool : 1) * sizeof(int));
    }
    /* The send set's dedup marker, one byte per pool slot.  Zeroed here, once per
     * pool, and kept zero between calls by the send set itself. */
    unsigned char *c_mark = (unsigned char *) calloc((size_t)(tmp_num_pool > 0 ? tmp_num_pool : 1), 1);
    // Failure here leaves the sparse host receiver available.
    if(!c_pool || !c_jtop || !c_mark) {
        free(c_pool);
        free(c_jtop);
        free(c_mark);
        if(tmp_pool) {myfree(tmp_pool);}
        return false;
    }
    if(!pool_built_on_device) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, NumPart))
#endif
        for(int j = 0; j < NumPart; j++) c_jtop[j] = -1;
        if(tmp_num_pool > 0) memcpy(c_pool, tmp_pool, (size_t)tmp_num_pool * sizeof(int));
        /* The pool lists distinct particles, so each slot of the map is written by at most one entry. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, tmp_num_pool))
#endif
        for(int p = 0; p < tmp_num_pool; p++) {
            const int j = tmp_pool[p];
            if(j >= 0 && j < NumPart) {c_jtop[j] = p;}
        }

        /* Free the mymalloc temp. */
        if(tmp_pool) myfree(tmp_pool);
    }

    g_glt_cache.pool = c_pool;
    g_glt_cache.j_to_pool = c_jtop;
    g_glt_cache.mark = c_mark;
    g_glt_cache.num_pool = tmp_num_pool;
    g_glt_cache.NumPart_when_built = NumPart;
    g_glt_cache.identity_epoch_when_built = g_supply_identity_epoch;
    g_glt_cache.eligible_type_mask_when_built = GHOST_TYPE_ALL;
    g_glt_cache.build_seq = ++g_glt_cache_seq_counter;
    g_glt_cache.valid = 1;

    return true;
}

static void gx_walk_export_discover(
    const struct ghost_exchange_spec_t *spec,
    gx_query_t *&local_queries, const gx_query_t *device_queries, int n_local_queries,
    unsigned int supply_mask, int search_mode,
    struct ghost_send_set *send_set,
    struct gx_walk_export_result *res,
    bool allow_resident, long long known_global_queries, int allow_cold_probe = 1)
{
    const double walk_pro_t0 = MPI_Wtime();
    if(res) memset(res, 0, sizeof(*res));
    /* The walk searches with the SAME j-side reach the accept admits with.
     * The accept uses gx_policy_scaled_h = radius(j,policy) * j_radius_scale *
     * safety_factor, so both factors are folded here; the query side already
     * carries safety (queries are built as h*safety). Were the walk to search
     * with a smaller reach than the accept admits, it would silently discover
     * fewer pairs than the caller asked for -- which is why a safety factor
     * above 1 previously had to fall back to broadcast. */
    const double walker_j_reach_scale = spec->j_radius_scale * spec->safety_factor;
    /* (a) tree availability — collective all-or-none (a rank-local skip would deadlock the
     * envelope Alltoallv below / the caller's compare Allreduce).  When no source-reach map
     * build or stale-refresh is due and NTask <= GX_FUSED_CTRL_MAX_TASKS, fold tree/scratch
     * availability directly into the envelope-header Alltoall using a fixed stack buffer. */
    const bool fold_ok_all = (NTask > 1 && NTask <= GX_FUSED_CTRL_MAX_TASKS
                              && (search_mode == NGB_SEARCH_ONEWAY || !source_reach_map_build_is_due()));
    const bool tree_ok_local = (All.TreeNodeIndexBase > 0 && Nodes != NULL && Nextnode != NULL);
    if(!fold_ok_all) {
        int hdr_ok = 1;
        try {
            g_gx_corridor_scratch.env_hdr_s.resize(2 * (size_t)NTask);
            g_gx_corridor_scratch.env_hdr_r.resize(2 * (size_t)NTask);
        } catch(const std::bad_alloc &) {
            hdr_ok = 0;
        }
        int ok_local[2] = {tree_ok_local ? 1 : 0, hdr_ok};
        int ok_all[2] = {0, 0};
        MPI_Allreduce(ok_local, ok_all, 2, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(!ok_all[0]) { if(res) res->status = GX_WALK_EXPORT_UNAVAILABLE; return; }
        if(!ok_all[1]) { if(res) res->status = GX_WALK_EXPORT_ALLOC_FAIL; return; }
        if(search_mode != NGB_SEARCH_ONEWAY) {source_reach_map_build_if_due();}   /* collective; rank-uniform condition */
    }
    g_gx_corridor_diag.walk_pro += MPI_Wtime() - walk_pro_t0;
    const double gate_t0 = MPI_Wtime();   /* this discovery's own time */
    /* Cold-call probe: with no map yet and one buildable now, bound BOTH the sender walk
     * (before payload alloc/Alltoallv) and the receiver walk by the map's estimated cost.
     * Any rank exceeding probe_budget stops its walk and votes through the collective gate
     * below so every rank builds the map and retries once with allow_cold_probe=0. */
    const double probe_budget = (allow_cold_probe > 0 && search_mode != NGB_SEARCH_ONEWAY) ? source_reach_map_cold_budget() : -1.0;
    const auto probe_tp0 = std::chrono::steady_clock::now();
    auto gx_probe_elapsed = [probe_tp0]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - probe_tp0).count();
    };
    int probe_stopped = 0;

    /* (b) SENDER: build per-peer envelope lists (export is a byproduct of the walk).
     * THREADED, following the same shape the runner uses: the topleaf map is built once
     * and READ-ONLY during the walk (shared); each thread uses its own ModeBExportSink + its own
     * per-peer send buffers; the walker's node lazy-drift is race-safe (omp
     * per-node locks + release/acquire).  Each thread's per-peer buffers are copied directly
     * into sendbuf below (no intermediate merged vector).  The routed SET is unchanged
     * (order-independent bitmap); only per-peer envelope ORDER differs (D6: FP-reorder only).
     * Persistent thread-local scratch avoids 2*nthr*NTask (~14,336 at 1024 ranks) std::vector
     * heap alloc/free churn on every corridor call (including zero-query calls). */
    gx_drain_deferred_unpack_event();
    const double diag_sender_t0 = MPI_Wtime();
    int walk_alloc_ok = tree_ok_local ? 1 : 0;
    const ModeBTopleafMap *map_ptr = nullptr;
    const SourceReachSplitPrep *split_prep_ptr = nullptr;
    if(walk_alloc_ok && search_mode != NGB_SEARCH_ONEWAY) {
        source_reach_map_prepare();
    }
    const int nthr = n_local_queries == 0 ? 0 :
#ifdef _OPENMP
        (gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, n_local_queries) ? std::max(1, omp_get_max_threads()) : 1);
#else
        1;
#endif
    bool host_sender_used = false;
    static std::vector<std::vector<std::vector<struct gx_export_envelope_t>>> s_tsend;
    static std::vector<ModeBExportSink> s_tsink;
    static std::vector<std::vector<int>> s_tleaves;
    static int s_tsend_ntask = 0;
    auto gx_clear_and_trim_sender_scratch = [&]() {
        if(!host_sender_used || s_tsend_ntask != NTask) {return;}
        size_t cap_bytes = 0;
        for(size_t th = 0; th < (size_t)nthr; th++) {
            for(size_t t = 0; t < s_tsend[th].size(); t++) {
                cap_bytes += s_tsend[th][t].capacity() * sizeof(struct gx_export_envelope_t);
                s_tsend[th][t].clear();
            }
        }
        for(size_t th = 0; th < (size_t)nthr; th++) {
            for(size_t t = 0; t < s_tsink[th].nodes_per_peer.size(); t++) {
                cap_bytes += s_tsink[th].nodes_per_peer[t].capacity() * sizeof(int);
            }
            s_tsink[th].clear_all();
            cap_bytes += s_tsink[th].touched_peers.capacity() * sizeof(int);
        }
        for(size_t th = 0; th < (size_t)nthr; th++) {
            cap_bytes += s_tleaves[th].capacity() * sizeof(int);
            s_tleaves[th].clear();
        }
        if(cap_bytes > 64ULL * 1024ULL * 1024ULL) {
            for(size_t th = 0; th < s_tsend.size(); th++) {
                for(size_t t = 0; t < s_tsend[th].size(); t++) {
                    std::vector<struct gx_export_envelope_t>().swap(s_tsend[th][t]);
                }
            }
            for(size_t th = 0; th < s_tsink.size(); th++) {
                for(size_t t = 0; t < s_tsink[th].nodes_per_peer.size(); t++) {
                    std::vector<int>().swap(s_tsink[th].nodes_per_peer[t]);
                }
                std::vector<int>().swap(s_tsink[th].touched_peers);
            }
            for(size_t th = 0; th < s_tleaves.size(); th++) {
                std::vector<int>().swap(s_tleaves[th]);
            }
        }
    };
    auto prepare_host_sender = [&]() {
        if(!walk_alloc_ok || n_local_queries == 0) {return;}
        host_sender_used = true;
        if((int)s_tsend.size() >= nthr && s_tsend_ntask == NTask) {return;}
        try {
            if(s_tsend_ntask != NTask) {s_tsend.clear(); s_tsink.clear(); s_tleaves.clear();}
            s_tsend.resize((size_t)nthr, std::vector<std::vector<gx_export_envelope_t>>((size_t)NTask));
            s_tsink.resize((size_t)nthr);
            s_tleaves.resize((size_t)nthr);
            for(int th = 0; th < nthr; th++) {s_tsink[(size_t)th].ensure_size(NTask);}
            s_tsend_ntask = NTask;
        } catch(const std::bad_alloc &) {
            s_tsend_ntask = -1;
            walk_alloc_ok = 0;
        }
    };
    auto &tsend = s_tsend;
    struct gx_walk_export_device_result device_sender_result{};
    int device_sender_done = 0;
    bool hybrid_gpu_in_window = false;
    GizmoLetMpiWindows envelope_windows{};
    const bool symmetric_gpu_receiver = search_mode == NGB_SEARCH_SYMMETRIC && !gizmo_gpu_memory_is_host_coherent();
    const bool envelope_direct = allow_resident && res && symmetric_gpu_receiver && NTask <= (1 << 16)
        && GizmoRanksPerGpu > 0 && GizmoRanksPerGpu <= 2;
    const bool discrete_hbm_sender = gizmo_particle_storage_device_reads_in_place()
        && !gizmo_gpu_is_host_backend() && !gizmo_gpu_memory_is_host_coherent();
    const bool vol_probe_armed = allow_cold_probe && search_mode != NGB_SEARCH_ONEWAY && source_reach_map_can_build_now();
    const bool srm_gpu_ready = walk_alloc_ok && (search_mode == NGB_SEARCH_SYMMETRIC)
        && source_reach_map_is_valid_for_gpu_sender(supply_mask, walker_j_reach_scale);
    const bool srm_work_ok = walk_alloc_ok && gx_sender_admit_discrete_hbm_sym(n_local_queries, supply_mask, walker_j_reach_scale);
    const bool flat_sym_ok = walk_alloc_ok && !vol_probe_armed && (search_mode == NGB_SEARCH_SYMMETRIC)
        && gx_sender_admit_flat_sym(n_local_queries);
    const bool try_gpu_sender = walk_alloc_ok && probe_budget <= 0.0 &&
        ((discrete_hbm_sender && symmetric_gpu_receiver && n_local_queries > 0
          && ((srm_gpu_ready && srm_work_ok) || flat_sym_ok))
         || (n_local_queries >= GX_SENDER_MIN_QUERIES && (long long)n_local_queries * 16 >= NTopnodes));
    const bool sender_window = (try_gpu_sender || (n_local_queries == 0 && walk_alloc_ok && probe_budget <= 0.0))
        && envelope_direct && gizmo_gpu_let_mpi_windows(&envelope_windows);
    constexpr size_t window_envelopes = GIZMO_LET_WINDOW_BYTES / sizeof(gx_export_envelope_t);
    if(try_gpu_sender) {
        const int ds = gx_device_sender_walk(device_queries ? device_queries : local_queries, n_local_queries,
                                             supply_mask, search_mode, spec->radius_policy, walker_j_reach_scale, 1.0,
                                             &device_sender_result, device_queries != nullptr,
                                             sender_window ? reinterpret_cast<gx_export_envelope_t *>(envelope_windows.send[0]) : nullptr,
                                             window_envelopes, flat_sym_ok);
        if(ds == GX_SENDER_COMPLETED) {
            g_gx_corridor_diag.gpu_sender_ok++;
            if(device_sender_result.used_flat_sym) {g_gx_corridor_diag.gpu_sender_flat_ok++;}
            g_gx_corridor_diag.sender_retry += device_sender_result.retry_queries;
            g_gx_corridor_diag.sender_retry_reach += device_sender_result.retry_reach_queries;
            g_gx_corridor_diag.fb3_indexed_rows += device_sender_result.fb3_indexed_rows;
            for(int r = 0; r < 4; ++r) {g_gx_corridor_diag.fb3_reasons[r] += device_sender_result.fb3_reasons[r];}
            g_gx_corridor_diag.sender_captured_envelopes += device_sender_result.captured_envelopes;
            g_gx_corridor_diag.sender_capture_overflows += device_sender_result.capture_overflow;
            device_sender_done = 1;
            if(device_sender_result.fallback_queries_pin != nullptr || device_sender_result.fallback_pin != nullptr) {
                prepare_host_sender();
                g_gx_corridor_diag.gpu_sender_fb_q += device_sender_result.fallback_queries;
                if(device_sender_result.envelopes_device != nullptr && envelope_windows.send[1] != nullptr) {
                    /* Hybrid GPU-direct path: keep GPU-emitted envelopes resident in send[0] and
                     * walk only the compacted fallback_queries_pin[0..fallback_queries) rows
                     * (or masked fallback_pin[qi] rows on OOM) on host, then splice into send[1]. */
                    hybrid_gpu_in_window = true;
                } else if(device_sender_result.envelopes_device != nullptr) {
                    /* Fail-closed: envelopes live on device without a second window slab; stage to host. */
                    const long tot_gpu = device_sender_result.n_envelopes;
                    if(tot_gpu > 0) {
                        try {
                            std::vector<struct gx_export_envelope_t> gpu_h((size_t)tot_gpu);
                            if(!gizmo_gpu_copy_from_device_staged(gpu_h.data(), device_sender_result.envelopes_device,
                                                                  (size_t)tot_gpu * sizeof(gx_export_envelope_t))) {
                                walk_alloc_ok = 0;
                            } else {
                                for(int peer = 0; walk_alloc_ok && peer < NTask; peer++) {
                                    const int count = device_sender_result.send_counts_pin[peer];
                                    if(peer == ThisTask || count <= 0) continue;
                                    std::vector<struct gx_export_envelope_t> &dst = tsend[0][(size_t)peer];
                                    dst.reserve(dst.size() + (size_t)count);
                                    const struct gx_export_envelope_t *src = gpu_h.data() +
                                        device_sender_result.send_displs_pin[peer];
                                    for(int k = 0; k < count; k++) dst.push_back(src[k]);
                                }
                            }
                        } catch(const std::bad_alloc &) {
                            walk_alloc_ok = 0;
                        }
                    }
                } else if(device_sender_result.envelopes_pin != nullptr) {
                    try {
                        for(int peer = 0; walk_alloc_ok && peer < NTask; peer++) {
                            const int count = device_sender_result.send_counts_pin[peer];
                            if(peer == ThisTask || count <= 0) continue;
                            std::vector<struct gx_export_envelope_t> &dst = tsend[0][(size_t)peer];
                            dst.reserve(dst.size() + (size_t)count);
                            const struct gx_export_envelope_t *src = device_sender_result.envelopes_pin +
                                device_sender_result.send_displs_pin[peer];
                            for(int k = 0; k < count; k++) dst.push_back(src[k]);
                        }
                    } catch(const std::bad_alloc &) {
                        walk_alloc_ok = 0;
                    }
                } else if(device_sender_result.n_envelopes > 0) {
                    walk_alloc_ok = 0;
                }
            }
        } else if(ds == GX_SENDER_FAILED) {
            walk_alloc_ok = 0;
            gizmo_request_controlled_stop(90001024, "gx_device_sender_walk: malformed tree or invalid device traversal",
                                          __FILE__, __LINE__, __FUNCTION__);
        } else if(ds == GX_SENDER_DECLINED) {
            g_gx_corridor_diag.gpu_sender_declined++;
            g_gx_corridor_diag.sender_declines[device_sender_result.decline_reason]++;
        }
    }
    const bool frontier_probe = !gizmo_gpu_memory_is_host_coherent();
    const long long vol_env_limit = vol_probe_armed
        ? ((frontier_probe ? (probe_budget > 0.0 ? (64LL << 20) : (256LL << 20)) : (1024LL << 20))
           / (long long)sizeof(struct gx_export_envelope_t))
        : LLONG_MAX;
    std::atomic<long long> vol_env_accum(0);
    const bool device_has_fallback = device_sender_done &&
        (device_sender_result.fallback_queries_pin != nullptr || device_sender_result.fallback_pin != nullptr);
    const bool compact_fb_walk = device_sender_done && (device_sender_result.fallback_queries_pin != nullptr);
    const bool need_cpu_walk = !device_sender_done || device_has_fallback;
    if(need_cpu_walk) {
        prepare_host_sender();
        if(!compact_fb_walk && walk_alloc_ok && n_local_queries > 0 && device_queries && !local_queries) {
            const size_t bytes = (size_t)n_local_queries * sizeof(gx_query_t);
            local_queries = (gx_query_t *)malloc(bytes);
            walk_alloc_ok = local_queries && gizmo_gpu_copy_from_device_staged(local_queries, device_queries, bytes);
            if(!walk_alloc_ok && local_queries) {free(local_queries); local_queries = nullptr;}
        }
    }
    const gx_query_t *walk_queries = compact_fb_walk ? device_sender_result.fallback_queries_pin : local_queries;
    const int n_walk_queries = compact_fb_walk ? device_sender_result.fallback_queries : n_local_queries;
    if(walk_alloc_ok && need_cpu_walk && n_walk_queries > 0 && walk_queries != nullptr) {
        try {
            map_ptr = &mode_b_topleaf_map_current();
        } catch(const std::bad_alloc &) {
            walk_alloc_ok = 0;
            map_ptr = nullptr;
        }
    }
    if(walk_alloc_ok && need_cpu_walk && map_ptr && n_walk_queries > 0 && walk_queries != nullptr) {
        /* Build CPU split_prep only on host fallback (GPU sender computes remote bounds on GPU). */
        try {
            if(search_mode != NGB_SEARCH_ONEWAY &&
               (source_reach_map_split_prep_is_cached(supply_mask, walker_j_reach_scale) ||
                (n_walk_queries >= 4096 && (long long) n_walk_queries * 16LL >= (long long) NTopleaves))) {
                const SourceReachSplitPrep &cached = source_reach_map_get_split_prep(supply_mask, walker_j_reach_scale);
                if(cached.valid) {split_prep_ptr = &cached;}
            }
        } catch(const std::bad_alloc &) {
            split_prep_ptr = nullptr;
        }
        if(gpu_gravity_tree_slabs_are_raw_ipc()) {mode_b_host_tree_ensure_for_host_fallback();}
        else {mode_b_host_tree_ensure_for_host_fallback_if_worth(device_sender_done ? 0 : (long)n_local_queries);}
        if(!mode_b_host_tree_view_if_ready() && gpu_top_bounds_async_is_pending()) {gpu_top_bounds_drain_async();}
        const ModeBTopleafMap &map = *map_ptr;
        auto &tsink = s_tsink;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) num_threads(nthr) if(nthr > 1 && n_walk_queries > 1)
#endif
        for(int qi = 0; qi < n_walk_queries; qi++) {
            if((vol_probe_armed || probe_budget > 0.0) && __atomic_load_n(&probe_stopped, __ATOMIC_RELAXED)) {continue;}
            if(!__atomic_load_n(&walk_alloc_ok, __ATOMIC_RELAXED)) {continue;}
            if(!compact_fb_walk && device_sender_done && device_sender_result.fallback_pin && !device_sender_result.fallback_pin[qi]) {continue;}
            if(probe_budget > 0.0 && (qi & 63) == 0 && gx_probe_elapsed() > probe_budget) {
                int running = 0;
                /* Keep a concurrent volume stop (2) for the collective gate. */
                __atomic_compare_exchange_n(&probe_stopped, &running, 1, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
                continue;
            }
            try {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                ModeBExportSink &sink = tsink[(size_t)tid];
                sink.clear_all();
                if(split_prep_ptr && split_prep_ptr->valid) {
                    mode_b_walk_and_export_split(walk_queries[qi].pos, walk_queries[qi].h,
                                                 supply_mask, search_mode, spec->radius_policy,
                                                 map, *split_prep_ptr, s_tleaves[(size_t)tid], sink, walker_j_reach_scale);
                } else {
                    mode_b_walk_and_export(walk_queries[qi].pos, walk_queries[qi].h,
                                           supply_mask, search_mode, spec->radius_policy,
                                           /*cand_out=*/NULL, map, sink, walker_j_reach_scale);
                }
                if(vol_probe_armed) {
                    long long added = 0;
                    for(int t : sink.sorted_touched_peers()) {
                        if(t == ThisTask) continue;
                        const long nn = (long)sink.nodes_per_peer[t].size();
                        added += (nn + NODELISTLENGTH - 1) / NODELISTLENGTH;
                    }
                    if(added > 0 &&
                       vol_env_accum.fetch_add(added, std::memory_order_relaxed) + added > vol_env_limit) {
                        __atomic_store_n(&probe_stopped, 2, __ATOMIC_RELAXED);
                        continue;
                    }
                }
                for(int t : sink.sorted_touched_peers()) {
                    if(t == ThisTask) continue;
                    long nn = (long)sink.nodes_per_peer[t].size();
                    const std::vector<int> &nl = sink.nodes_per_peer[t];
                    for(long base = 0; base < nn; base += NODELISTLENGTH) {
                        struct gx_export_envelope_t e;
                        e.pos[0] = walk_queries[qi].pos[0];
                        e.pos[1] = walk_queries[qi].pos[1];
                        e.pos[2] = walk_queries[qi].pos[2];
                        e.h = walk_queries[qi].h;
                        e.n_nodes = (int)((nn - base < NODELISTLENGTH) ? (nn - base) : NODELISTLENGTH);
                        for(int k = 0; k < e.n_nodes; k++) e.nodes[k] = nl[base + k];
                        e._pad = 0;
                        tsend[(size_t)tid][(size_t)t].push_back(e);
                    }
                }
            } catch(const std::bad_alloc &) {
                __atomic_store_n(&walk_alloc_ok, 0, __ATOMIC_RELAXED);
            }
        }
    }
    bool hybrid_direct_ok = false;
    if(hybrid_gpu_in_window && walk_alloc_ok && !probe_stopped) {
        const long tot_gpu = device_sender_result.n_envelopes;
        long tot_fb = 0;
        bool fb_counts_ok = true;
        std::vector<int> fb_sc, fb_sd, merged_sc, merged_sd;
        try {
            fb_sc.assign((size_t)NTask, 0);
            fb_sd.assign((size_t)NTask, 0);
            merged_sc.assign((size_t)NTask, 0);
            merged_sd.assign((size_t)NTask, 0);
            for(int t = 0; t < NTask; ++t) {
                long n = 0;
                for(int th = 0; th < nthr; ++th) {n += (long)tsend[(size_t)th][(size_t)t].size();}
                if(n > INT_MAX || tot_fb > LONG_MAX - n) {fb_counts_ok = false; break;}
                fb_sc[(size_t)t] = (int)n;
                fb_sd[(size_t)t] = (int)tot_fb;
                tot_fb += n;
            }
            if(fb_counts_ok && tot_fb == 0) {
                hybrid_direct_ok = true;
                g_gx_corridor_diag.hybrid_direct_ok++;
            } else if(fb_counts_ok && tot_fb > 0 && tot_gpu >= 0
                      && (uint64_t)tot_gpu + (uint64_t)tot_fb <= window_envelopes
                      && tot_gpu + tot_fb <= INT_MAX) {
                long cursor = 0;
                for(int t = 0; t < NTask; ++t) {
                    const long m = (long)device_sender_result.send_counts_pin[t] + (long)fb_sc[(size_t)t];
                    if(m > INT_MAX || cursor > INT_MAX - m) {fb_counts_ok = false; break;}
                    merged_sc[(size_t)t] = (int)m;
                    merged_sd[(size_t)t] = (int)cursor;
                    cursor += m;
                }
                if(fb_counts_ok) {
                    std::vector<struct gx_export_envelope_t> fb_flat((size_t)tot_fb);
                    for(int t = 0; t < NTask; ++t) {
                        if(fb_sc[(size_t)t] <= 0) {continue;}
                        size_t dst = (size_t)fb_sd[(size_t)t];
                        for(int th = 0; th < nthr; ++th) {
                            const auto &v = tsend[(size_t)th][(size_t)t];
                            if(!v.empty()) {
                                memcpy(fb_flat.data() + dst, v.data(), v.size() * sizeof(gx_export_envelope_t));
                                dst += v.size();
                            }
                        }
                    }
                    auto *dst_win = reinterpret_cast<gx_export_envelope_t *>(envelope_windows.send[1]);
                    if(gx_device_sender_merge_hybrid_window(device_sender_result.envelopes_device, dst_win,
                                                            device_sender_result.send_counts_pin,
                                                            device_sender_result.send_displs_pin,
                                                            fb_flat.data(), fb_sc.data(), fb_sd.data(),
                                                            merged_sd.data(), NTask, tot_gpu, tot_fb,
                                                            (long)window_envelopes, tot_gpu)) {
                        device_sender_result.envelopes_device = dst_win;
                        device_sender_result.n_envelopes = tot_gpu + tot_fb;
                        memcpy(device_sender_result.send_counts_pin, merged_sc.data(), (size_t)NTask * sizeof(int));
                        memcpy(device_sender_result.send_displs_pin, merged_sd.data(), (size_t)NTask * sizeof(int));
                        hybrid_direct_ok = true;
                        g_gx_corridor_diag.hybrid_direct_ok++;
                    }
                }
            }
        } catch(const std::bad_alloc &) {
            hybrid_direct_ok = false;
        }
        if(!hybrid_direct_ok && tot_gpu > 0) {
            /* Fail-closed fallback: pull GPU-emitted envelopes from send[0] into host tsend[0]. */
            try {
                std::vector<struct gx_export_envelope_t> gpu_host((size_t)tot_gpu);
                if(!gizmo_gpu_copy_from_device_staged(gpu_host.data(), device_sender_result.envelopes_device,
                                                      (size_t)tot_gpu * sizeof(gx_export_envelope_t))) {
                    walk_alloc_ok = 0;
                } else {
                    for(int peer = 0; peer < NTask; ++peer) {
                        const int count = device_sender_result.send_counts_pin[peer];
                        if(peer == ThisTask || count <= 0) {continue;}
                        auto &dst = tsend[0][(size_t)peer];
                        dst.reserve(dst.size() + (size_t)count);
                        const auto *src = gpu_host.data() + device_sender_result.send_displs_pin[peer];
                        dst.insert(dst.end(), src, src + count);
                    }
                }
            } catch(const std::bad_alloc &) {
                walk_alloc_ok = 0;
            }
        }
    }
    g_gx_corridor_diag.sender_walk += MPI_Wtime() - diag_sender_t0;

    /* (c) EXCHANGE: counts Alltoall + typed Alltoallv of fixed-size envelopes. */
    GxCorridorScratch &scratch = g_gx_corridor_scratch;
    int *sc = nullptr, *sd = nullptr, *rc = nullptr, *rd = nullptr;
    try {
        scratch.sc.resize((size_t)NTask); scratch.sd.resize((size_t)NTask);
        scratch.rc.resize((size_t)NTask); scratch.rd.resize((size_t)NTask);
        sc = scratch.sc.data(); sd = scratch.sd.data();
        rc = scratch.rc.data(); rd = scratch.rd.data();
    } catch(const std::bad_alloc &) {
        sc = sd = rc = rd = nullptr;
    }
    const double env_prep_t0 = MPI_Wtime();
    const bool direct_device_send = device_sender_done
        && (!device_has_fallback || hybrid_direct_ok);
    /* Keep two int words per peer. The second word is -2 on unavailable tree,
     * zero on scratch failure, -1 for the ordinary agreement, and max_peer_send + 1
     * when the sender and receive capacity have both been secured. */
    const int a_ok_local = (tree_ok_local && walk_alloc_ok && sc && sd && rc && rd) ? 1 : 0;
    /* Per-peer counts are bounded by this rank's query set, but the prefix sums and
     * totals are not: the typed Alltoallv below consumes int displacements, so a value
     * past INT_MAX cannot be represented and would wrap into a NEGATIVE displacement,
     * making the memcpy that fills sendbuf an out-of-bounds write before MPI is ever
     * reached.  Same failure mode, and the same collective treatment, as the Step-4
     * transport guard: detect before mutating anything, agree across ranks, and report
     * a uniform status rather than truncating. */
    long tot_s = 0, tot_r = 0;
    long tot_s_pre = 0;
    [[maybe_unused]] bool tot_s_pre_ok = true;
    int env_range_ok = 1;
    if(a_ok_local && direct_device_send) {
        for(int t = 0; t < NTask; t++) {
            sc[t] = device_sender_result.send_counts_pin[t];
            sd[t] = device_sender_result.send_displs_pin[t];
            if(sc[t] < 0 || sd[t] < 0 || (long)sd[t] + sc[t] > INT_MAX) env_range_ok = 0;
        }
        tot_s = device_sender_result.n_envelopes;
        tot_s_pre = tot_s;
    } else if(a_ok_local) {
        for(int t = 0; t < NTask; t++) {
            long n = 0;
            for(int th = 0; th < nthr; th++) n += (long)tsend[th][t].size();
            if(n > INT_MAX) { env_range_ok = 0; n = 0; }
            sc[t] = (int)n;
            if(tot_s_pre <= INT_MAX - n) {tot_s_pre += n;}
            else {tot_s_pre_ok = false;}
        }
    }
    int env_admission = !tree_ok_local ? -2 : (a_ok_local ? -1 : 0);
    if(a_ok_local && envelope_direct && env_range_ok && !probe_stopped
       && probe_budget <= 0.0 && !vol_probe_armed && sc[ThisTask] == 0) {
        const int max_peer_send = *std::max_element(sc, sc + NTask);
#if defined(KOKKOS_ENABLE_CUDA)
        const bool host_sender_admit = (max_peer_send == 0);
#else
        const bool host_sender_admit = tot_s_pre_ok && ((uint64_t)tot_s_pre <= window_envelopes);
#endif
        const bool send_ready = direct_device_send
            ? (tot_s == 0 || (device_sender_result.envelopes_device
                            && (uint64_t)tot_s <= window_envelopes))
            : host_sender_admit;
        if(send_ready && (size_t)max_peer_send <= window_envelopes
#if defined(KOKKOS_ENABLE_CUDA)
           && sender_window
#else
           && (sender_window || gizmo_gpu_let_mpi_windows(&envelope_windows))
#endif
          ) {
            try {
                /* Reserve host send/receive staging before voting so agreed ranks never fail allocation. */
                scratch.recvbuf.reserve(GX_RECV_HBM_SOA_MIN_ENVELOPES);
                if(!direct_device_send) {scratch.sendbuf.reserve((size_t)std::max(1L, tot_s_pre));}
                env_admission = max_peer_send + 1;
            } catch(const std::bad_alloc &) {
                /* The normal agreement can still admit the exact local sizes. */
            }
        }
    }
    /* Overlap device-envelope send D2H (small <=128 KiB pinned OR >128 KiB intra-node XPMEM hybrid)
     * underneath MPI_Alltoall(hs, 2, ...), then drain immediately after MPI_Alltoall BEFORE any
     * abort/release/recursive-retry path can touch device_sender_result or pin_xpmem_send. */
    const bool discrete_env_pin = !gizmo_gpu_memory_is_host_coherent() && !gizmo_gpu_is_host_backend();
    const size_t env_send_bytes_pre = (a_ok_local && direct_device_send && env_range_ok && tot_s > 0)
        ? (size_t)tot_s * sizeof(struct gx_export_envelope_t) : 0;
    static std::vector<int> s_env_pin_sdisp, s_env_pin_rdisp;
    static std::vector<GxHybridCopyRun> s_env_send_runs, s_env_recv_runs;
    bool stage_env_send_pin = false;
    bool hybrid_env_send_pin = false;
    bool env_send_d2h_submitted = false;
    if(discrete_env_pin && a_ok_local && direct_device_send && env_range_ok && !probe_stopped
       && device_sender_result.envelopes_device && tot_s > 0) {
        const size_t esz = sizeof(struct gx_export_envelope_t);
        if(env_send_bytes_pre <= GX_PLAN_HOST_STAGE_MAX_BYTES
           && gx_ensure_pin_small(g_forward_mpi_bufs.pin_send_buf, g_forward_mpi_bufs.pin_send_cap,
                                  env_send_bytes_pre, "gx_env_pin_send") != 0) {
            try {
                const Kokkos::DefaultExecutionSpace env_exec;
                using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                Kokkos::deep_copy(env_exec,
                    Kokkos::View<char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_forward_mpi_bufs.pin_send_buf, env_send_bytes_pre),
                    Kokkos::View<const char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(
                        reinterpret_cast<const char *>(device_sender_result.envelopes_device), env_send_bytes_pre));
                stage_env_send_pin = true;
                env_send_d2h_submitted = true;
            } catch(...) {
                try {gizmo_gpu_fence_device();}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "gx_walk_export_discover: pre-Alltoall pinned envelope send staging recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                stage_env_send_pin = false;
            }
        } else if(env_send_bytes_pre > GX_PLAN_HOST_STAGE_MAX_BYTES && gizmo_use_intranode_xpmem_pin()) {
            try {
                s_env_pin_sdisp.assign((size_t)NTask, -1);
                s_env_send_runs.clear();
                int pin_slots = 0;
                for(int t = 0; t < NTask; ++t) {
                    if(sc[t] <= 0 || !gizmo_peer_is_same_node(t)) {continue;}
                    s_env_pin_sdisp[(size_t)t] = pin_slots;
                    gx_hybrid_append_run(s_env_send_runs, (size_t)sd[t] * esz,
                                         (size_t)pin_slots * esz, (size_t)sc[t] * esz);
                    pin_slots += sc[t];
                }
                const size_t sb = (size_t)pin_slots * esz;
                if(sb > 0 && sb <= GX_PLAN_FORWARD_XPMEM_CAP_BYTES
                   && gx_ensure_pin_fixed(g_forward_mpi_bufs.pin_xpmem_send,
                                          g_forward_mpi_bufs.pin_xpmem_send_cap,
                                          sb, GX_PLAN_FORWARD_XPMEM_CAP_BYTES, "gx_fwd_xpmem_send") != 0) {
                    const Kokkos::DefaultExecutionSpace env_exec;
                    gx_hybrid_copy_d2h(env_exec, g_forward_mpi_bufs.pin_xpmem_send,
                                       reinterpret_cast<const char *>(device_sender_result.envelopes_device),
                                       s_env_send_runs);
                    hybrid_env_send_pin = true;
                    env_send_d2h_submitted = true;
                }
            } catch(...) {
                try {gizmo_gpu_fence_device();}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "gx_walk_export_discover: pre-Alltoall hybrid envelope send staging recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                hybrid_env_send_pin = false;
            }
        }
    }
    bool agreed_envelope_window = true;
    {
        int stack_hs[2 * GX_FUSED_CTRL_MAX_TASKS];
        int stack_hr[2 * GX_FUSED_CTRL_MAX_TASKS];
        int *hs = fold_ok_all ? stack_hs : scratch.env_hdr_s.data();
        int *hr = fold_ok_all ? stack_hr : scratch.env_hdr_r.data();
        for(int t = 0; t < NTask; t++) {
            hs[2 * (size_t)t] = a_ok_local ? sc[t] : 0;
            hs[2 * (size_t)t + 1] = env_admission;
        }
        OTH_SPLIT_START();   /* the sender walk and send buffers are ready */
        MPI_Alltoall(hs, 2, MPI_INT, hr, 2, MPI_INT, MPI_COMM_WORLD);
        if(env_send_d2h_submitted) {
            env_send_d2h_submitted = false;
            try {
                Kokkos::DefaultExecutionSpace{}.fence("gx_env_pin_send_ready");
            } catch(...) {
                try {gizmo_gpu_fence_device();}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "gx_walk_export_discover: pinned envelope send staging recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                stage_env_send_pin = false;
                hybrid_env_send_pin = false;
            }
        }
        int tree_ok_all = 1;
        int a_ok_all = 1;
        long long recv_bound = 0;
        for(int t = 0; t < NTask; t++) {
            const int admission = hr[2 * (size_t)t + 1];
            if(admission == -2) {tree_ok_all = 0;}
            if(admission == 0 || admission == -2) {a_ok_all = 0;}
            agreed_envelope_window &= admission > 0;
            if(admission > 0) {recv_bound += admission - 1;}
        }
        /* The sum of sender maxima bounds every incoming column, and each
         * rank receives the same maxima. An inconclusive bound uses the exact
         * rank-local range/probe/allocation vote below. */
        agreed_envelope_window &= recv_bound <= (long long)window_envelopes;
        if(!tree_ok_all || !a_ok_all) {
            gx_clear_and_trim_sender_scratch();
            gx_device_sender_result_release(&device_sender_result);
            scratch.trim_if_large();
            if(res) res->status = !tree_ok_all ? GX_WALK_EXPORT_UNAVAILABLE : GX_WALK_EXPORT_ALLOC_FAIL;
            return;
        }
        for(int t = 0; t < NTask; t++) {rc[t] = hr[2 * (size_t)t];}
    }
    for(int t = 0; t < NTask; t++) {
        if(!direct_device_send && tot_s <= INT_MAX) sd[t] = (int)tot_s;
        else if(!direct_device_send) { sd[t] = 0; env_range_ok = 0; }
        if(tot_r <= INT_MAX) rd[t] = (int)tot_r; else { rd[t] = 0; env_range_ok = 0; }
        if(!direct_device_send) tot_s += sc[t];
        tot_r += rc[t];
    }
    if(tot_s > INT_MAX || tot_r > INT_MAX) env_range_ok = 0;
    /* Cold-probe envelope-flood abort BEFORE payload malloc and MPI_Alltoallv: on Step 0 (or any
     * unmapped symmetric call with cold probe armed), the sender walk can finish within the time
     * budget while queueing tens/hundreds of millions of unmapped false-positive envelopes. Stop
     * collectively here, build the source-reach map, and retry once with allow_cold_probe=0.
     * Encode probe_stopped=2 for volume-triggered stops so source_reach_map never treats the
     * truncated duration as an uncensored off-rate. */
    const long long envelope_count = (long long) tot_s + tot_r;
    const long long envelope_size = sizeof(struct gx_export_envelope_t);
    const long long env_bytes = env_range_ok ? envelope_count * envelope_size : 0;
    if(!probe_stopped) {
        if(frontier_probe) {
            if(probe_budget > 0.0) {
                const long long max_recv = std::max(262144LL, 4LL * n_local_queries);
                if(!env_range_ok || tot_r > max_recv || env_bytes > (64LL << 20)) {probe_stopped = 2;}
            } else if(vol_probe_armed && (!env_range_ok || env_bytes > (256LL << 20))) {
                probe_stopped = 2;
            }
        } else if(vol_probe_armed) {
            const bool high_fanout = envelope_count > 4LL * std::max(65536LL, (long long)n_local_queries);
            /* The fanout heuristic is for a cold probe. After a measured
               map release, take the ordinary route within the hard limits. */
            const bool cold_fanout = probe_budget >= 0.0 && env_bytes > (256LL << 20) && high_fanout;
            if(!env_range_ok || env_bytes > (1024LL << 20) || cold_fanout) {
                probe_stopped = 2;
            }
        }
    }
#if defined(KOKKOS_ENABLE_CUDA)
    /* This is the host-buffer route. Vote on the node footprint before taking
     * the potentially large coherent-host envelope buffers. */
    if(!agreed_envelope_window) {
        const long long alloc_bytes = (search_mode == NGB_SEARCH_ONEWAY ? 1 : 2) *
            (env_bytes + ((tot_s == 0) + (tot_r == 0)) * envelope_size);
        long long node_bytes = alloc_bytes;
        if(GizmoNodeComm != MPI_COMM_NULL) {
            MPI_Allreduce(&alloc_bytes, &node_bytes, 1, MPI_LONG_LONG, MPI_SUM, GizmoNodeComm);
        }
        const int local[3] = {env_range_ok && !probe_stopped, vol_probe_armed, node_bytes <= (256LL << 20)};
        int global[3] = {};
        MPI_Allreduce(local, global, 3, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(global[0] && !global[2] && !gizmo_node_headroom_admits(alloc_bytes)) {
            if(global[1]) {probe_stopped = 2;}
            else {
                gx_clear_and_trim_sender_scratch();
                gx_device_sender_result_release(&device_sender_result);
                scratch.trim_if_large();
                if(res) {res->status = GX_WALK_EXPORT_ALLOC_FAIL;}
                return;
            }
        }
    }
#endif
    /* Buffers are taken only by a rank whose own range and probe pass, so a rank that is about to
     * be told to stop never allocates past the probe's bound; the one vote below covers all three. */
    const gx_export_envelope_t *sendbuf = direct_device_send ? device_sender_result.envelopes_pin : nullptr;
    if(direct_device_send && device_sender_result.envelopes_device) {sendbuf = device_sender_result.envelopes_device;}
    gx_export_envelope_t *host_sendbuf = nullptr;
    const bool recv_in_window = envelope_direct && tot_r > 0
        && (uint64_t)tot_r <= window_envelopes && rc[ThisTask] == 0
        && (sender_window || gizmo_gpu_let_mpi_windows(&envelope_windows));
    struct gx_export_envelope_t *recv = nullptr;
    int buf_ok_local = 1;
    if(env_range_ok && !probe_stopped) {
        try {
            if(!direct_device_send) {
                host_sendbuf = scratch.sendbuf.reserve((size_t)std::max(1L, tot_s));
                sendbuf = host_sendbuf;
            }
            recv = recv_in_window ? reinterpret_cast<gx_export_envelope_t *>(envelope_windows.recv[0])
                                  : scratch.recvbuf.reserve((size_t)std::max(1L, tot_r));
        } catch(const std::bad_alloc &) {
            if(!direct_device_send) {sendbuf = nullptr;}
            recv = nullptr;
        }
        buf_ok_local = ((sendbuf || tot_s == 0) && recv) ? 1 : 0;
    }
    if(agreed_envelope_window) {
        g_gx_corridor_diag.env_agreed_ok++;
        g_gx_corridor_diag.env_prep += MPI_Wtime() - env_prep_t0;
    } else {
        int range_probe_loc[3] = {env_range_ok, probe_stopped ? 0 : 1, buf_ok_local};
        int range_probe_all[3] = {0, 0, 0};
        MPI_Allreduce(range_probe_loc, range_probe_all, 3, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(range_probe_all[1] == 0) {
            /* At least one rank hit the cold-probe time or envelope-volume budget during the
             * sender walk: abort collectively BEFORE MPI_Alltoallv, publish
             * the stopped-probe vote through the existing source-reach gate, build the map now,
             * and retry once with allow_cold_probe=0. */
            g_gx_corridor_diag.env_prep += MPI_Wtime() - env_prep_t0;
            gx_clear_and_trim_sender_scratch();
            gx_device_sender_result_release(&device_sender_result);
            scratch.trim_if_large();
            long long gate_vote[1 + SOURCE_REACH_GATE_NVOTE], gate_all[1 + SOURCE_REACH_GATE_NVOTE];
            gate_vote[0] = 0;
            source_reach_map_gate_fill(gate_vote + 1, MPI_Wtime() - gate_t0, probe_stopped, (long long) n_local_queries);
            MPI_Allreduce(gate_vote, gate_all, 1 + SOURCE_REACH_GATE_NVOTE, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
            if(gate_all[1 + SOURCE_REACH_GATE_STOPPED] <= -2) {g_gx_corridor_diag.vol_aborts++;}
            source_reach_map_gate_apply(gate_all + 1, search_mode != NGB_SEARCH_ONEWAY);
            source_reach_map_build_if_due();
            gx_walk_export_discover(spec, local_queries, device_queries, n_local_queries, supply_mask, search_mode,
                                    send_set, res, allow_resident, known_global_queries, /*allow_cold_probe=*/0);
            return;
        }
        if(!range_probe_all[0]) {
            if(ThisTask == 0) {
                printf("ERROR: walk-export envelope counts exceed int MPI transport range (caller=%s)\n",
                       spec->caller_name ? spec->caller_name : "?");
                fflush(stdout);
            }
            g_gx_corridor_diag.env_prep += MPI_Wtime() - env_prep_t0;
            gx_clear_and_trim_sender_scratch();
            gx_device_sender_result_release(&device_sender_result);
            scratch.trim_if_large();
            if(res) res->status = GX_WALK_EXPORT_UNAVAILABLE;
            return;
        }
        g_gx_corridor_diag.env_prep += MPI_Wtime() - env_prep_t0;
        if(!range_probe_all[2]) {
            gx_clear_and_trim_sender_scratch();
            if(direct_device_send) gx_device_sender_result_release(&device_sender_result);
            scratch.trim_if_large();
            if(res) res->status = GX_WALK_EXPORT_ALLOC_FAIL;
            return;
        }
    }
    if(!direct_device_send) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if(tot_s > 4096)
#endif
    for(int t = 0; t < NTask; t++) {
        if(sc[t] <= 0) continue;
        size_t pos = (size_t)sd[t];
        for(int th = 0; th < nthr; th++) {
            const size_t cnt = tsend[th][t].size();
            if(cnt > 0) {
                memcpy(host_sendbuf + pos, tsend[th][t].data(), cnt * sizeof(struct gx_export_envelope_t));
                pos += cnt;
            }
        }
    }
    }
    gx_clear_and_trim_sender_scratch();
    /* Small-envelope pinned-host MPI staging (<=128 KiB) + hybrid intra-node pinned-XPMEM /
     * inter-node GPUDirect RDMA (>128 KiB) on discrete GPU (MPICH_GPU_IPC_ENABLED=0).
     * Send-side D2H was already overlapped underneath MPI_Alltoall(hs, 2) and drained above. */
    const size_t env_recv_bytes = (size_t)std::max(0L, tot_r) * sizeof(struct gx_export_envelope_t);
    const bool stage_env_recv_pin = discrete_env_pin && recv_in_window && tot_r > 0
        && env_recv_bytes <= GX_PLAN_HOST_STAGE_MAX_BYTES
        && gx_ensure_pin_small(g_forward_mpi_bufs.pin_recv_buf, g_forward_mpi_bufs.pin_recv_cap,
                               env_recv_bytes, "gx_env_pin_recv") != 0;
    bool hybrid_env_recv_pin = false;
    if(discrete_env_pin && recv_in_window && !stage_env_recv_pin && tot_r > 0
       && gizmo_use_intranode_xpmem_pin()) {
        try {
            const size_t esz = sizeof(struct gx_export_envelope_t);
            s_env_pin_rdisp.assign((size_t)NTask, -1);
            s_env_recv_runs.clear();
            int pin_slots = 0;
            for(int t = 0; t < NTask; ++t) {
                if(rc[t] <= 0 || !gizmo_peer_is_same_node(t)) {continue;}
                s_env_pin_rdisp[(size_t)t] = pin_slots;
                gx_hybrid_append_run(s_env_recv_runs, (size_t)rd[t] * esz,
                                     (size_t)pin_slots * esz, (size_t)rc[t] * esz);
                pin_slots += rc[t];
            }
            const size_t rb_env = (size_t)pin_slots * esz;
            if(rb_env > 0 && rb_env <= GX_PLAN_FORWARD_XPMEM_CAP_BYTES
               && gx_ensure_pin_fixed(g_forward_mpi_bufs.pin_xpmem_recv,
                                      g_forward_mpi_bufs.pin_xpmem_recv_cap,
                                      rb_env, GX_PLAN_FORWARD_XPMEM_CAP_BYTES, "gx_fwd_xpmem_recv") != 0) {
                hybrid_env_recv_pin = true;
            }
        } catch(...) {hybrid_env_recv_pin = false;}
    }
    const double diag_env_t0 = MPI_Wtime();
    const void *env_mpi_send = stage_env_send_pin ? (const void *)g_forward_mpi_bufs.pin_send_buf : (const void *)sendbuf;
    void *env_mpi_recv = stage_env_recv_pin ? (void *)g_forward_mpi_bufs.pin_recv_buf : (void *)recv;
    if(hybrid_env_send_pin || hybrid_env_recv_pin) {
        gizmo_mpi_alltoallv_p2p_hybrid(
            env_mpi_send, sc, sd,
            hybrid_env_send_pin ? (const void *)g_forward_mpi_bufs.pin_xpmem_send : NULL,
            hybrid_env_send_pin ? s_env_pin_sdisp.data() : NULL,
            env_mpi_recv, rc, rd,
            hybrid_env_recv_pin ? (void *)g_forward_mpi_bufs.pin_xpmem_recv : NULL,
            hybrid_env_recv_pin ? s_env_pin_rdisp.data() : NULL,
            sizeof(struct gx_export_envelope_t), MPI_COMM_WORLD);
    } else {
        gizmo_mpi_alltoallv_p2p(env_mpi_send, sc, sd, env_mpi_recv, rc, rd,
                                sizeof(struct gx_export_envelope_t), MPI_COMM_WORLD);
    }
    bool env_hybrid_h2d_submitted = false;
    bool env_hybrid_h2d_failed = false;
    if(hybrid_env_recv_pin) {
        try {
            const Kokkos::DefaultExecutionSpace env_exec;
            gx_hybrid_copy_h2d(env_exec, reinterpret_cast<char *>(recv),
                               g_forward_mpi_bufs.pin_xpmem_recv, s_env_recv_runs);
            env_hybrid_h2d_submitted = true;
        } catch(...) {
            try {gizmo_gpu_fence_device();}
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gx_walk_export_discover: hybrid envelope H2D recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(90009001,
                "gx_walk_export_discover: hybrid envelope H2D failed",
                __FILE__, __LINE__, __FUNCTION__);
            env_hybrid_h2d_failed = true;
        }
    }
    g_gx_corridor_diag.env_mpi += MPI_Wtime() - diag_env_t0;
    if(stage_env_recv_pin) {g_gx_corridor_diag.env_pin_recv_ok++;}
    gx_device_sender_result_release(&device_sender_result);

    /* (d) RECEIVER: bounded resume-walk from the exported NodeList -> SSOT accept -> send set.
     * Two interchangeable backends feed the same send set, which keeps each (peer, slot)
     * once and reads out in send order, so which one ran is not observable downstream.
     *
     * The device traversal is tried first and answers whenever the tree mirror
     * is current.  It declines rank-locally otherwise, and this window holds no
     * collectives, so a rank that declines simply does the work itself and no
     * other rank needs to agree.  Declining is for an unusable device tree state
     * or an allocation failure -- never for a disagreement, which would be a bug
     * to fix rather than to route around.  A decline happens before the device has
     * emitted anything; a failure after it has emitted is not a decline, because the
     * host walk cannot run over a half-filled set, so it fails this rank instead. */
    const double supply_cache_t0 = MPI_Wtime();
    const bool discrete = gizmo_particle_storage_device_reads_in_place() && !gizmo_gpu_is_host_backend()
        && !gizmo_gpu_memory_is_host_coherent();
    const bool cache_ready = g_glt_cache.valid && g_glt_cache.NumPart_when_built == NumPart
        && g_glt_cache.identity_epoch_when_built == g_supply_identity_epoch;
    const bool dense = ((cache_ready && tot_r >= GX_SENDER_MIN_QUERIES)
                        || tot_r >= (discrete ? GX_RECV_HBM_SOA_MIN_ENVELOPES : GX_SENDER_MIN_QUERIES))
        && gx_prepare_dense_supply_pool();
    const int num_pool = dense ? g_glt_cache.num_pool : NumPart;
    int receiver_ok = (!env_hybrid_h2d_failed
        && gx_send_set_begin(send_set, dense ? g_glt_cache.mark : nullptr, num_pool,
                             dense ? g_glt_cache.j_to_pool : nullptr, NumPart) == 0);
    g_gx_corridor_diag.supply_cache += MPI_Wtime() - supply_cache_t0;
    int receiver_done_on_device = 0;
    const bool allow_lazy_resident_recv = recv_in_window && discrete && symmetric_gpu_receiver
        && supply_mask == GHOST_TYPE_0 && tot_r < GX_RECV_HBM_SOA_MIN_ENVELOPES;
    if(recv_in_window) {
        if(receiver_ok && (dense || allow_lazy_resident_recv)) {
            const double started = MPI_Wtime();
            int outcome = GX_RECEIVER_FAILED;
            try {
                outcome = gx_device_receiver_walk(recv, tot_r, nullptr, supply_mask, search_mode,
                    spec->radius_policy, spec->j_radius_scale, spec->safety_factor,
                    dense ? g_glt_cache.j_to_pool : nullptr,
                    dense ? g_glt_cache.NumPart_when_built : NumPart,
                    num_pool, send_set, dense ? g_glt_cache.build_seq : 0,
                    rd, &res->device_send_slots, send_set->count, &send_set->used,
                    stage_env_recv_pin ? g_forward_mpi_bufs.pin_recv_buf : nullptr,
                    stage_env_recv_pin ? static_cast<void *>(recv) : nullptr);
            } catch(...) {
                try {gizmo_gpu_fence_device();}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003, "ghost discovery: receive window cleanup fence failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                gizmo_request_controlled_stop(90009001, "ghost discovery: resident receiver failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            if(stage_env_recv_pin && outcome != GX_RECEIVER_COMPLETED) {
                try {Kokkos::DefaultExecutionSpace().fence("gx_env_pin_h2d_drain");}
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "ghost discovery: pinned envelope H2D drain fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
            }
            const double recv_elapsed = MPI_Wtime() - started;
            g_gx_corridor_diag.recv_gpu += recv_elapsed;
            if(outcome == GX_RECEIVER_COMPLETED) {
                receiver_done_on_device = 1;
                g_gx_corridor_diag.recv_gpu_ok++;
                if(gx_device_receiver_last_diag() == GX_RECEIVER_DIAG_UNDRIFT_DEVICE) {
                    g_gx_corridor_diag.recv_gpu_undrift_dev++;
                }
            } else if(outcome == GX_RECEIVER_FAILED) {
                receiver_ok = 0;
            }
        }
        if(env_hybrid_h2d_submitted && !receiver_done_on_device) {
            try {Kokkos::DefaultExecutionSpace().fence("gx_env_hybrid_h2d_drain");}
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "ghost discovery: hybrid envelope H2D drain fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
        if(receiver_ok && !receiver_done_on_device) {
            try {recv = scratch.recvbuf.reserve((size_t)tot_r);}
            catch(const std::bad_alloc &) {recv = nullptr;}
            if(stage_env_recv_pin) {
                if(recv) {memcpy(recv, g_forward_mpi_bufs.pin_recv_buf, env_recv_bytes);}
                receiver_ok = (recv != nullptr);
            } else {
                receiver_ok = recv && gizmo_gpu_copy_from_device_staged(recv, envelope_windows.recv[0],
                                 (size_t)tot_r * sizeof(*recv));
            }
        }
    }
    if(receiver_ok && !receiver_done_on_device && dense &&
       (search_mode == NGB_SEARCH_ONEWAY || symmetric_gpu_receiver)) {
        std::vector<int> &envelope_peer = scratch.envelope_peer;
        envelope_peer.clear();
        int ep_ok = 1;
        try {
            envelope_peer.assign((size_t)tot_r, -1);
        } catch(const std::bad_alloc &) {
            ep_ok = 0;   /* decline device walk cleanly before emission; host walk answers */
        }
        if(ep_ok) {
            for(int t = 0; t < NTask; t++) {
                for(int r = 0; r < rc[t]; r++) {envelope_peer[(size_t)rd[t] + r] = t;}
            }
            const double diag_recv_gpu_t0 = MPI_Wtime();
            const int device_outcome =
                gx_device_receiver_walk(recv, tot_r, envelope_peer.data(),
                                        supply_mask, search_mode,
                                        spec->radius_policy, spec->j_radius_scale, spec->safety_factor,
                                        g_glt_cache.j_to_pool, g_glt_cache.NumPart_when_built,
                                        num_pool, send_set, g_glt_cache.build_seq);
            g_gx_corridor_diag.recv_gpu += MPI_Wtime() - diag_recv_gpu_t0;
            const int recv_diag = gx_device_receiver_last_diag();
            if(device_outcome == GX_RECEIVER_COMPLETED && recv_diag == GX_RECEIVER_DIAG_OK) {
                g_gx_corridor_diag.recv_gpu_ok++;
            } else if(device_outcome == GX_RECEIVER_COMPLETED && recv_diag == GX_RECEIVER_DIAG_UNDRIFT_DEVICE) {
                g_gx_corridor_diag.recv_gpu_ok++;
                g_gx_corridor_diag.recv_gpu_undrift_dev++;
            } else if(recv_diag == GX_RECEIVER_DIAG_SMALL) {
                g_gx_corridor_diag.recv_gpu_dec_small++;
            } else if(recv_diag == GX_RECEIVER_DIAG_UNDRIFT) {
                g_gx_corridor_diag.recv_gpu_dec_undrift++;
            } else if(device_outcome != GX_RECEIVER_COMPLETED) {
                g_gx_corridor_diag.recv_gpu_dec_other++;
            }
            if(device_outcome == GX_RECEIVER_COMPLETED) {
                receiver_done_on_device = 1;
            } else if(device_outcome != GX_RECEIVER_DECLINED || !gx_send_set_can_decline(send_set)) {
                receiver_ok = 0;
            }
        }
    }
    /* Host backend.  THREADED: the WALK (dominant cost) runs per received envelope, appending
     * into each thread's flat candidate buffer and recording a (tid, off, len) span per envelope.
     * Row pointers into those thread buffers are formed after the OpenMP barrier, once
     * buffer growth has finished, in ascending peer order; the shared accept then drifts and
     * accepts candidates (threaded) and emits serially. */
    if(receiver_ok && !receiver_done_on_device && tot_r > 0) {
        if(gpu_gravity_tree_slabs_are_raw_ipc()) {mode_b_host_tree_ensure_for_host_fallback();}
        else {mode_b_host_tree_ensure_for_host_fallback_if_worth(tot_r);}
        if(!mode_b_host_tree_view_if_ready() && gpu_top_bounds_async_is_pending()) {gpu_top_bounds_drain_async();}
#ifdef _OPENMP
        const int nthr_rcv = gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, tot_r) ? std::max(1, omp_get_max_threads()) : 1;
#else
        const int nthr_rcv = 1;
#endif
        struct gx_cand_span { int tid; size_t off; int len; };
        static std::vector<std::vector<int>> tcands;
        static std::vector<struct gx_cand_span> cand_spans;
        static std::vector<struct gx_candidate_row> rows;
        try {
            if((int)tcands.size() < nthr_rcv) {tcands.resize((size_t)nthr_rcv);}
            for(int th = 0; th < nthr_rcv; th++) {tcands[(size_t)th].clear();}
            cand_spans.assign((size_t)(tot_r > 0 ? tot_r : 0), {0, 0, 0});
            rows.clear();
        } catch(const std::bad_alloc &) {
            receiver_ok = 0;
        }
        const double diag_recv_host_t0 = MPI_Wtime();
        int walk_oom = 0;
        if(receiver_ok) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) num_threads(nthr_rcv) if(nthr_rcv > 1)
#endif
        for(long k = 0; k < tot_r; k++) {
            if(__atomic_load_n(&walk_oom, __ATOMIC_RELAXED)) {continue;}
            if(probe_budget > 0) {
                if(__atomic_load_n(&probe_stopped, __ATOMIC_RELAXED)) {continue;}
                if((k & 63) == 0 && gx_probe_elapsed() > probe_budget) {__atomic_store_n(&probe_stopped, 1, __ATOMIC_RELAXED); continue;}
            }
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            const struct gx_export_envelope_t *e = &recv[k];
            std::vector<int> &buf = tcands[(size_t)tid];
            const size_t off = buf.size();
            try {
                mode_b_walk_from_start_nodes(e->pos, e->h, supply_mask, search_mode,
                                             spec->radius_policy, e->nodes, e->n_nodes,
                                             buf, walker_j_reach_scale);
            } catch(const std::bad_alloc &) {
                __atomic_store_n(&walk_oom, 1, __ATOMIC_RELAXED);
                continue;
            }
            const size_t nfound = buf.size() - off;
            if(nfound > (size_t)INT_MAX) {
                __atomic_store_n(&walk_oom, 1, __ATOMIC_RELAXED);
                continue;
            }
            cand_spans[(size_t)k] = {tid, off, (int)nfound};
        }
        }
        g_gx_corridor_diag.recv_host_walk += MPI_Wtime() - diag_recv_host_t0;
        /* One row per envelope that found candidates, pointing into its thread's flat candidate
         * buffer, in ascending peer order.  The shared accept drifts the distinct candidates
         * of every row together, then accepts at current positions. */
        if(probe_stopped || walk_oom) {receiver_ok = 0;}   /* abandoned below; the vote tells every rank to redo/abort */
        if(receiver_ok) try {
            static std::vector<size_t> peer_row_off;
            peer_row_off.assign((size_t)NTask + 1, 0);
            if(tot_r >= 4096) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
                for(int t = 0; t < NTask; t++) {
                    if(t == ThisTask || rc[t] <= 0) continue;
                    size_t cnt = 0;
                    const long base = (long)rd[t];
                    for(int r = 0; r < rc[t]; r++) {
                        if(cand_spans[(size_t)(base + r)].len > 0) cnt++;
                    }
                    peer_row_off[(size_t)t + 1] = cnt;
                }
                for(int t = 0; t < NTask; t++) {peer_row_off[(size_t)t + 1] += peer_row_off[(size_t)t];}
                rows.resize(peer_row_off[(size_t)NTask]);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
                for(int t = 0; t < NTask; t++) {
                    if(t == ThisTask || rc[t] <= 0) continue;
                    size_t out = peer_row_off[(size_t)t];
                    const long base = (long)rd[t];
                    for(int r = 0; r < rc[t]; r++) {
                        const long k = base + r;
                        const struct gx_cand_span &sp = cand_spans[(size_t)k];
                        if(sp.len <= 0) continue;
                        rows[out++] = {&recv[k], t, tcands[(size_t)sp.tid].data() + sp.off, sp.len};
                    }
                }
            } else {
                for(int t = 0; t < NTask; t++) {
                    if(t == ThisTask) continue;
                    for(int r = 0; r < rc[t]; r++) {
                        const long k = (long)rd[t] + r;
                        const struct gx_cand_span &sp = cand_spans[(size_t)k];
                        if(sp.len <= 0) continue;
                        struct gx_candidate_row row = {&recv[k], t, tcands[(size_t)sp.tid].data() + sp.off, sp.len};
                        rows.push_back(row);
                    }
                }
            }
        } catch(const std::bad_alloc &) {receiver_ok = 0;}
        if(receiver_ok) {
            const double diag_accept_t0 = MPI_Wtime();
            if(gx_send_set_accept_rows(send_set, rows.data(), (long)rows.size(), search_mode,
                                       spec->radius_policy, spec->j_radius_scale, spec->safety_factor) != 0) {receiver_ok = 0;}
            g_gx_corridor_diag.accept_rows += MPI_Wtime() - diag_accept_t0;
        }
    }
    if(receiver_ok) {
        gx_send_set_finish_peer(send_set);
        /* Every peer is finished, so every mark must be cleared again; one left set
         * would silently drop that slot for some peer on a later call. */
        if(send_set->marks_outstanding != 0) {
            printf("ERROR: ghost send set on task %d finished with %ld marks still set\n",
                   ThisTask, send_set->marks_outstanding);
            fflush(stdout);
            gizmo_request_controlled_stop(7735, "ghost_exchange: send set finished with its marker not clear",
                                          __FILE__, __LINE__, __FUNCTION__);
            receiver_ok = 0;
        }
    }
    if(!receiver_ok) {gx_send_set_abandon(send_set);}
    auto release_resident = [&]() {
        if(res && res->device_send_slots) {
            gx_recv_release_send_slots(res->device_send_slots);
            res->device_send_slots = nullptr;
        }
    };

    /* The send set grows as it is filled, so whether it could be built is known only
     * now.  Agree it here, where every rank arrives whichever backend it used, before
     * the count and payload exchanges that follow. */
    /* the same vote carries the source-reach map gate's timings (its decision is taken from the result, on every rank) */
    constexpr int sent_vote = 1 + SOURCE_REACH_GATE_NVOTE, received_vote = sent_vote + 1;
    constexpr int gate_words = received_vote + 1;
    long long gate_vote[gate_words], gate_all[gate_words];
    gate_vote[0] = (long long) receiver_ok;
    source_reach_map_gate_fill(gate_vote + 1, MPI_Wtime() - gate_t0, probe_stopped, (long long) n_local_queries);
    gate_vote[sent_vote] = -tot_s;
    gate_vote[received_vote] = -tot_r;
    const bool fuse_post_recv = (NTask > 1 && NTask <= GX_FUSED_CTRL_MAX_TASKS && res != nullptr);
    if(fuse_post_recv) {
        /* Sparse P2P receive-count exchange over the already-known envelope peer graph
         * ({sc[t]>0} receives from peers we sent envelopes to; {rc[t]>0} sends to peers
         * that sent us envelopes) overlapped with an unconditional MPI_Iallreduce of
         * gate_vote — eliminates the O(NTask) 72 B/peer MPI_Alltoall while preserving
         * exact global receiver_ok_all and cold-probe symmetry. */
        int p2p_send_vals[GX_FUSED_CTRL_MAX_TASKS];
        MPI_Request p2p_reqs[2 * GX_FUSED_CTRL_MAX_TASKS];
        int n_req = 0, n_s = 0;
        memset(res->fused_recv_count, 0, (size_t)NTask * sizeof(int));
        res->fused_recv_count[ThisTask] = (receiver_ok && send_set && send_set->count) ? send_set->count[ThisTask] : 0;
        for(int t = 0; t < NTask; ++t) {
            if(t == ThisTask || sc[t] <= 0) {continue;}
            MPI_Irecv(&res->fused_recv_count[t], 1, MPI_INT, t, TAG_GHOST_SPARSE_RECV_CNT,
                      MPI_COMM_WORLD, &p2p_reqs[n_req++]);
        }
        for(int t = 0; t < NTask; ++t) {
            if(t == ThisTask || rc[t] <= 0) {continue;}
            p2p_send_vals[n_s] = (receiver_ok && send_set && send_set->count) ? send_set->count[t] : 0;
            MPI_Isend(&p2p_send_vals[n_s], 1, MPI_INT, t, TAG_GHOST_SPARSE_RECV_CNT,
                      MPI_COMM_WORLD, &p2p_reqs[n_req++]);
            ++n_s;
        }
        MPI_Request gate_req = MPI_REQUEST_NULL;
        MPI_Iallreduce(gate_vote, gate_all, gate_words, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD, &gate_req);
        if(n_req > 0) {MPI_Waitall(n_req, p2p_reqs, MPI_STATUSES_IGNORE);}
        MPI_Wait(&gate_req, MPI_STATUS_IGNORE);
    } else {
        MPI_Allreduce(gate_vote, gate_all, gate_words, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
    }
    /* Trim scratch ONLY after sparse P2P finishes reading sc[]/rc[]. */
    scratch.trim_if_large();
    const int receiver_ok_all = (int) gate_all[0];
    source_reach_map_gate_apply(gate_all + 1, search_mode != NGB_SEARCH_ONEWAY);
    if(receiver_ok_all && search_mode == NGB_SEARCH_SYMMETRIC && gate_all[1 + SOURCE_REACH_GATE_STOPPED] == 0) {
        source_reach_map_measure_decay(gate_all + 1, spec->caller_name, spec->radius_policy, supply_mask,
                                       walker_j_reach_scale, n_local_queries, -gate_all[sent_vote],
                                       -gate_all[received_vote], known_global_queries);
    }
    if(gate_all[1 + SOURCE_REACH_GATE_STOPPED] < 0) {
        if(gate_all[1 + SOURCE_REACH_GATE_STOPPED] <= -2) {g_gx_corridor_diag.vol_aborts++;}
        /* some rank stopped its cold walk (only possible while g_wanted==0 && g_E_nogain<0):
           every rank drops its partial send set, the map is built now, and the discovery is
           redone once (the probe is off on the retry: g_valid is now 1, or build_failed cleared g_tree_ti) */
        release_resident();
        if(receiver_ok) {gx_send_set_abandon(send_set);}
        source_reach_map_build_if_due();
        gx_walk_export_discover(spec, local_queries, device_queries, n_local_queries, supply_mask, search_mode,
                                send_set, res, allow_resident, known_global_queries, /*allow_cold_probe=*/0);
        return;
    }
    if(!receiver_ok_all) {
        release_resident();
        if(receiver_ok) {gx_send_set_abandon(send_set);}
        if(res) res->status = GX_WALK_EXPORT_RECEIVER_FAIL;
        return;
    }
    if(res) {
        res->has_fused_recv_count = fuse_post_recv;
        res->status = GX_WALK_EXPORT_OK;
    }
}

/* Non-finite test that survives fast-math (isnan/isfinite may fold to false under
 * -ffinite-math-only): exponent all-ones => Inf or NaN. A non-finite query position
 * or radius makes every distance test "match" and would import the whole domain, so
 * the request-driven build below fails closed on it. */
static inline int gx_query_nonfinite(double v) {
    unsigned long long b; memcpy(&b, &v, sizeof(b));
    return (((b >> 52) & 0x7ffULL) == 0x7ffULL);
}

static bool gx_discrete_query_storage()
{
    return gizmo_particle_storage_device_reads_in_place()
        && !gizmo_gpu_is_host_backend() && !gizmo_gpu_memory_is_host_coherent();
}

static bool gx_symmetric_device_query_ready(const ghost_exchange_spec_t &spec, int active_count)
{
    if(!gx_discrete_query_storage() || spec.request_type_mask != GHOST_TYPE_0
       || spec.search_mode != NGB_SEARCH_SYMMETRIC) {return false;}
    const double reach = spec.j_radius_scale * spec.safety_factor;
    return (source_reach_map_is_valid_for_gpu_sender(spec.supply_type_mask, reach)
            && gx_sender_admit_discrete_hbm_sym(active_count, spec.supply_type_mask, reach))
        || (!source_reach_map_can_build_now()
            && gx_sender_admit_flat_sym(active_count));
}

static bool gx_sender_queries_prepared(const ghost_exchange_spec_t &spec, int active_count,
                                       bool symmetric_device_ready)
{
    return symmetric_device_ready
        || source_reach_map_split_prep_is_cached(spec.supply_type_mask, spec.j_radius_scale * spec.safety_factor)
        || (active_count >= 4096 && (long long)active_count * 16LL >= (long long)NTopleaves);
}

static ghost_exchange_result ghost_exchange_request_driven_impl(const struct ghost_exchange_spec_t *spec,
                                                                const struct ghost_compact_record *import_rec,
                                                                bool all_gas,
                                                                const GxPreparedCompactQueries *prepared,
                                                                bool defer_forward_stop_poll)
{
    if(NTask <= 1) return GHOST_EXCHANGE_COMPLETED;
    const double safety_factor = spec->safety_factor;
    const unsigned int request_mask = spec->request_type_mask;
    const unsigned int supply_mask  = spec->supply_type_mask;
    const int  search_mode = spec->search_mode;
    double t_ghost_start = my_second();
    NumPart_before_ghost = NumPart;
    N_gas_before_ghost = N_gas;
    NumGhostParticles = 0;
    g_ghost_pool_current_ti = -1;   /* see the tile impl's note */

    static int gx_call_seq_rd = 0;
    gx_call_seq_rd++;
    int this_call = gx_call_seq_rd;
    g_gx_corridor_diag.calls++;
    const double caller_t0 = MPI_Wtime();
    const int caller_class = (spec->caller_name && strncmp(spec->caller_name, "hydro_", 6) == 0) ? 0
                           : (spec->n_queries >= 0) ? 1 : 2;
    g_gx_corridor_diag.caller_calls[caller_class]++;

    const double query_build_t0 = MPI_Wtime();
    /* === Step 1: build local query list === */
    /* The all-gas MG import uses the owned gas prefix. Other query sources:
     *   (a) Caller-explicit (mech_fb migration): spec->n_queries >= 0 — caller
     *       supplied the source list (positions+h). We just copy into
     *       gx_query_t with safety_factor applied. No request_type_mask
     *       filtering — caller did that already in their isactive scan.
     *   (b) Legacy back-compat: spec->n_queries < 0 — scan ActiveParticleList,
     *       filter by spec->request_type_mask, build queries from
     *       P[i].Pos/KernelRadius. Used by ghost_exchange / ghost_exchange_hydro
     *       / ghost_exchange_hydro_oneway wrappers. */
    int n_local_queries = 0;
    struct gx_query_t *local_queries = NULL;
    const gx_query_t *device_queries = nullptr;
    int q_bad = -1;   /* first query index with a non-finite pos/h; -1 = all finite */
    if(prepared) {
        device_queries = prepared->device_queries;
        n_local_queries = prepared->count;
        OTH_HOT_DEP_IF(n_local_queries > 0);
    } else if(all_gas) {
        if(N_gas > 0) {
            device_queries = gx_sender_build_active_queries(nullptr, N_gas, safety_factor, &n_local_queries, true);
        }
        if(N_gas > 0 && !device_queries) {
            OTH_HOST_ACQ_IF(N_gas > 0);
            OTH_HOT_DEP_IF(N_gas > 0);
            local_queries = (gx_query_t *)malloc((size_t)N_gas * sizeof(gx_query_t));
            if(!local_queries) {
                gizmo_request_controlled_stop(7709, "all-gas hydro query allocation failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            } else {
                for(int i = 0; i < N_gas; i++) {
                    if(P[i].Type != 0 || P[i].Mass <= 0) {continue;}
                    auto &q = local_queries[n_local_queries];
                    q = {{P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]}, P[i].KernelRadius * safety_factor, -1, 0};
                    if(q_bad < 0 && (gx_query_nonfinite(q.pos[0]) || gx_query_nonfinite(q.pos[1])
                                     || gx_query_nonfinite(q.pos[2]) || gx_query_nonfinite(q.h))) {
                        q_bad = n_local_queries;
                    }
                    n_local_queries++;
                }
            }
        }
    } else if(spec->n_queries >= 0) {
        n_local_queries = spec->n_queries;
        local_queries = (struct gx_query_t *)
            malloc((size_t)(n_local_queries > 0 ? n_local_queries : 1) * sizeof(struct gx_query_t));
        if(!local_queries) {
            n_local_queries = 0;
            gizmo_request_controlled_stop(7709, "ghost_exchange (request-driven): local_queries allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        } else {
            for(int q = 0; q < n_local_queries; q++) {
                local_queries[q].pos[0] = spec->query_pos[q][0];
                local_queries[q].pos[1] = spec->query_pos[q][1];
                local_queries[q].pos[2] = spec->query_pos[q][2];
                local_queries[q].h    = spec->query_h[q] * safety_factor;
                local_queries[q].type = -1;   /* unspecified for caller-explicit */
                local_queries[q]._pad = 0;
                if(q_bad < 0 &&
                   (gx_query_nonfinite(local_queries[q].pos[0]) || gx_query_nonfinite(local_queries[q].pos[1]) ||
                    gx_query_nonfinite(local_queries[q].pos[2]) || gx_query_nonfinite(local_queries[q].h))) q_bad = q;
            }
        }
    } else {
        int gpu_q_ok = 0;
        StepActiveDeviceView active;
        const bool hydro_queries = (import_rec && import_rec->native_hydro)
            || (search_mode == NGB_SEARCH_SYMMETRIC && request_mask == GHOST_TYPE_0);
        const bool borrow_active = hydro_queries && step_borrow_active_device(active);
        if(!borrow_active) {step_materialize_active();}
        const size_t n_active = borrow_active ? (size_t)active.count : ActiveParticleList.size();
        std::vector<GxTopFilterNode> top_filter;
        int n_top_filter = 0;
        double srm_root_half = 0.0;
        const int n_active_q_cap = (n_active > (size_t)INT_MAX) ? INT_MAX : (int)n_active;
        const bool srm_gpu_q_ready = gx_symmetric_device_query_ready(*spec, n_active_q_cap);
        if(gizmo_particle_storage_is_device_resident() && n_active >= 4096u
           && !(borrow_active && !gizmo_gpu_memory_is_host_coherent()
                && ((import_rec && import_rec->native_hydro) || srm_gpu_q_ready))) {
            const double j_reach_scale = spec->j_radius_scale * safety_factor;
            if(gpu_gravity_tree_slabs_are_raw_ipc()) {mode_b_host_tree_ensure_for_host_fallback();}
            const int nf = mode_b_build_remote_top_filter(search_mode, supply_mask, j_reach_scale, top_filter,
                                                         n_active * 16ULL >= (size_t)NTopleaves ? &srm_root_half : nullptr);
            if(nf > 0) {n_top_filter = nf;}
        }
        if(borrow_active) {
            if(active.count == 0) {
                gpu_q_ok = 1;
            } else {
                const bool sender_prep_ready = gx_sender_queries_prepared(*spec, active.count, srm_gpu_q_ready);
                if(n_top_filter == 0 && request_mask == GHOST_TYPE_0 && search_mode == NGB_SEARCH_SYMMETRIC
                   && sender_prep_ready) {
                    device_queries = gx_sender_build_active_queries(active.ids, active.count, safety_factor,
                                                                     &n_local_queries);
                }
                gpu_q_ok = device_queries || gizmo_gpu_build_queries_from_active(active.ids, active.count, request_mask,
                                        safety_factor, &local_queries, &n_local_queries, &q_bad, true, top_filter.data(), n_top_filter, srm_root_half);
            }
            OTH_HOT_DEP_IF(gpu_q_ok && n_local_queries > 0);
        } else if(ActiveParticleList.size() <= (size_t)INT_MAX) {
            gpu_q_ok = gizmo_gpu_build_queries_from_active(
                ActiveParticleList.data(), (int)ActiveParticleList.size(),
                request_mask, safety_factor,
                &local_queries, &n_local_queries, &q_bad,
                false, top_filter.data(), n_top_filter, srm_root_half);
        }
        if(!gpu_q_ok) {
            step_materialize_active();
            OTH_HOST_ACQ_IF(search_mode == NGB_SEARCH_SYMMETRIC && request_mask == GHOST_TYPE_0 && !ActiveParticleList.empty());
            OTH_HOT_DEP_IF(search_mode == NGB_SEARCH_SYMMETRIC && request_mask == GHOST_TYPE_0 && !ActiveParticleList.empty());
            int shadow_n = 0;
            const auto *shadow = host_walk_shadow_ptr(&shadow_n);
            auto requests = [&](long kk) {
                const int i = ActiveParticleList[kk];
                if(i < 0 || i >= NumPart) {return false;}
                const HostWalkShadowParticle *sh = host_walk_shadow_mode_b_leaf(shadow, shadow_n, i);
                if(sh) {return sh->Mass > 0 && ghost_type_passes((int)sh->Type, request_mask);}
                return P[i].Mass > 0 && ghost_type_passes((int)P[i].Type, request_mask);
            };
            GizmoOrderedSelection selection;
            n_local_queries = (int) selection.count((long) ActiveParticleList.size(), HOST_THREAD_BOOKKEEPING, requests);
            local_queries = (struct gx_query_t *)
                malloc((size_t)(n_local_queries > 0 ? n_local_queries : 1) * sizeof(struct gx_query_t));
            if(!local_queries) {
                n_local_queries = 0;
                q_bad = -1;
                gizmo_request_controlled_stop(7709, "ghost_exchange (request-driven): local_queries allocation failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            } else {
                q_bad = (int) selection.fill(requests, [&](long kk, long q) {
                    const int i = ActiveParticleList[kk];
                    const HostWalkShadowParticle *sh = host_walk_shadow_mode_b_leaf(shadow, shadow_n, i);
                    if(sh) {
                        local_queries[q].pos[0] = sh->Pos[0];
                        local_queries[q].pos[1] = sh->Pos[1];
                        local_queries[q].pos[2] = sh->Pos[2];
                        local_queries[q].h      = sh->KernelRadius * safety_factor;
                        local_queries[q].type   = (int)sh->Type;
                    } else {
                        local_queries[q].pos[0] = P[i].Pos[0];
                        local_queries[q].pos[1] = P[i].Pos[1];
                        local_queries[q].pos[2] = P[i].Pos[2];
                        double h = (double)P[i].KernelRadius;
                        local_queries[q].h    = h * safety_factor;
                        local_queries[q].type = (int)P[i].Type;
                    }
                    local_queries[q]._pad = 0;
                    return gx_query_nonfinite(local_queries[q].pos[0]) || gx_query_nonfinite(local_queries[q].pos[1]) ||
                           gx_query_nonfinite(local_queries[q].pos[2]) || gx_query_nonfinite(local_queries[q].h);
                });
            }
        }
    }

    /* Fail-closed: a non-finite query position or radius makes every distance test
     * "match" and would import the entire domain (a corrupt query must never turn
     * into "ship everything"). Stop loudly instead; drains collectively at the poll. */
    if(q_bad >= 0) {
        printf("ERROR: non-finite request-driven query on task %d (caller=%s q=%d pos=(%g,%g,%g) h=%g)\n",
               ThisTask, (spec->caller_name ? spec->caller_name : "?"), q_bad,
               local_queries[q_bad].pos[0], local_queries[q_bad].pos[1], local_queries[q_bad].pos[2], local_queries[q_bad].h);
        gizmo_request_controlled_stop(7708, "ghost_exchange (request-driven): non-finite query position or radius", __FILE__, __LINE__, __FUNCTION__);
    }
    /* A locally prepared batch may survive a peer's decline. Only the
     * all-rank count receipt authorizes omitting the collective stop poll. */
    const long long known_global_queries = prepared ? prepared->global_count : -1;
    if(known_global_queries < 0) {gizmo_exit_bad_stop_if_requested("ghost_exchange:query_finite");}
    g_gx_corridor_diag.query_build += MPI_Wtime() - query_build_t0 + (prepared ? prepared->build_seconds : 0.);

    /* The routed walk-export producer (sender export + bounded receiver walk,
     * collective-safe) fills the send set. Membership comes from the SSOT accept
     * (gx_pair_accept_wrap_and_test), so the only way the set can differ from a full
     * walk is routing COVERAGE, which the per-type node band establishes for every
     * radius policy.
     *
     * It is the only producer.  If it could not build the set there is no substrate
     * left that is known to be correct: the walks that once served as fallbacks read
     * cached geometry which has been measured producing wrong densities where that
     * geometry went stale, so reviving one would trade a visible failure for a silent
     * one.  Stop instead.  The producer status is rank-uniform, so all ranks stop
     * together.  The dominant failure mode is allocation under memory pressure; the
     * recovery that fits it is a retry at reduced import padding inside this
     * producer, which does not exist yet -- until it does, the honest outcome is this
     * stop. */
    struct ghost_send_set *send_set = &g_send_set;
    struct gx_walk_export_result walk_export_res;
    gx_walk_export_discover(spec, local_queries, device_queries, n_local_queries,
                            supply_mask, search_mode, send_set, &walk_export_res,
                            import_rec && import_rec->native_hydro && gizmo_mpi_gpu_direct_enabled(),
                            known_global_queries);
    int *device_send_home = walk_export_res.device_send_slots;
    const int *h_pool = send_set->j_to_pool && !device_send_home ? g_glt_cache.pool : nullptr;
    const int num_pool = send_set->num_pool;
    const double post_disc_t0 = MPI_Wtime();
    if(walk_export_res.status != GX_WALK_EXPORT_OK) {
        if(ThisTask == 0) {
            printf("[ghost_exchange call=%d caller=%s: walk-export producer status %d, no send set built]\n",
                   this_call, (spec->caller_name ? spec->caller_name : "?"), walk_export_res.status);
            fflush(stdout);
        }
        gizmo_request_controlled_stop(7723,
            "ghost_exchange: walk-export producer unavailable and no correctness-proven fallback exists",
            __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ghost_exchange:walk_export_unavailable");
    }

    /* === Step 4: per-peer counts === */
    GxCorridorScratch &scratch = g_gx_corridor_scratch;
    scratch.rd_sc.resize((size_t)NTask); scratch.rd_rc.resize((size_t)NTask);
    scratch.rd_sd.resize((size_t)NTask); scratch.rd_rd.resize((size_t)NTask);
    int *send_count = scratch.rd_sc.data(); int *recv_count = scratch.rd_rc.data();
    int *send_disp = scratch.rd_sd.data(); int *recv_disp = scratch.rd_rd.data();
    for(int t = 0; t < NTask; t++) { send_count[t] = send_set->count[t]; recv_count[t] = 0; }
    if(walk_export_res.has_fused_recv_count) {
        memcpy(recv_count, walk_export_res.fused_recv_count, (size_t)NTask * sizeof(int));
    } else {
        MPI_Alltoall(send_count, 1, MPI_INT, recv_count, 1, MPI_INT, MPI_COMM_WORLD);
    }
    /* CHECKED int64 totals + prefix displacements (same rationale as the tile
     * impl). Request-driven is the last-resort Mode-A discovery — there is NO
     * further fallback — so both a representation overflow and a particle-slot
     * overflow fail HONESTLY via the collective controlled-stop poll, never a
     * silent int wrap or OOB append. */
    long long total_send_ll = 0, total_recv_ll = 0;
    int count_range_ok = 1;
    {
        long long sdisp = 0, rdisp = 0;
        for(int t = 0; t < NTask; t++) {
            if(sdisp <= INT_MAX) send_disp[t] = (int)sdisp; else { send_disp[t] = 0; count_range_ok = 0; }
            if(rdisp <= INT_MAX) recv_disp[t] = (int)rdisp; else { recv_disp[t] = 0; count_range_ok = 0; }
            sdisp += send_count[t];
            rdisp += recv_count[t];
        }
        total_send_ll = sdisp; total_recv_ll = rdisp;
        if(total_send_ll > INT_MAX || total_recv_ll > INT_MAX) count_range_ok = 0;
    }
    int total_send = count_range_ok ? (int)total_send_ll : 0;
    int total_recv = count_range_ok ? (int)total_recv_ll : 0;

    /* Ghosts cannot be refused: this is the last-resort Mode-A discovery and there is nothing
     * further to fall back to, so an import that does not fit the current capacity raises it.
     * The capacity is the size of one memory block, and growing it is legal here with the gravity
     * tree standing and no ghost yet written -- that is what makes it movable mid-step. The need is
     * EXACT, since request-driven discovery already counted it, so nothing is added on top: a
     * capacity only ever rises, and a margin would raise the run's footprint permanently on the
     * strength of one crowded step. Whether the memory exists is the allocator's answer rather than
     * a prediction of it; on failure the resize requests a controlled stop and leaves every array at
     * a capacity the advertised one is backed by. Purely local -- no communication, and nothing on
     * the common path but one comparison. Runs BEFORE the pack so the capacity is settled before
     * anything is written at &P[NumPart]; the guard below still decides whether the append happens. */
    {
        const long long required = (long long) NumPart + total_recv_ll;
        if(count_range_ok && required > (long long) All.MaxPart && required <= (long long) INT_MAX) {
            (void) resize_particle_storage((int) required);
        }
    }

    /* Check space (mirrors legacy guard).  Request-driven is the last-resort
     * Mode-A discovery — there is NO further fallback — so a count/displacement
     * overflow of the int MPI transport range, or ghosts that would not fit
     * P[]/CellP[], fail HONESTLY via the collective controlled-stop poll below.
     * This stays the ONE predicate that decides whether the append may happen: if
     * the growth above was refused or failed, it is this guard that stops the run. */
    const bool send_list_usable = (send_set->used == total_send_ll) && count_range_ok;
    if(send_set->used != total_send_ll) {
        /* Step 5 hands the send set's slots over as the send list, one per send
         * position; a different length would pack past it or leave positions unset. */
        printf("ERROR: request-driven ghost exchange on task %d: the send set holds %ld slots but the per-peer "
               "counts send %lld.\n", ThisTask, send_set->used, total_send_ll);
        gizmo_request_controlled_stop(7736, "ghost_exchange (request-driven): send set length disagrees with its counts",
                                      __FILE__, __LINE__, __FUNCTION__);
    } else if(!count_range_ok) {
        printf("ERROR: request-driven ghost exchange counts exceed int MPI transport range on task %d.\n", ThisTask);
        gizmo_request_controlled_stop(7703, "ghost_exchange (request-driven): ghost count/displacement exceeds int MPI transport range", __FILE__, __LINE__, __FUNCTION__);
    } else if(!ghost_particle_slots_fit((long long)NumPart + total_recv_ll)) {
        printf("ERROR: request-driven ghost exchange needs %d ghosts on task %d, only %d free.\n",
               total_recv, ThisTask, All.MaxPart - NumPart);
        gizmo_request_controlled_stop(7702, "ghost_exchange (request-driven): ghost append would exceed the particle capacity and the capacity could not be raised to hold it (add ranks/nodes, or reduce ghost-import demand)", __FILE__, __LINE__, __FUNCTION__);
    }
    /* Per-rank capacity check above is asymmetric; it drains at an all-rank poll (for a compact
     * import folded into the payload probe, gx_pack_and_forward_particle_exchange's
     * fold_stop_poll_site), which every rank reaches before anything is packed, exchanged, or
     * appended past NumPart.  Step 5 below
     * is rank-local (index mapping and the certifying drift), so no rank can desync a collective
     * or write ghosts past MaxPart before that poll; a send list the guard rejected is not mapped
     * or drifted at all (it may be shorter than its counts), and the rank goes straight to that poll. */

    /* === Step 5: work out which local particle fills each send position ===
     * The resident receiver passes ordered home indices directly to payload packing.
     * The host send set lists each peer's pool slots in send order -- destination
     * rank ascending, then pool index ascending -- in one contiguous run per peer,
     * starting where send_disp[t] says, so mapping it through the pool in place IS
     * the send list.  It is trimmed to its length first: it outlives this call as
     * the refresh provenance, and growth by doubling can leave it up to twice that. */
    int *send_home_idx = send_set->slots;
    if(send_list_usable && send_set->capacity > (long)total_send) {
        int *fitted = (int *) realloc(send_home_idx, (size_t)(total_send > 0 ? total_send : 1) * sizeof(int));
        if(fitted) {send_home_idx = fitted;}
    }
    send_set->slots = NULL;
    send_set->capacity = send_set->used = 0;
    const integertime ti_now_cert = All.Ti_Current;
    int any_behind = 0;
    const bool skip_ti_cert = (gizmo_full_drift_ti() == ti_now_cert);
    const bool discrete_hbm = (gizmo_particle_storage_device_reads_in_place() != 0
        && gizmo_gpu_is_host_backend() == 0
        && gizmo_gpu_memory_is_host_coherent() == 0);
    const bool try_gpu_ti_cert = (h_pool && !skip_ti_cert && discrete_hbm
        && (total_send >= 128
            || gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (long long)total_send)));
    if(!send_list_usable || !h_pool) {
        /* The sparse receiver already drifted and exact-tested these particle
         * indices. It needs neither remapping nor another device clock poll. */
    } else if(skip_ti_cert || try_gpu_ti_cert) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)total_send))
#endif
        for(int off = 0; off < total_send; off++) {
            send_home_idx[off] = h_pool[send_home_idx[off]];
        }
        if(try_gpu_ti_cert && !gizmo_gpu_send_list_any_behind(send_home_idx, total_send, ti_now_cert, &any_behind)) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:any_behind) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)total_send))
#endif
            for(int off = 0; off < total_send; off++) {
                const int j = send_home_idx[off];
                if(j >= 0 && j < NumPart && P[j].Ti_current != ti_now_cert) {any_behind = 1;}
            }
        }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:any_behind) if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long)total_send))
#endif
        for(int off = 0; off < total_send; off++) {
            const int j = h_pool[send_home_idx[off]];
            send_home_idx[off] = j;
            if(j >= 0 && j < NumPart && P[j].Ti_current != ti_now_cert) {any_behind = 1;}
        }
    }
    /* Advance the exported particles before copying them, so nothing goes on the
     * wire behind the time its receiver will read it at. */
    const int send_list_current = any_behind ? gx_certify_send_list_current(send_home_idx, total_send, ti_now_cert) : 0;

    /* === Step 6: pack and exchange particles + cells; a compact import carries each slot's
     * owner home_idx in the same wire record (gx_home_wire_bytes) on host-staged and GPU-direct
     * peers alike, so there is no separate provenance exchange. === */
    const bool piggyback_import_home = (import_rec != NULL);
    int unpacked_on_device = 0;
    const size_t home_slots = (size_t)std::max(total_recv, 1);
    int *recv_home_idx = (!piggyback_import_home || total_recv == 0)
        ? (int *)malloc(home_slots * sizeof(int)) : nullptr;
    int *comm_runs = (int *)malloc(4 * (size_t)NTask * sizeof(int));
    /* No provenance array is a local failure: it never changes the wire format (that follows the import
       mode alone) and drains at the all-rank poll ahead of the first post (the folded payload probe for a
       compact import, capacity_rd otherwise). */
    if(((!recv_home_idx && (!piggyback_import_home || total_recv == 0)) || !comm_runs) && gizmo_controlled_stop_local_reason() == NULL) {
        gizmo_request_controlled_stop(90009004, "ghost_exchange (request-driven): no memory for the import provenance",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
    /* A full P+CellP import lands its structs in place and cannot carry the owner index inline: it
     * rides on its own tag (330; 321 is the payload's, 326--329 the non-periodic halo's), posted
     * before the payload so the two overlap. */
    static constexpr int GX_HOME_IDX_MPI_TAG = 330;
    static std::vector<MPI_Request> home_idx_reqs;
    home_idx_reqs.clear();
    /* Its capacity poll stays its own collective, ahead of the posts, so a stop never leaves them pending. */
    if(!piggyback_import_home) {gizmo_exit_bad_stop_if_requested("ghost_exchange:capacity_rd");}
    if(!piggyback_import_home && NTask > 1) {
        size_t n_reqs = 0;
        for(int t = 0; t < NTask; t++) {n_reqs += (t != ThisTask && recv_count[t] > 0) + (t != ThisTask && send_count[t] > 0);}
        home_idx_reqs.reserve(n_reqs);
        for(int t = 0; t < NTask; t++) {
            if(t == ThisTask || recv_count[t] <= 0) {continue;}
            home_idx_reqs.emplace_back();
            MPI_Irecv(recv_home_idx + (size_t)recv_disp[t], recv_count[t],
                      MPI_INT, t, GX_HOME_IDX_MPI_TAG, MPI_COMM_WORLD, &home_idx_reqs.back());
        }
        for(int t = 0; t < NTask; t++) {
            if(t == ThisTask || send_count[t] <= 0) {continue;}
            home_idx_reqs.emplace_back();
            MPI_Isend(send_home_idx + (size_t)send_disp[t], send_count[t],
                      MPI_INT, t, GX_HOME_IDX_MPI_TAG, MPI_COMM_WORLD, &home_idx_reqs.back());
        }
        if(send_count[ThisTask] > 0) {
            memcpy(recv_home_idx + (size_t)recv_disp[ThisTask],
                   send_home_idx + (size_t)send_disp[ThisTask],
                   (size_t)send_count[ThisTask] * sizeof(int));
        }
    }
    const double diag_payload_t0 = MPI_Wtime();
    g_gx_corridor_diag.post_disc += MPI_Wtime() - post_disc_t0;
    const double post_pay_t0 = MPI_Wtime();
    g_ghost_wb_max_rank_slots = -1;
    const int fwd_exch_ok = gx_pack_and_forward_particle_exchange(
        send_home_idx, send_count, send_disp,
        &P[NumPart], &CellP[NumPart], recv_count, recv_disp,
        import_rec, NULL, 0, 0,
        piggyback_import_home ? &recv_home_idx : nullptr,
        &unpacked_on_device, piggyback_import_home ? "ghost_exchange:capacity_rd" : NULL,
        piggyback_import_home ? 1 : 0, device_send_home,
        defer_forward_stop_poll);
    const double forward_elapsed = MPI_Wtime() - diag_payload_t0;
    g_gx_corridor_diag.payload_mpi += forward_elapsed;
    if(caller_class == 0) {g_gx_corridor_diag.forward_s += forward_elapsed;}
    g_gx_corridor_diag.caller_bytes[caller_class] += (long long)total_recv
        * (long long)(import_rec ? gx_home_wire_bytes(import_rec->bytes) : sizeof(struct particle_data) + sizeof(struct gas_cell_data));
    if(!home_idx_reqs.empty()) {
        MPI_Waitall((int)home_idx_reqs.size(), home_idx_reqs.data(), MPI_STATUSES_IGNORE);
    }
    if(!fwd_exch_ok && gizmo_controlled_stop_local_reason() == NULL) {
        gizmo_request_controlled_stop(90009001,
            "ghost_exchange (request-driven): forward particle exchange failed",
            __FILE__, __LINE__, __FUNCTION__);
    }
    /* Drain any rank-local GPU pack/unpack/D2H/fence failure collectively BEFORE publishing
     * NumPart or stamping g_ghost_pool_current_ti so zero-filled/stale ghost slots never go live.
     * On GPU Mode-A compact corridor begin, the caller folds this 1-bit stop vote into
     * ghost_corridor_plan_build()'s existing MPI_Allreduce immediately after rank-local
     * device-only ngb build; a locally stopped rank withholds publication and joins the
     * common exit (including periodic gx_corridor_diag_report collectives). */
    bool defer_local_stop = false;
    if(import_rec != NULL) {
        if(defer_forward_stop_poll) {
            g_ghost_forward_stop_poll_deferred = true;
            defer_local_stop = (gizmo_controlled_stop_local_reason() != NULL);
        } else {
            gizmo_exit_bad_stop_if_requested("ghost_exchange:forward_exchange");
        }
    }

    if(defer_local_stop) {
        free(recv_home_idx);
        free(comm_runs);
        if(device_send_home) {
            try { Kokkos::fence("gx_defer_stop_release_send_slots"); } catch(...) {}
            gx_recv_release_send_slots(device_send_home);
            device_send_home = nullptr;
        }
        NumPart_before_ghost = -1;
        N_gas_before_ghost = -1;
        NumGhostParticles = 0;
        g_ghost_pool_current_ti = -1;
        ghost_corridor_plan_clear();
    } else {
        /* Update counts now so home_idx receive can land at &P[NumPart_before_ghost+...] */
        NumGhostParticles = total_recv;
        NumPart += total_recv;

        /* Every rank advanced its outgoing slots to this same All.Ti_Current above,
           and the exchange is collective, so the pool just installed is current at
           that time -- but only if that advance actually happened. */
        if(send_list_current == 0) {g_ghost_pool_current_ti = All.Ti_Current;}

        /* Compact peer runs are already the rank map. Expand them only if requested. */
        if(piggyback_import_home && g_ghost_home_dev_complete) {
            g_gx_corridor_diag.lazy_prov_skips++;
        }
        ghost_home_index_map = recv_home_idx;
        ghost_wb_recv_count = comm_runs;
        ghost_wb_recv_disp = ghost_wb_recv_count + NTask;
        ghost_wb_send_count = ghost_wb_recv_disp + NTask;
        ghost_wb_send_disp = ghost_wb_send_count + NTask;
        memcpy(ghost_wb_recv_count, recv_count, NTask * sizeof(int));
        memcpy(ghost_wb_recv_disp,  recv_disp,  NTask * sizeof(int));
        memcpy(ghost_wb_send_count, send_count, NTask * sizeof(int));
        memcpy(ghost_wb_send_disp,  send_disp,  NTask * sizeof(int));
        ghost_active_peers_rebuild_from_counts();

        /* Preserve send-side provenance for ghost_refresh_values() (take ownership
           of send_home_idx; the free() below then no-ops on NULL). */
        if(ghost_send_home_idx) free(ghost_send_home_idx);
        ghost_send_set_free(&ghost_send_home_set);
        gx_release_send_slots_device();
        if(device_send_home) {free(send_home_idx); send_home_idx = nullptr;}
        g_ghost_send_home_dev = device_send_home;
        ghost_send_home_idx   = send_home_idx;
        ghost_send_home_count = total_send;
        send_home_idx         = NULL;
        g_ghost_provenance_epoch++;
        /* The device owner indices are this pool's only when the transport delivered every one of them there. */
        g_ghost_home_dev_epoch = (piggyback_import_home && g_ghost_home_dev_complete) ? g_ghost_provenance_epoch : 0;
        ghost_corridor_plan_clear();

        double t_ghost_total = timediff(t_ghost_start, my_second());


        if(ThisTask == 0) {
            /* Every count below belongs to rank 0 alone. There is no global total to hand at this
               point and reducing one for a log line would cost a collective on a hot path, so the
               line says whose numbers these are: a quiet line means rank 0 asked for nothing, NOT
               that the exchange did no work. The discovery walk and its per-peer bookkeeping run
               over the supply pool whatever any one rank asked for.
               The all-rank query total exists only on the broadcast path, where the queries are
               gathered; it is reported when it is real and omitted when it is not, rather than
               printed as a placeholder. */
            PRINT_STATUS("Ghost exchange (request-driven, %s, %s): rank 0 holds %d local + %d ghost "
                         "from %d queries; supply slots %d  [%.4f s]",
                         (spec->caller_name ? spec->caller_name : "?"),
                         (search_mode == NGB_SEARCH_ONEWAY ? "ONEWAY" : "SYMMETRIC"),
                         NumPart_before_ghost, NumGhostParticles,
                         n_local_queries, num_pool, t_ghost_total);
        }
    }
    /* Diagnostic: ghost composition + import-waste ratio (should be ~0% for
     * the request-driven path by construction since per-particle accept ran
     * before pack — provides direct A/B vs the legacy tile-overlap waste). */

    g_gx_corridor_diag.post_pay += MPI_Wtime() - post_pay_t0;
    g_gx_corridor_diag.caller_s[caller_class] += MPI_Wtime() - caller_t0 + (prepared ? prepared->build_seconds : 0.);
    free(send_home_idx);
    free(local_queries);
    bool need_ghost_prefetch = (!defer_local_stop && NumGhostParticles > 0 && !unpacked_on_device);
    if(!defer_local_stop && NumGhostParticles > 0 && unpacked_on_device && gizmo_gpu_memory_is_host_coherent()) {
        /* When device HBM is heavily occupied (free < 50% or canonical P+CellP >= 1/3 of HBM,
         * e.g., ~95-100 GB particle arrays on 180 GB HBM3e), UVM ghost-tail pages can be evicted
         * between steps; bulk-prefetch the active ghost range so downstream hydro_force/gradients
         * kernels do not hit 4-KiB demand page-fault storms on non-compact ghost fields. */
        size_t dev_free = 0, dev_total = 0;
        const size_t part_bytes = (size_t)(All.MaxPart > 0 ? All.MaxPart : 0) * sizeof(struct particle_data)
                                + (size_t)(All.MaxPartGas > 0 ? All.MaxPartGas : 0) * sizeof(struct gas_cell_data);
        if(gizmo_gpu_device_memory(&dev_free, &dev_total) && dev_total > 0
           && (dev_free * 2 < dev_total || part_bytes * 3 >= dev_total)) {
            need_ghost_prefetch = true;
        }
    }
    if(need_ghost_prefetch) {
        gpu_particles_arena_prefetch_range_to_device(NumPart_before_ghost, NumGhostParticles,
                                                     (supply_mask & GHOST_TYPE_0) != 0);
    }
    gx_corridor_diag_report();
    return GHOST_EXCHANGE_COMPLETED;
}

/* Public wrappers — each fills a spec, calls the single _impl. New callers
 * add a wrapper line; do not duplicate logic.
 *
 * radius_policy + j_radius_scale on the spec are part of the SSOT supply-side
 * contract.  Legacy non-runner wrappers explicitly pass
 * MODE_B_RADIUS_LEGACY_KERNEL_ALLTYPES + 1.0 to preserve their pre-policy
 * behavior byte-for-byte (raw P[j].KernelRadius * safety_factor as the
 * supply-side reach).  Runner Mode A passes Spec::radius_policy +
 * nlr_spec_symmetric_j_radius_scale<Spec>() via gizmo_request_filtered_ghost_import_fresh
 * — see ghost_symlist_lifecycle.h. */
void ghost_exchange(double safety_factor)
{
    /* Reach is P[j].KernelRadius (the legacy all-types policy) for every type,
     * times safety_factor. The per-type opener band is seeded from the
     * conservative source union (force_hmax_per_type_particle_radius) and
     * exchanged cross-rank on the nodes the export walk descends, so it bounds
     * this reach per type. */
    struct ghost_exchange_spec_t sp = {GHOST_TYPE_ALL, GHOST_TYPE_ALL, NGB_SEARCH_SYMMETRIC, safety_factor, "all_types", -1, NULL, NULL,
                                       MODE_B_RADIUS_LEGACY_KERNEL_ALLTYPES, 1.0};
    ghost_exchange_impl(&sp);
}
void ghost_exchange_hydro_full(const ghost_exchange_spec_t *spec)
{
    /* The record format is collective; storage placement is only a local
     * decision in the transport (a host-staged peer decodes the same record). */
    const bool direct = gizmo_mpi_gpu_direct_enabled();
    ghost_exchange_impl(spec, direct ? &gx_full_import_record : nullptr);
}

void ghost_exchange_hydro_all_gas(double safety_factor)
{
    ghost_exchange_spec_t sp = {GHOST_TYPE_0, GHOST_TYPE_0, NGB_SEARCH_SYMMETRIC, safety_factor,
                                "hydro_symmetric_all_gas", -1, nullptr, nullptr,
                                MODE_B_RADIUS_LEGACY_KERNEL_ALLTYPES, 1.0};
    ghost_exchange_impl(&sp, gizmo_mpi_gpu_direct_enabled() ? &gx_full_import_record : nullptr, true);
}

void ghost_exchange_hydro(double safety_factor)
{
    /* Gas-only supply at the legacy all-types kernel radius, which the per-type
     * node band is built from, so the band bounds this spec's reach. */
    struct ghost_exchange_spec_t sp = {GHOST_TYPE_0, GHOST_TYPE_0, NGB_SEARCH_SYMMETRIC, safety_factor, "hydro_symmetric", -1, NULL, NULL,
                                       MODE_B_RADIUS_LEGACY_KERNEL_ALLTYPES, 1.0};
#ifdef MHD_MODIFIED_GRADIENT
    ghost_exchange_hydro_full(&sp);
#else
    ghost_exchange_impl(&sp);
#endif
}
static ghost_exchange_spec_t gx_compact_hydro_spec(double safety_factor)
{
    return {GHOST_TYPE_0, GHOST_TYPE_0, NGB_SEARCH_SYMMETRIC, safety_factor, "hydro_symmetric_compact",
            -1, nullptr, nullptr, MODE_B_RADIUS_LEGACY_KERNEL_ALLTYPES, 1.0};
}

void ghost_exchange_hydro_compact(double safety_factor, const struct ghost_compact_record *import_rec,
                                  bool defer_forward_stop_poll)
{
    const auto sp = gx_compact_hydro_spec(safety_factor);
    ghost_exchange_impl(&sp, import_rec, false, nullptr, defer_forward_stop_poll);
}

/* Internal cross-step persistent boundary halo helpers (defined after gx_plan_run_impl). */
#if GIZMO_S2_HALO_CONFIG_OK && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
#define GIZMO_S2_HALO_ELIGIBLE 1
#else
#define GIZMO_S2_HALO_ELIGIBLE 0
#endif
static int  ghost_s2_preflight_vote_state(double safety_factor, int local_eligible_gas,
                                          const int *device_gas_ids, bool live_pool,
                                          bool backing_ready, int *certified_send_out);
static void ghost_s2_materialize_hit(const ghost_compact_record *import_rec, bool defer_forward_stop_poll);
static bool ghost_s2_try_build_and_import(double safety_factor, const ghost_compact_record *import_rec,
                                          bool backing_ready, bool defer_forward_stop_poll);
static void ghost_s2_note_bypass(void);
static void ghost_s2_release_all_internal(int &dev_fenced);

/* Only the globally selected ordinary Mode-A compact corridor calls here.
 * The readiness vote replaces its separate any-gas vote even if some rank
 * declined speculative device query preparation. */
bool ghost_exchange_hydro_compact_preflight(double safety_factor, const ghost_compact_record *import_rec,
                                            int local_eligible_gas, const int *device_gas_ids,
                                            int &any_global, double &import_t0, double &import_child0,
                                            bool defer_forward_stop_poll)
{
    if(NTask <= 1 || !import_rec || !import_rec->native_hydro) {return false;}
    const auto sp = gx_compact_hydro_spec(safety_factor);
    GxPreparedCompactQueries prepared;
    StepActiveDeviceView active;
    const bool live_pool = ghost_pool_is_live();
    const bool backing_ready = !live_pool && !gizmo_controlled_stop_local_reason()
        && gx_discrete_query_storage() && step_borrow_active_device(active)
        && active.is_discrete_device() && active.count >= 0;

    /* OTH-06 S2 check (0 extra collectives): encodes 0=hit_ok, 1=valid_bypass, 2=invalid_need_build
     * into readiness.max[2], certifying unique send slots BEFORE the collective vote on hit_ok. */
    int s2_certified_send = 0;
    const int s2_vote_state = ghost_s2_preflight_vote_state(
        safety_factor, local_eligible_gas, device_gas_ids, live_pool, backing_ready, &s2_certified_send);

    bool local_ready = backing_ready;
    bool attempted_build = false;
    if(s2_vote_state == 0) {
        /* Skip speculative query construction when locally certified for S2 hit; if a peer vetoes
         * S2, local_ready=false causes ghost_exchange_impl to build queries cleanly on miss. */
        local_ready = false;
    } else if(local_ready && active.count > 0) {
        /* A successful native filter retains a device lease even if it
         * selected no gas. That proves an empty query set on receive-only
         * ranks that still have active stars or dark matter. On discrete HBM,
         * every rank with eligible gas builds device_queries directly (~10 us,
         * non-finite check inside gx_sender_build_active_queries) so a single
         * low-count rank does not poison the 128-rank collective preflight. */
        local_ready = device_gas_ids && local_eligible_gas >= 0 && local_eligible_gas <= active.count;
        if(local_ready && local_eligible_gas > 0) {
            attempted_build = true;
            const double query_t0 = MPI_Wtime();
            const double prep_child0 = CPU_ChildCharged;
            /* The typed filter preserves eligible order. Keep stock's full
             * active-list capacity admission even though only gas is read. */
            prepared.device_queries = gx_sender_build_active_queries(device_gas_ids, local_eligible_gas,
                safety_factor, &prepared.count, false, active.count);
            prepared.build_seconds = MPI_Wtime() - query_t0;
            cpu_charge_child(CPU_GHOSTIMPORT_SYMM, cpu_minus_children(prepared.build_seconds, prep_child0));
            local_ready = prepared.device_queries && prepared.count == local_eligible_gas;
        }
    } else if(local_ready) {
        local_ready = local_eligible_gas == 0;
    }

    StepControlReduction readiness{};
    readiness.sum = prepared.count;
    readiness.max[0] = local_eligible_gas > 0;
    readiness.max[1] = !local_ready;
    readiness.max[2] = s2_vote_state;
    gizmo_reduce_step_control(readiness);
    any_global = readiness.max[0] != 0;
    if(!any_global) {
        if(s2_certified_send) {gpu_s2_propagate_outside_extent_after_fence();}
        return true;
    }

    /* Cleanup is a no-op on ranks with a valid prepared batch. A peer's
     * decline retains the collective query-finite poll on every rank. */
    ghost_exchange_cleanup();
    import_t0 = my_second();
    import_child0 = CPU_ChildCharged;

    /* Persistent halo hit (rank-uniform): materialize live ghosts from cloned topology + 1-round P2P. */
    if(readiness.max[2] == 0 && readiness.stop == 0) {
        ghost_s2_materialize_hit(import_rec, defer_forward_stop_poll);
        return true;
    }

    /* If any rank had valid==0 (max[2]==2), synchronize invalidation across all ranks and try one-pass
     * inflated S2 halo build (which ALSO serves as this step's live ghosts). Drain any locally certified
     * send-drift outside_extent flag BEFORE snapshot/s2_init_bins can reset d_flags. */
    if(readiness.max[2] == 2 && readiness.stop == 0) {
        if(s2_certified_send) {
            try { Kokkos::DefaultExecutionSpace().fence("s2_vetoed_send_drift"); } catch(...) {}
            gpu_s2_propagate_outside_extent_after_fence();
            s2_certified_send = 0;
        }
        ghost_s2_invalidate("peer_sync");
        if(ghost_s2_try_build_and_import(safety_factor, import_rec, backing_ready, defer_forward_stop_poll)) {
            return true;
        }
    } else if(readiness.max[2] == 1) {
        /* Bypass-without-destroy (e.g. hibin > B_halo): keep g_s2_halo intact! */
        ghost_s2_note_bypass();
    }

    const bool accepted = readiness.max[1] == 0 && readiness.stop == 0;
    const bool retain_local = local_ready && readiness.stop == 0;
    if(accepted) {
        prepared.global_count = readiness.sum;
        ++g_gx_corridor_diag.preflight_accepted;
        if(active.count > 0 && local_eligible_gas == 0) {++g_gx_corridor_diag.preflight_receive_only;}
    } else {
        ++g_gx_corridor_diag.preflight_declined;
        if(!local_ready) {
            if(live_pool) {++g_gx_corridor_diag.preflight_live_pool;}
            else if(!backing_ready) {++g_gx_corridor_diag.preflight_no_backing;}
            else if(attempted_build) {++g_gx_corridor_diag.preflight_query_build;}
            else {++g_gx_corridor_diag.preflight_query_shape;}
        }
        if(local_eligible_gas > 0 && local_ready) {
            if(retain_local) {++g_gx_corridor_diag.preflight_reused_declined;}
            else {++g_gx_corridor_diag.preflight_discarded_build;}
        }
    }
    ghost_exchange_impl(&sp, import_rec, false, retain_local ? &prepared : nullptr, defer_forward_stop_poll);
    if(s2_certified_send) {gpu_s2_propagate_outside_extent_after_fence();}
    return true;
}

void ghost_exchange_hydro_oneway(double safety_factor)
{
    /* ONEWAY opens on the query's own radius; the supply side bounds nothing here. */
    struct ghost_exchange_spec_t sp = {GHOST_TYPE_0, GHOST_TYPE_0, NGB_SEARCH_ONEWAY, safety_factor, "hydro_oneway", -1, NULL, NULL,
                                       MODE_B_RADIUS_LEGACY_KERNEL_ALLTYPES, 1.0};
    ghost_exchange_impl(&sp);
}


/*!
 * \brief Remove ghost particles after neighbor operations complete.
 *
 * Resets NumPart and N_gas to pre-exchange values. Must be called after
 * all neighbor loops (density, gradients, hydro force) that use ghosts.
 */
void ghost_exchange_cleanup(void)
{
    gx_drain_deferred_unpack_event();
    g_ghost_forward_stop_poll_deferred = false;
    if(NumPart_before_ghost < 0) return;
    g_ghost_home_dev_epoch = 0;   /* the device owner indices leave with the pool */
    /* Ghost slots are about to leave scope (NumPart shrinks back to local): the
     * neighbour indexes built over them go first (gpu_sidx_ghost_pool_cleanup). */
    gpu_sidx_ghost_pool_cleanup();
    ghost_refresh_stride_plan_clear();
    ghost_corridor_plan_clear();
    if(NumGhostParticles > GhostEpochHighWater) {GhostEpochHighWater = NumGhostParticles;}
    NumPart = NumPart_before_ghost;
    N_gas = N_gas_before_ghost;
    NumGhostParticles = 0;
    NumPart_before_ghost = -1;
    g_ghost_pool_current_ti = -1;   /* the pool the stamp described is gone */
    g_restored_send_slots_ti = -1;
    g_ghost_wb_max_rank_slots = -1;
    /* Free ghost provenance map */
    if(ghost_home_rank_map)  { free(ghost_home_rank_map);  ghost_home_rank_map = NULL; }
    if(ghost_home_index_map) { free(ghost_home_index_map); ghost_home_index_map = NULL; }
    free(ghost_wb_recv_count);
    ghost_wb_recv_count = ghost_wb_recv_disp = ghost_wb_send_count = ghost_wb_send_disp = NULL;
    gx_release_send_slots_device();
    if(ghost_send_home_idx)  { free(ghost_send_home_idx);  ghost_send_home_idx = NULL; }
    ghost_send_set_free(&ghost_send_home_set);
    ghost_send_home_count = 0;
    ghost_active_peers_clear();
    /* g_ghost_provenance_epoch is a monotonic stamp — NOT reset here. */
}

/* A ghost pool set aside between two uses of the same topology (the shared gas list kept for
 * the transport sub-steps).  Parking returns NumPart to the local count, exactly as a cleanup
 * does, so everything that runs in between sees no ghosts and may import and clean up pools of
 * its own; the parked provenance is held here, out of their reach.  Restoring puts the slot
 * layout back under a NEW provenance epoch with the values unspecified: the caller refreshes
 * them (ghost_refresh_values) before anything reads a ghost. */
static std::vector<int> g_active_peers;
static std::vector<int> g_parked_active_peers;
static int g_active_peers_valid = 0;
static int g_parked_active_peers_valid = 0;

static void ghost_active_peers_clear(void) { g_active_peers.clear(); g_active_peers_valid = 0; }

static void ghost_active_peers_rebuild_from_counts(void)
{
    g_active_peers.clear();
    g_active_peers_valid = 0;
    if(!ghost_wb_send_count || !ghost_wb_recv_count) {return;}
    try {
        for(int t = 0; t < NTask; t++) {
            if(ghost_wb_send_count[t] > 0 || ghost_wb_recv_count[t] > 0) {g_active_peers.push_back(t);}
        }
        g_active_peers_valid = 1;
    } catch(const std::bad_alloc &) {
        g_active_peers.clear();
        g_active_peers_valid = 0;
        gizmo_fatal_hard_exit_reviewed(90009004, "ghost active peers rebuild: allocation failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
}

long long ghost_wb_max_rank_slots(void)
{
    return g_ghost_wb_max_rank_slots;
}

/* The native reverse reports completion at the existing window note site. */
static double g_reverse_payload_started;
int ghost_wb_peer_topology(const int **peers_out, int *n_peers_out,
                           const int **fwd_send_cnt_out, const int **fwd_recv_cnt_out)
{
    if(ThisTask == 0) {g_reverse_payload_started = MPI_Wtime();}
    if(peers_out)        {*peers_out = nullptr;}
    if(n_peers_out)      {*n_peers_out = 0;}
    if(fwd_send_cnt_out) {*fwd_send_cnt_out = nullptr;}
    if(fwd_recv_cnt_out) {*fwd_recv_cnt_out = nullptr;}
    if(NumPart_before_ghost < 0 || !ghost_wb_send_count || !ghost_wb_recv_count || !g_active_peers_valid) {return 0;}
    if(peers_out)        {*peers_out = g_active_peers.empty() ? nullptr : g_active_peers.data();}
    if(n_peers_out)      {*n_peers_out = (int)g_active_peers.size();}
    if(fwd_send_cnt_out) {*fwd_send_cnt_out = ghost_wb_send_count;}
    if(fwd_recv_cnt_out) {*fwd_recv_cnt_out = ghost_wb_recv_count;}
    return 1;
}

static struct {
    int parked, num_local, num_gas_live, num_ghosts, send_home_count;
    int *home_rank, *home_index, *recv_count, *recv_disp, *send_count, *send_disp, *send_home_idx;
    int *send_home_dev, *home_dev;
    size_t home_dev_cap;
    int home_dev_valid;
    ghost_send_set_t send_home_set;
    integertime current_ti;
    long long identity_epoch;
    long long wb_max_rank_slots;
    uint64_t layout_generation;
    int slots_unclobbered;
    int inactive_gas_dirty;
} g_parked_pool = {};

static void gx_corridor_plan_park();
static void gx_corridor_plan_discard_parked();

int ghost_pool_park(void)
{
    gx_drain_deferred_unpack_event();
    if(NumPart_before_ghost < 0 || g_parked_pool.parked) {return 0;}
    const bool has_valid_home_dev = (g_ghost_home_dev_epoch != 0
                                     && g_ghost_home_dev_epoch == g_ghost_provenance_epoch
                                     && g_ghost_home_dev != nullptr);
    if(!has_valid_home_dev && !ghost_home_index_map && NumGhostParticles > 0) {
        gizmo_fatal_hard_exit_reviewed(90009004, "ghost park: owner provenance unavailable on host or device",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
    g_ghost_home_dev_epoch = 0;   /* live epoch cleared; ownership transfers to parked pool below */
    gpu_sidx_ghost_pool_cleanup();
    ghost_refresh_stride_plan_clear();
    gx_corridor_plan_park();
    if(NumGhostParticles > GhostEpochHighWater) {GhostEpochHighWater = NumGhostParticles;}
    g_parked_pool.parked = 1;
    g_parked_pool.current_ti = g_ghost_pool_current_ti;
    g_parked_pool.wb_max_rank_slots = g_ghost_wb_max_rank_slots;
    g_ghost_wb_max_rank_slots = -1;
    g_parked_pool.identity_epoch = g_supply_identity_epoch;
    g_parked_pool.layout_generation = particle_arena::layout_stamp().generation;
    g_parked_pool.slots_unclobbered = (g_ghost_pool_current_ti == All.Ti_Current
                                       && g_ghost_provenance_epoch != 0) ? 1 : 0;
    g_parked_pool.inactive_gas_dirty = 0;
    g_parked_pool.num_local = NumPart_before_ghost;    g_parked_pool.num_gas_live = N_gas;
    g_parked_pool.num_ghosts = NumGhostParticles;      g_parked_pool.send_home_count = ghost_send_home_count;
    g_parked_pool.home_rank = ghost_home_rank_map;     g_parked_pool.home_index = ghost_home_index_map;
    g_parked_pool.recv_count = ghost_wb_recv_count;    g_parked_pool.recv_disp = ghost_wb_recv_disp;
    g_parked_pool.send_count = ghost_wb_send_count;    g_parked_pool.send_disp = ghost_wb_send_disp;
    g_parked_pool.send_home_idx = ghost_send_home_idx;
    g_parked_pool.send_home_dev = g_ghost_send_home_dev;
    g_parked_pool.home_dev = has_valid_home_dev ? g_ghost_home_dev : nullptr;
    g_parked_pool.home_dev_cap = has_valid_home_dev ? g_ghost_home_dev_cap : 0;
    g_parked_pool.home_dev_valid = has_valid_home_dev ? 1 : 0;
    if(has_valid_home_dev) {
        g_ghost_home_dev = nullptr;
        g_ghost_home_dev_cap = 0;
    }
    g_parked_pool.send_home_set = ghost_send_home_set;
    g_parked_active_peers.swap(g_active_peers);
    g_active_peers.clear();
    g_parked_active_peers_valid = g_active_peers_valid;
    g_active_peers_valid = 0;
    ghost_home_rank_map = ghost_home_index_map = NULL;
    ghost_wb_recv_count = ghost_wb_recv_disp = ghost_wb_send_count = ghost_wb_send_disp = NULL;
    gx_invalidate_send_home_bitmap();
    ghost_send_home_idx = NULL; g_ghost_send_home_dev = nullptr; ghost_send_home_count = 0;
    ghost_send_home_set = {NULL, 0u, NULL, 0, 0, 0};
    NumPart = NumPart_before_ghost; N_gas = N_gas_before_ghost;
    NumGhostParticles = 0; NumPart_before_ghost = -1; g_ghost_pool_current_ti = -1;
    g_restored_send_slots_ti = -1;
    return 1;
}

void ghost_pool_note_parked_mutation(int slots_clobbered, int inactive_gas_dirty)
{
    if(!g_parked_pool.parked) {return;}
    if(slots_clobbered) {g_parked_pool.slots_unclobbered = 0;}
    if(inactive_gas_dirty) {g_parked_pool.inactive_gas_dirty = 1;}
}

int ghost_pool_parked_certificate(int *slots_unclobbered_out, int *inactive_gas_dirty_out)
{
    if(slots_unclobbered_out) {*slots_unclobbered_out = 0;}
    if(inactive_gas_dirty_out) {*inactive_gas_dirty_out = 1;}
    if(!g_parked_pool.parked || NumPart_before_ghost >= 0) {return 0;}
    const bool same_owners = (g_parked_pool.current_ti == All.Ti_Current
                              && g_parked_pool.identity_epoch == g_supply_identity_epoch
                              && g_parked_pool.layout_generation == particle_arena::layout_stamp().generation
                              && g_parked_pool.num_local == NumPart
                              && g_parked_pool.num_gas_live == N_gas);
    const int intact = (same_owners && g_parked_pool.slots_unclobbered) ? 1 : 0;
    if(slots_unclobbered_out) {*slots_unclobbered_out = intact;}
    if(inactive_gas_dirty_out) {*inactive_gas_dirty_out = intact ? g_parked_pool.inactive_gas_dirty : 1;}
    return intact;
}

int ghost_pool_restore(void)
{
    if(!g_parked_pool.parked || NumPart_before_ghost >= 0 || NumPart != g_parked_pool.num_local) {return 0;}
    if(!ghost_particle_slots_fit((long long)g_parked_pool.num_local + g_parked_pool.num_ghosts)) {return 0;}
    NumPart_before_ghost = g_parked_pool.num_local; N_gas_before_ghost = N_gas;
    NumGhostParticles = g_parked_pool.num_ghosts;
    NumPart = g_parked_pool.num_local + g_parked_pool.num_ghosts; N_gas = g_parked_pool.num_gas_live;
    ghost_home_rank_map = g_parked_pool.home_rank;     ghost_home_index_map = g_parked_pool.home_index;
    ghost_wb_recv_count = g_parked_pool.recv_count;    ghost_wb_recv_disp = g_parked_pool.recv_disp;
    ghost_wb_send_count = g_parked_pool.send_count;    ghost_wb_send_disp = g_parked_pool.send_disp;
    ghost_send_home_idx = g_parked_pool.send_home_idx; ghost_send_home_count = g_parked_pool.send_home_count;
    gx_release_send_slots_device();
    g_ghost_send_home_dev = g_parked_pool.send_home_dev;
    g_parked_pool.send_home_dev = nullptr;
    ghost_send_home_set = g_parked_pool.send_home_set;
    g_parked_pool.send_home_set = {NULL, 0u, NULL, 0, 0, 0};
    g_active_peers.swap(g_parked_active_peers);
    g_parked_active_peers.clear();
    g_active_peers_valid = g_parked_active_peers_valid;
    g_ghost_wb_max_rank_slots = g_parked_pool.wb_max_rank_slots;
    g_parked_active_peers_valid = 0;
    g_parked_pool.parked = 0;
    g_parked_pool.slots_unclobbered = 0;
    g_parked_pool.inactive_gas_dirty = 1;
    g_ghost_provenance_epoch++;   /* a new pool as far as anything keyed on imports is concerned */
    if(g_parked_pool.home_dev_valid && g_parked_pool.home_dev) {
        if(g_ghost_home_dev) {
            gizmo_gpu_free_device(g_ghost_home_dev);
        }
        g_ghost_home_dev = g_parked_pool.home_dev;
        g_ghost_home_dev_cap = g_parked_pool.home_dev_cap;
        g_ghost_home_dev_epoch = g_ghost_provenance_epoch;
    } else {
        g_ghost_home_dev_epoch = 0;
    }
    g_parked_pool.home_dev = nullptr;
    g_parked_pool.home_dev_cap = 0;
    g_parked_pool.home_dev_valid = 0;
    g_ghost_pool_current_ti = -1; /* values unspecified until refreshed */
    const bool same_owners = g_parked_pool.identity_epoch == g_supply_identity_epoch
        && g_parked_pool.layout_generation == particle_arena::layout_stamp().generation;
    g_restored_send_slots_ti = same_owners ? g_parked_pool.current_ti : -1;
    ghost_corridor_plan_clear();
    return 1;
}

void ghost_pool_discard_parked(void)
{
    gx_corridor_plan_discard_parked();
    if(!g_parked_pool.parked) {return;}
    free(g_parked_pool.home_rank); free(g_parked_pool.home_index);
    free(g_parked_pool.recv_count);
    free(g_parked_pool.send_home_idx);
    if(g_parked_pool.send_home_dev) {
        gx_recv_release_send_slots(g_parked_pool.send_home_dev);
        g_parked_pool.send_home_dev = nullptr;
    }
    if(g_parked_pool.home_dev) {
        gizmo_gpu_free_device(g_parked_pool.home_dev);
        g_parked_pool.home_dev = nullptr;
        g_parked_pool.home_dev_cap = 0;
    }
    g_parked_pool.home_dev_valid = 0;
    ghost_send_set_free(&g_parked_pool.send_home_set);
    g_parked_active_peers.clear();
    g_parked_active_peers_valid = 0;
    g_parked_pool.parked = 0;
    g_parked_pool.slots_unclobbered = 0;
    g_parked_pool.inactive_gas_dirty = 1;
}

/* Make refreshed host ghost values visible to the device. With unified-memory
   particles (P/CellP in Kokkos SharedSpace) this is a no-op: a host write to a
   ghost slot is coherent to the next kernel, and compact_xyzh caches Pos+h only
   (unchanged by a value refresh). This helper is ALWAYS in the refresh call path
   (never elided) so a backend with explicit host/device particle buffers (no
   unified-memory coherence) has ONE mandatory place to add an explicit
   host->device ghost copy. Parity with import: an import starts a new ghost
   provenance (which the neighbour index's ghost segment is keyed on); a value
   refresh changes neither Pos/h nor the slot set, so it does not -- but any
   explicit device copy import gains MUST be mirrored here. */
static inline void ghost_refresh_make_device_visible(int ghost_base, int ghost_count)
{
    (void)ghost_base; (void)ghost_count;
}

static int gx_compact_unfiltered_gpu_direct_exchange(const struct ghost_compact_record *rec,
                                                     const std::vector<int> &act_peers,
                                                     std::vector<MPI_Request> &reqs,
                                                     std::vector<MPI_Status> &statuses,
                                                     std::vector<int> &recv_exp_bytes);

static int ghost_refresh_values_with(const struct ghost_compact_record *rec,
                                     ghost_slot_predicate_fn pred = NULL, const void *pred_ctx = NULL,
                                     int restore_mode = 0)
{
    /* Fail-closed guards (production callers fall back to full cleanup+reimport).
       A non-NULL ghost_send_home_idx already implies an import happened with no
       cleanup since (cleanup NULLs it). */
    if(NTask <= 1) {
        if(rec && rec->on_pack_fenced && gizmo_controlled_stop_local_reason() == NULL) {
            (void)gx_settle_pack_hook_host_boundary(*rec, rec->bytes);
        }
        return GHOST_REFRESH_SKIP_SERIAL;
    }
    if(NumPart_before_ghost >= 0) {
        (void)gx_materialize_send_slots();   /* existing host refresh guard votes on failure */
    }
    int rc = GHOST_REFRESH_OK;
    if(NumPart_before_ghost < 0) {rc = GHOST_REFRESH_FAIL_NO_POOL;}
    else if(!ghost_send_home_idx || !ghost_wb_send_count || !ghost_wb_send_disp ||
            !ghost_wb_recv_count || !ghost_wb_recv_disp) {rc = GHOST_REFRESH_FAIL_NO_PROVENANCE;}
    else {
        /* Live-pool consistency: current pool counts must match the preserved
           provenance (topology unchanged; no intervening reimport with different
           totals). */
        long long send_tot = 0, recv_tot = 0;
        for(int t = 0; t < NTask; t++) { send_tot += ghost_wb_send_count[t]; recv_tot += ghost_wb_recv_count[t]; }
        if(NumPart != NumPart_before_ghost + NumGhostParticles ||
           recv_tot != (long long)NumGhostParticles ||
           send_tot != (long long)ghost_send_home_count) {rc = GHOST_REFRESH_FAIL_POOL_MUTATED;}
        /* A compact record normally carries no positions or kernel radii: it may only refresh a
           pool already current to this time, unless the caller explicitly uses restore_mode
           (compact restore of a parked pool, carrying Pos/KernelRadius/Mass/Type/TimeBin/etc.)
           which certifies/drifts send slots to All.Ti_Current below before the status collective. */
        if(rec && !restore_mode && g_ghost_pool_current_ti != All.Ti_Current) {rc = GHOST_REFRESH_FAIL_POOL_MUTATED;}
        if(restore_mode == 1 && (!rec || pred != NULL)) {rc = GHOST_REFRESH_FAIL_POOL_MUTATED;}
        if(restore_mode == 2 && (!rec || pred == NULL)) {rc = GHOST_REFRESH_FAIL_POOL_MUTATED;}
    }
    if(rc == GHOST_REFRESH_OK && restore_mode && g_restored_send_slots_ti != All.Ti_Current) {
        if(gx_certify_send_list_current(ghost_send_home_idx, ghost_send_home_count, All.Ti_Current) != 0) {
            rc = GHOST_REFRESH_FAIL_POOL_MUTATED;
        }
    }
    /* Prepare compact-refresh send/recv metadata locally before the single unconditional
       status/capacity collective so that a single-round compact refresh agrees on validity,
       filtering, capacity, and non-emptiness in one collective. A compact record requires
       g_ghost_pool_current_ti == All.Ti_Current (checked above), so every sent particle is
       already drifted to the current time. */
    static std::vector<int> sub_send_count, sub_send_disp, sub_recv_count, sub_recv_disp;
    static std::vector<int> sub_send_home_idx, sub_recv_target_slots;
    static std::vector<int> unfilt_peers, unfilt_recv_exp_bytes;
    static std::vector<MPI_Request> unfilt_reqs;
    static std::vector<MPI_Status>  unfilt_statuses;
    int send_tot_eff = 0, recv_tot_eff = 0;
    int fits_one_round = 0, has_data = 0;
    int can_unfilt_gpu_direct = 0;
    if(rc == GHOST_REFRESH_OK && rec != NULL) {
        if(pred != NULL) {
            try {
                sub_send_count.assign((size_t)NTask, 0); sub_send_disp.assign((size_t)NTask, 0);
                sub_recv_count.assign((size_t)NTask, 0); sub_recv_disp.assign((size_t)NTask, 0);
                const long long filter_work = (long long)ghost_send_home_count + (long long)NumGhostParticles;
                const int filter_work_i = (filter_work > (long long)INT_MAX) ? INT_MAX : (int)filter_work;
                if(gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, filter_work_i)) {
                    int *sc_out = sub_send_count.data();
                    int *rc_out = sub_recv_count.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
                    for(int t = 0; t < NTask; t++) {
                        const int sc = ghost_wb_send_count[t], sd = ghost_wb_send_disp[t];
                        int s_cnt = 0;
                        for(int k = 0; k < sc; k++) {
                            const int j = ghost_send_home_idx[sd + k];
                            if(j >= 0 && pred(j, pred_ctx)) {s_cnt++;}
                        }
                        sc_out[t] = s_cnt;
                        const int rc_t = ghost_wb_recv_count[t], rd = ghost_wb_recv_disp[t];
                        int r_cnt = 0;
                        for(int k = 0; k < rc_t; k++) {
                            if(pred(NumPart_before_ghost + rd + k, pred_ctx)) {r_cnt++;}
                        }
                        rc_out[t] = r_cnt;
                    }
                    int send_sub_tot = 0, recv_sub_tot = 0;
                    for(int t = 0; t < NTask; t++) {
                        sub_send_disp[(size_t)t] = send_sub_tot;
                        send_sub_tot += sc_out[t];
                        sub_recv_disp[(size_t)t] = recv_sub_tot;
                        recv_sub_tot += rc_out[t];
                    }
                    sub_send_home_idx.resize((size_t)send_sub_tot);
                    sub_recv_target_slots.resize((size_t)recv_sub_tot);
                    int *s_idx_out = sub_send_home_idx.data();
                    int *r_slot_out = sub_recv_target_slots.data();
                    const int *sd_out = sub_send_disp.data();
                    const int *rd_out = sub_recv_disp.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
                    for(int t = 0; t < NTask; t++) {
                        if(sc_out[t] > 0) {
                            const int sc = ghost_wb_send_count[t], sd = ghost_wb_send_disp[t];
                            int w = sd_out[t];
                            for(int k = 0; k < sc; k++) {
                                const int j = ghost_send_home_idx[sd + k];
                                if(j >= 0 && pred(j, pred_ctx)) {s_idx_out[w++] = j;}
                            }
                        }
                        if(rc_out[t] > 0) {
                            const int rc_t = ghost_wb_recv_count[t], rd = ghost_wb_recv_disp[t];
                            int w = rd_out[t];
                            for(int k = 0; k < rc_t; k++) {
                                const int g_slot = NumPart_before_ghost + rd + k;
                                if(pred(g_slot, pred_ctx)) {r_slot_out[w++] = g_slot;}
                            }
                        }
                    }
                    send_tot_eff = send_sub_tot;
                    recv_tot_eff = recv_sub_tot;
                } else {
                    sub_send_home_idx.clear(); sub_recv_target_slots.clear();
                    int send_sub_tot = 0, recv_sub_tot = 0;
                    for(int t = 0; t < NTask; t++) {
                        sub_send_disp[(size_t)t] = send_sub_tot;
                        const int sc = ghost_wb_send_count[t], sd = ghost_wb_send_disp[t];
                        for(int k = 0; k < sc; k++) {
                            const int j = ghost_send_home_idx[sd + k];
                            if(j >= 0 && pred(j, pred_ctx)) {sub_send_home_idx.push_back(j); sub_send_count[(size_t)t]++; send_sub_tot++;}
                        }
                        sub_recv_disp[(size_t)t] = recv_sub_tot;
                        const int rc_t = ghost_wb_recv_count[t], rd = ghost_wb_recv_disp[t];
                        for(int k = 0; k < rc_t; k++) {
                            const int g_slot = NumPart_before_ghost + rd + k;
                            if(pred(g_slot, pred_ctx)) {sub_recv_target_slots.push_back(g_slot); sub_recv_count[(size_t)t]++; recv_sub_tot++;}
                        }
                    }
                    send_tot_eff = send_sub_tot;
                    recv_tot_eff = recv_sub_tot;
                }
            } catch(const std::bad_alloc &) {
                /* Fold local OOM into the collective status reduction below so all ranks
                   take the fail-closed rebuild fallback together without stranding peers. */
                sub_send_home_idx.clear();
                sub_recv_target_slots.clear();
                rc = GHOST_REFRESH_FAIL_POOL_MUTATED;
            }
        } else {
            send_tot_eff = ghost_send_home_count;
            recv_tot_eff = NumGhostParticles;
        }
        if(rc == GHOST_REFRESH_OK) {
            has_data = (send_tot_eff > 0 || recv_tot_eff > 0) ? 1 : 0;
            const size_t rb = rec->bytes;
            const size_t send_slots = (size_t)(send_tot_eff > 0 ? send_tot_eff : 1);
            const size_t recv_slots = (size_t)(recv_tot_eff > 0 ? recv_tot_eff : 1);
            const size_t max_sz = (size_t)-1;
            /* Match gx_pack_and_forward_particle_exchange's exact staging blocks for rec != NULL:
               5 per-peer int[NTask] arrays + send_rec + recv_rec (7 blocks). */
            const size_t peer_bytes = 5 * gizmo_mymalloc_rounded_size((size_t)NTask * sizeof(int));
            /* Limit unfiltered GPU-direct exchange to synchronous records that do not rely on
             * h_slots/unpack_batch/prepare_host_pack (excludes the substep flux record) and when
             * the corridor wire owner is idle. Pre-allocate host metadata BEFORE the
             * collective vote so no rank can throw std::bad_alloc mid-exchange. */
            const bool allow_unfilt_gpu_direct = (!pred && !gx_compact_hydro_host_transport(rec)
                && (rec->pack_device != nullptr || rec->unpack_device != nullptr)
                && rec->unpack_batch == nullptr
                && rec->prepare_host_pack == nullptr);
            const size_t slot_lim = (rb > 0) ? ((allow_unfilt_gpu_direct ? (size_t)INT_MAX : max_sz) / rb) : 0;
            if(rb > 0 && send_slots <= slot_lim && recv_slots <= slot_lim) {
                const size_t b_send = gizmo_mymalloc_rounded_size(send_slots * rb);
                const size_t b_recv = gizmo_mymalloc_rounded_size(recv_slots * rb);
                if(b_send <= max_sz - b_recv && b_send + b_recv <= max_sz - peer_bytes) {
                    const size_t need_bytes = b_send + b_recv + peer_bytes;
                    if(need_bytes <= FreeBytes / 2 && gizmo_alloc_fits_this_rank(need_bytes, 7)) {
                        fits_one_round = 1;
                    }
                }
            }
            if(fits_one_round && allow_unfilt_gpu_direct) {
                try {
                    unfilt_peers.clear();
                    if(g_active_peers_valid) {
                        unfilt_peers = g_active_peers;
                    } else {
                        unfilt_peers.reserve((size_t)NTask);
                        for(int t = 0; t < NTask; t++) {
                            if(ghost_wb_send_count[t] > 0 || ghost_wb_recv_count[t] > 0) {
                                unfilt_peers.push_back(t);
                            }
                        }
                    }
                    const size_t np = unfilt_peers.size();
                    unfilt_reqs.resize(2 * np + 1);
                    unfilt_statuses.resize(2 * np + 1);
                    unfilt_recv_exp_bytes.clear();
                    unfilt_recv_exp_bytes.reserve(np);
                    can_unfilt_gpu_direct = 1;
                } catch(const std::bad_alloc &) {
                    unfilt_peers.clear();
                    unfilt_reqs.clear();
                    unfilt_statuses.clear();
                    unfilt_recv_exp_bytes.clear();
                    can_unfilt_gpu_direct = 0;
                }
            }
        }
    }

    /* Prepare any deferred host-export state before the single collective below so a
       stop raised during export rides the existing reduction with zero extra collectives.
       Settle on_pack_fenced even if rc != GHOST_REFRESH_OK so guard-failure returns never skip settlement. */
    if(rec && rec->on_pack_fenced && gizmo_controlled_stop_local_reason() == NULL) {
        (void)gx_settle_pack_hook_host_boundary(*rec, rec->bytes);
    }
    if(rc == GHOST_REFRESH_OK && rec && rec->prepare_host_pack && gizmo_controlled_stop_local_reason() == NULL) {
        rec->prepare_host_pack();
    }

    /* Every rank enters this single unconditional collective. Its global result
       exclusively selects: error return, aborted-export return, empty return,
       agreed single-round compact transport, or the general multi-round transport path. */
    int flags_local[7] = {
        (rc != GHOST_REFRESH_OK) ? 1 : 0,   /* [0]: any rank failed guard */
        (rec && pred) ? 0 : 1,              /* [1]: any rank unfiltered or non-compact */
        (rec && fits_one_round) ? 0 : 1,    /* [2]: any rank cannot take 1-round compact path */
        has_data,                           /* [3]: any rank has slots to send/recv */
        (rec && pred) ? 1 : 0,              /* [4]: any rank passed pred (detects mixed pred/!pred) */
        (rec && (rec->prepare_host_pack || rec->on_pack_fenced) && gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0, /* [5]: host pack prep or completion hook stopped */
        can_unfilt_gpu_direct ? 0 : 1       /* [6]: any rank cannot take pre-allocated unfiltered GPU-direct path */
    };
    int flags_global[7] = {0, 0, 0, 0, 0, 0, 1};
    MPI_Allreduce(flags_local, flags_global, 7, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(flags_global[5]) {
        if(gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(90009004, "ghost_refresh_values_with: peer aborted host pack prep",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        return GHOST_REFRESH_OK;
    }
    if(flags_global[0]) {return (rc != GHOST_REFRESH_OK) ? rc : GHOST_REFRESH_FAIL_ON_PEER;}

    /* Agreed single-round compact refresh: globally uniform rec != NULL, globally uniform
       pred vs !pred, and every rank fits all staging buffers inside half of FreeBytes. */
    const int uniform_filter = (flags_global[1] == 0) || (flags_global[4] == 0);
    if(flags_global[2] == 0 && uniform_filter) {
        if(flags_global[3] == 0) {
            if(restore_mode) {g_ghost_pool_current_ti = All.Ti_Current;}
            ghost_refresh_make_device_visible(NumPart_before_ghost, NumGhostParticles);
            return GHOST_REFRESH_OK;
        }
        const int use_filtered = (flags_global[1] == 0) ? 1 : 0;
        if(!use_filtered && flags_global[6] == 0) {
            const int local_exch_ok = gx_compact_unfiltered_gpu_direct_exchange(
                rec, unfilt_peers, unfilt_reqs, unfilt_statuses, unfilt_recv_exp_bytes);
            int exch_in[2] = {local_exch_ok ? 0 : 1, (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0};
            int exch_out[2] = {0, 0};
            MPI_Allreduce(exch_in, exch_out, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if(exch_out[0] != 0 || exch_out[1] != 0) {
                if(exch_out[1] != 0 && gizmo_controlled_stop_local_reason() == NULL) {
                    gizmo_request_controlled_stop(90009004,
                        "ghost_refresh_values_with: peer failed compact GPU-direct exchange",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                return local_exch_ok ? GHOST_REFRESH_FAIL_ON_PEER : GHOST_REFRESH_FAIL_POOL_MUTATED;
            }
        } else {
            const int local_exch_ok = gx_pack_and_forward_particle_exchange(
                use_filtered ? (sub_send_home_idx.empty() ? NULL : sub_send_home_idx.data()) : ghost_send_home_idx,
                use_filtered ? sub_send_count.data() : ghost_wb_send_count,
                use_filtered ? sub_send_disp.data()  : ghost_wb_send_disp,
                &P[NumPart_before_ghost], &CellP[NumPart_before_ghost],
                use_filtered ? sub_recv_count.data() : ghost_wb_recv_count,
                use_filtered ? sub_recv_disp.data()  : ghost_wb_recv_disp,
                rec,
                use_filtered ? (sub_recv_target_slots.empty() ? NULL : sub_recv_target_slots.data()) : NULL,
                /*agreed_one_round=*/1,
                /*host_pack_prepared=*/1);
            if(rec && (rec->pack_device != nullptr || rec->unpack_device != nullptr)) {
                int exch_in[2] = {local_exch_ok ? 0 : 1, (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0};
                int exch_out[2] = {0, 0};
                MPI_Allreduce(exch_in, exch_out, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                if(exch_out[0] != 0 || exch_out[1] != 0) {
                    if(exch_out[1] != 0 && gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(90009004,
                            "ghost_refresh_values_with: peer failed compact forward exchange",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    return local_exch_ok ? GHOST_REFRESH_FAIL_ON_PEER : GHOST_REFRESH_FAIL_POOL_MUTATED;
                }
            }
        }
        if(restore_mode) {g_ghost_pool_current_ti = All.Ti_Current;}
        ghost_refresh_make_device_visible(NumPart_before_ghost, NumGhostParticles);
        return GHOST_REFRESH_OK;
    }

    if(flags_global[1] == 0) {
        /* Multi-round filtered compact fallback: sub_* is already populated and
           g_ghost_pool_current_ti == All.Ti_Current already holds on every rank. */
        const int local_exch_ok = gx_pack_and_forward_particle_exchange(
            sub_send_home_idx.empty() ? NULL : sub_send_home_idx.data(),
            sub_send_count.data(), sub_send_disp.data(),
            &P[NumPart_before_ghost], &CellP[NumPart_before_ghost],
            sub_recv_count.data(), sub_recv_disp.data(),
            rec, sub_recv_target_slots.empty() ? NULL : sub_recv_target_slots.data(),
            /*agreed_one_round=*/0,
            /*host_pack_prepared=*/1);
        if(rec && (rec->pack_device != nullptr || rec->unpack_device != nullptr)) {
            int exch_in[2] = {local_exch_ok ? 0 : 1, (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0};
            int exch_out[2] = {0, 0};
            MPI_Allreduce(exch_in, exch_out, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if(exch_out[0] != 0 || exch_out[1] != 0) {
                if(exch_out[1] != 0 && gizmo_controlled_stop_local_reason() == NULL) {
                    gizmo_request_controlled_stop(90009004,
                        "ghost_refresh_values_with: peer failed multi-round compact forward exchange",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                return local_exch_ok ? GHOST_REFRESH_FAIL_ON_PEER : GHOST_REFRESH_FAIL_POOL_MUTATED;
            }
        }
        if(restore_mode) {g_ghost_pool_current_ti = All.Ti_Current;}
        ghost_refresh_make_device_visible(NumPart_before_ghost, NumGhostParticles);
        return GHOST_REFRESH_OK;
    }

    int ns = ghost_send_home_count;
    /* Re-pack current owner values via the SAME transport import uses, in the SAME
       send order (ghost_send_home_idx) that produced this pool.
       A compact record requires g_ghost_pool_current_ti == All.Ti_Current (checked above),
       so every sent particle is already drifted to the current time. */
    const int send_list_current = (rec || g_restored_send_slots_ti == All.Ti_Current)
        ? 0 : gx_certify_send_list_current(ghost_send_home_idx, ns, All.Ti_Current);
    /* Replay ONLY the forward transport, overwriting the EXISTING ghost slots at
       [NumPart_before_ghost, NumPart). Slots land at identical offsets by
       construction, so ghost_home_rank/index maps + any built CSR stay valid. */
    const int local_exch_ok = gx_pack_and_forward_particle_exchange(
        ghost_send_home_idx,
        ghost_wb_send_count, ghost_wb_send_disp,
        &P[NumPart_before_ghost], &CellP[NumPart_before_ghost],
        ghost_wb_recv_count, ghost_wb_recv_disp, rec,
        NULL, 0, /*host_pack_prepared=*/1);
    if(rec && (rec->pack_device != nullptr || rec->unpack_device != nullptr)) {
        int exch_in[2] = {local_exch_ok ? 0 : 1, (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0};
        int exch_out[2] = {0, 0};
        MPI_Allreduce(exch_in, exch_out, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(exch_out[0] != 0 || exch_out[1] != 0) {
            if(exch_out[1] != 0 && gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009004,
                    "ghost_refresh_values_with: peer failed fallback compact forward exchange",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            return local_exch_ok ? GHOST_REFRESH_FAIL_ON_PEER : GHOST_REFRESH_FAIL_POOL_MUTATED;
        }
    }
    /* The refresh re-packed at the current time, so the pool is current to it --
       re-stamp, or the guarantee would lag the pool it describes. Withheld when the
       advance did not complete, for the same reason the import path withholds it. */
    if(send_list_current == 0) {g_ghost_pool_current_ti = All.Ti_Current;}
    ghost_refresh_make_device_visible(NumPart_before_ghost, NumGhostParticles);
    return GHOST_REFRESH_OK;
}
int ghost_refresh_values(void) {return ghost_refresh_values_with(NULL);}
int ghost_refresh_values_compact(const struct ghost_compact_record *rec) {return ghost_refresh_values_with(rec);}
int ghost_refresh_values_compact_restore(const struct ghost_compact_record *rec)
{
    return ghost_refresh_values_with(rec, NULL, NULL, /*restore_mode=*/1);
}
int ghost_refresh_values_compact_filtered(const struct ghost_compact_record *rec,
                                          ghost_slot_predicate_fn pred, const void *ctx)
{
    return ghost_refresh_values_with(rec, pred, ctx);
}
int ghost_refresh_values_compact_filtered_restore(const struct ghost_compact_record *rec,
                                                  ghost_slot_predicate_fn pred, const void *ctx)
{
    return ghost_refresh_values_with(rec, pred, ctx, /*restore_mode=*/2);
}

/* =========================================================================
 * Pre-bucketed power-of-two stride refresh plan (for TRANSPORT_SUBCYCLE):
 * Built once per subcycle step with a single collective validation, sorting
 * each active peer's send/recv slots into contiguous stride-class buckets
 * c = 0..n_classes-1 (preserving exact relative k-order within each class).
 * Subsequent substeps run pure nearest-neighbor P2P with zero per-substep
 * MPI_Allreduce, zero NTask scans, zero mymalloc/myfree, and zero slot
 * re-filtering.
 * ========================================================================= */
namespace {
struct GhostStridePeer {
    int peer;
    int send_base;
    int recv_base;
    int send_end[16];   /* cumulative slot count in classes [0..c] */
    int recv_end[16];
};
struct GhostStridePlan {
    int valid = 0;
    int n_classes = 0;
    bool device_maps = false;
    unsigned long long epoch = 0;
    particle_arena::LayoutStamp layout{};
    integertime built_ti = -1; /* collectively agreed All.Ti_Current at build admission */
    size_t max_rec_bytes = 0;
    std::vector<GhostStridePeer> peers;
    std::vector<int> send_slots;
    std::vector<int> recv_slots;
    /* Lazily flattened per-class slot arrays & per-peer offsets so pack/unpack run as
     * ONE flat OpenMP parallel loop across all peers instead of serial <256 per-peer loops. */
    int flat_built[16] = {0};
    std::vector<int> send_flat[16];
    std::vector<int> recv_flat[16];
    std::vector<int> send_peer_off[16];
    std::vector<int> recv_peer_off[16];
    int    dev_flat_built[16] = {0};
    int   *d_send_flat[16] = {nullptr};
    size_t d_send_flat_cap[16] = {0};
    int   *d_recv_flat[16] = {nullptr};
    size_t d_recv_flat_cap[16] = {0};
    // The stride plan and kick export rows share the lifetime of this subcycle.
    // The device buffer is pooled across steps (bounded by GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES)
    // to avoid per-step device alloc/free/fence overhead.
    int   *d_kick_send = nullptr;
    size_t d_kick_send_cap_bytes = 0;
    size_t d_kick_send_bytes = 0;
    int    d_kick_send_active = 0;
    int    kick_send_dev_mode = 0;
    int    kick_send_dev_pending = 0;
    unsigned kick_send_dev_classes = 0;
    int    kick_send_dev_count = 0;
    int    kick_send_n_class_exp = 0;
    int    kick_send_class_exp[17] = {};
    int    kick_send_class_first_unchanged[16][17] = {};
    size_t kick_send_base[16] = {};
    std::vector<int> kick_send_end[16];
    /* One round in flight. Receives can be posted before the producer kernels. */
    int    async_prepared = 0;
    int    async_tag = 0;
    char  *async_recv_buf = nullptr;
    int    async_recv_slot = -1;
    int    async_pending = 0;
    int    async_c_idx = 0;
    size_t async_rb = 0;
    int    async_n_req = 0;
    int    async_n_recv_req = 0;
    int    async_tot_recv = 0;
    int    async_local_aborted = 0;
    int    async_testall_complete = 0;
    int    async_send_pin_alloc = 0;
    int    async_send_pin_ready = 0;
    int    async_recv_hybrid = 0;
    char  *async_recv_pin_buf = nullptr;
    size_t async_send_pin_bytes = 0;
    std::vector<int> async_send_pin_off;
    std::vector<int> async_recv_pin_off;
    std::vector<GxHybridCopyRun> async_send_runs;
    std::vector<GxHybridCopyRun> async_recv_runs;
};
/* Stable wire ownership. Parking a corridor plan moves only its maps and stamps. */
struct GhostPlanBuffers : GxMpiBuffers {
    GhostPlanBuffers(size_t xpmem_cap = GX_PLAN_STRIDE_XPMEM_CAP_BYTES) : xpmem_cap_bytes(xpmem_cap) {}
    GhostPlanBuffers(const GhostPlanBuffers &) = delete;
    GhostPlanBuffers &operator=(const GhostPlanBuffers &) = delete;
    size_t xpmem_cap_bytes = GX_PLAN_STRIDE_XPMEM_CAP_BYTES;
    unsigned int seq = 0;
    unsigned int unfiltered_seq = 0;
    std::vector<MPI_Request> reqs;
    std::vector<MPI_Status> statuses;
    char  *send_buf = nullptr;
    size_t send_cap = 0;
    int    send_pinned = 0;
    char  *recv_buf = nullptr;
    size_t recv_cap = 0;
    int    recv_pinned = 0;
    struct RecvSlot {
        char *buf = nullptr;
        size_t cap = 0;
        char *pin_buf = nullptr;
        size_t pin_cap = 0;
        char *pin_xpmem_buf = nullptr;
        size_t pin_xpmem_cap = 0;
        void *reader_done = nullptr;
        int in_use = 0;
    } recv[2];
    int next_slot = 0;
    /* Plain device buffers used only when MPI uses the host wire. */
    char *d_stage_send_buf = nullptr;
    size_t d_stage_send_cap = 0;
    RecvSlot stage_recv;
};
static GhostPlanBuffers g_stride_bufs(GX_PLAN_STRIDE_XPMEM_CAP_BYTES);
static GhostPlanBuffers g_corridor_bufs(GX_PLAN_CORRIDOR_XPMEM_CAP_BYTES);
static GhostStridePlan  g_stride_plan;
static GhostStridePlan  g_corridor_plan, g_parked_corridor_plan;
static constexpr size_t GIZMO_STRIDE_PLAN_PINNED_CAP_BYTES = 64ULL * 1024ULL * 1024ULL;
static constexpr size_t GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES   = 32ULL * 1024ULL * 1024ULL;
static unsigned long long g_tsub_diag_async_ok = 0;
static unsigned long long g_tsub_diag_async_decline = 0;
static unsigned long long g_tsub_diag_sync_calls = 0;
static unsigned long long g_tsub_diag_async_send_bytes = 0;
static unsigned long long g_tsub_diag_async_xpmem_bytes = 0;
static double g_tsub_diag_sync_s = 0;
static double g_tsub_diag_async_post_s = 0;
static double g_tsub_diag_waitall_s = 0;
static double g_tsub_diag_unpack_s = 0;
static unsigned long long g_tsub_balance_global_calls = 0;
static unsigned long long g_tsub_balance_calls = 0;
static unsigned long long g_tsub_balance_n_act = 0;
static unsigned long long g_tsub_balance_b_rows = 0;
static unsigned long long g_tsub_balance_n_rows = 0;
static unsigned long long g_tsub_balance_d_rows = 0;
static unsigned long long g_tsub_balance_pairs = 0;
static double g_tsub_balance_halo_s = 0;
static double g_tsub_balance_wait_base_s = 0;
static double g_tsub_work_scale = 1.0;

static void transport_substep_kick_note_window_stats_impl(unsigned long long n_act,
                                                          unsigned long long b_rows,
                                                          unsigned long long n_rows,
                                                          unsigned long long d_rows,
                                                          double halo_fence_s,
                                                          unsigned long long pairs_act = 0ULL)
{
    g_tsub_balance_calls++;
    g_tsub_balance_n_act += n_act;
    g_tsub_balance_b_rows += b_rows;
    g_tsub_balance_n_rows += n_rows;
    g_tsub_balance_d_rows += d_rows;
    g_tsub_balance_pairs += pairs_act;
    g_tsub_balance_halo_s += halo_fence_s;
}

static double ghost_refresh_stride_plan_wait_cum_s_impl(void)
{
    return g_tsub_diag_waitall_s;
}

static void ghost_refresh_stride_plan_report_balance_window_impl(void)
{
    g_tsub_balance_global_calls++;
    if((g_tsub_balance_global_calls % 100ULL) != 0ULL) {return;}

    const unsigned long long local_counts[7] = {
        g_tsub_balance_n_act, g_tsub_balance_b_rows,
        g_tsub_balance_n_rows, g_tsub_balance_d_rows, g_tsub_balance_calls,
        (g_tsub_balance_n_act >= 256ULL && g_tsub_balance_halo_s > 0.0001) ? 1ULL : 0ULL,
        g_tsub_balance_pairs};
    unsigned long long sum_counts[7] = {0, 0, 0, 0, 0, 0, 0};
    unsigned long long max_counts[7] = {0, 0, 0, 0, 0, 0, 0};
    MPI_Allreduce(local_counts, sum_counts, 7, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(local_counts, max_counts, 7, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);

    const int eligible = (g_tsub_balance_n_act >= 256ULL && g_tsub_balance_halo_s > 0.0001) ? 1 : 0;
    const double local_times[6] = {
        eligible ? g_tsub_balance_halo_s : 0.,
        g_tsub_diag_waitall_s - g_tsub_balance_wait_base_s,
        eligible ? g_tsub_balance_halo_s : 0.,
        eligible ? (double)g_tsub_balance_n_act : 0.,
        g_tsub_work_scale, -g_tsub_work_scale};
    double sum_times[6] = {0., 0., 0., 0., 0., 0.};
    double max_times[6] = {0., 0., 0., 0., 0., 0.};
    MPI_Allreduce(local_times, sum_times, 6, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(local_times, max_times, 6, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    struct { double value; int rank; } halo_loc = {local_times[0], ThisTask};
    struct { double value; int rank; } wait_loc = {local_times[1], ThisTask};
    struct { double value; int rank; } halo_maxloc = {0., 0};
    struct { double value; int rank; } wait_maxloc = {0., 0};
    MPI_Allreduce(&halo_loc, &halo_maxloc, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    MPI_Allreduce(&wait_loc, &wait_maxloc, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);

    const double eligible_halo = sum_times[2];
    const double eligible_rows = sum_times[3];
    const double mean_halo = (eligible_halo > 0.0 && sum_counts[5] > 0) ? eligible_halo / (double)sum_counts[5] : 0.0;
    const double mean_rate = (eligible_rows > 0.0) ? eligible_halo / eligible_rows : 0.0;
    const double imbalance = (mean_halo > 0.0) ? halo_maxloc.value / mean_halo : 0.0;
    if(NTask > 1 && eligible && eligible_rows > 0.0 && imbalance >= 1.10) {
        const double rank_rate = eligible ? g_tsub_balance_halo_s / (double)g_tsub_balance_n_act : 0.0;
        double raw_scale = (mean_rate > 0.0) ? rank_rate / mean_rate : 1.0;
        if(!std::isfinite(raw_scale)) {raw_scale = 1.0;}
        raw_scale = std::max(0.5, std::min(2.0, raw_scale));
        g_tsub_work_scale = std::max(0.5, std::min(2.0, 0.7 * g_tsub_work_scale + 0.3 * raw_scale));
    }

    const double ntasks = (double)(NTask > 0 ? NTask : 1);
    const double calls = (max_counts[4] > 0) ? (double)max_counts[4] : 1.0;
    if(ThisTask == 0 && max_counts[4] > 0) {
        printf("..tsub_balance (win=%llu): n_act max/mean=%.0f/%.0f (%.2fx) | pairs=%.0f/%.0f (%.2fx) | B=%.0f/%.0f (B/act=%.3f) N=%.0f/%.0f D=%.0f/%.0f | halo_ms=%.2f/%.2f (r%d) | rate_ms/act=%.5g mean=%.5g imb=%.2fx | scale=%.3f/%.3f | wait_ms=%.2f/%.2f (r%d)\n",
               max_counts[4],
               (double)max_counts[0] / calls,
               (double)sum_counts[0] / calls / ntasks,
               sum_counts[0] > 0 ? (double)max_counts[0] * ntasks / (double)sum_counts[0] : 0.,
               (double)max_counts[6] / calls,
               (double)sum_counts[6] / calls / ntasks,
               sum_counts[6] > 0 ? (double)max_counts[6] * ntasks / (double)sum_counts[6] : 0.,
               (double)max_counts[1] / calls, (double)sum_counts[1] / calls / ntasks,
               sum_counts[0] > 0 ? (double)sum_counts[1] / (double)sum_counts[0] : 0.,
               (double)max_counts[2] / calls, (double)sum_counts[2] / calls / ntasks,
               (double)max_counts[3] / calls, (double)sum_counts[3] / calls / ntasks,
               max_times[0] * 1000. / calls, mean_halo * 1000. / calls, halo_maxloc.rank,
               eligible ? g_tsub_balance_halo_s * 1000. / (double)g_tsub_balance_n_act : 0., mean_rate * 1000.,
               imbalance, -max_times[5], max_times[4],
               max_times[1] * 1000. / calls, sum_times[1] * 1000. / calls / ntasks, wait_maxloc.rank);
        fflush(stdout);
    }
    g_tsub_balance_wait_base_s = g_tsub_diag_waitall_s;
    g_tsub_balance_calls = 0;
    g_tsub_balance_n_act = 0;
    g_tsub_balance_b_rows = 0;
    g_tsub_balance_n_rows = 0;
    g_tsub_balance_d_rows = 0;
    g_tsub_balance_pairs = 0;
    g_tsub_balance_halo_s = 0.;
}

static void gx_stride_free_buf(char *&buf, size_t &cap, int &pinned)
{
    if(buf) {
        if(pinned) {gizmo_gpu_free_pinned_host(buf);}
        else       {free(buf);}
        buf = nullptr; cap = 0; pinned = 0;
    }
}

static size_t gx_plan_dev_flat_total_cap_bytes(const GhostStridePlan &plan)
{
    size_t tot = plan.d_kick_send_cap_bytes;
    for(int c = 0; c < 16; c++) {
        tot += (plan.d_send_flat_cap[c] + plan.d_recv_flat_cap[c]) * sizeof(int);
    }
    return tot;
}
static size_t gx_stride_dev_flat_total_cap_bytes(void)
{
    return gx_plan_dev_flat_total_cap_bytes(g_stride_plan) + gx_plan_dev_flat_total_cap_bytes(g_corridor_plan)
        + gx_plan_dev_flat_total_cap_bytes(g_parked_corridor_plan);
}

static void     *g_kick_send_done_event = nullptr;
static bool      g_kick_send_meta_inflight = false;

static int gx_stride_fence_device_safe(int &fenced)
{
    if(fenced) {return 1;}
    try {
        gizmo_gpu_fence_device();
        fenced = 1;
        g_kick_send_meta_inflight = false;
        ghost_plan_device_recv_fenced();
        return 1;
    } catch(...) {
        try { gizmo_gpu_fence_device(); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "gx_stride_fence_device_safe: recovery fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "gx_stride_fence_device_safe: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        /* Recovery fence succeeded, so the device is drained and freeing old buffers is safe;
         * still record a controlled stop and return 0 so callers abort any new device allocation. */
        fenced = 1;
        g_kick_send_meta_inflight = false;
        ghost_plan_device_recv_fenced();
        gizmo_request_controlled_stop(90009001, "gx_stride_fence_device_safe: device fence failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }
}

static void gx_stride_free_dev_buf(char *&buf, size_t &cap, int &fenced)
{
    if(buf) {
        gx_stride_fence_device_safe(fenced);
        gizmo_gpu_free_mpi_direct(buf);
        buf = nullptr; cap = 0;
    }
}

static void gx_kick_send_reset_state(GhostStridePlan &plan)
{
    plan.d_kick_send_active = 0;
    plan.d_kick_send_bytes = 0;
    plan.kick_send_dev_mode = 0;
    plan.kick_send_dev_pending = 0;
    plan.kick_send_dev_classes = 0;
    plan.kick_send_dev_count = 0;
    plan.kick_send_n_class_exp = 0;
}

static int gx_plan_free_kick_send(GhostStridePlan &plan, int &fenced)
{
    gx_kick_send_reset_state(plan);
    int clean = 1;
    if(plan.d_kick_send) {
        clean &= gx_stride_fence_device_safe(fenced);
        gizmo_gpu_free_device_unfenced(plan.d_kick_send);
        plan.d_kick_send = nullptr;
        plan.d_kick_send_cap_bytes = 0;
    }
    return clean;
}

static std::vector<uint64_t> g_kick_send_lut;
static uint32_t g_kick_send_lut_gen = 0;
static std::vector<int> g_kick_send_packed_scratch;
static std::vector<int> g_kick_send_bin_scratch;
static std::vector<int> g_kick_send_ends_scratch[16];
static constexpr size_t GIZMO_KICK_SEND_LUT_MAX_ENTRIES = 8ULL * 1024ULL * 1024ULL; /* 64 MiB cap */

/* Persistent device scratch for GPU-resident kick-send fanout builder (OTH-01+02+07). */
static uint64_t *g_d_kick_send_lut = nullptr;
static int       g_d_kick_send_lut_cap = 0;
static uint32_t  g_d_kick_send_lut_gen = 0;
static int      *g_d_kick_send_cnt = nullptr;
static int       g_d_kick_send_cnt_cap = 0;
static int      *g_d_kick_send_off = nullptr;
static int       g_d_kick_send_off_cap = 0;
static int      *g_d_kick_send_bin = nullptr;
static size_t    g_d_kick_send_bin_cap = 0;
static int      *g_d_kick_send_meta = nullptr;
static int      *g_h_kick_send_meta_pin = nullptr;
static constexpr int GIZMO_KICK_SEND_META_INTS = 1 + 16 * 17; /* [0]=dup_flag, [1+c*17+k]=first_unchanged */

static size_t gx_kick_send_dev_scratch_cap_bytes(void)
{
    size_t b = 0;
    if(g_d_kick_send_lut) {b += (size_t)g_d_kick_send_lut_cap * sizeof(uint64_t);}
    if(g_d_kick_send_cnt) {b += (size_t)g_d_kick_send_cnt_cap * sizeof(int);}
    if(g_d_kick_send_off) {b += (size_t)g_d_kick_send_off_cap * sizeof(int);}
    if(g_d_kick_send_bin) {b += g_d_kick_send_bin_cap * sizeof(int);}
    if(g_d_kick_send_meta) {b += (size_t)GIZMO_KICK_SEND_META_INTS * sizeof(int);}
    if(g_ghost_send_home_dev_bmp) {b += (size_t)g_ghost_send_home_dev_bmp_cap * sizeof(unsigned char);}
    return b;
}

static void gx_release_kick_send_dev_scratch(int &fenced)
{
    if(g_d_kick_send_lut || g_d_kick_send_cnt || g_d_kick_send_off || g_d_kick_send_bin
       || g_d_kick_send_meta || g_h_kick_send_meta_pin || g_ghost_send_home_dev_bmp
       || g_kick_send_meta_inflight) {
        (void)gx_stride_fence_device_safe(fenced);
    }
    if(g_kick_send_done_event) {gizmo_gpu_stream_event_destroy(g_kick_send_done_event); g_kick_send_done_event = nullptr;}
    if(g_d_kick_send_lut) {gizmo_gpu_free_device_unfenced(g_d_kick_send_lut); g_d_kick_send_lut = nullptr; g_d_kick_send_lut_cap = 0; g_d_kick_send_lut_gen = 0;}
    if(g_d_kick_send_cnt) {gizmo_gpu_free_device_unfenced(g_d_kick_send_cnt); g_d_kick_send_cnt = nullptr; g_d_kick_send_cnt_cap = 0;}
    if(g_d_kick_send_off) {gizmo_gpu_free_device_unfenced(g_d_kick_send_off); g_d_kick_send_off = nullptr; g_d_kick_send_off_cap = 0;}
    if(g_d_kick_send_bin) {gizmo_gpu_free_device_unfenced(g_d_kick_send_bin); g_d_kick_send_bin = nullptr; g_d_kick_send_bin_cap = 0;}
    if(g_d_kick_send_meta) {gizmo_gpu_free_device_unfenced(g_d_kick_send_meta); g_d_kick_send_meta = nullptr;}
    if(g_h_kick_send_meta_pin) {gizmo_gpu_free_pinned_host(g_h_kick_send_meta_pin); g_h_kick_send_meta_pin = nullptr;}
    if(g_ghost_send_home_dev_bmp) {
        gizmo_gpu_free_device_unfenced(g_ghost_send_home_dev_bmp);
        g_ghost_send_home_dev_bmp = nullptr;
        g_ghost_send_home_dev_bmp_cap = 0;
        g_ghost_send_home_dev_bmp_span = 0;
        g_ghost_send_home_dev_bmp_epoch = 0;
    }
}

static int gx_plan_free_dev_flat_class(GhostStridePlan &plan, int c, int &fenced)
{
    int clean = 1;
    plan.dev_flat_built[c] = 0;
    if(plan.d_send_flat[c]) {
        clean &= gx_stride_fence_device_safe(fenced);
        gizmo_gpu_free_device_unfenced(plan.d_send_flat[c]);
        plan.d_send_flat[c] = nullptr;
        plan.d_send_flat_cap[c] = 0;
    }
    if(plan.d_recv_flat[c]) {
        clean &= gx_stride_fence_device_safe(fenced);
        gizmo_gpu_free_device_unfenced(plan.d_recv_flat[c]);
        plan.d_recv_flat[c] = nullptr;
        plan.d_recv_flat_cap[c] = 0;
    }
    return clean;
}

static int gx_stride_ensure_dev_buf(char *&buf, size_t &cap, size_t need, const char *label)
{
    if(need == 0) {return 1;}
    if(need > GIZMO_STRIDE_PLAN_PINNED_CAP_BYTES) {return 0;}
    if(buf && cap >= need) {return 1;}
    if(!gizmo_device_has_room(need, 0.5)) {return 0;}
    return gizmo_gpu_grow_mpi_direct(buf, cap, need, label);
}

static bool gx_plan_grow_wire(GhostPlanBuffers &wire, char *&buf, size_t &cap, size_t need, const char *label)
{
    if(&wire == &g_stride_bufs) {return gx_stride_ensure_dev_buf(buf, cap, need, label);}
    if(need == 0 || (buf && need <= cap)) {return true;}
    return gizmo_device_has_room(need, 0.5) && gizmo_gpu_grow_mpi_direct(buf, cap, need, label);
}

static int gx_plan_recv_slot_wait(GhostPlanBuffers::RecvSlot &slot)
{
    if(!slot.in_use) {return 1;}
    if(slot.reader_done && gizmo_gpu_stream_event_sync(slot.reader_done) != 0) {return 0;}
    slot.in_use = 0;
    return 1;
}

static int gx_plan_recv_slot_poll(GhostPlanBuffers::RecvSlot &slot, bool allow_wait = true)
{
    if(!slot.in_use) {return 1;}
    if(!slot.reader_done) {return allow_wait ? 1 : 0;}
    const int status = gizmo_gpu_stream_event_query(slot.reader_done);
    if(status == 1) {
        slot.in_use = 0;
        return 1;
    }
    if(status < 0) {return allow_wait ? gx_plan_recv_slot_wait(slot) : 0;}
    return allow_wait ? 1 : 0;
}

static int gx_plan_recv_acquire(GhostPlanBuffers &wire, size_t need, int &slot_idx, const char *label)
{
    for(int i = 0; i < 2; i++) {
        if(!gx_plan_recv_slot_poll(wire.recv[i])) {return 0;}
    }
    const int preferred = (wire.next_slot & 1);
    int chosen = -1;
    for(int pass = 0; pass < 2; pass++) {
        const int i = (pass == 0) ? preferred : (1 - preferred);
        if(!wire.recv[i].in_use) {chosen = i; break;}
    }
    if(&wire == &g_corridor_bufs && (chosen < 0 || wire.recv[chosen].cap < need)) {
        for(int i = 0; i < 2; ++i) {
            if(wire.recv[i].cap >= need && !wire.recv[i].in_use) {
                chosen = i;
                break;
            }
        }
        if(chosen < 0 || wire.recv[chosen].cap < need) {
            for(int i = 0; i < 2; ++i) {
                if(wire.recv[i].cap >= need) {
                    if(!gx_plan_recv_slot_wait(wire.recv[i])) {return 0;}
                    chosen = i;
                    break;
                }
            }
        }
    }
    if(chosen < 0) {
        chosen = preferred;
        if(!gx_plan_recv_slot_wait(wire.recv[chosen])) {return 0;}
    }
    GhostPlanBuffers::RecvSlot &slot = wire.recv[chosen];
    if(slot.cap < need) {
        if(slot.in_use && !gx_plan_recv_slot_wait(slot)) {return 0;}
        /* Retain prior MPI-exposed VA until shutdown via gizmo_gpu_grow_mpi_direct (Cray GTL IPC safety). */
        if(!gx_plan_grow_wire(wire, slot.buf, slot.cap, need, label)) {return 0;}
    }
    if(!slot.reader_done) {
        slot.reader_done = gizmo_gpu_stream_event_create();
    }
    slot_idx = chosen;
    return 1;
}

static int gx_plan_recv_reader_record_on_exec(const Kokkos::DefaultExecutionSpace &exec,
                                              GhostPlanBuffers::RecvSlot &slot)
{
    if(!slot.reader_done) {
        slot.reader_done = gizmo_gpu_stream_event_create();
    }
    if(!slot.reader_done
       || gizmo_gpu_stream_event_record_on_exec(slot.reader_done, exec) != 0) {
        try {
            exec.fence("gx_plan_recv_slot_fallback_fence");
            slot.in_use = 0;
            return 1;
        } catch(...) {
            return 0;
        }
    }
    slot.in_use = 1;
    return 1;
}

static int gx_plan_recv_reader_record(GhostPlanBuffers::RecvSlot &slot)
{
    return gx_plan_recv_reader_record_on_exec(Kokkos::DefaultExecutionSpace(), slot);
}

static int gx_plan_recv_slot_record_on_exec(const Kokkos::DefaultExecutionSpace &exec,
                                            GhostPlanBuffers &wire, int slot_idx)
{
    if(slot_idx < 0 || slot_idx >= 2) {return 0;}
    if(!gx_plan_recv_reader_record_on_exec(exec, wire.recv[slot_idx])) {return 0;}
    wire.next_slot = 1 - slot_idx;
    return 1;
}

static int gx_plan_recv_slot_record(GhostPlanBuffers &wire, int slot_idx)
{
    return gx_plan_recv_slot_record_on_exec(Kokkos::DefaultExecutionSpace(), wire, slot_idx);
}

static void gx_plan_recv_slots_release(GhostPlanBuffers &wire)
{
    for(int i = 0; i < 2; i++) {
        GhostPlanBuffers::RecvSlot &slot = wire.recv[i];
        if(!gx_plan_recv_slot_wait(slot)) {
            gizmo_fatal_hard_exit_reviewed(90009003, "ghost receive slot did not drain at shutdown",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        if(slot.reader_done) {gizmo_gpu_stream_event_destroy(slot.reader_done); slot.reader_done = nullptr;}
        if(slot.buf) {
            gizmo_gpu_free_mpi_direct(slot.buf);
            slot.buf = nullptr;
            slot.cap = 0;
        }
        if(slot.pin_buf) {
            gizmo_gpu_free_pinned_host(slot.pin_buf);
            slot.pin_buf = nullptr;
            slot.pin_cap = 0;
        }
        if(slot.pin_xpmem_buf) {
            gizmo_gpu_free_pinned_host(slot.pin_xpmem_buf);
            slot.pin_xpmem_buf = nullptr;
            slot.pin_xpmem_cap = 0;
        }
        slot.in_use = 0;
    }
    wire.next_slot = 0;
}

static int gx_stride_ensure_stage_dev_buf(char *&buf, size_t &cap, size_t need, const char *label)
{
    if(need == 0) {return 1;}
    if(need > GIZMO_STRIDE_PLAN_PINNED_CAP_BYTES) {return 0;}
    if(buf && cap >= need) {return 1;}
    try {
        size_t want = (cap > 0 && need < cap * 2) ? (cap * 2) : need;
        if(want > GIZMO_STRIDE_PLAN_PINNED_CAP_BYTES) {want = GIZMO_STRIDE_PLAN_PINNED_CAP_BYTES;}
        if(!gizmo_device_has_room(want, 0.5)) {want = need;}
        if(!gizmo_device_has_room(want, 0.5)) {return 0;}
        char *nb = (char *) gizmo_gpu_alloc_device(want, label);
        if(!nb && want > need) {
            want = need;
            nb = (char *) gizmo_gpu_alloc_device(want, label);
        }
        if(!nb) {return 0;}
        if(buf) {
            int fenced = 0;
            if(!gx_stride_fence_device_safe(fenced)) {
                gizmo_gpu_free_device_unfenced(nb);
                return 0;
            }
            gizmo_gpu_free_device_unfenced(buf);
        }
        buf = nb;
        cap = want;
        return 1;
    } catch(...) {
        if(gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(90009001, "gx_stride_ensure_stage_dev_buf: device staging admission failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
}

static int gx_plan_ensure_dev_flat(GhostStridePlan &plan, int c_idx, const int *sflat, int tot_send, const int *rflat, int tot_recv)
{
    if(plan.dev_flat_built[c_idx]) {return 1;}
    const size_t ns = (size_t)(tot_send > 0 ? tot_send : 0);
    const size_t nr = (size_t)(tot_recv > 0 ? tot_recv : 0);
    const size_t need_s_bytes = ns * sizeof(int);
    const size_t need_r_bytes = nr * sizeof(int);
    const size_t cur_s_bytes = plan.d_send_flat_cap[c_idx] * sizeof(int);
    const size_t cur_r_bytes = plan.d_recv_flat_cap[c_idx] * sizeof(int);
    const size_t proj_s_bytes = (need_s_bytes > cur_s_bytes) ? need_s_bytes : cur_s_bytes;
    const size_t proj_r_bytes = (need_r_bytes > cur_r_bytes) ? need_r_bytes : cur_r_bytes;
    const size_t projected_class_bytes = proj_s_bytes + proj_r_bytes;
    if(projected_class_bytes > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {return 0;}
    const size_t cur_c_bytes = cur_s_bytes + cur_r_bytes;
    size_t other_bytes = gx_stride_dev_flat_total_cap_bytes() - cur_c_bytes;
    const size_t other_limit = GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES - projected_class_bytes;
    int fenced = 0;
    if(other_bytes > other_limit) {
        /* Cleared plans retain their maps for reuse. Reclaim only unbuilt
         * classes so the shared cap cannot strand that idle capacity. */
        for(auto *cached : {&g_stride_plan, &g_corridor_plan, &g_parked_corridor_plan}) {
            for(int c = 0; c < 16 && other_bytes > other_limit; c++) {
                if((cached == &plan && c == c_idx) || cached->dev_flat_built[c]) {continue;}
                const size_t bytes = (cached->d_send_flat_cap[c] + cached->d_recv_flat_cap[c]) * sizeof(int);
                if(!bytes) {continue;}
                if(!gx_plan_free_dev_flat_class(*cached, c, fenced)) {return 0;}
                other_bytes -= bytes;
            }
        }
    }
    if(other_bytes > other_limit) {return 0;}
    const size_t add_s = (ns > plan.d_send_flat_cap[c_idx]) ? need_s_bytes : 0;
    const size_t add_r = (nr > plan.d_recv_flat_cap[c_idx]) ? need_r_bytes : 0;
    if(add_s + add_r > 0 && !gizmo_device_has_room(add_s + add_r, 0.5)) {return 0;}
    if(ns > plan.d_send_flat_cap[c_idx]) {
        if(plan.d_send_flat[c_idx]) {
            if(!gx_stride_fence_device_safe(fenced)) {return 0;}
            gizmo_gpu_free_device_unfenced(plan.d_send_flat[c_idx]);
            plan.d_send_flat[c_idx] = nullptr; plan.d_send_flat_cap[c_idx] = 0;
        }
        int *p = (int *) gizmo_gpu_alloc_device(need_s_bytes, "gx_stride_dev_sflat");
        if(!p) {return 0;}
        plan.d_send_flat[c_idx] = p; plan.d_send_flat_cap[c_idx] = ns;
    }
    if(nr > plan.d_recv_flat_cap[c_idx]) {
        if(plan.d_recv_flat[c_idx]) {
            if(!gx_stride_fence_device_safe(fenced)) {return 0;}
            gizmo_gpu_free_device_unfenced(plan.d_recv_flat[c_idx]);
            plan.d_recv_flat[c_idx] = nullptr; plan.d_recv_flat_cap[c_idx] = 0;
        }
        int *p = (int *) gizmo_gpu_alloc_device(need_r_bytes, "gx_stride_dev_rflat");
        if(!p) {return 0;}
        plan.d_recv_flat[c_idx] = p; plan.d_recv_flat_cap[c_idx] = nr;
    }
    struct gizmo_gpu_copy_region regs[2];
    int nreg = 0;
    if(ns > 0) {regs[nreg++] = {plan.d_send_flat[c_idx], sflat, need_s_bytes};}
    if(nr > 0) {regs[nreg++] = {plan.d_recv_flat[c_idx], rflat, need_r_bytes};}
    if(nreg > 0) {
        if(!gizmo_gpu_copy_to_device_staged_batch(regs, nreg)) {return 0;}
        ghost_plan_device_recv_fenced();
    }
    plan.dev_flat_built[c_idx] = 1;
    return 1;
}
[[maybe_unused]] static int gx_stride_ensure_dev_flat(int c_idx, const int *sflat, int tot_send, const int *rflat, int tot_recv)
{
    return gx_plan_ensure_dev_flat(g_stride_plan, c_idx, sflat, tot_send, rflat, tot_recv);
}

static int gx_stride_ensure_buf(char *&buf, size_t &cap, int &pinned, size_t need, const char *label)
{
    const size_t req = (need > 0) ? need : 1;
    if(buf && cap >= req) {return 1;}
    gx_stride_free_buf(buf, cap, pinned);
    size_t alloc_sz = req;
    if(alloc_sz <= GIZMO_STRIDE_PLAN_PINNED_CAP_BYTES) {
        char *p = (char *) gizmo_gpu_alloc_pinned_host(alloc_sz, label);
        if(p) {buf = p; cap = alloc_sz; pinned = 1; return 1;}
    }
    char *p = (char *) malloc(alloc_sz);
    if(!p) {return 0;}
    buf = p; cap = alloc_sz; pinned = 0;
    return 1;
}

static inline int gx_floor_log2_pos(int k)
{
    int l = 0;
    while(k > 1) {k >>= 1; l++;}
    return l;
}
} /* anonymous namespace */

void transport_substep_kick_note_window_stats(unsigned long long n_act,
                                              unsigned long long b_rows,
                                              unsigned long long n_rows,
                                              unsigned long long d_rows,
                                              double halo_fence_s,
                                              unsigned long long pairs_act)
{
    transport_substep_kick_note_window_stats_impl(n_act, b_rows, n_rows, d_rows, halo_fence_s, pairs_act);
}

double ghost_refresh_stride_plan_wait_cum_s(void)
{
    return ghost_refresh_stride_plan_wait_cum_s_impl();
}

void ghost_refresh_stride_plan_report_balance_window(void)
{
    ghost_refresh_stride_plan_report_balance_window_impl();
}

static bool ghost_plan_device_recv_any_in_use(void)
{
    for(const auto *wire : {&g_stride_bufs, &g_corridor_bufs}) {
        for(const auto &slot : wire->recv) {if(slot.in_use) {return true;}}
        if(wire->stage_recv.in_use) {return true;}
    }
    return false;
}

void ghost_plan_device_recv_fenced(void)
{
    for(auto *wire : {&g_stride_bufs, &g_corridor_bufs}) {
        for(auto &slot : wire->recv) {slot.in_use = 0;}
        wire->stage_recv.in_use = 0;
    }
}

void ghost_stride_plan_device_recv_fenced(void)
{
    for(auto &slot : g_stride_bufs.recv) {slot.in_use = 0;}
    g_stride_bufs.stage_recv.in_use = 0;
}

static size_t gx_plan_flat_class_cap_bytes(const GhostStridePlan &plan, int c)
{
    return (plan.send_flat[c].capacity() + plan.recv_flat[c].capacity()
            + plan.send_peer_off[c].capacity() + plan.recv_peer_off[c].capacity()) * sizeof(int);
}

static size_t gx_stride_flat_total_cap_bytes(void)
{
    size_t tot = 0;
    for(int c = 0; c < 16; c++) {
        tot += gx_plan_flat_class_cap_bytes(g_stride_plan, c) + gx_plan_flat_class_cap_bytes(g_corridor_plan, c)
            + gx_plan_flat_class_cap_bytes(g_parked_corridor_plan, c);
    }
    return tot;
}

static void gx_plan_flat_release_class(GhostStridePlan &plan, int c)
{
    plan.flat_built[c] = 0;
    std::vector<int>().swap(plan.send_flat[c]);
    std::vector<int>().swap(plan.recv_flat[c]);
    std::vector<int>().swap(plan.send_peer_off[c]);
    std::vector<int>().swap(plan.recv_peer_off[c]);
}

static void gx_plan_clear_single(GhostStridePlan &plan, GhostPlanBuffers &wire, int &dev_fenced)
{
    if(plan.async_prepared) {
        (void)ghost_refresh_stride_plan_begin_async(plan.async_c_idx, plan.async_rb, 1);
    }
    if(plan.async_pending) {
        if(plan.async_n_req > 0 && !wire.reqs.empty()) {
            MPI_Waitall(plan.async_n_req, wire.reqs.data(), wire.statuses.data());
        }
        plan.async_pending = 0;
        plan.async_n_req = 0;
        plan.async_n_recv_req = 0;
        plan.async_tot_recv = 0;
        plan.async_local_aborted = 0;
        plan.async_testall_complete = 0;
        plan.async_send_pin_alloc = 0;
        plan.async_send_pin_ready = 0;
        plan.async_recv_hybrid = 0;
        plan.async_recv_pin_buf = nullptr;
    }
    for(auto &slot : wire.recv) {
        if(!gx_plan_recv_slot_wait(slot)) {
            gizmo_fatal_hard_exit_reviewed(90009003, "ghost plan reader drain failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
    }
    gx_kick_send_reset_state(plan);
    plan.valid = 0;
    plan.n_classes = 0;
    plan.device_maps = false;
    plan.epoch = 0;
    plan.built_ti = -1;
    plan.layout = {};
    plan.max_rec_bytes = 0;
    plan.peers.clear();
    plan.send_slots.clear();
    plan.recv_slots.clear();
    const size_t flat_cap_bytes = gx_stride_flat_total_cap_bytes();
    if(flat_cap_bytes > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES
       || g_kick_send_lut.capacity() * sizeof(uint64_t) > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {
        std::vector<uint64_t>().swap(g_kick_send_lut);
        g_kick_send_lut_gen = 0;
    }
    if(flat_cap_bytes > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES
       || (g_kick_send_packed_scratch.capacity() + g_kick_send_bin_scratch.capacity()) * sizeof(int) > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {
        std::vector<int>().swap(g_kick_send_packed_scratch);
        std::vector<int>().swap(g_kick_send_bin_scratch);
    }
    for(int c = 0; c < 16; c++) {
        if(flat_cap_bytes > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {
            gx_plan_flat_release_class(plan, c);
            std::vector<int>().swap(plan.kick_send_end[c]);
            std::vector<int>().swap(g_kick_send_ends_scratch[c]);
        } else {
            plan.flat_built[c] = 0;
            plan.send_flat[c].clear();
            plan.recv_flat[c].clear();
            plan.send_peer_off[c].clear();
            plan.recv_peer_off[c].clear();
            plan.kick_send_end[c].clear();
            g_kick_send_ends_scratch[c].clear();
        }
    }
    const size_t dev_flat_cap_bytes = gx_plan_dev_flat_total_cap_bytes(plan);
    if(dev_flat_cap_bytes > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {
        gx_plan_free_kick_send(plan, dev_fenced);
    }
    if(gx_kick_send_dev_scratch_cap_bytes() > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {
        gx_release_kick_send_dev_scratch(dev_fenced);
    }
    for(int c = 0; c < 16; c++) {
        if(dev_flat_cap_bytes > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {
            gx_plan_free_dev_flat_class(plan, c, dev_fenced);
        } else {
            plan.dev_flat_built[c] = 0;
        }
    }
}

static void gx_plan_trim_host(GhostPlanBuffers &wire, bool shutdown)
{
    if(shutdown || wire.send_cap > GIZMO_STRIDE_PLAN_PINNED_CAP_BYTES) {
        gx_stride_free_buf(wire.send_buf, wire.send_cap, wire.send_pinned);
    }
    if(shutdown || wire.recv_cap > GIZMO_STRIDE_PLAN_PINNED_CAP_BYTES) {
        gx_stride_free_buf(wire.recv_buf, wire.recv_cap, wire.recv_pinned);
    }
}

void ghost_corridor_plan_clear(void)
{
    ghost_corridor_plan_drain_prepared();
    int dev_fenced = 0;
    gx_plan_clear_single(g_corridor_plan, g_corridor_bufs, dev_fenced);
    gx_plan_trim_host(g_corridor_bufs, false);
}

void ghost_refresh_stride_plan_clear(void)
{
    int dev_fenced = 0;
    gx_plan_clear_single(g_stride_plan, g_stride_bufs, dev_fenced);
    gx_plan_trim_host(g_stride_bufs, false);
}

int ghost_refresh_stride_plan_gpu_direct_ready(void)
{
    return (g_stride_plan.valid && gizmo_mpi_gpu_direct_enabled() != 0
            && g_stride_plan.epoch == g_ghost_provenance_epoch
            && g_ghost_pool_current_ti == All.Ti_Current) ? 1 : 0;
}

static void gx_plan_release_single(GhostStridePlan &plan, int &dev_fenced)
{
    gx_plan_free_kick_send(plan, dev_fenced);
    for(int c = 0; c < 16; c++) {
        gx_plan_free_dev_flat_class(plan, c, dev_fenced);
        std::vector<int>().swap(plan.kick_send_end[c]);
        std::vector<int>().swap(g_kick_send_ends_scratch[c]);
    }
    std::vector<uint64_t>().swap(g_kick_send_lut);
    g_kick_send_lut_gen = 0;
    std::vector<int>().swap(g_kick_send_packed_scratch);
    std::vector<int>().swap(g_kick_send_bin_scratch);
    std::vector<GhostStridePeer>().swap(plan.peers);
    std::vector<int>().swap(plan.send_slots);
    std::vector<int>().swap(plan.recv_slots);
    for(int c = 0; c < 16; c++) {gx_plan_flat_release_class(plan, c);}
}

static void gx_corridor_plan_park()
{
    if(ghost_corridor_plan_is_valid()) {std::swap(g_corridor_plan, g_parked_corridor_plan);}
    else {ghost_corridor_plan_clear();}
}

static void gx_corridor_plan_discard_parked()
{
    int fenced = 0;
    gx_plan_release_single(g_parked_corridor_plan, fenced);
    g_parked_corridor_plan = {};
}

void ghost_corridor_plan_restore_parked(bool matching_layout)
{
    if(matching_layout && g_parked_corridor_plan.valid
       && g_parked_corridor_plan.built_ti == All.Ti_Current
       && g_parked_corridor_plan.layout.generation == particle_arena::layout_stamp().generation) {
        std::swap(g_corridor_plan, g_parked_corridor_plan);
        g_corridor_plan.epoch = g_ghost_provenance_epoch;
        g_corridor_plan.layout = particle_arena::layout_stamp();
    }
    gx_corridor_plan_discard_parked();
}

int ghost_corridor_plan_can_restore_now(size_t rec_bytes, int require_inactive_range,
                                        int require_active_range, int require_all_range)
{
    if(rec_bytes == 0 || gizmo_controlled_stop_local_reason() != nullptr) {return 0;}
    if(g_restored_send_slots_ti != All.Ti_Current) {return 0;}
    if(!gizmo_mpi_gpu_direct_enabled() || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_is_host_backend()) {return 0;}
    const GhostStridePlan &p = g_parked_corridor_plan;
    if(!p.valid || !p.device_maps || p.built_ti != All.Ti_Current
       || p.layout.generation != particle_arena::layout_stamp().generation
       || p.max_rec_bytes < rec_bytes) {return 0;}
    const size_t n_peers = p.peers.size();
    auto check_range = [&](int r, int &max_ns, int &max_nr) -> bool {
        if(!p.flat_built[r] || !p.dev_flat_built[r]) {return false;}
        if(p.send_peer_off[r].size() != n_peers + 1 || p.recv_peer_off[r].size() != n_peers + 1) {return false;}
        const int ns = p.send_peer_off[r].back();
        const int nr = p.recv_peer_off[r].back();
        if(ns < 0 || nr < 0) {return false;}
        if(ns > 0 && !p.d_send_flat[r]) {return false;}
        if(nr > 0 && !p.d_recv_flat[r]) {return false;}
        if((size_t)ns > SIZE_MAX / rec_bytes || (size_t)nr > SIZE_MAX / rec_bytes) {return false;}
        if(ns > max_ns) {max_ns = ns;}
        if(nr > max_nr) {max_nr = nr;}
        return true;
    };
    int max_ns = 0, max_nr = 0;
    if(require_all_range && !check_range(GHOST_CORRIDOR_ALL_GHOSTS, max_ns, max_nr)) {return 0;}
    if(require_inactive_range && !check_range(GHOST_CORRIDOR_INACTIVE_GAS, max_ns, max_nr)) {return 0;}
    if(require_active_range && !check_range(GHOST_CORRIDOR_ACTIVE_GAS, max_ns, max_nr)) {return 0;}
    if(g_corridor_bufs.reqs.size() < 2 * n_peers + 1 || g_corridor_bufs.statuses.size() < 2 * n_peers + 1) {return 0;}
    if(max_ns > 0 && (!g_corridor_bufs.d_send_buf || g_corridor_bufs.d_send_cap < (size_t)max_ns * rec_bytes)) {return 0;}
    if(max_nr > 0) {
        const size_t need_r = (size_t)max_nr * rec_bytes;
        /* Poll non-blocking first so completed async receive slots do not falsely decline
         * readiness; keep rejection on pending or query-error slots without blocking. */
        if(!gx_plan_recv_slot_poll(g_corridor_bufs.recv[0], /*allow_wait=*/false)
           || !gx_plan_recv_slot_poll(g_corridor_bufs.recv[1], /*allow_wait=*/false)) {return 0;}
        bool have_slot = false;
        for(int i = 0; i < 2; ++i) {
            if(g_corridor_bufs.recv[i].buf && g_corridor_bufs.recv[i].cap >= need_r
               && g_corridor_bufs.recv[i].reader_done != nullptr) {
                have_slot = true;
                break;
            }
        }
        if(!have_slot) {return 0;}
    }
    return 1;
}

int ghost_corridor_plan_preflight_parked_restore(size_t rec_bytes, int require_inactive_range,
                                                 int require_active_range, int require_all_range)
{
    if(rec_bytes == 0 || gizmo_controlled_stop_local_reason() != nullptr) {return 0;}
    if(g_restored_send_slots_ti != All.Ti_Current) {return 0;}
    if(!gizmo_mpi_gpu_direct_enabled() || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_gpu_is_host_backend()) {return 0;}
    const GhostStridePlan &p = g_parked_corridor_plan;
    if(!p.valid || !p.device_maps || p.built_ti != All.Ti_Current
       || p.layout.generation != particle_arena::layout_stamp().generation
       || p.max_rec_bytes < rec_bytes) {return 0;}
    const size_t n_peers = p.peers.size();
    auto check_range = [&](int r, int &max_ns, int &max_nr) -> bool {
        if(!p.flat_built[r] || !p.dev_flat_built[r]) {return false;}
        if(p.send_peer_off[r].size() != n_peers + 1 || p.recv_peer_off[r].size() != n_peers + 1) {return false;}
        const int ns = p.send_peer_off[r].back();
        const int nr = p.recv_peer_off[r].back();
        if(ns < 0 || nr < 0) {return false;}
        if(ns > 0 && !p.d_send_flat[r]) {return false;}
        if(nr > 0 && !p.d_recv_flat[r]) {return false;}
        if((size_t)ns > SIZE_MAX / rec_bytes || (size_t)nr > SIZE_MAX / rec_bytes) {return false;}
        if(ns > max_ns) {max_ns = ns;}
        if(nr > max_nr) {max_nr = nr;}
        return true;
    };
    int max_ns = 0, max_nr = 0;
    if(require_all_range && !check_range(GHOST_CORRIDOR_ALL_GHOSTS, max_ns, max_nr)) {return 0;}
    if(require_inactive_range && !check_range(GHOST_CORRIDOR_INACTIVE_GAS, max_ns, max_nr)) {return 0;}
    if(require_active_range && !check_range(GHOST_CORRIDOR_ACTIVE_GAS, max_ns, max_nr)) {return 0;}
    try {
        if(g_corridor_bufs.reqs.size() < 2 * n_peers + 1) {g_corridor_bufs.reqs.resize(2 * n_peers + 1);}
        if(g_corridor_bufs.statuses.size() < 2 * n_peers + 1) {g_corridor_bufs.statuses.resize(2 * n_peers + 1);}
    } catch(const std::bad_alloc &) {
        return 0;
    }
    const GxMpiBufferUse wire_use;
    if(max_ns > 0 && !gx_plan_grow_wire(g_corridor_bufs, g_corridor_bufs.d_send_buf, g_corridor_bufs.d_send_cap,
                                        (size_t)max_ns * rec_bytes, "gx_corridor_direct_send")) {
        return 0;
    }
    int slot = -1;
    if(max_nr > 0 && !gx_plan_recv_acquire(g_corridor_bufs, (size_t)max_nr * rec_bytes, slot,
                                           "gx_corridor_direct_recv")) {
        return 0;
    }
    return (gizmo_controlled_stop_local_reason() == nullptr) ? 1 : 0;
}

static int g_send_slots_borrow_count = 0;
void ghost_send_slots_borrow_begin(void) { g_send_slots_borrow_count++; }
void ghost_send_slots_borrow_end(void) { if(g_send_slots_borrow_count > 0) {g_send_slots_borrow_count--;} }

static bool gx_corridor_prepared_destroy_event(int &dev_fenced);

static int gx_mpi_buffers_trim_if_idle(bool shutdown)
{
    if(shutdown) {gx_drain_deferred_unpack_event();}
    if(g_ghost_mpi_buffers_in_use) {return 0;}
    ghost_corridor_plan_drain_prepared();
    int dev_fenced = 0, trimmed = 0;
    if(shutdown && gx_corridor_prepared_destroy_event(dev_fenced)) {
        trimmed = 1;
    }
    if(g_ghost_home_dev && (g_ghost_home_dev_epoch == 0 || ghost_home_index_map)) {
        gx_stride_fence_device_safe(dev_fenced);
        gizmo_gpu_free_device_unfenced(g_ghost_home_dev);
        g_ghost_home_dev = nullptr; g_ghost_home_dev_cap = 0; g_ghost_home_dev_epoch = 0;
        trimmed = 1;
    }
    if(g_ghost_send_home_dev && ghost_send_home_idx && g_send_slots_borrow_count == 0) {
        gx_stride_fence_device_safe(dev_fenced);
        gx_release_send_slots_device();
        trimmed = 1;
    }
    for(GxMpiBuffers *pool : {&g_forward_mpi_bufs, &g_forward_coherent_bufs, static_cast<GxMpiBuffers *>(&g_stride_bufs),
                              static_cast<GxMpiBuffers *>(&g_corridor_bufs)}) {
        if(pool == &g_stride_bufs && (g_stride_plan.async_prepared || g_stride_plan.async_pending)) {continue;}
        if(pool == &g_corridor_bufs && (g_corridor_plan.async_prepared || g_corridor_plan.async_pending)) {continue;}
        trimmed |= (pool->d_send_slots || pool->d_recv_slots);
        /* GTL may cache HIP IPC mappings after MPI and local readers complete. */
        if(shutdown || pool == &g_forward_coherent_bufs) {
            trimmed |= (pool->d_send_buf || pool->d_recv_buf);
            gx_stride_free_dev_buf(pool->d_send_buf, pool->d_send_cap, dev_fenced);
            gx_stride_free_dev_buf(pool->d_recv_buf, pool->d_recv_cap, dev_fenced);
        }
        if(shutdown) {
            if(pool->unpack_done_event) {
                gx_stride_fence_device_safe(dev_fenced);
                gizmo_gpu_stream_event_destroy(pool->unpack_done_event);
                pool->unpack_done_event = nullptr;
                trimmed = 1;
            }
            if(pool->pin_send_buf || pool->pin_recv_buf || pool->pin_xpmem_send || pool->pin_xpmem_recv) {
                gx_stride_fence_device_safe(dev_fenced);
                if(pool->pin_send_buf) {
                    gizmo_gpu_free_pinned_host(pool->pin_send_buf);
                    pool->pin_send_buf = nullptr;
                    pool->pin_send_cap = 0;
                }
                if(pool->pin_recv_buf) {
                    gizmo_gpu_free_pinned_host(pool->pin_recv_buf);
                    pool->pin_recv_buf = nullptr;
                    pool->pin_recv_cap = 0;
                }
                if(pool->pin_xpmem_send) {
                    gizmo_gpu_free_pinned_host(pool->pin_xpmem_send);
                    pool->pin_xpmem_send = nullptr;
                    pool->pin_xpmem_send_cap = 0;
                }
                if(pool->pin_xpmem_recv) {
                    gizmo_gpu_free_pinned_host(pool->pin_xpmem_recv);
                    pool->pin_xpmem_recv = nullptr;
                    pool->pin_xpmem_recv_cap = 0;
                }
                trimmed = 1;
            }
        }
        if(pool->d_send_slots) {
            gx_stride_fence_device_safe(dev_fenced);
            gizmo_gpu_free_device_unfenced(pool->d_send_slots);
            pool->d_send_slots = nullptr; pool->d_send_slots_cap = 0;
        }
        if(pool->d_recv_slots) {
            gx_stride_fence_device_safe(dev_fenced);
            gizmo_gpu_free_device_unfenced(pool->d_recv_slots);
            pool->d_recv_slots = nullptr; pool->d_recv_slots_cap = 0;
        }
        if(pool == &g_stride_bufs || pool == &g_corridor_bufs) {
            auto &wire = *static_cast<GhostPlanBuffers *>(pool);
            if(wire.d_stage_send_buf || wire.stage_recv.buf) {
                if(!gx_stride_fence_device_safe(dev_fenced)) {return trimmed;}
                if(wire.d_stage_send_buf) {
                    gizmo_gpu_free_device_unfenced(wire.d_stage_send_buf);
                    wire.d_stage_send_buf = nullptr;
                    wire.d_stage_send_cap = 0;
                }
                if(wire.stage_recv.buf) {
                    gizmo_gpu_free_device_unfenced(wire.stage_recv.buf);
                    wire.stage_recv.buf = nullptr;
                    wire.stage_recv.cap = 0;
                    wire.stage_recv.in_use = 0;
                }
                trimmed = 1;
            }
            if(shutdown) {
                if(wire.stage_recv.reader_done) {
                    gizmo_gpu_stream_event_destroy(wire.stage_recv.reader_done);
                    wire.stage_recv.reader_done = nullptr;
                }
                trimmed |= (wire.recv[0].buf != nullptr || wire.recv[1].buf != nullptr);
                gx_plan_recv_slots_release(wire);
            }
        }
    }
    return trimmed;
}

static int gx_corridor_map_scratch_trim(bool force);
static int gx_stride_build_scratch_trim(bool force);

extern "C" int ghost_device_staging_trim_if_idle(void)
{
    ghost_wakeup_scratch_trim_if_idle();
    int trimmed = gx_mpi_buffers_trim_if_idle(false);
    if(gx_corridor_map_scratch_trim(false)) {trimmed = 1;}
    if(gx_stride_build_scratch_trim(false)) {trimmed = 1;}
    return trimmed;
}

int ghost_mpi_buffers_trim_if_idle(void)
{
    return ghost_device_staging_trim_if_idle();
}

void ghost_refresh_stride_plan_release_all(void)
{
    ghost_wakeup_scratch_trim_if_idle();
    ghost_pool_discard_parked();
    ghost_refresh_stride_plan_clear();
    ghost_corridor_plan_clear();
    (void)gx_corridor_map_scratch_trim(true);
    (void)gx_stride_build_scratch_trim(true);
    for(auto *wire : {&g_stride_bufs, &g_corridor_bufs}) {
        gx_plan_trim_host(*wire, true);
        std::vector<MPI_Request>().swap(wire->reqs);
        std::vector<MPI_Status>().swap(wire->statuses);
    }
    int dev_fenced = 0;
    gx_mpi_buffers_trim_if_idle(true);
    if(gx_materialize_send_slots()) {gx_release_send_slots_device();}
    if(g_ghost_home_dev_epoch != 0) {(void)ghost_get_home_index();}
    g_ghost_home_dev_epoch = 0;
    if(g_ghost_home_dev) {
        gx_stride_fence_device_safe(dev_fenced);
        gizmo_gpu_free_device_unfenced(g_ghost_home_dev);
        g_ghost_home_dev = nullptr; g_ghost_home_dev_cap = 0;
    }
    if(g_gx_home_bad_dev) {
        gx_stride_fence_device_safe(dev_fenced);
        gizmo_gpu_free_device_unfenced(g_gx_home_bad_dev);
        g_gx_home_bad_dev = nullptr;
    }
    if(g_gx_home_bad_pin) {
        gx_stride_fence_device_safe(dev_fenced);
        gizmo_gpu_free_pinned_host(g_gx_home_bad_pin);
        g_gx_home_bad_pin = nullptr;
    }
    gx_release_kick_send_dev_scratch(dev_fenced);
    gx_corridor_plan_discard_parked();
    ghost_s2_release_all_internal(dev_fenced);
    gx_plan_release_single(g_stride_plan, dev_fenced);
    gx_plan_release_single(g_corridor_plan, dev_fenced);
}

static int gx_plan_build_host_flat_range(GhostStridePlan &plan, int flat_idx, int lo, int hi)
{
    if(plan.flat_built[flat_idx]) {return 1;}
    const int n_peers = (int)plan.peers.size();
    const int *sslots = plan.send_slots.data();
    const int *rslots = plan.recv_slots.data();
    int ts = 0, tr = 0;
    for(int p = 0; p < n_peers; p++) {
        const GhostStridePeer &pe = plan.peers[(size_t)p];
        const int sb = (lo > 0) ? pe.send_end[lo - 1] : 0;
        const int rb_i = (lo > 0) ? pe.recv_end[lo - 1] : 0;
        ts += pe.send_end[hi] - sb;
        tr += pe.recv_end[hi] - rb_i;
    }
    const size_t need_flat_bytes = ((size_t)ts + (size_t)tr + 2 * ((size_t)n_peers + 1)) * sizeof(int);
    size_t other_cap_bytes = gx_stride_flat_total_cap_bytes() - gx_plan_flat_class_cap_bytes(plan, flat_idx);
    if(other_cap_bytes + need_flat_bytes > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {
        for(int c = 0; c < 16; c++) {
            if(&plan == &g_stride_plan && c == flat_idx) {continue;}
            if(!g_stride_plan.flat_built[c]) {gx_plan_flat_release_class(g_stride_plan, c);}
        }
        for(int c = 0; c < 16; c++) {
            if(&plan == &g_corridor_plan && c == flat_idx) {continue;}
            if(!g_corridor_plan.flat_built[c]) {gx_plan_flat_release_class(g_corridor_plan, c);}
        }
        other_cap_bytes = gx_stride_flat_total_cap_bytes() - gx_plan_flat_class_cap_bytes(plan, flat_idx);
    }
    if(other_cap_bytes + need_flat_bytes > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {return 0;}
    try {
        auto &soff = plan.send_peer_off[flat_idx];
        auto &roff = plan.recv_peer_off[flat_idx];
        soff.resize((size_t)n_peers + 1);
        roff.resize((size_t)n_peers + 1);
        int run_s = 0, run_r = 0;
        for(int p = 0; p < n_peers; p++) {
            const GhostStridePeer &pe = plan.peers[(size_t)p];
            const int sb = (lo > 0) ? pe.send_end[lo - 1] : 0;
            const int rb_i = (lo > 0) ? pe.recv_end[lo - 1] : 0;
            soff[(size_t)p] = run_s; run_s += (pe.send_end[hi] - sb);
            roff[(size_t)p] = run_r; run_r += (pe.recv_end[hi] - rb_i);
        }
        soff[(size_t)n_peers] = run_s;
        roff[(size_t)n_peers] = run_r;
        auto &sflat = plan.send_flat[flat_idx];
        auto &rflat = plan.recv_flat[flat_idx];
        sflat.resize((size_t)ts);
        rflat.resize((size_t)tr);
        if(gx_stride_flat_total_cap_bytes() > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {
            soff.shrink_to_fit(); roff.shrink_to_fit(); sflat.shrink_to_fit(); rflat.shrink_to_fit();
        }
        if(gx_stride_flat_total_cap_bytes() <= GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_peers >= 4 && (ts + tr) >= 2048)
#endif
            for(int p = 0; p < n_peers; p++) {
                const GhostStridePeer &pe = plan.peers[(size_t)p];
                const int sb = (lo > 0) ? pe.send_end[lo - 1] : 0;
                const int rb_i = (lo > 0) ? pe.recv_end[lo - 1] : 0;
                const int ns = pe.send_end[hi] - sb;
                if(ns > 0) {memcpy(sflat.data() + soff[(size_t)p], sslots + pe.send_base + sb, (size_t)ns * sizeof(int));}
                const int nr = pe.recv_end[hi] - rb_i;
                if(nr > 0) {memcpy(rflat.data() + roff[(size_t)p], rslots + pe.recv_base + rb_i, (size_t)nr * sizeof(int));}
            }
            plan.flat_built[flat_idx] = 1;
            return 1;
        }
        gx_plan_flat_release_class(plan, flat_idx);
    } catch(const std::bad_alloc &) {
        gx_plan_flat_release_class(plan, flat_idx);
    }
    return 0;
}

static int gx_plan_build_host_flat_class(GhostStridePlan &plan, int c_idx)
{
    return gx_plan_build_host_flat_range(plan, c_idx, 0, c_idx);
}

static void gx_plan_preupload_device(GhostStridePlan &plan, GhostPlanBuffers &wire)
{
    if(!plan.valid || plan.peers.empty() || gizmo_mpi_gpu_direct_enabled() == 0
       || gizmo_gpu_is_host_backend()
       || plan.async_prepared || plan.async_pending) {return;}
    if(gizmo_controlled_stop_local_reason() != NULL) {return;}
    const int n_cls = plan.n_classes;
    const int n_peers = (int)plan.peers.size();
    if(n_cls <= 0 || n_cls > 16) {return;}
    const GxMpiBufferUse wire_use;

    /* Eagerly flatten all stride classes on host and batch-upload their device slot maps
     * in ONE gizmo_gpu_copy_to_device_staged_batch() call, eliminating per-class lazy upload
     * fences during mid-substep ghost exchanges. Invoked only after compact GPU-direct
     * transport admission so host-only/non-compact steps pay zero device allocation or H2D sync.
     * Strictly accounts all 16 classes against GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES and
     * gizmo_device_has_room; any overflow falls back cleanly to lazy gx_stride_ensure_dev_flat(). */
    for(int c = 0; c < n_cls; c++) {
        (void)gx_plan_build_host_flat_class(plan, c);
    }
    auto compute_budget = [&](size_t &proj_total_out, size_t &add_dev_out, int &n_ready_out) {
        size_t proj = gx_stride_dev_flat_total_cap_bytes();
        size_t add  = 0;
        int n_ready = 0;
        for(int c = 0; c < n_cls; c++) {
            if(!plan.flat_built[c] || plan.dev_flat_built[c]) {continue;}
            const size_t ns = (size_t)plan.send_peer_off[c][(size_t)n_peers];
            const size_t nr = (size_t)plan.recv_peer_off[c][(size_t)n_peers];
            const size_t sb = ns * sizeof(int), rb = nr * sizeof(int);
            const size_t cur_sb = plan.d_send_flat_cap[c] * sizeof(int);
            const size_t cur_rb = plan.d_recv_flat_cap[c] * sizeof(int);
            if(ns > plan.d_send_flat_cap[c]) {proj = proj - cur_sb + sb; add += sb;}
            if(nr > plan.d_recv_flat_cap[c]) {proj = proj - cur_rb + rb; add += rb;}
            n_ready++;
        }
        proj_total_out = proj;
        add_dev_out    = add;
        n_ready_out    = n_ready;
    };
    size_t proj_tot_bytes = 0, add_dev_bytes = 0;
    int n_ready_cls = 0;
    compute_budget(proj_tot_bytes, add_dev_bytes, n_ready_cls);
    if(n_ready_cls == 0) {return;}
    int fenced = 0;
    if(proj_tot_bytes > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {
        /* Reclaim retained device maps from any out-of-range or unbuilt class before declining. */
        for(int c = 0; c < 16; c++) {
            if(c >= n_cls || !plan.flat_built[c]) {
                if(!gx_plan_free_dev_flat_class(plan, c, fenced)) {return;}
            }
        }
        compute_budget(proj_tot_bytes, add_dev_bytes, n_ready_cls);
    }
    if(proj_tot_bytes > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {return;}
    if(add_dev_bytes > 0 && !gizmo_device_has_room(add_dev_bytes, 0.5)) {return;}

    struct gizmo_gpu_copy_region regs[32];
    int nreg = 0;
    int uploaded_cls[16] = {0};
    for(int c = 0; c < n_cls; c++) {
        if(!plan.flat_built[c] || plan.dev_flat_built[c]) {continue;}
        const size_t ns = (size_t)plan.send_peer_off[c][(size_t)n_peers];
        const size_t nr = (size_t)plan.recv_peer_off[c][(size_t)n_peers];
        if(ns > plan.d_send_flat_cap[c]) {
            if(plan.d_send_flat[c]) {
                if(!gx_stride_fence_device_safe(fenced)) {return;}
                gizmo_gpu_free_device_unfenced(plan.d_send_flat[c]);
                plan.d_send_flat[c] = nullptr; plan.d_send_flat_cap[c] = 0;
            }
            int *p = (int *)gizmo_gpu_alloc_device(ns * sizeof(int), "gx_stride_dev_sflat");
            if(!p) {return;}
            plan.d_send_flat[c] = p; plan.d_send_flat_cap[c] = ns;
        }
        if(nr > plan.d_recv_flat_cap[c]) {
            if(plan.d_recv_flat[c]) {
                if(!gx_stride_fence_device_safe(fenced)) {return;}
                gizmo_gpu_free_device_unfenced(plan.d_recv_flat[c]);
                plan.d_recv_flat[c] = nullptr; plan.d_recv_flat_cap[c] = 0;
            }
            int *p = (int *)gizmo_gpu_alloc_device(nr * sizeof(int), "gx_stride_dev_rflat");
            if(!p) {return;}
            plan.d_recv_flat[c] = p; plan.d_recv_flat_cap[c] = nr;
        }
        if(ns > 0) {regs[nreg++] = {plan.d_send_flat[c], plan.send_flat[c].data(), ns * sizeof(int)};}
        if(nr > 0) {regs[nreg++] = {plan.d_recv_flat[c], plan.recv_flat[c].data(), nr * sizeof(int)};}
        uploaded_cls[c] = 1;
    }
    if(nreg > 0 && !gizmo_gpu_copy_to_device_staged_batch(regs, nreg)) {return;}
    for(int c = 0; c < n_cls; c++) {
        if(uploaded_cls[c]) {plan.dev_flat_built[c] = 1;}
    }
    /* Also pre-allocate GPU-direct wire buffers up to the largest built class so
     * mid-substep overlapped exchanges never call hipMalloc/cudaMalloc while kernels run. */
    if(plan.max_rec_bytes > 0) {
        int max_send = 0, max_recv = 0;
        for(int c = 0; c < n_cls; c++) {
            if(!plan.dev_flat_built[c]) {continue;}
            const int ns = plan.send_peer_off[c][(size_t)n_peers];
            const int nr = plan.recv_peer_off[c][(size_t)n_peers];
            if(ns > max_send) {max_send = ns;}
            if(nr > max_recv) {max_recv = nr;}
        }
        if(max_send > 0) {
            (void)gx_plan_grow_wire(wire, wire.d_send_buf, wire.d_send_cap,
                                    (size_t)max_send * plan.max_rec_bytes, "gx_stride_dev_sbuf");
        }
        if(max_recv > 0 && gizmo_controlled_stop_local_reason() == NULL) {
            int recv_slot_idx = -1;
            (void)gx_plan_recv_acquire(wire, (size_t)max_recv * plan.max_rec_bytes,
                                       recv_slot_idx, "gx_stride_dev_rbuf");
        }
    }
}

void ghost_refresh_stride_plan_preupload_device(void)
{
    gx_plan_preupload_device(g_stride_plan, g_stride_bufs);
}

static int gx_stride_plan_build_host_local(const int *slot_stride, int slot_stride_len,
                                           int n_classes, size_t max_rec_bytes,
                                           std::vector<GhostStridePeer> &peers,
                                           std::vector<int> &send_slots,
                                           std::vector<int> &recv_slots)
{
    (void)gx_materialize_send_slots();
    int local_ok = 1;
    if(n_classes <= 0 || n_classes > 16 || max_rec_bytes == 0 || !slot_stride || slot_stride_len <= 0) {
        local_ok = 0;
    } else if(NumPart_before_ghost < 0 || !ghost_send_home_idx || !ghost_wb_send_count || !ghost_wb_send_disp
              || !ghost_wb_recv_count || !ghost_wb_recv_disp || g_ghost_pool_current_ti != All.Ti_Current) {
        local_ok = 0;
    } else {
        long long send_tot = 0, recv_tot = 0;
        for(int t = 0; t < NTask; t++) {send_tot += ghost_wb_send_count[t]; recv_tot += ghost_wb_recv_count[t];}
        if(NumPart != NumPart_before_ghost + NumGhostParticles
           || recv_tot != (long long)NumGhostParticles
           || send_tot != (long long)ghost_send_home_count) {
            local_ok = 0;
        }
    }

    if(local_ok) {
        try {
            /* Phase 1: reuse cached g_active_peers (zero O(NTask) scan), then count histograms in parallel. */
            std::vector<int> cand_peers;
            if(g_active_peers_valid) {
                cand_peers = g_active_peers;
            } else {
                cand_peers.reserve((size_t)NTask);
                for(int t = 0; t < NTask; t++) {
                    if(ghost_wb_send_count[t] > 0 || ghost_wb_recv_count[t] > 0) {cand_peers.push_back(t);}
                }
            }
            const int n_cand = (int)cand_peers.size();
            struct PeerCounts { int s_cnt[16]; int r_cnt[16]; int s_tot; int r_tot; int active; };
            std::vector<PeerCounts> pc((size_t)n_cand);
            int overflow_flag = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) reduction(|:overflow_flag) if(n_cand >= 4 && (ghost_send_home_count + NumGhostParticles) >= 2048)
#endif
            for(int pi = 0; pi < n_cand; pi++) {
                const int t = cand_peers[(size_t)pi];
                const int sc = ghost_wb_send_count[t], rc_t = ghost_wb_recv_count[t];
                const int sd = ghost_wb_send_disp[t],  rd   = ghost_wb_recv_disp[t];
                PeerCounts &out = pc[(size_t)pi];
                for(int c = 0; c < 16; c++) {out.s_cnt[c] = 0; out.r_cnt[c] = 0;}
                int s_tot_p = 0, r_tot_p = 0;
                for(int k = 0; k < sc; k++) {
                    const int j = ghost_send_home_idx[sd + k];
                    const int st = (j >= 0 && j < slot_stride_len) ? slot_stride[j] : 0;
                    if(st > 0) {
                        int c = gx_floor_log2_pos(st);
                        if(c >= n_classes) {c = n_classes - 1;}
                        out.s_cnt[c]++; s_tot_p++;
                    }
                }
                for(int k = 0; k < rc_t; k++) {
                    const int g = NumPart_before_ghost + rd + k;
                    const int st = (g >= 0 && g < slot_stride_len) ? slot_stride[g] : 0;
                    if(st > 0) {
                        int c = gx_floor_log2_pos(st);
                        if(c >= n_classes) {c = n_classes - 1;}
                        out.r_cnt[c]++; r_tot_p++;
                    }
                }
                out.s_tot = s_tot_p; out.r_tot = r_tot_p;
                out.active = (s_tot_p > 0 || r_tot_p > 0) ? 1 : 0;
                if((size_t)s_tot_p > (size_t)INT_MAX / max_rec_bytes
                   || (size_t)r_tot_p > (size_t)INT_MAX / max_rec_bytes) {
                    overflow_flag |= 1;
                }
            }
            if(overflow_flag) {local_ok = 0;}
            int tot_s = 0, tot_r = 0;
            if(local_ok) {
                peers.reserve((size_t)n_cand);
                for(int pi = 0; pi < n_cand; pi++) {
                    if(!pc[(size_t)pi].active) {continue;}
                    GhostStridePeer P_ent;
                    P_ent.peer = cand_peers[(size_t)pi];
                    P_ent.send_base = tot_s;
                    P_ent.recv_base = tot_r;
                    int s_run = 0, r_run = 0;
                    for(int c = 0; c < n_classes; c++) {
                        s_run += pc[(size_t)pi].s_cnt[c]; P_ent.send_end[c] = s_run;
                        r_run += pc[(size_t)pi].r_cnt[c]; P_ent.recv_end[c] = r_run;
                    }
                    for(int c = n_classes; c < 16; c++) {P_ent.send_end[c] = s_run; P_ent.recv_end[c] = r_run;}
                    tot_s += pc[(size_t)pi].s_tot;
                    tot_r += pc[(size_t)pi].r_tot;
                    peers.push_back(P_ent);
                }
                send_slots.resize((size_t)tot_s);
                recv_slots.resize((size_t)tot_r);
                const int n_act_peers = (int)peers.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if(n_act_peers >= 4 && (tot_s + tot_r) >= 2048)
#endif
                for(int p = 0; p < n_act_peers; p++) {
                    const GhostStridePeer &P_ent = peers[(size_t)p];
                    const int t = P_ent.peer;
                    const int sc = ghost_wb_send_count[t], rc_t = ghost_wb_recv_count[t];
                    const int sd = ghost_wb_send_disp[t],  rd   = ghost_wb_recv_disp[t];
                    int s_off[16], r_off[16];
                    for(int c = 0; c < n_classes; c++) {
                        s_off[c] = P_ent.send_base + ((c > 0) ? P_ent.send_end[c - 1] : 0);
                        r_off[c] = P_ent.recv_base + ((c > 0) ? P_ent.recv_end[c - 1] : 0);
                    }
                    for(int k = 0; k < sc; k++) {
                        const int j = ghost_send_home_idx[sd + k];
                        const int st = (j >= 0 && j < slot_stride_len) ? slot_stride[j] : 0;
                        if(st > 0) {
                            int c = gx_floor_log2_pos(st);
                            if(c >= n_classes) {c = n_classes - 1;}
                            send_slots[(size_t)s_off[c]++] = j;
                        }
                    }
                    for(int k = 0; k < rc_t; k++) {
                        const int g = NumPart_before_ghost + rd + k;
                        const int st = (g >= 0 && g < slot_stride_len) ? slot_stride[g] : 0;
                        if(st > 0) {
                            int c = gx_floor_log2_pos(st);
                            if(c >= n_classes) {c = n_classes - 1;}
                            recv_slots[(size_t)r_off[c]++] = g;
                        }
                    }
                }
                const size_t sb = (size_t)tot_s * max_rec_bytes;
                const size_t rb = (size_t)tot_r * max_rec_bytes;
                const size_t cap_lim = (FreeBytes > 0) ? (size_t)(FreeBytes / 2) : (size_t)(256ULL << 20);
                if(sb + rb > cap_lim) {
                    local_ok = 0;
                } else {
                    if(!gx_stride_ensure_buf(g_stride_bufs.send_buf, g_stride_bufs.send_cap, g_stride_bufs.send_pinned, sb, "gx_stride_send_buf")
                       || !gx_stride_ensure_buf(g_stride_bufs.recv_buf, g_stride_bufs.recv_cap, g_stride_bufs.recv_pinned, rb, "gx_stride_recv_buf")) {
                        local_ok = 0;
                    } else {
                        g_stride_bufs.reqs.resize(2 * peers.size() + 1);
                        g_stride_bufs.statuses.resize(2 * peers.size() + 1);
                    }
                }
            }
        } catch(const std::bad_alloc &) {
            local_ok = 0;
        }
    }
    return local_ok;
}

int ghost_refresh_stride_plan_build(const int *slot_stride, int slot_stride_len,
                                    int n_classes, size_t max_rec_bytes)
{
    ghost_refresh_stride_plan_clear();
    if(NTask <= 1) {return 0;}
    std::vector<GhostStridePeer> peers;
    std::vector<int> send_slots, recv_slots;
    const int local_ok = gx_stride_plan_build_host_local(slot_stride, slot_stride_len,
                                                         n_classes, max_rec_bytes,
                                                         peers, send_slots, recv_slots);

    int all_ok = 0;
    OTH_SPLIT_SCOPE(OTH_TSUB);
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(!all_ok) {
        ghost_refresh_stride_plan_clear();
        return 0;
    }
    g_stride_plan.peers.swap(peers);
    g_stride_plan.send_slots.swap(send_slots);
    g_stride_plan.recv_slots.swap(recv_slots);
    g_stride_plan.valid = 1;
    g_stride_plan.n_classes = n_classes;
    g_stride_plan.epoch = g_ghost_provenance_epoch;
    g_stride_plan.built_ti = All.Ti_Current;
    g_stride_plan.layout = particle_arena::layout_stamp();
    g_stride_bufs.seq = 0;
    g_stride_plan.max_rec_bytes = max_rec_bytes;
    return 1;
}

namespace {
struct GxStridePeerDesc {
    int s_lo, s_hi;
    int r_lo, r_hi;
    int s_base, r_base;
    int s_end[16];
    int r_end[16];
    int s_flat_off[16];
    int r_flat_off[16];
};
struct GxStrideFlatPtrs {
    int *s[16];
    int *r[16];
};
struct GxStrideBuildScratch {
    int *d_bounds = nullptr;
    size_t d_bounds_cap = 0;
    int *h_bounds = nullptr;
    size_t h_bounds_cap = 0;
    int *d_counts = nullptr;
    size_t d_counts_cap = 0;
    int *h_counts = nullptr;
    size_t h_counts_cap = 0;
    unsigned char *d_s_cls = nullptr;
    size_t d_s_cls_cap = 0;
    unsigned char *d_r_cls = nullptr;
    size_t d_r_cls_cap = 0;
    int *d_tmp_send = nullptr;
    size_t d_tmp_send_cap = 0;
    int *d_tmp_recv = nullptr;
    size_t d_tmp_recv_cap = 0;
    GxStridePeerDesc *d_desc = nullptr;
    size_t d_desc_cap = 0;
    GxStridePeerDesc *h_desc = nullptr;
    size_t h_desc_cap = 0;

    size_t device_bytes() const {
        return d_bounds_cap * sizeof(int) + d_counts_cap * sizeof(int)
             + d_s_cls_cap + d_r_cls_cap
             + (d_tmp_send_cap + d_tmp_recv_cap) * sizeof(int)
             + d_desc_cap * sizeof(GxStridePeerDesc);
    }
    void release_unfenced() {
        if(d_bounds)   {gizmo_gpu_free_device_unfenced(d_bounds);   d_bounds = nullptr;   d_bounds_cap = 0;}
        if(h_bounds)   {gizmo_gpu_free_pinned_host(h_bounds);       h_bounds = nullptr;   h_bounds_cap = 0;}
        if(d_counts)   {gizmo_gpu_free_device_unfenced(d_counts);   d_counts = nullptr;   d_counts_cap = 0;}
        if(h_counts)   {gizmo_gpu_free_pinned_host(h_counts);       h_counts = nullptr;   h_counts_cap = 0;}
        if(d_s_cls)    {gizmo_gpu_free_device_unfenced(d_s_cls);    d_s_cls = nullptr;    d_s_cls_cap = 0;}
        if(d_r_cls)    {gizmo_gpu_free_device_unfenced(d_r_cls);    d_r_cls = nullptr;    d_r_cls_cap = 0;}
        if(d_tmp_send) {gizmo_gpu_free_device_unfenced(d_tmp_send); d_tmp_send = nullptr; d_tmp_send_cap = 0;}
        if(d_tmp_recv) {gizmo_gpu_free_device_unfenced(d_tmp_recv); d_tmp_recv = nullptr; d_tmp_recv_cap = 0;}
        if(d_desc)     {gizmo_gpu_free_device_unfenced(d_desc);     d_desc = nullptr;     d_desc_cap = 0;}
        if(h_desc)     {gizmo_gpu_free_pinned_host(h_desc);         h_desc = nullptr;     h_desc_cap = 0;}
    }
};
static GxStrideBuildScratch g_stride_build_scratch;
static bool g_stride_build_scratch_busy = false;
static constexpr size_t GX_STRIDE_BUILD_SCRATCH_RETAIN_BYTES = (size_t)16 << 20;
}

static int gx_stride_build_scratch_trim(bool force)
{
    if(g_stride_build_scratch_busy) {return 0;}
    const size_t dev_b = g_stride_build_scratch.device_bytes();
    if(dev_b == 0 && !g_stride_build_scratch.h_bounds && !g_stride_build_scratch.h_counts && !g_stride_build_scratch.h_desc) {
        return 0;
    }
    if(force || dev_b > GX_STRIDE_BUILD_SCRATCH_RETAIN_BYTES) {
        int fenced = 0;
        gx_stride_fence_device_safe(fenced);
        g_stride_build_scratch.release_unfenced();
        return 1;
    }
    return 0;
}

int ghost_refresh_stride_plan_build_device(const uint64_t *d_tagged_strides, uint32_t stamp_gen,
                                           int stride_span, int n_classes, size_t max_rec_bytes,
                                           const int *h_slot_stride, int h_slot_stride_len)
{
    ghost_refresh_stride_plan_clear();
    if(NTask <= 1) {return 0;}
#if !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_CUDA)
    (void)d_tagged_strides; (void)stamp_gen; (void)stride_span; (void)n_classes; (void)max_rec_bytes;
    (void)h_slot_stride; (void)h_slot_stride_len;
    return -1;
#else
    int dev_admit = 1;
    std::vector<int> cand_peers;
    const bool empty_local = (ghost_send_home_count == 0 && NumGhostParticles == 0);
    bool use_dev = empty_local
        || (d_tagged_strides != nullptr && stride_span > 0
            && (ghost_send_home_count == 0 || g_ghost_send_home_dev != nullptr));
    bool use_host_local = !use_dev && (h_slot_stride != nullptr && h_slot_stride_len > 0);
    if(gizmo_mpi_gpu_direct_enabled() == 0 || gizmo_gpu_is_host_backend() != 0
       || gizmo_controlled_stop_local_reason() != NULL
       || n_classes <= 0 || n_classes > 16 || max_rec_bytes == 0
       || NumPart_before_ghost < 0 || !ghost_wb_send_count || !ghost_wb_send_disp
       || !ghost_wb_recv_count || !ghost_wb_recv_disp
       || g_ghost_pool_current_ti != All.Ti_Current
       || NumPart != NumPart_before_ghost + NumGhostParticles) {
        dev_admit = 0;
    } else if(!use_dev && !use_host_local) {
        dev_admit = 0;
    } else if(use_dev) {
        try {
            if(g_active_peers_valid) {
                cand_peers = g_active_peers;
            } else {
                cand_peers.reserve((size_t)NTask);
                for(int t = 0; t < NTask; t++) {
                    if(ghost_wb_send_count[t] > 0 || ghost_wb_recv_count[t] > 0) {cand_peers.push_back(t);}
                }
            }
            long long s_pos = 0, r_pos = 0;
            for(int t : cand_peers) {
                const int sc = ghost_wb_send_count[t], rc = ghost_wb_recv_count[t];
                if(sc < 0 || rc < 0 || (sc > 0 && ghost_wb_send_disp[t] != s_pos)
                   || (rc > 0 && ghost_wb_recv_disp[t] != r_pos)) {
                    dev_admit = 0; break;
                }
                s_pos += sc; r_pos += rc;
            }
            if(s_pos != (long long)ghost_send_home_count || r_pos != (long long)NumGhostParticles) {
                dev_admit = 0;
            }
        } catch(const std::bad_alloc &) {
            dev_admit = 0;
        }
    }

    const GxMpiBufferUse wire_use;
    g_stride_build_scratch_busy = true;
    struct ScratchBusyGuard {
        ~ScratchBusyGuard() {g_stride_build_scratch_busy = false;}
    } busy_guard;

    /* Fold dev_admit directly into the existing local_ok MIN collective (zero early returns
     * before MPI_Allreduce(&local_ok, &all_ok)) to remove a standalone Allreduce per step. */
    int local_ok = dev_admit;
    std::vector<GhostStridePeer> peers;
    std::vector<int> send_peer_off[16], recv_peer_off[16];
    std::vector<int> host_send_slots, host_recv_slots;
    const int n_cand = (int)cand_peers.size();
    const int n_s = ghost_send_home_count;
    const int n_r = NumGhostParticles;
    const int first = NumPart_before_ghost;
    int fenced = 0;

    auto ensure_dev_cap = [&](auto *&ptr, size_t &cap, size_t need, const char *label) -> bool {
        if(need <= cap && (need == 0 || ptr != nullptr)) {return true;}
        if(ptr) {
            if(!gx_stride_fence_device_safe(fenced)) {return false;}
            gizmo_gpu_free_device_unfenced(ptr);
            ptr = nullptr; cap = 0;
        }
        const size_t bytes = need * sizeof(*ptr);
        if(!gizmo_device_has_room(bytes, 0.5)) {return false;}
        ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(gizmo_gpu_alloc_device(bytes, label));
        if(!ptr) {return false;}
        cap = need;
        return true;
    };
    auto ensure_pin_cap = [&](auto *&ptr, size_t &cap, size_t need, const char *label) -> bool {
        if(need <= cap && (need == 0 || ptr != nullptr)) {return true;}
        if(ptr) {
            if(!gx_stride_fence_device_safe(fenced)) {return false;}
            gizmo_gpu_free_pinned_host(ptr);
            ptr = nullptr; cap = 0;
        }
        const size_t bytes = need * sizeof(*ptr);
        ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(gizmo_gpu_alloc_pinned_host(bytes, label));
        if(!ptr) {return false;}
        cap = need;
        return true;
    };

    if(!local_ok) {
        /* Admission failed locally: skip device/host work and join the local_ok MIN vote below. */
    } else if(use_host_local) {
        local_ok = gx_stride_plan_build_host_local(h_slot_stride, h_slot_stride_len,
                                                   n_classes, max_rec_bytes,
                                                   peers, host_send_slots, host_recv_slots);
    } else if(n_cand > 0) {
        constexpr bool gx_pin_dev_ok =
            Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
        auto &sc = g_stride_build_scratch;
        const size_t bound_n = 2 * ((size_t)n_cand + 1);
        const size_t count_n = 2 * (size_t)n_cand * 16;
        if((!gx_pin_dev_ok && !ensure_dev_cap(sc.d_bounds, sc.d_bounds_cap, bound_n, "gx_sb_bounds_d"))
           || !ensure_pin_cap(sc.h_bounds, sc.h_bounds_cap, bound_n, "gx_sb_bounds_h")
           || (!gx_pin_dev_ok && !ensure_dev_cap(sc.d_counts, sc.d_counts_cap, count_n, "gx_sb_counts_d"))
           || !ensure_pin_cap(sc.h_counts, sc.h_counts_cap, count_n, "gx_sb_counts_h")
           || (n_s > 0 && !ensure_dev_cap(sc.d_s_cls, sc.d_s_cls_cap, (size_t)n_s, "gx_sb_scls_d"))
           || (n_r > 0 && !ensure_dev_cap(sc.d_r_cls, sc.d_r_cls_cap, (size_t)n_r, "gx_sb_rcls_d"))) {
            local_ok = 0;
        }
        if(local_ok) {
            int *hb_s = sc.h_bounds;
            int *hb_r = sc.h_bounds + (n_cand + 1);
            int sp = 0, rp = 0;
            for(int pi = 0; pi < n_cand; ++pi) {
                hb_s[pi] = sp; sp += ghost_wb_send_count[cand_peers[(size_t)pi]];
                hb_r[pi] = rp; rp += ghost_wb_recv_count[cand_peers[(size_t)pi]];
            }
            hb_s[n_cand] = sp;
            hb_r[n_cand] = rp;

            using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
            using DevInt = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>;
            using PinInt = Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>;
            using ScratchInt = Kokkos::View<int *, Kokkos::DefaultExecutionSpace::scratch_memory_space, Unm>;
            const Kokkos::DefaultExecutionSpace exec;
            const int *d_bounds = gx_pin_dev_ok ? sc.h_bounds : sc.d_bounds;
            int *d_counts = gx_pin_dev_ok ? sc.h_counts : sc.d_counts;
            unsigned char *d_s_cls = sc.d_s_cls;
            unsigned char *d_r_cls = sc.d_r_cls;
            const int *d_send_home = g_ghost_send_home_dev;
            try {
                if constexpr (!gx_pin_dev_ok) {
                    Kokkos::deep_copy(exec, DevInt(sc.d_bounds, bound_n), PinInt(sc.h_bounds, bound_n));
                }
                const auto p1_pol = Kokkos::TeamPolicy<>(exec, 2 * n_cand, 128)
                    .set_scratch_size(0, Kokkos::PerTeam(ScratchInt::shmem_size(16)));
                Kokkos::parallel_for("gx_stride_dev_hist", p1_pol,
                    KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                        const int tid = team.team_rank();
                        const int t_idx = team.league_rank();
                        const bool sending = (t_idx < n_cand);
                        const int pi = sending ? t_idx : (t_idx - n_cand);
                        const int b_off = sending ? 0 : (n_cand + 1);
                        const int lo = d_bounds[b_off + pi];
                        const int hi = d_bounds[b_off + pi + 1];
                        ScratchInt s_hist(team.team_scratch(0), 16);
                        if(tid < 16) {s_hist(tid) = 0;}
                        team.team_barrier();
                        unsigned char *cls_out = sending ? d_s_cls : d_r_cls;
                        for(int k = lo + tid; k < hi; k += team.team_size()) {
                            const int slot = sending ? d_send_home[k] : (first + k);
                            const uint64_t tagged = (slot >= 0 && slot < stride_span) ? d_tagged_strides[slot] : 0ULL;
                            const int st = ((uint32_t)(tagged >> 32) == stamp_gen) ? (int)(uint32_t)tagged : 0;
                            if(st > 0) {
                                int c = 0, s = st;
                                while(s > 1) {s >>= 1; ++c;}
                                if(c >= n_classes) {c = n_classes - 1;}
                                cls_out[k] = (unsigned char)c;
                                Kokkos::atomic_inc(&s_hist(c));
                            } else {
                                cls_out[k] = (unsigned char)0xff;
                            }
                        }
                        team.team_barrier();
                        if(tid < 16) {
                            d_counts[(sending ? pi : (n_cand + pi)) * 16 + tid] = s_hist(tid);
                        }
                    });
                if constexpr (!gx_pin_dev_ok) {
                    Kokkos::deep_copy(exec, PinInt(sc.h_counts, count_n), DevInt(sc.d_counts, count_n));
                }
                exec.fence("gx_stride_dev_hist_fence");
                if(gizmo_gpu_check_last_error("gx_stride_dev_hist", n_s + n_r, 0)) {local_ok = 0;}
            } catch(...) {
                (void)gx_stride_fence_device_safe(fenced);
                local_ok = 0;
            }
        }

        /* Pass 2 (Host O(n_cand * n_classes)): build peer metadata, flat offsets, and check caps. */
        int tot_s = 0, tot_r = 0;
        std::vector<int> act_cand_idx;
        if(local_ok) {
            try {
                peers.reserve((size_t)n_cand);
                act_cand_idx.reserve((size_t)n_cand);
                for(int pi = 0; pi < n_cand; ++pi) {
                    const int *scnt = sc.h_counts + pi * 16;
                    const int *rcnt = sc.h_counts + (n_cand + pi) * 16;
                    int s_run = 0, r_run = 0;
                    GhostStridePeer pe{};
                    pe.peer = cand_peers[(size_t)pi];
                    pe.send_base = tot_s;
                    pe.recv_base = tot_r;
                    for(int c = 0; c < n_classes; ++c) {
                        s_run += scnt[c]; pe.send_end[c] = s_run;
                        r_run += rcnt[c]; pe.recv_end[c] = r_run;
                    }
                    for(int c = n_classes; c < 16; ++c) {pe.send_end[c] = s_run; pe.recv_end[c] = r_run;}
                    if(s_run == 0 && r_run == 0) {continue;}
                    if((size_t)s_run > (size_t)INT_MAX / max_rec_bytes
                       || (size_t)r_run > (size_t)INT_MAX / max_rec_bytes) {
                        local_ok = 0; break;
                    }
                    tot_s += s_run;
                    tot_r += r_run;
                    peers.push_back(pe);
                    act_cand_idx.push_back(pi);
                }
                if(local_ok) {
                    const size_t sb = (size_t)tot_s * max_rec_bytes;
                    const size_t rb = (size_t)tot_r * max_rec_bytes;
                    const size_t cap_lim = (FreeBytes > 0) ? (size_t)(FreeBytes / 2) : (size_t)(256ULL << 20);
                    if(sb + rb > cap_lim) {
                        local_ok = 0;
                    } else {
                        const int n_act = (int)peers.size();
                        for(int c = 0; c < n_classes; ++c) {
                            send_peer_off[c].resize((size_t)n_act + 1);
                            recv_peer_off[c].resize((size_t)n_act + 1);
                            int rs = 0, rr = 0;
                            for(int p = 0; p < n_act; ++p) {
                                send_peer_off[c][(size_t)p] = rs; rs += peers[(size_t)p].send_end[c];
                                recv_peer_off[c][(size_t)p] = rr; rr += peers[(size_t)p].recv_end[c];
                            }
                            send_peer_off[c][(size_t)n_act] = rs;
                            recv_peer_off[c][(size_t)n_act] = rr;
                        }
                        g_stride_bufs.reqs.resize(2 * peers.size() + 1);
                        g_stride_bufs.statuses.resize(2 * peers.size() + 1);
                    }
                }
            } catch(const std::bad_alloc &) {
                local_ok = 0;
            }
        }

        /* Allocate/grow plan.d_send_flat[c] / d_recv_flat[c] within GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES. */
        const int n_act = (int)peers.size();
        if(local_ok && n_act > 0) {
            auto compute_flat_budget = [&](size_t &proj_out, size_t &add_out) {
                size_t proj = gx_stride_dev_flat_total_cap_bytes();
                size_t add = 0;
                for(int c = 0; c < n_classes; ++c) {
                    const size_t ns = (size_t)send_peer_off[c][(size_t)n_act];
                    const size_t nr = (size_t)recv_peer_off[c][(size_t)n_act];
                    const size_t cur_sb = g_stride_plan.d_send_flat_cap[c] * sizeof(int);
                    const size_t cur_rb = g_stride_plan.d_recv_flat_cap[c] * sizeof(int);
                    if(ns > g_stride_plan.d_send_flat_cap[c]) {proj = proj - cur_sb + ns * sizeof(int); add += ns * sizeof(int);}
                    if(nr > g_stride_plan.d_recv_flat_cap[c]) {proj = proj - cur_rb + nr * sizeof(int); add += nr * sizeof(int);}
                }
                proj_out = proj; add_out = add;
            };
            size_t proj_b = 0, add_b = 0;
            compute_flat_budget(proj_b, add_b);
            if(proj_b > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {
                for(int c = n_classes; c < 16; ++c) {
                    if(!gx_plan_free_dev_flat_class(g_stride_plan, c, fenced)) {local_ok = 0; break;}
                }
                compute_flat_budget(proj_b, add_b);
            }
            if(proj_b > GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES
               || (add_b > 0 && !gizmo_device_has_room(add_b, 0.5))) {
                local_ok = 0;
            }
            for(int c = 0; c < n_classes && local_ok; ++c) {
                const size_t ns = (size_t)send_peer_off[c][(size_t)n_act];
                const size_t nr = (size_t)recv_peer_off[c][(size_t)n_act];
                if(ns > g_stride_plan.d_send_flat_cap[c]) {
                    if(g_stride_plan.d_send_flat[c]) {
                        if(!gx_stride_fence_device_safe(fenced)) {local_ok = 0; break;}
                        gizmo_gpu_free_device_unfenced(g_stride_plan.d_send_flat[c]);
                        g_stride_plan.d_send_flat[c] = nullptr; g_stride_plan.d_send_flat_cap[c] = 0;
                    }
                    int *p = (int *)gizmo_gpu_alloc_device(ns * sizeof(int), "gx_stride_dev_sflat");
                    if(!p) {local_ok = 0; break;}
                    g_stride_plan.d_send_flat[c] = p; g_stride_plan.d_send_flat_cap[c] = ns;
                }
                if(nr > g_stride_plan.d_recv_flat_cap[c]) {
                    if(g_stride_plan.d_recv_flat[c]) {
                        if(!gx_stride_fence_device_safe(fenced)) {local_ok = 0; break;}
                        gizmo_gpu_free_device_unfenced(g_stride_plan.d_recv_flat[c]);
                        g_stride_plan.d_recv_flat[c] = nullptr; g_stride_plan.d_recv_flat_cap[c] = 0;
                    }
                    int *p = (int *)gizmo_gpu_alloc_device(nr * sizeof(int), "gx_stride_dev_rflat");
                    if(!p) {local_ok = 0; break;}
                    g_stride_plan.d_recv_flat[c] = p; g_stride_plan.d_recv_flat_cap[c] = nr;
                }
            }
            if(local_ok) {
                if((tot_s > 0 && !ensure_dev_cap(sc.d_tmp_send, sc.d_tmp_send_cap, (size_t)tot_s, "gx_sb_tmps_d"))
                   || (tot_r > 0 && !ensure_dev_cap(sc.d_tmp_recv, sc.d_tmp_recv_cap, (size_t)tot_r, "gx_sb_tmpr_d"))
                   || !ensure_dev_cap(sc.d_desc, sc.d_desc_cap, (size_t)n_act, "gx_sb_desc_d")
                   || !ensure_pin_cap(sc.h_desc, sc.h_desc_cap, (size_t)n_act, "gx_sb_desc_h")) {
                    local_ok = 0;
                }
            }
            /* Pass 3 (GPU): deterministic stable per-(peer, class) compaction + flat copy. */
            if(local_ok) {
                const int *hb_s = sc.h_bounds;
                const int *hb_r = sc.h_bounds + (n_cand + 1);
                for(int p = 0; p < n_act; ++p) {
                    const int pi = act_cand_idx[(size_t)p];
                    GxStridePeerDesc &d = sc.h_desc[p];
                    d.s_lo = hb_s[pi]; d.s_hi = hb_s[pi + 1];
                    d.r_lo = hb_r[pi]; d.r_hi = hb_r[pi + 1];
                    d.s_base = peers[(size_t)p].send_base;
                    d.r_base = peers[(size_t)p].recv_base;
                    for(int c = 0; c < 16; ++c) {
                        d.s_end[c] = peers[(size_t)p].send_end[c];
                        d.r_end[c] = peers[(size_t)p].recv_end[c];
                        d.s_flat_off[c] = (c < n_classes) ? send_peer_off[c][(size_t)p] : 0;
                        d.r_flat_off[c] = (c < n_classes) ? recv_peer_off[c][(size_t)p] : 0;
                    }
                }
                GxStrideFlatPtrs fptrs{};
                for(int c = 0; c < 16; ++c) {
                    fptrs.s[c] = (c < n_classes) ? g_stride_plan.d_send_flat[c] : nullptr;
                    fptrs.r[c] = (c < n_classes) ? g_stride_plan.d_recv_flat[c] : nullptr;
                }
                using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                using DevDesc = Kokkos::View<GxStridePeerDesc *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>;
                using PinDesc = Kokkos::View<GxStridePeerDesc *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>;
                using ScratchInt = Kokkos::View<int *, Kokkos::DefaultExecutionSpace::scratch_memory_space, Unm>;
                const Kokkos::DefaultExecutionSpace exec;
                const GxStridePeerDesc *d_desc = sc.d_desc;
                const unsigned char *d_s_cls = sc.d_s_cls;
                const unsigned char *d_r_cls = sc.d_r_cls;
                const int *d_send_home = g_ghost_send_home_dev;
                int *d_tmp_send = sc.d_tmp_send;
                int *d_tmp_recv = sc.d_tmp_recv;
                try {
                    Kokkos::deep_copy(exec, DevDesc(sc.d_desc, (size_t)n_act), PinDesc(sc.h_desc, (size_t)n_act));
                    const size_t shmem = ScratchInt::shmem_size(16) + ScratchInt::shmem_size(256);
                    const auto p3a_pol = Kokkos::TeamPolicy<>(exec, 2 * n_act, 256)
                        .set_scratch_size(0, Kokkos::PerTeam(shmem));
                    Kokkos::parallel_for("gx_stride_dev_compact", p3a_pol,
                        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                            const int tid = team.team_rank();
                            const int t_idx = team.league_rank();
                            const bool sending = (t_idx < n_act);
                            const int p = sending ? t_idx : (t_idx - n_act);
                            const GxStridePeerDesc &d = d_desc[p];
                            const int lo = sending ? d.s_lo : d.r_lo;
                            const int hi = sending ? d.s_hi : d.r_hi;
                            const int base = sending ? d.s_base : d.r_base;
                            const int *end_arr = sending ? d.s_end : d.r_end;
                            if(lo >= hi || end_arr[n_classes - 1] == 0) {return;}
                            ScratchInt s_base_off(team.team_scratch(0), 16);
                            ScratchInt s_scan(team.team_scratch(0), 256);
                            if(tid < n_classes) {
                                s_base_off(tid) = base + ((tid > 0) ? end_arr[tid - 1] : 0);
                            }
                            team.team_barrier();
                            const unsigned char *cls_arr = sending ? d_s_cls : d_r_cls;
                            int *dst = sending ? d_tmp_send : d_tmp_recv;
                            for(int tile = lo; tile < hi; tile += 256) {
                                const int k = tile + tid;
                                const bool in_rng = (k < hi);
                                const unsigned char cls = in_rng ? cls_arr[k] : (unsigned char)0xff;
                                const int slot = in_rng ? (sending ? d_send_home[k] : (first + k)) : 0;
                                for(int c = 0; c < n_classes; ++c) {
                                    const int prev_end = (c > 0) ? end_arr[c - 1] : 0;
                                    if(end_arr[c] == prev_end) {continue;}
                                    const int match = (cls == (unsigned char)c) ? 1 : 0;
                                    s_scan(tid) = match;
                                    team.team_barrier();
                                    for(int st = 1; st < 256; st <<= 1) {
                                        const int val = (tid >= st) ? s_scan(tid - st) : 0;
                                        team.team_barrier();
                                        s_scan(tid) += val;
                                        team.team_barrier();
                                    }
                                    const int excl = s_scan(tid) - match;
                                    if(match) {dst[s_base_off(c) + excl] = slot;}
                                    team.team_barrier();
                                    if(tid == 255) {s_base_off(c) += s_scan(255);}
                                    team.team_barrier();
                                }
                            }
                        });
                    const auto p3b_pol = Kokkos::TeamPolicy<>(exec, n_act * n_classes, 128);
                    Kokkos::parallel_for("gx_stride_dev_flatten", p3b_pol,
                        KOKKOS_LAMBDA(const Kokkos::TeamPolicy<>::member_type &team) {
                            const int tid = team.team_rank();
                            const int idx = team.league_rank();
                            const int p = idx / n_classes;
                            const int c = idx % n_classes;
                            const GxStridePeerDesc &d = d_desc[p];
                            const int ns = d.s_end[c];
                            if(ns > 0) {
                                int *dst_s = fptrs.s[c] + d.s_flat_off[c];
                                const int *src_s = d_tmp_send + d.s_base;
                                for(int q = tid; q < ns; q += team.team_size()) {dst_s[q] = src_s[q];}
                            }
                            const int nr = d.r_end[c];
                            if(nr > 0) {
                                int *dst_r = fptrs.r[c] + d.r_flat_off[c];
                                const int *src_r = d_tmp_recv + d.r_base;
                                for(int q = tid; q < nr; q += team.team_size()) {dst_r[q] = src_r[q];}
                            }
                        });
                    exec.fence("gx_stride_dev_build_fence");
                    if(gizmo_gpu_check_last_error("gx_stride_dev_build", tot_s + tot_r, 0)) {local_ok = 0;}
                } catch(...) {
                    (void)gx_stride_fence_device_safe(fenced);
                    local_ok = 0;
                }
            }
            /* Pre-grow GPU-direct wire slabs up to max class bytes (non-fatal if tight). */
            if(local_ok) {
                const int max_s = send_peer_off[n_classes - 1][(size_t)n_act];
                const int max_r = recv_peer_off[n_classes - 1][(size_t)n_act];
                if(max_s > 0) {
                    (void)gx_plan_grow_wire(g_stride_bufs, g_stride_bufs.d_send_buf, g_stride_bufs.d_send_cap,
                                            (size_t)max_s * max_rec_bytes, "gx_stride_dev_sbuf");
                }
                if(max_r > 0 && gizmo_controlled_stop_local_reason() == NULL) {
                    int recv_slot_idx = -1;
                    (void)gx_plan_recv_acquire(g_stride_bufs, (size_t)max_r * max_rec_bytes,
                                               recv_slot_idx, "gx_stride_dev_rbuf");
                }
            }
        }
    }

    int all_ok = 0;
    {
        OTH_SPLIT_SCOPE(OTH_TSUB);
        MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    }
    if(!all_ok) {
        ghost_refresh_stride_plan_clear();
        return 0;
    }
    g_stride_plan.peers.swap(peers);
    if(use_host_local) {
        g_stride_plan.send_slots.swap(host_send_slots);
        g_stride_plan.recv_slots.swap(host_recv_slots);
        g_stride_plan.valid = 1;
        g_stride_plan.device_maps = false;
        g_stride_plan.n_classes = n_classes;
        g_stride_plan.epoch = g_ghost_provenance_epoch;
        g_stride_plan.built_ti = All.Ti_Current;
        g_stride_plan.layout = particle_arena::layout_stamp();
        g_stride_bufs.seq = 0;
        g_stride_plan.max_rec_bytes = max_rec_bytes;
        gx_plan_preupload_device(g_stride_plan, g_stride_bufs);
    } else {
        for(int c = 0; c < n_classes; ++c) {
            if(!g_stride_plan.peers.empty()) {
                g_stride_plan.send_peer_off[c].swap(send_peer_off[c]);
                g_stride_plan.recv_peer_off[c].swap(recv_peer_off[c]);
            } else {
                g_stride_plan.send_peer_off[c].assign(1, 0);
                g_stride_plan.recv_peer_off[c].assign(1, 0);
            }
            g_stride_plan.flat_built[c] = 1;
            g_stride_plan.dev_flat_built[c] = 1;
        }
        g_stride_plan.valid = 1;
        g_stride_plan.device_maps = true;
        g_stride_plan.n_classes = n_classes;
        g_stride_plan.epoch = g_ghost_provenance_epoch;
        g_stride_plan.built_ti = All.Ti_Current;
        g_stride_plan.layout = particle_arena::layout_stamp();
        g_stride_bufs.seq = 0;
        g_stride_plan.max_rec_bytes = max_rec_bytes;
    }
    return 1;
#endif
}

using GxPlanExec = Kokkos::DefaultExecutionSpace;
template<class T> using GxPlanDevice = Kokkos::View<T *, GIZMO_KOKKOS_DEVICE_SPACE>;
using GxPlanHostInts = Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

/* The corridor's admitted compact records use the canonical device arrays.
 * A failure here is fatal across the communicator: peers may already have
 * posted this round and there is no collective retry on the refresh path. */
static void gx_corridor_wire_require(bool success, const char *reason)
{
    if(!success) {
        gizmo_fatal_hard_exit_reviewed(90009004, reason, __FILE__, __LINE__, __FUNCTION__);
    }
}

static inline size_t gx_wire_xpmem_cap(const GhostPlanBuffers &wire)
{
    return wire.xpmem_cap_bytes;
}

static int gx_corridor_run_direct(GhostStridePlan &plan, GhostPlanBuffers &wire,
                                  const ghost_compact_record &rec, int lo, int hi, int flat_idx, int tag)
{
    const GxMpiBufferUse wire_use;
    const size_t rb = rec.bytes;
    const int peers = (int)plan.peers.size();
    if(!plan.flat_built[flat_idx]) {
        gx_corridor_wire_require(gx_plan_build_host_flat_range(plan, flat_idx, lo, hi),
                                 "corridor could not flatten the GPU-direct slot map");
    }
    const auto &soff = plan.send_peer_off[flat_idx];
    const auto &roff = plan.recv_peer_off[flat_idx];
    const int ns = soff.back(), nr = roff.back();
    const int *sflat = plan.send_flat[flat_idx].data(), *rflat = plan.recv_flat[flat_idx].data();
    bool local_aborted = (gizmo_controlled_stop_local_reason() != nullptr);
    if(!local_aborted) {
        gx_corridor_wire_require(gx_plan_ensure_dev_flat(plan, flat_idx, sflat, ns, rflat, nr),
                                 "corridor could not prepare the GPU-direct slot map");
    }

    int slot = -1;
    if(ns && !local_aborted) {
        gx_corridor_wire_require(rec.pack_device && rec.pack_device(nullptr, nullptr, 0, rb) > 0
                                 && gx_plan_grow_wire(wire, wire.d_send_buf, wire.d_send_cap, (size_t)ns * rb,
                                                      "gx_corridor_direct_send"),
                                 "corridor could not reserve the GPU-direct send slab");
    }
    if(nr) {
        gx_corridor_wire_require((local_aborted || (rec.unpack_device && rec.unpack_device(nullptr, nullptr, 0, rb, nullptr, -1) > 0))
                                 && gx_plan_recv_acquire(wire, (size_t)nr * rb, slot, "gx_corridor_direct_recv"),
                                 "corridor could not reserve the GPU-direct receive slab");
    }
    // Build admission checks every peer extent at max_rec_bytes.
    const bool discrete_pin_mpi = !gizmo_gpu_memory_is_host_coherent() && !gizmo_gpu_is_host_backend();
    const size_t send_bytes = (size_t)ns * rb;
    const size_t recv_bytes = (size_t)nr * rb;
    const size_t xpmem_cap = gx_wire_xpmem_cap(wire);
    bool stage_send_pin = discrete_pin_mpi && ns > 0 && send_bytes <= GX_PLAN_HOST_STAGE_MAX_BYTES
        && gx_ensure_pin_small(wire.pin_send_buf, wire.pin_send_cap, send_bytes, "gx_corridor_pin_send") != 0;
    const bool stage_recv_pin = discrete_pin_mpi && nr > 0 && recv_bytes <= GX_PLAN_HOST_STAGE_MAX_BYTES
        && gx_ensure_pin_recv_slot(wire.recv[slot].pin_buf, wire.recv[slot].pin_cap, recv_bytes,
                                   "gx_corridor_pin_recv") != 0;
    static std::vector<int> s_dir_send_pin_off, s_dir_recv_pin_off;
    static std::vector<GxHybridCopyRun> s_dir_send_runs, s_dir_recv_runs;
    bool hybrid_send_pin = false, hybrid_recv_pin = false;
    if(discrete_pin_mpi && gizmo_use_intranode_xpmem_pin()) {
        if(ns > 0 && !stage_send_pin) {
            try {
                s_dir_send_pin_off.assign((size_t)peers, -1);
                s_dir_send_runs.clear();
                int pin_slots = 0;
                for(int peer = 0; peer < peers; ++peer) {
                    const int count = soff[peer + 1] - soff[peer];
                    if(count <= 0 || !gizmo_peer_is_same_node(plan.peers[peer].peer)) {continue;}
                    s_dir_send_pin_off[(size_t)peer] = pin_slots;
                    gx_hybrid_append_run(s_dir_send_runs, (size_t)soff[peer] * rb,
                                         (size_t)pin_slots * rb, (size_t)count * rb);
                    pin_slots += count;
                }
                const size_t sb = (size_t)pin_slots * rb;
                if(sb > 0 && sb <= xpmem_cap
                   && gx_ensure_pin_fixed(wire.pin_xpmem_send, wire.pin_xpmem_send_cap,
                                          sb, xpmem_cap, "gx_corridor_xpmem_send") != 0) {
                    hybrid_send_pin = true;
                }
            } catch(...) {hybrid_send_pin = false;}
        }
        if(nr > 0 && !stage_recv_pin) {
            try {
                s_dir_recv_pin_off.assign((size_t)peers, -1);
                s_dir_recv_runs.clear();
                int pin_slots = 0;
                for(int peer = 0; peer < peers; ++peer) {
                    const int count = roff[peer + 1] - roff[peer];
                    if(count <= 0 || !gizmo_peer_is_same_node(plan.peers[peer].peer)) {continue;}
                    s_dir_recv_pin_off[(size_t)peer] = pin_slots;
                    gx_hybrid_append_run(s_dir_recv_runs, (size_t)roff[peer] * rb,
                                         (size_t)pin_slots * rb, (size_t)count * rb);
                    pin_slots += count;
                }
                const size_t rbytes = (size_t)pin_slots * rb;
                if(rbytes > 0 && rbytes <= xpmem_cap
                   && gx_ensure_pin_fixed(wire.recv[slot].pin_xpmem_buf, wire.recv[slot].pin_xpmem_cap,
                                          rbytes, xpmem_cap, "gx_corridor_xpmem_recv") != 0) {
                    hybrid_recv_pin = true;
                }
            } catch(...) {hybrid_recv_pin = false;}
        }
    }
    MPI_Request *requests = wire.reqs.data();
    MPI_Status *statuses = wire.statuses.data();
    int n_req = 0;
    char *recv = nr ? wire.recv[slot].buf : nullptr;
    char *recv_mpi = nr ? (stage_recv_pin ? wire.recv[slot].pin_buf : recv) : nullptr;
    for(int peer = 0; peer < peers; ++peer) {
        const int count = roff[peer + 1] - roff[peer];
        if(!count) {continue;}
        const bool peer_pin = hybrid_recv_pin && s_dir_recv_pin_off[(size_t)peer] >= 0;
        char *dst = peer_pin ? (wire.recv[slot].pin_xpmem_buf + (size_t)s_dir_recv_pin_off[(size_t)peer] * rb)
                             : (recv_mpi + (size_t)roff[peer] * rb);
        gx_corridor_wire_require(
            MPI_Irecv(dst, (int)((size_t)count * rb), MPI_BYTE,
                      plan.peers[peer].peer, tag, MPI_COMM_WORLD, &requests[n_req++]) == MPI_SUCCESS,
            "corridor device receive could not be posted");
        if(rec.native_hydro) {
            if(stage_recv_pin || peer_pin) {g_gx_corridor_diag.refresh_host_recv += (long long)count * rb;}
            else {g_gx_corridor_diag.refresh_device_recv += (long long)count * rb;}
        }
    }
    const int n_recv_req = n_req;
    if(!local_aborted && gizmo_controlled_stop_local_reason() != nullptr) {local_aborted = true;}
    if(ns) {
        const bool defer_pack = (stage_send_pin || hybrid_send_pin || rec.on_pack_fenced != nullptr);
        if(!local_aborted) {
            int pack_rc = -1;
            bool pack_threw = false;
            try {
                const GxPackFenceDeferScope defer_fence(defer_pack);
                pack_rc = rec.pack_device(plan.d_send_flat[flat_idx], wire.d_send_buf, ns, rb);
            } catch(...) {
                pack_threw = true;
                int fenced = 0;
                (void)gx_stride_fence_device_safe(fenced);
                if(!fenced) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "corridor GPU-direct pack recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                ghost_plan_device_recv_fenced();
                (void)gx_pack_finish_deferred_after_fence();
                pack_rc = -1;
            }
            if(pack_rc <= 0 || gizmo_controlled_stop_local_reason() != nullptr) {
                if(defer_pack && !pack_threw) {
                    int fenced = 0;
                    (void)gx_stride_fence_device_safe(fenced);
                    if(!fenced) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "corridor GPU-direct abort pack fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    ghost_plan_device_recv_fenced();
                    (void)gx_pack_finish_deferred_after_fence();
                }
                if(gizmo_controlled_stop_local_reason() == nullptr) {
                    gizmo_request_controlled_stop(90009004,
                        "corridor GPU-direct pack failed after receive posting",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                local_aborted = true;
            }
        }
        if(!local_aborted && defer_pack) {
            auto stage_and_fence = [&](bool allow_direct_fallback) -> bool {
                try {
                    const GxPlanExec exec;
                    using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                    if(stage_send_pin) {
                        Kokkos::deep_copy(exec,
                            Kokkos::View<char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(wire.pin_send_buf, send_bytes),
                            Kokkos::View<const char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(wire.d_send_buf, send_bytes));
                        exec.fence("gx_corridor_pin_send_ready");
                    } else if(hybrid_send_pin) {
                        gx_hybrid_copy_d2h(exec, wire.pin_xpmem_send, wire.d_send_buf, s_dir_send_runs);
                        exec.fence("gx_corridor_pin_send_ready");
                    } else {
                        exec.fence("gx_corridor_direct_send_ready");
                    }
                    ghost_plan_device_recv_fenced();
                    return true;
                } catch(...) {
                    int fenced = 0;
                    (void)gx_stride_fence_device_safe(fenced);
                    if(!fenced) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "corridor pinned send staging recovery fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    if(allow_direct_fallback && (stage_send_pin || hybrid_send_pin)) {
                        stage_send_pin = false;
                        hybrid_send_pin = false;
                        return true;
                    }
                    return false;
                }
            };
            if(!stage_and_fence(rec.on_pack_fenced == nullptr)) {
                (void)gx_pack_finish_deferred_after_fence();
                if(gizmo_controlled_stop_local_reason() == nullptr) {
                    gizmo_request_controlled_stop(90009004,
                        "corridor GPU-direct pack failed during send staging",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                local_aborted = true;
            } else if(!gx_invoke_pack_completion_hook(
                          rec, plan.d_send_flat[flat_idx], wire.d_send_buf, ns, rb,
                          [&]() { return stage_and_fence(false); })) {
                if(gizmo_controlled_stop_local_reason() == nullptr) {
                    gizmo_request_controlled_stop(90009004,
                        "corridor GPU-direct pack reported a device error",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                local_aborted = true;
            }
        }
        static char abort_dummy = 0;
        const char *send_mpi = stage_send_pin ? wire.pin_send_buf : wire.d_send_buf;
        for(int peer = 0; peer < peers; ++peer) {
            const int count = soff[peer + 1] - soff[peer];
            if(!count) {continue;}
            const bool peer_pin = !local_aborted && hybrid_send_pin && s_dir_send_pin_off[(size_t)peer] >= 0;
            const void *src = local_aborted
                ? (const void *)&abort_dummy
                : (peer_pin ? (const void *)(wire.pin_xpmem_send + (size_t)s_dir_send_pin_off[(size_t)peer] * rb)
                            : (const void *)(send_mpi + (size_t)soff[peer] * rb));
            const int nbytes = local_aborted ? 0 : (int)((size_t)count * rb);
            gx_corridor_wire_require(
                MPI_Isend(src, nbytes, MPI_BYTE,
                          plan.peers[peer].peer, tag, MPI_COMM_WORLD, &requests[n_req++]) == MPI_SUCCESS,
                "corridor device send could not be posted");
            if(!local_aborted && rec.native_hydro) {
                if(stage_send_pin || peer_pin) {g_gx_corridor_diag.refresh_host_send += (long long)count * rb;}
                else {g_gx_corridor_diag.refresh_device_send += (long long)count * rb;}
            }
        }
    } else if(!local_aborted && rec.on_pack_fenced != nullptr) {
        if(!gx_settle_pack_hook_host_boundary(rec, rb)) {
            local_aborted = true;
        }
    }
    if(n_req) {
        gx_corridor_wire_require(MPI_Waitall(n_req, requests, statuses) == MPI_SUCCESS,
                                 "corridor device payload completion failed");
    }
    bool peer_aborted = false;
    for(int peer = 0, r = 0; peer < peers; ++peer) {
        const int count = roff[peer + 1] - roff[peer];
        if(!count) {continue;}
        int bytes = 0;
        const int expected_bytes = (int)((size_t)count * rb);
        gx_corridor_wire_require(r < n_recv_req
                                 && MPI_Get_count(&statuses[r], MPI_BYTE, &bytes) == MPI_SUCCESS
                                 && statuses[r].MPI_SOURCE == plan.peers[peer].peer
                                 && statuses[r].MPI_TAG == tag
                                 && (bytes == expected_bytes || bytes == 0),
                                 "corridor received an invalid device payload");
        if(bytes == 0) {peer_aborted = true;}
        ++r;
    }
    if(local_aborted || peer_aborted) {
        if(peer_aborted && gizmo_controlled_stop_local_reason() == nullptr) {
            gizmo_request_controlled_stop(90009004,
                "corridor GPU-direct: peer aborted exchange",
                __FILE__, __LINE__, __FUNCTION__);
        }
        return 1;
    }
    if(nr) {
        if(stage_recv_pin || hybrid_recv_pin) {
            bool h2d_ok = true;
            try {
                const GxPlanExec exec;
                using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                if(stage_recv_pin) {
                    Kokkos::deep_copy(exec,
                        Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(recv, recv_bytes),
                        Kokkos::View<const char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(wire.recv[slot].pin_buf, recv_bytes));
                } else {
                    gx_hybrid_copy_h2d(exec, recv, wire.recv[slot].pin_xpmem_buf, s_dir_recv_runs);
                }
            } catch(...) {
                h2d_ok = false;
            }
            gx_corridor_wire_require(h2d_ok, "corridor pinned receive H2D staging failed");
        }
        gx_corridor_wire_require(rec.unpack_device(plan.d_recv_flat[flat_idx], recv, nr, rb, rflat, flat_idx) > 0
                                 && gizmo_controlled_stop_local_reason() == nullptr
                                 && gx_plan_recv_slot_record(wire, slot),
                                 "corridor GPU-direct unpack failed");
    }
    return 1;
}

static int gx_plan_run_impl(GhostStridePlan &plan, GhostPlanBuffers &wire, const struct ghost_compact_record *rec,
                            int lo, int hi, int flat_idx, int tag_base)
{
    if(!plan.valid || plan.async_prepared || plan.async_pending || !rec || rec->bytes == 0
       || rec->bytes > plan.max_rec_bytes
       || plan.epoch != g_ghost_provenance_epoch
       || plan.layout.generation != particle_arena::layout_stamp().generation
       || plan.built_ti != All.Ti_Current) {
        return 0;
    }
    if(&plan == &g_stride_plan) {g_tsub_diag_sync_calls++;}
    const int n_peers = (int)plan.peers.size();
    const int tag = tag_base + (int)(wire.seq++ & 63u);
    const bool native_corridor = &wire == &g_corridor_bufs && (rec->native_hydro || rec->device_direct);
    const bool host_corridor = native_corridor && gx_compact_hydro_host_transport(rec);
    if(native_corridor && !host_corridor && gizmo_mpi_gpu_direct_enabled()) {
        if(n_peers) {return gx_corridor_run_direct(plan, wire, *rec, lo, hi, flat_idx, tag);}
        if(rec->on_pack_fenced != nullptr && gizmo_controlled_stop_local_reason() == nullptr) {
            (void)gx_settle_pack_hook_host_boundary(*rec, rec->bytes);
        }
        return 1;
    }
    auto ensure_host_slot_map = [&](bool is_send) {
        if(!plan.device_maps) {return;}
        const int n_need = is_send ? plan.send_peer_off[flat_idx].back() : plan.recv_peer_off[flat_idx].back();
        auto &vec = is_send ? plan.send_flat[flat_idx] : plan.recv_flat[flat_idx];
        if((int)vec.size() == n_need) {return;}
        try {
            vec.resize(n_need);
            if(n_need > 0) {
                const int *d_src = is_send ? plan.d_send_flat[flat_idx] : plan.d_recv_flat[flat_idx];
                const size_t map_bytes = (size_t)n_need * sizeof(int);
                if(map_bytes < ((size_t)1 << 20)) {
                    using DeviceInts = Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    try {
                        const GxPlanExec exec;
                        Kokkos::deep_copy(exec, GxPlanHostInts(vec.data(), n_need), DeviceInts(d_src, n_need));
                        exec.fence("corridor host slot map");
                    } catch(const std::exception &) {
                        gx_corridor_wire_require(false, is_send
                            ? "legacy transport could not read its corridor export slots"
                            : "legacy transport could not read its corridor receive slots");
                    }
                } else {
                    gx_corridor_wire_require(gizmo_gpu_copy_from_device_staged(vec.data(), d_src, map_bytes),
                                             is_send
                                                 ? "legacy transport could not read its corridor export slots"
                                                 : "legacy transport could not read its corridor receive slots");
                }
            }
        } catch(const std::bad_alloc &) {
            gx_corridor_wire_require(false, "legacy transport could not reserve corridor slots");
        }
    };
    if(n_peers == 0) {
        if(rec->on_pack_fenced != nullptr && gizmo_controlled_stop_local_reason() == nullptr) {
            if(!gx_settle_pack_hook_host_boundary(*rec, rec->bytes)) {return 1;}
        }
        if(gizmo_controlled_stop_local_reason() != nullptr) {return 1;}
        if(rec->unpack_batch && rec->unpack_batch(NULL, NULL, 0, rec->bytes)) {return 1;}
        ghost_refresh_make_device_visible(NumPart_before_ghost, NumGhostParticles);
        return 1;
    }
    const size_t rb = rec->bytes;
    const int *sslots = plan.send_slots.data();
    const int *rslots = plan.recv_slots.data();
    MPI_Request *reqs = wire.reqs.data();
    MPI_Status *statuses = wire.statuses.data();
    int n_req = 0;
    int n_recv_req = 0;
    bool local_aborted = (gizmo_controlled_stop_local_reason() != NULL);

    /* Lazily flatten slot indices for [lo..hi] into slot flat_idx. */
    if(!plan.flat_built[flat_idx]) {
        (void)gx_plan_build_host_flat_range(plan, flat_idx, lo, hi);
    }

    if(plan.flat_built[flat_idx]) {
        const GxMpiBufferUse wire_use;
        const auto &soff = plan.send_peer_off[flat_idx];
        const auto &roff = plan.recv_peer_off[flat_idx];
        const int tot_send = soff[(size_t)n_peers];
        const int tot_recv = roff[(size_t)n_peers];
        const int *sflat = plan.send_flat[flat_idx].empty() ? nullptr : plan.send_flat[flat_idx].data();
        const int *rflat = plan.recv_flat[flat_idx].empty() ? nullptr : plan.recv_flat[flat_idx].data();

        /* Optional portable GPU-direct MPI path, plus host-staged GPU pack/unpack when
         * GPU-direct MPI is disabled (e.g. coherent-memory GB200 where host MPI avoids
         * GPU-direct NIC registration overhead while GPU pack/unpack avoids CPU HBM C2C
         * random scatter/gather of 4+ KB CellP structs). Send and recv are independently
         * negotiable per rank because wire bytes are bit-identical across paths. */
        const bool gpu_mpi_on = (gizmo_mpi_gpu_direct_enabled() != 0);
        const bool stage_native = !gpu_mpi_on && rec->native_hydro && &wire == &g_corridor_bufs;
        const bool host_stage_gpu_pack = (!gpu_mpi_on
                                          && gizmo_particle_storage_is_device_resident() != 0);
        const bool safe_in_place = !host_corridor
            && gizmo_particle_storage_device_reads_in_place() && !gizmo_gpu_is_host_backend();
        bool use_dev_send = (!local_aborted && safe_in_place && rec->pack_device != nullptr && tot_send > 0
                             && (gpu_mpi_on || stage_native || (host_stage_gpu_pack && tot_send >= 256 && wire.send_buf != nullptr))
                             && rec->pack_device(nullptr, nullptr, 0, rb) != 0);
        bool use_dev_recv = (!local_aborted && safe_in_place && rec->unpack_device != nullptr && tot_recv > 0
                             && (gpu_mpi_on || stage_native || (host_stage_gpu_pack && tot_recv >= 256 && wire.recv_buf != nullptr))
                             && rec->unpack_device(nullptr, nullptr, 0, rb, nullptr, -1) != 0);
        if((use_dev_send || use_dev_recv)
           && !gx_plan_ensure_dev_flat(plan, flat_idx, sflat, tot_send, rflat, tot_recv)) {
            use_dev_send = false;
            use_dev_recv = false;
        }
        char *dev_send_buf = nullptr;
        char *dev_recv_buf = nullptr;
        int send_chunk_n = tot_send;
        int recv_chunk_n = tot_recv;
        const bool chunk_host_stage = !gpu_mpi_on && gizmo_gpu_memory_is_host_coherent() && !rec->native_hydro;
        if(use_dev_send) {
            if(chunk_host_stage) {
                const size_t max_rec = (rb > 0 && rb <= GIZMO_STRIDE_PLAN_PINNED_CAP_BYTES)
                    ? (GIZMO_STRIDE_PLAN_PINNED_CAP_BYTES / rb) : 0;
                if(max_rec == 0) {
                    use_dev_send = false;
                } else if((size_t)tot_send > max_rec) {
                    send_chunk_n = (max_rec > (size_t)INT_MAX) ? INT_MAX : (int)max_rec;
                }
            }
        }
        if(use_dev_send) {
            const int ok = gpu_mpi_on
                ? (int)gx_plan_grow_wire(wire, wire.d_send_buf, wire.d_send_cap,
                                         (size_t)tot_send * rb, "gx_stride_dev_sbuf")
                : gx_stride_ensure_stage_dev_buf(wire.d_stage_send_buf, wire.d_stage_send_cap,
                                                 (size_t)send_chunk_n * rb, "gx_stride_stage_sbuf");
            if(ok) {dev_send_buf = gpu_mpi_on ? wire.d_send_buf : wire.d_stage_send_buf;}
            else   {use_dev_send = false;}
        }
        if(gizmo_controlled_stop_local_reason() != NULL) {
            local_aborted = true;
            use_dev_send = false;
            use_dev_recv = false;
        }
        int recv_slot_idx = -1;
        if(!local_aborted && tot_recv > 0 && !gpu_mpi_on && wire.stage_recv.in_use) {
            if(!gx_plan_recv_slot_wait(wire.stage_recv)) {
                if(gizmo_controlled_stop_local_reason() == NULL) {
                    gizmo_request_controlled_stop(90009003, "ghost_refresh_plan: prior staged device unpack did not drain",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                local_aborted = true;
                use_dev_send = false;
                use_dev_recv = false;
            }
        }
        if(use_dev_recv) {
            if(gpu_mpi_on) {
                use_dev_recv = gx_plan_recv_acquire(wire, (size_t)tot_recv * rb, recv_slot_idx, "gx_stride_dev_rbuf");
                if(use_dev_recv) {dev_recv_buf = wire.recv[recv_slot_idx].buf;}
            } else {
                if(chunk_host_stage) {
                    const size_t max_rec = GIZMO_STRIDE_PLAN_PINNED_CAP_BYTES / rb;
                    recv_chunk_n = (int)std::min((size_t)tot_recv, max_rec);
                }
                use_dev_recv = recv_chunk_n > 0
                    && gx_stride_ensure_stage_dev_buf(wire.stage_recv.buf, wire.stage_recv.cap,
                                                      (size_t)recv_chunk_n * rb, "gx_stride_stage_rbuf");
                if(use_dev_recv) {dev_recv_buf = wire.stage_recv.buf;}
            }
        }
        if(gizmo_controlled_stop_local_reason() != NULL) {
            local_aborted = true;
            use_dev_send = false;
            use_dev_recv = false;
        }
        if(rec->native_hydro) {
            g_gx_corridor_diag.refresh_host_send += (long long)tot_send * rb;
            g_gx_corridor_diag.refresh_host_recv += (long long)tot_recv * rb;
        }
        /* Reserve corridor legacy host wire buffers lazily: required only when host
         * pack/unpack runs, and non-fatal for small pinned staging when GPU-direct is active. */
        const size_t send_req_b = (size_t)tot_send * rb;
        const size_t recv_req_b = (size_t)tot_recv * rb;
        const bool discrete_gpu = !gizmo_gpu_memory_is_host_coherent();
        const size_t xpmem_cap = gx_wire_xpmem_cap(wire);
        const bool slot_pin_recv_elig = gpu_mpi_on && discrete_gpu && use_dev_recv && recv_slot_idx >= 0
                                        && tot_recv > 0 && recv_chunk_n >= tot_recv
                                        && recv_req_b <= GX_PLAN_SYNC_PINNED_STAGE_MAX_BYTES;
        bool stage_recv_slot_pin = false;
        if(slot_pin_recv_elig) {
            stage_recv_slot_pin = (gx_ensure_pin_recv_slot(wire.recv[recv_slot_idx].pin_buf,
                                                           wire.recv[recv_slot_idx].pin_cap,
                                                           recv_req_b, "gx_plan_pin_recv") != 0);
        }
        if((&wire == &g_corridor_bufs || plan.device_maps) && gpu_mpi_on) {
            if(tot_send > 0) {
                if(!use_dev_send) {
                    gx_corridor_wire_require(
                        gx_stride_ensure_buf(wire.send_buf, wire.send_cap, wire.send_pinned, send_req_b, "gx_corridor_legacy_send"),
                        "corridor could not reserve host send wire storage for its legacy record");
                } else if(send_req_b <= GX_PLAN_SYNC_PINNED_STAGE_MAX_BYTES) {
                    (void)gx_stride_ensure_buf(wire.send_buf, wire.send_cap, wire.send_pinned, send_req_b, "gx_corridor_legacy_send");
                }
            }
            if(tot_recv > 0 && !stage_recv_slot_pin) {
                if(!use_dev_recv) {
                    gx_corridor_wire_require(
                        gx_stride_ensure_buf(wire.recv_buf, wire.recv_cap, wire.recv_pinned, recv_req_b, "gx_corridor_legacy_recv"),
                        "corridor could not reserve host receive wire storage for its legacy record");
                } else if(recv_req_b <= GX_PLAN_SYNC_PINNED_STAGE_MAX_BYTES) {
                    (void)gx_stride_ensure_buf(wire.recv_buf, wire.recv_cap, wire.recv_pinned, recv_req_b, "gx_corridor_legacy_recv");
                }
            }
        }
        char *sbuf = wire.send_buf;
        char *rbuf = wire.recv_buf;

        /* Synchronous small/medium host staging on discrete GPU when the plan's pinned
         * wire buffers are already resident (direct pinned DMA avoids the >1 MiB staging
         * bounce and keeps MPICH IPC=0 intra-node traffic on host SHM/XPMEM; above 4 MiB,
         * hybrid splits intra-node peers onto fixed pinned-XPMEM and inter-node onto RDMA). */
        const bool stage_send_host = use_dev_send && (sbuf != nullptr)
                                     && (!gpu_mpi_on
                                         || (discrete_gpu && (wire.send_pinned != 0)
                                             && ((size_t)tot_send * rb <= GX_PLAN_SYNC_PINNED_STAGE_MAX_BYTES)
                                             && ((size_t)tot_send * rb <= wire.send_cap)));
        const bool stage_recv_host = stage_recv_slot_pin
                                     || (use_dev_recv && (rbuf != nullptr)
                                         && (!gpu_mpi_on
                                             || (discrete_gpu && (wire.recv_pinned != 0)
                                                 && ((size_t)tot_recv * rb <= GX_PLAN_SYNC_PINNED_STAGE_MAX_BYTES)
                                                 && ((size_t)tot_recv * rb <= wire.recv_cap))));
        static std::vector<int> s_plan_send_pin_off, s_plan_recv_pin_off;
        static std::vector<GxHybridCopyRun> s_plan_send_runs, s_plan_recv_runs;
        bool hybrid_send_pin = false, hybrid_recv_pin = false;
        if(gpu_mpi_on && discrete_gpu && gizmo_use_intranode_xpmem_pin()
           && !plan.async_pending && !plan.async_prepared) {
            if(use_dev_send && !stage_send_host && send_chunk_n >= tot_send && tot_send > 0) {
                try {
                    s_plan_send_pin_off.assign((size_t)n_peers, -1);
                    s_plan_send_runs.clear();
                    int pin_slots = 0;
                    for(int p = 0; p < n_peers; ++p) {
                        const int ns = soff[(size_t)p + 1] - soff[(size_t)p];
                        if(ns <= 0 || !gizmo_peer_is_same_node(plan.peers[(size_t)p].peer)) {continue;}
                        s_plan_send_pin_off[(size_t)p] = pin_slots;
                        gx_hybrid_append_run(s_plan_send_runs, (size_t)soff[(size_t)p] * rb,
                                             (size_t)pin_slots * rb, (size_t)ns * rb);
                        pin_slots += ns;
                    }
                    const size_t sb = (size_t)pin_slots * rb;
                    if(sb > 0 && sb <= xpmem_cap
                       && gx_ensure_pin_fixed(wire.pin_xpmem_send, wire.pin_xpmem_send_cap,
                                              sb, xpmem_cap, "gx_plan_xpmem_send") != 0) {
                        hybrid_send_pin = true;
                    }
                } catch(...) {hybrid_send_pin = false;}
            }
            if(use_dev_recv && !stage_recv_host && recv_slot_idx >= 0 && recv_chunk_n >= tot_recv && tot_recv > 0) {
                try {
                    s_plan_recv_pin_off.assign((size_t)n_peers, -1);
                    s_plan_recv_runs.clear();
                    int pin_slots = 0;
                    for(int p = 0; p < n_peers; ++p) {
                        const int nr = roff[(size_t)p + 1] - roff[(size_t)p];
                        if(nr <= 0 || !gizmo_peer_is_same_node(plan.peers[(size_t)p].peer)) {continue;}
                        s_plan_recv_pin_off[(size_t)p] = pin_slots;
                        gx_hybrid_append_run(s_plan_recv_runs, (size_t)roff[(size_t)p] * rb,
                                             (size_t)pin_slots * rb, (size_t)nr * rb);
                        pin_slots += nr;
                    }
                    const size_t rbytes = (size_t)pin_slots * rb;
                    if(rbytes > 0 && rbytes <= xpmem_cap
                       && gx_ensure_pin_fixed(wire.recv[recv_slot_idx].pin_xpmem_buf, wire.recv[recv_slot_idx].pin_xpmem_cap,
                                              rbytes, xpmem_cap, "gx_plan_xpmem_recv") != 0) {
                        hybrid_recv_pin = true;
                    }
                } catch(...) {hybrid_recv_pin = false;}
            }
        }

        char *const recv_mpi_buf = stage_recv_slot_pin
            ? wire.recv[recv_slot_idx].pin_buf
            : ((use_dev_recv && !stage_recv_host) ? dev_recv_buf : rbuf);
        const auto post_receives = [&]() {
            for(int p = 0; p < n_peers; p++) {
                const int nr = roff[(size_t)p + 1] - roff[(size_t)p];
                if(nr > 0) {
                    char *dst = (hybrid_recv_pin && s_plan_recv_pin_off[(size_t)p] >= 0)
                        ? (wire.recv[recv_slot_idx].pin_xpmem_buf + (size_t)s_plan_recv_pin_off[(size_t)p] * rb)
                        : (recv_mpi_buf + (size_t)roff[(size_t)p] * rb);
                    MPI_Irecv(dst, (int)((size_t)nr * rb),
                              MPI_BYTE, plan.peers[(size_t)p].peer, tag, MPI_COMM_WORLD, &reqs[n_req++]);
                }
            }
            n_recv_req = n_req;
        };
        /* Post before the pack so peers can start transfers while this rank's
         * GPU is still producing its sends. Delay only for a live buffer reader. */
        post_receives();
        bool pack_hook_done = false;
        if(use_dev_send) {
            if(stage_send_host && send_chunk_n < tot_send) {
                /* Settle any pending caller dependency before chunked device pack. */
                if(rec->on_pack_fenced != nullptr && !local_aborted) {
                    pack_hook_done = true;
                    if(!gx_settle_pack_hook_host_boundary(*rec, rb)) {
                        use_dev_send = false;
                        local_aborted = true;
                    }
                }
                /* Chunk large host-staged packs through the bounded 64 MiB device staging buffer
                 * so multi-hundred-MB refreshes (e.g. pre_hydro_force on 24M+ cell runs) stay on
                 * GPU without extra HBM or CPU C2C strided reads of CellP[]. */
                for(int off = 0; !local_aborted && off < tot_send; ) {
                    const int cnt = (tot_send - off < send_chunk_n) ? (tot_send - off) : send_chunk_n;
                    const int pack_rc = rec->pack_device(plan.d_send_flat[flat_idx] + off, dev_send_buf, cnt, rb);
                    if(pack_rc < 0) {
                        use_dev_send = false;
                        local_aborted = true;
                        break;
                    } else if(pack_rc == 0) {
                        use_dev_send = false;
                        break;
                    } else if(!gizmo_gpu_copy_from_device_staged(sbuf + (size_t)off * rb, dev_send_buf, (size_t)cnt * rb)) {
                        use_dev_send = false;
                        local_aborted = true;
                        break;
                    }
                    off += cnt;
                }
            } else if(send_chunk_n < tot_send) {
                /* Defensive guard: never launch a full-size pack into a chunk-sized device buffer. */
                use_dev_send = false;
            } else {
                const bool defer_pack_fence = (stage_send_host && (wire.send_pinned != 0))
                                           || hybrid_send_pin
                                           || (rec->on_pack_fenced != nullptr);
                int pack_rc = -1;
                bool pack_fenced_recover = false;
                try {
                    const GxPackFenceDeferScope defer_fence(defer_pack_fence);
                    pack_rc = rec->pack_device(plan.d_send_flat[flat_idx], dev_send_buf, tot_send, rb);
                } catch(...) {
                    int fenced = 0;
                    if(!gx_stride_fence_device_safe(fenced)) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "gx_plan_run_impl: pack exception recovery fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    pack_fenced_recover = true;
                    (void)gx_pack_finish_deferred_after_fence();
                    pack_rc = -1;
                }
                if(pack_rc < 0) {
                    if(!pack_fenced_recover && (defer_pack_fence || g_gx_deferred_pack_fn != nullptr)) {
                        int fenced = 0;
                        if(!gx_stride_fence_device_safe(fenced)) {
                            gizmo_fatal_hard_exit_reviewed(90009003,
                                "gx_plan_run_impl: failed deferred pack drain failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        (void)gx_pack_finish_deferred_after_fence();
                    }
                    hybrid_send_pin = false;
                    use_dev_send = false;
                    local_aborted = true;
                } else if(pack_rc == 0) {
                    if(!pack_fenced_recover && g_gx_deferred_pack_fn != nullptr) {
                        int fenced = 0;
                        if(!gx_stride_fence_device_safe(fenced)) {
                            gizmo_fatal_hard_exit_reviewed(90009003,
                                "gx_plan_run_impl: declined deferred pack drain failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        (void)gx_pack_finish_deferred_after_fence();
                    }
                    hybrid_send_pin = false;
                    use_dev_send = false;
                } else if(defer_pack_fence) {
                    auto plan_stage_and_fence = [&]() -> bool {
                        try {
                            const GxPlanExec exec;
                            using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                            if(hybrid_send_pin) {
                                gx_hybrid_copy_d2h(exec, wire.pin_xpmem_send, dev_send_buf, s_plan_send_runs);
                                exec.fence("gx_plan_pin_send_ready");
                                ghost_plan_device_recv_fenced();
                            } else if(stage_send_host && wire.send_pinned != 0) {
                                Kokkos::deep_copy(exec,
                                    Kokkos::View<char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(sbuf, (size_t)tot_send * rb),
                                    Kokkos::View<const char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(dev_send_buf, (size_t)tot_send * rb));
                                exec.fence("gx_plan_pin_send_ready");
                                ghost_plan_device_recv_fenced();
                            } else {
                                exec.fence("gx_plan_dev_send_ready");
                                ghost_plan_device_recv_fenced();
                                if(stage_send_host) {
                                    if(!gizmo_gpu_copy_from_device_staged(sbuf, dev_send_buf, (size_t)tot_send * rb)) {
                                        return false;
                                    }
                                }
                            }
                            return true;
                        } catch(...) {
                            int fenced = 0;
                            (void)gx_stride_fence_device_safe(fenced);
                            if(!fenced) {
                                gizmo_fatal_hard_exit_reviewed(90009003,
                                    "gx_plan_run_impl: pinned send staging recovery fence failed",
                                    __FILE__, __LINE__, __FUNCTION__);
                            }
                            return false;
                        }
                    };
                    bool copy_ok = plan_stage_and_fence();
                    if(copy_ok) {
                        pack_hook_done = true;
                        copy_ok = gx_invoke_pack_completion_hook(
                            *rec, plan.d_send_flat[flat_idx], dev_send_buf, tot_send, rb, plan_stage_and_fence);
                    } else {
                        (void)gx_pack_finish_deferred_after_fence();
                        if(gizmo_controlled_stop_local_reason() == NULL) {
                            gizmo_request_controlled_stop(90009001,
                                "gx_plan_run_impl: pinned send staging copy failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                    }
                    if(!copy_ok) {
                        hybrid_send_pin = false;
                        use_dev_send = false;
                        local_aborted = true;
                    }
                } else if(stage_send_host) {
                    if(!gizmo_gpu_copy_from_device_staged(sbuf, dev_send_buf, (size_t)tot_send * rb)) {
                        use_dev_send = false;
                        local_aborted = true;
                    }
                }
            }
        }
        if(gizmo_controlled_stop_local_reason() != NULL) {local_aborted = true;}
        if(!local_aborted && !pack_hook_done && rec->on_pack_fenced != nullptr) {
            if(!gx_settle_pack_hook_host_boundary(*rec, rb)) {
                local_aborted = true;
            }
        }

        /* Host-pack fallback if !use_dev_send, then post all sends (0 bytes on local_aborted). */
        if(tot_send > 0) {
            if(!local_aborted && !use_dev_send) {
                if(rec->unpack_device) {
                    (void)rec->unpack_device(nullptr, nullptr, -2, rb, nullptr, -1);
                    if(gizmo_controlled_stop_local_reason() != NULL) {local_aborted = true;}
                }
                if(!local_aborted && rec->prepare_host_pack) {
                    rec->prepare_host_pack();
                    if(gizmo_controlled_stop_local_reason() != NULL) {local_aborted = true;}
                }
                if(!local_aborted) {
                    if((&wire == &g_corridor_bufs || plan.device_maps) && gpu_mpi_on && (!sbuf || wire.send_cap < send_req_b)) {
                        gx_corridor_wire_require(
                            gx_stride_ensure_buf(wire.send_buf, wire.send_cap, wire.send_pinned, send_req_b, "gx_corridor_legacy_send"),
                            "corridor could not reserve late host send wire storage for its legacy record");
                        sbuf = wire.send_buf;
                    }
                    ensure_host_slot_map(true);
                    sflat = plan.send_flat[flat_idx].data();
                    OTH_HOST_ACQ_IF(&plan == &g_corridor_plan);
                    OTH_HOT_DEP_IF(&plan == &g_corridor_plan);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, tot_send))
#endif
                    for(int k = 0; k < tot_send; k++) {rec->pack(sflat[k], sbuf + (size_t)k * rb);}
                    if(gizmo_controlled_stop_local_reason() != NULL) {local_aborted = true;}
                }
            }
            static char abort_dummy = 0;
            char *const send_mpi_buf = (!local_aborted && use_dev_send && !stage_send_host) ? dev_send_buf : sbuf;
            for(int p = 0; p < n_peers; p++) {
                const int ns = soff[(size_t)p + 1] - soff[(size_t)p];
                if(ns > 0) {
                    const int nbytes = local_aborted ? 0 : (int)((size_t)ns * rb);
                    const bool peer_pin = (!local_aborted && use_dev_send && hybrid_send_pin && s_plan_send_pin_off[(size_t)p] >= 0);
                    void *const ptr = local_aborted
                        ? (void *)&abort_dummy
                        : (peer_pin ? (void *)(wire.pin_xpmem_send + (size_t)s_plan_send_pin_off[(size_t)p] * rb)
                                    : (void *)(send_mpi_buf + (size_t)soff[(size_t)p] * rb));
                    MPI_Isend(ptr, nbytes, MPI_BYTE,
                              plan.peers[(size_t)p].peer, tag, MPI_COMM_WORLD, &reqs[n_req++]);
                }
            }
        }
        /* Complete the exchange and require an exact byte count before unpacking. */
        if(n_req > 0) {MPI_Waitall(n_req, reqs, statuses);}
        bool peer_aborted = false;
        for(int p = 0, r = 0; p < n_peers && r < n_recv_req; p++) {
            const int nr = roff[(size_t)p + 1] - roff[(size_t)p];
            if(nr == 0) {continue;}
            int got_bytes = 0;
            MPI_Get_count(&statuses[r++], MPI_BYTE, &got_bytes);
            if(got_bytes != (int)((size_t)nr * rb)) {peer_aborted = true;}
        }
        if(local_aborted || peer_aborted) {
            if(peer_aborted && gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009004, "ghost_refresh_plan: peer aborted exchange",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            return 1;
        }
        int host_unp_start = 0;
        if(use_dev_recv) {
            if(stage_recv_host && recv_chunk_n < tot_recv) {
                while(host_unp_start < tot_recv) {
                    if(!gx_plan_recv_slot_wait(wire.stage_recv)) {return 1;}
                    const int off = host_unp_start;
                    const int count = std::min(tot_recv - off, recv_chunk_n);
                    if(!gizmo_gpu_copy_to_device_staged(dev_recv_buf, rbuf + (size_t)off * rb,
                                                       (size_t)count * rb)) {break;}
                    const int rc = rec->unpack_device(plan.d_recv_flat[flat_idx] + off, dev_recv_buf,
                                                      count, rb, rflat ? (rflat + off) : nullptr, flat_idx);
                    if(rc == 0) {break;}
                    if(!gx_plan_recv_reader_record(wire.stage_recv)) {return 1;}
                    if(rc < 0) {
                        if(gizmo_controlled_stop_local_reason() == NULL) {
                            gizmo_request_controlled_stop(90009001, "ghost_refresh_plan: chunked device unpack failed",
                                                          __FILE__, __LINE__, __FUNCTION__);
                        }
                        return 1;
                    }
                    host_unp_start += count;
                }
                if(host_unp_start == tot_recv || gizmo_controlled_stop_local_reason() != NULL) {return 1;}
                if(!gx_plan_recv_slot_wait(wire.stage_recv)) {return 1;}
            } else {
                bool slot_pin_h2d_submitted = false;
                if(stage_recv_slot_pin || hybrid_recv_pin) {
                    bool h2d_ok = true;
                    try {
                        const GxPlanExec exec;
                        using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                        if(stage_recv_slot_pin) {
                            Kokkos::deep_copy(exec,
                                Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(dev_recv_buf, (size_t)tot_recv * rb),
                                Kokkos::View<const char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(wire.recv[recv_slot_idx].pin_buf, (size_t)tot_recv * rb));
                        } else {
                            gx_hybrid_copy_h2d(exec, dev_recv_buf, wire.recv[recv_slot_idx].pin_xpmem_buf, s_plan_recv_runs);
                        }
                        slot_pin_h2d_submitted = true;
                    } catch(...) {
                        int fenced = 0;
                        (void)gx_stride_fence_device_safe(fenced);
                        if(!fenced) {
                            gizmo_fatal_hard_exit_reviewed(90009003,
                                "gx_plan_run_impl: pinned receive H2D recovery fence failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        if(gizmo_controlled_stop_local_reason() == NULL) {
                            gizmo_request_controlled_stop(90009001,
                                "gx_plan_run_impl: pinned receive H2D staging failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        h2d_ok = false;
                    }
                    if(!h2d_ok) {return 1;}
                } else if(stage_recv_host) {
                    const int copy_ok = (wire.recv_pinned != 0)
                        ? gizmo_gpu_copy_to_device_pinned(dev_recv_buf, rbuf, (size_t)tot_recv * rb)
                        : gizmo_gpu_copy_to_device_staged(dev_recv_buf, rbuf, (size_t)tot_recv * rb);
                    if(!copy_ok) {
                        return 1;
                    }
                }
                const int urc = rec->unpack_device(plan.d_recv_flat[flat_idx], dev_recv_buf,
                                                   tot_recv, rb, rflat, flat_idx);
                if(urc != 0 || slot_pin_h2d_submitted) {
                    const int recorded = gpu_mpi_on ? gx_plan_recv_slot_record(wire, recv_slot_idx)
                                                    : gx_plan_recv_reader_record(wire.stage_recv);
                    if(!recorded) {return 1;}
                    if(urc > 0) {return 1;}
                }
                if(urc < 0) {
                    if(gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(90009001, "ghost_refresh_plan: device unpack failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                    return 1;
                }
                if(stage_recv_slot_pin) {
                    /* Host fallback after unpack decline: received bytes already sit in slot pin_buf
                     * and gx_plan_recv_slot_record() above protects the in-flight H2D reader. */
                    rbuf = wire.recv[recv_slot_idx].pin_buf;
                } else if(!stage_recv_host) {
                    if((&wire == &g_corridor_bufs || plan.device_maps) && gpu_mpi_on && (!rbuf || wire.recv_cap < recv_req_b)) {
                        gx_corridor_wire_require(
                            gx_stride_ensure_buf(wire.recv_buf, wire.recv_cap, wire.recv_pinned, recv_req_b, "gx_corridor_legacy_recv"),
                            "corridor could not reserve late host receive wire storage for its legacy record");
                        rbuf = wire.recv_buf;
                    }
                    if(!gizmo_gpu_copy_from_device_staged(rbuf, dev_recv_buf, (size_t)tot_recv * rb)) {
                        return 1;
                    }
                }
            }
        }
        const int rem_recv = tot_recv - host_unp_start;
        if(rem_recv > 0) {
            if(rec->unpack_device) {
                /* Drain any prior async device unpack (e.g. restore / stride) before CPU unpack
                 * reads host ghost metadata, without invoking send-side prepare_host_pack(). */
                (void)rec->unpack_device(nullptr, nullptr, -2, rb, nullptr, -1);
            }
            ensure_host_slot_map(false);
            rflat = plan.recv_flat[flat_idx].data();
        }
        if(rem_recv > 0 && rec->unpack_batch
           && rec->unpack_batch(rflat + host_unp_start, rbuf + (size_t)host_unp_start * rb, rem_recv, rb)) {
            if(rec->write_field_mask) {particle_arena::note_host_write(rec->write_field_mask);}
            return 1;
        }
        if(rem_recv > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, rem_recv))
#endif
            for(int k = host_unp_start; k < tot_recv; k++) {rec->unpack(rflat[k], rbuf + (size_t)k * rb);}
            if(rec->write_field_mask) {particle_arena::note_host_write(rec->write_field_mask);}
        }
    } else {
        if(&wire == &g_corridor_bufs && gizmo_mpi_gpu_direct_enabled()) {
            gx_corridor_wire_require(
                gx_stride_ensure_buf(wire.send_buf, wire.send_cap, wire.send_pinned, (plan.device_maps ? (size_t)ghost_send_home_count : plan.send_slots.size()) * rb, "gx_corridor_legacy_send")
                && gx_stride_ensure_buf(wire.recv_buf, wire.recv_cap, wire.recv_pinned, (plan.device_maps ? (size_t)NumGhostParticles : plan.recv_slots.size()) * rb, "gx_corridor_legacy_recv"),
                "corridor could not reserve wire storage for its legacy record");
        }
        /* Fallback if flat_built hit the cap or host OOM: per-peer pack/unpack (pre-reserved buffers) */
        int tot_send = 0, tot_recv_fb = 0;
        for(int p = 0; p < n_peers; p++) {
            const GhostStridePeer &pe = plan.peers[(size_t)p];
            const int sb = (lo > 0) ? pe.send_end[lo - 1] : 0;
            const int rb_i = (lo > 0) ? pe.recv_end[lo - 1] : 0;
            tot_send += (pe.send_end[hi] - sb);
            tot_recv_fb += (pe.recv_end[hi] - rb_i);
        }
        char *sbuf = wire.send_buf;
        char *rbuf = wire.recv_buf;
        size_t r_off_b = 0;
        std::vector<int> recv_exp_bytes_fb;
        recv_exp_bytes_fb.reserve((size_t)n_peers);
        for(int p = 0; p < n_peers; p++) {
            const GhostStridePeer &pe = plan.peers[(size_t)p];
            const int rb_i = (lo > 0) ? pe.recv_end[lo - 1] : 0;
            const int nr = pe.recv_end[hi] - rb_i;
            if(nr > 0) {
                const int nbytes = (int)((size_t)nr * rb);
                recv_exp_bytes_fb.push_back(nbytes);
                MPI_Irecv(rbuf + r_off_b, nbytes, MPI_BYTE, pe.peer, tag, MPI_COMM_WORLD, &reqs[n_req++]);
                r_off_b += (size_t)nbytes;
            }
        }
        n_recv_req = n_req;
        if(!local_aborted && rec->on_pack_fenced != nullptr) {
            if(!gx_settle_pack_hook_host_boundary(*rec, rb)) {
                local_aborted = true;
            }
        }
        if(tot_send > 0) {
            if(!local_aborted && rec->unpack_device) {
                (void)rec->unpack_device(nullptr, nullptr, -2, rb, nullptr, -1);
                if(gizmo_controlled_stop_local_reason() != NULL) {local_aborted = true;}
            }
            if(!local_aborted && rec->prepare_host_pack) {
                rec->prepare_host_pack();
                if(gizmo_controlled_stop_local_reason() != NULL) {local_aborted = true;}
            }
            static char abort_dummy = 0;
            size_t s_off_b = 0;
            for(int p = 0; p < n_peers; p++) {
                const GhostStridePeer &pe = plan.peers[(size_t)p];
                const int sb = (lo > 0) ? pe.send_end[lo - 1] : 0;
                const int ns = pe.send_end[hi] - sb;
                if(ns <= 0) {continue;}
                char *dst_p = sbuf + s_off_b;
                const int *src_idx = sslots + pe.send_base + sb;
                if(!local_aborted) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(ns >= 256)
#endif
                    for(int k = 0; k < ns; k++) {rec->pack(src_idx[k], dst_p + (size_t)k * rb);}
                    if(gizmo_controlled_stop_local_reason() != NULL) {local_aborted = true;}
                }
                const int nbytes = local_aborted ? 0 : (int)((size_t)ns * rb);
                MPI_Isend(local_aborted ? (void *)&abort_dummy : (void *)dst_p, nbytes, MPI_BYTE, pe.peer, tag, MPI_COMM_WORLD, &reqs[n_req++]);
                s_off_b += (size_t)ns * rb;
            }
        }
        if(n_req > 0) {MPI_Waitall(n_req, reqs, statuses);}
        bool peer_aborted = false;
        for(int r = 0; r < n_recv_req; r++) {
            int got_bytes = 0;
            MPI_Get_count(&statuses[r], MPI_BYTE, &got_bytes);
            if(got_bytes != recv_exp_bytes_fb[(size_t)r]) {peer_aborted = true;}
        }
        if(local_aborted || peer_aborted) {
            if(peer_aborted && gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009004, "ghost_refresh_plan: peer aborted exchange",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            return 1;
        }
        if((tot_recv_fb > 0 || r_off_b > 0) && rec->unpack_device) {
            (void)rec->unpack_device(nullptr, nullptr, -2, rb, nullptr, -1);
        }
        if(rec->unpack_batch) {
            if(tot_recv_fb == 0) {
                if(rec->unpack_batch(NULL, NULL, 0, rb)) {return 1;}
            } else {
                int direct_fb_ok = 0;
                try {
                    std::vector<int> tmp_rflat((size_t)tot_recv_fb);
                    int w_fb = 0;
                    for(int p = 0; p < n_peers; p++) {
                        const GhostStridePeer &pe = plan.peers[(size_t)p];
                        const int rb_i = (lo > 0) ? pe.recv_end[lo - 1] : 0;
                        const int nr = pe.recv_end[hi] - rb_i;
                        if(nr > 0) {
                            memcpy(tmp_rflat.data() + w_fb, rslots + pe.recv_base + rb_i, (size_t)nr * sizeof(int));
                            w_fb += nr;
                        }
                    }
                    direct_fb_ok = rec->unpack_batch(tmp_rflat.data(), rbuf, tot_recv_fb, rb);
                } catch(const std::bad_alloc &) {
                    direct_fb_ok = rec->unpack_batch(NULL, NULL, -1, rb);
                }
                if(direct_fb_ok) {
                    if(rec->write_field_mask) {particle_arena::note_host_write(rec->write_field_mask);}
                    return 1;
                }
            }
        }
        if(r_off_b > 0) {
            size_t cur_off_b = 0;
            for(int p = 0; p < n_peers; p++) {
                const GhostStridePeer &pe = plan.peers[(size_t)p];
                const int rb_i = (lo > 0) ? pe.recv_end[lo - 1] : 0;
                const int nr = pe.recv_end[hi] - rb_i;
                if(nr <= 0) {continue;}
                const char *src_p = rbuf + cur_off_b;
                const int *dst_idx = rslots + pe.recv_base + rb_i;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(nr >= 256)
#endif
                for(int k = 0; k < nr; k++) {rec->unpack(dst_idx[k], src_p + (size_t)k * rb);}
                if(nr > 0 && rec->write_field_mask) {particle_arena::note_host_write(rec->write_field_mask);}
                cur_off_b += (size_t)nr * rb;
            }
        }
    }
    ghost_refresh_make_device_visible(NumPart_before_ghost, NumGhostParticles);
    return 1;
}

/* ============================================================================
 * Cross-Step Persistent Boundary Halo (Independent Metadata + 1-Round P2P)
 * ============================================================================ */
#if GIZMO_S2_HALO_ELIGIBLE
namespace {
struct GhostS2Halo {
    static constexpr double kAlpha = 0.35;
    static constexpr int    kMaxRankRecvCap = 8192;
    static constexpr int    kMaxRankSendCap = 8192;
    static constexpr int    kMaxRankQueryCap = 4096;
    static constexpr int    kS2TagBase = 27800;

    int valid = 0;
    int b_halo = -1;
    int b_halo_cap = TIMEBINS - 1;
    uint32_t halo_gen = 0;
    long long id_epoch = -1;
    long long gas_elig_epoch = -1;
    uint64_t layout_gen = 0;
    int num_local = 0;
    int num_gas_live = 0;
    int num_ghosts = 0;
    int send_home_count = 0;
    long long wb_max_rank_slots = -1;
    double base_safety = 0.0;

    std::vector<int> recv_count, recv_disp, send_count, send_disp;
    std::vector<int> h_send_home;
    int   *d_home_idx = nullptr;
    size_t d_home_idx_cap = 0;
    GhostStridePlan plan;

    long long builds = 0, hits = 0, bypasses = 0, skin_viols = 0, cap_rejects = 0;
    long long inv_id_epoch = 0, inv_gas_elig = 0, inv_nlocal = 0, inv_ngas = 0, inv_layout = 0, inv_other = 0;
    double hit_s = 0.0, build_s = 0.0;
    int disabled_until_domain = 0;

    void invalidate_local(const char *reason) {
        valid = 0;
        gpu_s2_cert_invalidate();
        if(reason && (strcmp(reason, "domain_Decomposition") == 0
                      || strcmp(reason, "domain_Decomposition_light") == 0)) {
            disabled_until_domain = 0;
            b_halo_cap = TIMEBINS - 1;
        }
    }

    void release_all(int &dev_fenced) {
        valid = 0;
        gpu_s2_cert_release_all();
        if(d_home_idx) {
            gx_stride_fence_device_safe(dev_fenced);
            gizmo_gpu_free_device_unfenced(d_home_idx);
            d_home_idx = nullptr;
            d_home_idx_cap = 0;
        }
        gx_plan_release_single(plan, dev_fenced);
        std::vector<int>().swap(recv_count);
        std::vector<int>().swap(recv_disp);
        std::vector<int>().swap(send_count);
        std::vector<int>().swap(send_disp);
        std::vector<int>().swap(h_send_home);
    }

    bool capture_from_live_pool(size_t rec_bytes, int b_used, uint32_t gen, double safety_base) {
        valid = 0;
        const bool pool_ok = (NumPart_before_ghost >= 0 && ghost_wb_recv_count != NULL
                              && ghost_wb_send_count != NULL && ghost_wb_recv_disp != NULL
                              && ghost_wb_send_disp != NULL && g_active_peers_valid != 0);
        const int loc_recv = pool_ok ? NumGhostParticles : 0;
        const int loc_send = pool_ok ? ghost_send_home_count : 0;
        const int has_home = (pool_ok && (loc_recv == 0 || (g_ghost_home_dev_epoch != 0
                              && g_ghost_home_dev_epoch == g_ghost_provenance_epoch
                              && g_ghost_home_dev != nullptr))) ? 1 : 0;
        const int has_send = (pool_ok && (loc_send == 0 || ghost_send_home_idx != nullptr
                              || g_ghost_send_home_dev != nullptr)) ? 1 : 0;
        /* Every rank participates unconditionally before any return so collectives always match. */
        int loc_chk[4] = {loc_recv, loc_send, (pool_ok && has_home && has_send) ? 0 : 1,
                          (gizmo_controlled_stop_local_reason() != nullptr) ? 1 : 0};
        int glob_chk[4] = {0, 0, 0, 0};
        MPI_Allreduce(loc_chk, glob_chk, 4, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(glob_chk[2] != 0 || glob_chk[3] != 0) {return false;}
        if(glob_chk[0] > kMaxRankRecvCap || glob_chk[1] > kMaxRankSendCap) {
            cap_rejects++;
            if(b_used > 0) {b_halo_cap = b_used - 1;}
            else {disabled_until_domain = 1;}
            gpu_s2_cert_invalidate();
            return false;
        }

        try {
            recv_count.assign(ghost_wb_recv_count, ghost_wb_recv_count + NTask);
            recv_disp.assign(ghost_wb_recv_disp, ghost_wb_recv_disp + NTask);
            send_count.assign(ghost_wb_send_count, ghost_wb_send_count + NTask);
            send_disp.assign(ghost_wb_send_disp, ghost_wb_send_disp + NTask);
            h_send_home.resize((size_t)loc_send);
            if(loc_send > 0) {
                if(ghost_send_home_idx) {
                    memcpy(h_send_home.data(), ghost_send_home_idx, (size_t)loc_send * sizeof(int));
                } else {
                    int *tmp = gx_copy_send_slots(g_ghost_send_home_dev, loc_send);
                    if(!tmp) {return false;}
                    memcpy(h_send_home.data(), tmp, (size_t)loc_send * sizeof(int));
                    free(tmp);
                }
            }
            if(loc_recv > 0) {
                if(!gx_ensure_dev_slots(d_home_idx, d_home_idx_cap, (size_t)loc_recv * sizeof(int), "s2_home_idx")) {
                    return false;
                }
                const GxPlanExec exec;
                Kokkos::deep_copy(exec,
                    Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_home_idx, loc_recv),
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_ghost_home_dev, loc_recv));
                exec.fence("s2_clone_home_dev");
            }

            /* Build independent 1-class ALL_GHOSTS GhostStridePlan (flat_idx=0). */
            plan.valid = 0;
            plan.n_classes = 1;
            plan.device_maps = true;
            plan.max_rec_bytes = rec_bytes;
            plan.peers.clear();
            plan.peers.reserve(g_active_peers.size());
            plan.send_flat[0].resize((size_t)loc_send);
            plan.recv_flat[0].resize((size_t)loc_recv);
            plan.send_peer_off[0].assign(g_active_peers.size() + 1, 0);
            plan.recv_peer_off[0].assign(g_active_peers.size() + 1, 0);
            int s_pos = 0, r_pos = 0;
            for(size_t pi = 0; pi < g_active_peers.size(); ++pi) {
                const int peer = g_active_peers[pi];
                const int sc = send_count[(size_t)peer];
                const int rc = recv_count[(size_t)peer];
                GhostStridePeer pe{};
                pe.peer = peer;
                pe.send_base = s_pos;
                pe.recv_base = r_pos;
                pe.send_end[0] = sc;
                pe.recv_end[0] = rc;
                plan.peers.push_back(pe);
                if(sc > 0) {
                    memcpy(plan.send_flat[0].data() + s_pos, h_send_home.data() + send_disp[(size_t)peer], (size_t)sc * sizeof(int));
                    s_pos += sc;
                }
                const int r_base = recv_disp[(size_t)peer];
                for(int k = 0; k < rc; ++k) {
                    plan.recv_flat[0][(size_t)(r_pos + k)] = NumPart_before_ghost + r_base + k;
                }
                r_pos += rc;
                plan.send_peer_off[0][pi + 1] = s_pos;
                plan.recv_peer_off[0][pi + 1] = r_pos;
            }
            plan.flat_built[0] = 1;
            plan.dev_flat_built[0] = 0;
            if(!gx_plan_ensure_dev_flat(plan, 0,
                                        plan.send_flat[0].empty() ? nullptr : plan.send_flat[0].data(), s_pos,
                                        plan.recv_flat[0].empty() ? nullptr : plan.recv_flat[0].data(), r_pos)) {
                return false;
            }
            if(!gpu_s2_set_unique_send_slots(plan.d_send_flat[0], s_pos, NumPart_before_ghost)) {
                return false;
            }
            plan.valid = 1;
        } catch(...) {
            plan.valid = 0;
            return false;
        }

        b_halo = b_used;
        halo_gen = gen;
        id_epoch = g_supply_identity_epoch;
        gas_elig_epoch = g_gas_eligibility_epoch;
        layout_gen = particle_arena::layout_stamp().generation;
        num_local = NumPart_before_ghost;
        num_gas_live = N_gas;
        num_ghosts = loc_recv;
        send_home_count = loc_send;
        wb_max_rank_slots = g_ghost_wb_max_rank_slots;
        base_safety = safety_base;
        valid = 1;
        return true;
    }

    void materialize_hit(const ghost_compact_record *import_rec, bool defer_forward_stop_poll) {
        const double t0 = MPI_Wtime();
        /* Entered strictly after a rank-uniform hit vote: any local resource failure here must
         * terminate rather than fall through into a divergent collective discovery path. */
        if(!valid || !plan.valid || !import_rec || NumPart_before_ghost >= 0
           || NumPart != num_local || N_gas != num_gas_live) {
            gizmo_fatal_hard_exit_reviewed(90009004, "persistent halo hit: inconsistent live pool state",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        int *comm_runs = (int *)malloc((size_t)(4 * NTask) * sizeof(int));
        /* Always allocate non-NULL >=1 slot (matching ghost_exchange_impl) so 0-send ranks
         * still satisfy downstream corridor_plan_build / stride_plan_build provenance checks. */
        int *s_idx = (int *)malloc((size_t)(send_home_count > 0 ? send_home_count : 1) * sizeof(int));
        if(!comm_runs || !s_idx) {
            free(comm_runs); free(s_idx);
            gizmo_fatal_hard_exit_reviewed(90009004, "persistent halo hit: provenance allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        if(send_home_count > 0) {
            memcpy(s_idx, h_send_home.data(), (size_t)send_home_count * sizeof(int));
        }
        if(num_ghosts > 0) {
            if(!gx_ensure_dev_slots(g_ghost_home_dev, g_ghost_home_dev_cap, (size_t)num_ghosts * sizeof(int),
                                    "gx_ghost_home_dev")) {
                free(comm_runs); free(s_idx);
                gizmo_fatal_hard_exit_reviewed(90009004, "persistent halo hit: device home_idx alloc failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            try {
                const GxPlanExec exec;
                Kokkos::deep_copy(exec,
                    Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_ghost_home_dev, num_ghosts),
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_home_idx, num_ghosts));
            } catch(...) {
                free(comm_runs); free(s_idx);
                gizmo_fatal_hard_exit_reviewed(90009004, "persistent halo hit: device home_idx copy failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        }

        NumPart_before_ghost = num_local;
        N_gas_before_ghost = num_gas_live;
        NumGhostParticles = num_ghosts;
        NumPart = num_local + num_ghosts;
        g_ghost_wb_max_rank_slots = wb_max_rank_slots;

        ghost_home_rank_map = NULL;
        ghost_home_index_map = NULL;
        ghost_wb_recv_count = comm_runs;
        ghost_wb_recv_disp  = ghost_wb_recv_count + NTask;
        ghost_wb_send_count = ghost_wb_recv_disp + NTask;
        ghost_wb_send_disp  = ghost_wb_send_count + NTask;
        memcpy(ghost_wb_recv_count, recv_count.data(), (size_t)NTask * sizeof(int));
        memcpy(ghost_wb_recv_disp,  recv_disp.data(),  (size_t)NTask * sizeof(int));
        memcpy(ghost_wb_send_count, send_count.data(), (size_t)NTask * sizeof(int));
        memcpy(ghost_wb_send_disp,  send_disp.data(),  (size_t)NTask * sizeof(int));
        ghost_active_peers_rebuild_from_counts();

        if(ghost_send_home_idx) {free(ghost_send_home_idx);}
        ghost_send_set_free(&ghost_send_home_set);
        gx_release_send_slots_device();
        ghost_send_home_idx = s_idx;
        ghost_send_home_count = send_home_count;
        g_ghost_provenance_epoch++;
        g_ghost_home_dev_epoch = (num_ghosts > 0) ? g_ghost_provenance_epoch : 0;
        g_ghost_pool_current_ti = All.Ti_Current;
        ghost_corridor_plan_clear();

        plan.epoch = g_ghost_provenance_epoch;
        plan.layout = particle_arena::layout_stamp();
        plan.built_ti = All.Ti_Current;
        if(import_rec->bytes > plan.max_rec_bytes) {plan.max_rec_bytes = import_rec->bytes;}
        try {
            if(g_corridor_bufs.reqs.size() < 2 * plan.peers.size() + 1) {
                g_corridor_bufs.reqs.resize(2 * plan.peers.size() + 1);
                g_corridor_bufs.statuses.resize(g_corridor_bufs.reqs.size());
            }
        } catch(const std::bad_alloc &) {
            gizmo_fatal_hard_exit_reviewed(90009004, "persistent halo hit: request vector allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }

        const int run_ok = gx_plan_run_impl(plan, g_corridor_bufs, import_rec, 0, 0, 0, kS2TagBase);
        gpu_s2_propagate_outside_extent_after_fence();
        if(!run_ok && gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(90009001, "persistent halo hit: compact payload refresh failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        if(defer_forward_stop_poll) {
            if(gizmo_controlled_stop_local_reason() != NULL) {
                ghost_exchange_cleanup();
            }
            g_ghost_forward_stop_poll_deferred = true;
        } else {
            gizmo_exit_bad_stop_if_requested("ghost_exchange:s2_hit");
        }
        hits++;
        const double dt = MPI_Wtime() - t0;
        hit_s += dt;
        g_gx_corridor_diag.payload_mpi += dt;
        g_gx_corridor_diag.forward_s += dt;
        g_gx_corridor_diag.caller_calls[0]++;
        g_gx_corridor_diag.caller_s[0] += dt;
        g_gx_corridor_diag.caller_bytes[0] += (long long)num_ghosts * (long long)import_rec->bytes;
        if(ThisTask == 0 && (hits == 1 || (hits % 250 == 0))) {
            printf("..gi_corridor_s2 (rank0 cum): builds=%lld hits=%lld bypasses=%lld skin_viols=%lld cap_rej=%lld b_halo=%d n_gh=%d hit_s=%.3f build_s=%.3f | meta_inv[id=%lld elig=%lld nloc=%lld ngas=%lld lay=%lld oth=%lld]\n",
                   builds, hits, bypasses, skin_viols, cap_rejects, b_halo, num_ghosts, hit_s, build_s,
                   inv_id_epoch, inv_gas_elig, inv_nlocal, inv_ngas, inv_layout, inv_other);
        }
    }
};
static GhostS2Halo g_s2_halo;
} // namespace
#endif /* GIZMO_S2_HALO_ELIGIBLE */

static int ghost_s2_preflight_vote_state(double safety_factor, int local_eligible_gas,
                                         const int *device_gas_ids, bool live_pool,
                                         bool backing_ready, int *certified_send_out)
{
    if(certified_send_out) {*certified_send_out = 0;}
#if !GIZMO_S2_HALO_ELIGIBLE
    (void)safety_factor; (void)local_eligible_gas; (void)device_gas_ids; (void)live_pool; (void)backing_ready;
    return 1; /* keep stock path cleanly */
#else
    auto &h = g_s2_halo;
    if(!h.valid) {return 2;}
    if(live_pool || !backing_ready || gizmo_controlled_stop_local_reason() != NULL
       || h.id_epoch != g_supply_identity_epoch
       || h.gas_elig_epoch != g_gas_eligibility_epoch
       || h.num_local != NumPart || h.num_gas_live != N_gas
       || h.layout_gen != particle_arena::layout_stamp().generation
       || h.base_safety != safety_factor
       || !ghost_particle_slots_fit((long long)NumPart + h.num_ghosts)
       || !gizmo_mpi_gpu_direct_enabled() || gizmo_gpu_is_host_backend()) {
        if(h.id_epoch != g_supply_identity_epoch) {h.inv_id_epoch++;}
        else if(h.gas_elig_epoch != g_gas_eligibility_epoch) {h.inv_gas_elig++;}
        else if(h.num_local != NumPart) {h.inv_nlocal++;}
        else if(h.num_gas_live != N_gas) {h.inv_ngas++;}
        else if(h.layout_gen != particle_arena::layout_stamp().generation) {h.inv_layout++;}
        else {h.inv_other++;}
        h.invalidate_local("metadata_mismatch");
        return 2;
    }
    const bool hibin_bypass = (All.HighestActiveTimeBin > h.b_halo);
    int violated = 1, all_contained = 0, drift_ok = 0;
    if(!gpu_s2_check_active_and_certify_send(device_gas_ids, local_eligible_gas, All.Ti_Current,
                                             &violated, &all_contained,
                                             hibin_bypass ? nullptr : &drift_ok)) {
        h.invalidate_local("check_failed");
        return 2;
    }
    if(violated) {
        h.skin_viols++;
        h.invalidate_local("skin_violated");
        return 2;
    }
    if(hibin_bypass || !all_contained) {
        /* Valid bypass-without-destroy (e.g. hibin > B_halo). */
        return 1;
    }
    if(drift_ok) {
        if(certified_send_out) {*certified_send_out = 1;}
        return 0;
    }
    h.invalidate_local("send_drift_refused");
    return 2;
#endif
}

static void ghost_s2_materialize_hit(const ghost_compact_record *import_rec, bool defer_forward_stop_poll)
{
#if GIZMO_S2_HALO_ELIGIBLE
    g_s2_halo.materialize_hit(import_rec, defer_forward_stop_poll);
#else
    (void)import_rec; (void)defer_forward_stop_poll;
#endif
}

static bool ghost_s2_try_build_and_import(double safety_factor, const ghost_compact_record *import_rec,
                                          bool backing_ready, bool defer_forward_stop_poll)
{
#if !GIZMO_S2_HALO_ELIGIBLE
    (void)safety_factor; (void)import_rec; (void)backing_ready; (void)defer_forward_stop_poll;
    return false;
#else
    auto &h = g_s2_halo;
    if(!import_rec || !import_rec->native_hydro
       || All.TotN_gas <= 0 || All.HighestActiveTimeBin >= All.HighestOccupiedTimeBin) {
        return false;
    }

    /* Fold local anti-churn / disabled + readiness state into one MPI_MAX over per-rank
     * cumulative TimeBinCountGas so all ranks uniformly pick the largest b_target whose
     * max-rank query count fits the halo budget on Build #1 (zero extra collective). */
    constexpr long long kMaxRankBuildQueryCap = 1024;
    long long loc_max[TIMEBINS + 2], glob_max[TIMEBINS + 2];
    long long run_q = 0;
    for(int b = 0; b < TIMEBINS; ++b) {
        run_q += (long long)TimeBinCountGas[b];
        loc_max[b] = run_q;
    }
    loc_max[TIMEBINS] = (h.disabled_until_domain || (h.builds >= 8 && (h.hits * 2 < h.builds * 3))) ? 1LL : 0LL;
    loc_max[TIMEBINS + 1] = (!backing_ready || !gizmo_mpi_gpu_direct_enabled()
                             || gizmo_gpu_is_host_backend()
                             || gizmo_controlled_stop_local_reason() != NULL) ? 1LL : 0LL;
    MPI_Allreduce(loc_max, glob_max, TIMEBINS + 2, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    if(glob_max[TIMEBINS] > 0) {
        if(!h.disabled_until_domain) {
            int dev_fenced = 0;
            h.release_all(dev_fenced);
            h.disabled_until_domain = 1;
        }
        return false;
    }
    if(glob_max[TIMEBINS + 1] > 0) {return false;}
    int b_target = -1;
    const int b_max_cand = std::min(h.b_halo_cap, All.HighestOccupiedTimeBin - 1);
    for(int b = 0; b <= b_max_cand; ++b) {
        if(glob_max[b] <= kMaxRankBuildQueryCap) {b_target = b;}
        else {break;}
    }
    if(b_target < All.HighestActiveTimeBin) {return false;}

    const double build_t0 = MPI_Wtime();
    if(++h.halo_gen == 0u) {h.halo_gen = 1u;}
    const double safety_inflated = (1.0 + GhostS2Halo::kAlpha) * safety_factor;
    const gx_query_t *d_build_q = nullptr;
    int n_build_q = 0;
    const int snap_ok = gpu_s2_snapshot_and_build_queries(
        N_gas, All.Ti_Current, b_target, h.halo_gen,
        safety_factor, safety_inflated, GhostS2Halo::kAlpha,
        GhostS2Halo::kMaxRankQueryCap, &d_build_q, &n_build_q);
    long long red_in[2] = {snap_ok ? 0LL : 1LL, snap_ok ? (long long)n_build_q : 0LL};
    long long red_out[2] = {0, 0};
    MPI_Allreduce(red_in, red_out, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if(red_out[0] != 0 || red_out[1] <= 0) {
        gpu_s2_cert_invalidate();
        return false;
    }

    /* ONE inflated discovery serves BOTH as step T0's live ghosts AND builds g_s2_halo.
     * Both query radius (d_build_q->h) and supplier radius (sp_inf.safety_factor) are
     * inflated by (1 + alpha) * safety_factor exactly once. */
    const auto sp_inf = gx_compact_hydro_spec(safety_inflated);
    GxPreparedCompactQueries s2_prep;
    s2_prep.device_queries = d_build_q;
    s2_prep.count = n_build_q;
    s2_prep.global_count = red_out[1];
    s2_prep.build_seconds = MPI_Wtime() - build_t0;
    ghost_exchange_impl(&sp_inf, import_rec, false, &s2_prep, defer_forward_stop_poll);

    const bool captured = h.capture_from_live_pool(import_rec->bytes, b_target, h.halo_gen, safety_factor);
    int cap_all = 0;
    const int cap_loc = captured ? 1 : 0;
    MPI_Allreduce(&cap_loc, &cap_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(cap_all) {
        h.builds++;
    } else {
        h.invalidate_local("capture_declined");
    }
    h.build_s += MPI_Wtime() - build_t0;
    return true; /* live ghosts for step T0 are already installed regardless of capture! */
#endif
}

static void ghost_s2_note_bypass(void)
{
#if GIZMO_S2_HALO_ELIGIBLE
    g_s2_halo.bypasses++;
#endif
}

static void ghost_s2_release_all_internal(int &dev_fenced)
{
#if GIZMO_S2_HALO_ELIGIBLE
    g_s2_halo.release_all(dev_fenced);
#else
    (void)dev_fenced;
#endif
}

void ghost_s2_invalidate(const char *reason)
{
#if GIZMO_S2_HALO_ELIGIBLE
    g_s2_halo.invalidate_local(reason);
#else
    (void)reason;
#endif
}

void ghost_s2_advance_time(integertime ti_now)
{
#if GIZMO_S2_HALO_ELIGIBLE
    if(g_s2_halo.valid) {gpu_s2_cert_advance_time(ti_now);}
#else
    (void)ti_now;
#endif
}

void ghost_s2_note_kicked_device(const int *ids_dev, int count)
{
#if GIZMO_S2_HALO_ELIGIBLE
    if(g_s2_halo.valid && !gpu_s2_cert_note_kicked_device(ids_dev, count)) {
        g_s2_halo.valid = 0;
    }
#else
    (void)ids_dev; (void)count;
#endif
}

void ghost_s2_note_kicked_host(const int *ids_host, int count)
{
#if GIZMO_S2_HALO_ELIGIBLE
    if(!g_s2_halo.valid || !ids_host || count <= 0) {return;}
    if(!gpu_s2_cert_note_kicked_host(ids_host, count)) {
        g_s2_halo.valid = 0;
    }
#else
    (void)ids_host; (void)count;
#endif
}

void ghost_s2_note_gas_vel_mutated_host(const int *ids_host, int count)
{
#if GIZMO_S2_HALO_ELIGIBLE
    if(!g_s2_halo.valid || !ids_host || count <= 0) {return;}
    if(!gpu_s2_cert_note_gas_vel_mutated_host(ids_host, count)) {
        g_s2_halo.valid = 0;
    }
#else
    (void)ids_host; (void)count;
#endif
}

int ghost_refresh_stride_plan_run(const struct ghost_compact_record *rec, int max_class)
{
    if(!g_stride_plan.valid) {return 0;}
    const int c_idx = (max_class < 0) ? 0 : ((max_class >= g_stride_plan.n_classes) ? (g_stride_plan.n_classes - 1) : max_class);
    const double t0 = my_second();
    const int result = gx_plan_run_impl(g_stride_plan, g_stride_bufs, rec, 0, c_idx, c_idx, 27400);
    g_tsub_diag_sync_s += timediff(t0, my_second());
    return result;
}

int ghost_corridor_plan_is_valid(void)
{
    /* Strictly symmetric across all ranks: valid, epoch, and built_ti are set only after
     * ghost_corridor_plan_build()'s collective vote succeeds and cleared only collectively. */
    return (g_corridor_plan.valid
            && g_corridor_plan.epoch == g_ghost_provenance_epoch
            && g_corridor_plan.layout.generation == particle_arena::layout_stamp().generation
            && g_corridor_plan.built_ti == All.Ti_Current) ? 1 : 0;
}

template<class T> using GxPlanPinned = Kokkos::View<T *, GIZMO_KOKKOS_PINNED_HOST_SPACE>;

struct GxCorridorMapScratch {
    GxPlanDevice<int> upload;
    GxPlanDevice<unsigned char> classes;
    GxPlanDevice<long long> prefix;
    GxPlanDevice<int> d_offsets;
    GxPlanPinned<int> h_offsets;
    GxPlanPinned<int> h_upload;
    std::vector<int> host_tmp;

    void reset() {
        upload = {};
        classes = {};
        prefix = {};
        d_offsets = {};
        h_offsets = {};
        h_upload = {};
        std::vector<int>().swap(host_tmp);
    }
    size_t device_bytes() const {
        return upload.extent(0) * sizeof(int)
             + classes.extent(0) * sizeof(unsigned char)
             + prefix.extent(0) * sizeof(long long)
             + d_offsets.extent(0) * sizeof(int);
    }
};

static GxCorridorMapScratch g_corridor_map_scratch[2];
static bool g_corridor_map_scratch_busy = false;
static constexpr size_t GX_CORRIDOR_MAP_SCRATCH_RETAIN_BYTES = (size_t)16 << 20;

struct GxCorridorPreparedMaps {
    bool active = false;
    bool small_fused = false;
    unsigned long long epoch = 0;
    integertime ti = -1;
    particle_arena::LayoutStamp layout{};
    int n_send = 0;
    int n_recv = 0;
    int n_peers = 0;
    int stride = 0;
    int flag_at = 0;
    bool side_active[2] = {false, false};
    void *ready_event = nullptr;
};
static GxCorridorPreparedMaps g_corridor_prepared{};

static bool gx_corridor_prepared_destroy_event(int &dev_fenced)
{
    if(g_corridor_prepared.ready_event) {
        gx_stride_fence_device_safe(dev_fenced);
        gizmo_gpu_stream_event_destroy(g_corridor_prepared.ready_event);
        g_corridor_prepared.ready_event = nullptr;
        return true;
    }
    return false;
}

void ghost_corridor_plan_drain_prepared(void)
{
    if(!g_corridor_prepared.active) {return;}
    bool drained = false;
    if(g_corridor_prepared.ready_event) {
        const int q = gizmo_gpu_stream_event_query(g_corridor_prepared.ready_event);
        if(q == 1) {
            drained = true;
        } else if(q == 0) {
            drained = (gizmo_gpu_stream_event_sync(g_corridor_prepared.ready_event) == 0);
        } else {
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009001, "ghost_corridor_plan_drain_prepared: event query failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        }
    }
    if(!drained) {
        int fenced = 0;
        (void)gx_stride_fence_device_safe(fenced);
    }
    g_corridor_prepared.active = false;
    g_corridor_prepared.small_fused = false;
    g_corridor_prepared.side_active[0] = false;
    g_corridor_prepared.side_active[1] = false;
    g_corridor_map_scratch_busy = false;
}

static int gx_corridor_map_scratch_trim(bool force)
{
    if(g_corridor_map_scratch_busy) {return 0;}
    int trimmed = 0;
    int fenced = 0;
    for(auto &s : g_corridor_map_scratch) {
        if(s.device_bytes() > 0 || s.h_offsets.extent(0) > 0 || s.h_upload.extent(0) > 0) {
            if(force || s.device_bytes() > GX_CORRIDOR_MAP_SCRATCH_RETAIN_BYTES) {
                gx_stride_fence_device_safe(fenced);
                s.reset();
                trimmed = 1;
            }
        }
    }
    return trimmed;
}

struct GxCorridorSideWork {
    bool active = false;
    bool sending = false;
    int n = 0;
    int first = 0;
    int n_peers = 0;
    int stride = 0;
    int flag_at = 0;
    const int *raw = nullptr;
    size_t max_bytes = 0;
};
static GxCorridorSideWork g_corridor_prepared_send_work{};
static GxCorridorSideWork g_corridor_prepared_recv_work{};

static bool gx_corridor_classify_device_side(GhostStridePlan &plan, GxCorridorMapScratch &scratch,
                                             bool sending, size_t max_bytes,
                                             const GxPlanExec &exec, const particle_data *particles,
                                             uint64_t active_bins, GxCorridorSideWork &work)
{
    work = {};
    work.sending = sending;
    work.max_bytes = max_bytes;
    const int n = sending ? ghost_send_home_count : NumGhostParticles;
    const int first = NumPart_before_ghost;
    const int n_peers = (int)plan.peers.size();
    const int *peer_disp = sending ? ghost_wb_send_disp : ghost_wb_recv_disp;
    const int *peer_count = sending ? ghost_wb_send_count : ghost_wb_recv_count;
    auto &offsets = sending ? plan.send_peer_off : plan.recv_peer_off;
    constexpr int n_ranges = GHOST_CORRIDOR_INACTIVE_GAS - GHOST_CORRIDOR_ACTIVE_GAS + 1;
    if(n < 0) {return false;}
    const int *resident_slots = sending ? g_ghost_send_home_dev : nullptr;
    const bool upload_slots = sending && !resident_slots;
    const size_t host_n = (size_t)n_peers + 2 + (upload_slots ? (size_t)n : 0);
    std::vector<int> &host = scratch.host_tmp;
    host.resize(host_n);
    long long pos = 0;
    for(int k = 0; k < n_peers; ++k) {
        const int peer = plan.peers[k].peer;
        if(peer_count[peer] < 0 || (peer_count[peer] && peer_disp[peer] != pos)) {return false;}
        host[k] = (int)pos;
        pos += peer_count[peer];
        if(pos > n) {return false;}
    }
    if(pos != n) {return false;}
    host[n_peers] = n;
    host[n_peers + 1] = 0;
    for(int range = GHOST_CORRIDOR_ACTIVE_GAS; range <= GHOST_CORRIDOR_INACTIVE_GAS; ++range) {
        offsets[range].assign(n_peers + 1, 0);
    }
    /* No slot on this side: every range is empty and there is nothing to classify or compact. */
    if(n == 0) {return true;}
    if(upload_slots) {memcpy(host.data() + n_peers + 2, ghost_send_home_idx, (size_t)n * sizeof(int));}
    const int stride = n_peers + 1, flag_at = n_ranges * stride;
    const size_t off_n = (size_t)flag_at + 1;
    const size_t need_upload = host_n;
    const size_t need_prefix = (size_t)n + 1;
    const bool grow_dev = scratch.upload.extent(0) < need_upload
                       || scratch.classes.extent(0) < (size_t)n
                       || scratch.prefix.extent(0) < need_prefix
                       || scratch.d_offsets.extent(0) < off_n;
    if(grow_dev) {
        exec.fence("corridor_scratch_grow");
        const size_t add_bytes =
            (scratch.upload.extent(0) < need_upload ? need_upload * sizeof(int) : 0) +
            (scratch.classes.extent(0) < (size_t)n ? (size_t)n * sizeof(unsigned char) : 0) +
            (scratch.prefix.extent(0) < need_prefix ? need_prefix * sizeof(long long) : 0) +
            (scratch.d_offsets.extent(0) < off_n ? off_n * sizeof(int) : 0);
        if(!gizmo_device_has_room(add_bytes, 0.5)) {return false;}
        if(scratch.upload.extent(0) < need_upload) {
            const size_t cap = std::max(need_upload, need_upload + (need_upload >> 2));
            scratch.upload = GxPlanDevice<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "corridor_wire_upload"), cap);
        }
        if(scratch.classes.extent(0) < (size_t)n) {
            const size_t cap = std::max((size_t)n, (size_t)n + ((size_t)n >> 2));
            scratch.classes = GxPlanDevice<unsigned char>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "corridor_slot_classes"), cap);
        }
        if(scratch.prefix.extent(0) < need_prefix) {
            const size_t cap = std::max(need_prefix, need_prefix + (need_prefix >> 2));
            scratch.prefix = GxPlanDevice<long long>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "corridor_slot_prefix"), cap);
        }
        if(scratch.d_offsets.extent(0) < off_n) {
            scratch.d_offsets = GxPlanDevice<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "corridor_peer_offsets"), off_n);
        }
    }
    if(scratch.h_offsets.extent(0) < off_n) {
        scratch.h_offsets = GxPlanPinned<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "corridor_peer_offsets_pin"), off_n);
    }
    const size_t upload_bytes = host_n * sizeof(int);
    auto d_ints_sub = Kokkos::subview(scratch.upload, std::make_pair(size_t(0), host_n));
    if(upload_bytes <= ((size_t)1 << 20)) {
        if(scratch.h_upload.extent(0) < host_n) {
            const size_t cap = std::max(host_n, host_n + (host_n >> 2));
            scratch.h_upload = GxPlanPinned<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "corridor_wire_upload_pin"), cap);
        }
        memcpy(scratch.h_upload.data(), host.data(), upload_bytes);
        Kokkos::deep_copy(exec, d_ints_sub, Kokkos::subview(scratch.h_upload, std::make_pair(size_t(0), host_n)));
    } else if(!gizmo_gpu_copy_to_device_staged(scratch.upload.data(), host.data(), upload_bytes)) {
        return false;
    }
    const int *boundary = scratch.upload.data();
    int *bad_flag = scratch.upload.data() + n_peers + 1;
    const int *raw = resident_slots ? resident_slots : scratch.upload.data() + n_peers + 2;
    auto *classes = scratch.classes.data();
    auto *prefix = scratch.prefix.data();
    Kokkos::parallel_scan("corridor_wire_classify_prefix", Kokkos::RangePolicy<>(exec, 0, n),
        KOKKOS_LAMBDA(int k, long long &sum, bool final) {
            if(final) {prefix[k] = sum;}
            const int i = sending ? raw[k] : first + k;
            int cls = 3;
            if(i >= 0 && !(sending && i >= first)) {
                if(particles[i].Type != 0) {cls = 2;}
                else {
                    const int bin = particles[i].TimeBin;
                    if(bin >= 0 && bin < TIMEBINS) {cls = (active_bins & (uint64_t{1} << bin)) ? 0 : 1;}
                }
            }
            if(final) {
                classes[k] = (unsigned char)cls;
                if(cls == 3) {Kokkos::atomic_or(bad_flag, 1);}
            }
            sum += (cls == 0) ? 1LL : (cls == 1) ? (1LL << 32) : 0LL;
            if(final && k == n - 1) {prefix[n] = sum;}
        });
    int *d_off = scratch.d_offsets.data();
    Kokkos::parallel_for("corridor_wire_peer_offsets", Kokkos::RangePolicy<>(exec, 0, stride),
        KOKKOS_LAMBDA(int p) {
            const int b = boundary[p];
            const long long v = prefix[b];
            const int c0 = (int)(v & 0xffffffffLL), c1 = (int)(v >> 32);
            d_off[0 * stride + p] = c0;
            d_off[1 * stride + p] = c0 + c1;
            d_off[2 * stride + p] = b;
            d_off[3 * stride + p] = c1;
            if(p == 0) {d_off[flag_at] = *bad_flag;}
        });
    Kokkos::deep_copy(exec,
                      Kokkos::subview(scratch.h_offsets, std::make_pair(size_t(0), off_n)),
                      Kokkos::subview(scratch.d_offsets, std::make_pair(size_t(0), off_n)));
    work.active = true;
    work.n = n;
    work.first = first;
    work.n_peers = n_peers;
    work.stride = stride;
    work.flag_at = flag_at;
    work.raw = raw;
    return true;
}

static bool gx_corridor_compact_device_side(GhostStridePlan &plan, GxCorridorMapScratch &scratch,
                                            const GxCorridorSideWork &work, const GxPlanExec &exec)
{
    if(!work.active) {return true;}
    const int *h_off = scratch.h_offsets.data();
    if(h_off[work.flag_at]) {return false;}
    auto &offsets = work.sending ? plan.send_peer_off : plan.recv_peer_off;
    auto &slots = work.sending ? plan.d_send_flat : plan.d_recv_flat;
    auto &caps = work.sending ? plan.d_send_flat_cap : plan.d_recv_flat_cap;
    constexpr int n_ranges = GHOST_CORRIDOR_INACTIVE_GAS - GHOST_CORRIDOR_ACTIVE_GAS + 1;
    int *dest[n_ranges];
    for(int range = GHOST_CORRIDOR_ACTIVE_GAS; range <= GHOST_CORRIDOR_INACTIVE_GAS; ++range) {
        const int *src = h_off + (size_t)range * work.stride;
        std::copy(src, src + work.stride, offsets[range].begin());
        for(int p = 0; p < work.n_peers; ++p) {
            if((size_t)(offsets[range][p + 1] - offsets[range][p]) > INT_MAX / work.max_bytes) {return false;}
        }
        const int count = offsets[range][work.n_peers];
        if(caps[range] < (size_t)count) {
            const size_t bytes = (size_t)count * sizeof(int);
            if(!gizmo_device_has_room(bytes, 0.5)) {return false;}
            auto *fresh = (int *)gizmo_gpu_alloc_device(bytes, "corridor_compact_slot_map");
            if(!fresh) {return false;}
            if(slots[range]) {gizmo_gpu_free_device_unfenced(slots[range]);}
            slots[range] = fresh;
            caps[range] = count;
        }
        dest[range] = slots[range];
    }
    int *active = dest[GHOST_CORRIDOR_ACTIVE_GAS], *gas = dest[GHOST_CORRIDOR_ALL_GAS];
    int *all = dest[GHOST_CORRIDOR_ALL_GHOSTS], *inactive = dest[GHOST_CORRIDOR_INACTIVE_GAS];
    const auto *classes = scratch.classes.data();
    const auto *prefix = scratch.prefix.data();
    const bool sending = work.sending;
    const int first = work.first;
    const int *raw = work.raw;
    Kokkos::parallel_for("corridor_compact_wire_slots", Kokkos::RangePolicy<>(exec, 0, work.n),
        KOKKOS_LAMBDA(int k) {
            const int cls = classes[k];
            const long long v = prefix[k];
            const int c0 = (int)(v & 0xffffffffLL), c1 = (int)(v >> 32);
            const int slot = sending ? raw[k] : first + k;
            if(cls == 0) {active[c0] = slot;}
            if(cls <= 1) {gas[c0 + c1] = slot;}
            all[k] = slot;
            if(cls == 1) {inactive[c1] = slot;}
        });
    return !gizmo_gpu_check_last_error("corridor_device_maps", work.n, 0);
}

struct GxCorridorSmallSideDesc {
    static constexpr int kRanges = GHOST_CORRIDOR_INACTIVE_GAS - GHOST_CORRIDOR_ACTIVE_GAS + 1;
    bool active = false;
    bool sending = false;
    int n = 0;
    int first = 0;
    int n_peers = 0;
    int stride = 0;
    int flag_at = 0;
    const int *boundary = nullptr;
    const int *raw = nullptr;
    int *h_off = nullptr;
    int *dest[kRanges] = {};
};

static int gx_corridor_enqueue_small_fused(GhostStridePlan &plan,
                                           const GxPlanExec &exec, const particle_data *particles,
                                           uint64_t active_bins,
                                           GxCorridorSmallSideDesc sides[2],
                                           int &n_send_out, int &n_recv_out,
                                           int &n_peers_out, int &stride_out, int &flag_at_out)
{
#if !defined(KOKKOS_ENABLE_HIP) && !defined(KOKKOS_ENABLE_CUDA)
    (void)plan; (void)exec; (void)particles; (void)active_bins; (void)sides;
    (void)n_send_out; (void)n_recv_out; (void)n_peers_out; (void)stride_out; (void)flag_at_out;
    return -1;
#else
    if(gizmo_gpu_is_host_backend()
       || !Kokkos::SpaceAccessibility<GxPlanExec, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible) {
        return -1;
    }
    constexpr int kSmallMax = 2048;
    const int n_send = ghost_send_home_count, n_recv = NumGhostParticles;
    if(n_send < 0 || n_recv < 0) {return 0;}
    if((n_send == 0 && n_recv == 0) || n_send > kSmallMax || n_recv > kSmallMax) {return -1;}
    const int n_peers = (int)plan.peers.size();
    const int first = NumPart_before_ghost;
    constexpr int n_ranges = GxCorridorSmallSideDesc::kRanges;
    const int stride = n_peers + 1;
    const int flag_at = n_ranges * stride;
    const size_t off_n = (size_t)flag_at + 1;
    n_send_out = n_send; n_recv_out = n_recv;
    n_peers_out = n_peers; stride_out = stride; flag_at_out = flag_at;
    sides[0] = {}; sides[1] = {};
    bool grew_flat_fenced = false;

    for(int s = 0; s < 2; ++s) {
        const bool sending = (s == 0);
        const int n = sending ? n_send : n_recv;
        const int *peer_disp = sending ? ghost_wb_send_disp : ghost_wb_recv_disp;
        const int *peer_count = sending ? ghost_wb_send_count : ghost_wb_recv_count;
        auto &offsets = sending ? plan.send_peer_off : plan.recv_peer_off;
        auto &slots = sending ? plan.d_send_flat : plan.d_recv_flat;
        auto &caps = sending ? plan.d_send_flat_cap : plan.d_recv_flat_cap;
        auto &scratch = g_corridor_map_scratch[s];

        long long pos = 0;
        std::vector<int> &host = scratch.host_tmp;
        const int *resident_slots = sending ? g_ghost_send_home_dev : nullptr;
        const bool upload_slots = sending && !resident_slots;
        const size_t host_n = (size_t)n_peers + 1 + (upload_slots ? (size_t)n : 0);
        host.resize(host_n);
        for(int k = 0; k < n_peers; ++k) {
            const int peer = plan.peers[k].peer;
            if(peer_count[peer] < 0 || (peer_count[peer] && peer_disp[peer] != pos)) {return 0;}
            host[k] = (int)pos;
            pos += peer_count[peer];
            if(pos > n) {return 0;}
        }
        if(pos != n) {return 0;}
        host[n_peers] = n;
        for(int range = GHOST_CORRIDOR_ACTIVE_GAS; range <= GHOST_CORRIDOR_INACTIVE_GAS; ++range) {
            offsets[range].assign(n_peers + 1, 0);
        }
        if(n == 0) {continue;}
        if(upload_slots) {memcpy(host.data() + n_peers + 1, ghost_send_home_idx, (size_t)n * sizeof(int));}

        size_t add_bytes = 0;
        for(int range = 0; range < n_ranges; ++range) {
            if(caps[range] < (size_t)n) {add_bytes += (size_t)n * sizeof(int);}
        }
        if(add_bytes && !gizmo_device_has_room(add_bytes, 0.5)) {return -1;}
        for(int range = 0; range < n_ranges; ++range) {
            if(caps[range] < (size_t)n) {
                auto *fresh = (int *)gizmo_gpu_alloc_device((size_t)n * sizeof(int), "corridor_compact_slot_map");
                if(!fresh) {return -1;}
                if(slots[range]) {
                    if(!grew_flat_fenced) {exec.fence("corridor_small_flat_grow"); grew_flat_fenced = true;}
                    gizmo_gpu_free_device_unfenced(slots[range]);
                }
                slots[range] = fresh;
                caps[range] = (size_t)n;
            }
            sides[s].dest[range] = slots[range];
        }
        if(scratch.h_upload.extent(0) < host_n) {
            const size_t cap = std::max(host_n, host_n + (host_n >> 2));
            scratch.h_upload = GxPlanPinned<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "corridor_wire_upload_pin"), cap);
        }
        if(scratch.h_offsets.extent(0) < off_n) {
            scratch.h_offsets = GxPlanPinned<int>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "corridor_peer_offsets_pin"), off_n);
        }
        memcpy(scratch.h_upload.data(), host.data(), host_n * sizeof(int));

        sides[s].active = true;
        sides[s].sending = sending;
        sides[s].n = n;
        sides[s].first = first;
        sides[s].n_peers = n_peers;
        sides[s].stride = stride;
        sides[s].flag_at = flag_at;
        sides[s].boundary = scratch.h_upload.data();
        sides[s].raw = resident_slots ? resident_slots : (scratch.h_upload.data() + n_peers + 1);
        sides[s].h_off = scratch.h_offsets.data();
    }

    using ScratchInt = Kokkos::View<int *, GxPlanExec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const size_t shmem_bytes = ScratchInt::shmem_size(256) * 2 + ScratchInt::shmem_size(1);
    try {
        const auto policy = Kokkos::TeamPolicy<GxPlanExec>(exec, 2, 256)
                                .set_scratch_size(0, Kokkos::PerTeam(shmem_bytes));
        const GxCorridorSmallSideDesc s0 = sides[0], s1 = sides[1];
        Kokkos::parallel_for("corridor_admit_small_fused", policy,
            KOKKOS_LAMBDA(const Kokkos::TeamPolicy<GxPlanExec>::member_type &team) {
                const GxCorridorSmallSideDesc sd = (team.league_rank() == 0) ? s0 : s1;
                if(!sd.active) {return;}
                ScratchInt s_p0(team.team_scratch(0), 256);
                ScratchInt s_p1(team.team_scratch(0), 256);
                ScratchInt s_bad(team.team_scratch(0), 1);
                const int tid = team.team_rank();
                if(tid == 0) {s_bad(0) = 0;}
                team.team_barrier();

                int base_c0 = 0, base_c1 = 0;
                for(int tile_lo = 0; tile_lo < sd.n; tile_lo += 256) {
                    const int tile_hi = (tile_lo + 256 < sd.n) ? (tile_lo + 256) : sd.n;
                    const int tile_n = tile_hi - tile_lo;
                    int cls = 3, slot = -1;
                    if(tid < tile_n) {
                        const int k = tile_lo + tid;
                        slot = sd.sending ? sd.raw[k] : (sd.first + k);
                        if(slot >= 0 && !(sd.sending && slot >= sd.first)) {
                            if(particles[slot].Type != 0) {cls = 2;}
                            else {
                                const int bin = particles[slot].TimeBin;
                                if(bin >= 0 && bin < TIMEBINS) {cls = (active_bins & (uint64_t{1} << bin)) ? 0 : 1;}
                            }
                        }
                        if(cls == 3) {Kokkos::atomic_or(&s_bad(0), 1);}
                    }
                    s_p0(tid) = (tid < tile_n && cls == 0) ? 1 : 0;
                    s_p1(tid) = (tid < tile_n && cls == 1) ? 1 : 0;
                    team.team_barrier();

                    for(int step = 1; step < 256; step <<= 1) {
                        const int idx = ((tid + 1) * (step << 1)) - 1;
                        if(idx < 256) {
                            s_p0(idx) += s_p0(idx - step);
                            s_p1(idx) += s_p1(idx - step);
                        }
                        team.team_barrier();
                    }
                    const int tile_tot0 = s_p0(255), tile_tot1 = s_p1(255);
                    team.team_barrier();
                    if(tid == 255) {s_p0(255) = 0; s_p1(255) = 0;}
                    team.team_barrier();
                    for(int step = 128; step >= 1; step >>= 1) {
                        const int idx = ((tid + 1) * (step << 1)) - 1;
                        if(idx < 256) {
                            const int t0 = s_p0(idx - step); s_p0(idx - step) = s_p0(idx); s_p0(idx) += t0;
                            const int t1 = s_p1(idx - step); s_p1(idx - step) = s_p1(idx); s_p1(idx) += t1;
                        }
                        team.team_barrier();
                    }

                    for(int p = tid; p <= sd.n_peers; p += 256) {
                        const int b = sd.boundary[p];
                        if(b >= tile_lo && b < tile_hi) {
                            const int l0 = base_c0 + s_p0(b - tile_lo);
                            const int l1 = base_c1 + s_p1(b - tile_lo);
                            sd.h_off[0 * sd.stride + p] = l0;
                            sd.h_off[1 * sd.stride + p] = l0 + l1;
                            sd.h_off[2 * sd.stride + p] = b;
                            sd.h_off[3 * sd.stride + p] = l1;
                        }
                    }
                    if(tid < tile_n) {
                        const int k = tile_lo + tid;
                        const int l0 = base_c0 + s_p0(tid);
                        const int l1 = base_c1 + s_p1(tid);
                        if(cls == 0) {sd.dest[0][l0] = slot;}
                        if(cls <= 1) {sd.dest[1][l0 + l1] = slot;}
                        sd.dest[2][k] = slot;
                        if(cls == 1) {sd.dest[3][l1] = slot;}
                    }
                    base_c0 += tile_tot0;
                    base_c1 += tile_tot1;
                    team.team_barrier();
                }
                for(int p = tid; p <= sd.n_peers; p += 256) {
                    if(sd.boundary[p] == sd.n) {
                        sd.h_off[0 * sd.stride + p] = base_c0;
                        sd.h_off[1 * sd.stride + p] = base_c0 + base_c1;
                        sd.h_off[2 * sd.stride + p] = sd.n;
                        sd.h_off[3 * sd.stride + p] = base_c1;
                    }
                }
                if(tid == 0) {sd.h_off[sd.flag_at] = s_bad(0);}
            });
    } catch(...) {
        int fenced = 0;
        if(!gx_stride_fence_device_safe(fenced)) {return 0;}
        return -1;
    }
    return 1;
#endif
}

static bool gx_corridor_finish_small_fused_offsets(GhostStridePlan &plan, size_t max_bytes,
                                                   const bool side_active[2],
                                                   int n_send, int n_recv, int n_peers,
                                                   int stride, int flag_at)
{
    if(gizmo_gpu_check_last_error("corridor_admit_small_fused", n_send + n_recv, 0)) {return false;}
    for(int s = 0; s < 2; ++s) {
        if(!side_active[s]) {continue;}
        const int *h_off = g_corridor_map_scratch[s].h_offsets.data();
        if(h_off[flag_at]) {return false;}
        auto &offsets = (s == 0) ? plan.send_peer_off : plan.recv_peer_off;
        for(int range = GHOST_CORRIDOR_ACTIVE_GAS; range <= GHOST_CORRIDOR_INACTIVE_GAS; ++range) {
            const int *src = h_off + (size_t)range * stride;
            std::copy(src, src + stride, offsets[range].begin());
            for(int p = 0; p < n_peers; ++p) {
                if((size_t)(offsets[range][p + 1] - offsets[range][p]) > INT_MAX / max_bytes) {return false;}
            }
        }
    }
    return true;
}

static int gx_corridor_try_admit_small_fused(GhostStridePlan &plan, size_t max_bytes,
                                             const GxPlanExec &exec, const particle_data *particles,
                                             uint64_t active_bins)
{
    GxCorridorSmallSideDesc sides[2]{};
    int n_send = 0, n_recv = 0, n_peers = 0, stride = 0, flag_at = 0;
    const int enq_rc = gx_corridor_enqueue_small_fused(plan, exec, particles, active_bins,
                                                       sides, n_send, n_recv, n_peers, stride, flag_at);
    if(enq_rc <= 0) {return enq_rc;}
    try {
        OTH_CONTROL_SITE(CorridorPlanFence);
        exec.fence("corridor wire offsets ready");
    } catch(...) {
        int fenced = 0;
        if(!gx_stride_fence_device_safe(fenced)) {return 0;}
        return -1;
    }
    const bool side_active[2] = {sides[0].active, sides[1].active};
    return gx_corridor_finish_small_fused_offsets(plan, max_bytes, side_active, n_send, n_recv, n_peers, stride, flag_at) ? 1 : 0;
}

void ghost_corridor_plan_prepare_async(void)
{
    if(NTask <= 1 || !gizmo_mpi_gpu_direct_enabled() || gizmo_gpu_is_host_backend()) {return;}
    if(gizmo_controlled_stop_local_reason() != NULL || !g_active_peers_valid) {return;}
    if(NumPart_before_ghost < 0 || (!ghost_send_home_idx && !g_ghost_send_home_dev)
       || !ghost_wb_send_count || !ghost_wb_send_disp
       || !ghost_wb_recv_count || !ghost_wb_recv_disp
       || g_ghost_pool_current_ti != All.Ti_Current
       || NumPart != NumPart_before_ghost + NumGhostParticles) {return;}
    if((ghost_send_home_count || NumGhostParticles) && !gizmo_particle_storage_device_reads_in_place()) {return;}
    if(ghost_send_home_count <= 0 && NumGhostParticles <= 0) {return;}
    if(ghost_corridor_plan_is_valid()) {return;}

    ghost_corridor_plan_clear();
    if(!g_corridor_prepared.ready_event) {
        g_corridor_prepared.ready_event = gizmo_gpu_stream_event_create();
        if(!g_corridor_prepared.ready_event) {return;}
    }

    const GxMpiBufferUse wire_use;
    try {
        g_corridor_plan.peers.reserve(g_active_peers.size());
        for(int peer : g_active_peers) {
            GhostStridePeer entry{};
            entry.peer = peer;
            g_corridor_plan.peers.push_back(entry);
        }
        g_corridor_bufs.reqs.resize(2 * g_corridor_plan.peers.size() + 1);
        g_corridor_bufs.statuses.resize(g_corridor_bufs.reqs.size());
    } catch(const std::bad_alloc &) {
        ghost_corridor_plan_clear();
        return;
    }

    uint64_t active_bins = 0;
    for(int bin = 0; bin < TIMEBINS; ++bin) {
        if(TimeBinActive[bin]) {active_bins |= uint64_t{1} << bin;}
    }
    const GxPlanExec exec;
    using namespace particle_arena;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto phase = device_begin(fields(FG_GEOM) | fields(FG_TIMEBIN), 0, "corridor_wire_maps_async");
    g_corridor_map_scratch_busy = true;
    bool launched = false;
    bool small_fused = false;
    GxCorridorSmallSideDesc sides[2]{};
    int n_send = 0, n_recv = 0, n_peers = 0, stride = 0, flag_at = 0;
    g_corridor_prepared_send_work = {};
    g_corridor_prepared_recv_work = {};
    try {
        const int enq_rc = gx_corridor_enqueue_small_fused(g_corridor_plan, exec, phase.p, active_bins,
                                                           sides, n_send, n_recv, n_peers, stride, flag_at);
        if(enq_rc > 0) {
            launched = true;
            small_fused = true;
        } else if(enq_rc < 0) {
            const bool ok_s = gx_corridor_classify_device_side(g_corridor_plan, g_corridor_map_scratch[0], true,
                                                               1u, exec, phase.p, active_bins, g_corridor_prepared_send_work);
            const bool ok_r = ok_s && gx_corridor_classify_device_side(g_corridor_plan, g_corridor_map_scratch[1], false,
                                                                       1u, exec, phase.p, active_bins, g_corridor_prepared_recv_work);
            if(ok_r && (g_corridor_prepared_send_work.active || g_corridor_prepared_recv_work.active)) {
                launched = true;
                small_fused = false;
            } else if(g_corridor_prepared_send_work.active || g_corridor_prepared_recv_work.active) {
                int fenced = 0;
                (void)gx_stride_fence_device_safe(fenced);
            }
        }
    } catch(...) {
        launched = false;
        int fenced = 0;
        (void)gx_stride_fence_device_safe(fenced);
    }
    if(launched && gizmo_gpu_stream_event_record(g_corridor_prepared.ready_event) == 0) {
        g_corridor_prepared.active = true;
        g_corridor_prepared.small_fused = small_fused;
        g_corridor_prepared.epoch = g_ghost_provenance_epoch;
        g_corridor_prepared.ti = All.Ti_Current;
        g_corridor_prepared.layout = particle_arena::layout_stamp();
        g_corridor_prepared.n_send = n_send;
        g_corridor_prepared.n_recv = n_recv;
        g_corridor_prepared.n_peers = n_peers;
        g_corridor_prepared.stride = stride;
        g_corridor_prepared.flag_at = flag_at;
        g_corridor_prepared.side_active[0] = small_fused ? sides[0].active : g_corridor_prepared_send_work.active;
        g_corridor_prepared.side_active[1] = small_fused ? sides[1].active : g_corridor_prepared_recv_work.active;
        device_end(phase);
        return;
    }
    if(launched) {
        int fenced = 0;
        (void)gx_stride_fence_device_safe(fenced);
    }
    g_corridor_map_scratch_busy = false;
    device_end(phase);
    ghost_corridor_plan_clear();
}

static bool gx_corridor_finish_prepared_maps(GhostStridePlan &plan, GhostPlanBuffers &wire, size_t max_bytes)
{
    const GxMpiBufferUse wire_use;
    const GxPlanExec exec;
    bool drained = false;
    if(g_corridor_prepared.ready_event) {
        const int q = gizmo_gpu_stream_event_query(g_corridor_prepared.ready_event);
        if(q == 1) {
            drained = true;
        } else if(q == 0) {
            OTH_CONTROL_SITE(CorridorPlanFence);
            drained = (gizmo_gpu_stream_event_sync(g_corridor_prepared.ready_event) == 0);
        } else {
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009001, "gx_corridor_finish_prepared_maps: event query failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        }
    }
    if(!drained) {
        OTH_CONTROL_SITE(CorridorPlanFence);
        try {
            exec.fence("corridor wire offsets ready");
        } catch(...) {
            int fenced = 0;
            (void)gx_stride_fence_device_safe(fenced);
            g_corridor_prepared.active = false;
            g_corridor_map_scratch_busy = false;
            return false;
        }
    }
    const bool small_fused = g_corridor_prepared.small_fused;
    const int n_send = g_corridor_prepared.n_send, n_recv = g_corridor_prepared.n_recv;
    const int n_peers = g_corridor_prepared.n_peers, stride = g_corridor_prepared.stride;
    const int flag_at = g_corridor_prepared.flag_at;
    const bool side_active[2] = {g_corridor_prepared.side_active[0], g_corridor_prepared.side_active[1]};
    g_corridor_prepared.active = false;

    bool ready = false;
    try {
        if(small_fused) {
            ready = gx_corridor_finish_small_fused_offsets(plan, max_bytes, side_active,
                                                           n_send, n_recv, n_peers, stride, flag_at);
        } else {
            g_corridor_prepared_send_work.max_bytes = max_bytes;
            g_corridor_prepared_recv_work.max_bytes = max_bytes;
            ready = !gizmo_gpu_check_last_error("corridor_wire_offsets", 0, 0)
                 && gx_corridor_compact_device_side(plan, g_corridor_map_scratch[0], g_corridor_prepared_send_work, exec)
                 && gx_corridor_compact_device_side(plan, g_corridor_map_scratch[1], g_corridor_prepared_recv_work, exec);
        }
    } catch(...) {
        ready = false;
        int fenced = 0;
        (void)gx_stride_fence_device_safe(fenced);
    }
    g_corridor_map_scratch_busy = false;
    if(!ready) {return false;}
    for(int c = GHOST_CORRIDOR_ACTIVE_GAS; c <= GHOST_CORRIDOR_INACTIVE_GAS; ++c) {
        plan.flat_built[c] = plan.dev_flat_built[c] = 1;
    }
    const size_t send_bytes = (size_t)ghost_send_home_count * max_bytes;
    const size_t recv_bytes = (size_t)NumGhostParticles * max_bytes;
    int slot = -1;
    return gx_plan_grow_wire(wire, wire.d_send_buf, wire.d_send_cap, send_bytes, "gx_corridor_direct_send")
        && (!recv_bytes || gx_plan_recv_acquire(wire, recv_bytes, slot, "gx_corridor_direct_recv"));
}

static bool gx_corridor_admit_device_maps(GhostStridePlan &plan, GhostPlanBuffers &wire, size_t max_bytes)
{
    const GxMpiBufferUse wire_use;   /* installed send provenance stays leased across plan allocations */
    if(!g_active_peers_valid) {return false;}
    plan.peers.reserve(g_active_peers.size());
    for(int peer : g_active_peers) {
        GhostStridePeer entry{};
        entry.peer = peer;
        plan.peers.push_back(entry);
    }
    wire.reqs.resize(2 * plan.peers.size() + 1);
    wire.statuses.resize(wire.reqs.size());

    static_assert(TIMEBINS <= 64, "device corridor uses a 64-bit active-bin mask");
    uint64_t active_bins = 0;
    for(int bin = 0; bin < TIMEBINS; ++bin) {
        if(TimeBinActive[bin]) {active_bins |= uint64_t{1} << bin;}
    }
    const GxPlanExec exec;
    using namespace particle_arena;
    GIZMO_GPU_ENSURE_ALL_FRESH();
    auto phase = device_begin(fields(FG_GEOM) | fields(FG_TIMEBIN), 0, "corridor_wire_maps");
    g_corridor_map_scratch_busy = true;
    GxCorridorSideWork send_work{}, recv_work{};
    bool ready = false;
    try {
        const int fused_rc = gx_corridor_try_admit_small_fused(plan, max_bytes, exec, phase.p, active_bins);
        if(fused_rc >= 0) {
            ready = (fused_rc > 0);
        } else {
            ready = gx_corridor_classify_device_side(plan, g_corridor_map_scratch[0], true, max_bytes, exec, phase.p, active_bins, send_work)
                 && gx_corridor_classify_device_side(plan, g_corridor_map_scratch[1], false, max_bytes, exec, phase.p, active_bins, recv_work);
            if(ready && (send_work.active || recv_work.active)) {
                OTH_CONTROL_SITE(CorridorPlanFence);
                exec.fence("corridor wire offsets ready");
                ready = !gizmo_gpu_check_last_error("corridor_wire_offsets", 0, 0)
                     && gx_corridor_compact_device_side(plan, g_corridor_map_scratch[0], send_work, exec)
                     && gx_corridor_compact_device_side(plan, g_corridor_map_scratch[1], recv_work, exec);
            } else if(!ready && (send_work.active || recv_work.active)) {
                int fenced = 0;
                gx_stride_fence_device_safe(fenced);
            }
        }
    } catch(...) {
        ready = false;
        int fenced = 0;
        gx_stride_fence_device_safe(fenced);
    }
    g_corridor_map_scratch_busy = false;
    device_end(phase);
    if(!ready) {return false;}
    for(int c = GHOST_CORRIDOR_ACTIVE_GAS; c <= GHOST_CORRIDOR_INACTIVE_GAS; ++c) {
        plan.flat_built[c] = plan.dev_flat_built[c] = 1;
    }
    const size_t send_bytes = (size_t)ghost_send_home_count * max_bytes;
    const size_t recv_bytes = (size_t)NumGhostParticles * max_bytes;
    int slot = -1;
    return gx_plan_grow_wire(wire, wire.d_send_buf, wire.d_send_cap, send_bytes, "gx_corridor_direct_send")
        && (!recv_bytes || gx_plan_recv_acquire(wire, recv_bytes, slot, "gx_corridor_direct_recv"));
}

int ghost_corridor_plan_build(size_t max_rec_bytes,
                              const int *extra_min_in,
                              int *extra_min_out,
                              int n_extra_min,
                              bool *extra_reduced_out)
{
    if(extra_reduced_out) {*extra_reduced_out = false;}
    constexpr int kMaxExtraMin = 8;
    const int n_extra = (extra_min_in && extra_min_out && n_extra_min > 0 && n_extra_min <= kMaxExtraMin)
        ? n_extra_min : 0;
    if(ghost_corridor_plan_is_valid() && g_corridor_plan.max_rec_bytes >= max_rec_bytes) {return 1;}
    const bool use_prepared = g_corridor_prepared.active
        && gizmo_mpi_gpu_direct_enabled()
        && g_corridor_prepared.epoch == g_ghost_provenance_epoch
        && g_corridor_prepared.ti == All.Ti_Current
        && g_corridor_prepared.layout.generation == particle_arena::layout_stamp().generation;
    if(!use_prepared) {ghost_corridor_plan_clear();}
    if(NTask <= 1) {
        gx_drain_deferred_unpack_event();
        if(use_prepared) {ghost_corridor_plan_clear();}
        return 0;
    }
    if(!gizmo_mpi_gpu_direct_enabled()) {gx_drain_deferred_unpack_event();}
    int local_stop = (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0;
    int local_ok = local_stop ? 0 : 1;
    if(local_ok && (max_rec_bytes == 0 || NumPart_before_ghost < 0 || (!ghost_send_home_idx && !g_ghost_send_home_dev)
       || !ghost_wb_send_count || !ghost_wb_send_disp
       || !ghost_wb_recv_count || !ghost_wb_recv_disp
       || g_ghost_pool_current_ti != All.Ti_Current)) {
        local_ok = 0;
    } else if(local_ok && NumPart != NumPart_before_ghost + NumGhostParticles) {
        local_ok = 0;
    }

    if(gizmo_mpi_gpu_direct_enabled()) {
        if(local_ok) {
            if((ghost_send_home_count || NumGhostParticles) && !gizmo_particle_storage_device_reads_in_place()) {local_ok = 0;}
            if(max_rec_bytes > INT_MAX || (size_t)ghost_send_home_count > SIZE_MAX / std::max(max_rec_bytes, size_t{1})
               || (size_t)NumGhostParticles > SIZE_MAX / std::max(max_rec_bytes, size_t{1})) {local_ok = 0;}
            try {
                if(local_ok) {
                    local_ok = use_prepared
                        ? gx_corridor_finish_prepared_maps(g_corridor_plan, g_corridor_bufs, max_rec_bytes)
                        : gx_corridor_admit_device_maps(g_corridor_plan, g_corridor_bufs, max_rec_bytes);
                } else if(use_prepared) {
                    ghost_corridor_plan_clear();
                }
            } catch(const std::bad_alloc &) {
                if(use_prepared) {ghost_corridor_plan_clear();}
                local_ok = 0;
            }
        } else if(use_prepared) {
            ghost_corridor_plan_clear();
        }
        gx_drain_deferred_unpack_event();
        if(gizmo_controlled_stop_local_reason() != NULL) {local_stop = 1; local_ok = 0;}
        long long vote_in[2 + kMaxExtraMin];
        long long vote_out[2 + kMaxExtraMin];
        vote_in[0] = local_ok ? 0LL : 1LL;
        vote_in[1] = (long long)local_stop;
        for(int k = 0; k < n_extra; ++k) {vote_in[2 + k] = -(long long)extra_min_in[k];}
        MPI_Allreduce(vote_in, vote_out, 2 + n_extra, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
        const bool had_deferred_stop = g_ghost_forward_stop_poll_deferred;
        g_ghost_forward_stop_poll_deferred = false;
        if(vote_out[1] != 0) {
            ghost_corridor_plan_clear();
            /* Terminates MPI cleanly on all ranks once any stop is collected. */
            gizmo_exit_bad_stop_if_requested(had_deferred_stop ? "ghost_exchange:forward_exchange"
                                                               : "ghost_corridor_plan_build");
            return 0;
        }
        if(n_extra > 0) {
            for(int k = 0; k < n_extra; ++k) {extra_min_out[k] = (int)(-vote_out[2 + k]);}
            if(extra_reduced_out) {*extra_reduced_out = true;}
        }
        if(vote_out[0] != 0) {ghost_corridor_plan_clear(); return 0;}
        g_corridor_plan.valid = 1;
        g_corridor_plan.device_maps = true;
        g_corridor_plan.n_classes = 3;
        g_corridor_plan.epoch = g_ghost_provenance_epoch;
        g_corridor_plan.built_ti = All.Ti_Current;
        g_corridor_plan.layout = particle_arena::layout_stamp();
        g_corridor_plan.max_rec_bytes = max_rec_bytes;
        return 1;
    }

    std::vector<GhostStridePeer> peers;
    std::vector<int> send_slots, recv_slots;
    if(local_ok) {
        try {
            std::vector<int> cand_peers;
            if(g_active_peers_valid) {
                cand_peers = g_active_peers;
            } else {
                cand_peers.reserve((size_t)NTask);
                for(int t = 0; t < NTask; t++) {
                    if(ghost_wb_send_count[t] > 0 || ghost_wb_recv_count[t] > 0) {cand_peers.push_back(t);}
                }
            }
            const int n_cand = (int)cand_peers.size();
            struct PeerCounts { int s_cnt[3]; int r_cnt[3]; int s_tot; int r_tot; int active; };
            std::vector<PeerCounts> pc((size_t)n_cand);
            int bad_slot_or_overflow = 0;

            /* GPU in-HBM 1-byte/slot classification avoids reading 1.1 KB P[] structs twice over IF on host. */
            std::vector<unsigned char> gpu_send_cls, gpu_recv_cls;
            int used_gpu_cls = 0;
            const int64_t tot_cls_slots = (int64_t)(ghost_send_home_count > 0 ? ghost_send_home_count : 0)
                                        + (int64_t)(NumGhostParticles > 0 ? NumGhostParticles : 0);
            if(gizmo_particle_storage_is_device_resident() != 0
               && tot_cls_slots > 0 && tot_cls_slots <= (int64_t)INT_MAX
               && gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, (int)tot_cls_slots)) {
                gpu_send_cls.resize((size_t)(ghost_send_home_count > 0 ? ghost_send_home_count : 0));
                gpu_recv_cls.resize((size_t)(NumGhostParticles > 0 ? NumGhostParticles : 0));
                int gpu_bad = 0;
                if(gizmo_gpu_classify_corridor_slots(
                       ghost_send_home_idx, ghost_send_home_count,
                       NumPart_before_ghost, NumGhostParticles,
                       gpu_send_cls.empty() ? nullptr : gpu_send_cls.data(),
                       gpu_recv_cls.empty() ? nullptr : gpu_recv_cls.data(),
                       &gpu_bad)) {
                    used_gpu_cls = 1;
                    if(gpu_bad) {bad_slot_or_overflow = 1;}
                } else {
                    gpu_send_cls.clear();
                    gpu_recv_cls.clear();
                }
            }
            const unsigned char *scls_p = used_gpu_cls ? gpu_send_cls.data() : nullptr;
            const unsigned char *rcls_p = used_gpu_cls ? gpu_recv_cls.data() : nullptr;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) reduction(|:bad_slot_or_overflow) if(n_cand >= 4 && (ghost_send_home_count + NumGhostParticles) >= 2048)
#endif
            for(int pi = 0; pi < n_cand; pi++) {
                const int t = cand_peers[(size_t)pi];
                const int sc = ghost_wb_send_count[t], rc_t = ghost_wb_recv_count[t];
                const int sd = ghost_wb_send_disp[t],  rd   = ghost_wb_recv_disp[t];
                PeerCounts &out = pc[(size_t)pi];
                out.s_cnt[0] = out.s_cnt[1] = out.s_cnt[2] = 0;
                out.r_cnt[0] = out.r_cnt[1] = out.r_cnt[2] = 0;
                if(used_gpu_cls) {
                    if(sd < 0 || sc < 0 || (int64_t)sd + (int64_t)sc > (int64_t)ghost_send_home_count
                       || rd < 0 || rc_t < 0 || (int64_t)rd + (int64_t)rc_t > (int64_t)NumGhostParticles) {
                        bad_slot_or_overflow |= 1;
                    } else {
                        for(int k = 0; k < sc; k++) {
                            const unsigned char c = scls_p[sd + k];
                            if(c > 2u) {bad_slot_or_overflow |= 1; break;}
                            out.s_cnt[c]++;
                        }
                        for(int k = 0; k < rc_t; k++) {
                            const unsigned char c = rcls_p[rd + k];
                            if(c > 2u) {bad_slot_or_overflow |= 1; break;}
                            out.r_cnt[c]++;
                        }
                    }
                } else {
                    for(int k = 0; k < sc; k++) {
                        const int j = ghost_send_home_idx[sd + k];
                        if(j < 0 || j >= NumPart_before_ghost) {bad_slot_or_overflow |= 1; break;}
                        const int tb = P[j].TimeBin;
                        if(P[j].Type == 0 && (tb < 0 || tb >= TIMEBINS)) {bad_slot_or_overflow |= 1; break;}
                        const int c = (P[j].Type != 0) ? 2 : (TimeBinActive[tb] ? 0 : 1);
                        out.s_cnt[c]++;
                    }
                    for(int k = 0; k < rc_t; k++) {
                        const int g = NumPart_before_ghost + rd + k;
                        if(g < 0 || g >= NumPart) {bad_slot_or_overflow |= 1; break;}
                        const int tb = P[g].TimeBin;
                        if(P[g].Type == 0 && (tb < 0 || tb >= TIMEBINS)) {bad_slot_or_overflow |= 1; break;}
                        const int c = (P[g].Type != 0) ? 2 : (TimeBinActive[tb] ? 0 : 1);
                        out.r_cnt[c]++;
                    }
                }
                out.s_tot = sc; out.r_tot = rc_t;
                out.active = (sc > 0 || rc_t > 0) ? 1 : 0;
                if((size_t)sc > (size_t)INT_MAX / max_rec_bytes
                   || (size_t)rc_t > (size_t)INT_MAX / max_rec_bytes) {
                    bad_slot_or_overflow |= 1;
                }
            }
            if(bad_slot_or_overflow) {local_ok = 0;}
            int tot_s = 0, tot_r = 0;
            if(local_ok) {
                peers.reserve((size_t)n_cand);
                for(int pi = 0; pi < n_cand; pi++) {
                    if(!pc[(size_t)pi].active) {continue;}
                    GhostStridePeer P_ent;
                    P_ent.peer = cand_peers[(size_t)pi];
                    P_ent.send_base = tot_s;
                    P_ent.recv_base = tot_r;
                    int s_run = 0, r_run = 0;
                    for(int c = 0; c < 3; c++) {
                        s_run += pc[(size_t)pi].s_cnt[c]; P_ent.send_end[c] = s_run;
                        r_run += pc[(size_t)pi].r_cnt[c]; P_ent.recv_end[c] = r_run;
                    }
                    for(int c = 3; c < 16; c++) {P_ent.send_end[c] = s_run; P_ent.recv_end[c] = r_run;}
                    tot_s += pc[(size_t)pi].s_tot;
                    tot_r += pc[(size_t)pi].r_tot;
                    peers.push_back(P_ent);
                }
                send_slots.resize((size_t)tot_s);
                recv_slots.resize((size_t)tot_r);
                const int n_act_peers = (int)peers.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if(n_act_peers >= 4 && (tot_s + tot_r) >= 2048)
#endif
                for(int p = 0; p < n_act_peers; p++) {
                    const GhostStridePeer &P_ent = peers[(size_t)p];
                    const int t = P_ent.peer;
                    const int sc = ghost_wb_send_count[t], rc_t = ghost_wb_recv_count[t];
                    const int sd = ghost_wb_send_disp[t],  rd   = ghost_wb_recv_disp[t];
                    int s_off[3], r_off[3];
                    for(int c = 0; c < 3; c++) {
                        s_off[c] = P_ent.send_base + ((c > 0) ? P_ent.send_end[c - 1] : 0);
                        r_off[c] = P_ent.recv_base + ((c > 0) ? P_ent.recv_end[c - 1] : 0);
                    }
                    if(used_gpu_cls) {
                        for(int k = 0; k < sc; k++) {
                            send_slots[(size_t)s_off[scls_p[sd + k]]++] = ghost_send_home_idx[sd + k];
                        }
                        for(int k = 0; k < rc_t; k++) {
                            recv_slots[(size_t)r_off[rcls_p[rd + k]]++] = NumPart_before_ghost + rd + k;
                        }
                    } else {
                        for(int k = 0; k < sc; k++) {
                            const int j = ghost_send_home_idx[sd + k];
                            const int c = (P[j].Type != 0) ? 2 : (TimeBinActive[P[j].TimeBin] ? 0 : 1);
                            send_slots[(size_t)s_off[c]++] = j;
                        }
                        for(int k = 0; k < rc_t; k++) {
                            const int g = NumPart_before_ghost + rd + k;
                            const int c = (P[g].Type != 0) ? 2 : (TimeBinActive[P[g].TimeBin] ? 0 : 1);
                            recv_slots[(size_t)r_off[c]++] = g;
                        }
                    }
                }
                /* Pre-reserve host fallback staging buffers BEFORE the collective vote so MPI_Irecv
                 * can never be posted into NULL/undersized storage if a rank aborts mid-exchange. */
                const size_t sb = (size_t)tot_s * max_rec_bytes;
                const size_t rb_need = (size_t)tot_r * max_rec_bytes;
                const size_t cap_lim = (FreeBytes > 0) ? (size_t)(FreeBytes / 2) : (size_t)(256ULL << 20);
                if(sb + rb_need > cap_lim) {
                    local_ok = 0;
                } else if(!gizmo_mpi_gpu_direct_enabled()
                          && (!gx_stride_ensure_buf(g_corridor_bufs.send_buf, g_corridor_bufs.send_cap, g_corridor_bufs.send_pinned, sb, "gx_stride_send_buf")
                          || !gx_stride_ensure_buf(g_corridor_bufs.recv_buf, g_corridor_bufs.recv_cap, g_corridor_bufs.recv_pinned, rb_need, "gx_corridor_recv_buf"))) {
                    local_ok = 0;
                } else {
                    g_corridor_bufs.reqs.resize(2 * peers.size() + 1);
                    g_corridor_bufs.statuses.resize(2 * peers.size() + 1);
                }
            }
        } catch(const std::bad_alloc &) {
            local_ok = 0;
        }
    }

    long long vote_in[2 + kMaxExtraMin];
    long long vote_out[2 + kMaxExtraMin];
    vote_in[0] = local_ok ? 0LL : 1LL;
    vote_in[1] = (long long)local_stop;
    for(int k = 0; k < n_extra; ++k) {vote_in[2 + k] = -(long long)extra_min_in[k];}
    MPI_Allreduce(vote_in, vote_out, 2 + n_extra, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    const bool had_deferred_stop = g_ghost_forward_stop_poll_deferred;
    g_ghost_forward_stop_poll_deferred = false;
    if(vote_out[1] != 0) {
        ghost_corridor_plan_clear();
        /* Terminates MPI cleanly on all ranks once any stop is collected. */
        gizmo_exit_bad_stop_if_requested(had_deferred_stop ? "ghost_exchange:forward_exchange"
                                                           : "ghost_corridor_plan_build");
        return 0;
    }
    if(n_extra > 0) {
        for(int k = 0; k < n_extra; ++k) {extra_min_out[k] = (int)(-vote_out[2 + k]);}
        if(extra_reduced_out) {*extra_reduced_out = true;}
    }
    if(vote_out[0] != 0) {
        ghost_corridor_plan_clear();
        return 0;
    }
    g_corridor_plan.peers.swap(peers);
    g_corridor_plan.send_slots.swap(send_slots);
    g_corridor_plan.recv_slots.swap(recv_slots);
    g_corridor_plan.valid = 1;
    g_corridor_plan.n_classes = 3;
    g_corridor_plan.epoch = g_ghost_provenance_epoch;
    g_corridor_plan.built_ti = All.Ti_Current;
    g_corridor_plan.layout = particle_arena::layout_stamp();
    g_corridor_plan.max_rec_bytes = max_rec_bytes;
    gx_plan_preupload_device(g_corridor_plan, g_corridor_bufs);
    return 1;
}

static bool gx_corridor_range_bounds(int range_id, int &lo_out, int &hi_out)
{
    if(range_id == GHOST_CORRIDOR_ACTIVE_GAS)        {lo_out = 0; hi_out = 0; return true;}
    if(range_id == GHOST_CORRIDOR_ALL_GAS)           {lo_out = 0; hi_out = 1; return true;}
    if(range_id == GHOST_CORRIDOR_ALL_GHOSTS)        {lo_out = 0; hi_out = 2; return true;}
    if(range_id == GHOST_CORRIDOR_INACTIVE_GAS)      {lo_out = 1; hi_out = 1; return true;}
    return false;
}

int ghost_corridor_plan_run(const struct ghost_compact_record *rec, int range_id)
{
    if(!ghost_corridor_plan_is_valid()) {return 0;}
    int lo = 0, hi = 2;
    if(!gx_corridor_range_bounds(range_id, lo, hi)) {return 0;}
    return gx_plan_run_impl(g_corridor_plan, g_corridor_bufs, rec, lo, hi, range_id, 27464);
}

int ghost_corridor_plan_run_restore(const struct ghost_compact_record *rec, int range_id, int pool_intact)
{
    gx_corridor_wire_require(ghost_corridor_plan_run(rec, range_id) != 0,
                             "corridor direct restore failed after collective preflight");
    if(range_id == GHOST_CORRIDOR_ALL_GHOSTS || (pool_intact && range_id == GHOST_CORRIDOR_ACTIVE_GAS)) {
        g_ghost_pool_current_ti = All.Ti_Current;
        ghost_refresh_make_device_visible(NumPart_before_ghost, NumGhostParticles);
    }
    return 1;
}

/* Pure P2P GPU-direct unfiltered 1-round compact ghost exchange (used by ghost_refresh_values_with
 * for compact restore_t1 and synchronous unfiltered compact refreshes). Host metadata vectors are
 * pre-allocated before the collective admission vote. Returns 1 on complete local success, 0 on abort/error. */
static int gx_compact_unfiltered_gpu_direct_exchange(const struct ghost_compact_record *rec,
                                                     const std::vector<int> &act_peers,
                                                     std::vector<MPI_Request> &reqs,
                                                     std::vector<MPI_Status> &statuses,
                                                     std::vector<int> &recv_exp_bytes)
{
    const size_t rb = rec->bytes;
    const int tot_send = ghost_send_home_count;
    const int tot_recv = NumGhostParticles;
    const bool gpu_mpi_on = (gizmo_mpi_gpu_direct_enabled() != 0);
    bool local_aborted = (gizmo_controlled_stop_local_reason() != NULL);

    const int n_peers = (int)act_peers.size();
    recv_exp_bytes.clear();

    bool use_dev_send = (!local_aborted && gpu_mpi_on && rec->pack_device != nullptr && tot_send > 0
                         && rec->pack_device(nullptr, nullptr, 0, rb) != 0);
    bool use_dev_recv = (!local_aborted && gpu_mpi_on && rec->unpack_device != nullptr && tot_recv > 0
                         && rec->unpack_device(nullptr, nullptr, 0, rb, nullptr, -1) != 0);

    char *d_sbuf = nullptr, *d_rbuf = nullptr;
    int *d_send_slots = nullptr, *d_recv_slots = nullptr;
    const GxMpiBufferUse wire_use;

    if(use_dev_send) {
        const size_t sbytes = (size_t)tot_send * rb;
        const size_t sidx_b = (size_t)tot_send * sizeof(int);
        if(gx_plan_grow_wire(g_corridor_bufs, g_corridor_bufs.d_send_buf, g_corridor_bufs.d_send_cap,
                             sbytes, "gx_stride_dev_sbuf")) {
            d_sbuf = g_corridor_bufs.d_send_buf;
        } else {
            const size_t fresh_s = sbytes > g_forward_mpi_bufs.d_send_cap ? sbytes : 0;
            const size_t fresh_sidx = sidx_b > g_forward_mpi_bufs.d_send_slots_cap ? sidx_b : 0;
            if(gizmo_device_has_room(fresh_s + fresh_sidx, 0.5)
               && gizmo_gpu_grow_mpi_direct(g_forward_mpi_bufs.d_send_buf, g_forward_mpi_bufs.d_send_cap,
                                             sbytes, "gx_unfilt_dev_sbuf")) {
                d_sbuf = g_forward_mpi_bufs.d_send_buf;
            }
        }
        if(d_sbuf && gx_ensure_dev_slots(g_forward_mpi_bufs.d_send_slots, g_forward_mpi_bufs.d_send_slots_cap,
                                         sidx_b, "gx_unfilt_dev_sidx")) {
            d_send_slots = g_forward_mpi_bufs.d_send_slots;
        }
        if(!d_sbuf || !d_send_slots
           || !gizmo_gpu_copy_to_device_staged(d_send_slots, ghost_send_home_idx, sidx_b)) {
            use_dev_send = false;
        }
    }
    if(gizmo_controlled_stop_local_reason() != NULL) {local_aborted = true; use_dev_send = false; use_dev_recv = false;}
    int recv_slot_idx = -1;
    bool recv_slot_owned = false;
    if(use_dev_recv) {
        const size_t rbytes = (size_t)tot_recv * rb;
        const size_t ridx_b = (size_t)tot_recv * sizeof(int);
        if(gx_plan_recv_acquire(g_corridor_bufs, rbytes, recv_slot_idx, "gx_stride_dev_rbuf")) {
            d_rbuf = g_corridor_bufs.recv[recv_slot_idx].buf;
            recv_slot_owned = true;
        } else {
            const size_t fresh_r = rbytes > g_forward_mpi_bufs.d_recv_cap ? rbytes : 0;
            const size_t fresh_ri = ridx_b > g_forward_mpi_bufs.d_recv_slots_cap ? ridx_b : 0;
            if(gizmo_device_has_room(fresh_r + fresh_ri, 0.5)
               && gizmo_gpu_grow_mpi_direct(g_forward_mpi_bufs.d_recv_buf, g_forward_mpi_bufs.d_recv_cap,
                                             rbytes, "gx_unfilt_dev_rbuf")) {
                d_rbuf = g_forward_mpi_bufs.d_recv_buf;
            }
        }
        if(d_rbuf && gx_ensure_dev_slots(g_forward_mpi_bufs.d_recv_slots, g_forward_mpi_bufs.d_recv_slots_cap,
                                         ridx_b, "gx_unfilt_dev_ridx")) {
            d_recv_slots = g_forward_mpi_bufs.d_recv_slots;
        }
        if(!d_rbuf || !d_recv_slots
           || !gizmo_gpu_fill_iota(d_recv_slots, tot_recv, NumPart_before_ghost, /*fence=*/false)) {
            use_dev_recv = false;
        }
    }
    if(gizmo_controlled_stop_local_reason() != NULL) {local_aborted = true; use_dev_send = false; use_dev_recv = false;}

    if(use_dev_send) {
        const int pack_rc = rec->pack_device(d_send_slots, d_sbuf, tot_send, rb);
        if(pack_rc < 0) {use_dev_send = false; local_aborted = true;}
        else if(pack_rc == 0) {use_dev_send = false;}
    }
    if(use_dev_recv) {
        (void)rec->unpack_device(nullptr, nullptr, -2, rb, nullptr, -1);
        if(gizmo_controlled_stop_local_reason() != NULL) {local_aborted = true; use_dev_send = false; use_dev_recv = false;}
    }

    char *h_sbuf = nullptr, *h_rbuf = nullptr;
    if(!use_dev_send && tot_send > 0 && !local_aborted) {
        h_sbuf = (char *) mymalloc("gx_unfilt_hsbuf", (size_t)tot_send * rb);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, tot_send))
#endif
        for(int k = 0; k < tot_send; k++) {
            const int j = ghost_send_home_idx[k];
            char *dst = h_sbuf + (size_t)k * rb;
            if(j < 0) {memset(dst, 0, rb); continue;}
            rec->pack(j, dst);
        }
        if(gizmo_controlled_stop_local_reason() != NULL) {local_aborted = true;}
    }
    if(!use_dev_recv && tot_recv > 0) {
        h_rbuf = (char *) mymalloc("gx_unfilt_hrbuf", (size_t)tot_recv * rb);
    }

    const int tag = 27664 + (int)(g_corridor_bufs.unfiltered_seq++ & 31u);
    int n_req = 0;
    char *const recv_mpi_buf = use_dev_recv ? d_rbuf : h_rbuf;
    for(int p = 0; p < n_peers; p++) {
        const int t = act_peers[(size_t)p];
        const int nr = ghost_wb_recv_count[t];
        if(nr > 0) {
            const int nbytes = (int)((size_t)nr * rb);
            recv_exp_bytes.push_back(nbytes);
            MPI_Irecv(recv_mpi_buf + (size_t)ghost_wb_recv_disp[t] * rb, nbytes, MPI_BYTE,
                      t, tag, MPI_COMM_WORLD, &reqs[(size_t)n_req++]);
        }
    }
    const int n_recv_req = n_req;
    if(tot_send > 0) {
        static char abort_dummy = 0;
        char *const send_mpi_buf = (!local_aborted && use_dev_send) ? d_sbuf : h_sbuf;
        for(int p = 0; p < n_peers; p++) {
            const int t = act_peers[(size_t)p];
            const int ns = ghost_wb_send_count[t];
            if(ns > 0) {
                const int nbytes = local_aborted ? 0 : (int)((size_t)ns * rb);
                void *const ptr = local_aborted ? (void *)&abort_dummy
                                                : (void *)(send_mpi_buf + (size_t)ghost_wb_send_disp[t] * rb);
                MPI_Isend(ptr, nbytes, MPI_BYTE, t, tag, MPI_COMM_WORLD, &reqs[(size_t)n_req++]);
            }
        }
    }
    if(n_req > 0) {MPI_Waitall(n_req, reqs.data(), statuses.data());}

    bool peer_aborted = false;
    for(int r = 0; r < n_recv_req; r++) {
        int got_bytes = 0;
        MPI_Get_count(&statuses[(size_t)r], MPI_BYTE, &got_bytes);
        if(got_bytes != recv_exp_bytes[(size_t)r]) {peer_aborted = true;}
    }
    bool exch_ok = true;
    if(local_aborted || peer_aborted) {
        exch_ok = false;
        if(peer_aborted && gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(90009004, "gx_compact_unfiltered_gpu_direct_exchange: peer aborted exchange",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
    } else if(tot_recv > 0) {
        bool unpacked = false;
        if(use_dev_recv) {
            const int urc = rec->unpack_device(d_recv_slots, d_rbuf, tot_recv, rb, nullptr, -1);
            if(urc > 0) {
                unpacked = true;
                if(recv_slot_owned) {
                    if(!gx_plan_recv_slot_record(g_corridor_bufs, recv_slot_idx)) {exch_ok = false;}
                } else {
                    int dev_fenced = 0;
                    if(!gx_stride_fence_device_safe(dev_fenced)) {exch_ok = false;}
                }
                if(gizmo_controlled_stop_local_reason() != NULL) {exch_ok = false;}
            } else if(urc < 0) {
                unpacked = true;
                exch_ok = false;
                if(gizmo_controlled_stop_local_reason() == NULL) {
                    gizmo_request_controlled_stop(90009001, "gx_compact_unfiltered_gpu_direct_exchange: device unpack failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
            } else {
                if(!h_rbuf) {h_rbuf = (char *) mymalloc("gx_unfilt_hrbuf_fb", (size_t)tot_recv * rb);}
                if(!gizmo_gpu_copy_from_device_staged(h_rbuf, d_rbuf, (size_t)tot_recv * rb)) {
                    gizmo_request_controlled_stop(90009001, "gx_compact_unfiltered_gpu_direct_exchange: D2H fallback failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                    unpacked = true;
                    exch_ok = false;
                }
            }
        }
        if(!unpacked && h_rbuf) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, tot_recv))
#endif
            for(int k = 0; k < tot_recv; k++) {
                rec->unpack(NumPart_before_ghost + k, h_rbuf + (size_t)k * rb);
            }
            if(tot_recv > 0 && rec->write_field_mask) {particle_arena::note_host_write(rec->write_field_mask);}
        }
    }

    if(h_rbuf) {myfree(h_rbuf);}
    if(h_sbuf) {myfree(h_sbuf);}
    if(d_recv_slots || d_send_slots) {
        int dev_fenced = 0;
        if(!gx_stride_fence_device_safe(dev_fenced)) {exch_ok = false;}
    }
    return (exch_ok && gizmo_controlled_stop_local_reason() == NULL) ? 1 : 0;
}

bool ghost_refresh_stride_plan_build_kick_send(const int *cell_indices, const int *export_rows, int count, unsigned class_mask)
{
    auto &plan = g_stride_plan;
    if(!plan.valid || plan.device_maps || plan.d_kick_send_active || count <= 0) {return false;}
    const size_t total_retained = gx_stride_dev_flat_total_cap_bytes();
    const size_t retained_other = (total_retained >= plan.d_kick_send_cap_bytes)
        ? (total_retained - plan.d_kick_send_cap_bytes) : 0;
    if(retained_other >= GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {return false;}
    size_t remaining = (GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES - retained_other) / sizeof(int);
    size_t total = 0;
    unsigned eligible_classes = 0;
    for(int c = 0; c < plan.n_classes; ++c) {
        if(!(class_mask & (1u << c)) || !plan.flat_built[c] || !plan.dev_flat_built[c]) {continue;}
        const size_t slots = plan.send_flat[c].size();
        if((size_t)count > remaining || slots > remaining - (size_t)count) {return false;}
        const size_t entries = (size_t)count + slots;
        total += entries;
        remaining -= entries;
        eligible_classes |= 1u << c;
    }
    const size_t bytes = total * sizeof(int);
    const bool reuse_dev = (plan.d_kick_send != nullptr && plan.d_kick_send_cap_bytes >= bytes);
    if(!eligible_classes || (!reuse_dev && !gizmo_device_has_room(bytes, 0.5))) {return false;}
    try {
        int max_cell = -1;
        for(int q = 0; q < count; ++q) {
            const int cell = cell_indices[export_rows[q]];
            if(cell > max_cell) {max_cell = cell;}
        }
        const bool use_flat_lut = (max_cell >= 0 && (size_t)max_cell < GIZMO_KICK_SEND_LUT_MAX_ENTRIES);
        std::unordered_map<int, int> export_slot_map;
        uint64_t lut_tag = 0;
        uint32_t lut_gen = 0;
        if(use_flat_lut) {
            const size_t need_len = (size_t)max_cell + 1;
            if(g_kick_send_lut.size() < need_len) {g_kick_send_lut.resize(need_len, 0ULL);}
            if(++g_kick_send_lut_gen == 0u) {
                std::fill(g_kick_send_lut.begin(), g_kick_send_lut.end(), 0ULL);
                g_kick_send_lut_gen = 1u;
            }
            lut_gen = g_kick_send_lut_gen;
            lut_tag = (uint64_t)lut_gen << 32;
            uint64_t *lut = g_kick_send_lut.data();
            for(int q = 0; q < count; ++q) {
                const int cell = cell_indices[export_rows[q]];
                // An ineligible kick row has no fresh record. Pack its old compact value.
                if(cell >= 0) {
                    if((uint32_t)(lut[cell] >> 32) == lut_gen) {return false;}
                    lut[cell] = lut_tag | (uint32_t)q;
                }
            }
        } else {
            export_slot_map.reserve((size_t)count);
            for(int q = 0; q < count; ++q) {
                const int cell = cell_indices[export_rows[q]];
                // An ineligible kick row has no fresh record. Pack its old compact value.
                if(cell >= 0 && !export_slot_map.emplace(cell, q).second) {return false;}
            }
        }
        g_kick_send_packed_scratch.resize(total);
        int *packed = g_kick_send_packed_scratch.data();
        size_t bases[16] = {};
        size_t base = 0;
        for(int c = 0; c < plan.n_classes; ++c) {
            g_kick_send_ends_scratch[c].clear();
            if(!(eligible_classes & (1u << c))) {continue;}
            const auto &slots = plan.send_flat[c];
            bases[c] = base;
            auto &end = g_kick_send_ends_scratch[c];
            end.assign((size_t)count + 1, 0);
            g_kick_send_bin_scratch.resize(slots.size());
            int *bin = g_kick_send_bin_scratch.data();
            int *end_p = end.data();
            if(use_flat_lut) {
                const uint64_t *lut = g_kick_send_lut.data();
                for(size_t k = 0; k < slots.size(); ++k) {
                    const int s = slots[k];
                    int q = count;
                    if(s >= 0 && s <= max_cell) {
                        const uint64_t entry = lut[s];
                        if((uint32_t)(entry >> 32) == lut_gen) {q = (int)(uint32_t)entry;}
                    }
                    bin[k] = q;
                    ++end_p[q];
                }
            } else {
                for(size_t k = 0; k < slots.size(); ++k) {
                    const auto entry = export_slot_map.find(slots[k]);
                    const int q = entry == export_slot_map.end() ? count : entry->second;
                    bin[k] = q;
                    ++end_p[q];
                }
            }
            int start = 0;
            for(int &n : end) {
                const int size = n;
                n = start;
                start += size;
            }
            int *wire = packed + base + count;
            for(size_t k = 0; k < slots.size(); ++k) {wire[end_p[bin[k]]++] = (int)k;}
            end.pop_back();
            std::copy(end.begin(), end.end(), packed + base);
            base += (size_t)count + slots.size();
        }
        int *device = plan.d_kick_send;
        size_t dev_cap = plan.d_kick_send_cap_bytes;
        if(!reuse_dev) {
            int fenced = 0;
            if(plan.d_kick_send && !gx_plan_free_kick_send(plan, fenced)) {return false;}
            device = (int *)gizmo_gpu_alloc_device(bytes, "tsub_kick_wire_fanout");
            if(!device) {return false;}
            dev_cap = bytes;
        }
        if(!gizmo_gpu_copy_to_device_staged(device, packed, bytes)) {
            if(!reuse_dev) {gizmo_gpu_free_device_unfenced(device);}
            return false;
        }
        for(int c = 0; c < plan.n_classes; ++c) {
            plan.kick_send_base[c] = bases[c];
            plan.kick_send_end[c].assign(g_kick_send_ends_scratch[c].begin(), g_kick_send_ends_scratch[c].end());
        }
        plan.d_kick_send = device;
        plan.d_kick_send_cap_bytes = dev_cap;
        plan.d_kick_send_bytes = bytes;
        plan.kick_send_dev_mode = 0;
        plan.kick_send_dev_classes = 0;
        plan.kick_send_dev_count = 0;
        plan.kick_send_n_class_exp = 0;
        plan.d_kick_send_active = 1;
        return true;
    } catch(const std::bad_alloc &) {
        return false;
    }
}

static bool gx_kick_send_drain_inflight(void)
{
    if(!g_kick_send_meta_inflight) {return true;}
    if(g_kick_send_done_event) {
        const int st = gizmo_gpu_stream_event_query(g_kick_send_done_event);
        if(st == 1) {
            g_kick_send_meta_inflight = false;
            return true;
        }
        if(st == 0 && gizmo_gpu_stream_event_sync(g_kick_send_done_event) == 0) {
            g_kick_send_meta_inflight = false;
            return true;
        }
    }
    int fenced = 0;
    return gx_stride_fence_device_safe(fenced) != 0;
}

static bool gx_kick_send_settle_pending(GhostStridePlan &plan)
{
    if(!gx_kick_send_drain_inflight()) {
        gx_kick_send_reset_state(plan);
        return false;
    }
    const bool ok = (gizmo_gpu_check_last_error("tsub_kick_send_dev", plan.kick_send_dev_count, 0) == 0)
                    && (g_h_kick_send_meta_pin != nullptr)
                    && (g_h_kick_send_meta_pin[0] == 0);
    if(!ok) {
        gx_kick_send_reset_state(plan);
        return false;
    }
    for(int c = 0; c < plan.n_classes; ++c) {
        if(plan.kick_send_dev_classes & (1u << c)) {
            const int meta_base = 1 + c * 17;
            for(int k = 0; k < plan.kick_send_n_class_exp; ++k) {
                plan.kick_send_class_first_unchanged[c][k] =
                    (plan.kick_send_class_exp[k] > 0) ? g_h_kick_send_meta_pin[meta_base + k] : 0;
            }
        }
    }
    plan.kick_send_dev_pending = 0;
    return true;
}

struct GxKickSendMultiDesc {
    int m_count;
    int count;
    int stride;
    int slot_off[17];
    int c_id[16];
    const int *d_slots[16];
    int *row_end[16];
    int *wire[16];
};

bool ghost_refresh_stride_plan_build_kick_send_device(const int *d_cell_idx, const int *d_export_rows, int count,
                                                      int n_gas, unsigned class_mask,
                                                      const int *class_exp_counts, int n_class_exp)
{
    auto &plan = g_stride_plan;
    if(!plan.valid || plan.d_kick_send_active || count <= 0 || n_gas <= 0
       || !d_cell_idx || !d_export_rows || !class_exp_counts || n_class_exp <= 0 || n_class_exp > 17
       || gizmo_gpu_is_host_backend()) {
        return false;
    }
    if(g_kick_send_meta_inflight && !gx_kick_send_drain_inflight()) {return false;}
    if((size_t)n_gas > GIZMO_KICK_SEND_LUT_MAX_ENTRIES) {return false;}
    const size_t total_retained = gx_stride_dev_flat_total_cap_bytes();
    const size_t retained_other = (total_retained >= plan.d_kick_send_cap_bytes)
        ? (total_retained - plan.d_kick_send_cap_bytes) : 0;
    if(retained_other >= GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES) {return false;}
    size_t remaining = (GIZMO_STRIDE_PLAN_FLAT_CAP_BYTES - retained_other) / sizeof(int);
    size_t total = 0;
    size_t total_slots = 0;
    unsigned eligible_classes = 0;
    size_t bases[16] = {};
    int m_count = 0;
    int m_cid[16] = {};
    int m_slots[16] = {};
    for(int c = 0; c < plan.n_classes; ++c) {
        if(!(class_mask & (1u << c)) || !plan.flat_built[c] || !plan.dev_flat_built[c]) {continue;}
        const size_t slots = plan.send_peer_off[c].empty() ? 0 : (size_t)plan.send_peer_off[c].back();
        if(slots > 0 && !plan.d_send_flat[c]) {continue;}
        if((size_t)count > remaining || slots > remaining - (size_t)count) {return false;}
        if(total_slots > (size_t)INT_MAX - slots) {return false;}
        bases[c] = total;
        total += (size_t)count + slots;
        remaining -= (size_t)count + slots;
        m_cid[m_count] = c;
        m_slots[m_count] = (int)slots;
        ++m_count;
        total_slots += slots;
        eligible_classes |= 1u << c;
    }
    if(!eligible_classes || m_count <= 0) {return false;}

    constexpr bool gx_pin_dev_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
    const size_t bytes = total * sizeof(int);
    const bool reuse_dev = (plan.d_kick_send != nullptr && plan.d_kick_send_cap_bytes >= bytes);
    const size_t stride_sz = (size_t)count + 1;
    if((size_t)m_count > (size_t)INT_MAX / stride_sz) {return false;}
    const int need_cnt = (int)((size_t)m_count * stride_sz);
    const bool grow_lut  = (g_d_kick_send_lut == nullptr || g_d_kick_send_lut_cap < n_gas);
    const bool grow_cnt  = (g_d_kick_send_cnt == nullptr || g_d_kick_send_cnt_cap < need_cnt);
    const bool grow_off  = (g_d_kick_send_off == nullptr || g_d_kick_send_off_cap < need_cnt);
    const bool grow_bin  = (total_slots > 0 && (g_d_kick_send_bin == nullptr || g_d_kick_send_bin_cap < total_slots));
    const bool alloc_meta = (!gx_pin_dev_ok && g_d_kick_send_meta == nullptr);
    const size_t lut_bytes = (size_t)n_gas * sizeof(uint64_t);
    const size_t cnt_bytes = (size_t)need_cnt * sizeof(int);
    const size_t bin_bytes = total_slots * sizeof(int);
    const size_t meta_bytes = (size_t)GIZMO_KICK_SEND_META_INTS * sizeof(int);
    const size_t add_dev_bytes = (reuse_dev ? 0 : bytes)
                               + (grow_lut ? lut_bytes : 0)
                               + (grow_cnt ? cnt_bytes : 0)
                               + (grow_off ? cnt_bytes : 0)
                               + (grow_bin ? bin_bytes : 0)
                               + (alloc_meta ? meta_bytes : 0);
    if(add_dev_bytes > 0 && !gizmo_device_has_room(add_dev_bytes, 0.5)) {return false;}

    int fenced = 0;
    bool need_zero_lut = false;
    if(grow_lut) {
        if(g_d_kick_send_lut) {
            if(!gx_stride_fence_device_safe(fenced)) {return false;}
            gizmo_gpu_free_device_unfenced(g_d_kick_send_lut);
            g_d_kick_send_lut = nullptr; g_d_kick_send_lut_cap = 0; g_d_kick_send_lut_gen = 0;
        }
        g_d_kick_send_lut = (uint64_t *)gizmo_gpu_alloc_device(lut_bytes, "tsub_kick_send_lut_d");
        if(!g_d_kick_send_lut) {return false;}
        g_d_kick_send_lut_cap = n_gas;
        need_zero_lut = true;
    }
    if(grow_cnt) {
        if(g_d_kick_send_cnt) {
            if(!gx_stride_fence_device_safe(fenced)) {return false;}
            gizmo_gpu_free_device_unfenced(g_d_kick_send_cnt);
            g_d_kick_send_cnt = nullptr; g_d_kick_send_cnt_cap = 0;
        }
        g_d_kick_send_cnt = (int *)gizmo_gpu_alloc_device(cnt_bytes, "tsub_kick_send_cnt_d");
        if(!g_d_kick_send_cnt) {return false;}
        g_d_kick_send_cnt_cap = need_cnt;
    }
    if(grow_off) {
        if(g_d_kick_send_off) {
            if(!gx_stride_fence_device_safe(fenced)) {return false;}
            gizmo_gpu_free_device_unfenced(g_d_kick_send_off);
            g_d_kick_send_off = nullptr; g_d_kick_send_off_cap = 0;
        }
        g_d_kick_send_off = (int *)gizmo_gpu_alloc_device(cnt_bytes, "tsub_kick_send_off_d");
        if(!g_d_kick_send_off) {return false;}
        g_d_kick_send_off_cap = need_cnt;
    }
    if(grow_bin) {
        if(g_d_kick_send_bin) {
            if(!gx_stride_fence_device_safe(fenced)) {return false;}
            gizmo_gpu_free_device_unfenced(g_d_kick_send_bin);
            g_d_kick_send_bin = nullptr; g_d_kick_send_bin_cap = 0;
        }
        g_d_kick_send_bin = (int *)gizmo_gpu_alloc_device(bin_bytes, "tsub_kick_send_bin_d");
        if(!g_d_kick_send_bin) {return false;}
        g_d_kick_send_bin_cap = total_slots;
    }
    if(alloc_meta) {
        g_d_kick_send_meta = (int *)gizmo_gpu_alloc_device(meta_bytes, "tsub_kick_send_meta_d");
        if(!g_d_kick_send_meta) {return false;}
    }
    if(!g_h_kick_send_meta_pin) {
        g_h_kick_send_meta_pin = (int *)gizmo_gpu_alloc_pinned_host(meta_bytes, "tsub_kick_send_meta_h");
        if(!g_h_kick_send_meta_pin) {return false;}
    }
    int *device = plan.d_kick_send;
    size_t dev_cap = plan.d_kick_send_cap_bytes;
    if(!reuse_dev) {
        if(plan.d_kick_send && !gx_plan_free_kick_send(plan, fenced)) {return false;}
        device = (int *)gizmo_gpu_alloc_device(bytes, "tsub_kick_wire_fanout");
        if(!device) {return false;}
        dev_cap = bytes;
    }

    if(++g_d_kick_send_lut_gen == 0u) {
        g_d_kick_send_lut_gen = 1u;
        need_zero_lut = true;
    }
    const uint32_t lut_gen = g_d_kick_send_lut_gen;
    const uint64_t lut_tag = ((uint64_t)lut_gen) << 32;
    struct GxKickExpBounds {
        int n;
        int cnt[17];
    } exp_bounds = {};
    exp_bounds.n = n_class_exp;
    for(int k = 0; k < n_class_exp; ++k) {exp_bounds.cnt[k] = class_exp_counts[k];}

    GxKickSendMultiDesc desc = {};
    desc.m_count = m_count;
    desc.count = count;
    desc.stride = count + 1;
    desc.slot_off[0] = 0;
    for(int m = 0; m < m_count; ++m) {
        const int c = m_cid[m];
        desc.c_id[m] = c;
        desc.slot_off[m + 1] = desc.slot_off[m] + m_slots[m];
        desc.d_slots[m] = (m_slots[m] > 0) ? plan.d_send_flat[c] : nullptr;
        desc.row_end[m] = device + bases[c];
        desc.wire[m] = desc.row_end[m] + count;
    }
    const int tot_slots_i = desc.slot_off[m_count];

    using DevInt  = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using PinInt  = Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using DevU64  = Kokkos::View<uint64_t *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const Kokkos::DefaultExecutionSpace exec;
    uint64_t *d_lut = g_d_kick_send_lut;
    int *d_cnt = g_d_kick_send_cnt;
    int *d_off = g_d_kick_send_off;
    int *d_bin = g_d_kick_send_bin;
    int *d_meta = gx_pin_dev_ok ? g_h_kick_send_meta_pin : g_d_kick_send_meta;
    bool gpu_submitted = false;
    bool deferred_event_ok = false;
    try {
        if(need_zero_lut) {
            Kokkos::deep_copy(exec, DevU64(d_lut, (size_t)g_d_kick_send_lut_cap), (uint64_t)0ULL);
        }
        if constexpr (gx_pin_dev_ok) {
            memset(g_h_kick_send_meta_pin, 0, meta_bytes);
        } else {
            Kokkos::deep_copy(exec, DevInt(d_meta, (size_t)GIZMO_KICK_SEND_META_INTS), 0);
        }
        Kokkos::parallel_for("tsub_kick_send_lut_fill", Kokkos::RangePolicy<>(exec, 0, count),
            KOKKOS_LAMBDA(const int q) {
                const int row = d_export_rows[q];
                const int ci = d_cell_idx[row];
                if(ci >= 0 && ci < n_gas) {
                    const uint64_t prev = Kokkos::atomic_exchange(&d_lut[ci], lut_tag | (uint32_t)q);
                    if((uint32_t)(prev >> 32) == lut_gen) {
                        Kokkos::atomic_store(&d_meta[0], 1);
                    }
                } else if(ci >= n_gas) {
                    Kokkos::atomic_store(&d_meta[0], 1);
                }
            });
        /* Flattened multi-class histogram, segmented prefix scan (host-known segment bases
         * desc.slot_off[m], since every slot increments one bin incl. sentinel q == count),
         * and scatter across all M eligible classes in 4 total RangePolicy launches. */
        Kokkos::deep_copy(exec, DevInt(d_cnt, (size_t)need_cnt), 0);
        if(tot_slots_i > 0) {
            Kokkos::parallel_for("tsub_kick_send_hist_multi", Kokkos::RangePolicy<>(exec, 0, tot_slots_i),
                KOKKOS_LAMBDA(const int gidx) {
                    int m = 0;
                    while(m + 1 < desc.m_count && gidx >= desc.slot_off[m + 1]) {++m;}
                    const int k = gidx - desc.slot_off[m];
                    const int s = desc.d_slots[m][k];
                    int q = desc.count;
                    if(s >= 0 && s < n_gas) {
                        const uint64_t entry = d_lut[s];
                        if((uint32_t)(entry >> 32) == lut_gen) {q = (int)(uint32_t)entry;}
                    }
                    d_bin[gidx] = q;
                    Kokkos::atomic_inc(&d_cnt[m * desc.stride + q]);
                });
        }
        Kokkos::parallel_scan("tsub_kick_send_scan_multi", Kokkos::RangePolicy<>(exec, 0, need_cnt),
            KOKKOS_LAMBDA(const int idx, int &running, const bool final) {
                const int c_val = d_cnt[idx];
                if(final) {
                    const int m = idx / desc.stride;
                    const int q = idx - m * desc.stride;
                    const int local_off = running - desc.slot_off[m];
                    d_off[idx] = local_off;
                    if(q < desc.count) {
                        const int end_val = local_off + c_val;
                        desc.row_end[m][q] = end_val;
                        const int meta_base = 1 + desc.c_id[m] * 17;
                        for(int bk = 0; bk < exp_bounds.n; ++bk) {
                            if(exp_bounds.cnt[bk] == q + 1) {
                                d_meta[meta_base + bk] = end_val;
                            }
                        }
                    }
                }
                running += c_val;
            });
        if(tot_slots_i > 0) {
            Kokkos::parallel_for("tsub_kick_send_scatter_multi", Kokkos::RangePolicy<>(exec, 0, tot_slots_i),
                KOKKOS_LAMBDA(const int gidx) {
                    int m = 0;
                    while(m + 1 < desc.m_count && gidx >= desc.slot_off[m + 1]) {++m;}
                    const int k = gidx - desc.slot_off[m];
                    const int pos = Kokkos::atomic_fetch_add(&d_off[m * desc.stride + d_bin[gidx]], 1);
                    desc.wire[m][pos] = k;
                });
        }
        if constexpr (!gx_pin_dev_ok) {
            Kokkos::deep_copy(exec, PinInt(g_h_kick_send_meta_pin, (size_t)GIZMO_KICK_SEND_META_INTS),
                              DevInt(d_meta, (size_t)GIZMO_KICK_SEND_META_INTS));
        }
        if(!g_kick_send_done_event) {g_kick_send_done_event = gizmo_gpu_stream_event_create();}
        deferred_event_ok = (g_kick_send_done_event != nullptr
                             && gizmo_gpu_stream_event_record(g_kick_send_done_event) == 0);
        if(!deferred_event_ok) {
            exec.fence("tsub_kick_send_dev_fence");
        }
        gpu_submitted = true;
    } catch(...) {
        try { exec.fence("tsub_kick_send_dev_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "ghost_refresh_stride_plan_build_kick_send_device: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        g_kick_send_meta_inflight = false;
        gpu_submitted = false;
    }

    plan.d_kick_send = device;
    plan.d_kick_send_cap_bytes = dev_cap;
    if(!gpu_submitted) {
        gx_kick_send_reset_state(plan);
        return false;
    }
    plan.d_kick_send_bytes = bytes;
    plan.kick_send_dev_mode = 1;
    plan.kick_send_dev_classes = eligible_classes;
    plan.kick_send_dev_count = count;
    plan.kick_send_n_class_exp = n_class_exp;
    for(int k = 0; k < n_class_exp; ++k) {plan.kick_send_class_exp[k] = class_exp_counts[k];}
    for(int c = 0; c < plan.n_classes; ++c) {
        plan.kick_send_base[c] = bases[c];
        plan.kick_send_end[c].clear();
    }
    plan.d_kick_send_active = 1;
    plan.kick_send_dev_pending = 1;
    g_kick_send_meta_inflight = deferred_event_ok;
    if(!deferred_event_ok) {
        return gx_kick_send_settle_pending(plan);
    }
    return true;
}

bool ghost_refresh_stride_plan_kick_send(int max_class, int export_count, GhostStrideKickSend &send)
{
    auto &plan = g_stride_plan;
    if(!plan.valid || !plan.d_kick_send_active || !plan.d_kick_send || export_count < 0) {return false;}
    if(plan.kick_send_dev_pending && !gx_kick_send_settle_pending(plan)) {return false;}
    const int c = std::min(std::max(max_class, 0), plan.n_classes - 1);
    if(plan.kick_send_dev_mode) {
        if(!(plan.kick_send_dev_classes & (1u << c)) || export_count > plan.kick_send_dev_count) {return false;}
        int first_unchanged = 0;
        if(export_count > 0) {
            int found = -1;
            for(int k = 0; k < plan.kick_send_n_class_exp; ++k) {
                if(plan.kick_send_class_exp[k] == export_count) {found = k; break;}
            }
            if(found < 0) {return false;}
            first_unchanged = plan.kick_send_class_first_unchanged[c][found];
        }
        send.row_end = plan.d_kick_send + plan.kick_send_base[c];
        send.wire_offsets = send.row_end + plan.kick_send_dev_count;
        send.first_unchanged = first_unchanged;
        return true;
    }
    const auto &end = plan.kick_send_end[c];
    if(end.empty() || (size_t)export_count > end.size()) {return false;}
    send.row_end = plan.d_kick_send + plan.kick_send_base[c];
    send.wire_offsets = send.row_end + end.size();
    send.first_unchanged = export_count > 0 ? end[export_count - 1] : 0;
    return true;
}

static int gx_plan_async_prepare_send_impl(GhostStridePlan &plan, GhostPlanBuffers &wire,
                                           int lo, int hi, int c_idx, int tag_base, size_t rb,
                                           bool record_tsub_diag,
                                           const int **d_send_slots_out, char **d_send_buf_out,
                                           int *tot_send_out)
{
    auto decline = [&]() -> int {if(record_tsub_diag) {g_tsub_diag_async_decline++;} return 0;};
    if(d_send_slots_out) {*d_send_slots_out = nullptr;}
    if(d_send_buf_out)   {*d_send_buf_out   = nullptr;}
    if(tot_send_out)     {*tot_send_out     = 0;}
    if(!plan.valid || plan.async_prepared || plan.async_pending || rb == 0 || rb > plan.max_rec_bytes
       || plan.epoch != g_ghost_provenance_epoch
       || plan.layout.generation != particle_arena::layout_stamp().generation
       || plan.built_ti != All.Ti_Current
       || g_ghost_pool_current_ti != All.Ti_Current
       || gizmo_mpi_gpu_direct_enabled() == 0
       || gizmo_controlled_stop_local_reason() != NULL) {
        return decline();
    }
    const int n_peers = (int)plan.peers.size();
    if(n_peers <= 0) {return decline();}
    if(!plan.flat_built[c_idx]) {
        if(!gx_plan_build_host_flat_range(plan, c_idx, lo, hi)) {return decline();}
    }
    const auto &soff = plan.send_peer_off[c_idx];
    const auto &roff = plan.recv_peer_off[c_idx];
    const int tot_send = soff[(size_t)n_peers];
    const int tot_recv = roff[(size_t)n_peers];
    if(!plan.dev_flat_built[c_idx]) {
        const int *sflat = plan.send_flat[c_idx].empty() ? nullptr : plan.send_flat[c_idx].data();
        const int *rflat = plan.recv_flat[c_idx].empty() ? nullptr : plan.recv_flat[c_idx].data();
        if(!gx_plan_ensure_dev_flat(plan, c_idx, sflat, tot_send, rflat, tot_recv)) {return decline();}
    }
    if(tot_send > 0 && (!wire.d_send_buf || wire.d_send_cap < (size_t)tot_send * rb)) {
        if(!gx_plan_grow_wire(wire, wire.d_send_buf, wire.d_send_cap,
                              (size_t)tot_send * rb, "gx_plan_async_dev_sbuf")) {
            return decline();
        }
    }
    if(tot_send > 0 && (!wire.d_send_buf || wire.d_send_cap < (size_t)tot_send * rb
                        || !plan.d_send_flat[c_idx])) {
        return decline();
    }
    int recv_slot_idx = -1;
    if(tot_recv > 0 && (!gx_plan_recv_acquire(wire, (size_t)tot_recv * rb, recv_slot_idx,
                                              "gx_plan_async_dev_rbuf")
                        || !plan.d_recv_flat[c_idx])) {
        return decline();
    }
    char *recv_buf = (tot_recv > 0) ? wire.recv[recv_slot_idx].buf : nullptr;
    char *const recv_mpi_buf = recv_buf;
    if(d_send_slots_out) {*d_send_slots_out = plan.d_send_flat[c_idx];}
    if(d_send_buf_out)   {*d_send_buf_out   = wire.d_send_buf;}
    if(tot_send_out)     {*tot_send_out     = tot_send;}

    plan.async_send_pin_alloc = 0;
    plan.async_send_pin_ready = 0;
    plan.async_recv_hybrid = 0;
    plan.async_recv_pin_buf = nullptr;
    plan.async_send_pin_bytes = 0;
    plan.async_send_runs.clear();
    plan.async_recv_runs.clear();
    const size_t xpmem_cap = gx_wire_xpmem_cap(wire);
    if(gizmo_use_intranode_xpmem_pin()) {
        if(tot_send > 0) {
            try {
                plan.async_send_pin_off.assign((size_t)n_peers, -1);
                int pin_slots = 0;
                for(int p = 0; p < n_peers; ++p) {
                    const int ns = soff[(size_t)p + 1] - soff[(size_t)p];
                    if(ns <= 0 || !gizmo_peer_is_same_node(plan.peers[(size_t)p].peer)) {continue;}
                    plan.async_send_pin_off[(size_t)p] = pin_slots;
                    gx_hybrid_append_run(plan.async_send_runs, (size_t)soff[(size_t)p] * rb,
                                         (size_t)pin_slots * rb, (size_t)ns * rb);
                    pin_slots += ns;
                }
                const size_t sb = (size_t)pin_slots * rb;
                if(sb > 0 && sb <= xpmem_cap
                   && gx_ensure_pin_fixed(wire.pin_xpmem_send, wire.pin_xpmem_send_cap,
                                          sb, xpmem_cap, "gx_plan_xpmem_send") != 0) {
                    plan.async_send_pin_alloc = 1;
                    plan.async_send_pin_bytes = sb;
                }
            } catch(...) {plan.async_send_pin_alloc = 0;}
        }
        if(tot_recv > 0 && recv_slot_idx >= 0) {
            try {
                plan.async_recv_pin_off.assign((size_t)n_peers, -1);
                int pin_slots = 0;
                for(int p = 0; p < n_peers; ++p) {
                    const int nr = roff[(size_t)p + 1] - roff[(size_t)p];
                    if(nr <= 0 || !gizmo_peer_is_same_node(plan.peers[(size_t)p].peer)) {continue;}
                    plan.async_recv_pin_off[(size_t)p] = pin_slots;
                    gx_hybrid_append_run(plan.async_recv_runs, (size_t)roff[(size_t)p] * rb,
                                         (size_t)pin_slots * rb, (size_t)nr * rb);
                    pin_slots += nr;
                }
                const size_t rbytes = (size_t)pin_slots * rb;
                if(rbytes > 0 && rbytes <= xpmem_cap
                   && gx_ensure_pin_fixed(wire.recv[recv_slot_idx].pin_xpmem_buf,
                                          wire.recv[recv_slot_idx].pin_xpmem_cap,
                                          rbytes, xpmem_cap,
                                          "gx_plan_xpmem_recv") != 0) {
                    plan.async_recv_hybrid = 1;
                    plan.async_recv_pin_buf = wire.recv[recv_slot_idx].pin_xpmem_buf;
                }
            } catch(...) {plan.async_recv_hybrid = 0; plan.async_recv_pin_buf = nullptr;}
        }
    }

    const int tag = tag_base + (int)(wire.seq++ & 63u);
    MPI_Request *reqs = wire.reqs.data();
    int n_req = 0;
    for(int p = 0; p < n_peers; p++) {
        const int nr = roff[(size_t)p + 1] - roff[(size_t)p];
        if(nr > 0) {
            char *dst = (plan.async_recv_hybrid && plan.async_recv_pin_off[(size_t)p] >= 0)
                ? (plan.async_recv_pin_buf + (size_t)plan.async_recv_pin_off[(size_t)p] * rb)
                : (recv_mpi_buf + (size_t)roff[(size_t)p] * rb);
            MPI_Irecv(dst, (int)((size_t)nr * rb), MPI_BYTE,
                      plan.peers[(size_t)p].peer, tag, MPI_COMM_WORLD, &reqs[n_req++]);
        }
    }
    plan.async_c_idx = c_idx;
    plan.async_tag = tag;
    plan.async_rb = rb;
    plan.async_recv_buf = recv_buf;
    plan.async_recv_slot = recv_slot_idx;
    plan.async_tot_recv = tot_recv;
    plan.async_n_recv_req = n_req;
    plan.async_prepared = 1;
    return 1;
}

static int gx_plan_async_stage_send_enqueue_on_exec_impl(const Kokkos::DefaultExecutionSpace &exec,
                                                         GhostStridePlan &plan, GhostPlanBuffers &wire,
                                                         int expected_class, size_t rb)
{
    if(!plan.async_prepared || plan.async_pending
       || !plan.async_send_pin_alloc || plan.async_send_runs.empty()
       || !wire.pin_xpmem_send || !wire.d_send_buf) {
        return 0;
    }
    if(expected_class != plan.async_c_idx || rb != plan.async_rb) {
        return 0;
    }
    try {
        gx_hybrid_copy_d2h(exec, wire.pin_xpmem_send,
                           wire.d_send_buf, plan.async_send_runs);
        plan.async_send_pin_ready = 1;
        return 1;
    } catch(...) {
        plan.async_send_pin_ready = 0;
        return 0;
    }
}

static int gx_plan_async_stage_send_enqueue_impl(GhostStridePlan &plan, GhostPlanBuffers &wire,
                                                 int expected_class, size_t rb)
{
    return gx_plan_async_stage_send_enqueue_on_exec_impl(Kokkos::DefaultExecutionSpace(), plan, wire, expected_class, rb);
}

static int gx_plan_begin_async_impl(GhostStridePlan &plan, GhostPlanBuffers &wire,
                                    int expected_class, size_t rb, int local_aborted,
                                    bool record_tsub_diag)
{
    const double post_t0 = my_second();
    if(!plan.async_prepared) {return 0;}
    plan.async_prepared = 0;
    const int c_idx = plan.async_c_idx;
    const int tag = plan.async_tag;
    const size_t record_bytes = plan.async_rb;
    if(expected_class != c_idx || rb != record_bytes) {
        gizmo_request_controlled_stop(90009004, "transport ghost send did not match preposted receives",
                                      __FILE__, __LINE__, __FUNCTION__);
        local_aborted = 1;
    }
    const bool use_send_pin = (!local_aborted && plan.async_send_pin_ready
                               && wire.pin_xpmem_send != nullptr);
    const size_t send_pin_bytes = use_send_pin ? plan.async_send_pin_bytes : 0;
    plan.async_send_pin_ready = 0;
    plan.async_send_pin_alloc = 0;
    /* The producer fences its default execution stream before handing the
     * packed sends to MPI. That also retires the previous unpack. */
    if(!local_aborted) {ghost_plan_device_recv_fenced();}
    const int n_peers = (int)plan.peers.size();
    const auto &soff = plan.send_peer_off[c_idx];
    const int tot_send = soff[(size_t)n_peers];
    MPI_Request *reqs = wire.reqs.data();
    int n_req = plan.async_n_recv_req;
    if(tot_send > 0) {
        static char abort_dummy_byte = 0;
        for(int p = 0; p < n_peers; p++) {
            const int ns = soff[(size_t)p + 1] - soff[(size_t)p];
            if(ns > 0) {
                const int nbytes = local_aborted ? 0 : (int)((size_t)ns * record_bytes);
                const bool peer_pin = (use_send_pin && plan.async_send_pin_off[(size_t)p] >= 0);
                void *const send_ptr = local_aborted
                    ? (void *)&abort_dummy_byte
                    : (peer_pin ? (void *)(wire.pin_xpmem_send + (size_t)plan.async_send_pin_off[(size_t)p] * record_bytes)
                                : (void *)(wire.d_send_buf + (size_t)soff[(size_t)p] * record_bytes));
                MPI_Isend(send_ptr, nbytes, MPI_BYTE,
                          plan.peers[(size_t)p].peer, tag, MPI_COMM_WORLD, &reqs[n_req++]);
            }
        }
    }
    plan.async_pending       = 1;
    plan.async_n_req         = n_req;
    plan.async_local_aborted = local_aborted ? 1 : 0;
    plan.async_testall_complete = 0;
    if(record_tsub_diag) {
        g_tsub_diag_async_ok++;
        g_tsub_diag_async_send_bytes += (unsigned long long)((size_t)tot_send * record_bytes);
        g_tsub_diag_async_xpmem_bytes += (unsigned long long)send_pin_bytes;
        g_tsub_diag_async_post_s += timediff(post_t0, my_second());
    }
    return 1;
}

static void gx_plan_progress_async_impl(GhostStridePlan &plan, GhostPlanBuffers &wire)
{
    if(!plan.async_pending || plan.async_n_req <= 0
       || plan.async_testall_complete) {return;}
    int flag = 0;
    MPI_Testall(plan.async_n_req, wire.reqs.data(), &flag,
                wire.statuses.data());
    if(flag) {plan.async_testall_complete = 1;}
}

using GhostStrideUnpackOnExecFn = int (*)(const Kokkos::DefaultExecutionSpace &exec,
                                          const int *d_slots, const char *d_buf, int n,
                                          size_t rb, const int *h_slots, int class_idx, void *ctx);

static int gx_plan_finish_async_on_exec_impl(const Kokkos::DefaultExecutionSpace &exec,
                                             GhostStridePlan &plan, GhostPlanBuffers &wire,
                                             const struct ghost_compact_record *rec,
                                             bool record_tsub_diag,
                                             GhostStrideUnpackOnExecFn unpack_fn,
                                             void *unpack_ctx)
{
    if(plan.async_prepared) {
        (void)gx_plan_begin_async_impl(plan, wire, plan.async_c_idx, plan.async_rb, 1, record_tsub_diag);
    }
    if(!plan.async_pending) {return 0;}
    const GxMpiBufferUse wire_use;
    const int c_idx          = plan.async_c_idx;
    const size_t rb          = plan.async_rb;
    const int n_req          = plan.async_n_req;
    const int n_recv_req     = plan.async_n_recv_req;
    const int tot_recv       = plan.async_tot_recv;
    const int testall_complete = plan.async_testall_complete;
    char *const recv_buf     = plan.async_recv_buf;
    const int recv_slot_idx  = plan.async_recv_slot;
    const bool recv_hybrid   = (plan.async_recv_hybrid != 0);
    char *const recv_pin_buf = plan.async_recv_pin_buf;
    const bool local_aborted = (plan.async_local_aborted != 0)
                            || (gizmo_controlled_stop_local_reason() != NULL);
    plan.async_pending       = 0;
    plan.async_n_req         = 0;
    plan.async_n_recv_req    = 0;
    plan.async_tot_recv      = 0;
    plan.async_recv_slot     = -1;
    plan.async_recv_hybrid   = 0;
    plan.async_recv_pin_buf  = nullptr;
    plan.async_local_aborted = 0;
    plan.async_testall_complete = 0;

    MPI_Request *reqs     = wire.reqs.data();
    MPI_Status  *statuses = wire.statuses.data();
    const double waitall_t0 = my_second();
    if(n_req > 0 && !testall_complete) {MPI_Waitall(n_req, reqs, statuses);}
    if(record_tsub_diag) {g_tsub_diag_waitall_s += timediff(waitall_t0, my_second());}
    const double unpack_t0 = my_second();
    auto finish_unpack_diag = [&]() {if(record_tsub_diag) {g_tsub_diag_unpack_s += timediff(unpack_t0, my_second());}};
    bool peer_aborted = false;
    const auto &roff = plan.recv_peer_off[c_idx];
    for(size_t p = 0, r = 0; p + 1 < roff.size() && r < (size_t)n_recv_req; p++) {
        const int nr = roff[p + 1] - roff[p];
        if(nr == 0) {continue;}
        int got_bytes = 0;
        MPI_Get_count(&statuses[r++], MPI_BYTE, &got_bytes);
        if(got_bytes != (int)((size_t)nr * rb)) {peer_aborted = true;}
    }
    if(local_aborted || peer_aborted) {
        if(peer_aborted && gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(90009004, "gx_plan_finish_async: peer aborted transport exchange",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        finish_unpack_diag();
        return 1;
    }
    if(!rec || tot_recv <= 0) {finish_unpack_diag(); return 1;}
    if(recv_hybrid && recv_pin_buf && !plan.async_recv_runs.empty()) {
        try {
            gx_hybrid_copy_h2d(exec, recv_buf, recv_pin_buf,
                               plan.async_recv_runs);
        } catch(...) {
            int fenced = 0;
            try { exec.fence("gx_plan_finish_async_h2d_rec"); fenced = 1; } catch(...) {}
            if(!fenced) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "gx_plan_finish_async: pinned receive H2D recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009001,
                    "gx_plan_finish_async: pinned receive H2D staging failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            finish_unpack_diag();
            return 1;
        }
    }
    const int *rflat = plan.recv_flat[c_idx].empty() ? nullptr : plan.recv_flat[c_idx].data();
    const int unpacked_dev = unpack_fn
        ? unpack_fn(exec, plan.d_recv_flat[c_idx], recv_buf, tot_recv, rb, rflat, c_idx, unpack_ctx)
        : (rec->unpack_device
           ? rec->unpack_device(plan.d_recv_flat[c_idx], recv_buf, tot_recv, rb, rflat, c_idx)
           : 0);
    if(unpacked_dev) {
        if(!gx_plan_recv_slot_record_on_exec(exec, wire, recv_slot_idx)) {
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009004, "gx_plan_finish_async: recv slot record failed after device unpack",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            finish_unpack_diag();
            return 0;
        }
        finish_unpack_diag();
        return 1;
    }
    if(recv_hybrid && recv_slot_idx >= 0) {
        if(!gx_plan_recv_slot_record_on_exec(exec, wire, recv_slot_idx)) {
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009004, "gx_plan_finish_async: recv slot record failed on hybrid fallback",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            finish_unpack_diag();
            return 0;
        }
    }
    /* Device unpack declined after MPI_Waitall landed into d_recv_buf: stage D2H safely. */
    const size_t recv_bytes = (size_t)tot_recv * rb;
    if(plan.device_maps || !wire.recv_buf || wire.recv_cap < recv_bytes) {
        if((!wire.recv_buf || wire.recv_cap < recv_bytes)
           && !gx_stride_ensure_buf(wire.recv_buf, wire.recv_cap, wire.recv_pinned,
                                    recv_bytes, "gx_plan_async_fb_recv")) {
            gizmo_request_controlled_stop(90009004, "gx_plan_finish_async: host recv fallback alloc failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            finish_unpack_diag();
            return 0;
        }
        if((int)plan.recv_flat[c_idx].size() != tot_recv) {
            try {
                plan.recv_flat[c_idx].resize((size_t)tot_recv);
                if(tot_recv > 0 && !gizmo_gpu_copy_from_device_staged(
                       plan.recv_flat[c_idx].data(), plan.d_recv_flat[c_idx],
                       (size_t)tot_recv * sizeof(int))) {
                    if(gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(90009004, "gx_plan_finish_async: host rflat fallback D2H failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                    finish_unpack_diag();
                    return 0;
                }
            } catch(const std::bad_alloc &) {
                gizmo_request_controlled_stop(90009004, "gx_plan_finish_async: host rflat fallback alloc failed",
                                              __FILE__, __LINE__, __FUNCTION__);
                finish_unpack_diag();
                return 0;
            }
        }
        rflat = plan.recv_flat[c_idx].data();
    }
    char *rbuf = wire.recv_buf;
    if(!gizmo_gpu_copy_from_device_staged(rbuf, recv_buf, recv_bytes)) {
        if(gizmo_controlled_stop_local_reason() == NULL) {
            gizmo_request_controlled_stop(90009004, "gx_plan_finish_async: host recv fallback D2H failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        finish_unpack_diag();
        return 0;
    }
    if(rec->unpack_batch && rec->unpack_batch(rflat, rbuf, tot_recv, rb)) {
        if(tot_recv > 0 && rec->write_field_mask) {particle_arena::note_host_write(rec->write_field_mask);}
        finish_unpack_diag();
        return 1;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, tot_recv))
#endif
    for(int k = 0; k < tot_recv; k++) {rec->unpack(rflat[k], rbuf + (size_t)k * rb);}
    if(tot_recv > 0 && rec->write_field_mask) {particle_arena::note_host_write(rec->write_field_mask);}
    ghost_refresh_make_device_visible(NumPart_before_ghost, NumGhostParticles);
    finish_unpack_diag();
    return 1;
}

int ghost_refresh_stride_plan_async_prepare_send(int max_class, size_t rb,
                                                 const int **d_send_slots_out, char **d_send_buf_out,
                                                 int *tot_send_out)
{
    const int c_idx = (max_class < 0) ? 0 : ((max_class >= g_stride_plan.n_classes) ? (g_stride_plan.n_classes - 1) : max_class);
    return gx_plan_async_prepare_send_impl(g_stride_plan, g_stride_bufs, 0, c_idx, c_idx, 27400, rb,
                                           /*record_tsub_diag=*/true,
                                           d_send_slots_out, d_send_buf_out, tot_send_out);
}

int ghost_refresh_stride_plan_async_stage_send_enqueue_on_exec(const Kokkos::DefaultExecutionSpace &exec,
                                                               int max_class, size_t rb)
{
    const int expected_class = IMAX(0, IMIN(max_class, g_stride_plan.n_classes - 1));
    return gx_plan_async_stage_send_enqueue_on_exec_impl(exec, g_stride_plan, g_stride_bufs, expected_class, rb);
}

int ghost_refresh_stride_plan_async_stage_send_enqueue(int max_class, size_t rb)
{
    const int expected_class = IMAX(0, IMIN(max_class, g_stride_plan.n_classes - 1));
    return gx_plan_async_stage_send_enqueue_impl(g_stride_plan, g_stride_bufs, expected_class, rb);
}

static int gx_plan_async_pack_stage_fence_impl(GhostStridePlan &plan, GhostPlanBuffers &wire,
                                               const struct ghost_compact_record *rec,
                                               int expected_class, size_t rb,
                                               const int *d_send_slots, char *d_send_buf,
                                               int tot_send, int *aborted_out)
{
    int pack_aborted = (gizmo_controlled_stop_local_reason() != NULL) ? 1 : 0;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    if(!pack_aborted && rec != nullptr && rec->pack_device != nullptr) {
        try {
            {
                const GxPackFenceDeferScope defer_fence(true);
                if(tot_send > 0) {
                    const int prc = rec->pack_device(d_send_slots, d_send_buf, tot_send, rb);
                    if(prc <= 0) {
                        pack_aborted = 1;
                        if(prc < 0 && gizmo_controlled_stop_local_reason() == NULL) {
                            gizmo_request_controlled_stop(90009001,
                                "ghost_exchange: async plan device pack failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                    } else {
                        (void)gx_plan_async_stage_send_enqueue_impl(plan, wire, expected_class, rb);
                    }
                }
            }
            Kokkos::DefaultExecutionSpace exec;
            const bool need_fence = (tot_send > 0) || pack_aborted
                || (rec->on_pack_fenced != nullptr) || (g_gx_deferred_pack_fn != nullptr)
                || ghost_plan_device_recv_any_in_use();
            if(need_fence) {
                exec.fence("gx_plan_async_pack");
            }
            if(pack_aborted) {
                (void)gx_pack_finish_deferred_after_fence();
            } else {
                auto async_restage = [&]() -> bool {
                    try {
                        if(tot_send > 0) {
                            (void)gx_plan_async_stage_send_enqueue_impl(plan, wire, expected_class, rb);
                        }
                        exec.fence("gx_plan_async_repack");
                        return true;
                    } catch(...) {
                        int fenced = 0;
                        (void)gx_stride_fence_device_safe(fenced);
                        return false;
                    }
                };
                if(!gx_invoke_pack_completion_hook(
                       *rec, tot_send > 0 ? d_send_slots : nullptr,
                       tot_send > 0 ? d_send_buf : nullptr, tot_send, rb, async_restage)
                   || gizmo_gpu_check_last_error("gx_plan_async_pack", tot_send, 0) != 0) {
                    pack_aborted = 1;
                }
            }
        } catch(...) {
            pack_aborted = 1;
            try { Kokkos::fence("gx_plan_async_pack_rec"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "ghost_exchange: async plan pack recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            (void)gx_pack_finish_deferred_after_fence();
            if(gizmo_controlled_stop_local_reason() == NULL) {
                gizmo_request_controlled_stop(90009001,
                    "ghost_exchange: async plan pack exception",
                    __FILE__, __LINE__, __FUNCTION__);
            }
        }
    } else {
        pack_aborted = 1;
        try {
            Kokkos::DefaultExecutionSpace exec;
            exec.fence("gx_plan_async_pack");
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "ghost_exchange: async plan abort fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
    }
    if(gizmo_controlled_stop_local_reason() != NULL) {pack_aborted = 1;}
#else
    (void)plan; (void)wire; (void)rec; (void)expected_class; (void)rb;
    (void)d_send_slots; (void)d_send_buf; (void)tot_send;
    pack_aborted = 1;
#endif
    if(aborted_out) {*aborted_out = pack_aborted;}
    return (pack_aborted == 0) ? 1 : 0;
}

int ghost_refresh_stride_plan_async_pack_stage_fence(const struct ghost_compact_record *rec, int max_class,
                                                     size_t rb, const int *d_send_slots, char *d_send_buf,
                                                     int tot_send, int *aborted_out)
{
    const int expected_class = IMAX(0, IMIN(max_class, g_stride_plan.n_classes - 1));
    return gx_plan_async_pack_stage_fence_impl(g_stride_plan, g_stride_bufs, rec, expected_class, rb,
                                               d_send_slots, d_send_buf, tot_send, aborted_out);
}

int ghost_refresh_stride_plan_begin_async(int max_class, size_t rb, int local_aborted)
{
    const int expected_class = IMAX(0, IMIN(max_class, g_stride_plan.n_classes - 1));
    return gx_plan_begin_async_impl(g_stride_plan, g_stride_bufs, expected_class, rb, local_aborted,
                                    /*record_tsub_diag=*/true);
}

void ghost_refresh_stride_plan_progress_async(void)
{
    gx_plan_progress_async_impl(g_stride_plan, g_stride_bufs);
}

int ghost_refresh_stride_plan_has_pending_async(void)
{
    return g_stride_plan.async_prepared || g_stride_plan.async_pending;
}

int ghost_refresh_stride_plan_finish_async_on_exec(const Kokkos::DefaultExecutionSpace &exec,
                                                   const struct ghost_compact_record *rec,
                                                   GhostStrideUnpackOnExecFn unpack_fn,
                                                   void *unpack_ctx)
{
    return gx_plan_finish_async_on_exec_impl(exec, g_stride_plan, g_stride_bufs, rec,
                                             /*record_tsub_diag=*/true, unpack_fn, unpack_ctx);
}

int ghost_refresh_stride_plan_finish_async(const struct ghost_compact_record *rec)
{
    return gx_plan_finish_async_on_exec_impl(Kokkos::DefaultExecutionSpace(), g_stride_plan, g_stride_bufs, rec,
                                             /*record_tsub_diag=*/true, nullptr, nullptr);
}

int ghost_corridor_plan_async_prepare_send(int range_id, size_t rb,
                                           const int **d_send_slots_out, char **d_send_buf_out,
                                           int *tot_send_out)
{
    int lo = 0, hi = 2;
    if(!gx_corridor_range_bounds(range_id, lo, hi)) {
        if(d_send_slots_out) {*d_send_slots_out = nullptr;}
        if(d_send_buf_out)   {*d_send_buf_out   = nullptr;}
        if(tot_send_out)     {*tot_send_out     = 0;}
        return 0;
    }
    return gx_plan_async_prepare_send_impl(g_corridor_plan, g_corridor_bufs, lo, hi, range_id, 27464, rb,
                                           /*record_tsub_diag=*/true,
                                           d_send_slots_out, d_send_buf_out, tot_send_out);
}

int ghost_corridor_plan_async_stage_send_enqueue(int range_id, size_t rb)
{
    int lo = 0, hi = 2;
    if(!gx_corridor_range_bounds(range_id, lo, hi)) {return 0;}
    return gx_plan_async_stage_send_enqueue_impl(g_corridor_plan, g_corridor_bufs, range_id, rb);
}

int ghost_corridor_plan_async_pack_stage_fence(const struct ghost_compact_record *rec, int range_id,
                                               size_t rb, const int *d_send_slots, char *d_send_buf,
                                               int tot_send, int *aborted_out)
{
    int lo = 0, hi = 2;
    if(!gx_corridor_range_bounds(range_id, lo, hi)) {
        if(aborted_out) {*aborted_out = 1;}
        return 0;
    }
    return gx_plan_async_pack_stage_fence_impl(g_corridor_plan, g_corridor_bufs, rec, range_id, rb,
                                               d_send_slots, d_send_buf, tot_send, aborted_out);
}

int ghost_corridor_plan_begin_async(int range_id, size_t rb, int local_aborted)
{
    int lo = 0, hi = 2;
    if(!gx_corridor_range_bounds(range_id, lo, hi)) {return 0;}
    return gx_plan_begin_async_impl(g_corridor_plan, g_corridor_bufs, range_id, rb, local_aborted,
                                    /*record_tsub_diag=*/true);
}

int ghost_corridor_plan_finish_async(const struct ghost_compact_record *rec)
{
    return gx_plan_finish_async_on_exec_impl(Kokkos::DefaultExecutionSpace(), g_corridor_plan,
                                             g_corridor_bufs, rec, /*record_tsub_diag=*/true,
                                             nullptr, nullptr);
}

void ghost_refresh_stride_plan_print_diag(unsigned long long topo_calls,
                                          unsigned long long topo_smooth_rounds)
{
    if(ThisTask != 0 || All.NumCurrentTiStep <= 0 || All.NumCurrentTiStep % 100 != 0) {return;}
    printf("..tsub_diag (rank0, cum): async_ok=%llu async_dec=%llu sync=%llu sync_s=%.3fs async_post_s=%.3fs wait=%.3fs unpack=%.3fs avg_kb=%.2f xpmem_GB=%.3f | topo_calls=%llu smooth_rounds=%llu\n",
           g_tsub_diag_async_ok, g_tsub_diag_async_decline, g_tsub_diag_sync_calls,
           g_tsub_diag_sync_s, g_tsub_diag_async_post_s, g_tsub_diag_waitall_s, g_tsub_diag_unpack_s,
           (double)g_tsub_diag_async_send_bytes / (double)(g_tsub_diag_async_ok ? g_tsub_diag_async_ok : 1ULL) / 1024.0,
           (double)g_tsub_diag_async_xpmem_bytes * 1e-9,
           topo_calls, topo_smooth_rounds);
    fflush(stdout);
}

/* Import-epoch accessor (see g_ghost_provenance_epoch): read by the hydro
   corridor, which fast-paths a value-refresh only when the live pool's epoch
   matches the one its published CSR was built from. */
unsigned long long ghost_provenance_epoch(void) { return g_ghost_provenance_epoch; }

/* Accessors for ghost provenance data — used by ghost_writeback.cc */
/* True iff a ghost import is live (pool materialized, between import and cleanup).
   Distinguishes "live pool with zero ghosts" from "no pool" — callers must not
   infer liveness from ghost_get_num_ghosts(), which returns 0 in both states.
   Used by the neighbor-loop runner to enforce the caller-owned-pool contract
   for external-CSR consumers (see neighbor_loop_runner.h). */
int ghost_pool_is_live(void) { return (NumPart_before_ghost >= 0) ? 1 : 0; }

int ghost_require_no_live_pool_for_layout_change(const char *who)
{
    /* Drain any in-flight async wakeup writeback before local particle slots can move. */
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
    if(NumPart_before_ghost < 0) {
        if(who && strcmp(who, "rearrange_particle_sequence") == 0) {particle_arena::layout_drain(who);}
        return 0;
    }
    char msg[256];
    snprintf(msg, sizeof(msg), "%s would add, remove or reorder local particles while a ghost pool is live "
             "(local %d, NumPart %d, ghosts %d): imported ghosts occupy the slots past the local particles",
             who ? who : "?", NumPart_before_ghost, NumPart, NumGhostParticles);
    printf("%s (task %d)\n", msg, ThisTask); fflush(stdout);
    gizmo_request_controlled_stop(7314, msg, __FILE__, __LINE__, __FUNCTION__);
    return 1;
}
int ghost_get_num_ghosts(void) { return NumGhostParticles; }
int ghost_get_send_home_count(void)
{
    return (NumPart_before_ghost >= 0 && ghost_send_home_count > 0) ? ghost_send_home_count : 0;
}
const int *ghost_get_send_home_idx_device(int *count_out)
{
    if(NumPart_before_ghost < 0 || ghost_send_home_count <= 0 || !g_ghost_send_home_dev) {
        if(count_out) {*count_out = 0;}
        return nullptr;
    }
    if(count_out) {*count_out = ghost_send_home_count;}
    return g_ghost_send_home_dev;
}
const unsigned char *ghost_send_home_device_bitmap(int n_gas, int *span_out)
{
    if(span_out) {*span_out = 0;}
    if(NumPart_before_ghost < 0 || ghost_send_home_count <= 0 || !g_ghost_send_home_dev
       || n_gas <= 0 || gizmo_gpu_is_host_backend()) {
        return nullptr;
    }
    if(g_ghost_send_home_dev_bmp && g_ghost_send_home_dev_bmp_epoch == g_ghost_provenance_epoch
       && g_ghost_send_home_dev_bmp_span >= n_gas) {
        if(span_out) {*span_out = g_ghost_send_home_dev_bmp_span;}
        return g_ghost_send_home_dev_bmp;
    }
    if(!g_ghost_send_home_dev_bmp || g_ghost_send_home_dev_bmp_cap < n_gas) {
        const size_t need_b = (size_t)n_gas * sizeof(unsigned char);
        if(!gizmo_device_has_room(need_b, 0.5)) {return nullptr;}
        if(g_ghost_send_home_dev_bmp) {
            int fenced = 0;
            if(!gx_stride_fence_device_safe(fenced)) {return nullptr;}
            gizmo_gpu_free_device_unfenced(g_ghost_send_home_dev_bmp);
            g_ghost_send_home_dev_bmp = nullptr;
            g_ghost_send_home_dev_bmp_cap = 0;
            g_ghost_send_home_dev_bmp_span = 0;
            g_ghost_send_home_dev_bmp_epoch = 0;
        }
        g_ghost_send_home_dev_bmp = (unsigned char *)gizmo_gpu_alloc_device(need_b, "gx_send_home_bmp_d");
        if(!g_ghost_send_home_dev_bmp) {return nullptr;}
        g_ghost_send_home_dev_bmp_cap = n_gas;
    }
    unsigned char *d_bmp = g_ghost_send_home_dev_bmp;
    const int *d_send = g_ghost_send_home_dev;
    const int n_send = ghost_send_home_count;
    try {
        const Kokkos::DefaultExecutionSpace exec;
        using DevU8 = Kokkos::View<unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        Kokkos::deep_copy(exec, DevU8(d_bmp, (size_t)n_gas), (unsigned char)0);
        Kokkos::parallel_for("gx_send_home_bmp_fill", Kokkos::RangePolicy<>(exec, 0, n_send),
            KOKKOS_LAMBDA(const int k) {
                const int s = d_send[k];
                if(s >= 0 && s < n_gas) {d_bmp[s] = (unsigned char)1;}
            });
    } catch(...) {
        int fenced = 0;
        (void)gx_stride_fence_device_safe(fenced);
        return nullptr;
    }
    g_ghost_send_home_dev_bmp_epoch = g_ghost_provenance_epoch;
    g_ghost_send_home_dev_bmp_span = n_gas;
    if(span_out) {*span_out = n_gas;}
    return g_ghost_send_home_dev_bmp;
}
const int *ghost_get_send_home_idx(int *count_out)
{
    if(NumPart_before_ghost < 0 || ghost_send_home_count <= 0 || !gx_materialize_send_slots() || ghost_send_home_idx == NULL) {
        if(count_out) {*count_out = 0;}
        return NULL;
    }
    if(count_out) {*count_out = ghost_send_home_count;}
    return ghost_send_home_idx;
}
int ghost_send_home_lookup_status(int max_cold_send)
{
    if(NumPart_before_ghost < 0 || ghost_send_home_count <= 0 ||
       (!ghost_send_home_idx && !g_ghost_send_home_dev)) {return 0;}
    if(!ghost_send_home_set.built) {
        if(max_cold_send > 0 && ghost_send_home_count > max_cold_send) {return -1;}
        if(!gx_materialize_send_slots()) {return -1;}
        ghost_send_set_build(&ghost_send_home_set, ghost_send_home_idx, ghost_send_home_count);
    }
    if(ghost_send_home_set.failed) {return -1;}
    if(ghost_send_home_set.ht != NULL || ghost_send_home_set.n_sorted > 0) {return 1;}
    return 0;
}
int ghost_send_home_contains(int idx)
{
    if(idx < 0 || NumPart_before_ghost < 0) {return 0;}
    if(ghost_send_home_set.ht != NULL) {
        const int *ht = ghost_send_home_set.ht;
        const uint32_t mask = ghost_send_home_set.ht_mask;
        uint32_t h = gizmo_hash_slot_u32(idx) & mask;
        for(int p = 0; p < GHOST_SEND_HT_MAX_PROBE && ht[h] != -1; p++) {
            if(ht[h] == idx) {return 1;}
            h = (h + 1u) & mask;
        }
        return 0;
    }
    if(ghost_send_home_set.sorted != NULL && ghost_send_home_set.n_sorted > 0) {
        return std::binary_search(ghost_send_home_set.sorted,
                                  ghost_send_home_set.sorted + ghost_send_home_set.n_sorted,
                                  idx) ? 1 : 0;
    }
    return 0;
}
int ghost_get_epoch_high_water(void)
{
    return (GhostPreviousEpochHighWater > GhostEpochHighWater) ? GhostPreviousEpochHighWater
                                                               : GhostEpochHighWater;
}
void ghost_reset_epoch_high_water(void)
{
    GhostPreviousEpochHighWater = GhostEpochHighWater;
    GhostEpochHighWater = 0;
}
int ghost_get_num_local(void)  { return (NumPart_before_ghost >= 0) ? NumPart_before_ghost : NumPart; }
int *ghost_get_home_rank(void)
{
    if(int *map = __atomic_load_n(&ghost_home_rank_map, __ATOMIC_ACQUIRE)) {return map;}
    std::lock_guard<std::mutex> lock(g_home_materialize_mutex);
    if(!ghost_home_rank_map && ghost_wb_recv_count) {
        int *map = (int *)malloc((size_t)std::max(1, NumGhostParticles) * sizeof(int));
        if(!map) {
            gizmo_fatal_hard_exit_reviewed(90009004, "ghost provenance: owner rank allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        for(int peer = 0; peer < NTask; ++peer) {
            if(ghost_wb_recv_count[peer] > 0) {
                std::fill_n(map + ghost_wb_recv_disp[peer], ghost_wb_recv_count[peer], peer);
            }
        }
        __atomic_store_n(&ghost_home_rank_map, map, __ATOMIC_RELEASE);
    }
    return ghost_home_rank_map;
}

int *ghost_get_home_index(void)
{
    if(int *map = __atomic_load_n(&ghost_home_index_map, __ATOMIC_ACQUIRE)) {return map;}
    std::lock_guard<std::mutex> lock(g_home_materialize_mutex);
    gx_drain_deferred_unpack_event();
    if(!ghost_home_index_map && ghost_wb_recv_count) {
        int *map = (int *)malloc((size_t)std::max(1, NumGhostParticles) * sizeof(int));
        if(!map) {
            gizmo_fatal_hard_exit_reviewed(90009004, "ghost provenance: owner index allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        if(NumGhostParticles > 0) {
            const int *device = ghost_get_home_index_device();
            if(!device) {
                free(map);
                gizmo_fatal_hard_exit_reviewed(90009004, "ghost provenance: owner index unavailable on host or device",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            const size_t bytes = (size_t)NumGhostParticles * sizeof(int);
            if(!gizmo_gpu_copy_from_device_staged(map, device, bytes)) {
                free(map);
                gizmo_fatal_hard_exit_reviewed(90009004, "ghost provenance: owner index materialization failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
        } else {
            map[0] = 0;
        }
        __atomic_store_n(&ghost_home_index_map, map, __ATOMIC_RELEASE);
    }
    return ghost_home_index_map;
}

void ghost_exchange_note_forward_refresh(double seconds) {g_gx_corridor_diag.forward_s += seconds;}
const int *ghost_get_home_index_device(void)
{
    return (g_ghost_home_dev_epoch != 0 && g_ghost_home_dev_epoch == g_ghost_provenance_epoch) ? g_ghost_home_dev : nullptr;
}
void ghost_exchange_note_reverse_window(int on_window, int rounds, long long bytes)
{
    GxCorridorDiag &d = g_gx_corridor_diag;
    if(ThisTask == 0) {d.reverse_s += MPI_Wtime() - g_reverse_payload_started;}
    if(on_window == 2) {d.rev_inline_ok++;}
    else if(on_window == 1) {d.rev_win_ok++; d.rev_win_rounds += rounds; d.rev_win_bytes += bytes;}
    else {d.rev_fallback++;}
}
int *ghost_get_wb_recv_count(void) { return ghost_wb_recv_count; }
int *ghost_get_wb_recv_disp(void)  { return ghost_wb_recv_disp; }
int *ghost_get_wb_send_count(void) { return ghost_wb_send_count; }
int *ghost_get_wb_send_disp(void)  { return ghost_wb_send_disp; }
