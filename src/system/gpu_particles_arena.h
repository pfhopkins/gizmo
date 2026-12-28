/* Access to the canonical particle and cell arrays and their staging helpers. */

#ifndef GIZMO_GPU_PARTICLES_ARENA_H
#define GIZMO_GPU_PARTICLES_ARENA_H

struct particle_data;
struct gas_cell_data;
struct DriftKickTableView;

#include <stddef.h>  /* size_t */

#ifdef __cplusplus
extern "C" {
#endif

enum { GIZMO_LET_WINDOW_BYTES = 64 * 1024 * 1024 };
/* Optional larger GPU-direct slab size for LET when collective HBM admission agrees
 * (slabs 0..1 at 128 MiB; slab 2 stays 64 MiB; GIZMO_LET_WINDOW_BYTES remains 64 MiB ABI). */
enum { GIZMO_LET_WINDOW_LARGE_BYTES = 128 * 1024 * 1024 };
/* Fixed slabs per side: LET and ghost writeback use the ABI-stable 2-slab view
 * (GizmoLetMpiWindows); domain migration pipelines all 3 slabs (GizmoDomainMpiWindows)
 * from the same shared pool so a receiver holds one whole-slab grant per decode. */
enum { GIZMO_DOMAIN_WINDOW_SLABS = 3 };
struct GizmoLetWindowSlice {int peer, first, end, bytes, offset;};
struct GizmoLetMpiWindows {
    unsigned char *send[2], *recv[2];
};
struct GizmoDomainMpiWindows {
    unsigned char *send[GIZMO_DOMAIN_WINDOW_SLABS], *recv[GIZMO_DOMAIN_WINDOW_SLABS];
};
/* LET, ghost corridor, and domain exchange use these windows serially. Successful allocations live until GPU/MPI shutdown. */
int gizmo_gpu_let_mpi_windows(struct GizmoLetMpiWindows *windows);
int gizmo_gpu_let_mpi_windows_sized(struct GizmoLetMpiWindows *windows, int *window_bytes_out);
int gizmo_gpu_let_mpi_windows_peek(struct GizmoLetMpiWindows *windows);
int gizmo_gpu_domain_mpi_windows(struct GizmoDomainMpiWindows *windows);
int gizmo_gpu_let_hbm_fits(size_t bytes);

/* Bytes the bulk particle arrays may grow to for capacity headroom while staying device-preferred
 * within the per-GCD HBM budget; 0 where storage is not device-preferred (no headroom is taken). */
size_t gizmo_particle_storage_headroom_bytes(void);

/* Bind aliases to the canonical arrays for legacy callers. */
void gpu_particles_arena_acquire(int min_capacity,
                                 struct particle_data *P_host,
                                 struct gas_cell_data *CellP_host);

/* Mark the arena stale without freeing. The next acquire() will re-memcpy
 * host data. Call from: domain decomp completion, merge_split after NumPart
 * change, ghost-exchange host-side writeback. */
void gpu_particles_arena_invalidate(void);

/* Contract API for mirror-update call sites.
 *
 * A wrapper whose host postloop mutates P/CellP fields after the GPU kernel
 * returns has two options to keep the arena coherent:
 *   (a) gpu_particles_arena_invalidate()  — defensive; forces next acquire
 *       to slow-path memcpy the full N entries.
 *   (b) Mirror the same writes into the arena (write to BOTH P_host[i].field
 *       and arena_P[i].field), then call this function.  Asserts that arena
 *       now holds host-equivalent data for all touched fields/indices; the
 *       next acquire fast-paths.
 *
 * Optional GIZMO_GPU_ARENA_DEBUG=1 env var enables a byte-compare guard on
 * the next acquire that aborts if the (b) contract was violated, naming the
 * most recent site that asserted clean. Use during development of every new
 * mirror-update site, then disable for production runs. */
void gpu_particles_arena_mark_clean_after_scatter(const char *site);

/* Post-full-host-drift coherence point.
 *
 * Used by move_particles() (and any future full-N host mutator) to refresh
 * arena from current host state and mark clean, replacing the prior
 * invalidate-then-let-the-next-acquire-slow-path pattern. Costs one full
 * memcpy here, but unlocks fast-path acquires in all subsequent wrappers
 * for the rest of the step (when combined with wrappers that also
 * mark_clean instead of invalidating defensively).
 *
 * Behavior:
 *   - If arena exists with capacity >= min_capacity: memcpy host->arena,
 *     set arena_valid_=1, record memcpy site for diagnostics.
 *   - Otherwise: fall back to invalidate (next acquire will allocate).
 *
 * site: caller tag for diagnostic output (e.g. "move_particles_post_drift").
 */
void gpu_particles_arena_refresh_from_host(int min_capacity,
                                           struct particle_data *P_host,
                                           struct gas_cell_data *CellP_host,
                                           const char *site);

/* DIAGNOSTIC: tag the upcoming acquire with a short descriptive string so
 * that GIZMO_GPU_ARENA_DEBUG mismatch messages identify the call site. */
void gpu_particles_arena_set_site(const char *site);

/* Consume the moment-refresh stamp for the LET exchange of this build attempt. */
int gpu_particles_arena_take_let_moment_refresh(void);

/* Compact staging for batched device work over a subset of particles.
 *
 * Used by any loop that runs whole-struct per-particle physics on the device for a
 * subset of the particles: gather the subset into compact buffers, run one kernel
 * over them, scatter the results back. Buffers are acquired once per call, outside
 * the batch loop, and released at the end of it.
 *
 * Why plain host memory and explicit device memory, rather than the SharedSpace the
 * arena above uses. Two measured reasons:
 *   - The host is the cheap reader of P and CellP: their pages sit host-resident
 *     precisely because the host touches them constantly, so a host-side gather reads
 *     them from the side they live on, while a device kernel reading them directly
 *     crosses the fabric.
 *   - On ROCm, any bulk copy whose SOURCE is managed memory takes a pathological path
 *     in the runtime, whereas a copy out of ordinary host memory does not.
 * The choice is therefore about placement, not about the memory space as such: a
 * private SharedSpace buffer performs well, an aliased long-lived one does not.
 *
 * Footprint while a call holds them: capacity * (sizeof(particle_data) +
 * sizeof(gas_cell_data)) for the host copy and again for the device copy -- both
 * copies, not one. At the 32768 batch cap that is about 202 MB per rank, which is why
 * they are not kept resident between calls: the measured allocate-and-free cost is a
 * small fraction of a second across a whole run, so holding the memory buys almost
 * nothing and costs it on every rank at once.
 *
 * CellP holds only All.MaxPartGas entries while an index list may run over every
 * particle type, so a cell is staged only for the gas subset. `cell` may be null when
 * the run has no gas at all -- a legal configuration that allocates no gas cell
 * storage -- and staging then proceeds with gas_count == 0; gas slots with a null
 * `cell` are refused instead. The gather partitions
 * the slots so gas comes first and reports how many there are: slot j always has a
 * particle, and has a cell exactly while j < gas_count -- the same condition every
 * cell access in the drift and cooling bodies is already guarded by. */
struct ParticleStagingBatch
{
    struct particle_data *host_P;
    struct gas_cell_data *host_Cell;
    struct particle_data *dev_P;
    struct gas_cell_data *dev_Cell;
    int *index;      /* particle index of each staged slot, gas slots first */
    int  capacity;
    int  count;      /* slots filled by the last gather */
    int  gas_count;  /* slots [0, gas_count) have a valid cell */
};

/* Obtain buffers for at least `capacity` slots. Zero-initialise the batch before the
 * first call -- `struct ParticleStagingBatch batch = {};` -- after which acquire and
 * release may be called in any order and any number of times: acquire releases
 * whatever the batch already held, so re-acquiring cannot strand the old buffers.
 *
 * Returns 0 if the memory could not be had. What the caller does then is its own
 * decision and the two existing callers differ: a drift MUST fall back to its host
 * loop, because skipping it leaves particles at the wrong position, whereas cooling
 * treats it as "no cooling on this rank" and carries on. The helper does not impose
 * either policy. */
int particle_staging_acquire(struct ParticleStagingBatch *batch, int capacity);

/* Release them. A zero-initialised or already-released batch is left alone. */
void particle_staging_release(struct ParticleStagingBatch *batch);
int  particle_staging_pool_trim_if_idle(void);
int  hydro_substep_dev_pool_trim_if_idle(void);
int  nlr_mode_a_hbm_mirror_trim_if_idle(void);
int  transport_substep_kick_pool_trim_if_idle(void);
int  transport_substep_geom_pool_trim_if_idle(void);
int  gpu_let_install_ring_trim_if_idle(void);
int  gpu_ngb_build_scratch_trim_if_idle(void);
int  gpu_pm_pool_trim_if_idle(void);
int  density_active_scratch_pool_trim_if_idle(void);
int  gx_device_receiver_pool_trim_if_idle(void);
int  star_direct_gravity_gpu_trim_if_idle(void);
int  gpu_domain_trim_if_idle(void);
int  gpu_hmax_gather_trim_if_idle(void);
int  density_gpu_pools_trim_if_idle(void);
int  gx_device_receiver_trim_if_idle(void);
int  ghost_device_staging_trim_if_idle(void);

/* Release the persistent pinned particle-staging pool before Kokkos::finalize(). */
void particle_staging_pool_release(void);

/* Gather pp[idx[0..n)] (and the cells of the gas among them) into the compact buffers
 * and copy them to the device. The particle arrays are passed in rather than taken
 * from the globals: this helper exists to move work into a different index space, and
 * a helper that silently reached for P[]/CellP[] would be the very confusion it is
 * meant to prevent.
 *
 * Threaded: the indices are distinct, so the fill has no write collisions.
 *
 * Returns 1 when the batch is staged and 0 when it refused, which happens only if the
 * caller asks to stage more elements than it acquired slots for -- a programming
 * error, so the refusal also requests a controlled stop. On a refusal NOTHING is
 * staged and `count` is zero: a partial gather would leave the caller running its
 * kernel over slots that were never written, and scattering back through indices that
 * were never written, which is an out-of-bounds write and not merely a wrong answer.
 * Callers must check, and must drive their own loops off `batch->count`. */
int particle_staging_gather(struct ParticleStagingBatch *batch, const int *idx, int n,
                            struct particle_data *pp, struct gas_cell_data *cell);

/* Copy the compact buffers back from the device and scatter them into the same arrays
 * the gather read. Threaded for the same reason. Returns 1 on confirmed completion
 * and unpack, 0 on transfer refusal after confirming device quiescence (requests a
 * controlled stop). A fence failure where completion is unknown exits fail-fast. */
int  particle_staging_scatter(struct ParticleStagingBatch *batch,
                              struct particle_data *pp, struct gas_cell_data *cell);

/* Split host/async-DMA staging helpers for double-buffered host-GPU pipelining (reuses the
 * primary batch's single device allocation with a second pinned host buffer, zero extra HBM).
 * Requires primary's host buffers to be pinned; retained across calls only up to an explicit
 * pinned-memory budget. h2d_async/d2h_async return 1 on success, 0 if submission threw. */
int  particle_staging_acquire_host_partner(const struct ParticleStagingBatch *primary,
                                           int capacity,
                                           struct ParticleStagingBatch *partner);
void particle_staging_release_host_partner(struct ParticleStagingBatch *partner);
int  particle_staging_pack_host(struct ParticleStagingBatch *batch, const int *idx, int n,
                                struct particle_data *pp, struct gas_cell_data *cell);
int  particle_staging_h2d_async(struct ParticleStagingBatch *batch);
int  particle_staging_d2h_async(struct ParticleStagingBatch *batch);
void particle_staging_unpack_host(struct ParticleStagingBatch *batch,
                                  struct particle_data *pp, struct gas_cell_data *cell);

/* Device-visible mirror of the drift and gravitational-kick tables.
 *
 * The interpolator in core/timestep_functions.h reads the tables through a view of
 * plain pointers, so a device kernel needs the table bytes somewhere it can read.
 * Without relocatable device code a device symbol cannot be shared between
 * translation units, so the storage is per-TU: each caller keeps its own pointer and
 * passes it here, and this owns the allocate-and-fill policy so the two device drift
 * paths cannot drift apart in how they build the view.
 *
 * The refresh is unconditional by design: init() runs before init_drift_table() in
 * begrun, so a device drift issued during startup would otherwise cache the
 * still-zeroed tables and never recover. Two tables of DRIFT_TABLE_LENGTH doubles is
 * 16 KB, which is in the noise next to the work it serves.
 *
 * On a non-cosmological run the tables are never built and never read: nothing is
 * allocated, and the view selects the elapsed-time branch of the interpolator.
 *
 * `storage` is the caller's own pointer, zero-initialised before first use and left
 * owned by the caller. Returns nonzero if the mirror could not be provided, in which
 * case the caller must not launch. Allocation failure requests a controlled stop
 * only when stop_on_oom is true. */
int drift_kick_table_mirror_refresh(double **storage, struct DriftKickTableView *view, bool stop_on_oom = true);

/* Free all SharedSpace storage. Called at shutdown. */
void gpu_particles_arena_release(void);

/* UVM-canonical particles: backing-storage allocator for P[] and CellP[].
 * Allocates `nbytes` of Kokkos::SharedSpace memory (CudaUVMSpace on GH200,
 * HIPManagedSpace on AMD).  Zeros the buffer so callers see the same
 * implicit-zero behavior they got from mymalloc.  Returns NULL on failure.
 * Called once at startup from system/allocate.cc; the returned pointer
 * persists until process exit.  This wrapper exists so allocate.cc — which
 * is compiled as a host (non-CUDA) TU — does not have to include
 * <Kokkos_Core.hpp> directly.
 *
 * `particle_arena_bytes` is the total per-rank size of the bulk particle record arrays
 * (P plus CellP) that this buffer belongs to, or 0 for a buffer that is not one of them.
 * It selects the placement policy for the managed pages; see the policy block in
 * gpu_particles_arena.cc for what is chosen and why. Passing 0 leaves the allocation with
 * whatever placement the runtime would give it. */
void *gpu_particles_uvm_alloc(size_t nbytes, const char *label, size_t particle_arena_bytes);
/* Variant that zeroes only [zero_from, nbytes) when explicit zeroing is needed (e.g. during
 * resize_migrate_uvm, which immediately copies [0, zero_from) from the old buffer). On
 * GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY bulk buffers, preserves demand-zeroed mmap untouched. */
void *gpu_particles_uvm_alloc_zero_tail(size_t nbytes, size_t zero_from, const char *label, size_t particle_arena_bytes);

/* Release a buffer from gpu_particles_uvm_alloc. Paired with it so a capacity change can hold
 * the old and the new buffer at once and roll back cleanly. NULL is a no-op. */
void gpu_particles_uvm_free(void *ptr);

/* Copy `nbytes` between two live buffers from gpu_particles_uvm_alloc on the GPU when both are
 * confirmed device-preferred on a discrete GPU (full HBM bandwidth instead of host XNACK copy).
 * Returns 1 if the device completed the copy, 0 if the caller should run its host copy. */
int gpu_particles_uvm_copy_bytes(void *dst, const void *src, size_t nbytes);

/* Accessors. Return NULL / 0 when arena is not currently held. */
struct particle_data *gpu_particles_arena_P(void);
struct gas_cell_data *gpu_particles_arena_CellP(void);
int gpu_particles_arena_capacity(void);
int gpu_particles_arena_valid(void);
int gizmo_gpu_memory_is_host_coherent(void);

/* Live-range async prefetch to device HBM on discrete HIP after bulk host writes. */
void gpu_particles_arena_prefetch_range_to_device(int start, int count, int include_cellp);
void gpu_particles_arena_prefetch_ranges_both(int p_start, int p_count, int gas_start, int gas_count);
void gpu_particles_arena_prefetch_to_device(void);
void gpu_particles_arena_prefetch_after_rearrange(int device_only_append);

#ifdef __cplusplus
}

/* Domain receive slots can contain two disjoint particle ranges. */
void gpu_particles_arena_prefetch_ranges_both(int p_start, int p_count, int gas_start, int gas_count,
                                            int other_start, int other_count);
#endif


#ifdef __cplusplus
#include <cstddef>
#include <cstdint>

namespace particle_arena {

enum FieldGroup : std::uint8_t {
    FG_GEOM, FG_TIMEBIN, FG_HYDRO_PRIM, FG_GRAD, FG_HYDRO_ACCUM, FG_THERM_COOL, FG_RT, FG_SINK, FG_STELLAR, FG_TIDAL,
    FG_COLD_ALL
};
using FieldMask = std::uint16_t;
constexpr FieldMask fields(FieldGroup group)
{
    return FieldMask{1} << static_cast<unsigned>(group);
}

struct LayoutStamp { std::uint64_t generation; };

struct FieldPublicationStamp {
    LayoutStamp layout;
    std::uint64_t serial;
};

struct Slots {
    const int *ids;  // Null denotes [first, first + count).
    int first;
    int count;
    LayoutStamp layout;
};

enum class Side : std::uint8_t { Host, Device };
enum class Access : std::uint8_t { Read, ReadWrite };
enum class Record : std::uint8_t { Particle, Cell };
enum class HostUse : std::uint8_t { Legacy, Module, Cold };
enum class Residency : std::uint8_t { DeviceCanonical, HostLeased };

struct DevicePhase {
    particle_data *p;
    gas_cell_data *cell;
    LayoutStamp layout;
    FieldMask writes;
    FieldMask reads;
};

struct ConstColumn { const std::byte *data; std::size_t stride; };
struct Column { std::byte *data; std::size_t stride; };

class HostFields {
public:
    HostFields() = default;
    ~HostFields();
    HostFields(const HostFields &) = delete;
    HostFields &operator=(const HostFields &) = delete;

    const int *slots() const;
    int size() const;
    bool has_cell(int row) const;
    ConstColumn read(Record record, std::size_t member_offset) const;
    // Every leased row of the member is published.
    Column edit(Record record, std::size_t member_offset);
    // Only the rows edited through here are published (with every member edited on them), so the
    // publication costs the changed rows rather than the lease.
    std::byte *edit_row(Record record, std::size_t member_offset, int row);
    void publish();
    void discard();

private:
    friend bool host_acquire(FieldGroup, Slots, Side, Access, HostUse,
                             const char *, HostFields &);
    void *lease_ = nullptr;
};

LayoutStamp layout_stamp();
// Monotonic publication stamp over declared device_begin/device_end phases,
// HostFields::publish(), cold_stream restores, and note_host_write() sites
// (covering active-step host drift/kicks/cooling/excision/box-wrap/timebin/sink/ghost-unpack writers).
// Cold/optional modules that write P[]/CellP[] outside HostFields::publish() should stamp note_host_write()
// before relying on this token for cache invalidation across those paths.
FieldPublicationStamp field_publication_stamp(FieldMask requested);
Residency group_residency(FieldGroup group);
int arena_lease_pool_trim_if_idle();
void arena_lease_pool_release();
#ifdef OTH_P0_SCOREBOARD
void report_host_leases();
#endif
// Enqueue phases on the default execution instance, from the simulation control thread.
DevicePhase device_begin(FieldMask reads, FieldMask writes, const char *site);
void device_end(DevicePhase &phase);
// Release an unsubmitted device phase without recording a producer event or advancing publication serials.
void device_cancel(DevicePhase &phase);
// Record a rank-local host write that updated the given field groups outside HostFields::publish().
void note_host_write(FieldMask writes);
bool host_acquire(FieldGroup group, Slots slots, Side index_side,
                  Access access, HostUse use, const char *site, HostFields &out);
// Readiness-only host wait for pending async device writers on the given field group(s).
// Fast no-op when already retired; polls/synchronizes the recorded event without forcing an unconditional fence.
void wait_host_ready(FieldMask mask, const char *site);
void layout_drain(const char *site);
void layout_changed(const char *site);

// A module that had to visit rows outside its scheduled sources (a rank-wide scan) reports it here,
// so the scan is counted and printed with the module leases rather than hidden.
void note_module_scan(const char *site, long long rows);
#ifdef OTH_P0_SCOREBOARD
// Collective: every rank's module and cold lease sites, reduced to rank 0 and printed with the
// whole-owned, whole-gas, beyond-active-bound and scan counts summed over all ranks.
void reduce_host_lease_sites();
#endif

// Bounded whole-record streaming for cold I/O. Rows [first, first + count) of one record array
// pass through host memory in chunks of at most cold_chunk_bytes, with at most two chunks in
// flight. Rows are moved as raw bytes: nothing is read from them, so a restore may target storage
// that holds no valid particles yet. cold_read hands each chunk to `consume`; cold_restore asks
// `produce` to fill each chunk and writes it to the canonical array. Staged chunk bytes hold no
// record objects: a consumer copies them (memcpy) into records before reading a member. A callback returning false
// ends the stream. A restore that does not return Streamed may have written chunks before the
// failure: the caller publishes the rows (layout_changed) only after its own validation.
enum class ColdResult : std::uint8_t {
    Streamed,   // every row moved
    NoStaging,  // no room for the staging buffers; nothing moved and no callback ran: the caller may move the rows itself
    Rejected,   // invalid range or callback, or a live lease on the records; nothing moved
    Failed      // a callback or a transfer failed part-way
};
constexpr std::size_t cold_chunk_bytes = std::size_t(8) << 20;
constexpr int cold_chunks_in_flight = 2;
using ColdConsume = bool (*)(void *context, const std::byte *rows, int first_row, int nrows);
using ColdProduce = bool (*)(void *context, std::byte *rows, int first_row, int nrows);
ColdResult cold_read(Record record, int first, int count, const char *site, ColdConsume consume, void *context);
ColdResult cold_restore(Record record, int first, int count, const char *site, ColdProduce produce, void *context);
// The particle rows [first, first + count) of each type (0..5), counted where they lie: only the Type member is
// read, so no record passes through host memory (a recoverable device allocation failure streams the records through
// bounded staging instead). Only two results: Streamed (every row counted, all types in 0..5), or Rejected (an
// invalid range, a live writer, a GPU error, or a row of another type) with all counts zero.
ColdResult cold_count_types(int first, int count, const char *site, long long counts[6]);
// Streams keep their staging (one set per nesting depth, so a stream may run inside another's callback)
// for the next stream; a caller that has finished a run of streams (a snapshot, a restart) hands it back.
void cold_staging_release();

} // namespace particle_arena
#endif

#endif /* GIZMO_GPU_PARTICLES_ARENA_H */
