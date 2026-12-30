#ifndef GIZMO_ML_NATIVE_PUBLISHER_H
#define GIZMO_ML_NATIVE_PUBLISHER_H

#include "ml_owner_identity.h"
#include "ml_state_registry.h"

#ifdef ML_NEURAL_POTENTIAL
namespace ml_native {

enum class Code : uint8_t { Ready, Pending, Busy, NeedsPreparation, Invalid, Stale, IntegrityFault, Exhausted, DeferredRelease };
enum class Operation : uint8_t { Empty, Publish, Revoke, Permute, ReleaseLease, Grow };
struct Status {
    uint64_t generation = 0;
    uint32_t fault = 0, complete = 0;
    Operation operation = Operation::Empty;
    uint64_t covered_revoke = 0; // Grow attests this exact preceding own Revoke
    size_t live_owners = 0; // validated occupied lookup count on Grow only
};
struct OwnerProjectionStatus {
    ml_owner::ProjectionReceipt receipt{};
    uint64_t generation = 0;
    uint32_t fault = 0, complete = 0;
};

// Native allocator/layout owner, not an ML sample caller, supplies this read.
// It reads independently owned HOST metadata only, never P/Cell fields. The
// native hooks must exclude mutation/backing replacement while a lease exists.
enum class Readability : uint8_t { Unprepared, NativeHost, NativeBackend };
struct Storage {
    particle_data *particles = nullptr;
    gas_cell_data *cells = nullptr;
    size_t owned = 0, particle_capacity = 0, cell_slots = 0;
    // Native owner advances layout on EVERY owner-to-row change, including
    // temporary moves that restore the old order. Same addresses/counts do not
    // attest continuity. Storage/layout changes need their actual acceptance.
    uint64_t source_identity = 0, storage_generation = 0, layout_generation = 0;
    uint64_t phase = 0, placement_generation = 0;
    Readability readability = Readability::Unprepared;
    // A native completed GPU phase is independent of allocation kind. Managed,
    // UVM and ATS are not configuration vetoes. CPU native phases need no event.
    const GizmoGpuEvent *gpu_phase_completed = nullptr;
    uint64_t gpu_phase_sequence = 0;
    uint64_t foreground_instance = 0;
    // Actual allocation-owner provenance; neither preference nor current page
    // placement. Unknown remains admissible and must be conservatively priced.
    ml_state::NativeAllocationKind particle_allocation = ml_state::NativeAllocationKind::Unknown;
    ml_state::NativeAllocationKind cell_allocation = ml_state::NativeAllocationKind::Unknown;
};
using ReadStorage = bool (*)(void *, Storage &) noexcept;
struct Registration {
    ReadStorage read = nullptr;
    void *context = nullptr;
    uint64_t source_identity = 0;
    // Actual producer-compiled native layout; merely returning the registry's
    // witness from a detached test is not production producer registration.
    ml_state::DeviceLayoutWitness layout{};
};
struct Memory {
    size_t capacity = 0, owners = 0, lookup_slots = 0;
    size_t marker_bytes = 0, map_bytes = 0, lookup_bytes = 0;
    size_t control_status_bytes = 0, backend_bytes = 0, pinned_bytes = 0;
    size_t startup_staging_bytes = 0, host_control_bytes = 0;
    // Requested element bytes; allocator bookkeeping is excluded. A growing
    // reservation must separately charge old and new backing concurrently.
    size_t host_table_bytes = 0;
    // Live resource accounting excludes ephemeral startup images. Quarantine is
    // a subset of totals, never an additional allocation to add to them.
    size_t pending_backend_bytes = 0, pending_pinned_bytes = 0;
    size_t retired_backend_bytes = 0, retired_pinned_bytes = 0;
    size_t total_backend_bytes = 0, total_pinned_bytes = 0;
    size_t quarantined_backend_bytes = 0, quarantined_pinned_bytes = 0;
    size_t table_growth_peak_bytes = 0;
    size_t host_map_bytes = 0, pending_host_map_bytes = 0;
    size_t retired_host_map_bytes = 0, total_host_map_bytes = 0;
    size_t quarantined_host_map_bytes = 0;
    size_t projection_patch_bytes = 0; // included in actual pinned allocation totals
};
bool reservation_memory(size_t capacity, size_t initial_owners, Memory &) noexcept;

enum class MapSpace : uint8_t { Host, Device };
enum class Index : uint8_t { SignedInt, Size };
struct Permutation {
    // Destination first+i receives the old source stored at the strided index.
    // Native sorted Peano mp[].index has this orientation. The inverse Id[]
    // is NOT a gather map. Supply only a map whose native move actually ran.
    const void *indices = nullptr;
    size_t storage_bytes = 0, stride = 0, index_offset = 0;
    size_t first = 0, count = 0;
    Index index = Index::SignedInt;
    MapSpace space = MapSpace::Host;
    // Device borrowed maps remain live on the retained default foreground
    // instance until poll observes completion. Host maps are copied into
    // prepared pinned indices before permute returns; no pointer is retained.
};

struct MarkerAllocation { ml_owner::Handle *base = nullptr; size_t capacity = 0; };
struct MarkerBinding { MarkerAllocation allocation{}; uint64_t generation = 0; };
enum class NativeRowRole : uint8_t { Owned, ReservedDestination, MixedOwnedAndReserved };
enum class NativeHostMove : uint8_t { Window, Copy, Swap, Memmove, TwoPhase, SequentialCopy };
enum class NativeCompletion : uint8_t { Pending, Succeeded, Failed };
struct NativeHostMap {
    const int *destination = nullptr, *source = nullptr;
    size_t count = 0;
    size_t owned_rows = 0; // actual native owned extent before this move; ghosts excluded
    size_t source_first = 0, source_count = 0;
    size_t destination_first = 0, destination_count = 0;
    NativeRowRole source_role = NativeRowRole::Owned;
    NativeRowRole destination_role = NativeRowRole::Owned;
};
// Supplied by the SAME independent native authority, after actual native mover
// completion. Maps are its real host arguments, immutable throughout validation
// and commit, never inferred keys. SequentialCopy models literal serial chains;
// Copy describes a disjoint parallel batch.
// Sequence zero reads the independent current binding at any actual native
// boundary, and the retained window before mutation. Other sequences are
// contiguous one-shot successful operations within it. No device descriptor is exposed.
struct NativeMarkerOperation {
    MarkerBinding binding{};
    Storage storage{};
    uint64_t window = 0, sequence = 0, working_generation = 0, foreground_instance = 0;
    size_t reserved_first = 0, reserved_count = 0; // actual native destination reservation, not spare capacity
    NativeHostMove move = NativeHostMove::Window;
    NativeCompletion completion = NativeCompletion::Pending;
    NativeHostMap first{}, second{};
};
struct NativeAuthority;

class Publisher;
class Lease {
public:
    Lease() = default;
    ~Lease(); // no wait; live lease destruction is misuse, including unwind
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    // Descriptor context is the persistent Publisher, which must outlive every
    // region snapshot/plan retaining it. Reading succeeds only while a current
    // foreground phase lease is held; the descriptor itself grants no lease.
    // Consumers must use the exact retained default foreground instance.
    ml_state::DeviceNativeSource source() noexcept;
    Code release(); // records the publisher's own event after default-stream consumers
private:
    Publisher *publisher_ = nullptr;
    uint64_t ticket_ = 0, generation_ = 0;
    static bool read(void *, ml_state::DeviceNativeView &) noexcept;
    friend class Publisher;
};

// Startup identity, native resource publication, one
// foreground phase lease (which may cover many regions/consumers), and pure
// bijective block permutations. No creation/import/restart hooks are installed.
// Engine1 must consume copied samples and MUST NOT obtain a native lease.
class Publisher {
public:
    Publisher() = default;
    ~Publisher();
    Publisher(const Publisher &) = delete;
    Publisher &operator=(const Publisher &) = delete;
    Code reserve(ml_state::DeviceExecutionRef, Registration, ml_owner::Scope, size_t capacity);
    template<class Exec> Code reserve(const Exec &exec, Registration registration, ml_owner::Scope scope, size_t capacity)
    {return reserve(ml_state::device_execution_ref(exec), registration, scope, capacity);}
    // Native accepted metadata + completed phase; async tiny control publication.
    // Native producer attests backend readability/ordering under storage and
    // host-write exclusion. This does not promise physical-page HBM pinning.
    Code publish();
    Code poll(Status &); // nonblocking, prepared pinned status/event
    // Prepared immutable delta slot, retained until this separate event completes.
    // Full rebases belong to explicit resource preparation, never a local-event fallback.
    Code enqueue_owner_projection();
    Code poll_owner_projection(OwnerProjectionStatus &);
    Code acquire(ml_state::DeviceExecutionRef, Lease &);
    template<class Exec> Code acquire(const Exec &exec, Lease &lease)
    {return acquire(ml_state::device_execution_ref(exec), lease);}
    // Closes admission persistently; existing leases remain valid for recovery.
    // Busy requires retrying begin_mutation after recovery/other queued work;
    // poll of that other operation does not grant native mutation permission.
    // Pending queues genuine revoke; generic callers observe it before writes.
    // Current native resize orders it at its existing foreground fence before
    // P/Cell migration; NativeObserver observes that completion at storage_end.
    // Ready means revocation already completed at this quiescent boundary.
    Code begin_mutation();
    // Sticky host-side admission/source closure after a protocol failure. No
    // queue/free/wait; retain live events/leases for native recovery/shutdown.
    Code close_source() noexcept;
    // Monotonic queue identity; observation of completion still requires poll.
    uint64_t issued_generation() const noexcept {return generation_;}
    Code permute(Permutation); // gather + validate bijection + all-or-zero marker commit
    // Trusted native entry at an ALREADY recovered/quiescent default-foreground
    // boundary. No current lease may remain. Ready/Pending means admission is
    // closed and revoke queued; native host layout work may stage its maps.
    // Busy is a caller-boundary error, never permission to drop a native map.
    Code begin_host_permutation(ml_state::DeviceExecutionRef, size_t expected_blocks);
    template<class Exec> Code begin_host_permutation(const Exec &exec, size_t expected_blocks)
    {return begin_host_permutation(ml_state::device_execution_ref(exec), expected_blocks);}
    // Host maps only; contiguous destination blocks, including identity/empty
    // blocks, are copied before their borrowed native scratch may be freed.
    // Staging while this batch's revoke is pending touches only host_indices.
    Code stage_host_permutation(Permutation);
    // Full owned coverage AND expected block count required. One aggregate
    // mapper is ordered after revoke on the same instance, without poll/fence.
    // Source stays closed until final completion and accepted publication.
    Code seal_host_permutation();
    // Native caller receipts, after completed map/revoke and actual native work.
    // Neither launches, allocates nor fences. Phase/placement changes alone do
    // not change marker ownership; native layout/storage changes require these.
    // Permutation: backing/counts/source/storage generation unchanged and
    // layout generation strictly advances from the premap marker binding.
    Code accept_permutation();
    // Native allocation owner attests row order was preserved: source/owned/
    // layout unchanged, storage generation strictly advances, backing may move.
    Code accept_storage_preserving_rows();
    // Explicit host-serialized allocation phase, after begin_mutation and before
    // the native resize's existing foreground fence. Real Engine1 idle gates
    // allocation. May chain only behind this publisher's own Revoke. No imports
    // or new owners are admitted; the accepted capacity changes only on accept.
    // Genuine full-projection debt also takes this explicit idle resource path
    // at unchanged capacity. Matching active lookup/patch extents are reused;
    // Pending then names only the existing projection event, observed through
    // poll_owner_projection or accept_capacity_growth, with no Grow receipt or
    // marker rebind. Ordinary delta debt returns NeedsPreparation for the sparse
    // queue. Current no-growth requests return in O(1) before idle queries.
    Code prepare_capacity_growth(size_t native_target_capacity);
    // Nonblocking completion observation + view swaps at a recovered native
    // boundary. After resize, storage acceptance is still required; unchanged
    // native backing permits capacity-only acceptance. Retains old allocations.
    // Without a successor, observes an active full-recovery projection if any;
    // Pending retains source closure and does not grant native write admission.
    // A storage resize still needs its actual storage-preserving receipt.
    Code accept_capacity_growth();
    // Explicit idle/shutdown-only frees. No frees on accept or failure paths.
    Code reclaim_capacity_storage();
    uint64_t revoke_generation() const noexcept;
    Memory memory() const noexcept;
    const ml_owner::Table *owners() const noexcept; // issuer records, NOT a host row projection
    Code shutdown_drain(); // explicit foreground-ended operation, before Kokkos finalize
    // Startup/idle/shutdown only. DeferredRelease retains backing while Engine1
    // is busy or native binding detach is unavailable. Destruction retains it
    // without freeing or waiting; retry with the actual completed native phase.
    Code release();
private:
    void *impl_ = nullptr;
    Code publish(uint64_t permit);
    uint64_t generation_ = 0, lease_watermark_ = 0;
    // Independent of queue/publication generation; survives released storage.
    // One advance per canonical mutation/accepted binding batch, never per row.
    uint64_t row_binding_watermark_ = 0;
    // Issuer highwaters survive failed startup and released storage. A new
    // Table is a new ownership initialization, never a growth/remap operation.
    // Supplied Scope watermarks can raise these values but cannot reset them.
    uint64_t serial_watermark_ = 0;
    ml_owner::Handle handle_watermark_ = 0;
    Code release_lease(Lease &);
    Code enqueue_permutation(Permutation, bool staged);
    Code seal_native_host_permutation(uint64_t expected_revoke);
    Code bind_native_authority(const NativeAuthority &, uint64_t permit);
    Code retain_native_permit(uint64_t permit);
    Code begin_native_ownership(uint64_t permit);
    Code apply_native_host_operation(uint64_t permit, uint64_t operation);
    bool read_lease(const Lease &, ml_state::DeviceNativeView &) const noexcept;
    friend class Lease;
    friend class NativeObserver;
};

enum class NativeChange : std::uint8_t { Storage, Layout };
struct NativeAuthority {
    void *context = nullptr;
    // Native owner verifies actual admission/retained mutation-window authority,
    // covered foreground readers and exact execution instance at this call.
    // A begin boundary's existing default-foreground drain also covers queued
    // reader-release metadata; the observer may retire it with one query.
    // Publication may take a fresh permit; completion never reuses an old
    // point-in-time quiescence attestation.
    // A publication permit stays valid for its entire readable scope and every
    // consumer lease. Issue a new boundary ticket only after real recovery/drain.
    bool (*permit_current)(void *, std::uint64_t) noexcept = nullptr;
    // Additional startup authority: actual IC/native-restart owned rows are
    // initialized and this new ownership scope may mint tokens exactly once.
    bool (*owned_rows_initialized)(void *, std::uint64_t) noexcept = nullptr;
    // Native owner records actual live bases/capacities and advances only its
    // corresponding native generation. NEVER marks a readable GPU phase here.
    // False native_success records partial native failure without accepting it.
    bool (*record_change)(void *, std::uint64_t, NativeChange, bool native_success) noexcept = nullptr;
    // Native owner acknowledges the actual prepared allocation under its real
    // retained window. On failure, binding/output remain unchanged. No queue,
    // allocation, wait, free, reentrancy or admission between ack and view swap.
    bool (*replace_markers)(void *, uint64_t, const MarkerBinding &expected_old,
                            MarkerAllocation candidate, MarkerBinding &accepted) noexcept = nullptr;
    bool (*read_marker_operation)(void *, uint64_t, uint64_t sequence,
                                  NativeMarkerOperation &) noexcept = nullptr;
};
// Order-preserving allocation/resize, bijective reordering and readable-phase
// adapter only. An ownership exchange may replace every owner at equal count:
// cardinality checks do NOT authenticate it. Native domain/creation/restart
// wiring requires the actual attachment receipts before this source can serve
// that lifecycle; no release/remint repair or production caller is installed.
class NativeObserver {
public:
    // All referenced objects and authority context outlive this adapter and
    // Publisher consumers. Descriptor and Registration are copied by value;
    // their underlying Exec and runtime contexts remain caller-owned/live.
    NativeObserver(Publisher &, const ml_state::DeviceExecutionRef &, NativeAuthority) noexcept;
    NativeObserver(const NativeObserver &) = delete;
    NativeObserver &operator=(const NativeObserver &) = delete;
    Code bootstrap(std::uint64_t permit, const Registration &, const ml_owner::Scope &, std::size_t capacity);
    Code acknowledge_markers(uint64_t permit); // retry initial native ack without recreating owners
    // Retain a fresh actual teardown permit, including after Fault. This only
    // closes admission; it never reopens bindings or clears operation faults.
    Code prepare_release(uint64_t permit);
    // Pending permits entry ONLY into current synchronous native resize whose
    // existing default-foreground fence precedes actual P/Cell migration. It
    // never authorizes arbitrary writes/free behind an unobserved revoke.
    Code storage_begin(std::uint64_t permit);
    Code storage_end(bool native_success);
    // Value-only phase producer; row/owner changes use their native lifecycle
    // receipts. NO native updates until Ready, or Pending then
    // poll Ready at the existing progress/drain boundary. No spin/fence here.
    Code phase_begin(std::uint64_t permit);
    Code phase_end(std::uint64_t fresh_boundary_permit);
    Code peano_begin(std::uint64_t permit, std::size_t expected_blocks);
    Code peano_block(const void *mp, std::size_t stride, std::size_t index_offset,
                     std::size_t first, std::size_t count);
    // Apply the completed native map before coincidence repair. No queue/event/
    // fence or Table probes; peano_end records the actual native outcome later.
    Code peano_apply_host_map();
    Code peano_end(bool native_success); // one aggregate; no poll between blocks
    // Real retained native ownership window only. Source stays closed through
    // copies/compaction, including equal-count changes. Pending still requires
    // the caller's actual native exclusion/completion; it is not a fake permit.
    Code ownership_begin(uint64_t permit);
    Code ownership_host_operation(uint64_t permit, uint64_t operation);
    Code poll(); // nonblocking; at existing native completion boundaries only
    Code publish_readable(std::uint64_t permit); // source supplies actual completed phase
private:
    enum class State : std::uint8_t { Cold, ColdStorage, ColdPeano, Idle, Changed,
        Storage, StorageAwait, PhaseAwait, PhaseWrite, Peano, HostApplied, HostAwait,
        Map, Publish, Ownership, Reconcile, Fault };
    Publisher *publisher_;
    ml_state::DeviceExecutionRef execution_{};
    NativeAuthority authority_;
    Registration registration_{};
    State state_ = State::Cold;
    std::uint64_t permit_ = 0, publication_generation_ = 0, mutation_generation_ = 0;
    bool storage_revoke_pending_ = false;
    bool ownership_revoke_pending_ = false;
    bool current(std::uint64_t) const noexcept;
    bool cardinality_current() const noexcept;
    Code accept_storage();
    Code accept_host_peano();
    Code reconcile() noexcept;
    Code fault() noexcept;
    Code reject_change(Code) noexcept;
    Code settle_before_begin();
};

} // namespace ml_native
#endif
#endif
