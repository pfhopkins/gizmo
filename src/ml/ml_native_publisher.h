#ifndef GIZMO_ML_NATIVE_PUBLISHER_H
#define GIZMO_ML_NATIVE_PUBLISHER_H

#include "ml_state_registry.h"

#ifdef ML_NEURAL_POTENTIAL
namespace ml_native {

enum class Code : uint8_t { Ready, Pending, Busy, NeedsPreparation, Invalid, Stale, IntegrityFault, Exhausted };
enum class Operation : uint8_t { Empty, Publish, Revoke, Permute, ReleaseLease };
struct Status {
    uint64_t generation = 0;
    uint32_t fault = 0, complete = 0;
    Operation operation = Operation::Empty;
};

// Native allocator/layout owner, not an ML sample caller, supplies this read.
// It reads independently owned HOST metadata only, never P/Cell fields. The
// native hooks must exclude mutation/backing replacement while a lease exists.
enum class Readability : uint8_t { Unprepared, NativeHost, NativeBackend };
struct Storage {
    particle_data *particles = nullptr;
    gas_cell_data *cells = nullptr;
    size_t owned = 0, particle_capacity = 0, cell_slots = 0;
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
    Code acquire(ml_state::DeviceExecutionRef, Lease &);
    template<class Exec> Code acquire(const Exec &exec, Lease &lease)
    {return acquire(ml_state::device_execution_ref(exec), lease);}
    // Closes admission persistently; existing leases remain valid for recovery.
    // Busy requires retrying begin_mutation after recovery/other queued work;
    // poll of that other operation does not grant native mutation permission.
    // Pending means a genuine revoke is queued; poll it before native writes.
    // Ready means revocation already completed at this quiescent boundary.
    Code begin_mutation();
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
    Memory memory() const noexcept;
    const ml_owner::Table *owners() const noexcept; // issuer records, NOT a host row projection
    Code shutdown_drain(); // explicit foreground-ended operation, before Kokkos finalize
    Code release(); // startup/idle/shutdown only: allocator frees may synchronize
private:
    void *impl_ = nullptr;
    uint64_t generation_ = 0, lease_watermark_ = 0;
    // Issuer highwaters survive failed startup and released storage. A new
    // Table is a new ownership initialization, never a growth/remap operation.
    // Supplied Scope watermarks can raise these values but cannot reset them.
    uint64_t serial_watermark_ = 0;
    ml_owner::Handle handle_watermark_ = 0;
    Code release_lease(Lease &);
    Code enqueue_permutation(Permutation, bool staged);
    bool read_lease(const Lease &, ml_state::DeviceNativeView &) const noexcept;
    friend class Lease;
};

} // namespace ml_native
#endif
#endif
