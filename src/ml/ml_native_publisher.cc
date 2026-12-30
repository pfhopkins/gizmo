#include <Kokkos_Core.hpp>
#include "../declarations/gpu_dispatch_templates.h"
#include "ml_native_publisher.h"

#ifdef ML_NEURAL_POTENTIAL
#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

int gizmo_tree_speculative_grow_fits(size_t, size_t);
extern "C" int ml_engine_bg_stream_is_busy(void);
[[noreturn]] void gizmo_fatal_hard_exit_reviewed(int, const char *, const char *, int, const char *);

namespace ml_native {
namespace {
using Exec = Kokkos::DefaultExecutionSpace;
using Device = Exec::memory_space;
using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<size_t>>;
template<class T> using Buffer = Kokkos::View<T *, Device>;
#if defined(KOKKOS_ENABLE_CUDA)
using Pinned = Kokkos::CudaHostPinnedSpace;
#elif defined(KOKKOS_ENABLE_HIP)
using Pinned = Kokkos::HIPHostPinnedSpace;
#else
using Pinned = Kokkos::HostSpace;
#endif
using MarkerSpace = Pinned;
using Markers = Kokkos::View<ml_owner::Handle *, MarkerSpace>;
using HostHandles = Kokkos::View<ml_owner::Handle *, Kokkos::HostSpace>;
using HostSeen = Kokkos::View<size_t *, Kokkos::HostSpace>;
using ProjectionPatch = Kokkos::View<ml_owner::ProjectionPatch *, Pinned>;
static_assert(sizeof(ml_owner::Handle) == 8);
static_assert(Kokkos::SpaceAccessibility<Kokkos::HostSpace, MarkerSpace>::accessible);
static_assert(Kokkos::SpaceAccessibility<Exec, MarkerSpace>::accessible);
static_assert(sizeof(ml_state::DeviceOwnerSlot) == sizeof(ml_owner::ProjectionEntry));
static_assert(offsetof(ml_state::DeviceOwnerSlot, token) == offsetof(ml_owner::ProjectionEntry, token));
static_assert(offsetof(ml_state::DeviceOwnerSlot, version) == offsetof(ml_owner::ProjectionEntry, version));
constexpr bool host_backend = std::is_same_v<Device, Kokkos::HostSpace>;

bool add(size_t &a, size_t b) noexcept
{if(b > size_t(-1)-a) {return false;} a += b; return true;}
bool product(size_t a, size_t b, size_t &out) noexcept
{if(a && b > size_t(-1)/a) {return false;} out = a*b; return true;}
size_t lookup_size(size_t count) noexcept
{return ml_owner::handle_bucket_count(count);}
const Exec *execution(ml_state::DeviceExecutionRef ref) noexcept
{
    return ref.instance && ref.type == &ml_state::device_execution_type<Exec>
        ? static_cast<const Exec *>(ref.instance) : nullptr;
}
bool same_storage(const Storage &a, const Storage &b) noexcept
{
    return a.particles == b.particles && a.cells == b.cells && a.owned == b.owned &&
        a.particle_capacity == b.particle_capacity && a.cell_slots == b.cell_slots &&
        a.source_identity == b.source_identity && a.storage_generation == b.storage_generation &&
        a.layout_generation == b.layout_generation && a.phase == b.phase &&
        a.placement_generation == b.placement_generation &&
        a.readability == b.readability && a.gpu_phase_completed == b.gpu_phase_completed &&
        a.gpu_phase_sequence == b.gpu_phase_sequence && a.foreground_instance == b.foreground_instance &&
        a.particle_allocation == b.particle_allocation && a.cell_allocation == b.cell_allocation;
}
bool same_backing(const Storage &a, const Storage &b) noexcept
{
    return a.particles == b.particles && a.cells == b.cells && a.owned == b.owned &&
        a.particle_capacity == b.particle_capacity && a.cell_slots == b.cell_slots &&
        a.source_identity == b.source_identity && a.storage_generation == b.storage_generation;
}
bool same_marker_binding(const Storage &a, const Storage &b) noexcept
{return same_backing(a, b) && a.layout_generation == b.layout_generation;}
bool same_allocation(const MarkerAllocation &a, const MarkerAllocation &b) noexcept
{return a.base == b.base && a.capacity == b.capacity;}
bool same_binding(const MarkerBinding &a, const MarkerBinding &b) noexcept
{return a.generation == b.generation && same_allocation(a.allocation, b.allocation);}
bool valid_layout(const Registration &registration) noexcept
{
    const auto &a = registration.layout;
    const auto b = ml_state::device_region_layout();
    if(!registration.source_identity || a.source_identity != registration.source_identity ||
       a.particle_bytes != b.particle_bytes || a.particle_alignment != b.particle_alignment ||
       a.cell_bytes != b.cell_bytes || a.cell_alignment != b.cell_alignment ||
       a.fingerprint != b.fingerprint || a.schema != b.schema ||
       a.field_count != b.field_count || a.extent_count != b.extent_count ||
       (a.field_count && !a.fields) || (a.extent_count && !a.extents)) {return false;}
    for(size_t i = 0; i < a.field_count; ++i) {
        const auto &x = a.fields[i], &y = b.fields[i];
        if(x.offset != y.offset || x.bytes != y.bytes || x.scalar_bytes != y.scalar_bytes ||
           x.components != y.components || x.rank != y.rank || x.extent_start != y.extent_start ||
           x.storage != y.storage || x.scalar != y.scalar || x.element != y.element) {return false;}
    }
    for(size_t i = 0; i < a.extent_count; ++i) {if(a.extents[i] != b.extents[i]) {return false;}}
    return true;
}
bool valid_storage(const Registration &registration, const Storage &native, size_t capacity) noexcept
{
    const auto &layout = registration.layout;
    if(native.source_identity != registration.source_identity || !native.storage_generation ||
       !native.layout_generation || !native.phase || !native.placement_generation ||
       native.owned > native.particle_capacity || native.owned > capacity ||
       (native.particle_capacity && !native.particles) || (native.cell_slots && !native.cells)) {return false;}
    const auto fits = [](const void *base, size_t rows, size_t stride) {
        if(!rows) {return true;}
        const uintptr_t start = reinterpret_cast<uintptr_t>(base);
        return stride && start <= UINTPTR_MAX-stride && rows-1 <= (UINTPTR_MAX-start-stride)/stride;
    };
    return fits(native.particles, native.particle_capacity, layout.particle_bytes) &&
        fits(native.cells, native.cell_slots, layout.cell_bytes);
}
KOKKOS_INLINE_FUNCTION size_t map_index(const unsigned char *base, size_t stride, size_t offset,
                                       Index kind, size_t i)
{
    const unsigned char *source = base+i*stride+offset;
    if(kind == Index::SignedInt) {
        int value = 0; auto *bytes = reinterpret_cast<unsigned char *>(&value);
        for(size_t k = 0; k < sizeof(value); ++k) {bytes[k] = source[k];}
        return value < 0 ? size_t(-1) : size_t(value);
    }
    size_t value = 0; auto *bytes = reinterpret_cast<unsigned char *>(&value);
    for(size_t k = 0; k < sizeof(value); ++k) {bytes[k] = source[k];}
    return value;
}
bool valid_map(const Permutation &map, size_t owned) noexcept
{
    const size_t width = map.index == Index::SignedInt ? sizeof(int) : sizeof(size_t);
    if((map.index != Index::SignedInt && map.index != Index::Size) ||
       (map.space != MapSpace::Host && map.space != MapSpace::Device) ||
       map.first > owned || map.count > owned-map.first ||
       (map.count && (!map.indices || map.index_offset > map.stride || width > map.stride-map.index_offset)) ||
       (map.count && (map.storage_bytes < map.index_offset+width ||
        map.count-1 > (map.storage_bytes-map.index_offset-width)/map.stride))) {return false;}
    if(map.count) {
        const size_t used = (map.count-1)*map.stride+map.index_offset+width;
        if(reinterpret_cast<uintptr_t>(map.indices) > UINTPTR_MAX-used) {return false;}
    }
    return true;
}
struct ProjectionControl {
    OwnerProjectionStatus status{};
    ml_state::DeviceOwnerSlot *lookup = nullptr;
    size_t buckets = 0, live_owners = 0;
    uint64_t layout = 0, revision = 0;
};
struct Resources {
    Markers markers;
    Buffer<ml_owner::Handle> gathered;
    Buffer<size_t> indices, seen;
    HostHandles host_gathered;
    HostSeen host_seen;
    Buffer<ml_state::DeviceOwnerSlot> lookup;
    Kokkos::View<size_t *, Pinned> host_indices;
    ProjectionPatch patch;
    Memory bytes{};
};
// Exact allocated element extents, including a partially allocated successor.
void resource_bytes(const Resources &r, size_t &backend, size_t &pinned, size_t &host_map) noexcept
{
    backend = r.gathered.span()*sizeof(ml_owner::Handle)
        + r.indices.span()*sizeof(size_t) + r.seen.span()*sizeof(size_t)
        + r.lookup.span()*sizeof(ml_state::DeviceOwnerSlot);
    pinned = r.host_indices.span()*sizeof(size_t) + r.markers.span()*sizeof(ml_owner::Handle)
        + r.patch.span()*sizeof(ml_owner::ProjectionPatch);
    host_map = r.host_gathered.span()*sizeof(ml_owner::Handle) + r.host_seen.span()*sizeof(size_t);
}
auto growth_range(const Exec &exec, size_t count)
{
    return Kokkos::Experimental::require(Range(exec, 0, count, Kokkos::ChunkSize(1)),
        Kokkos::Experimental::WorkItemProperty::HintLightWeight);
}
struct ProjectionInitialize {
    Kokkos::View<ProjectionControl, Device> control;
    KOKKOS_INLINE_FUNCTION void operator()(size_t) const {control() = {};}
};
struct ProjectionStart {
    Kokkos::View<ProjectionControl, Device> control;
    Buffer<ml_state::DeviceOwnerSlot> target;
    ml_owner::ProjectionReceipt receipt;
    uint64_t generation;
    KOKKOS_INLINE_FUNCTION void operator()(size_t) const
    {
        auto &c = control();
        c.status = {receipt, generation, 0, 0}; c.live_owners = 0;
        if(!receipt.layout || !receipt.to || receipt.to < receipt.from ||
           receipt.count > target.extent(0)) {c.status.fault = uint32_t(Code::Invalid); return;}
        if(receipt.to < c.revision || receipt.layout < c.layout) {c.status.fault = uint32_t(Code::Stale); return;}
        if(receipt.full) {
            if(receipt.from || receipt.count != target.extent(0)) {c.status.fault = uint32_t(Code::Invalid); return;}
        } else if(c.lookup != target.data() || c.buckets != target.extent(0) ||
                  c.layout != receipt.layout || c.revision != receipt.from) {c.status.fault = uint32_t(Code::Stale);}
    }
};
struct ProjectionValidate {
    Kokkos::View<ProjectionControl, Device> control;
    ProjectionPatch patch;
    size_t buckets;
    bool full;
    KOKKOS_INLINE_FUNCTION void operator()(size_t i) const
    {
        if(Kokkos::atomic_load(&control().status.fault)) {return;}
        const auto p = patch(i); const auto e = p.entry;
        if(p.bucket >= buckets || (full && p.bucket != i) ||
           (!e.handle && (e.version || e.token.incarnation || e.token.issuer || e.token.serial)) ||
           (e.handle && (!e.version || !e.token.incarnation || !e.token.serial))) {
            Kokkos::atomic_exchange(&control().status.fault, uint32_t(Code::Invalid)); return;
        }
        if(e.handle) {Kokkos::atomic_increment(&control().live_owners);}
    }
};
struct ProjectionCount {
    Kokkos::View<ProjectionControl, Device> control;
    size_t owners;
    KOKKOS_INLINE_FUNCTION void operator()(size_t) const
    {
        if(control().status.fault) {return;}
        if(control().status.receipt.full && control().live_owners != owners) {
            control().status.fault = uint32_t(Code::Invalid);
        }
    }
};
struct ProjectionScatter {
    Kokkos::View<ProjectionControl, Device> control;
    Buffer<ml_state::DeviceOwnerSlot> target;
    ProjectionPatch patch;
    KOKKOS_INLINE_FUNCTION void operator()(size_t i) const
    {
        if(control().status.fault) {return;}
        const auto p = patch(i);
        target(size_t(p.bucket)) = {p.entry.handle, p.entry.token, p.entry.version};
    }
};
struct ProjectionFinish {
    Kokkos::View<ProjectionControl, Device> control;
    Buffer<ml_state::DeviceOwnerSlot> target;
    size_t owners;
    KOKKOS_INLINE_FUNCTION void operator()(size_t) const
    {
        auto &c = control();
        if(!c.status.fault && c.status.receipt.full && c.live_owners != owners) {c.status.fault = uint32_t(Code::Invalid);}
        if(!c.status.fault) {
            c.lookup = target.data(); c.buckets = target.extent(0);
            c.layout = c.status.receipt.layout; c.revision = c.status.receipt.to;
        }
        c.status.complete = 1;
    }
};
struct GrowthStart {
    Kokkos::View<Status, Device> status;
    uint64_t generation, covered;
    KOKKOS_INLINE_FUNCTION void operator()(size_t) const
    { status() = {generation, 0, 0, Operation::Grow, covered, 0}; }
};
struct GrowthRows {
    // Device execution reads and writes pinned Handles: 16 logical bytes per
    // owned row, charged as remote coherent traffic rather than HBM traffic.
    Markers old_markers, markers;
    Buffer<size_t> indices, seen;
    size_t owned;
    KOKKOS_INLINE_FUNCTION void operator()(size_t i) const
    {
        if(i < owned) {markers(i) = old_markers(i);}
        indices(i) = i; seen(i) = 0;
    }
};
struct GrowthFinish {
    Kokkos::View<Status, Device> status;
    Kokkos::View<ProjectionControl, Device> projection;
    size_t owners;
    bool full;
    KOKKOS_INLINE_FUNCTION void operator()(size_t) const
    {
        if(full && (!projection().status.complete || projection().status.fault)) {
            status().fault = projection().status.fault ? projection().status.fault : uint32_t(Code::Invalid);
        }
        status().live_owners = full ? projection().live_owners : owners;
        if(status().live_owners != owners) {status().fault = uint32_t(Code::Invalid);}
        status().complete = 1;
    }
};
struct Impl {
    Exec exec;
    Registration registration{};
    Storage native{};
    Storage marker_binding{};
    Memory bytes{};
    ml_owner::Table table;
    Markers markers;
    Buffer<ml_owner::Handle> gathered;
    Buffer<size_t> indices, seen;
    HostHandles host_gathered;
    HostSeen host_seen;
    Buffer<ml_state::DeviceOwnerSlot> lookup;
    Kokkos::View<ml_state::DeviceNativeControl, Device> control;
    Kokkos::View<ml_state::DeviceNativeControl, Pinned> host_control;
    Kokkos::View<Status, Device> status;
    Kokkos::View<Status, Pinned> host_status;
    Kokkos::View<size_t *, Pinned> host_indices;
    ProjectionPatch patch;
    Kokkos::View<ProjectionControl, Device> projection;
    Kokkos::View<ProjectionControl, Pinned> host_projection;
    GizmoGpuEvent projection_completion;
    bool projection_event_created = false, projection_inflight = false, projection_rebase = true;
    uint64_t projection_generation = 0;
    OwnerProjectionStatus projection_expected{};
    OwnerProjectionStatus projection_last{};
    ml_state::DeviceOwnerSlot *projection_target = nullptr;
    size_t projection_buckets = 0;
    ProjectionControl projected{};
    Resources successor, retired;
    Storage growth_binding{};
    uint64_t revoke_generation = 0, growth_generation = 0, growth_covered_revoke = 0;
    size_t table_growth_peak_bytes = 0, table_allocated_bytes = 0;
    bool successor_present = false, retired_present = false;
    bool growth_completed = false, growth_failed = false;
    bool growth_projection = false;
    GizmoGpuEvent completion;
    Lease *lease = nullptr;
    ml_state::DeviceNativeControl expected{};
    Status last{};
    bool event_created = false, inflight = false, poisoned = false;
    bool published = false, closing = false, mutating = false, map_failed = false;
    bool mutation_requested = false;
    bool aggregate_open = false, aggregate_failed = false;
    bool binding_valid = false, permutation_pending = false;
    // Completion receipts survive host-only publication rejections. last is
    // diagnostic status and cannot authenticate a previously completed queue.
    bool revoke_completed = false, permutation_completed = false;
    bool host_map_applied = false;
    uint64_t host_map_revoke = 0;
    NativeAuthority native_authority{};
    MarkerBinding native_markers{};
    uint64_t row_binding_id = 0;
    uint64_t native_permit = 0, native_window = 0, native_operation = 0, native_working_generation = 0;
    size_t native_owned = 0;
    bool native_registered = false, ownership_open = false;
    size_t aggregate_prefix = 0, aggregate_blocks = 0, aggregate_expected_blocks = 0;
    explicit Impl(const Exec &instance) : exec(instance) {}
    ~Impl() {
        if(event_created) {completion.destroy();}
        if(projection_event_created) {projection_completion.destroy();}
    }
    bool read(Storage &out) const noexcept
    {
        return registration.read && registration.read(registration.context, out) &&
            valid_storage(registration, out, bytes.capacity);
    }
    bool current() const noexcept
    {Storage actual{}; return read(actual) && same_storage(actual, native);}
    bool projection_current() const noexcept
    {
        return !projection_inflight && !projection_rebase && !table.projection_full_rebase_required() &&
            projected.lookup == lookup.data() && projected.buckets == table.projection_bucket_count() &&
            projected.layout == table.projection_layout() && projected.revision == table.projection_revision();
    }
    bool same_exec(ml_state::DeviceExecutionRef ref) const noexcept
    {const auto *instance = execution(ref); return instance && instance->impl_instance_id() == exec.impl_instance_id();}
    Code fail(Code code, uint64_t generation, Operation operation) noexcept
    {last = {generation, uint32_t(code), 1, operation}; return code;}
    Code fail_aggregate() noexcept
    {
        aggregate_open = false; aggregate_failed = true;
        map_failed = true; binding_valid = false;
        return Code::Invalid;
    }
};
Code queue_status(Impl &impl, uint64_t generation, Operation operation)
{
    const auto device = impl.status;
    Kokkos::parallel_for("native publisher completion status", Range(impl.exec, 0, 1), KOKKOS_LAMBDA(size_t) {
        device() = {generation, 0, 1, operation};
    });
    Kokkos::deep_copy(impl.exec, impl.host_status, impl.status);
    if(impl.completion.record(impl.exec)) {impl.poisoned = true; return impl.fail(Code::IntegrityFault, generation, operation);}
    return Code::Pending;
}
[[noreturn]] void lifetime_fault(const char *reason)
{gizmo_fatal_hard_exit_reviewed(90009007, reason, __FILE__, __LINE__, __func__);}
bool mutation_receipt(const Status &status, uint64_t generation) noexcept
{
    return generation && status.complete && !status.fault &&
        ((status.operation == Operation::Revoke && status.generation == generation) ||
         (status.operation == Operation::Grow && status.covered_revoke == generation &&
          status.generation > generation));
}
bool same_projection_receipt(const ml_owner::ProjectionReceipt &a, const ml_owner::ProjectionReceipt &b) noexcept
{return a.layout == b.layout && a.from == b.from && a.to == b.to && a.count == b.count && a.full == b.full;}
Code queue_projection(Impl &impl, Buffer<ml_state::DeviceOwnerSlot> target, ProjectionPatch patch, bool full)
{
    if(impl.projection_inflight) {return Code::Busy;}
    if(impl.projection_generation == UINT64_MAX) {return Code::Exhausted;}
    if(target.extent(0) != impl.table.projection_bucket_count() || patch.extent(0) < target.extent(0)) {return Code::NeedsPreparation;}
    if(full) {impl.table.require_full_projection(); impl.projection_rebase = true;}
    ml_owner::ProjectionReceipt receipt{};
    if(impl.table.freeze_projection(patch.data(), patch.extent(0), receipt) != ml_owner::Status::Ready) {
        impl.table.require_full_projection(); impl.projection_rebase = true;
        impl.projection_last = {receipt,impl.projection_generation,uint32_t(Code::Invalid),0}; return Code::Invalid;
    }
    if(receipt.to < impl.projected.revision || receipt.layout < impl.projected.layout || receipt.full != full || (!full &&
       (impl.projected.lookup != target.data() || impl.projected.buckets != target.extent(0) ||
        impl.projected.layout != receipt.layout || impl.projected.revision != receipt.from))) {
        impl.table.require_full_projection(); impl.projection_rebase = true;
        impl.projection_last = {receipt,impl.projection_generation,uint32_t(Code::NeedsPreparation),0}; return Code::NeedsPreparation;
    }
    const auto generation = ++impl.projection_generation;
    impl.projection_expected = {receipt, generation, 0, 0}; impl.projection_inflight = true;
    impl.projection_last = impl.projection_expected;
    impl.projection_target = target.data(); impl.projection_buckets = target.extent(0);
    try {
        Kokkos::parallel_for("mlpj_start", growth_range(impl.exec, 1), ProjectionStart{impl.projection,target,receipt,generation});
        Kokkos::parallel_for("mlpj_check", growth_range(impl.exec, size_t(receipt.count)), ProjectionValidate{impl.projection,patch,target.extent(0),full});
        Kokkos::parallel_for("mlpj_count", growth_range(impl.exec, 1), ProjectionCount{impl.projection,impl.table.size()});
        Kokkos::parallel_for("mlpj_write", growth_range(impl.exec, size_t(receipt.count)), ProjectionScatter{impl.projection,target,patch});
        Kokkos::parallel_for("mlpj_done", growth_range(impl.exec, 1), ProjectionFinish{impl.projection,target,impl.table.size()});
        Kokkos::deep_copy(impl.exec, impl.host_projection, impl.projection);
        if(impl.projection_completion.record(impl.exec)) {impl.poisoned = true;}
    } catch(...) {impl.poisoned = true;}
    if(impl.poisoned) {
        impl.projection_last.fault = uint32_t(Code::IntegrityFault);
        impl.table.require_full_projection(); impl.projection_rebase = true; return Code::IntegrityFault;
    }
    return Code::Pending;
}
Code observe_projection(Impl &impl, OwnerProjectionStatus &out)
{
    out = impl.projection_last;
    if(impl.poisoned) {return Code::IntegrityFault;}
    if(!impl.projection_inflight) {return out.fault ? Code(out.fault) : (out.complete ? Code::Ready : Code::NeedsPreparation);}
    const auto event = impl.projection_completion.query();
    if(event == GIZMO_GPU_EVENT_NOT_READY) {return Code::Pending;}
    if(event != GIZMO_GPU_EVENT_COMPLETE) {
        impl.projection_last.fault = uint32_t(Code::IntegrityFault); out = impl.projection_last;
        impl.poisoned = true; impl.table.require_full_projection(); impl.projection_rebase = true;
        return Code::IntegrityFault;
    }
    impl.projection_inflight = false;
    const auto completed = impl.host_projection(); out = completed.status;
    impl.projection_last = out;
    if(!out.complete || out.generation != impl.projection_expected.generation ||
       !same_projection_receipt(out.receipt, impl.projection_expected.receipt)) {
        impl.poisoned = true; impl.table.require_full_projection(); impl.projection_rebase = true;
        impl.projection_last.fault = uint32_t(Code::IntegrityFault); out = impl.projection_last;
        return Code::IntegrityFault;
    }
    if(out.fault) {
        impl.table.require_full_projection(); impl.projection_rebase = true;
        // All observers apply the same quarantine to a rejected immutable Grow
        // image, including the public projection poll before the Grow poll.
        if(impl.successor_present && impl.growth_projection &&
           impl.projection_target == impl.successor.lookup.data()) {
            impl.poisoned = true; impl.growth_failed = true; impl.published = false;
            impl.projection_last.fault = uint32_t(Code::IntegrityFault); out = impl.projection_last;
            return Code::IntegrityFault;
        }
        return Code(out.fault);
    }
    if(completed.layout != out.receipt.layout || completed.revision != out.receipt.to ||
       completed.revision < impl.projected.revision || completed.layout < impl.projected.layout ||
       completed.lookup != impl.projection_target || completed.buckets != impl.projection_buckets) {
        impl.poisoned = true; impl.table.require_full_projection(); impl.projection_rebase = true;
        impl.projection_last.fault = uint32_t(Code::IntegrityFault); out = impl.projection_last;
        return Code::IntegrityFault;
    }
    impl.projected = completed;
    impl.projection_rebase = completed.lookup != impl.lookup.data() ||
        completed.buckets != impl.table.projection_bucket_count() || completed.layout != impl.table.projection_layout() ||
        impl.table.projection_full_rebase_required();
    return Code::Ready;
}
Code acknowledge_markers(Impl &impl, MarkerAllocation candidate, MarkerBinding &accepted)
{
    if(!impl.native_registered) {return Code::Ready;}
    const auto &a = impl.native_authority;
    if(!a.permit_current || !a.permit_current(a.context, impl.native_permit)) {return Code::Stale;}
    if(!a.replace_markers(a.context, impl.native_permit, impl.native_markers, candidate, accepted)) {
        return Code::NeedsPreparation;
    }
    if(!same_allocation(accepted.allocation, candidate) ||
       !accepted.generation || accepted.generation <= impl.native_markers.generation) {
        lifetime_fault("REVIEWED_HARD_MID_PROTOCOL: native marker acknowledgement violated its allocation contract");
    }
    return Code::Ready;
}
bool native_binding_current(const Impl &impl) noexcept
{
    if(!impl.native_registered) {return true;}
    NativeMarkerOperation current{};
    const auto &a = impl.native_authority;
    return a.permit_current && a.permit_current(a.context, impl.native_permit) &&
        a.read_marker_operation && a.read_marker_operation(a.context, impl.native_permit, 0, current) &&
        same_binding(current.binding, impl.native_markers);
}
} // namespace

bool reservation_memory(size_t capacity, size_t initial_owners, Memory &out) noexcept
{
    out = {};
    if(initial_owners > capacity) {return false;}
    Memory next{}; next.capacity = capacity; next.owners = initial_owners;
    next.lookup_slots = lookup_size(capacity);
    if(!next.lookup_slots || !product(capacity, sizeof(ml_owner::Handle), next.marker_bytes)) {return false;}
    size_t gathered = 0, indices = 0, seen = 0;
    if(!product(capacity, sizeof(ml_owner::Handle), gathered) || !product(capacity, sizeof(size_t), indices) ||
       !product(capacity, sizeof(size_t), seen) || !add(next.map_bytes, gathered) ||
       !add(next.map_bytes, indices) || !add(next.map_bytes, seen) ||
       !product(next.lookup_slots, sizeof(ml_state::DeviceOwnerSlot), next.lookup_bytes)) {return false;}
    if(!product(next.lookup_slots, sizeof(ml_owner::ProjectionPatch), next.projection_patch_bytes)) {return false;}
    next.control_status_bytes = sizeof(ml_state::DeviceNativeControl)+sizeof(Status)+sizeof(ProjectionControl);
    next.backend_bytes = 0;
    if(!add(next.backend_bytes, next.map_bytes) || !add(next.backend_bytes, next.lookup_bytes) ||
       !add(next.backend_bytes, next.control_status_bytes)) {return false;}
    next.pinned_bytes = next.control_status_bytes;
    if(!add(next.pinned_bytes, indices) || !add(next.pinned_bytes, next.marker_bytes) ||
       !add(next.pinned_bytes, next.projection_patch_bytes) ||
       !add(next.host_map_bytes, gathered) || !add(next.host_map_bytes, seen)) {return false;}
    next.startup_staging_bytes = 0; // full image is the already charged pinned patch
    next.host_control_bytes = sizeof(Impl);
    if(!ml_owner::Table::reservation_bytes(capacity, next.host_table_bytes)) {return false;}
    out = next; return true;
}

Code Publisher::reserve(ml_state::DeviceExecutionRef reference, Registration registration,
                        ml_owner::Scope scope, size_t capacity)
{
    serial_watermark_ = std::max(serial_watermark_, scope.serial_watermark);
    handle_watermark_ = std::max(handle_watermark_, scope.handle_watermark);
    scope.serial_watermark = serial_watermark_;
    scope.handle_watermark = handle_watermark_;
    if(impl_) {return Code::Busy;}
    if(ml_engine_bg_stream_is_busy()) {return Code::Busy;}
    const auto *instance = execution(reference);
    if(!Kokkos::is_initialized() || Kokkos::is_finalized() || !instance ||
       instance->impl_instance_id() != Exec().impl_instance_id() || !registration.read ||
       !scope.incarnation || !valid_layout(registration)) {return Code::Invalid;}
    Storage native{};
    if(!registration.read(registration.context, native) || !valid_storage(registration, native, capacity)) {return Code::Stale;}
    if(native.owned > UINT64_MAX-scope.serial_watermark ||
       native.owned > UINT64_MAX-scope.handle_watermark) {return Code::Exhausted;}
    if(row_binding_watermark_ == UINT64_MAX) {return Code::Exhausted;}
    Memory bytes{};
    if(!reservation_memory(capacity, native.owned, bytes)) {return Code::NeedsPreparation;}
    size_t host = bytes.host_control_bytes, device = bytes.backend_bytes;
    if(!add(host, bytes.pinned_bytes) || !add(host, bytes.startup_staging_bytes) ||
       !add(host, bytes.host_table_bytes) || !add(host, bytes.host_map_bytes)) {return Code::NeedsPreparation;}
    if constexpr(host_backend) {if(!add(host, device)) {return Code::NeedsPreparation;} device = 0;}
    if(!gizmo_tree_speculative_grow_fits(host, device)) {return Code::NeedsPreparation;}
    Impl *next = nullptr;
    try {
        next = new Impl(*instance); next->registration = registration; next->native = native; next->bytes = bytes;
        if(next->table.initialize(scope) != ml_owner::Status::Ready ||
           next->table.reserve(capacity) != ml_owner::Status::Ready) {delete next; return Code::NeedsPreparation;}
        if(!next->table.allocated_bytes(next->table_allocated_bytes)) {delete next; return Code::NeedsPreparation;}
        next->markers = Markers(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_native_markers"), capacity);
        next->gathered = Buffer<ml_owner::Handle>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_native_gathered"), capacity);
        next->indices = Buffer<size_t>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_native_indices"), capacity);
        next->seen = Buffer<size_t>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_native_seen"), capacity);
        next->host_gathered = HostHandles(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlnh_gath"), capacity);
        next->host_seen = HostSeen(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlnh_seen"), capacity);
        next->lookup = Buffer<ml_state::DeviceOwnerSlot>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_native_lookup"), bytes.lookup_slots);
        next->patch = ProjectionPatch(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlpj_patch"), bytes.lookup_slots);
        next->projection = decltype(next->projection)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlpj_ctrl"));
        next->host_projection = decltype(next->host_projection)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlpj_host"));
        next->control = decltype(next->control)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_native_control"));
        next->host_control = decltype(next->host_control)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_native_host_control"));
        next->status = decltype(next->status)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_native_status"));
        next->host_status = decltype(next->host_status)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_native_host_status"));
        next->host_indices = decltype(next->host_indices)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_native_host_indices"), capacity);
        // One initial detached binding batch; names remain consumed on failure.
        next->row_binding_id = ++row_binding_watermark_;
        for(size_t row = 0; row < native.owned; ++row) {
            ml_owner::Handle handle = 0; ml_owner::Record record{}; uint64_t version = 0;
            const auto minted = next->table.mint(0, handle, record);
            // Consume issued names immediately, even if later allocation,
            // source revalidation or startup publication fails.
            const auto issued = next->table.scope();
            serial_watermark_ = std::max(serial_watermark_, issued.serial_watermark);
            handle_watermark_ = std::max(handle_watermark_, issued.handle_watermark);
            if(minted != ml_owner::Status::Ready ||
               !next->table.lookup(handle, record, version)) {delete next; return Code::Exhausted;}
            next->markers(row) = handle;
        }
        next->host_control() = {};
        if(next->projection_completion.create()) {delete next; return Code::IntegrityFault;}
        next->projection_event_created = true;
        Kokkos::parallel_for("mlpj_init", growth_range(next->exec, 1), ProjectionInitialize{next->projection});
        const auto queued = queue_projection(*next, next->lookup, next->patch, true);
        if(queued != Code::Pending) {
            if(!next->poisoned && !next->projection_inflight) {
                // A prelaunch rejection leaves only the initialization queued.
                // Startup alone may drain its instance before releasing storage.
                next->exec.fence("native publisher rejected startup preparation");
                delete next; return queued;
            }
            next->poisoned = true; impl_ = next; return Code::IntegrityFault;
        }
        Kokkos::deep_copy(next->exec, next->control, next->host_control);
        // Reservation is the only allocation/warmup/fence path. No native rows
        // are read; the initial marker/lookup images are detached metadata.
        const auto indices = next->indices, seen = next->seen;
        Kokkos::parallel_for("native publisher prepare map buffers", Range(next->exec, 0, capacity), KOKKOS_LAMBDA(size_t i) {
            indices(i) = i; seen(i) = 0;
        });
        next->exec.fence("native publisher explicit startup preparation");
        OwnerProjectionStatus projection{};
        if(observe_projection(*next, projection) != Code::Ready) {
            next->poisoned = true; impl_ = next; return Code::IntegrityFault;
        }
        if(!next->current()) {delete next; return Code::Stale;}
        next->marker_binding = native; next->binding_valid = true;
        if(next->completion.create()) {delete next; return Code::IntegrityFault;}
        next->event_created = true;
        next->fail(Code::NeedsPreparation, generation_, Operation::Empty);
    } catch(...) {
        if(next) {
            try {next->exec.fence("native publisher failed startup preparation");}
            catch(...) {next->poisoned = true; impl_ = next; return next->fail(Code::IntegrityFault, generation_, Operation::Empty);}
            delete next;
        }
        return Code::NeedsPreparation;
    }
    impl_ = next; return Code::Ready;
}

Code Publisher::bind_native_authority(const NativeAuthority &authority, uint64_t permit)
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(impl->inflight || impl->lease || impl->published) {return Code::Busy;}
    if(bool(authority.replace_markers) != bool(authority.read_marker_operation)) {return Code::Invalid;}
    if(impl->native_registered && (authority.context != impl->native_authority.context ||
       authority.permit_current != impl->native_authority.permit_current ||
       authority.replace_markers != impl->native_authority.replace_markers ||
       authority.read_marker_operation != impl->native_authority.read_marker_operation)) {return Code::Stale;}
    impl->native_authority = authority;
    if(!authority.replace_markers) {return Code::Ready;}
    if(!authority.permit_current || !authority.permit_current(authority.context, permit)) {return Code::Stale;}
    impl->native_registered = true; impl->native_permit = permit;
    if(impl->native_markers.generation) {return Code::Ready;}
    if(row_binding_watermark_ == UINT64_MAX) {return Code::Exhausted;}
    MarkerBinding accepted{};
    const auto code = acknowledge_markers(*impl, {impl->markers.data(), impl->bytes.capacity}, accepted);
    if(code != Code::Ready) {impl->closing = true; return code;}
    impl->row_binding_id = ++row_binding_watermark_;
    impl->native_markers = accepted;
    return Code::Ready;
}

Code Publisher::retain_native_permit(uint64_t permit)
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(!impl->native_registered) {return Code::Ready;}
    if(!impl->native_authority.permit_current(impl->native_authority.context, permit)) {return Code::Stale;}
    impl->native_permit = permit;
    return Code::Ready;
}

Code Publisher::begin_native_ownership(uint64_t permit)
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl || !impl->native_registered || !impl->native_markers.generation) {return Code::NeedsPreparation;}
    if(impl->ownership_open || impl->successor_present || impl->aggregate_open || impl->host_map_applied) {return Code::Busy;}
    if(impl->map_failed || !impl->binding_valid || impl->permutation_pending) {return Code::NeedsPreparation;}
    const auto retained = retain_native_permit(permit);
    if(retained != Code::Ready) {return retained;}
    NativeMarkerOperation window{};
    const auto &a = impl->native_authority;
    if(!a.read_marker_operation(a.context, permit, 0, window)) {return Code::Stale;}
    Storage actual{};
    if(!window.window || !window.working_generation || window.sequence || window.move != NativeHostMove::Window ||
       window.completion != NativeCompletion::Succeeded ||
       window.foreground_instance != impl->exec.impl_instance_id() ||
       !same_binding(window.binding, impl->native_markers) || !impl->read(actual) ||
       !same_storage(actual, window.storage) || !same_marker_binding(actual, impl->marker_binding)) {return Code::Stale;}
    const auto begun = begin_mutation();
    if(begun != Code::Ready && begun != Code::Pending) {return begun;}
    impl->ownership_open = true; impl->native_window = window.window;
    impl->native_operation = 0; impl->native_working_generation = window.working_generation;
    impl->native_owned = window.storage.owned;
    return begun;
}

namespace {
bool same_host_map(const NativeHostMap &a, const NativeHostMap &b) noexcept
{
    return a.destination == b.destination && a.source == b.source && a.count == b.count && a.owned_rows == b.owned_rows &&
        a.source_first == b.source_first && a.source_count == b.source_count &&
        a.destination_first == b.destination_first && a.destination_count == b.destination_count &&
        a.source_role == b.source_role && a.destination_role == b.destination_role;
}
bool same_native_operation(const NativeMarkerOperation &a, const NativeMarkerOperation &b) noexcept
{
    return same_binding(a.binding, b.binding) && same_storage(a.storage, b.storage) &&
        a.window == b.window && a.sequence == b.sequence && a.working_generation == b.working_generation &&
        a.foreground_instance == b.foreground_instance && a.move == b.move && a.completion == b.completion &&
        a.reserved_first == b.reserved_first && a.reserved_count == b.reserved_count &&
        same_host_map(a.first, b.first) && same_host_map(a.second, b.second);
}
bool host_map_indices(const NativeHostMap &map, size_t ordinal, size_t &source, size_t &destination) noexcept
{
    if(map.source) {
        if(map.source[ordinal] < 0 || map.destination[ordinal] < 0) {return false;}
        source = size_t(map.source[ordinal]); destination = size_t(map.destination[ordinal]);
    } else {source = map.source_first + ordinal; destination = map.destination_first + ordinal;}
    return source >= map.source_first && source-map.source_first < map.source_count &&
        destination >= map.destination_first && destination-map.destination_first < map.destination_count;
}
bool disjoint_map_storage(const int *map, size_t count, const void *storage, size_t bytes) noexcept
{
    if(!count || !bytes) {return true;}
    const uintptr_t begin = reinterpret_cast<uintptr_t>(map), other = reinterpret_cast<uintptr_t>(storage);
    if(count > UINTPTR_MAX/sizeof(int) || begin > UINTPTR_MAX-count*sizeof(int) || other > UINTPTR_MAX-bytes) {return false;}
    return begin+count*sizeof(int) <= other || other+bytes <= begin;
}
bool valid_host_map(const Impl &impl, const NativeHostMap &map, size_t particle_capacity,
                    size_t reserved_first, size_t reserved_count, bool swap, bool sequential) noexcept
{
    const size_t capacity = std::min(impl.bytes.capacity, particle_capacity);
    if((!sequential && map.count > capacity) || map.owned_rows != impl.native_owned || map.owned_rows > capacity ||
       (map.count && (!map.source_count || !map.destination_count)) ||
       map.source_first > map.owned_rows || map.source_count > map.owned_rows-map.source_first ||
       map.destination_first > capacity || map.destination_count > capacity-map.destination_first ||
       reserved_first > capacity || reserved_count > capacity-reserved_first ||
       (reserved_count && reserved_first < map.owned_rows) ||
       map.source_role != NativeRowRole::Owned ||
       (map.destination_role != NativeRowRole::Owned && map.destination_role != NativeRowRole::ReservedDestination &&
        map.destination_role != NativeRowRole::MixedOwnedAndReserved) ||
       (swap && map.destination_role != NativeRowRole::Owned) || bool(map.source) != bool(map.destination) ||
       (map.destination_role == NativeRowRole::Owned &&
        (map.destination_first > map.owned_rows || map.destination_count > map.owned_rows-map.destination_first))) {return false;}
    if(map.destination_role == NativeRowRole::ReservedDestination &&
       (!reserved_count || map.destination_first < reserved_first ||
        map.destination_first > reserved_first+reserved_count ||
        map.destination_count > reserved_first+reserved_count-map.destination_first)) {return false;}
    const bool mixed = map.destination_role == NativeRowRole::MixedOwnedAndReserved;
    if(mixed && (!reserved_count || reserved_first != map.owned_rows ||
       map.destination_first >= map.owned_rows || map.destination_first+map.destination_count <= map.owned_rows ||
       map.destination_first+map.destination_count > reserved_first+reserved_count)) {return false;}
    if(!map.source) {
        if(map.count > map.source_count || map.count > map.destination_count) {return false;}
    } else {
        if(reinterpret_cast<uintptr_t>(map.source)%alignof(int) || reinterpret_cast<uintptr_t>(map.destination)%alignof(int)) {return false;}
        if(map.count > UINTPTR_MAX/sizeof(int)) {return false;}
        const int *maps[2] = {map.source, map.destination};
        for(const auto *indices : maps) {
            if(reinterpret_cast<uintptr_t>(indices) > UINTPTR_MAX-map.count*sizeof(int)) {return false;}
            if(!disjoint_map_storage(indices, map.count, impl.markers.data(), impl.bytes.marker_bytes) ||
               !disjoint_map_storage(indices, map.count, impl.host_gathered.data(), capacity*sizeof(ml_owner::Handle)) ||
               !disjoint_map_storage(indices, map.count, impl.host_seen.data(), capacity*sizeof(size_t))) {return false;}
        }
    }
    bool writes_owned = false, writes_reserved = false;
    for(size_t j = 0; j < map.count; ++j) {
        size_t source, destination;
        if(!host_map_indices(map, j, source, destination)) {return false;}
        writes_owned = writes_owned || destination < map.owned_rows;
        writes_reserved = writes_reserved || destination >= map.owned_rows;
    }
    return !mixed || (writes_owned && writes_reserved);
}
} // namespace

Code Publisher::apply_native_host_operation(uint64_t permit, uint64_t sequence)
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl || !impl->native_registered || !impl->ownership_open) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(impl->map_failed) {return Code::Invalid;}
    if(impl->lease || impl->successor_present || impl->aggregate_open ||
       (impl->inflight && impl->last.operation != Operation::Revoke)) {return Code::Busy;}
    const auto &a = impl->native_authority;
    if(permit != impl->native_permit || !a.permit_current(a.context, permit) || !sequence) {return Code::Stale;}
    if(impl->native_operation == UINT64_MAX) {return Code::Exhausted;}
    if(sequence != impl->native_operation+1) {return Code::Stale;}
    NativeMarkerOperation operation{};
    if(!a.read_marker_operation(a.context, permit, sequence, operation)) {return Code::Stale;}
    if(operation.window != impl->native_window || operation.sequence != sequence ||
       operation.working_generation <= impl->native_working_generation ||
       operation.foreground_instance != impl->exec.impl_instance_id() ||
       !same_binding(operation.binding, impl->native_markers)) {return Code::Stale;}
    if(operation.completion == NativeCompletion::Pending) {return Code::Pending;}
    Storage actual{};
    if(operation.completion != NativeCompletion::Succeeded || !impl->read(actual) || !same_storage(actual, operation.storage) ||
       operation.storage.owned > impl->native_owned ||
       actual.source_identity != impl->marker_binding.source_identity ||
       actual.particles != impl->marker_binding.particles || actual.cells != impl->marker_binding.cells ||
       actual.storage_generation != impl->marker_binding.storage_generation ||
       actual.particle_capacity != impl->marker_binding.particle_capacity || actual.cell_slots != impl->marker_binding.cell_slots) {
        return Code::Stale;
    }
    const bool swap = operation.move == NativeHostMove::Swap;
    const bool two_phase = operation.move == NativeHostMove::TwoPhase;
    const bool sequential = operation.move == NativeHostMove::SequentialCopy;
    if(operation.move != NativeHostMove::Copy && !swap && !two_phase && !sequential && operation.move != NativeHostMove::Memmove) {return Code::Invalid;}
    if(!valid_host_map(*impl, operation.first, actual.particle_capacity, operation.reserved_first, operation.reserved_count, swap, sequential) ||
       (two_phase && !valid_host_map(*impl, operation.second, actual.particle_capacity, operation.reserved_first, operation.reserved_count, false, false)) ||
       (!two_phase && operation.second.count) ||
       (operation.move == NativeHostMove::Memmove && operation.first.source)) {return Code::Invalid;}
    const auto &first = operation.first;
    const auto &second = operation.second;
    // Clear only touched entries, never all reserved rows on an active batch.
    for(size_t j = 0; j < first.count; ++j) {
        size_t source, destination; host_map_indices(first, j, source, destination);
        impl->host_seen(destination) = 0;
        if(swap || sequential || operation.move == NativeHostMove::Copy) {impl->host_seen(source) = 0;}
    }
    if(two_phase) {
        for(size_t j = 0; j < second.count; ++j) {
            size_t source, destination; host_map_indices(second, j, source, destination);
            impl->host_seen(source) = 0; impl->host_seen(destination) = 0;
        }
    }
    for(size_t j = 0; j < first.count; ++j) {
        size_t source, destination; host_map_indices(first, j, source, destination);
        if((!sequential && impl->host_seen(destination)) ||
           (swap && source != destination && impl->host_seen(source))) {return Code::Invalid;}
        const auto previous = sequential ? impl->host_seen(source) : 0;
        const auto handle = previous ? impl->host_gathered(source) : impl->markers(source);
        if(!handle || (swap && !impl->markers(destination))) {return Code::Invalid;}
        if(sequential) {
            impl->host_gathered(destination) = handle;
            impl->host_seen(destination) = 1;
        } else {
            impl->host_gathered(j) = handle;
            impl->host_seen(destination) = j+1;
        }
        if(swap) {impl->host_seen(source) = j+1;}
    }
    if(operation.move == NativeHostMove::Copy) {
        for(size_t j = 0; j < first.count; ++j) {
            size_t source, destination; host_map_indices(first, j, source, destination);
            if(source != destination && impl->host_seen(source)) {return Code::Invalid;}
        }
    }
    if(two_phase) {
        // Validate effective post-gas sources before the first canonical write.
        for(size_t j = 0; j < second.count; ++j) {
            size_t source, destination; host_map_indices(second, j, source, destination);
            const size_t gas = impl->host_seen(source);
            if(!(gas ? impl->host_gathered(gas-1) : impl->markers(source))) {return Code::Invalid;}
        }
        for(size_t j = 0; j < second.count; ++j) {
            size_t source, destination; host_map_indices(second, j, source, destination);
            impl->host_seen(destination) = 0;
        }
        for(size_t j = 0; j < second.count; ++j) {
            size_t source, destination; host_map_indices(second, j, source, destination);
            if(impl->host_seen(destination)) {return Code::Invalid;}
            impl->host_seen(destination) = 1;
        }
    }
    NativeMarkerOperation current{};
    Storage current_storage{};
    if(!a.permit_current(a.context, permit) || !a.read_marker_operation(a.context, permit, sequence, current) ||
       !same_native_operation(current, operation) || !impl->read(current_storage) ||
       !same_storage(current_storage, actual)) {return Code::Stale;}
    if(row_binding_watermark_ == UINT64_MAX) {return Code::Exhausted;}
    impl->row_binding_id = ++row_binding_watermark_;
    impl->binding_valid = false;
    if(operation.move == NativeHostMove::Memmove && first.count) {
        std::memmove(impl->markers.data()+first.destination_first, impl->markers.data()+first.source_first,
                     first.count*sizeof(ml_owner::Handle));
    } else for(size_t j = 0; j < first.count; ++j) {
        size_t source, destination; host_map_indices(first, j, source, destination);
        if(sequential) {impl->markers(destination) = impl->markers(source);}
        else {
            if(swap) {impl->markers(source) = impl->markers(destination);}
            impl->markers(destination) = impl->host_gathered(j);
        }
    }
    if(two_phase) {
        for(size_t j = 0; j < second.count; ++j) {
            size_t source, destination; host_map_indices(second, j, source, destination);
            impl->host_gathered(j) = impl->markers(source);
        }
        for(size_t j = 0; j < second.count; ++j) {
            size_t source, destination; host_map_indices(second, j, source, destination);
            impl->markers(destination) = impl->host_gathered(j);
        }
    }
    impl->native_operation = sequence; impl->native_working_generation = operation.working_generation;
    impl->native_owned = operation.storage.owned;
    return Code::Ready;
}

Code Publisher::publish()
{return publish(0);}

Code Publisher::publish(uint64_t permit)
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(impl->inflight || impl->lease || impl->published || impl->aggregate_open ||
       impl->mutation_requested) {return Code::Busy;}
    if(!impl->projection_current()) {return Code::NeedsPreparation;}
    if(impl->map_failed) {return Code::Invalid;}
    if(impl->ownership_open) {return Code::NeedsPreparation;}
    if(impl->native_registered && (!impl->native_markers.generation ||
       !same_allocation(impl->native_markers.allocation, {impl->markers.data(), impl->bytes.capacity}))) {
        return Code::NeedsPreparation;
    }
    if(permit) {
        const auto retained = retain_native_permit(permit);
        if(retained != Code::Ready) {return retained;}
    }
    if(!native_binding_current(*impl)) {return Code::Stale;}
    if(impl->successor_present) {return Code::NeedsPreparation;}
    if(!impl->binding_valid || impl->permutation_pending) {return Code::NeedsPreparation;}
    if(generation_ == UINT64_MAX) {return impl->fail(Code::Exhausted, generation_, Operation::Publish);}
    Storage native{};
    if(!impl->read(native)) {return impl->fail(Code::Stale, generation_, Operation::Publish);}
    if(!same_marker_binding(native, impl->marker_binding)) {
        return impl->fail(Code::NeedsPreparation, generation_, Operation::Publish);
    }
    // Startup owner cardinality is unchanged by a pure permutation. Creation,
    // import and retirement require their native lifecycle attachment receipts.
    if(native.owned != impl->bytes.owners) {return impl->fail(Code::NeedsPreparation, generation_, Operation::Publish);}
    if(native.readability == Readability::Unprepared) {return impl->fail(Code::NeedsPreparation, generation_, Operation::Publish);}
    if(native.readability != Readability::NativeHost && native.readability != Readability::NativeBackend) {
        return impl->fail(Code::Invalid, generation_, Operation::Publish);
    }
    if constexpr(!host_backend) {
        if(native.readability != Readability::NativeBackend ||
           native.foreground_instance != impl->exec.impl_instance_id() ||
           !native.gpu_phase_sequence || !native.gpu_phase_completed) {
            return impl->fail(Code::NeedsPreparation, generation_, Operation::Publish);
        }
        const auto done = native.gpu_phase_completed->query();
        if(done == GIZMO_GPU_EVENT_NOT_READY) {
            return impl->fail(Code::NeedsPreparation, generation_, Operation::Publish);
        }
        if(done != GIZMO_GPU_EVENT_COMPLETE) {
            // A native producer supplied this recorded phase event. Its error
            // cannot distinguish an invalid event from a failed GPU context;
            // quarantine all retained buffers rather than issue GPU frees.
            impl->poisoned = true;
            return impl->fail(Code::IntegrityFault, generation_, Operation::Publish);
        }
    }
    ++generation_; impl->native = native;
    impl->revoke_completed = false; impl->permutation_completed = false;
    ml_state::DeviceNativeControl control{};
    control.particles = native.particles; control.cells = native.cells;
    control.particle_stride = impl->registration.layout.particle_bytes;
    control.cell_stride = impl->registration.layout.cell_bytes;
    control.num_owned = native.owned; control.cell_slots = native.cell_slots;
    control.marker_base = reinterpret_cast<const unsigned char *>(impl->markers.data());
    control.marker_stride = sizeof(ml_owner::Handle);
    control.owner_slots = impl->lookup.data(); control.owner_capacity = impl->bytes.lookup_slots;
    control.layout_epoch = generation_; control.phase = native.phase;
    control.placement_epoch = native.placement_generation;
    control.owner_epoch = impl->table.projection_revision();
    control.layout_fingerprint = impl->registration.layout.fingerprint;
    control.schema = impl->registration.layout.schema; control.source_identity = native.source_identity;
    control.particle_allocation = native.particle_allocation;
    control.cell_allocation = native.cell_allocation;
    // Only actual native authority can attest continuity. Legacy sources keep
    // zero provenance and retain the existing exact-publication contract.
    if(impl->native_registered && impl->native_markers.generation && impl->row_binding_id) {
        const auto scope = impl->table.scope();
        control.row_binding = {scope.incarnation, scope.issuer, impl->row_binding_id,
            native.storage_generation, native.layout_generation, impl->native_markers.generation};
    }
    // Native phase accessibility and software exclusion grant read authority;
    // allocation kind and preferred placement do not. Actual HBM/ATS/managed
    // location remains a native cost fact rather than a permission veto.
    control.flags = ml_state::device_native_ready | ml_state::device_native_readable;
    impl->expected = control; impl->host_control() = control;
    impl->inflight = true; impl->last = {generation_, 0, 0, Operation::Publish};
    try {
        Kokkos::deep_copy(impl->exec, impl->control, impl->host_control);
        return queue_status(*impl, generation_, Operation::Publish);
    } catch(...) {impl->poisoned = true; return impl->fail(Code::IntegrityFault, generation_, Operation::Publish);}
}

Code Publisher::enqueue_owner_projection()
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(impl->projection_current()) {return Code::Ready;}
    if(impl->projection_inflight || impl->lease || impl->published || !impl->closing ||
       impl->successor_present || (impl->inflight && impl->last.operation != Operation::Revoke)) {return Code::Busy;}
    if(impl->projection_rebase || impl->table.projection_full_rebase_required()) {return Code::NeedsPreparation;}
    return queue_projection(*impl, impl->lookup, impl->patch, false);
}
Code Publisher::poll_owner_projection(OwnerProjectionStatus &out)
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {out = {}; return Code::NeedsPreparation;}
    const auto code = observe_projection(*impl, out);
    // A completed historical receipt does not certify the current Table.
    return code == Code::Ready && !impl->projection_current() ? Code::NeedsPreparation : code;
}

Code Publisher::poll(Status &out)
{
    out = {};
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {out = impl->last; return Code::IntegrityFault;}
    if(impl->inflight) {
        const auto result = impl->completion.query();
        if(result == GIZMO_GPU_EVENT_NOT_READY) {return Code::Pending;}
        if(result != GIZMO_GPU_EVENT_COMPLETE) {
            impl->poisoned = true; impl->fail(Code::IntegrityFault, generation_, impl->last.operation);
            out = impl->last; return Code::IntegrityFault;
        }
        impl->inflight = false;
        const auto operation = impl->last.operation;
        impl->last = impl->host_status();
        if(!impl->last.complete || impl->last.generation != generation_ || impl->last.operation != operation) {
            impl->poisoned = true; impl->published = false; impl->binding_valid = false;
            impl->aggregate_open = false; impl->map_failed = true;
            impl->fail(Code::IntegrityFault, generation_, operation);
            out = impl->last; return Code::IntegrityFault;
        }
        if(impl->last.fault == uint32_t(Code::IntegrityFault)) {
            impl->poisoned = true; impl->published = false; impl->binding_valid = false;
            impl->aggregate_open = false; impl->map_failed = true;
            out = impl->last; return Code::IntegrityFault;
        }
        if(impl->last.operation == Operation::ReleaseLease) {
            if(impl->lease) {
                impl->lease->publisher_ = nullptr; impl->lease->ticket_ = 0; impl->lease->generation_ = 0;
                impl->lease = nullptr;
            }
        } else if(impl->last.operation == Operation::Publish) {
            if(!impl->last.fault && !impl->current()) {impl->fail(Code::Stale, generation_, Operation::Publish);}
            impl->published = !impl->last.fault;
            if(impl->published) {impl->mutating = false; impl->closing = impl->mutation_requested;}
            else {impl->mutating = false;} // the next mutation must enqueue a real device revoke
        } else if(impl->last.operation == Operation::Revoke) {
            impl->published = false; impl->mutating = !impl->last.fault;
            impl->revoke_completed = !impl->last.fault;
            if(impl->last.fault) {impl->fail_aggregate();}
        } else if(impl->last.operation == Operation::Grow) {
            if(impl->projection_inflight) {
                OwnerProjectionStatus projection{};
                if(observe_projection(*impl, projection) != Code::Ready) {
                    // Grow projects a host-prevalidated immutable full image.
                    // A device rejection here is an invariant breach; retain
                    // all backing and quarantine rather than accept a successor.
                    impl->table.require_full_projection(); impl->projection_rebase = true;
                    impl->growth_failed = true; impl->published = false; impl->poisoned = true;
                    impl->fail(Code::IntegrityFault, generation_, Operation::Grow);
                    out = impl->last; return Code::IntegrityFault;
                }
            }
            if(impl->last.generation != impl->growth_generation ||
               impl->last.covered_revoke != impl->growth_covered_revoke ||
               impl->last.covered_revoke != impl->revoke_generation || !impl->successor_present) {
                impl->poisoned = true; impl->published = false;
                impl->fail(Code::IntegrityFault, generation_, Operation::Grow);
                out = impl->last; return Code::IntegrityFault;
            }
            impl->published = false; impl->closing = true;
            impl->growth_completed = !impl->last.fault;
            impl->growth_failed = impl->growth_failed || impl->last.fault != 0;
            impl->mutating = !impl->last.fault;
            impl->revoke_completed = !impl->last.fault;
            if(impl->last.fault) {impl->fail_aggregate();}
        } else if(impl->last.operation == Operation::Permute) {
            impl->map_failed = impl->map_failed || impl->last.fault != 0; // durable source closure survives queued completion
            impl->permutation_completed = !impl->last.fault;
            // A staged map follows this publisher's revoke on the same queue.
            impl->revoke_completed = !impl->last.fault;
            if(impl->last.fault) {impl->fail_aggregate();}
        }
    }
    out = impl->last;
    return out.fault ? Code(out.fault) : (out.complete ? Code::Ready : Code::Pending);
}

Code Publisher::acquire(ml_state::DeviceExecutionRef reference, Lease &lease)
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(impl->inflight || impl->closing || impl->lease || lease.publisher_) {return Code::Busy;}
    if(!impl->same_exec(reference)) {return Code::Invalid;}
    if(!impl->published || !impl->current() || !impl->projection_current() || !native_binding_current(*impl)) {return Code::Stale;}
    if(lease_watermark_ == UINT64_MAX) {return Code::Exhausted;}
    lease.publisher_ = this; lease.ticket_ = ++lease_watermark_; lease.generation_ = generation_;
    impl->lease = &lease; return Code::Ready;
}
bool Publisher::read_lease(const Lease &lease, ml_state::DeviceNativeView &out) const noexcept
{
    out = {};
    const auto *impl = static_cast<const Impl *>(impl_);
    if(!impl || impl->poisoned || impl->inflight || !impl->published || impl->lease != &lease ||
       lease.publisher_ != this || !lease.ticket_ || lease.generation_ != generation_ ||
       !impl->current() || !impl->projection_current() || !native_binding_current(*impl)) {return false;}
    out = {impl->control.data(), impl->expected}; return true;
}
bool Lease::read(void *context, ml_state::DeviceNativeView &out) noexcept
{
    out = {};
    auto *publisher = static_cast<Publisher *>(context);
    if(!publisher) {return false;}
    const auto *impl = static_cast<const Impl *>(publisher->impl_);
    return impl && impl->lease && publisher->read_lease(*impl->lease, out);
}
ml_state::DeviceNativeSource Lease::source() noexcept
{
    // Source belongs to the persistent producer registration. It can serve a
    // retained snapshot after native remapping only under a NEW current lease.
    return publisher_ ? ml_state::DeviceNativeSource{&Lease::read, publisher_} : ml_state::DeviceNativeSource{};
}
Code Publisher::release_lease(Lease &lease)
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl || impl->lease != &lease || lease.publisher_ != this) {return Code::Invalid;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(impl->inflight) {return Code::Pending;}
    if(generation_ == UINT64_MAX) {return Code::Exhausted;}
    ++generation_; impl->inflight = true;
    impl->last = {generation_, 0, 0, Operation::ReleaseLease};
    try {return queue_status(*impl, generation_, Operation::ReleaseLease);}
    catch(...) {impl->poisoned = true; return impl->fail(Code::IntegrityFault, generation_, Operation::ReleaseLease);}
}
Code Lease::release()
{return publisher_ ? publisher_->release_lease(*this) : Code::Ready;}
Lease::~Lease()
{if(publisher_) {lifetime_fault("REVIEWED_HARD_MID_PROTOCOL: native lease destroyed before consumer completion was observed");}}

Code Publisher::begin_mutation()
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    impl->mutation_requested = true;
    impl->closing = true; // existing lease remains usable for native recovery
    if(impl->inflight && impl->last.operation == Operation::ReleaseLease) {
        // The native foreground drain may have completed this release before
        // its consumer observed host status. One query clears that bookkeeping.
        Status status{}; const auto released = poll(status);
        if(released != Code::Ready && released != Code::Pending) {return released;}
    }
    if(impl->aggregate_open) {return Code::Busy;}
    if(impl->lease) {return Code::Busy;}
    if(impl->inflight) {
        if(impl->last.operation != Operation::Revoke &&
           !(impl->last.operation == Operation::Grow &&
             impl->growth_covered_revoke == impl->revoke_generation)) {return Code::Busy;}
        impl->mutation_requested = false;
        return Code::Pending;
    }
    if(impl->mutating && impl->revoke_completed) {
        impl->mutation_requested = false;
        return Code::Ready;
    }
    if(generation_ == UINT64_MAX) {return Code::Exhausted;}
    ++generation_; impl->inflight = true; impl->revoke_completed = false;
    impl->revoke_generation = generation_;
    impl->expected.flags = 0; impl->host_control() = impl->expected;
    impl->published = false; impl->last = {generation_, 0, 0, Operation::Revoke};
    try {
        Kokkos::deep_copy(impl->exec, impl->control, impl->host_control);
        impl->mutation_requested = false;
        return queue_status(*impl, generation_, Operation::Revoke);
    } catch(...) {impl->poisoned = true; return impl->fail(Code::IntegrityFault, generation_, Operation::Revoke);}
}

Code Publisher::begin_host_permutation(ml_state::DeviceExecutionRef reference, size_t expected_blocks)
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(!expected_blocks || !impl->same_exec(reference)) {return Code::Invalid;}
    impl->mutation_requested = true;
    impl->closing = true;
    if(impl->aggregate_open) {return Code::Busy;}
    if(impl->successor_present) {return Code::Busy;}
    if(impl->ownership_open) {return Code::Busy;}
    if(impl->map_failed) {return Code::Invalid;}
    if(!impl->binding_valid || impl->permutation_pending) {return Code::NeedsPreparation;}
    // begin_mutation observes a completed ReleaseLease once before checking
    // lease/inflight state, including release progress observed by consumers.
    const auto begun = begin_mutation();
    if(begun != Code::Ready && begun != Code::Pending) {return begun;}
    impl->aggregate_open = true; impl->aggregate_failed = false;
    impl->aggregate_prefix = 0; impl->aggregate_blocks = 0;
    impl->aggregate_expected_blocks = expected_blocks;
    return begun;
}
Code Publisher::stage_host_permutation(Permutation map)
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(impl->lease || (impl->inflight && impl->last.operation != Operation::Revoke)) {return Code::Busy;}
    if(!impl->aggregate_open || impl->published || impl->aggregate_failed || impl->map_failed) {return Code::Invalid;}
    // A device map must never be read by this host staging operation.
    if(map.space != MapSpace::Host || map.first != impl->aggregate_prefix ||
       impl->aggregate_blocks >= impl->aggregate_expected_blocks || !valid_map(map, impl->native.owned)) {
        return impl->fail_aggregate();
    }
    const auto *input = static_cast<const unsigned char *>(map.indices);
    for(size_t i = 0; i < map.count; ++i) {
        const size_t source = map_index(input, map.stride, map.index_offset, map.index, i);
        if(source < map.first || source-map.first >= map.count) {
            return impl->fail_aggregate();
        }
        impl->host_indices(map.first+i) = source;
    }
    impl->aggregate_prefix += map.count; ++impl->aggregate_blocks;
    return Code::Ready;
}
Code Publisher::seal_host_permutation()
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(!impl->aggregate_open) {return Code::Invalid;}
    if(impl->aggregate_failed || impl->aggregate_prefix != impl->native.owned ||
       impl->aggregate_blocks != impl->aggregate_expected_blocks) {return impl->fail_aggregate();}
    const Permutation aggregate{impl->host_indices.data(), impl->native.owned*sizeof(size_t),
        sizeof(size_t), 0, 0, impl->native.owned, Index::Size, MapSpace::Host};
    const auto submitted = enqueue_permutation(aggregate, true);
    if(submitted == Code::Pending) {impl->aggregate_open = false;}
    else {impl->fail_aggregate();}
    return submitted;
}
Code Publisher::seal_native_host_permutation(uint64_t expected_revoke)
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    // Never alter last or pinned status/control: the own Revoke may still be
    // using those disjoint buffers. Native authority excludes payload readers.
    if(!impl->aggregate_open || impl->host_map_applied) {return Code::Invalid;}
    const bool chain_revoke = impl->inflight && impl->last.operation == Operation::Revoke &&
        impl->last.generation == expected_revoke;
    if(impl->lease || impl->successor_present || (impl->inflight && !chain_revoke)) {return Code::Busy;}
    if(!expected_revoke || expected_revoke != impl->revoke_generation ||
       !impl->closing || impl->published || impl->map_failed || !impl->binding_valid ||
       impl->permutation_pending || (!chain_revoke && (!impl->mutating || !impl->revoke_completed)) ||
       impl->aggregate_failed || impl->aggregate_prefix != impl->native.owned ||
       impl->aggregate_blocks != impl->aggregate_expected_blocks) {return impl->fail_aggregate();}
    Storage native{};
    if(!impl->read(native) || !same_marker_binding(native, impl->marker_binding)) {return impl->fail_aggregate();}
    const size_t owned = native.owned;
    for(size_t row = 0; row < owned; ++row) {impl->host_seen(row) = 0;}
    for(size_t row = 0; row < owned; ++row) {
        const size_t source = impl->host_indices(row);
        if(source >= owned || impl->host_seen(source)) {return impl->fail_aggregate();}
        const auto handle = impl->markers(source);
        if(!handle) {return impl->fail_aggregate();}
        impl->host_seen(source) = 1;
        impl->host_gathered(row) = handle;
    }
    Storage current{};
    if(!impl->read(current) || !same_marker_binding(current, native)) {return impl->fail_aggregate();}
    // Validation is complete. Close aggregate admission and invalidate the old
    // binding before any canonical write, making application strictly one-shot.
    if(row_binding_watermark_ == UINT64_MAX) {return Code::Exhausted;}
    impl->row_binding_id = ++row_binding_watermark_;
    impl->aggregate_open = false; impl->binding_valid = false;
    impl->permutation_pending = true; impl->permutation_completed = false;
    impl->host_map_applied = true; impl->host_map_revoke = expected_revoke;
    for(size_t row = 0; row < owned; ++row) {impl->markers(row) = impl->host_gathered(row);}
    return Code::Ready;
}
Code Publisher::permute(Permutation map)
{return enqueue_permutation(map, false);}
namespace {
Code enqueue_native_permutation(Impl *impl, Permutation map, bool staged, uint64_t &watermark,
                                uint64_t &row_watermark)
{
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(impl->ownership_open) {return Code::Busy;}
    if(!impl->projection_current()) {return Code::NeedsPreparation;}
    const bool chain_revoke = staged && impl->inflight && impl->last.operation == Operation::Revoke;
    if(impl->lease || (impl->inflight && !chain_revoke) || (impl->aggregate_open && !staged)) {return Code::Busy;}
    if((!impl->mutating && !chain_revoke) || impl->published || impl->map_failed) {return Code::Invalid;}
    if(!impl->binding_valid || impl->permutation_pending) {return Code::NeedsPreparation;}
    if(!valid_map(map, impl->native.owned)) {return Code::Invalid;}
    if(watermark == UINT64_MAX || row_watermark == UINT64_MAX) {return Code::Exhausted;}
    const auto *input = static_cast<const unsigned char *>(map.indices);
    if(map.space == MapSpace::Host && !staged) {
        for(size_t i = 0; i < map.count; ++i) {
            impl->host_indices(i) = map_index(input, map.stride, map.index_offset, map.index, i);
        }
    }
    // Staged host_indices are disjoint from the pending revoke's pinned
    // host_control. No control source is overwritten. Same-instance queue
    // ordering completes revoke/status copies before this mapper uses status;
    // only the latest final event/generation is observed by poll.
    // Retain the premap binding, but revoke its row authority before dispatch.
    // Only an explicit completed native permutation receipt may rebind it.
    impl->row_binding_id = ++row_watermark;
    impl->binding_valid = false; impl->permutation_pending = true;
    impl->permutation_completed = false;
    ++watermark; impl->inflight = true; impl->mutating = true;
    impl->last = {watermark, 0, 0, Operation::Permute};
    const auto status = impl->status;
    const auto markers = impl->markers;
    const auto gathered = impl->gathered;
    const auto seen = impl->seen, indices = impl->indices;
    const auto lookup = impl->lookup;
    const auto first = map.first, count = map.count, slots = impl->bytes.lookup_slots;
    const auto generation = watermark;
    try {
        Kokkos::parallel_for("native marker permutation status", Range(impl->exec, 0, 1), KOKKOS_LAMBDA(size_t) {
            status() = {generation, 0, 0, Operation::Permute};
        });
        if(map.space == MapSpace::Host) {
            Kokkos::deep_copy(impl->exec, Kokkos::subview(indices, std::make_pair(size_t(0), count)),
                Kokkos::subview(impl->host_indices, std::make_pair(size_t(0), count)));
        } else {
            Kokkos::parallel_for("native decode borrowed permutation", Range(impl->exec, 0, count), KOKKOS_LAMBDA(size_t i) {
                indices(i) = map_index(input, map.stride, map.index_offset, map.index, i);
            });
        }
        Kokkos::parallel_for("native clear permutation membership", Range(impl->exec, 0, count), KOKKOS_LAMBDA(size_t i) {
            seen(i) = 0;
        });
        Kokkos::parallel_for("native gather owner permutation", Range(impl->exec, 0, count), KOKKOS_LAMBDA(size_t i) {
            const size_t source = indices(i);
            if(source < first || source-first >= count ||
               Kokkos::atomic_compare_exchange(&seen(source-first), size_t(0), i+1)) {
                Kokkos::atomic_compare_exchange(&status().fault, uint32_t(0), uint32_t(Code::Invalid)); return;
            }
            const auto handle = markers(source);
            if(!handle) {Kokkos::atomic_exchange(&status().fault, uint32_t(Code::Stale)); return;}
            size_t slot = ml_state::device_owner_hash(handle) & (slots-1);
            for(size_t visited = 0; visited < slots; ++visited) {
                const auto owner = lookup(slot);
                if(!owner.handle) {break;}
                if(owner.handle == handle && owner.version && owner.token.incarnation && owner.token.serial) {
                    gathered(i) = handle; return;
                }
                slot = (slot+1) & (slots-1);
            }
            Kokkos::atomic_exchange(&status().fault, uint32_t(Code::Stale));
        });
        Kokkos::parallel_for("native commit owner permutation", Range(impl->exec, 0, count), KOKKOS_LAMBDA(size_t i) {
            if(!status().fault) {markers(first+i) = gathered(i);}
        });
        Kokkos::parallel_for("native seal owner permutation", Range(impl->exec, 0, 1), KOKKOS_LAMBDA(size_t) {
            status().complete = 1;
        });
        Kokkos::deep_copy(impl->exec, impl->host_status, impl->status);
        if(impl->completion.record(impl->exec)) {impl->poisoned = true; return impl->fail(Code::IntegrityFault, watermark, Operation::Permute);}
    } catch(...) {impl->poisoned = true; return impl->fail(Code::IntegrityFault, watermark, Operation::Permute);}
    return Code::Pending;
}
} // namespace
Code Publisher::enqueue_permutation(Permutation map, bool staged)
{return enqueue_native_permutation(static_cast<Impl *>(impl_), map, staged, generation_, row_binding_watermark_);}

Code Publisher::accept_permutation()
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(impl->ownership_open) {return Code::NeedsPreparation;}
    if(impl->inflight || impl->lease || impl->aggregate_open) {return Code::Busy;}
    if(impl->map_failed) {return Code::Invalid;}
    const bool completed_map = impl->host_map_applied
        ? impl->host_map_revoke == impl->revoke_generation
        : impl->permutation_completed;
    if(!impl->closing || !impl->mutating || impl->published || impl->binding_valid ||
       !impl->permutation_pending || !completed_map || !impl->revoke_completed) {
        return Code::NeedsPreparation;
    }
    Storage native{};
    if(!impl->read(native)) {return Code::Stale;}
    if(!same_backing(native, impl->marker_binding) ||
       native.layout_generation <= impl->marker_binding.layout_generation) {return Code::NeedsPreparation;}
    if(row_binding_watermark_ == UINT64_MAX) {return Code::Exhausted;}
    impl->row_binding_id = ++row_binding_watermark_;
    impl->marker_binding = native; impl->native = native;
    impl->binding_valid = true; impl->permutation_pending = false;
    impl->permutation_completed = false;
    impl->host_map_applied = false; impl->host_map_revoke = 0;
    return Code::Ready;
}

uint64_t Publisher::revoke_generation() const noexcept
{const auto *impl = static_cast<const Impl *>(impl_); return impl ? impl->revoke_generation : 0;}

Code Publisher::prepare_capacity_growth(size_t capacity)
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(capacity <= impl->bytes.capacity && impl->projection_current()) {return Code::Ready;}
    if(capacity <= impl->bytes.capacity && !impl->projection_rebase &&
       !impl->table.projection_full_rebase_required() &&
       impl->projected.lookup == impl->lookup.data() &&
       impl->projected.buckets == impl->table.projection_bucket_count() &&
       impl->projected.layout == impl->table.projection_layout()) {
        // Ordinary revision debt belongs to the sparse projection queue.
        // Capacity preparation must never turn it into a full-table fallback.
        return Code::NeedsPreparation;
    }
    capacity = std::max(capacity, impl->bytes.capacity);
    if(!Kokkos::is_initialized() || Kokkos::is_finalized()) {return Code::Invalid;}
    if(impl->projection_inflight || impl->lease || impl->aggregate_open || impl->successor_present || impl->retired_present ||
       impl->ownership_open ||
       (impl->inflight && impl->last.operation != Operation::Revoke)) {return Code::Busy;}
    if(impl->map_failed || !impl->binding_valid || impl->permutation_pending) {return Code::Invalid;}
    if(!impl->closing || !impl->revoke_generation ||
       (!impl->inflight && (!impl->mutating || !impl->revoke_completed))) {return Code::NeedsPreparation;}
    Storage native{};
    if(!impl->read(native) || !same_marker_binding(native, impl->marker_binding) ||
       native.owned != impl->bytes.owners || impl->table.size() != native.owned) {return Code::Stale;}
    // Host allocation/scheduling is externally serialized. Neither a cached
    // Boolean nor a foreground fence proves the independent Engine1 idle.
    if(ml_engine_bg_stream_is_busy()) {return Code::Busy;}
    // Explicit recovery may reuse the revoked dictionary when its actual
    // bucket storage already fits. This queues only a full projection receipt;
    // row backing, native marker acknowledgement and Revoke status stay intact.
    if(capacity == impl->bytes.capacity && capacity <= impl->table.capacity() &&
       impl->lookup.extent(0) == impl->table.projection_bucket_count() &&
       impl->patch.extent(0) >= impl->table.projection_bucket_count()) {
        return queue_projection(*impl, impl->lookup, impl->patch, true);
    }
    if(generation_ == UINT64_MAX) {return Code::Exhausted;}
    Memory next{};
    if(!reservation_memory(capacity, native.owned, next)) {return Code::NeedsPreparation;}
    const size_t buckets = lookup_size(std::max(capacity, impl->table.capacity()));
    size_t lookup_bytes = 0, patch_bytes = 0;
    if(!buckets || !product(buckets, sizeof(ml_state::DeviceOwnerSlot), lookup_bytes) ||
       !product(buckets, sizeof(ml_owner::ProjectionPatch), patch_bytes)) {return Code::NeedsPreparation;}
    next.backend_bytes -= next.lookup_bytes; next.pinned_bytes -= next.projection_patch_bytes;
    if(!add(next.backend_bytes, lookup_bytes) || !add(next.pinned_bytes, patch_bytes)) {return Code::NeedsPreparation;}
    next.lookup_slots = buckets; next.lookup_bytes = lookup_bytes; next.projection_patch_bytes = patch_bytes;
    next.startup_staging_bytes = 0; // full image uses its charged pinned patch
    next.backend_bytes -= next.control_status_bytes;
    next.pinned_bytes -= next.control_status_bytes;
    const bool table_grows = capacity > impl->table.capacity();
    const bool full = table_grows || !impl->projection_current();
    size_t requested_table = 0, peak_table = 0;
    if(!impl->table.reservation_peak_bytes(capacity, requested_table, peak_table)) {return Code::NeedsPreparation;}
    if(!table_grows) {next.host_table_bytes = impl->table_allocated_bytes;}
    // Existing allocations are already deducted from physical headroom. Price
    // only new backing here; retain old+new separately as the Table peak.
    size_t host = next.pinned_bytes, device = next.backend_bytes;
    if(!full) {device -= next.lookup_bytes; host -= next.projection_patch_bytes;}
    if(!add(host, next.host_map_bytes)) {return Code::NeedsPreparation;}
    if(!add(host, requested_table)) {return Code::NeedsPreparation;}
    if constexpr(host_backend) {if(!add(host, device)) {return Code::NeedsPreparation;} device = 0;}
    if(!gizmo_tree_speculative_grow_fits(host, device)) {return Code::NeedsPreparation;}
    impl->successor_present = true; impl->growth_completed = false; impl->growth_failed = false;
    impl->successor.bytes = next; impl->growth_binding = impl->marker_binding;
    impl->growth_projection = full;
    impl->closing = true; impl->published = false;
    auto &r = impl->successor;
    try {
        r.markers = Markers(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlng_mark"), capacity);
        r.gathered = Buffer<ml_owner::Handle>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlng_gath"), capacity);
        r.indices = Buffer<size_t>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlng_idx"), capacity);
        r.seen = Buffer<size_t>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlng_seen"), capacity);
        r.host_gathered = HostHandles(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlnh_gath"), capacity);
        r.host_seen = HostSeen(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlnh_seen"), capacity);
        if(full) {
            r.lookup = Buffer<ml_state::DeviceOwnerSlot>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlng_lookup"), next.lookup_slots);
            r.patch = ProjectionPatch(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlng_patch"), next.lookup_slots);
        }
        r.host_indices = decltype(r.host_indices)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlng_hostidx"), capacity);
        impl->table_growth_peak_bytes = peak_table;
        if(impl->table.reserve(capacity) != ml_owner::Status::Ready) {
            impl->growth_failed = true; return Code::NeedsPreparation;
        }
        if(!impl->table.allocated_bytes(impl->table_allocated_bytes)) {lifetime_fault("REVIEWED_HARD_MID_PROTOCOL: native Table allocation accounting failed");}
        if(impl->table.projection_full_rebase_required()) {impl->projection_rebase = true;}
    } catch(...) {
        // Successfully acquired views remain owned, even on a partial failure.
        // Only explicit idle reclamation may destroy them.
        impl->growth_failed = true; return Code::NeedsPreparation;
    }
    if(full) {
        const auto queued = queue_projection(*impl, r.lookup, r.patch, true);
        if(queued != Code::Pending) {impl->growth_failed = true; return queued;}
    }
    impl->growth_generation = ++generation_;
    impl->growth_covered_revoke = impl->revoke_generation;
    impl->inflight = true; impl->revoke_completed = false;
    impl->last = {generation_, 0, 0, Operation::Grow, impl->growth_covered_revoke, 0};
    try {
        Kokkos::parallel_for("mlng_start", growth_range(impl->exec, 1),
            GrowthStart{impl->status, generation_, impl->growth_covered_revoke});
        Kokkos::parallel_for("mlng_rows", growth_range(impl->exec, capacity),
            GrowthRows{impl->markers, r.markers, r.indices, r.seen, native.owned});
        Kokkos::parallel_for("mlng_finish", growth_range(impl->exec, 1),
            GrowthFinish{impl->status, impl->projection, impl->table.size(), full});
        Kokkos::deep_copy(impl->exec, impl->host_status, impl->status);
        if(impl->completion.record(impl->exec)) {
            impl->poisoned = true; return impl->fail(Code::IntegrityFault, generation_, Operation::Grow);
        }
    } catch(...) {
        impl->poisoned = true; return impl->fail(Code::IntegrityFault, generation_, Operation::Grow);
    }
    return Code::Pending;
}

Code Publisher::accept_capacity_growth()
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(!impl->successor_present) {
        // An in-place full recovery has no Grow receipt or successor to accept.
        // Observe only its own event; do not certify a queued image as current.
        if(impl->projection_inflight && impl->projection_expected.receipt.full &&
           impl->projection_target == impl->lookup.data()) {
            OwnerProjectionStatus status{};
            return poll_owner_projection(status);
        }
        return impl->projection_rebase || impl->table.projection_full_rebase_required()
            ? Code::NeedsPreparation : Code::Ready;
    }
    if(impl->inflight) {
        if(impl->last.operation != Operation::Grow) {return Code::Busy;}
        Status status{}; const auto code = poll(status);
        if(code != Code::Ready) {return code;}
    }
    if(impl->lease || impl->aggregate_open || impl->retired_present) {return Code::Busy;}
    if(impl->growth_failed || impl->map_failed) {return Code::Invalid;}
    if(!impl->growth_completed || !impl->closing || !impl->mutating || !impl->revoke_completed ||
       !impl->binding_valid || impl->permutation_pending ||
       generation_ != impl->growth_generation || impl->revoke_generation != impl->growth_covered_revoke) {
        return Code::NeedsPreparation;
    }
    Storage native{};
    if(!impl->read(native)) {return Code::Stale;}
    const auto &bound = impl->growth_binding;
    if(native.source_identity != bound.source_identity || native.owned != bound.owned ||
       native.layout_generation != bound.layout_generation || native.storage_generation < bound.storage_generation ||
       (native.storage_generation == bound.storage_generation && !same_backing(native, bound)) ||
       impl->table.size() != bound.owned) {return Code::Stale;}
    auto &r = impl->successor;
    const auto old = impl->bytes;
    if(impl->projection_inflight || (impl->growth_projection
       ? (impl->projected.lookup != r.lookup.data() || impl->projected.buckets != impl->table.projection_bucket_count() ||
          impl->projected.layout != impl->table.projection_layout() || impl->projected.revision != impl->table.projection_revision() ||
          impl->table.projection_full_rebase_required())
       : !impl->projection_current())) {return Code::NeedsPreparation;}
    if(row_binding_watermark_ == UINT64_MAX) {return Code::Exhausted;}
    MarkerBinding accepted{};
    const auto acknowledgement = acknowledge_markers(*impl, {r.markers.data(), r.bytes.capacity}, accepted);
    if(acknowledgement != Code::Ready) {return acknowledgement;}
    impl->row_binding_id = ++row_binding_watermark_;
    using std::swap;
    swap(impl->markers, r.markers); swap(impl->gathered, r.gathered);
    swap(impl->indices, r.indices); swap(impl->seen, r.seen);
    swap(impl->host_gathered, r.host_gathered); swap(impl->host_seen, r.host_seen);
    if(impl->growth_projection) {swap(impl->lookup, r.lookup); swap(impl->patch, r.patch);}
    swap(impl->host_indices, r.host_indices);
    impl->bytes = r.bytes;
    impl->bytes.control_status_bytes = old.control_status_bytes;
    impl->bytes.backend_bytes += old.control_status_bytes;
    impl->bytes.pinned_bytes += old.control_status_bytes;
    impl->bytes.host_control_bytes = old.host_control_bytes;
    r.bytes = old;
    swap(impl->retired, impl->successor); // all old backing stays alive
    impl->retired_present = true; impl->successor_present = false;
    impl->growth_completed = false;
    impl->projection_rebase = impl->table.projection_full_rebase_required();
    if(impl->native_registered) {impl->native_markers = accepted;}
    return Code::Ready;
}

Code Publisher::reclaim_capacity_storage()
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::Ready;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(!impl->retired_present && !impl->successor_present) {return Code::Ready;}
    if(Kokkos::is_finalized()) {lifetime_fault("REVIEWED_HARD_MID_PROTOCOL: reclaim native publisher storage before Kokkos::finalize; no GPU frees issued");}
    if(impl->projection_inflight || impl->inflight || impl->lease || impl->aggregate_open ||
       (impl->successor_present && !impl->growth_failed)) {return Code::Busy;}
    if(ml_engine_bg_stream_is_busy()) {return Code::Busy;}
    impl->retired = {}; impl->retired_present = false;
    if(impl->successor_present) {
        if(impl->projected.lookup == impl->successor.lookup.data() ||
           impl->table.projection_layout() != impl->projected.layout) {
            impl->table.require_full_projection(); impl->projection_rebase = true;
        }
        impl->successor = {}; impl->successor_present = false;
        impl->growth_completed = false;
    }
    return Code::Ready;
}

Code Publisher::accept_storage_preserving_rows()
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::NeedsPreparation;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(impl->inflight || impl->lease || impl->aggregate_open) {return Code::Busy;}
    if(impl->map_failed) {return Code::Invalid;}
    if(impl->ownership_open) {return Code::NeedsPreparation;}
    if(!impl->closing || !impl->mutating || impl->published || !impl->binding_valid ||
       impl->permutation_pending || !impl->revoke_completed) {return Code::NeedsPreparation;}
    Storage native{};
    if(!impl->read(native)) {return Code::Stale;}
    const auto &bound = impl->marker_binding;
    if(native.source_identity != bound.source_identity || native.owned != bound.owned ||
       native.layout_generation != bound.layout_generation ||
       native.storage_generation <= bound.storage_generation) {return Code::NeedsPreparation;}
    // The native allocation owner explicitly attests preserved row order.
    // Metadata equality alone never transfers markers to different backing.
    if(row_binding_watermark_ == UINT64_MAX) {return Code::Exhausted;}
    impl->row_binding_id = ++row_binding_watermark_;
    impl->marker_binding = native; impl->native = native;
    return Code::Ready;
}

Code Publisher::close_source() noexcept
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::Ready;}
    impl->closing = true; impl->mutation_requested = true; impl->published = false;
    impl->binding_valid = false; impl->map_failed = true;
    impl->aggregate_open = false; impl->aggregate_failed = true;
    if(impl->successor_present) {impl->growth_failed = true;}
    // Never overwrite/free pinned buffers or alter own inflight/lease state.
    // Queued Publish completion keeps closing via mutation_requested; map_failed
    // prevents all later publication. Existing raw readers require native drain.
    return impl->poisoned ? Code::IntegrityFault : Code::Ready;
}

Memory Publisher::memory() const noexcept
{
    const auto *impl = static_cast<const Impl *>(impl_);
    if(!impl) {return {};}
    Memory out = impl->bytes;
    out.startup_staging_bytes = 0; // startup images are no longer allocated
    out.host_table_bytes = impl->table_allocated_bytes;
    resource_bytes(impl->successor, out.pending_backend_bytes, out.pending_pinned_bytes, out.pending_host_map_bytes);
    resource_bytes(impl->retired, out.retired_backend_bytes, out.retired_pinned_bytes, out.retired_host_map_bytes);
    out.total_backend_bytes = out.backend_bytes + out.pending_backend_bytes + out.retired_backend_bytes;
    out.total_pinned_bytes = out.pinned_bytes + out.pending_pinned_bytes + out.retired_pinned_bytes;
    out.total_host_map_bytes = out.host_map_bytes + out.pending_host_map_bytes + out.retired_host_map_bytes;
    if(impl->poisoned) {
        out.quarantined_backend_bytes = out.total_backend_bytes;
        out.quarantined_pinned_bytes = out.total_pinned_bytes;
        out.quarantined_host_map_bytes = out.total_host_map_bytes;
    } else if(impl->growth_failed) {
        out.quarantined_backend_bytes = out.pending_backend_bytes;
        out.quarantined_pinned_bytes = out.pending_pinned_bytes;
        out.quarantined_host_map_bytes = out.pending_host_map_bytes;
    }
    out.table_growth_peak_bytes = impl->table_growth_peak_bytes;
    return out;
}
const ml_owner::Table *Publisher::owners() const noexcept
{const auto *impl = static_cast<const Impl *>(impl_); return impl ? &impl->table : nullptr;}
Code Publisher::release()
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::Ready;}
    if(impl->poisoned) {return Code::IntegrityFault;} // quarantine until controlled process exit
    if(Kokkos::is_finalized()) {lifetime_fault("REVIEWED_HARD_MID_PROTOCOL: native publisher must release before Kokkos::finalize; no GPU frees issued");}
    if(impl->projection_inflight || impl->inflight || impl->lease) {return Code::Busy;}
    if(ml_engine_bg_stream_is_busy()) {return Code::DeferredRelease;}
    if(impl->native_registered && impl->native_markers.generation) {
        MarkerBinding detached{};
        const auto &a = impl->native_authority;
        if(!a.permit_current(a.context, impl->native_permit)) {return Code::DeferredRelease;}
        if(!a.replace_markers(a.context, impl->native_permit, impl->native_markers, {}, detached)) {return Code::DeferredRelease;}
        if(detached.allocation.base || detached.allocation.capacity ||
           detached.generation <= impl->native_markers.generation) {
            lifetime_fault("REVIEWED_HARD_MID_PROTOCOL: native marker detach violated its lifetime contract");
        }
        impl->native_markers = detached;
    }
    const auto issued = impl->table.scope();
    serial_watermark_ = std::max(serial_watermark_, issued.serial_watermark);
    handle_watermark_ = std::max(handle_watermark_, issued.handle_watermark);
    delete impl; impl_ = nullptr; return Code::Ready;
}
Code Publisher::shutdown_drain()
{
    auto *impl = static_cast<Impl *>(impl_);
    if(!impl) {return Code::Ready;}
    if(impl->poisoned) {return Code::IntegrityFault;}
    if(!Kokkos::is_initialized() || Kokkos::is_finalized()) {return Code::Invalid;}
    if(impl->lease && (!impl->inflight || impl->last.operation != Operation::ReleaseLease)) {return Code::Busy;}
    if(impl->inflight) {
        try {
            if(impl->completion.synchronize()) {impl->poisoned = true; return impl->fail(Code::IntegrityFault, generation_, impl->last.operation);}
        } catch(...) {impl->poisoned = true; return impl->fail(Code::IntegrityFault, generation_, impl->last.operation);}
        Status status{}; const auto result = poll(status);
        if(result == Code::Pending) {impl->poisoned = true; return impl->fail(Code::IntegrityFault, generation_, impl->last.operation);}
        if(impl->poisoned) {return Code::IntegrityFault;}
    }
    Code projected = Code::Ready;
    if(impl->projection_inflight) {
        try {
            if(impl->projection_completion.synchronize()) {impl->poisoned = true; return Code::IntegrityFault;}
        } catch(...) {impl->poisoned = true; return Code::IntegrityFault;}
        OwnerProjectionStatus status{}; projected = observe_projection(*impl, status);
        if(projected == Code::Pending) {impl->poisoned = true; return Code::IntegrityFault;}
        if(impl->poisoned) {return Code::IntegrityFault;}
    }
    const auto observed = impl->last.fault ? Code(impl->last.fault) : Code::Ready;
    const auto freed = release(); return freed == Code::Ready ? (projected != Code::Ready ? projected : observed) : freed;
}
Publisher::~Publisher()
{
    // DeferredRelease and poisoned state retain backing without allocator waits.
    if(release() == Code::Busy) {lifetime_fault("REVIEWED_HARD_MID_PROTOCOL: native publisher destroyed while a native reader or event remains live");}
}

NativeObserver::NativeObserver(Publisher &p, const ml_state::DeviceExecutionRef &e, NativeAuthority a) noexcept
    : publisher_(&p), execution_(e), authority_(a) {}
bool NativeObserver::current(std::uint64_t ticket) const noexcept
{return ticket && authority_.permit_current && authority_.permit_current(authority_.context,ticket);}
bool NativeObserver::cardinality_current() const noexcept
{
    Storage actual{};
    return registration_.read && registration_.read(registration_.context,actual) &&
        actual.owned == publisher_->memory().owners;
}
Code NativeObserver::fault() noexcept
{publisher_->close_source(); state_ = State::Fault; return Code::IntegrityFault;}
Code NativeObserver::reject_change(Code reason) noexcept
{
    if(publisher_->owners()) {publisher_->close_source(); state_ = State::Fault;}
    return reason;
}
Code NativeObserver::settle_before_begin()
{
    if(state_ == State::Publish || state_ == State::Map || state_ == State::StorageAwait ||
       state_ == State::PhaseAwait || state_ == State::HostAwait) {
        const auto code = poll();
        if(code != Code::Ready && code != Code::Stale) {return reject_change(code);}
    }
    return Code::Ready;
}
Code NativeObserver::reconcile() noexcept
{
    // Missing native attachment receipt, not OOD/config rejection. Retain Table
    // and issuer facts. Only a future accepted native attachment operation can
    // reconcile this state; release/remint is NOT a repair protocol.
    publisher_->close_source(); state_ = State::Reconcile; return Code::NeedsPreparation;
}
Code NativeObserver::bootstrap(std::uint64_t ticket, const Registration &registration,
                               const ml_owner::Scope &scope, std::size_t capacity)
{
    if(state_ != State::Cold || publisher_->owners()) {return Code::Busy;}
    if(!current(ticket) || !authority_.owned_rows_initialized ||
       !authority_.owned_rows_initialized(authority_.context,ticket)) {return Code::NeedsPreparation;}
    const auto code = publisher_->reserve(execution_,registration,scope,capacity);
    if(code != Code::Ready) {
        if(code == Code::IntegrityFault) {state_ = State::Fault;}
        return code;
    }
    registration_ = registration; permit_ = ticket; state_ = State::Changed;
    return publisher_->bind_native_authority(authority_, ticket);
}
Code NativeObserver::acknowledge_markers(uint64_t ticket)
{
    if(state_ != State::Changed || !current(ticket) || !authority_.replace_markers ||
       !authority_.read_marker_operation) {return Code::NeedsPreparation;}
    const auto code = publisher_->bind_native_authority(authority_, ticket);
    if(code == Code::Ready) {permit_ = ticket;}
    return code;
}
Code NativeObserver::prepare_release(uint64_t ticket)
{
    publisher_->close_source(); state_ = State::Fault;
    if(!publisher_->owners()) {return Code::Ready;}
    if(!current(ticket)) {return Code::NeedsPreparation;}
    const auto code = publisher_->retain_native_permit(ticket);
    if(code == Code::Ready) {permit_ = ticket;}
    return code;
}
Code NativeObserver::storage_begin(std::uint64_t ticket)
{
    if(state_ == State::Reconcile) {return Code::NeedsPreparation;}
    const auto settled = settle_before_begin(); if(settled != Code::Ready) {return settled;}
    if(state_ != State::Cold && state_ != State::Idle && state_ != State::Changed) {return reject_change(Code::Busy);}
    if(state_ == State::Cold && publisher_->owners()) {return reject_change(Code::Busy);}
    if(!current(ticket) || !authority_.record_change) {return reject_change(Code::NeedsPreparation);}
    if(state_ == State::Cold) {permit_ = ticket; state_ = State::ColdStorage; return Code::Ready;}
    if(!cardinality_current()) {return reconcile();}
    if(publisher_->retain_native_permit(ticket) != Code::Ready) {return fault();}
    const auto code = publisher_->begin_mutation();
    if(code == Code::Busy) {return fault();} // contradicts actual recovered/no-lease permit
    if(code != Code::Ready && code != Code::Pending) {return reject_change(code);}
    mutation_generation_ = publisher_->revoke_generation();
    permit_ = ticket; storage_revoke_pending_ = code == Code::Pending; state_ = State::Storage;
    return code;
}
Code NativeObserver::accept_storage()
{
    if(storage_revoke_pending_) {
        Status status{}; const auto code = publisher_->poll(status); // ONE query, no wait
        if(code == Code::Pending) {state_ = State::StorageAwait; return code;}
        if(code != Code::Ready || !mutation_receipt(status, mutation_generation_)) {return fault();}
        storage_revoke_pending_ = false;
    }
    if(!cardinality_current()) {return reconcile();}
    const auto capacity = publisher_->accept_capacity_growth();
    if(capacity == Code::Pending) {state_ = State::StorageAwait; return capacity;}
    if(capacity != Code::Ready) {return fault();}
    const auto code = publisher_->accept_storage_preserving_rows();
    if(code != Code::Ready) {return fault();}
    state_ = State::Changed; return Code::Ready;
}
Code NativeObserver::storage_end(bool success)
{
    if(state_ != State::Storage && state_ != State::ColdStorage) {return reject_change(Code::Invalid);}
    const bool cold = state_ == State::ColdStorage;
    if(cold && publisher_->owners()) {return fault();}
    if(!current(permit_) || !authority_.record_change(authority_.context,permit_,NativeChange::Storage,success)) {return fault();}
    if(!success) {return fault();}
    if(cold) {state_ = State::Cold; return Code::Ready;}
    return accept_storage(); // current native resize already ran its existing fence
}
Code NativeObserver::phase_begin(std::uint64_t ticket)
{
    if(state_ == State::Reconcile) {return Code::NeedsPreparation;}
    const auto settled = settle_before_begin(); if(settled != Code::Ready) {return settled;}
    if(state_ != State::Idle && state_ != State::Changed) {return reject_change(Code::Busy);}
    if(!current(ticket)) {return reject_change(Code::NeedsPreparation);}
    if(!cardinality_current()) {return reconcile();}
    if(publisher_->retain_native_permit(ticket) != Code::Ready) {return fault();}
    const auto code = publisher_->begin_mutation();
    if(code == Code::Busy) {return fault();}
    if(code != Code::Ready && code != Code::Pending) {return reject_change(code);}
    mutation_generation_ = publisher_->revoke_generation();
    Code prepared = code;
    if(code == Code::Ready) {
        prepared = publisher_->accept_capacity_growth();
        if(prepared != Code::Ready && prepared != Code::Pending) {return fault();}
    }
    permit_ = ticket; state_ = prepared == Code::Pending ? State::PhaseAwait : State::PhaseWrite;
    return prepared;
}
Code NativeObserver::phase_end(std::uint64_t ticket)
{
    if(state_ != State::PhaseWrite) {return reject_change(Code::Invalid);}
    if(!current(ticket)) {return reject_change(Code::NeedsPreparation);}
    if(!cardinality_current()) {return reconcile();}
    permit_ = ticket; state_ = State::Changed; return Code::Ready;
}
Code NativeObserver::peano_begin(std::uint64_t ticket, std::size_t expected_blocks)
{
    if(state_ == State::Reconcile) {return Code::NeedsPreparation;}
    const auto settled = settle_before_begin(); if(settled != Code::Ready) {return settled;}
    if(state_ != State::Cold && state_ != State::Idle && state_ != State::Changed) {return reject_change(Code::Busy);}
    if(!expected_blocks || !current(ticket) || !authority_.record_change) {return reject_change(Code::NeedsPreparation);}
    if(state_ == State::Cold) {
        if(publisher_->owners()) {return reject_change(Code::Busy);}
        permit_ = ticket; state_ = State::ColdPeano; return Code::Ready;
    }
    if(!cardinality_current()) {return reconcile();}
    if(publisher_->retain_native_permit(ticket) != Code::Ready) {return fault();}
    const auto code = publisher_->begin_host_permutation(execution_,expected_blocks);
    if(code == Code::Busy) {return fault();}
    if(code != Code::Ready && code != Code::Pending) {return reject_change(code);}
    mutation_generation_ = publisher_->revoke_generation();
    permit_ = ticket; state_ = State::Peano; return Code::Ready;
}
Code NativeObserver::peano_block(const void *mp, std::size_t stride, std::size_t offset,
                                std::size_t first, std::size_t count)
{
    if(!current(permit_)) {return fault();}
    if(state_ == State::ColdPeano) {return publisher_->owners() ? fault() : Code::Ready;}
    if(state_ != State::Peano) {return reject_change(Code::Invalid);}
    if(!count) {
        const auto code = publisher_->stage_host_permutation({nullptr,0,sizeof(int),0,first,0,Index::SignedInt,MapSpace::Host});
        return code == Code::Ready ? code : fault();
    }
    if(!mp || stride < sizeof(int) || offset > stride-sizeof(int) ||
       count > std::numeric_limits<std::size_t>::max()/stride) {return fault();}
    const auto code = publisher_->stage_host_permutation({mp,count*stride,stride,offset,first,count,Index::SignedInt,MapSpace::Host});
    return code == Code::Ready ? code : fault();
}
Code NativeObserver::peano_apply_host_map()
{
    if(!current(permit_)) {return fault();}
    if(state_ == State::ColdPeano) {return publisher_->owners() ? fault() : Code::Ready;}
    if(state_ != State::Peano) {return reject_change(Code::Invalid);}
    if(!cardinality_current()) {return reconcile();}
    const auto code = publisher_->seal_native_host_permutation(mutation_generation_);
    if(code != Code::Ready) {return fault();}
    state_ = State::HostApplied; return Code::Ready;
}
Code NativeObserver::accept_host_peano()
{
    if(!current(permit_)) {return fault();}
    if(!cardinality_current()) {return reconcile();}
    auto accepted = publisher_->accept_permutation();
    if(accepted == Code::Busy) {
        Status status{}; const auto code = publisher_->poll(status);
        if(code == Code::Pending) {state_ = State::HostAwait; return code;}
        if(code != Code::Ready || !mutation_receipt(status, mutation_generation_)) {return fault();}
        accepted = publisher_->accept_permutation();
    }
    if(accepted != Code::Ready) {return fault();}
    state_ = State::Changed; return Code::Ready;
}
Code NativeObserver::peano_end(bool success)
{
    if(state_ != State::Peano && state_ != State::ColdPeano && state_ != State::HostApplied) {return reject_change(Code::Invalid);}
    const bool cold = state_ == State::ColdPeano;
    if(cold && publisher_->owners()) {return fault();}
    if(!current(permit_) || !authority_.record_change(authority_.context,permit_,NativeChange::Layout,success)) {return fault();}
    if(!success) {return fault();}
    if(cold) {state_ = State::Cold; return Code::Ready;}
    if(!cardinality_current()) {return reconcile();}
    if(state_ == State::HostApplied) {return accept_host_peano();}
    const auto code = publisher_->seal_host_permutation();
    if(code != Code::Pending) {return fault();}
    state_ = State::Map; return code;
}
Code NativeObserver::poll()
{
    if(state_ == State::Reconcile) {return Code::NeedsPreparation;}
    if(state_ == State::Ownership) {
        if(!current(permit_)) {return fault();}
        if(!ownership_revoke_pending_) {return Code::Ready;}
        Status status{}; const auto code = publisher_->poll(status);
        if(code == Code::Pending) {return code;}
        if(code != Code::Ready || !mutation_receipt(status, mutation_generation_)) {return fault();}
        ownership_revoke_pending_ = false;
        return Code::Ready; // only control revoke observed; ownership remains closed
    }
    if(state_ == State::HostAwait) {return accept_host_peano();}
    if(state_ == State::StorageAwait) {return current(permit_) ? accept_storage() : fault();}
    if(state_ == State::PhaseAwait) {
        Status status{}; const auto code = publisher_->poll(status);
        if(code == Code::Pending) {return code;}
        if(code != Code::Ready || !mutation_receipt(status, mutation_generation_) || !current(permit_)) {return fault();}
        const auto prepared = publisher_->accept_capacity_growth();
        if(prepared == Code::Pending) {return prepared;}
        if(prepared != Code::Ready) {return fault();}
        state_ = State::PhaseWrite; return Code::Ready;
    }
    if(state_ != State::Map && state_ != State::Publish) {return Code::Invalid;}
    Status status{}; const auto code = publisher_->poll(status);
    if(code == Code::Pending) {return code;}
    if(state_ == State::Publish && code == Code::Stale) {state_ = State::Idle; return code;}
    if(code != Code::Ready) {return fault();}
    const bool publication_seen = state_ == State::Publish &&
        ((status.operation == Operation::Publish && status.generation == publication_generation_) ||
         (status.operation == Operation::ReleaseLease && status.generation > publication_generation_));
    if((state_ == State::Map ? status.operation != Operation::Permute : !publication_seen) ||
       !status.complete || status.fault) {return fault();}
    if(state_ == State::Map) {
        if(!current(permit_)) {return fault();}
        if(!cardinality_current()) {return reconcile();}
        if(publisher_->accept_permutation() != Code::Ready) {return fault();}
        state_ = State::Changed;
    } else {state_ = State::Idle;} // completed Publish does not consume an old quiescence permit
    return Code::Ready;
}
Code NativeObserver::ownership_begin(uint64_t ticket)
{
    if(state_ == State::Reconcile) {return Code::NeedsPreparation;}
    const auto settled = settle_before_begin(); if(settled != Code::Ready) {return settled;}
    if(state_ != State::Idle && state_ != State::Changed) {return reject_change(Code::Busy);}
    if(!current(ticket)) {return reject_change(Code::NeedsPreparation);}
    if(!cardinality_current()) {return reconcile();}
    const auto code = publisher_->begin_native_ownership(ticket);
    if(code != Code::Ready && code != Code::Pending) {return reject_change(code);}
    mutation_generation_ = publisher_->revoke_generation();
    ownership_revoke_pending_ = code == Code::Pending;
    permit_ = ticket; state_ = State::Ownership;
    return code;
}
Code NativeObserver::ownership_host_operation(uint64_t ticket, uint64_t operation)
{
    if(state_ != State::Ownership || ticket != permit_ || !current(ticket)) {return reject_change(Code::Stale);}
    const auto code = publisher_->apply_native_host_operation(ticket, operation);
    if(code != Code::Ready && code != Code::Pending) {return fault();}
    return code;
}
Code NativeObserver::publish_readable(std::uint64_t ticket)
{
    if(state_ == State::Reconcile) {return Code::NeedsPreparation;}
    if(state_ != State::Changed && state_ != State::Idle) {return Code::Busy;}
    if(!current(ticket)) {return Code::NeedsPreparation;}
    if(!cardinality_current()) {return reconcile();}
    const auto code = publisher_->publish(ticket);
    if(code == Code::Pending) {
        permit_ = ticket; publication_generation_ = publisher_->issued_generation(); state_ = State::Publish;
    }
    return code; // actual native source supplies the completed phase, never this adapter
}

} // namespace ml_native
#endif
