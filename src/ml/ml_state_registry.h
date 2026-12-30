#ifndef GIZMO_ML_STATE_REGISTRY_H
#define GIZMO_ML_STATE_REGISTRY_H

#ifndef GIZMO_ML_STANDALONE_TEST
#include "../GIZMO_config.h"
#endif

#ifdef ML_NEURAL_POTENTIAL

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <mpi.h>
#include "ml_owner_identity.h"

struct particle_data;
struct gas_cell_data;
struct MlParticleKey;
struct single_star_records;
struct globalVariables;
struct GizmoGpuEvent;

namespace ml_state {

/* Standalone host-coherent multiphysics state registry for P[] and CellP[].
 *
 * Capture saves full particle_data and gas_cell_data rows in O(M_local) memory
 * with zero bytes added to either struct. Restore supports BOTH:
 *  - ParticleRestore::FullPhysics (default): restores the full particle_data row
 *    minus a compile-time-verified exclusion table of native-owned fields
 *    (identity, TimeBin, wakeup, live domain load-balance work counters, and
 *    native handles / external-writer indices), so newly added physics fields
 *    can never silently escape restore.
 *  - ParticleRestore::SelectedFields: restores an explicit subset of catalogued
 *    particle fields (for targeted unit validation or partial field rollbacks).
 * Gas cell restore (CellRestore::Physics) likewise restores the full gas_cell_data
 * row minus live load-balance counters and external neighbor-pass counters. */

enum class Storage : uint8_t { Particle, Cell };
enum class Role : uint8_t { Primary, Rebuildable, Predicted, Pending, Identity, Clock };
enum class Scaling : uint8_t { Extensive, Intensive, Discrete };
enum class NativeScalar : uint8_t { Opaque, Floating, SignedInteger, UnsignedInteger, Boolean };
enum class NativeElement : uint8_t { Scalar, Vector, PackedSymmetric, Opaque, Matrix };

struct NativeShape {
    NativeScalar scalar;
    NativeElement element;
    size_t scalar_bytes;
    size_t components;
    /* Ordered C-array extents outside each element. The catalogue owns this host metadata. */
    const size_t *extents;
    size_t rank;
};

struct Field {
    const char *name;
    const char *native_units;
    Storage storage;
    Role role;
    Scaling scaling;
    const char *time_center;
    size_t offset;
    /* Native C-array elements; Vec3/Mat3/SymmetricTensor2 count as one element. */
    size_t element_bytes;
    size_t elements;
    NativeShape shape;
};

/* Compile-time catalogue describing native particle and gas-cell byte ranges. */
const Field *fields(size_t &count);
const Field *find_field(const char *name, Storage storage);
/* SSOT conserved-to-predicted partner index (-1 when field has no drift-predicted partner). */
int predicted_partner(size_t field_index);

/* Identify a domain routing counter owned by the native scheduler. */
bool is_native_work_counter(const char *name, Storage storage);

/* Native catalogue layout and interpretation. Bind this once at producer
 * registration, along with any runtime configuration and external attachments. */
uint64_t state_catalogue_schema_identity();

struct RestoreSpan {
    size_t offset;
    size_t bytes;
};

/* Immutable FullPhysics copy plan derived from native-owned exclusions.
 * Device consumers upload the plan once for their configured layout. */
const RestoreSpan *full_restore_spans(Storage storage, size_t &count);

struct StellarAttachmentField {
    const char *name;
    const char *native_meaning;
    NativeShape shape;
    size_t packed_offset;
    size_t bytes;
};

struct StellarAttachmentColumn {
    const void *values;
    size_t packed_offset;
    size_t bytes;
};

struct StellarAttachmentView {
    const uint8_t *used = nullptr;
    size_t slots = 0;
};

/* The native stellar record macro defines field order and packed shape.
 * Builds without the attachment return an empty catalogue. */
const StellarAttachmentField *stellar_attachment_fields(size_t &count, size_t &packed_bytes);

/* Ordered stellar producer schema. Zero denotes an absent attachment. Include
 * this alongside the in-row layout and physical context in the model identity. */
uint64_t stellar_attachment_schema_identity();

/* CHIMES abundance column identity from the current canonical-to-native species map.
 * Zero denotes an absent or invalid map. The producer also binds its radiation forcing
 * and configured physical context separately. */
uint64_t chimes_abundance_schema_identity(const globalVariables *configuration);

/* Borrow column addresses within a native owner phase. The caller must resolve
 * each full particle key and finish the device read before the phase releases its
 * storage. Retain the gathered payload for async work. An empty view has no
 * readable columns, including when the attachment is absent from the build. */
bool bind_stellar_attachment_columns(const single_star_records &records, StellarAttachmentColumn *columns,
                                     size_t column_capacity, StellarAttachmentView &view);

struct OwnedArrays {
    particle_data *particles = nullptr;
    size_t num_owned = 0;
    gas_cell_data *cells = nullptr;
    size_t cell_slots = 0;
};

struct Members {
    /* Snapshot order, with row indices resolved in the current owned arrays. */
    const MlParticleKey *keys = nullptr;
    const int *rows = nullptr;
    size_t count = 0;
    /* Optional independently authenticated native owner binding. Distinct
     * physical owners may share the same scientific key on this path. */
    const ml_owner::Binding *ownership = nullptr;
};

struct ByteCounts {
    size_t particles = 0;
    size_t cells = 0;
    size_t validation_entries = 0;
};

struct CaptureBuffers {
    void *particles = nullptr;
    size_t particle_capacity = 0;
    void *cells = nullptr;
    size_t cell_capacity = 0;
    ml_owner::Token *owner_tokens = nullptr;
    size_t owner_capacity = 0; // entries, used only with Members::ownership
};

struct ValidationWorkspace {
    size_t *entries = nullptr;
    size_t capacity = 0;
};

enum class ParticleRestore : uint8_t { FullPhysics, SelectedFields };
enum class CellRestore : uint8_t { Preserve, Physics };

struct RestoreFields {
    ParticleRestore particle_mode = ParticleRestore::FullPhysics;
    /* Used only when particle_mode == ParticleRestore::SelectedFields. */
    const size_t *particle_indices = nullptr;
    size_t particle_count = 0;
    /* Physics restores full gas rows minus live load-balance/external-pass counters.
     * In SelectedFields mode with gas present, Mass selection and Physics mode must agree. */
    CellRestore cells = CellRestore::Physics;
};

struct Snapshot {
    const void *particles = nullptr;
    const void *cells = nullptr;
    ByteCounts bytes{};
    size_t count = 0;
    size_t gas_count = 0;
    uint64_t layout = 0;
    const ml_owner::Token *owner_tokens = nullptr;
    bool owner_bound = false;
};

bool required_bytes(size_t num_members, size_t num_gas, ByteCounts &bytes);

/* Capture a rollback image at an owner phase where the particle and cell mass
 * agree for each gas member. A failed capture leaves the payload buffers intact.
 * Host-coherent access only. Buffers, workspace, token metadata and live arrays
 * must not overlap. Keep the captured payload and optional owner tokens immutable
 * until every prepared restore has finished. An owner binding authenticates the
 * actual native P/Cell storage as well as the private ordered member rows. */
bool capture(const OwnedArrays &arrays, const Members &members,
             const CaptureBuffers &buffers, const ValidationWorkspace &workspace,
             Snapshot &snapshot);

/* Hash one initialized field in a snapshot row (cell rows follow the gas-only subsequence). */
bool hash_field(const Snapshot &snapshot, size_t field, size_t row, uint64_t &hash);

/* Read captured scheduler fields while the snapshot image is alive. */
bool captured_wakeup(const Snapshot &snapshot, size_t member, int &wakeup);
bool captured_timebin(const Snapshot &snapshot, size_t member, int &timebin);

enum class SelectionStatus : uint8_t { Ready, NeedsPreparation, Busy, Invalid, Exhausted };

class PreparedRestore {
public:
    PreparedRestore() = default;
    PreparedRestore(const PreparedRestore &) = delete;
    PreparedRestore &operator=(const PreparedRestore &) = delete;
    PreparedRestore(PreparedRestore &&) = delete;
    PreparedRestore &operator=(PreparedRestore &&) = delete;

    /* Explicit startup/admitted-idle preparation for SelectedFields only. Binds
     * the actual compiled schema; all prepare/apply/cancel operations retain
     * storage and never allocate. A ready plan returns Busy without mutation.
     * Persistent selected clients prepare once before their foreground path.
     * FullPhysics, including a default-constructed plan, needs no reservation. */
    SelectionStatus reserve_selection(size_t selected_capacity);
    /* Selection-validation result; other preflight failures still use bool return. */
    SelectionStatus selection_status() const { return selection_status_; }
    void cancel() { clear(); }

    /* One-shot apply. Caller reconciles scheduler sidecars and device coherence.
     * Owner-bound plans retain an immutable Binding/stamp through apply; the
     * Table, native adapter context and Binding must remain alive. Existing
     * Engine 2 phase and per-token write fences protect vote through publication. */
    bool apply();

private:
    friend bool prepare_restore(const OwnedArrays &, const Members &, const Snapshot &,
                                const RestoreFields &, const ValidationWorkspace &, PreparedRestore &);
    void clear();
    bool prepare_selection(const RestoreFields &, size_t num_gas);

    OwnedArrays arrays_{};
    const int *rows_ = nullptr;
    const ml_owner::Binding *ownership_ = nullptr;
    uint64_t ownership_stamp_ = 0;
    size_t required_cell_slots_ = 0;
    Snapshot snapshot_{};
    std::vector<size_t> fields_;
    std::vector<uint64_t> seen_fields_;
    uint64_t selection_schema_ = 0;
    uint64_t selection_epoch_ = 0;
    SelectionStatus selection_status_ = SelectionStatus::Ready;
    size_t field_count_ = 0;
    ParticleRestore particle_mode_ = ParticleRestore::FullPhysics;
    bool restore_cells_ = false;
    bool ready_ = false;
};

/* Read-only preflight before collective vote/apply. Pins member rows, live identity/type,
 * live positive-mass defense-in-depth (rejects rows whose live mass dropped to <= 0 when
 * captured mass was > 0), and snapshot mass consistency. */
bool prepare_restore(const OwnedArrays &arrays, const Members &members,
                     const Snapshot &snapshot, const RestoreFields &fields,
                     const ValidationWorkspace &workspace, PreparedRestore &prepared);

/* Device residency and owner attachment are published by the native producer.
 * This module never infers them from a managed pointer or requested tokens.
 * The independent control allocation remains alive while any reader is pinned;
 * revoke before mutation, wait for native readers, then replace/free storage. */
// Zero version is not live; zero handle is an empty hash slot. The native
// Table and device lookup share this payload definition and checked layout.
using DeviceOwnerSlot = ml_owner::ProjectionEntry;
// Actual allocator-owner facts, independent for P and CellP. These describe
// allocation provenance, never preferred placement or physical page residency.
// Every kind is admissible. Engine 2 must price access conservatively using
// kind and placement_epoch; Unknown/Host/Managed are never OOD/config vetoes.
enum class NativeAllocationKind : uint32_t { Unknown, DeviceLocal, Host, Managed };
// Internal authenticated source ABI, never a physics/configuration switch.
enum class NativeIdentityKind : uint32_t { Hash = 0, NativeRows = 1 };
// NativeRows names actual canonical bytes held immutable by the SAME readable
// native lease as P/CellP. Revoke before writes/reuse; keep both backing and
// independent control alive through consumer completion. This is not a writer.
struct NativeIdentitySource {
    NativeIdentityKind kind = NativeIdentityKind::Hash;
    uint32_t abi = 0;
    const unsigned char *row_refs = nullptr;
    size_t row_ref_stride = 0, row_ref_slots = 0;
    uint64_t row_storage_generation = 0;
    const unsigned char *slots = nullptr;
    size_t slot_stride = 0, slot_capacity = 0;
    uint64_t slot_storage_generation = 0, store_incarnation = 0;
};
static_assert(sizeof(NativeIdentityKind) == 4 &&
    std::is_standard_layout<NativeIdentitySource>::value &&
    std::is_trivially_copyable<NativeIdentitySource>::value, "native identity descriptor POD");
static_assert(sizeof(NativeIdentitySource) == 80 && offsetof(NativeIdentitySource, kind) == 0 &&
    offsetof(NativeIdentitySource, abi) == 4 && offsetof(NativeIdentitySource, row_refs) == 8 &&
    offsetof(NativeIdentitySource, row_ref_stride) == 16 && offsetof(NativeIdentitySource, row_ref_slots) == 24 &&
    offsetof(NativeIdentitySource, row_storage_generation) == 32 && offsetof(NativeIdentitySource, slots) == 40 &&
    offsetof(NativeIdentitySource, slot_stride) == 48 && offsetof(NativeIdentitySource, slot_capacity) == 56 &&
    offsetof(NativeIdentitySource, slot_storage_generation) == 64 &&
    offsetof(NativeIdentitySource, store_incarnation) == 72, "native identity descriptor ABI");
// Native-issued row-continuity evidence, separate from readable publication
// freshness. Zero means unavailable. Issuers advance id before canonical row
// mutations and never recycle their source/incarnation while captures remain.
struct DeviceNativeRowBinding {
    uint64_t incarnation = 0, issuer = 0, id = 0;
    uint64_t storage_generation = 0, layout_generation = 0, marker_generation = 0;
};
struct DeviceNativeControl {
    particle_data *particles = nullptr;
    gas_cell_data *cells = nullptr;
    size_t particle_stride = 0, cell_stride = 0, num_owned = 0, cell_slots = 0;
    const unsigned char *marker_base = nullptr;
    size_t marker_stride = 0;
    const DeviceOwnerSlot *owner_slots = nullptr;
    size_t owner_capacity = 0; // native power-of-two open-addressed handle table
    // Nonreused publication sequence per source: any row/owner remap advances
    // layout_epoch. Source identities cannot be recycled while captures remain.
    uint64_t layout_epoch = 0, phase = 0, placement_epoch = 0, owner_epoch = 0;
    uint64_t layout_fingerprint = 0, schema = 0, source_identity = 0;
    uint32_t flags = 0;
    NativeAllocationKind particle_allocation = NativeAllocationKind::Unknown;
    NativeAllocationKind cell_allocation = NativeAllocationKind::Unknown;
    NativeIdentitySource identity_source{};
    DeviceNativeRowBinding row_binding{};
};
// Readable identifies a native backend-readable phase protected against host
// writes and backing replacement through consumer completion. CPU host storage
// and native coherent managed/ATS GPU access are valid with that authority.
// Actual HBM placement is a separate cost fact, not a hardware page-pin promise.
// Pointer accessibility alone does not establish the native phase or lifetime.
constexpr uint32_t device_native_ready = 1, device_native_readable = 2;
constexpr uint32_t device_native_resident = device_native_readable; // compatibility alias
struct DeviceNativeView {
    const DeviceNativeControl *control = nullptr; // independent DEVICE control
    DeviceNativeControl expected{};              // authenticated publication
};
struct DeviceOwnerClaim { ml_owner::Handle handle = 0; ml_owner::Token token{}; uint64_t version = 0; };

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GIZMO_ML_STATE_DEVICE_INLINE __host__ __device__ inline
#else
#define GIZMO_ML_STATE_DEVICE_INLINE inline
#endif
GIZMO_ML_STATE_DEVICE_INLINE bool device_token_equal(ml_owner::Token a, ml_owner::Token b)
{ return a.incarnation == b.incarnation && a.issuer == b.issuer && a.serial == b.serial; }
GIZMO_ML_STATE_DEVICE_INLINE uint64_t device_owner_hash(uint64_t value)
{ return ml_owner::handle_hash(value); }
GIZMO_ML_STATE_DEVICE_INLINE bool native_identity_domain_valid(const NativeIdentitySource &source)
{
    return (source.kind == NativeIdentityKind::Hash && source.abi == 0 && source.store_incarnation == 0) ||
        (source.kind == NativeIdentityKind::NativeRows && source.abi == 1 && source.store_incarnation != 0);
}
GIZMO_ML_STATE_DEVICE_INLINE bool same_native_identity_source(const NativeIdentitySource &a,
                                                            const NativeIdentitySource &b)
{
    return a.kind == b.kind && a.abi == b.abi && a.row_refs == b.row_refs &&
        a.row_ref_stride == b.row_ref_stride && a.row_ref_slots == b.row_ref_slots &&
        a.row_storage_generation == b.row_storage_generation && a.slots == b.slots &&
        a.slot_stride == b.slot_stride && a.slot_capacity == b.slot_capacity &&
        a.slot_storage_generation == b.slot_storage_generation && a.store_incarnation == b.store_incarnation;
}
GIZMO_ML_STATE_DEVICE_INLINE bool native_identity_extent(const unsigned char *base, size_t stride,
                                                       size_t count, size_t width)
{
    const uintptr_t limit = uintptr_t(-1), address = reinterpret_cast<uintptr_t>(base);
    return base && count && width && stride >= width && width <= limit && address <= limit - width &&
        count - 1 <= (limit - address - width) / stride;
}
template<class T> GIZMO_ML_STATE_DEVICE_INLINE T read_native_identity(const unsigned char *source)
{
    T value{};
    auto *bytes = reinterpret_cast<unsigned char *>(&value);
    for(size_t i = 0; i < sizeof(T); ++i) {bytes[i] = source[i];}
    return value;
}
GIZMO_ML_STATE_DEVICE_INLINE bool same_row_binding(const DeviceNativeRowBinding &a,
                                                 const DeviceNativeRowBinding &b)
{
    return a.incarnation == b.incarnation && a.issuer == b.issuer && a.id == b.id &&
        a.storage_generation == b.storage_generation && a.layout_generation == b.layout_generation &&
        a.marker_generation == b.marker_generation;
}
GIZMO_ML_STATE_DEVICE_INLINE bool valid_row_binding(const DeviceNativeRowBinding &binding)
{
    return binding.incarnation && binding.id && binding.storage_generation &&
        binding.layout_generation && binding.marker_generation;
}
GIZMO_ML_STATE_DEVICE_INLINE bool device_native_current(DeviceNativeView view)
{
    if(!view.control) {return false;}
    const DeviceNativeControl &a = *view.control, &b = view.expected;
    return (a.flags & (device_native_ready | device_native_readable)) ==
               (device_native_ready | device_native_readable) &&
        a.layout_epoch == b.layout_epoch && a.phase == b.phase && a.placement_epoch == b.placement_epoch &&
        a.owner_epoch == b.owner_epoch && a.layout_fingerprint == b.layout_fingerprint &&
        a.schema == b.schema && a.source_identity == b.source_identity &&
        a.particles == b.particles && a.cells == b.cells && a.particle_stride == b.particle_stride &&
        a.cell_stride == b.cell_stride && a.num_owned == b.num_owned && a.cell_slots == b.cell_slots &&
        a.marker_base == b.marker_base && a.marker_stride == b.marker_stride &&
        a.owner_slots == b.owner_slots && a.owner_capacity == b.owner_capacity &&
        a.particle_allocation == b.particle_allocation && a.cell_allocation == b.cell_allocation &&
        native_identity_domain_valid(b.identity_source) &&
        same_native_identity_source(a.identity_source, b.identity_source) && same_row_binding(a.row_binding, b.row_binding);
}
GIZMO_ML_STATE_DEVICE_INLINE bool device_native_claim(DeviceNativeView view, size_t row, DeviceOwnerClaim &claim)
{
    claim = {};
    if(!device_native_current(view)) {return false;} // BEFORE native addresses
    const DeviceNativeControl &native = view.expected;
    if(native.identity_source.kind == NativeIdentityKind::NativeRows) {
        const auto &source = native.identity_source;
        if(row >= native.num_owned || native.num_owned > source.row_ref_slots ||
           !source.row_storage_generation || !source.slot_storage_generation ||
           !native_identity_extent(source.row_refs, source.row_ref_stride, source.row_ref_slots, sizeof(ml_owner::RowRef)) ||
           !native_identity_extent(source.slots, source.slot_stride, source.slot_capacity, sizeof(ml_owner::SlotIdentity))) {
            return false;
        }
        const auto reference = read_native_identity<ml_owner::RowRef>(source.row_refs + row * source.row_ref_stride);
        if(!reference.generation || reference.slot >= source.slot_capacity) {return false;}
        const auto owner = read_native_identity<ml_owner::SlotIdentity>(source.slots + reference.slot * source.slot_stride);
        if(owner.live != 1 || owner.slot_generation != reference.generation || !owner.handle ||
           !owner.semantic_version || !owner.token.incarnation || !owner.token.serial) {return false;}
        claim = {owner.handle, owner.token, owner.semantic_version};
        return true;
    }
    const size_t limit = size_t(-1);
    if(row >= native.num_owned || !native.marker_base || native.marker_stride < sizeof(ml_owner::Handle) ||
       row > (limit - sizeof(ml_owner::Handle)) / native.marker_stride || !native.owner_slots ||
       !native.owner_capacity || (native.owner_capacity & (native.owner_capacity - 1))) {return false;}
    ml_owner::Handle handle = 0;
    auto *bytes = reinterpret_cast<unsigned char *>(&handle);
    for(size_t i = 0; i < sizeof(handle); ++i) {bytes[i] = native.marker_base[row * native.marker_stride + i];}
    if(!handle) {return false;}
    size_t slot = device_owner_hash(handle) & (native.owner_capacity - 1);
    for(size_t visited = 0; visited < native.owner_capacity; ++visited) {
        const DeviceOwnerSlot &owner = native.owner_slots[slot];
        if(!owner.handle) {return false;}
        if(owner.handle == handle) {
            if(!owner.version || !owner.token.incarnation || !owner.token.serial) {return false;}
            claim = {handle, owner.token, owner.version};
            return true;
        }
        slot = (slot + 1) & (native.owner_capacity - 1);
    }
    return false;
}
#undef GIZMO_ML_STATE_DEVICE_INLINE

// Native callback authenticates its independently owned host phase/residency
// publication BEFORE returning device pointers; no native rows are read on host.
using DeviceNativeReadFn = bool (*)(void *, DeviceNativeView &) noexcept;
struct DeviceNativeSource { DeviceNativeReadFn read = nullptr; void *context = nullptr; };
struct DeviceField {
    size_t offset = 0, bytes = 0, scalar_bytes = 0, components = 0, rank = 0, extent_start = 0;
    Storage storage = Storage::Particle;
    NativeScalar scalar = NativeScalar::Opaque;
    NativeElement element = NativeElement::Opaque;
};
struct DeviceLayoutWitness {
    size_t particle_bytes = 0, particle_alignment = 0, cell_bytes = 0, cell_alignment = 0;
    uint64_t fingerprint = 0, schema = 0, source_identity = 0;
    const DeviceField *fields = nullptr; size_t field_count = 0;
    const size_t *extents = nullptr; size_t extent_count = 0;
};
// Library witness is build metadata, NOT an independent producer registration.
DeviceLayoutWitness device_region_layout();
enum class DeviceRegionCode : uint8_t { Ready, Pending, Busy, NeedsPreparation, Invalid, Stale, IntegrityFault, Exhausted };
enum class DeviceRegionStage : uint8_t { Empty, Capture, Prepare, Apply };
enum DeviceRegionFault : uint64_t {
    DeviceBadRow = 1, DeviceDuplicateRow = 2, DeviceDuplicateToken = 4,
    DeviceOwnerChanged = 8, DeviceTypeChanged = 16, DeviceKeyChanged = 32,
    DeviceMassMismatch = 64, // reserved ABI bit; unequal native P/Cell masses are valid state
    DeviceRetired = 128, DeviceControlChanged = 256
};
struct DeviceRegionStatus {
    uint64_t generation = 0, faults = 0;
    size_t members = 0, gas_count = 0;
    DeviceRegionStage stage = DeviceRegionStage::Empty;
    // Diagnostic completion, never permission for a rank-local post-vote decline.
    // Any Apply fault still requires the joint integrity-stop path.
    bool applied = false;
};
// Exact requested buffer payload; allocator headers/alignment, native producer
// markers/projections, external attachments and shared host catalogue are extra.
// Growing retains the old reservation until the new one is fully prepared.
// For N members, H=next_power_of_two(max(2,2N)), S=sum of the successive
// ceil-divisions of N by the native scan tile (256), including the final 1:
// images=N*(sizeof(P)+sizeof(Cell)); members=N*(1+3*sizeof(size_t)+
// sizeof(Token)+sizeof(MlParticleKey)+sizeof(DeviceSchedulerRow)+
// 2*sizeof(DeviceOwnerClaim)); hashes=2H*sizeof(size_t); scans=2S*sizeof(size_t).
// metadata is the actual field/extent payload; backend adds status and go.
// CPU backend bytes consume host headroom; GPU backend bytes consume device
// headroom. Pinned status/control and temporary metadata mirrors consume host
// headroom. Old+new reservation is the growth peak (plus new staging bytes).
struct DeviceRegionMemory {
    size_t capacity = 0, hash_slots = 0, scan_slots = 0;
    size_t images = 0, members = 0, hashes = 0, scans = 0, metadata = 0;
    size_t backend_bytes = 0, pinned_bytes = 0, host_control_bytes = 0, staging_bytes = 0;
};
bool device_region_memory(size_t capacity, DeviceRegionMemory &); // startup/idle sizing; overflow returns false
struct DeviceSchedulerRow {
    size_t row = 0, cell_index = size_t(-1);
    int64_t type = 0, time_bin = 0, wakeup = 0, ti_begstep = 0, ti_current = 0, dt_step = 0;
    double assigned_dilation = 1;
};
struct DeviceRegionImage {
    const unsigned char *particles = nullptr, *cells = nullptr;
    const ml_owner::Token *tokens = nullptr;
    const DeviceSchedulerRow *scheduler = nullptr;
    const DeviceField *fields = nullptr; const size_t *extents = nullptr;
    size_t count = 0, gas_count = 0, field_count = 0, extent_count = 0;
    uint64_t generation = 0, schema = 0, source_identity = 0;
    const DeviceOwnerClaim *capture_claims = nullptr;
    // Historical publication, committed with the successful capture. Its
    // pointer values are comparison metadata only: the image pin protects
    // detached claims/state, never the native control or its backing storage.
    // Live access requires an independently authenticated native lease.
    DeviceNativeControl capture_native{};
    bool capture_native_valid = false; // logical empty captures have no native publication
};
struct DeviceMemberRequest { const size_t *rows = nullptr; const MlParticleKey *keys = nullptr; size_t count = 0; };
template<class Exec> inline const unsigned char device_execution_type = 0;
struct DeviceExecutionRef { const void *instance = nullptr; const void *type = nullptr; };
template<class Exec> DeviceExecutionRef device_execution_ref(const Exec &exec)
{ return {&exec, &device_execution_type<Exec>}; }
class DeviceRestorePlan;
class DeviceRegionSnapshot {
public:
    DeviceRegionSnapshot() = default;
    ~DeviceRegionSnapshot(); // release only after native completion and all consumers
    DeviceRegionSnapshot(const DeviceRegionSnapshot &) = delete;
    DeviceRegionSnapshot &operator=(const DeviceRegionSnapshot &) = delete;
    // Explicit startup/idle resource preparation, including its completion fence.
    // Growth preserves the old reservation on failure, so budget old+new peak
    // storage; callers may explicitly release an unpinned image before growing.
    // Native speculative-grow admission checks actual free memory without
    // evicting classical caches; failure is a preparation gap, no physics veto.
    DeviceRegionCode reserve(DeviceExecutionRef, DeviceNativeSource, size_t capacity, const DeviceLayoutWitness &);
    template<class Exec> DeviceRegionCode reserve(const Exec &exec, DeviceNativeSource source, size_t capacity,
                                                  const DeviceLayoutWitness &witness)
    {return reserve(device_execution_ref(exec), source, capacity, witness);}
    DeviceRegionCode poll(DeviceRegionStatus &);
    DeviceRegionMemory memory() const;
    DeviceRegionCode release();
    // DEVICE bytes, never a host Snapshot. Returns empty unless retain_image()
    // has established an observation pin. That pin covers every external reader
    // until release_image receives its recorded native completion event.
    // Restore preparation/application preserve this detached image; recapture,
    // reservation replacement and release remain forbidden while it is pinned.
    DeviceRegionImage image() const;
    DeviceRegionCode retain_image();
    DeviceRegionCode release_image(const GizmoGpuEvent &native_reader_completed);
private:
    void *impl_ = nullptr;
    // Vote/image identities belong to this noncopyable object lifetime, not its
    // replaceable allocation. Neither reserve nor release resets exhaustion.
    uint64_t capture_generation_ = 0, plan_generation_ = 0;
    friend class DeviceRestorePlan;
    friend DeviceRegionCode capture_device(DeviceExecutionRef, DeviceMemberRequest, DeviceRegionSnapshot &);
    friend DeviceRegionCode prepare_restore_device(DeviceExecutionRef, DeviceMemberRequest, DeviceRegionSnapshot &, DeviceRestorePlan &);
    friend DeviceRegionCode restore_device(DeviceExecutionRef, DeviceRestorePlan &, uint64_t, bool);
};
class DeviceRestorePlan {
public:
    DeviceRestorePlan() = default;
    ~DeviceRestorePlan();
    DeviceRestorePlan(const DeviceRestorePlan &) = delete;
    DeviceRestorePlan &operator=(const DeviceRestorePlan &) = delete;
    uint64_t generation() const {return generation_;}
    const size_t *target_rows() const; // device-only current row map, pinned through cancellation
    DeviceRegionCode cancel(); // Busy until its native completion has been observed
private:
    DeviceRegionSnapshot *snapshot_ = nullptr;
    uint64_t generation_ = 0;
    friend DeviceRegionCode prepare_restore_device(DeviceExecutionRef, DeviceMemberRequest, DeviceRegionSnapshot &, DeviceRestorePlan &);
    friend DeviceRegionCode restore_device(DeviceExecutionRef, DeviceRestorePlan &, uint64_t, bool);
};
DeviceRegionCode capture_device(DeviceExecutionRef, DeviceMemberRequest, DeviceRegionSnapshot &);
DeviceRegionCode prepare_restore_device(DeviceExecutionRef, DeviceMemberRequest, DeviceRegionSnapshot &, DeviceRestorePlan &);
// Successful EXISTING global vote for this exact plan generation; no write is
// queued before this call. Caller holds the native phase/per-token write pin
// through apply completion AND native GPU scheduler reconciliation from sidecar.
DeviceRegionCode restore_device(DeviceExecutionRef, DeviceRestorePlan &, uint64_t voted_generation, bool global_yes);
template<class Exec> DeviceRegionCode capture_device(const Exec &exec, DeviceMemberRequest members, DeviceRegionSnapshot &snapshot)
{return capture_device(device_execution_ref(exec), members, snapshot);}
template<class Exec> DeviceRegionCode prepare_restore_device(const Exec &exec, DeviceMemberRequest members,
                                                            DeviceRegionSnapshot &snapshot, DeviceRestorePlan &plan)
{return prepare_restore_device(device_execution_ref(exec), members, snapshot, plan);}
template<class Exec> DeviceRegionCode restore_device(const Exec &exec, DeviceRestorePlan &plan, uint64_t generation, bool yes)
{return restore_device(device_execution_ref(exec), plan, generation, yes);}

// Immutable selected-image index. Selected/Nonmember refer ONLY to this set,
// never all enrolled owners. Native read authority is supplied by the caller.
enum class DeviceSelectedMatch { Nonmember, Selected, StaleProtected, RequiresSource, Invalid };
struct DeviceSelectedResult {
    DeviceSelectedMatch match = DeviceSelectedMatch::Invalid;
    size_t ordinal = size_t(-1);
};
struct DeviceSelectedStatus {
    uint64_t generation = 0, capture_generation = 0, faults = 0;
    size_t members = 0;
    bool complete = false;
};
constexpr uint64_t selected_bad_owner = 1, selected_duplicate_token = 2,
    selected_duplicate_row = 4, selected_bad_row = 8, selected_bad_source = 16;
struct DeviceSelectedMemory {
    size_t capacity = 0, hash_slots = 0, index_bytes = 0;
    size_t backend_bytes = 0, pinned_bytes = 0, host_control_bytes = 0;
    // Requested payload/control storage only; allocator bookkeeping and backend
    // event-runtime overhead are excluded. Source image storage is charged once
    // by its snapshot, not duplicated here. Reserve replacement budgets old+new.
};
struct DeviceSelectedControl {
    const DeviceOwnerClaim *capture_claims = nullptr;
    const DeviceSchedulerRow *scheduler = nullptr;
    const size_t *token_index = nullptr, *row_index = nullptr;
    size_t members = 0, buckets = 0;
    uint64_t generation = 0, capture_generation = 0;
    DeviceNativeControl capture_native{}; // historical comparison facts ONLY
    uint32_t flags = 0;
    bool capture_native_valid = false;
};
struct DeviceSelectedView {
    // Valid ONLY under its live DeviceSelectedLease through the last reader's
    // actual completion. Keeping a raw view after lease release grants nothing.
    const DeviceSelectedControl *control = nullptr;
    DeviceSelectedControl expected{};
};
static_assert(std::is_trivially_copyable<DeviceSelectedControl>::value &&
    std::is_trivially_copyable<DeviceSelectedStatus>::value, "selected device descriptors must be passive");
#if defined(__CUDACC__) || defined(__HIPCC__)
#define GIZMO_ML_SELECTED_INLINE __host__ __device__ inline
#else
#define GIZMO_ML_SELECTED_INLINE inline
#endif
GIZMO_ML_SELECTED_INLINE uint64_t selected_token_hash(ml_owner::Token t)
{return device_owner_hash(t.incarnation) ^ device_owner_hash(t.issuer + 1) ^ device_owner_hash(t.serial + 2);}
// Exact source/layout compatibility, NOT historical phase/read authority.
// Hash's inactive NativeRows addresses are intentionally never consulted.
GIZMO_ML_SELECTED_INLINE bool selected_same_row_backing(const DeviceNativeControl &a, const DeviceNativeControl &b)
{
    if(!native_identity_domain_valid(a.identity_source) || !native_identity_domain_valid(b.identity_source) ||
       a.source_identity != b.source_identity || a.schema != b.schema || a.layout_fingerprint != b.layout_fingerprint ||
       a.particles != b.particles || a.cells != b.cells ||
       a.particle_stride != b.particle_stride || a.cell_stride != b.cell_stride ||
       a.num_owned != b.num_owned || a.cell_slots != b.cell_slots ||
       a.identity_source.kind != b.identity_source.kind || a.identity_source.abi != b.identity_source.abi ||
       a.identity_source.store_incarnation != b.identity_source.store_incarnation ||
       !same_row_binding(a.row_binding, b.row_binding)) {return false;}
    return a.identity_source.kind == NativeIdentityKind::NativeRows
        ? same_native_identity_source(a.identity_source, b.identity_source)
        : (a.marker_base == b.marker_base && a.marker_stride == b.marker_stride &&
           a.owner_slots == b.owner_slots && a.owner_capacity == b.owner_capacity);
}
GIZMO_ML_SELECTED_INLINE bool selected_same_layout(const DeviceNativeControl &a, const DeviceNativeControl &b)
{return a.layout_epoch == b.layout_epoch && selected_same_row_backing(a, b);}
GIZMO_ML_SELECTED_INLINE bool selected_view_current(const DeviceSelectedView &view)
{
    if(!view.control) {return false;}
    const auto &a = *view.control, &b = view.expected;
    return a.flags == 1 && b.flags == 1 && a.generation && a.generation == b.generation &&
        a.capture_generation == b.capture_generation && a.members == b.members && a.buckets == b.buckets &&
        a.capture_claims == b.capture_claims && a.scheduler == b.scheduler &&
        a.token_index == b.token_index && a.row_index == b.row_index &&
        a.capture_native_valid == b.capture_native_valid &&
        (!a.capture_native_valid || selected_same_layout(a.capture_native, b.capture_native)) &&
        (!b.members || (b.capture_claims && b.scheduler && b.token_index && b.row_index &&
                       b.buckets && !(b.buckets & (b.buckets - 1))));
}
GIZMO_ML_SELECTED_INLINE DeviceSelectedResult selected_token_overlap(const DeviceSelectedView &view, ml_owner::Token token)
{
    if(!selected_view_current(view)) {return {};}
    const auto &s = view.expected;
    if(!s.members) {return {DeviceSelectedMatch::Nonmember, size_t(-1)};}
    if(!token.incarnation || !token.serial) {return {};}
    size_t slot = selected_token_hash(token) & (s.buckets - 1);
    for(size_t visited = 0; visited < s.buckets; ++visited) {
        const size_t stored = s.token_index[slot];
        if(!stored) {return {DeviceSelectedMatch::Nonmember, size_t(-1)};}
        if(stored > s.members) {return {};}
        const size_t ordinal = stored - 1;
        if(device_token_equal(s.capture_claims[ordinal].token, token)) {
            return {DeviceSelectedMatch::Selected, ordinal}; // semantic version deliberately ignored
        }
        slot = (slot + 1) & (s.buckets - 1);
    }
    return {};
}
// Caller holds an actual CURRENT native readable lease through the query.
// Historical addresses below are equality-only; the image pin never grants it.
// StaleProtected/RequiresSource/Invalid MUST NOT be interpreted as a row miss.
GIZMO_ML_SELECTED_INLINE DeviceSelectedResult selected_row_fence_impl(
    const DeviceSelectedView &view, const DeviceNativeView &current, size_t row, bool phase_successor)
{
    if(!selected_view_current(view)) {return {};}
    const auto &s = view.expected;
    const bool compatible = phase_successor
        ? (valid_row_binding(s.capture_native.row_binding) && valid_row_binding(current.expected.row_binding) &&
           current.expected.layout_epoch >= s.capture_native.layout_epoch &&
           selected_same_row_backing(s.capture_native, current.expected))
        : selected_same_layout(s.capture_native, current.expected);
    if(!s.capture_native_valid || !device_native_current(current) ||
       !compatible || row >= current.expected.num_owned) {
        return {DeviceSelectedMatch::RequiresSource, size_t(-1)};
    }
    if(!s.members) {return {DeviceSelectedMatch::Nonmember, size_t(-1)};}
    size_t slot = device_owner_hash(row) & (s.buckets - 1);
    for(size_t visited = 0; visited < s.buckets; ++visited) {
        const size_t stored = s.row_index[slot];
        if(!stored) {return {DeviceSelectedMatch::Nonmember, size_t(-1)};}
        if(stored > s.members) {return {};}
        const size_t ordinal = stored - 1;
        if(s.scheduler[ordinal].row == row) {
            DeviceOwnerClaim claim;
            const auto &captured = s.capture_claims[ordinal];
            const bool same = device_native_claim(current, row, claim) && claim.handle == captured.handle &&
                device_token_equal(claim.token, captured.token) && claim.version == captured.version;
            return {same ? DeviceSelectedMatch::Selected : DeviceSelectedMatch::StaleProtected, ordinal};
        }
        slot = (slot + 1) & (s.buckets - 1);
    }
    return {};
}
GIZMO_ML_SELECTED_INLINE DeviceSelectedResult selected_row_fence(
    const DeviceSelectedView &view, const DeviceNativeView &current, size_t row)
{return selected_row_fence_impl(view, current, row, false);}
// Continued physical membership ONLY: Selected does not certify that captured
// state bytes are current, or authorize inference/restore. Native and selected
// leases remain live through actual query completion; device metadata alone
// cannot establish caller lease lifetime. Empty binding originates at build.
// The two authenticated controls bind this set/capture, historical native row
// identity and exact current publication inside this query, with no saved receipt.
GIZMO_ML_SELECTED_INLINE DeviceSelectedResult selected_row_fence_phase_successor(
    const DeviceSelectedView &view, const DeviceNativeView &current, size_t row)
{return selected_row_fence_impl(view, current, row, true);}
class DeviceSelectedSet;
class DeviceSelectedLease {
public:
    DeviceSelectedLease() = default;
    ~DeviceSelectedLease();
    DeviceSelectedLease(const DeviceSelectedLease &) = delete;
    DeviceSelectedLease &operator=(const DeviceSelectedLease &) = delete;
    DeviceSelectedView view() const;
    DeviceRegionCode release(const GizmoGpuEvent &actual_consumer_completion);
private:
    DeviceSelectedSet *set_ = nullptr;
    uint64_t generation_ = 0;
    friend class DeviceSelectedSet;
};
class DeviceSelectedSet {
public:
    DeviceSelectedSet() = default;
    ~DeviceSelectedSet();
    DeviceSelectedSet(const DeviceSelectedSet &) = delete;
    DeviceSelectedSet &operator=(const DeviceSelectedSet &) = delete;
    // Startup/idle only: real headroom, allocation and dispatch prewarm fence.
    // Replacement preserves old reservation on ordinary preparation failure.
    DeviceRegionCode reserve(DeviceExecutionRef, size_t capacity);
    template<class Exec> DeviceRegionCode reserve(const Exec &exec, size_t capacity)
    {return reserve(device_execution_ref(exec), capacity);}
    // Optional EMPTY-only source binding is independently authenticated on GPU;
    // caller keeps its genuine readable lease/control alive through build completion.
    // Omitted binding leaves empty row queries RequiresSource; token overlap is empty.
    DeviceRegionCode build(DeviceExecutionRef, DeviceRegionSnapshot &, DeviceNativeView empty_native = {});
    template<class Exec> DeviceRegionCode build(const Exec &exec, DeviceRegionSnapshot &source, DeviceNativeView empty_native = {})
    {return build(device_execution_ref(exec), source, empty_native);}
    DeviceRegionCode poll(DeviceSelectedStatus &);
    DeviceRegionCode acquire(DeviceSelectedLease &);
    // Busy while reader pins exist; Pending while build/revoke is unobserved.
    // Own revoke completion releases the source image pin; backing stays prepared.
    DeviceRegionCode release();
    DeviceRegionCode reclaim(); // explicit startup/idle-only frees, no active pin/event
    DeviceSelectedMemory memory() const;
private:
    void *impl_ = nullptr;
    uint64_t generation_ = 0;
    friend class DeviceSelectedLease;
};
bool device_selected_memory(size_t capacity, DeviceSelectedMemory &);

struct DeviceDirectoryEntry {
    uint64_t transaction = 0;
    DeviceSelectedView selection{};
};
struct DeviceDirectoryControl {
    const DeviceDirectoryEntry *entries = nullptr;
    size_t count = 0;
    uint64_t generation = 0, source_identity = 0, source_incarnation = 0;
    uint64_t roster_generation = 0, access_generation = 0, schema = 0, layout_fingerprint = 0;
    uint32_t flags = 0;
    DeviceNativeRowBinding row_binding{};
};
struct DeviceDirectoryView {
    const DeviceDirectoryControl *control = nullptr;
    DeviceDirectoryControl expected{};
};
struct DeviceDirectoryResult {
    DeviceSelectedResult selection{};
    uint64_t transaction = 0, selected_generation = 0, capture_generation = 0;
};
struct DeviceDirectoryStatus {
    uint64_t generation = 0, roster_generation = 0, faults = 0;
    size_t entries = 0;
    bool complete = false, published = false;
};
struct DeviceDirectoryMemory {
    size_t capacity = 0, entry_bytes = 0, lease_bytes = 0;
    size_t backend_bytes = 0, pinned_bytes = 0, host_control_bytes = 0;
};
// A native producer retains the COMPLETE physical protection roster, including
// proposing and retiring consumers. Its ticket owns this span and the set
// objects through pin acquisition/release. It observes prior native LAST ACCESS
// and excludes new accesses across capture/publication, not merely across a query.
struct NativeDirectoryEntry {
    uint64_t transaction = 0;
    DeviceSelectedSet *selection = nullptr;
    uint64_t selected_generation = 0, capture_generation = 0;
};
struct NativeDirectoryRoster {
    const NativeDirectoryEntry *entries = nullptr;
    size_t count = 0;
    uint64_t source_identity = 0, source_incarnation = 0, generation = 0;
    uint64_t access_generation = 0, foreground_instance = 0;
    // Genuine native row continuity when this complete roster was retained.
    DeviceNativeRowBinding row_binding{};
};
struct NativeDirectoryAuthority {
    void *context = nullptr;
    uint64_t source_identity = 0, source_incarnation = 0;
    // Ready issues a nonzero retained ticket; every other result retains none.
    DeviceRegionCode (*retain)(void *, uint64_t &ticket) noexcept = nullptr;
    bool (*read)(void *, uint64_t ticket, NativeDirectoryRoster &) noexcept = nullptr;
    // Nonfailing HOST-only snapshot retirement AFTER set pins are discharged.
    // No wait/launch/collective, or dependency on a later directory/close. Actual
    // native access admission is separate; source identities never recycle while
    // retained evidence survives. No callback may replace surviving owner Tokens.
    void (*release)(void *, uint64_t ticket) noexcept = nullptr;
};
static_assert(std::is_trivially_copyable<DeviceDirectoryEntry>::value &&
    std::is_trivially_copyable<DeviceDirectoryControl>::value &&
    std::is_trivially_copyable<DeviceDirectoryStatus>::value, "directory descriptors must be passive");
GIZMO_ML_SELECTED_INLINE bool directory_view_current(const DeviceDirectoryView &view)
{
    if(!view.control) {return false;}
    const auto &a = *view.control, &b = view.expected;
    return a.flags == 1 && b.flags == 1 && a.generation && a.generation == b.generation &&
        a.entries == b.entries && a.count == b.count && (!b.count || b.entries) &&
        a.source_identity && a.source_identity == b.source_identity &&
        a.source_incarnation && a.source_incarnation == b.source_incarnation &&
        a.roster_generation && a.roster_generation == b.roster_generation &&
        a.access_generation && a.access_generation == b.access_generation &&
        a.schema && a.schema == b.schema && a.layout_fingerprint &&
        a.layout_fingerprint == b.layout_fingerprint && valid_row_binding(b.row_binding) &&
        same_row_binding(a.row_binding, b.row_binding);
}
GIZMO_ML_SELECTED_INLINE bool directory_entry_current(const DeviceDirectoryEntry &entry,
                                                      const DeviceDirectoryControl &directory)
{
    const auto &s = entry.selection.expected;
    return entry.transaction && selected_view_current(entry.selection) && s.capture_native_valid &&
        s.capture_generation && s.capture_native.schema == directory.schema &&
        s.capture_native.layout_fingerprint == directory.layout_fingerprint;
}
GIZMO_ML_SELECTED_INLINE bool directory_add_match(const DeviceDirectoryEntry &entry,
                                                DeviceSelectedResult result, DeviceDirectoryResult &out)
{
    if(result.match == DeviceSelectedMatch::Nonmember) {return true;}
    if((result.match != DeviceSelectedMatch::Selected && result.match != DeviceSelectedMatch::StaleProtected) ||
       out.selection.match != DeviceSelectedMatch::Nonmember) {
        out = {{DeviceSelectedMatch::RequiresSource, size_t(-1)}, 0, 0, 0}; return false;
    }
    out = {result, entry.transaction, entry.selection.expected.generation,
        entry.selection.expected.capture_generation};
    return true;
}
// Logical overlap only. It never grants permission for a native row access.
// Query work scales with the complete roster and actual bounded set probes.
GIZMO_ML_SELECTED_INLINE DeviceDirectoryResult directory_token_overlap(
    const DeviceDirectoryView &view, ml_owner::Token token)
{
    if(!token.incarnation || !token.serial || !directory_view_current(view)) {return {};}
    DeviceDirectoryResult out{{DeviceSelectedMatch::Nonmember, size_t(-1)}, 0, 0, 0};
    for(size_t i = 0; i < view.expected.count; ++i) {
        const auto &entry = view.expected.entries[i];
        if(!directory_entry_current(entry, view.expected)) {return {};}
        if(!directory_add_match(entry, selected_token_overlap(entry.selection, token), out)) {return out;}
    }
    return out;
}
// Authenticate BEFORE any dependent read, write, RNG or atomic-batch effect.
// Nonmember needs the COMPLETE current-owner roster. Foreign/ghost absence is
// not implied. Native exclusion spans the entire actual access, not just probes.
GIZMO_ML_SELECTED_INLINE DeviceDirectoryResult directory_row_fence(
    const DeviceDirectoryView &view, const DeviceNativeView &current, size_t row)
{
    if(!directory_view_current(view)) {return {};}
    const auto &d = view.expected;
    if(!device_native_current(current) || row >= current.expected.num_owned ||
       current.expected.source_identity != d.source_identity || current.expected.schema != d.schema ||
       current.expected.layout_fingerprint != d.layout_fingerprint ||
       !same_row_binding(current.expected.row_binding, d.row_binding)) {
        return {{DeviceSelectedMatch::RequiresSource, size_t(-1)}, 0, 0, 0};
    }
    DeviceDirectoryResult out{{DeviceSelectedMatch::Nonmember, size_t(-1)}, 0, 0, 0};
    DeviceOwnerClaim claim{};
    bool have_claim = false;
    for(size_t i = 0; i < d.count; ++i) {
        const auto &entry = d.entries[i];
        if(!directory_entry_current(entry, d)) {return {};}
        auto result = selected_row_fence(entry.selection, current, row);
        if(result.match == DeviceSelectedMatch::RequiresSource) {
            result = selected_row_fence_phase_successor(entry.selection, current, row);
        }
        if(result.match == DeviceSelectedMatch::RequiresSource) {
            // Access-only continuation through genuine CURRENT row authority.
            // Unknown sparse claims are NOT absence. Movement/import must preserve
            // enrolled Tokens and transfer protection to the actual current home.
            if(!have_claim) {
                if(!device_native_claim(current, row, claim)) {
                    return {{DeviceSelectedMatch::RequiresSource, size_t(-1)}, 0, 0, 0};
                }
                have_claim = true;
            }
            result = selected_token_overlap(entry.selection, claim.token);
            if(result.match == DeviceSelectedMatch::Selected) {
                const auto &captured = entry.selection.expected.capture_claims[result.ordinal];
                if(claim.handle != captured.handle || claim.version != captured.version) {
                    result.match = DeviceSelectedMatch::StaleProtected;
                }
            }
        }
        if(!directory_add_match(entry, result, out)) {return out;}
    }
    return out;
}
#undef GIZMO_ML_SELECTED_INLINE

class DeviceSelectedDirectory;
class DeviceDirectoryLease {
public:
    DeviceDirectoryLease() = default;
    ~DeviceDirectoryLease();
    DeviceDirectoryLease(const DeviceDirectoryLease &) = delete;
    DeviceDirectoryLease &operator=(const DeviceDirectoryLease &) = delete;
    DeviceDirectoryView view() const;
    DeviceRegionCode release(const GizmoGpuEvent &actual_last_access_completed);
private:
    DeviceSelectedDirectory *directory_ = nullptr;
    uint64_t generation_ = 0;
    size_t bank_ = 0;
    friend class DeviceSelectedDirectory;
};
class DeviceSelectedDirectory {
public:
    DeviceSelectedDirectory() = default;
    ~DeviceSelectedDirectory();
    DeviceSelectedDirectory(const DeviceSelectedDirectory &) = delete;
    DeviceSelectedDirectory &operator=(const DeviceSelectedDirectory &) = delete;
    DeviceRegionCode reserve(DeviceExecutionRef, NativeDirectoryAuthority, size_t capacity);
    template<class Exec> DeviceRegionCode reserve(const Exec &exec, NativeDirectoryAuthority authority, size_t capacity)
    {return reserve(device_execution_ref(exec), authority, capacity);}
    // Native roster ticket, not a caller-supplied list or completeness Boolean.
    // Current native lease covers build completion; historical bytes never grant it.
    DeviceRegionCode build(DeviceExecutionRef, DeviceNativeView current);
    template<class Exec> DeviceRegionCode build(const Exec &exec, DeviceNativeView current)
    {return build(device_execution_ref(exec), current);}
    DeviceRegionCode poll(DeviceDirectoryStatus &);
    // Pending-generation queries order on this SAME actual execution, without
    // host polling first. Failed publication is recovery on device, never miss.
    DeviceRegionCode acquire(DeviceExecutionRef, DeviceDirectoryLease &);
    template<class Exec> DeviceRegionCode acquire(const Exec &exec, DeviceDirectoryLease &lease)
    {return acquire(device_execution_ref(exec), lease);}
    DeviceRegionCode release();
    DeviceRegionCode reclaim();
    DeviceDirectoryMemory memory() const;
private:
    void *impl_ = nullptr;
    uint64_t generation_ = 0;
    friend class DeviceDirectoryLease;
};
bool device_directory_memory(size_t capacity, DeviceDirectoryMemory &);

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool self_test_all(MPI_Comm comm);
#endif

} // namespace ml_state

#endif /* ML_NEURAL_POTENTIAL */

#endif /* GIZMO_ML_STATE_REGISTRY_H */
