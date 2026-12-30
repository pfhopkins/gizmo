#ifndef GIZMO_ML_OWNER_IDENTITY_H
#define GIZMO_ML_OWNER_IDENTITY_H

#ifndef GIZMO_ML_STANDALONE_TEST
#include "../GIZMO_config.h"
#endif

#ifdef ML_NEURAL_POTENTIAL
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace ml_owner {
using Handle = std::uint64_t; // rank-local attachment; zero means absent, never a raw scientific ID
using Ancestry = std::uint64_t; // opaque native history handle, not holdout certification
// Host index placement and device probing must use this exact same primitive.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr std::uint64_t handle_hash(std::uint64_t value) noexcept
{
    value ^= value >> 30; value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27; value *= UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}
struct Token {
    std::uint64_t incarnation = 0, issuer = 0, serial = 0;
    constexpr bool operator==(const Token &other) const noexcept
    { return incarnation == other.incarnation && issuer == other.issuer && serial == other.serial; }
    constexpr bool operator!=(const Token &other) const noexcept { return !(*this == other); }
};
struct Record { Token token{}; Ancestry ancestry = 0; };
// Read-only canonical native identity ABI; publication and lifetime are native-owned.
struct alignas(8) RowRef { std::uint64_t slot = 0, generation = 0; };
struct alignas(8) SlotIdentity {
    Handle handle = 0;
    Token token{};
    std::uint64_t semantic_version = 0, slot_generation = 0;
    std::uint32_t live = 0; // 0 dead, 1 live; other values are invalid
};
static_assert(sizeof(Token) == 24 && offsetof(Token, incarnation) == 0 &&
    offsetof(Token, issuer) == 8 && offsetof(Token, serial) == 16, "native token ABI");
static_assert(std::is_standard_layout<RowRef>::value && std::is_trivially_copyable<RowRef>::value,
    "native row reference POD");
static_assert(sizeof(RowRef) == 16 && alignof(RowRef) == 8 && offsetof(RowRef, slot) == 0 &&
    offsetof(RowRef, generation) == 8, "native row reference ABI");
static_assert(std::is_standard_layout<SlotIdentity>::value && std::is_trivially_copyable<SlotIdentity>::value,
    "native slot identity POD");
static_assert(sizeof(SlotIdentity) == 56 && alignof(SlotIdentity) == 8 &&
    offsetof(SlotIdentity, handle) == 0 && offsetof(SlotIdentity, token) == 8 &&
    offsetof(SlotIdentity, semantic_version) == 32 && offsetof(SlotIdentity, slot_generation) == 40 &&
    offsetof(SlotIdentity, live) == 48, "native slot identity ABI");
// Shared handle-index layout; zero means the requested capacity is unrepresentable.
std::size_t handle_bucket_count(std::size_t capacity) noexcept;
struct ProjectionEntry { Handle handle = 0; Token token{}; std::uint64_t version = 0; };
struct ProjectionPatch { std::uint64_t bucket = 0; ProjectionEntry entry{}; };
struct ProjectionReceipt {
    std::uint64_t layout = 0, from = 0, to = 0, count = 0;
    bool full = false;
};
static_assert(std::is_standard_layout<ProjectionEntry>::value, "projection entry layout");
static_assert(sizeof(ProjectionEntry) == 5 * sizeof(std::uint64_t), "projection entry size");
static_assert(offsetof(ProjectionEntry, token) == sizeof(Handle), "projection token offset");
static_assert(offsetof(ProjectionEntry, version) == 4 * sizeof(std::uint64_t), "projection version offset");
static_assert(sizeof(ProjectionPatch) == 6 * sizeof(std::uint64_t), "projection patch size");
struct TransferExport { Handle handle = 0; Record record{}; std::uint64_t version = 0; };
struct TransferImportResult { Handle handle = 0; std::uint64_t version = 0; };
struct TransferScratch {
    std::size_t *ordinals = nullptr;
    std::size_t ordinal_slots = 0;
    // Retained for source compatibility; no result staging is used.
    TransferImportResult *results = nullptr;
    std::size_t result_slots = 0;
};
struct SemanticBirth { Ancestry ancestry = 0; };
struct SemanticUpdate { TransferExport owner{}; Ancestry ancestry = 0; };
struct SemanticResult { Handle handle = 0; Record record{}; std::uint64_t version = 0; };
struct SemanticScratch { std::size_t *ordinals = nullptr; std::size_t ordinal_slots = 0; };
struct Scope {
    std::uint64_t incarnation = 0, issuer = 0;
    // Highest previously issued serial, including retired/exported records.
    std::uint64_t serial_watermark = 0;
    // Highest rank-local handle ever published in this native marker storage.
    // Preserve across table recreation/restart, or explicitly clear ALL old
    // markers under the startup/native fence before starting from zero.
    Handle handle_watermark = 0;
};
enum class Status { Ready, Resource, Invalid, Missing, Duplicate, Exhausted, Stale };
struct RowTransfer { std::size_t source = 0, destination = 0; };
struct AffectedRows {
    std::size_t before = 0, after = 0;
    const std::size_t *removed = nullptr; std::size_t removal_count = 0;
    const RowTransfer *moved = nullptr; std::size_t move_count = 0;
    const std::size_t *introduced = nullptr; std::size_t introduction_count = 0;
};
struct AffectedRowScratch { unsigned char *marks = nullptr; std::size_t slots = 0; };
// Host-only logical row-set check on a complete composed map. Ready does not
// authenticate native events, physical markers, owner identity or attachments.
// Inputs must be immutable host-readable objects; scratch is exclusively owned.
// Uses max(before,after) prepared bytes but touches only named endpoints, O(A).
// Empty identity ignores scratch/unused spans. Failure may dirty scratch only.
Status check_affected_rows(const AffectedRows &, const AffectedRowScratch &) noexcept;
// Native producer advances these without wrap; equality is authority only while
// the independent producer and its existing phase fence enforce that contract.
struct Epoch {
    std::uint64_t layout = 0, phase = 0;
    constexpr bool operator==(const Epoch &other) const noexcept { return layout == other.layout && phase == other.phase; }
};
struct NativeSnapshot {
    const unsigned char *marker_base = nullptr;
    std::size_t marker_stride = 0, owned_rows = 0; // ghosts/import caches MUST be excluded
    Epoch epoch{};
    // Actual independently authenticated native P/CellP storage, not substituted
    // arrays carrying equal labels. Null defaults support module-only fixtures;
    // production registry authentication requires the real storage identities.
    const void *particle_base = nullptr;
    std::size_t particle_stride = 0;
    const void *cell_base = nullptr;
    std::size_t cell_stride = 0, cell_slots = 0;
};
// Trusted adapter MUST authenticate expected epoch against independent live storage
// BEFORE accessing native arrays or returning their addresses. No cached P pointer
// may be dereferenced on mismatch. It publishes only fully aligned/coherent owned
// P+CellP, and the existing native phase fence protects the entire check/apply.
using SnapshotFn = bool (*)(void *, Epoch expected, NativeSnapshot &) noexcept;
struct NativeView { SnapshotFn snapshot = nullptr; void *context = nullptr; Epoch expected{}; };

class Binding;
class Table {
public:
    Table() = default;
    Table(const Table &) = delete;
    Table &operator=(const Table &) = delete;
    Table(Table &&) = delete;
    Table &operator=(Table &&) = delete;
    // Establish once, after the caller proves communicator issuer uniqueness and
    // durable serial/handle watermarks. This module does not create a global namespace.
    Status initialize(Scope scope);
    // Explicit startup/idle-only preparation; may allocate but preserves bindings
    // and owner identity. Calls are externally serialized by the native phase fence.
    // Other operations below never allocate.
    Status reserve(std::size_t capacity);
    // Requested element storage for a fresh reservation, excluding vector
    // headers/allocator bookkeeping. Growth must budget old and new together.
    static bool reservation_bytes(std::size_t capacity, std::size_t &bytes) noexcept;
    // Actual retained vector extents; reserve peak includes these OLD allocations
    // and every requested successor allocation, excluding allocator bookkeeping.
    bool allocated_bytes(std::size_t &bytes) const noexcept;
    bool reservation_peak_bytes(std::size_t capacity, std::size_t &requested,
                                std::size_t &peak) const noexcept;
    std::size_t projection_bucket_count() const noexcept { return handles_.size(); }
    std::uint64_t projection_layout() const noexcept { return projection_layout_; }
    std::uint64_t projection_revision() const noexcept { return projection_revision_; }
    bool projection_full_rebase_required() const noexcept { return projection_full_; }
    // Native-exclusive read; resolves actual index ordinals, never exposes them.
    // Failure leaves out unchanged; an empty bucket returns an all-zero payload.
    bool projection_at(std::size_t bucket, ProjectionEntry &out) const noexcept;
    // Caller storage is private/prepared and remains immutable through its event.
    // All failure checks precede writes to patch/receipt/journal. A delta starts
    // at the previous successful freeze's to; a full rebase starts from zero.
    Status freeze_projection(ProjectionPatch *patch, std::size_t capacity,
                             ProjectionReceipt &receipt) noexcept;
    // Required if a frozen patch is abandoned. Source must stay closed until a
    // new full image completes; this does not authenticate GPU completion.
    void require_full_projection() noexcept { projection_full_ = true; }
    // Checked requested scratch storage; allocation and old/new peak accounting
    // belong to the caller's startup/idle reservation lifecycle.
    static bool transfer_scratch_size(std::size_t exports, std::size_t imports,
        std::size_t &ordinal_slots, std::size_t &result_slots,
        std::size_t &ordinal_bytes, std::size_t &result_bytes) noexcept;
    // Uses only ordinal scratch; all products/sums are checked. No result staging.
    static bool semantic_scratch_size(std::size_t removals, std::size_t imports,
        std::size_t updates, std::size_t &ordinal_slots,
        std::size_t &ordinal_bytes) noexcept;
    // Exclusive, non-suspending native phase only. Inputs are immutable and history
    // references already translated locally; native handoff authority is external.
    // All used buffers must be mutually disjoint and outside this Table's storage.
    // Returned failures preserve Table/highwaters/outputs; scratch may change.
    // Ready publishes exact destination-local versions in import order. An impossible
    // failure after mutation begins terminates rather than returning partial state.
    Status apply_native_transfer(const TransferExport *exports, std::size_t export_count,
        const Record *imports, std::size_t import_count,
        TransferImportResult *outputs, std::size_t output_slots,
        TransferScratch scratch) noexcept;
    // Same exclusive phase/alias/failure contract as transfer. Removal reasons,
    // real birth authority and translated opaque histories are producer-owned.
    // Results are imports, births, updates; no caller callbacks or allocations.
    // Survivors keep Handle/Token; unchanged ancestry keeps its version. Physical
    // writes still require independent native epochs and Engine2 write fences.
    // Fully empty initialized batches return Ready; unchanged update-only batches
    // validate ranges/claims/output but advance no watermark/journal/revision.
    Status apply_native_semantics(const TransferExport *removals, std::size_t removal_count,
        const Record *imports, std::size_t import_count,
        const SemanticBirth *births, std::size_t birth_count,
        const SemanticUpdate *updates, std::size_t update_count,
        SemanticResult *outputs, std::size_t output_slots,
        SemanticScratch scratch) noexcept;
    Status mint(Ancestry ancestry, Handle &handle, Record &record);
    Status import_owner(Record record, Handle &handle);
    Status export_owner(Handle handle, Record &record) const;
    Status retire(Handle handle);
    Status set_ancestry(Handle handle, Ancestry ancestry);
    bool lookup(Handle handle, Record &record) const;
    // Read-only projection under the native phase fence; missing owners return
    // an empty record/version. The portable Record wire layout is unchanged.
    bool lookup(Handle handle, Record &record, std::uint64_t &version) const;
    Scope scope() const { return scope_; }
    std::size_t size() const { return size_; }
    std::size_t capacity() const { return entries_.size(); }

    /* Producer obligations (NOT wired by this standalone module):
     * - Publish a minted handle into independently owned native marker storage;
     *   byte permutations carry that marker. Clone/new child MUST mint a new token;
     *   survivors retain tokens. Ghost copies never enroll or become writable.
     * - Revoke external phase BEFORE native overwrite/reallocation/reorder/event;
     *   quiesce existing device readers using native fences; prohibit new binding
     *   until the entire operation and host/device marker publication finish.
     *   Native mutations always proceed; Resource/Exhausted revoke dependent ML
     *   authority and leave native evolution enabled, never block or allocate.
     * - Export sparse Record in EXISTING native transport order. Import after
     *   native transport succeeds, patch received markers to destination handles
     *   before publication, retire source at native ownership handoff. Imports
     *   require actual current native ownership receipts, never replayed exports. No new ack
     *   or MPI protocol. Raw copied rank-local handles are not portable authority.
     * - Raw restart persists scope/serial/handle watermarks, sparse Record and native attachment
     *   ordering before optional redistribution; imported local-issuer serials
     *   raise the watermark. A fork must use an independent incarnation if old
     *   token references survive outside it. Missing raw/snapshot metadata requires
     *   dependent-model scope invalidation and a fresh independently named table.
     *   Recreating a table preserves the local handle watermark even under a new
     *   incarnation, unless the producer clears every old marker before publication.
     *   Ancestry remains opaque; Engine 1/2 owns real statistical exclusions.
     */
private:
    struct Entry { Handle handle = 0; Record record{}; std::uint64_t version = 0; bool live = false; };
    std::vector<Entry> entries_;
    std::vector<std::size_t> handles_, tokens_, free_;
    std::vector<std::size_t> dirty_buckets_;
    std::vector<std::uint8_t> dirty_flags_;
    std::size_t dirty_count_ = 0;
    std::uint64_t projection_layout_ = 0, projection_revision_ = 0, frozen_revision_ = 0;
    bool projection_full_ = false;
    std::size_t size_ = 0, free_count_ = 0;
    Scope scope_{};
    Handle handle_watermark_ = 0;
    std::uint64_t version_watermark_ = 0;
    bool initialized_ = false;
    template<class Result> Status apply_semantic_core(
        const TransferExport *, std::size_t, const Record *, std::size_t,
        const SemanticBirth *, std::size_t, const SemanticUpdate *, std::size_t,
        Result *, std::size_t, SemanticScratch) noexcept;
    std::size_t find_handle(Handle, std::size_t *bucket = nullptr) const;
    std::size_t find_token(Token) const;
    Status insert(Record, Handle &);
    Status projection_preflight() const noexcept;
    void mark_projection(std::size_t bucket) noexcept;
    void erase_owner(std::size_t entry, std::size_t handle_bucket) noexcept;
    friend class Binding;
};

class Binding {
public:
    Binding() = default;
    Binding(const Binding &) = delete;
    Binding &operator=(const Binding &) = delete;
    Binding(Binding &&) = delete;
    Binding &operator=(Binding &&) = delete;
    // Table and native-view context must outlive this binding and every consumer.
    // Their addresses remain stable. External Engine 2 supplies exclusive per-token
    // write fences; identity validation alone is NOT transaction mutual exclusion.
    // Explicit idle preparation; all three operations change stamp, including
    // failed preparation/reset, so an old PreparedRestore never follows a new plan.
    Status reserve(std::size_t count);
    Status prepare(const Table &, NativeView, const std::size_t *rows, std::size_t count);
    void reset();
    bool valid() const; // authenticates live external epoch BEFORE every marker read
    bool valid_for_cell_slots(std::size_t minimum) const;
    // Binds caller arrays to retained trusted storage identities and CURRENT
    // authenticated native extents. Unrelated appends within unchanged storage
    // do not revoke existing member authority.
    bool matches_storage(const void *particle_base, std::size_t particle_stride,
                         std::size_t owned_rows, const void *cell_base,
                         std::size_t cell_stride, std::size_t cell_slots) const;
    std::uint64_t stamp() const { return stamp_; }
    std::size_t count() const { return count_; }
    std::size_t row(std::size_t i) const; // immutable private copy; out of range -> SIZE_MAX
    Token token(std::size_t i) const; // out of range -> invalid zero token
    using ApplyFn = void (*)(std::size_t row, std::size_t member, void *) noexcept;
    // Repeatable utility, NOT a one-shot registry transaction/commit object.
    // Validates ALL rows/tokens before first callback. Callback and native adapter
    // obey the existing external phase fence; callback must not mutate identity,
    // initiate native events, throw, or release the fence between writes.
    Status apply(ApplyFn, void *) const;
private:
    bool validate(NativeSnapshot &) const;
    struct Member { std::size_t row = 0; Handle handle = 0; Token token{}; std::uint64_t version = 0; };
    struct Seen { std::uint64_t stamp = 0; std::size_t member = 0; };
    std::vector<Member> members_;
    std::vector<Seen> seen_rows_, seen_tokens_;
    const Table *table_ = nullptr;
    NativeView view_{};
    NativeSnapshot prepared_native_{}; // address/shape equality only; never read through this cache
    std::size_t count_ = 0;
    std::uint64_t stamp_ = 0;
    bool exhausted_ = false, prepared_ = false;
};
} // namespace ml_owner
#endif
#endif
