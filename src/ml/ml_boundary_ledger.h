#ifndef GIZMO_ML_BOUNDARY_LEDGER_H
#define GIZMO_ML_BOUNDARY_LEDGER_H

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <Kokkos_Macros.hpp>
#endif
#include "ml_deploy_engine.h"
#include "ml_state_registry.h"

#ifdef ML_NEURAL_POTENTIAL

#include <cstddef>
#include <cstdint>
#include <mpi.h>

namespace ml_boundary {

constexpr size_t ML_BOUNDARY_MAX_LINEAGE_KEYS = 64;

/* Caller names accepted integration boundaries in one ordered integer clock. */
using Tick = uint64_t;

struct Instant {
    Tick tick = 0;
    /* All ranks in the transaction use the same native operation order for phases.
     * Receipt arrival order and the TopologyPhase stamp are independent of this ordinal.
     * Phase zero is the start of a tick and the cutoff used by integer-only callers. */
    uint32_t phase = 0;

    KOKKOS_INLINE_FUNCTION bool operator<(const Instant &other) const
    {
        return tick < other.tick || (tick == other.tick && phase < other.phase);
    }

    KOKKOS_INLINE_FUNCTION bool operator==(const Instant &other) const
    {
        return tick == other.tick && phase == other.phase;
    }
};

struct Interval {
    Tick begin = 0;
    Tick end = 0;
    uint32_t begin_phase = 0;
    uint32_t end_phase = 0;

    KOKKOS_INLINE_FUNCTION Instant opening() const {return {begin, begin_phase};}
    KOKKOS_INLINE_FUNCTION Instant closing() const {return {end, end_phase};}

    KOKKOS_INLINE_FUNCTION bool operator==(const Interval &other) const
    {
        return opening() == other.opening() && closing() == other.closing();
    }
};

struct Window {
    int region = -1;
    uint64_t transaction = 0;
    uint64_t topology = 0;
    uint64_t schema = 0;
    Interval ticks{};
};

struct Channel {
    /* Stable slot identifier; zero is invalid. */
    uint64_t id = 0;
    /* Energy closure weight (e.g. 1.0 for gas/kinetic, c/c_reduced for M1 radiation, 0 to exclude). */
    double energy_weight = 0.0;
};

struct Contribution {
    MlParticleKey producer{};
    /* Stable within the transaction and including substep, native phase and
     * contribution slot. Separate contributions from one producer use distinct sequences. */
    uint64_t sequence = 0;
};

enum class Kind : uint8_t { Face, InteriorSource, ExteriorSource, Membership, DirectedFace };
enum class Side : uint8_t { Interior, Exterior };
enum class Locality : uint8_t { Interior, Exterior, Both };
enum class Topology : uint8_t { Split, Merge, RetaggedMerge, SideCrossing };

struct Entry {
    Contribution id{};
    Interval ticks{};
    Kind kind = Kind::Face;
    Locality local = Locality::Interior;
    uint32_t mechanism = 0;
    MlParticleKey interior{};
    MlParticleKey exterior{};
};

struct Storage {
    Entry *records = nullptr;
    size_t record_capacity = 0;
    double *values = nullptr;
    size_t value_capacity = 0;
    size_t *order = nullptr;
    size_t order_capacity = 0;
};

enum class Prefix : uint8_t { Included, Excluded, Recompute };

/* A point at the cutoff belongs to the next interval. A native phase can split one tick. */
KOKKOS_INLINE_FUNCTION Prefix classify_prefix(Interval ticks, Instant cutoff)
{
    const Instant start = ticks.opening(), end = ticks.closing();
    if(end < start) {return Prefix::Recompute;}
    if(!(start < cutoff)) {return Prefix::Excluded;}
    return cutoff < end ? Prefix::Recompute : Prefix::Included;
}

KOKKOS_INLINE_FUNCTION Prefix classify_prefix(Interval ticks, Tick cutoff)
{
    return classify_prefix(ticks, Instant{cutoff, 0});
}

/* Retagged merge requires the adapter's verified pre-mutation survivor key.
 * Enforces a fail-closed cap of ML_BOUNDARY_MAX_LINEAGE_KEYS per topology event. */
bool valid_lineage(Topology change, const MlParticleKey *before, size_t before_count,
                   const MlParticleKey *after, size_t after_count,
                   const MlParticleKey *retagged_progenitor = nullptr);

namespace detail {
KOKKOS_INLINE_FUNCTION bool same_key(const MlParticleKey &a, const MlParticleKey &b)
{
    return a.id == b.id && a.id_child == b.id_child && a.id_gen == b.id_gen;
}

KOKKOS_INLINE_FUNCTION bool valid_locality(Kind kind, Locality local)
{
    switch(kind) {
    case Kind::InteriorSource: return local == Locality::Interior;
    case Kind::ExteriorSource: return local == Locality::Exterior;
    case Kind::DirectedFace: return local == Locality::Interior || local == Locality::Exterior;
    case Kind::Face:
    case Kind::Membership:
        return local == Locality::Interior || local == Locality::Exterior || local == Locality::Both;
    }
    return false;
}
} // namespace detail

/* A staged entry must fit the agreed window and name the native endpoints of
 * its operation. The producer separately authenticates ownership and payload. */
KOKKOS_INLINE_FUNCTION bool valid_entry(const Window &window, const Entry &entry)
{
    const Instant start = entry.ticks.opening(), end = entry.ticks.closing();
    if(start < window.ticks.opening() || !(start < window.ticks.closing()) ||
       window.ticks.closing() < end || end < start || !detail::valid_locality(entry.kind, entry.local)) {
        return false;
    }
    switch(entry.kind) {
    case Kind::Face:
        return !detail::same_key(entry.interior, entry.exterior);
    case Kind::DirectedFace:
        return !detail::same_key(entry.interior, entry.exterior) &&
               detail::same_key(entry.id.producer, entry.local == Locality::Interior ? entry.interior : entry.exterior);
    case Kind::InteriorSource:
    case Kind::ExteriorSource:
        return entry.mechanism != 0;
    case Kind::Membership:
        return start == end;
    }
    return false;
}

/* Canonical contribution identity inside one transaction. */
KOKKOS_INLINE_FUNCTION bool contribution_less(const Contribution &a, const Contribution &b)
{
    if(a.producer.id != b.producer.id) {return a.producer.id < b.producer.id;}
    if(a.producer.id_child != b.producer.id_child) {return a.producer.id_child < b.producer.id_child;}
    if(a.producer.id_gen != b.producer.id_gen) {return a.producer.id_gen < b.producer.id_gen;}
    return a.sequence < b.sequence;
}

KOKKOS_INLINE_FUNCTION bool same_contribution(const Contribution &a, const Contribution &b)
{
    return a.sequence == b.sequence && detail::same_key(a.producer, b.producer);
}

/* Compare the receipt metadata of two deliveries with the same contribution identity. */
KOKKOS_INLINE_FUNCTION bool same_receipt(const Entry &a, const Entry &b)
{
    return a.ticks == b.ticks &&
           a.kind == b.kind && a.local == b.local && a.mechanism == b.mechanism &&
           detail::same_key(a.interior, b.interior) && detail::same_key(a.exterior, b.exterior);
}

KOKKOS_INLINE_FUNCTION bool owns_endpoint(const Entry &entry, Side side)
{
    if(!detail::valid_locality(entry.kind, entry.local)) {return false;}
    switch(side) {
    case Side::Interior: return entry.local == Locality::Interior || entry.local == Locality::Both;
    case Side::Exterior: return entry.local == Locality::Exterior || entry.local == Locality::Both;
    }
    return false;
}

/* A shared exchange counts on the interior owner. A directed payment or a
 * source counts on the side whose native state it actually changes. */
KOKKOS_INLINE_FUNCTION bool counts_for_audit(const Entry &entry)
{
    if(entry.kind == Kind::DirectedFace) {return detail::valid_locality(entry.kind, entry.local);}
    return owns_endpoint(entry, entry.kind == Kind::ExteriorSource ? Side::Exterior : Side::Interior);
}

KOKKOS_INLINE_FUNCTION double signed_delta(const Entry &entry, Side side, double value)
{
    if(entry.kind == Kind::InteriorSource) {return side == Side::Interior ? value : 0.0;}
    if(entry.kind == Kind::ExteriorSource) {return side == Side::Exterior ? value : 0.0;}
    if(entry.kind == Kind::DirectedFace && !owns_endpoint(entry, side)) {return 0.0;}
    return side == Side::Interior ? value : -value;
}

class Ledger {
public:
    Ledger() = default;
    Ledger(const Ledger &) = delete;
    Ledger &operator=(const Ledger &) = delete;

    /* Reuse one instance per region with strictly increasing nonzero transaction IDs
     * (transaction == 0 is rejected because the initial high-water mark is 0).
     * Caller owns disjoint host-coherent storage spans until close. */
    bool begin(Window window, const Channel *channels, size_t width, Storage storage);
    /* Exchange/membership vectors are signed positive towards the interior;
     * source vectors are signed positive for a gain on their named side.
     * Kind::Face records a shared amount with opposite endpoint signs.
     * Kind::DirectedFace records one endpoint's native update over an interval or
     * at an application instant. A payment on the other endpoint is a separate
     * contribution with its own clock and amount. */
    bool append(Window window, const Entry &entry, const double *values, size_t count);
    using ValidateLocal = bool (*)(const Entry &, const double *, size_t, void *) noexcept;
    bool prepare(Window window, ValidateLocal validate, void *context);
    size_t prepared_count() const;
    const Entry *prepared_entry(size_t ordinal, const double *&values) const;

    using Publish = void (*)(const Ledger &, void *) noexcept;
    bool commit(Window window, Publish publish, void *context);
    bool rollback(Window window);

private:
    enum class Phase : uint8_t { Closed, Open, Failed, Preparing, Prepared, Publishing };
    void close();

    Window window_{};
    Storage storage_{};
    size_t width_ = 0;
    size_t count_ = 0;
    Phase phase_ = Phase::Closed;
};

/* Independent conservation audit and weighted total-energy closure. */
bool inventory_residual(const double *before, const double *after,
                        const double *accepted, double *residual, size_t count);
bool energy_closure(const Channel *channels, const double *residual, size_t count, double &energy);

/* Consolidated pre-mutation topology preflight & exact physical interface step-ratio check. */
enum class PreflightDecision : uint8_t { Ready, Interrupt, Retry, Invalid };

struct TopologyPhase {
    uint64_t layout_epoch = 0;
    uint64_t mutation_phase = 0;
};

struct OpeningRow {
    int row = -1;
    int type = -1;
};

struct TopologyCandidate {
    Topology change = Topology::Split;
    TopologyPhase phase{};
    const MlParticleKey *before = nullptr;
    const OpeningRow *opening_rows = nullptr;
    size_t before_count = 0;
    const MlParticleKey *after = nullptr;
    size_t after_count = 0;
    const MlParticleKey *retagged_progenitor = nullptr;
};

struct LiveOwner {
    MlParticleKey key{};
    int type = -1;
    bool alive = false;
};

struct PreflightResult {
    PreflightDecision decision = PreflightDecision::Invalid;
    uint32_t fenced_regions = 0;
};

using ReadOwnerFn = bool (*)(int row, LiveOwner &, void *) noexcept;
using FindFenceFn = int (*)(const MlParticleKey &, void *) noexcept;
using CheckDestinationFn = bool (*)(const TopologyCandidate &, size_t ordinal, void *) noexcept;

/* Read-only pre-mutation topology preflight. FindFenceFn returns -1 on miss or an Engine 2
 * region ID [0, ML_DEPLOY_MAX_REGIONS) on hit. */
PreflightResult preflight_topology(const TopologyCandidate &candidate, TopologyPhase current_phase,
                                   ReadOwnerFn read_owner, FindFenceFn find_fence,
                                   CheckDestinationFn check_destination, void *context);

/* Preflight a complete owner list for one native phase that reads or updates existing rows.
 * The producer supplies all local owners, including those found by an exterior or imported
 * source. Even an empty list (count=0) carries the phase in which it was built.
 * This check validates the stamp and live rows before looking up fences. The caller combines
 * rank results, retains any already raised interrupt, and rebuilds stale lists or plans after recovery. */
PreflightResult preflight_existing_owners(TopologyPhase plan_phase, TopologyPhase current_phase,
                                          const MlParticleKey *keys, const OpeningRow *opening_rows,
                                          size_t count, ReadOwnerFn read_owner,
                                          FindFenceFn find_fence, void *context);

/* Bit-exact IEEE-754 binary64 check that two positive finite physical timesteps satisfy
 * max(first, second) <= 4 * min(first, second), immune to flush-to-zero on subnormals. */
bool within_interface_step_ratio(double first, double second);

/* Physical-owner native receipt path. Legacy Ledger remains a separate type:
 * scientific-label entries cannot silently enter this transaction. All views
 * below are immutable, preprepared native-owned storage in ONE memory space.
 * Host OwnerLedger is a reference path; GPU tasks use the inline validators on
 * resident staging views. Never pass device pointers to the host methods. */
enum class OwnerStatus : uint8_t { Ready, Pending, NeedsPreparation, Invalid, AuthorityChanged,
    Incomplete, ConflictingReceipt, PhysicsRejected, Busy, IntegrityFault };
struct OwnerEndpoint {
    ml_owner::Token token{};
    ml_state::DeviceOwnerClaim claim{};
    size_t row = size_t(-1), binding_member = size_t(-1);
    bool local = false; // current owned endpoint, never an imported ghost
};
struct OwnerMeasure {
    ml_owner::Token owner{};
    uint64_t invocation = 0, convention = 0, context = 0;
    Interval application{};
    double duration = 0;
    size_t assigned_clock = size_t(-1);
    bool requires_assigned_clock = false;
    // Native convention chooses its actual argument representation. One is the
    // existing native double duration above; other schemas retain typed bytes.
    uint64_t argument_schema = 1;
    size_t argument_begin = 0, argument_bytes = 0;
};
struct OwnerClockPayload {
    ml_owner::Token owner{};
    uint64_t schema = 0;
    size_t begin = 0, bytes = 0;
};
struct OwnerReceipt {
    OwnerEndpoint producer{};
    uint64_t invocation = 0, contribution = 0, mechanism = 0, native_phase = 0;
    Interval application{};
    size_t affected_begin = 0, affected_count = 0;
    size_t measure_begin = 0, measure_count = 0;
    size_t value_begin = 0, value_count = 0;
    size_t child_count = 0; // native sealed lifecycle disposition, no lineage cap
    size_t child_begin = 0; // canonical native prefix, no serial sum at prepare
};
struct NativeSegmentCount {
    size_t records = 0, affected = 0, measures = 0, values = 0, clocks = 0, children = 0;
};
struct NativeReceiptControl {
    uint64_t scope = 0, exchange = 0, topology = 0, phase = 0, schema = 0, publication = 0;
    int source_rank = -1;
    size_t peer = 0, callback = 0;
    size_t record_offset = 0; // canonical exchange-wide packed ordinal
    bool outgoing = false, complete = false;
    const OwnerReceipt *records = nullptr;
    const OwnerEndpoint *affected = nullptr;
    const OwnerMeasure *measures = nullptr;
    const double *values = nullptr;
    const OwnerClockPayload *clocks = nullptr;
    const unsigned char *clock_bytes = nullptr, *argument_bytes = nullptr;
    size_t clock_byte_count = 0, argument_byte_count = 0;
    NativeSegmentCount count{};
};
struct NativeReceiptView {
    const NativeReceiptControl *control = nullptr; // independent live native control
    NativeReceiptControl expected{}; // native accepted publication, not wire data
};
struct NativeExchangeControl {
    uint64_t scope = 0, exchange = 0, topology = 0, phase = 0, schema = 0, publication = 0;
    size_t peers = 0, callbacks = 0;
    // Canonical [incoming/outgoing][callback][peer], INCLUDING zero segments.
    const NativeSegmentCount *expected_counts = nullptr;
    const int *expected_source_ranks = nullptr; // actual native route, not peer-slot index
    const NativeReceiptView *segments = nullptr; // canonical accepted directory
    size_t segment_count = 0;
    size_t total_records = 0;
    bool complete = false;
};
struct NativeExchangeView {
    const NativeExchangeControl *control = nullptr;
    NativeExchangeControl expected{};
    const NativeReceiptView *segments = nullptr;
    size_t segment_count = 0;
};
struct OwnerAuthority {
    ml_state::DeviceNativeView local{};
    NativeExchangeView exchange{};
    // Host reference binding, checked independently of native control/claims.
    // GPU producer uses the same native claim projection and phase fence.
    const ml_owner::Binding *binding = nullptr;
    uint64_t binding_stamp = 0;
};
// Explicit HOST-only native publisher. It authenticates current host placement
// before returning any addresses. No conversion from device staging is implicit.
// Physics/model callbacks cannot serve as this native memory-space authority.
using HostAuthorityRead = bool (*)(void *, ml_state::DeviceNativeView &, NativeExchangeView &) noexcept;
struct HostOwnerAuthority {
    HostAuthorityRead read = nullptr;
    void *context = nullptr;
    const ml_owner::Binding *binding = nullptr;
    uint64_t binding_stamp = 0;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GIZMO_ML_BOUNDARY_INLINE __host__ __device__ inline
#else
#define GIZMO_ML_BOUNDARY_INLINE inline
#endif
GIZMO_ML_BOUNDARY_INLINE bool same_native_count(NativeSegmentCount a, NativeSegmentCount b)
{
    return a.records == b.records && a.affected == b.affected && a.measures == b.measures &&
           a.values == b.values && a.clocks == b.clocks && a.children == b.children;
}
GIZMO_ML_BOUNDARY_INLINE bool native_receipt_current(NativeReceiptView v)
{
    if(!v.control) {return false;}
    const auto &a = *v.control, &b = v.expected;
    return a.complete && a.scope && a.publication && a.scope == b.scope && a.exchange == b.exchange &&
        a.topology == b.topology && a.phase == b.phase && a.schema == b.schema && a.publication == b.publication &&
        a.source_rank == b.source_rank && a.peer == b.peer && a.callback == b.callback && a.outgoing == b.outgoing &&
        a.record_offset == b.record_offset &&
        a.records == b.records && a.affected == b.affected && a.measures == b.measures && a.values == b.values &&
        a.clocks == b.clocks && a.clock_bytes == b.clock_bytes && a.argument_bytes == b.argument_bytes &&
        a.clock_byte_count == b.clock_byte_count && a.argument_byte_count == b.argument_byte_count &&
        same_native_count(a.count, b.count);
}
// Control validation MUST finish before reading segment counts or payloads.
GIZMO_ML_BOUNDARY_INLINE bool native_exchange_control_current(NativeExchangeView v)
{
    if(!v.control) {return false;}
    const auto &a = *v.control, &b = v.expected;
    if(!a.complete || !a.scope || !a.publication || a.scope != b.scope || a.exchange != b.exchange ||
       a.topology != b.topology || a.phase != b.phase || a.schema != b.schema || a.publication != b.publication ||
       a.peers != b.peers || a.callbacks != b.callbacks || a.expected_counts != b.expected_counts ||
       a.expected_source_ranks != b.expected_source_ranks || a.total_records != b.total_records ||
       a.segments != b.segments || a.segment_count != b.segment_count ||
       !a.peers || !a.callbacks || a.peers > size_t(-1) / 2 / a.callbacks) {return false;}
    const size_t count = 2 * a.peers * a.callbacks;
    if(v.segment_count != count || a.segment_count != count || v.segments != a.segments || !v.segments ||
       !a.expected_counts || !a.expected_source_ranks) {return false;}
    return true;
}
// One canonical directory entry per GPU lane; no serial peer scan in the
// control/seal kernel. Adjacent offsets prove the complete packed partition.
GIZMO_ML_BOUNDARY_INLINE bool native_exchange_segment_current(NativeExchangeView v, size_t i)
{
    if(!native_exchange_control_current(v) || i >= v.segment_count) {return false;}
    const auto &a = v.expected;
        const auto &s = v.segments[i];
        if(!native_receipt_current(s)) {return false;}
        const auto &p = s.expected;
        const size_t records = i ? v.segments[i-1].expected.record_offset + v.segments[i-1].expected.count.records : 0;
        if(i && records < v.segments[i-1].expected.record_offset) {return false;}
        if(p.scope != a.scope || p.exchange != a.exchange || p.topology != a.topology || p.phase != a.phase ||
           p.schema != a.schema || p.source_rank < 0 || p.source_rank != a.expected_source_ranks[i] ||
           p.record_offset != records || p.count.records > size_t(-1) - records ||
           p.peer != i % a.peers || p.callback != (i / a.peers) % a.callbacks ||
           p.outgoing != (i >= a.peers * a.callbacks) ||
           !same_native_count(p.count, a.expected_counts[i]) ||
           p.count.records > size_t(-1)/sizeof(OwnerReceipt) || p.count.affected > size_t(-1)/sizeof(OwnerEndpoint) ||
           p.count.measures > size_t(-1)/sizeof(OwnerMeasure) || p.count.values > size_t(-1)/sizeof(double) ||
           p.count.clocks > size_t(-1)/sizeof(OwnerClockPayload) ||
           (p.count.records && !p.records) || (p.count.affected && !p.affected) ||
           (p.count.measures && !p.measures) || (p.count.values && !p.values) ||
           (p.count.clocks && !p.clocks) || (p.clock_byte_count && !p.clock_bytes) ||
           (p.argument_byte_count && !p.argument_bytes)) {return false;}
    return i + 1 != v.segment_count || records + p.count.records == a.total_records;
}
GIZMO_ML_BOUNDARY_INLINE bool native_exchange_current(NativeExchangeView v)
{
    if(!native_exchange_control_current(v)) {return false;}
    for(size_t i = 0; i < v.segment_count; ++i) {
        if(!native_exchange_segment_current(v, i)) {return false;}
    }
    return true;
}
GIZMO_ML_BOUNDARY_INLINE bool owner_endpoint_wellformed(const OwnerEndpoint &owner)
{
    if(!owner.token.incarnation || !owner.token.serial) {return false;}
    return !owner.local || (owner.claim.handle && owner.claim.version &&
        owner.claim.token.incarnation && owner.claim.token.serial);
}
GIZMO_ML_BOUNDARY_INLINE bool owner_claim_current(ml_state::DeviceNativeView local, const OwnerEndpoint &owner)
{
    if(!owner.local) {return true;} // ONLY valid inside an authenticated accepted native receipt
    ml_state::DeviceOwnerClaim current{};
    return ml_state::device_native_claim(local, owner.row, current) && current.handle == owner.claim.handle &&
        current.version == owner.claim.version && ml_state::device_token_equal(current.token, owner.token) &&
        ml_state::device_token_equal(current.token, owner.claim.token);
}
// Safe authority-only walk: controls and the affected span precede every
// endpoint read. No duration/value/clock payload is needed for this recheck.
GIZMO_ML_BOUNDARY_INLINE OwnerStatus validate_owner_claims(ml_state::DeviceNativeView local,
    NativeReceiptView source, size_t ordinal)
{
    if(!ml_state::device_native_current(local) || !native_receipt_current(source)) {return OwnerStatus::AuthorityChanged;}
    const auto &s = source.expected;
    if(ordinal >= s.count.records || !s.records) {return OwnerStatus::Invalid;}
    const auto &r = s.records[ordinal];
    OwnerStatus malformed = OwnerStatus::Ready;
    if(!owner_endpoint_wellformed(r.producer)) {malformed = OwnerStatus::Invalid;}
    else if(!owner_claim_current(local, r.producer)) {return OwnerStatus::AuthorityChanged;}
    if(r.affected_begin > s.count.affected || r.affected_count > s.count.affected-r.affected_begin ||
       (r.affected_count && !s.affected)) {return OwnerStatus::Invalid;}
    for(size_t i = 0; i < r.affected_count; ++i) {
        const auto &owner = s.affected[r.affected_begin+i];
        if(!owner_endpoint_wellformed(owner)) {malformed = OwnerStatus::Invalid;}
        else if(!owner_claim_current(local, owner)) {return OwnerStatus::AuthorityChanged;}
    }
    return malformed;
}
// A native caller launches these pure checks on admitted device staging storage;
// they do not allocate, enqueue, synchronize, communicate or publish native state.
GIZMO_ML_BOUNDARY_INLINE OwnerStatus validate_owner_receipt(ml_state::DeviceNativeView local,
    NativeReceiptView source, size_t ordinal, const Window &window)
{
    const auto claims = validate_owner_claims(local, source, ordinal);
    if(claims != OwnerStatus::Ready) {return claims;}
    const auto &s = source.expected;
    if(ordinal >= s.count.records || !s.records) {return OwnerStatus::Invalid;}
    const OwnerReceipt &r = s.records[ordinal];
    if(r.application.opening() < window.ticks.opening() || !(r.application.opening() < window.ticks.closing()) ||
       window.ticks.closing() < r.application.closing() || r.application.closing() < r.application.opening() ||
       !r.invocation || !r.mechanism || r.native_phase != s.phase ||
       r.measure_begin > s.count.measures || r.measure_count > s.count.measures - r.measure_begin ||
       r.value_begin > s.count.values || r.value_count > s.count.values - r.value_begin) {return OwnerStatus::Invalid;}
    for(size_t i = 0; i < r.measure_count; ++i) {
        if(!s.measures) {return OwnerStatus::Invalid;}
        const auto &m = s.measures[r.measure_begin + i];
        // Actual native argument is authenticated by accepted storage. Do not
        // reconstruct cooling overrides/accumulated intervals from final ticks.
        if(!m.owner.incarnation || !m.owner.serial || m.invocation != r.invocation || !m.convention || !m.context ||
           !(m.application == r.application) || !(m.duration >= 0) || m.duration > 1.7976931348623157e308 ||
           (m.requires_assigned_clock && m.assigned_clock == size_t(-1)) ||
           (m.assigned_clock != size_t(-1) && m.assigned_clock >= s.count.clocks)) {return OwnerStatus::Invalid;}
        bool owner_seen = ml_state::device_token_equal(m.owner, r.producer.token);
        for(size_t j = 0; j < r.affected_count && !owner_seen; ++j) {
            owner_seen = ml_state::device_token_equal(m.owner, s.affected[r.affected_begin + j].token);
        }
        if(!owner_seen || !m.argument_schema || (m.argument_schema == 1 && m.argument_bytes)) {return OwnerStatus::Invalid;}
        if(m.argument_schema != 1 && (!m.argument_bytes || !s.argument_bytes ||
           m.argument_begin > s.argument_byte_count || m.argument_bytes > s.argument_byte_count - m.argument_begin)) {
            return OwnerStatus::Invalid;
        }
        if(m.assigned_clock != size_t(-1)) {
            if(!s.clocks) {return OwnerStatus::Invalid;}
            const auto &clock = s.clocks[m.assigned_clock];
            if(!clock.schema || !clock.bytes || !s.clock_bytes || !ml_state::device_token_equal(clock.owner, m.owner) ||
               clock.begin > s.clock_byte_count || clock.bytes > s.clock_byte_count - clock.begin) {return OwnerStatus::Invalid;}
        }
    }
    for(size_t i = 0; i < r.value_count; ++i) {
        if(!s.values) {return OwnerStatus::Invalid;}
        const double x = s.values[r.value_begin + i];
        if(!(x <= 1.7976931348623157e308 && x >= -1.7976931348623157e308)) {return OwnerStatus::Invalid;}
    }
    return OwnerStatus::Ready;
}
GIZMO_ML_BOUNDARY_INLINE bool owner_record_prefix(const NativeReceiptControl &s, size_t i)
{
    if(!s.records || i >= s.count.records) {return false;}
    const auto &r = s.records[i];
    if(r.affected_begin > s.count.affected || r.affected_count > s.count.affected-r.affected_begin ||
       r.measure_begin > s.count.measures || r.measure_count > s.count.measures-r.measure_begin ||
       r.value_begin > s.count.values || r.value_count > s.count.values-r.value_begin ||
       r.child_begin > s.count.children || r.child_count > s.count.children-r.child_begin) {return false;}
    if(!i) {
        if(r.affected_begin || r.measure_begin || r.value_begin || r.child_begin) {return false;}
    } else {
        const auto &p = s.records[i-1];
        if(p.affected_begin > s.count.affected || p.affected_count > s.count.affected-p.affected_begin ||
           p.measure_begin > s.count.measures || p.measure_count > s.count.measures-p.measure_begin ||
           p.value_begin > s.count.values || p.value_count > s.count.values-p.value_begin ||
           p.child_begin > s.count.children || p.child_count > s.count.children-p.child_begin ||
           r.affected_begin != p.affected_begin+p.affected_count || r.measure_begin != p.measure_begin+p.measure_count ||
           r.value_begin != p.value_begin+p.value_count || r.child_begin != p.child_begin+p.child_count) {return false;}
    }
    return i+1 != s.count.records || (r.affected_begin+r.affected_count == s.count.affected &&
        r.measure_begin+r.measure_count == s.count.measures && r.value_begin+r.value_count == s.count.values &&
        r.child_begin+r.child_count == s.count.children);
}
GIZMO_ML_BOUNDARY_INLINE bool owner_clock_prefix(const NativeReceiptControl &s, size_t i)
{
    if(!s.clocks || i >= s.count.clocks || !s.clock_bytes) {return false;}
    const auto &c = s.clocks[i];
    if(!c.schema || !c.owner.incarnation || !c.owner.serial || !c.bytes || c.begin > s.clock_byte_count ||
       c.bytes > s.clock_byte_count-c.begin) {return false;}
    if(!i) {if(c.begin) {return false;}}
    else {
        const auto &p = s.clocks[i-1];
        if(p.begin > s.clock_byte_count || p.bytes > s.clock_byte_count-p.begin || c.begin != p.begin+p.bytes) {return false;}
    }
    return i+1 != s.count.clocks || c.begin+c.bytes == s.clock_byte_count;
}
GIZMO_ML_BOUNDARY_INLINE bool owner_argument_prefix(const NativeReceiptControl &s, size_t i)
{
    if(!s.measures || i >= s.count.measures) {return false;}
    const auto &m = s.measures[i];
    if(m.argument_begin > s.argument_byte_count || m.argument_bytes > s.argument_byte_count-m.argument_begin) {return false;}
    if(!i) {if(m.argument_begin) {return false;}}
    else {
        const auto &p = s.measures[i-1];
        if(p.argument_begin > s.argument_byte_count || p.argument_bytes > s.argument_byte_count-p.argument_begin ||
           m.argument_begin != p.argument_begin+p.argument_bytes) {return false;}
    }
    return i+1 != s.count.measures || m.argument_begin+m.argument_bytes == s.argument_byte_count;
}
GIZMO_ML_BOUNDARY_INLINE bool owner_segment_tail(const NativeReceiptControl &s)
{
    if((!s.count.clocks && s.clock_byte_count) || (!s.count.measures && s.argument_byte_count)) {return false;}
    if(!s.count.records) {
        return !s.count.affected && !s.count.measures && !s.count.values && !s.count.children &&
               !s.count.clocks && !s.clock_byte_count && !s.argument_byte_count;
    }
    return owner_record_prefix(s, s.count.records-1);
}
GIZMO_ML_BOUNDARY_INLINE OwnerStatus validate_owner_segment(ml_state::DeviceNativeView local,
    NativeReceiptView source, const Window &window)
{
    if(!ml_state::device_native_current(local) || !native_receipt_current(source)) {return OwnerStatus::AuthorityChanged;}
    const auto &s = source.expected;
    if((s.count.records && !s.records) || (s.count.clocks && !s.clocks)) {return OwnerStatus::Invalid;}
    if(!owner_segment_tail(s)) {return OwnerStatus::Incomplete;}
    for(size_t i = 0; i < s.count.records; ++i) {
        const auto status = validate_owner_receipt(local, source, i, window);
        if(status != OwnerStatus::Ready) {return status;}
        if(!owner_record_prefix(s, i)) {return OwnerStatus::Incomplete;}
    }
    for(size_t i = 0; i < s.count.clocks; ++i) {
        if(!owner_clock_prefix(s, i)) {return OwnerStatus::Incomplete;}
    }
    for(size_t i = 0; i < s.count.measures; ++i) {
        if(!owner_argument_prefix(s, i)) {return OwnerStatus::Incomplete;}
    }
    return OwnerStatus::Ready;
}
GIZMO_ML_BOUNDARY_INLINE bool owner_contribution_equal(const OwnerReceipt &a, const OwnerReceipt &b)
{
    return ml_state::device_token_equal(a.producer.token, b.producer.token) && a.invocation == b.invocation &&
        a.contribution == b.contribution && a.mechanism == b.mechanism && a.native_phase == b.native_phase;
}
GIZMO_ML_BOUNDARY_INLINE bool owner_bytes_equal(const void *a, const void *b, size_t count)
{
    const auto *x = static_cast<const unsigned char *>(a), *y = static_cast<const unsigned char *>(b);
    for(size_t i = 0; i < count; ++i) {if(x[i] != y[i]) {return false;}}
    return true;
}
GIZMO_ML_BOUNDARY_INLINE bool owner_receipt_equal(const OwnerReceipt &a, const NativeReceiptControl &sa,
                                                 const OwnerReceipt &b, const NativeReceiptControl &sb)
{
    if(!owner_contribution_equal(a, b) || !(a.application == b.application) || a.affected_count != b.affected_count ||
       a.measure_count != b.measure_count || a.value_count != b.value_count || a.child_count != b.child_count) {return false;}
    for(size_t i = 0; i < a.affected_count; ++i) {
        if(!ml_state::device_token_equal(sa.affected[a.affected_begin+i].token, sb.affected[b.affected_begin+i].token)) {return false;}
    }
    for(size_t i = 0; i < a.measure_count; ++i) {
        const auto &x = sa.measures[a.measure_begin+i], &y = sb.measures[b.measure_begin+i];
        if(!ml_state::device_token_equal(x.owner, y.owner) || x.invocation != y.invocation || x.convention != y.convention ||
           x.context != y.context || !(x.application == y.application) || !owner_bytes_equal(&x.duration, &y.duration, sizeof(double)) ||
           x.argument_schema != y.argument_schema || x.argument_bytes != y.argument_bytes ||
           x.requires_assigned_clock != y.requires_assigned_clock ||
           (x.assigned_clock == size_t(-1)) != (y.assigned_clock == size_t(-1))) {return false;}
        if(x.argument_schema != 1 && !owner_bytes_equal(sa.argument_bytes+x.argument_begin,
                                                      sb.argument_bytes+y.argument_begin, x.argument_bytes)) {return false;}
        if(x.assigned_clock != size_t(-1)) {
            const auto &cx = sa.clocks[x.assigned_clock], &cy = sb.clocks[y.assigned_clock];
            if(cx.schema != cy.schema || cx.bytes != cy.bytes || !ml_state::device_token_equal(cx.owner, cy.owner) ||
               !owner_bytes_equal(sa.clock_bytes+cx.begin, sb.clock_bytes+cy.begin, cx.bytes)) {return false;}
        }
    }
    return !a.value_count || owner_bytes_equal(sa.values+a.value_begin, sb.values+b.value_begin, a.value_count*sizeof(double));
}
GIZMO_ML_BOUNDARY_INLINE uint64_t owner_receipt_hash(const OwnerReceipt &r)
{
    uint64_t h = ml_state::device_owner_hash(r.producer.token.incarnation);
    const uint64_t values[] = {r.producer.token.issuer, r.producer.token.serial, r.invocation,
                              r.contribution, r.mechanism, r.native_phase};
    for(size_t i = 0; i < 6; ++i) {h = ml_state::device_owner_hash(h ^ values[i]);}
    return h;
}
#undef GIZMO_ML_BOUNDARY_INLINE

struct OwnerReceiptIndex { size_t segment = 0, ordinal = 0; };
struct OwnerDeviceStatus {
    uint64_t generation = 0;
    uint32_t fault = 0, complete = 0;
    size_t records = 0, unique_records = 0;
};
struct OwnerDeviceStorage {
    OwnerReceiptIndex *order = nullptr;
    size_t *hash = nullptr;
    unsigned char *unique = nullptr;
    OwnerDeviceStatus *status = nullptr;
    size_t record_capacity = 0, hash_capacity = 0;
};
// Asynchronous authority/completeness/full-payload deduplication in native
// canonical segment/record order. Caller preallocates disjoint DEVICE buffers;
// clears only an active hash prefix proportional to records. No allocation,
// MPI, fence or native write. Status must complete through existing event and
// tiny-status handoff BEFORE existing Engine 2 readiness/landing interrupt BOR.
// Reinvoke with a fresh generation at landing, under the short native phase pin.
// Storage and execution instance stay exclusive/alive through event completion.
OwnerStatus prepare_owner_ledger_device(ml_state::DeviceExecutionRef, Window,
    ml_state::DeviceNativeView, NativeExchangeView, size_t records, OwnerDeviceStorage, uint64_t generation);
template<class Exec> OwnerStatus prepare_owner_ledger_device(const Exec &exec, Window window,
    ml_state::DeviceNativeView local, NativeExchangeView exchange, size_t records,
    OwnerDeviceStorage storage, uint64_t generation)
{ return prepare_owner_ledger_device(ml_state::device_execution_ref(exec), window, local, exchange, records, storage, generation); }
// Native HOST metadata publisher authenticates phase and device placement before
// returning DEVICE views. Native controls/payload remain pinned externally until
// preparation completes and every retained consumer has released its pin.
using DeviceOwnerRead = bool (*)(void *, ml_state::DeviceNativeView &, NativeExchangeView &) noexcept;
struct DeviceOwnerSource { DeviceOwnerRead read = nullptr; void *context = nullptr; };
class OwnerDeviceWorkspace {
public:
    OwnerDeviceWorkspace() = default;
    // Destruction/release/re-reserve are startup/idle/shutdown operations ONLY:
    // device/pinned allocator frees may synchronize even quiescent storage.
    // No wait for in-flight work. Destruction while inflight/pinned is misuse.
    // Engine2 abandon keeps this object AND external native phase/residency
    // leases alive through cancel/poll and every consumer pin's completion.
    ~OwnerDeviceWorkspace();
    OwnerDeviceWorkspace(const OwnerDeviceWorkspace &) = delete;
    OwnerDeviceWorkspace &operator=(const OwnerDeviceWorkspace &) = delete;
    // Explicit startup/idle resource preparation; never inside a live step.
    OwnerStatus reserve(ml_state::DeviceExecutionRef, DeviceOwnerSource, size_t capacity);
    template<class Exec> OwnerStatus reserve(const Exec &exec, DeviceOwnerSource source, size_t capacity)
    {return reserve(ml_state::device_execution_ref(exec), source, capacity);}
    OwnerStatus prepare(Window, size_t records); // retained execution instance, no allocation/fence
    OwnerStatus poll(OwnerDeviceStatus &);       // event query + preallocated tiny pinned status
    OwnerStatus retain(uint64_t generation);   // only ready generation, prevents overwrite/release
    // Caller must supply an event CREATED and RECORDED after the last consumer
    // read on its actual execution instance. This is a caller obligation:
    // the native event API cannot distinguish created-but-unrecorded events.
    // Pending/Invalid leaves the reader pin held; caller-event errors do not
    // poison healthy workspace storage. External native leases stay alive.
    OwnerStatus release_pin(const GizmoGpuEvent &native_reader_completed);
    OwnerDeviceStorage image(uint64_t generation) const; // DEVICE pointers only while pinned
    // Immediately discard eligibility of the image, without stopping queued
    // readers: Pending while owned work runs, Busy while consumer pins remain.
    // Continue poll until completion before releasing external native leases.
    OwnerStatus cancel();
    // EXPLICIT shutdown only, after foreground work has ended and BEFORE
    // Kokkos::finalize. May wait on the owned event; never waits for reader
    // pins. Normal Engine2 cancellation must use nonblocking cancel/poll.
    OwnerStatus shutdown_drain();
    // Release at startup/idle/shutdown, before Kokkos::finalize (frees may
    // synchronize). Busy while inflight/pinned; genuine own
    // queue errors return IntegrityFault and quarantine allocations until exit.
    // Growing reserve holds old+new storage concurrently during reservation.
    OwnerStatus release();
private:
    void *impl_ = nullptr;
    uint64_t generation_ = 0; // survives release/reserve; never recycle a public generation
};
struct OwnerLedgerStorage {
    OwnerReceiptIndex *order = nullptr;
    size_t capacity = 0;
};
/* No allocations or native writes. Source arrays, control objects, bindings and
 * native short phase pins outlive begin/prepare/landing/commit/release. Native
 * transport publisher and Engine 2 landing-before-BOR wiring are NOT installed
 * by this library. Integrity/authority statuses never imply learned OOD. */
class OwnerLedger {
public:
    OwnerLedger() = default;
    OwnerLedger(const OwnerLedger &) = delete;
    OwnerLedger &operator=(const OwnerLedger &) = delete;
    OwnerStatus begin(Window, HostOwnerAuthority, OwnerLedgerStorage);
    using Validate = bool (*)(const OwnerReceipt &, const NativeReceiptControl &, void *) noexcept;
    OwnerStatus prepare(Validate, void *);
    // Call freshly BEFORE the existing Engine 2 landing interrupt BOR. Empty
    // ranks still authenticate all incoming/outgoing zero/count dispositions.
    OwnerStatus validate_authority() const;
    size_t prepared_count() const;
    const OwnerReceipt *prepared_entry(size_t, const NativeReceiptControl *&) const;
    using Publish = void (*)(const OwnerLedger &, void *) noexcept;
    // Existing Engine 2 successful global decision required; this is NOT a vote.
    // A stale check here after the global yes is an integrity fault, not rollback.
    OwnerStatus commit(bool existing_global_decision, Publish, void *);
    OwnerStatus release();
private:
    enum class Phase : uint8_t { Closed, Open, Preparing, Prepared, Publishing, Failed };
    OwnerStatus check_authority(bool payload) const;
    Window window_{};
    OwnerAuthority authority_{};
    HostOwnerAuthority host_source_{};
    OwnerLedgerStorage storage_{};
    size_t count_ = 0;
    Phase phase_ = Phase::Closed;
};

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool self_test_all(MPI_Comm comm);
#endif

} // namespace ml_boundary

#endif /* ML_NEURAL_POTENTIAL */

#endif /* GIZMO_ML_BOUNDARY_LEDGER_H */
