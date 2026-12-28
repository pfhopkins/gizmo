#ifndef GIZMO_ML_BOUNDARY_LEDGER_H
#define GIZMO_ML_BOUNDARY_LEDGER_H

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <Kokkos_Macros.hpp>
#endif
#include "ml_deploy_engine.h"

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

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool self_test_all(MPI_Comm comm);
#endif

} // namespace ml_boundary

#endif /* ML_NEURAL_POTENTIAL */

#endif /* GIZMO_ML_BOUNDARY_LEDGER_H */
