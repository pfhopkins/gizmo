#ifndef GIZMO_ML_BOUNDARY_LEDGER_H
#define GIZMO_ML_BOUNDARY_LEDGER_H

#include "ml_deploy_engine.h"

#ifdef ML_NEURAL_POTENTIAL

#include <cstddef>
#include <cstdint>

namespace ml_boundary {

// The caller names accepted integration boundaries in one ordered clock.
using Tick = uint64_t;

struct Interval {
    Tick begin = 0;
    Tick end = 0;
};

struct Window {
    int region = -1;
    uint64_t transaction = 0;
    uint64_t topology = 0;
    uint64_t schema = 0;
    Interval ticks{};
};

struct Channel {
    // The adapter defines the native extensive quantity, component and units
    // associated with this stable slot identifier.
    uint64_t id = 0;
    // Zero excludes a slot from the combined energy closure.
    double energy_weight = 0;
};

struct Contribution {
    MlParticleKey producer{};
    // Stable within the transaction, including the substep and native contribution slot.
    uint64_t sequence = 0;
};

enum class Kind : uint8_t { Face, InteriorSource, ExteriorSource, Membership };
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

// A point event at the prefix end belongs to the next interval.
Prefix classify_prefix(Interval ticks, Tick end);

// A retagged merge requires the adapter's verified pre-mutation survivor key.
bool valid_lineage(Topology change, const MlParticleKey *before, size_t before_count,
                   const MlParticleKey *after, size_t after_count,
                   const MlParticleKey *retagged_progenitor = nullptr);

// Exchange totals use the interior owner. A source has only one owner.
bool counts_for_audit(const Entry &entry);
bool owns_endpoint(const Entry &entry, Side side);
double signed_delta(const Entry &entry, Side side, double value);

class Ledger {
public:
    Ledger() = default;
    Ledger(const Ledger &) = delete;
    Ledger &operator=(const Ledger &) = delete;

    // Reuse one instance per region with strictly increasing transaction IDs.
    // The caller agrees on the schema across ranks and routes each entry once
    // per recipient rank. The ledger controls the disjoint host-coherent storage
    // spans until close. Channel descriptors are consumed during begin.
    bool begin(Window window, const Channel *channels, size_t width, Storage storage);
    // Exchange and membership vectors are signed positive towards the interior.
    // A source vector is signed positive for a gain on its named side.
    bool append(Window window, const Entry &entry, const double *values, size_t count);
    // Fence producers and finish routing before prepare. The callback validates
    // local recipients and can build the caller's private application plan.
    // Membership entries describe a separately authorized native transition.
    using ValidateLocal = bool (*)(const Entry &, const double *, size_t, void *) noexcept;
    bool prepare(Window window, ValidateLocal validate, void *context);
    // Inspection is available after prepare for the caller's routing and vote.
    size_t prepared_count() const;
    const Entry *prepared_entry(size_t ordinal, const double *&values) const;

    // The caller completes the global decision and pins recipient ownership
    // before commit. Publication consumes the prevalidated plan without failure.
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

// Audit a phase-matched inventory independently of the ledger's planned sums.
// Each span uses the same layout and contains count elements.
bool inventory_residual(const double *before, const double *after,
                        const double *accepted, double *residual, size_t count);
bool energy_closure(const Channel *channels, const double *residual, size_t count, double &energy);

} // namespace ml_boundary

#endif

#endif
