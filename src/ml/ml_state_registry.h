#ifndef GIZMO_ML_STATE_REGISTRY_H
#define GIZMO_ML_STATE_REGISTRY_H

#ifndef GIZMO_ML_STANDALONE_TEST
#include "../GIZMO_config.h"
#endif

#ifdef ML_NEURAL_POTENTIAL

#include <array>
#include <cstddef>
#include <cstdint>

struct particle_data;
struct gas_cell_data;
struct MlParticleKey;

namespace ml_state {

/* Standalone host primitives. The integrator adds the build and Engine 2
 * wiring, holds the topology fence, makes the collective prepare decision,
 * reconciles native scheduler state and invalidates affected caches. */

enum class Storage : uint8_t { Particle, Cell };
enum class Role : uint8_t { Primary, Rebuildable, Predicted, Pending, Identity, Clock };
enum class Scaling : uint8_t { Extensive, Intensive, Discrete };

struct Field {
    const char *name;
    const char *native_units;
    Storage storage;
    Role role;
    Scaling scaling;
    const char *time_center;
    size_t offset;
    /* Native C-array elements. Vectors and tensors each count as one element. */
    size_t element_bytes;
    size_t elements;
};

/* Each entry describes one native byte range for ML and conservation.
 * Capture saves full rows. Apply writes the transaction-owned subset below. */
const Field *fields(size_t &count);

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
};

struct ValidationWorkspace {
    size_t *entries = nullptr;
    size_t capacity = 0;
};

enum class CellRestore : uint8_t { Preserve, Physics };

struct RestoreFields {
    /* Catalogued particle fields owned by this transaction. Identity, TimeBin
     * and wakeup remain under native ownership. */
    const size_t *particle_indices = nullptr;
    size_t particle_count = 0;
    /* Physics restores the gas row while retaining live load-balancing
     * counters. For gas, the Mass selection and Physics mode must agree. */
    CellRestore cells = CellRestore::Preserve;
};

struct Snapshot {
    const void *particles = nullptr;
    const void *cells = nullptr;
    ByteCounts bytes{};
    size_t count = 0;
    size_t gas_count = 0;
    uint64_t layout = 0;
};

bool required_bytes(size_t num_members, size_t num_gas, ByteCounts &bytes);

/* Host-coherent access only. Buffer spans, workspace and live arrays must not
 * overlap. The caller owns storage and data coherence in both directions. */
bool capture(const OwnedArrays &arrays, const Members &members,
             const CaptureBuffers &buffers, const ValidationWorkspace &workspace,
             Snapshot &snapshot);
/* Hash one initialized field in a snapshot row. Cell row ordinals follow the
 * gas-only subsequence of the member list. Padding outside the field is ignored. */
bool hash_field(const Snapshot &snapshot, size_t field, size_t row, uint64_t &hash);

/* May be queried before or after apply while the captured image is alive.
 * The caller uses native wakeup bookkeeping and time-bin list operations. */
bool captured_wakeup(const Snapshot &snapshot, size_t member, int &wakeup);
bool captured_timebin(const Snapshot &snapshot, size_t member, int &timebin);

class PreparedRestore {
public:
    PreparedRestore() = default;
    PreparedRestore(const PreparedRestore &) = delete;
    PreparedRestore &operator=(const PreparedRestore &) = delete;

    /* One shot. Reconcile scheduler sidecars and cache coherence at the caller. */
    bool apply();

private:
    friend bool prepare_restore(const OwnedArrays &, const Members &, const Snapshot &,
                                const RestoreFields &, const ValidationWorkspace &, PreparedRestore &);
    void clear();

    static constexpr size_t max_fields = 128;
    OwnedArrays arrays_{};
    const int *rows_ = nullptr;
    Snapshot snapshot_{};
    std::array<uint8_t, max_fields> fields_{};
    size_t field_count_ = 0;
    bool restore_cells_ = false;
    bool ready_ = false;
};

/* Read-only preflight. Vote before applying. Until apply, keep arrays and image
 * storage alive, host-coherent and disjoint from the workspace and input
 * spans. Pin member rows, live identity/type and snapshot bytes. Selection and
 * keys are consumed during prepare; only the row span is retained. A failed
 * preflight invalidates the plan. Full gas capture expects the native mass
 * mirror to agree at any phase that may be restored in Physics mode. */
bool prepare_restore(const OwnedArrays &arrays, const Members &members,
                     const Snapshot &snapshot, const RestoreFields &fields,
                     const ValidationWorkspace &workspace, PreparedRestore &prepared);

} // namespace ml_state

#endif

#endif
