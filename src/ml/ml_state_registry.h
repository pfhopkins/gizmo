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

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool self_test_all(MPI_Comm comm);
#endif

} // namespace ml_state

#endif /* ML_NEURAL_POTENTIAL */

#endif /* GIZMO_ML_STATE_REGISTRY_H */
