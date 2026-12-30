#include <Kokkos_Core.hpp>
#include "../declarations/gpu_dispatch_templates.h"
#include "ml_boundary_ledger.h"

#ifdef ML_NEURAL_POTENTIAL

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <vector>

// Same reviewed hard-stop API declared in core/proto.h; avoid importing native
// allvars/layout headers into this standalone GPU-portable library TU.
[[noreturn]] void gizmo_fatal_hard_exit_reviewed(int, const char *, const char *, int, const char *);

namespace ml_boundary {
namespace {

bool same_window(Window a, Window b)
{
    return a.region == b.region && a.transaction == b.transaction &&
           a.topology == b.topology && a.schema == b.schema && a.ticks == b.ticks;
}

bool same_phase(TopologyPhase left, TopologyPhase right)
{
    return left.layout_epoch == right.layout_epoch && left.mutation_phase == right.mutation_phase;
}

PreflightDecision check_live_owners(const MlParticleKey *keys, const OpeningRow *rows, size_t count,
                                    ReadOwnerFn read_owner, void *context)
{
    for(size_t index = 0; index < count; ++index) {
        const OpeningRow &opening = rows[index];
        if(opening.row < 0 || opening.type < 0) {return PreflightDecision::Invalid;}
        LiveOwner owner;
        if(!read_owner(opening.row, owner, context) || !owner.alive ||
           owner.key != keys[index] || owner.type != opening.type) {
            return PreflightDecision::Retry;
        }
    }
    return PreflightDecision::Ready;
}

bool collect_fences(const MlParticleKey *keys, size_t count, FindFenceFn find_fence,
                    void *context, uint32_t &regions)
{
    static_assert(ML_DEPLOY_MAX_REGIONS <= std::numeric_limits<uint32_t>::digits);
    for(size_t index = 0; index < count; ++index) {
        const int region = find_fence(keys[index], context);
        if(region == -1) {continue;}
        if(region < 0 || region >= ML_DEPLOY_MAX_REGIONS) {return false;}
        regions |= uint32_t{1} << region;
    }
    return true;
}

bool valid_channels(const Channel *channels, size_t width)
{
    if(!channels || width == 0) {return false;}
    for(size_t i = 0; i < width; ++i) {
        if(channels[i].id == 0 || !std::isfinite(channels[i].energy_weight) ||
           channels[i].energy_weight < 0.0) {return false;}
        for(size_t j = 0; j < i; ++j) {
            if(channels[i].id == channels[j].id) {return false;}
        }
    }
    return true;
}

bool unique_keys(const MlParticleKey *keys, size_t count)
{
    for(size_t i = 0; i < count; ++i) {
        for(size_t j = 0; j < i; ++j) {
            if(keys[i] == keys[j]) {return false;}
        }
    }
    return true;
}

bool fits_double(long double value)
{
    return std::isfinite(value) && std::abs(value) <= std::numeric_limits<double>::max();
}

} // namespace

bool valid_lineage(Topology change, const MlParticleKey *before, size_t before_count,
                   const MlParticleKey *after, size_t after_count,
                   const MlParticleKey *retagged_progenitor)
{
    if(!before || !after ||
       before_count > ML_BOUNDARY_MAX_LINEAGE_KEYS || after_count > ML_BOUNDARY_MAX_LINEAGE_KEYS ||
       (retagged_progenitor != nullptr) != (change == Topology::RetaggedMerge)) {
        return false;
    }
    switch(change) {
    case Topology::Split:
        return before_count == 1 && after_count >= 2 && unique_keys(after, after_count) &&
               std::find(after, after + after_count, before[0]) == after + after_count;
    case Topology::Merge:
    case Topology::RetaggedMerge: {
        if(before_count < 2 || after_count != 1 || !unique_keys(before, before_count)) {return false;}
        const auto *end = before + before_count;
        const bool preserves_key = std::find(before, end, after[0]) != end;
        if(change == Topology::Merge) {return preserves_key;}
        return !preserves_key && std::find(before, end, *retagged_progenitor) != end &&
               retagged_progenitor->id != after[0].id &&
               retagged_progenitor->id_child == after[0].id_child &&
               retagged_progenitor->id_gen == after[0].id_gen;
    }
    case Topology::SideCrossing:
        return before_count == 1 && after_count == 1 && before[0] == after[0];
    }
    return false;
}

bool Ledger::begin(Window window, const Channel *channels, size_t width, Storage storage)
{
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    if(phase_ != Phase::Closed || window.region < 0 || window.schema == 0 ||
       !(window.ticks.opening() < window.ticks.closing()) || window.transaction <= window_.transaction ||
       (window_.region >= 0 && window_.region != window.region) ||
       width == 0 || width > limit / sizeof(double) ||
       storage.record_capacity > limit / sizeof(Entry) ||
       storage.value_capacity > limit / sizeof(double) ||
       storage.order_capacity > limit / sizeof(size_t) ||
       storage.record_capacity > storage.value_capacity / width ||
       storage.record_capacity > storage.order_capacity ||
       (storage.record_capacity && (!storage.records || !storage.values || !storage.order)) ||
       !valid_channels(channels, width)) {
        return false;
    }
    window_ = window;
    storage_ = storage;
    width_ = width;
    phase_ = Phase::Open;
    return true;
}

bool Ledger::append(Window window, const Entry &entry, const double *values, size_t count)
{
    if(phase_ != Phase::Open || !same_window(window_, window)) {return false;}
    if(count_ == storage_.record_capacity || !valid_entry(window, entry) ||
       !values || count != width_ ||
       !std::all_of(values, values + count, [](double value) {return std::isfinite(value);})) {
        phase_ = Phase::Failed;
        return false;
    }
    storage_.records[count_] = entry;
    auto *destination = storage_.values + count_ * width_;
    for(size_t i = 0; i < width_; ++i) {destination[i] = (values[i] == 0.0) ? 0.0 : values[i];}
    storage_.order[count_] = count_;
    ++count_;
    return true;
}

bool Ledger::prepare(Window window, ValidateLocal validate, void *context)
{
    if(phase_ != Phase::Open || !same_window(window_, window)) {return false;}
    if(count_ == 0) {
        phase_ = Phase::Prepared;
        return true;
    }
    if(!validate) {
        phase_ = Phase::Failed;
        return false;
    }

    phase_ = Phase::Preparing;
    auto *order = storage_.order;
    const auto *records = storage_.records;
    const auto *values = storage_.values;
    std::sort(order, order + count_, [records](size_t a, size_t b) {
        return contribution_less(records[a].id, records[b].id);
    });

    size_t unique = 0;
    for(size_t i = 0; i < count_; ++i) {
        const size_t slot = order[i];
        const size_t previous = unique ? order[unique - 1] : slot;
        const Entry &entry = records[slot];
        if(unique && same_contribution(entry.id, records[previous].id)) {
            const auto *current_values = values + slot * width_;
            if(!same_receipt(entry, records[previous]) ||
               !std::equal(current_values, current_values + width_, values + previous * width_)) {
                phase_ = Phase::Failed;
                return false;
            }
        } else {order[unique++] = slot;}
    }
    for(size_t i = 0; i < unique; ++i) {
        const size_t slot = order[i];
        if(!validate(records[slot], values + slot * width_, width_, context)) {
            phase_ = Phase::Failed;
            return false;
        }
    }
    count_ = unique;
    phase_ = Phase::Prepared;
    return true;
}

size_t Ledger::prepared_count() const
{
    return (phase_ == Phase::Prepared || phase_ == Phase::Publishing) ? count_ : 0;
}

const Entry *Ledger::prepared_entry(size_t ordinal, const double *&values) const
{
    values = nullptr;
    if(ordinal >= prepared_count()) {return nullptr;}
    const size_t slot = storage_.order[ordinal];
    values = storage_.values + slot * width_;
    return storage_.records + slot;
}

bool Ledger::commit(Window window, Publish publish, void *context)
{
    if(phase_ != Phase::Prepared || !same_window(window_, window) || (count_ && !publish)) {
        return false;
    }
    phase_ = Phase::Publishing;
    if(publish) {publish(*this, context);}
    close();
    return true;
}

bool Ledger::rollback(Window window)
{
    if(phase_ == Phase::Closed || phase_ == Phase::Preparing || phase_ == Phase::Publishing ||
       !same_window(window_, window)) {
        return false;
    }
    close();
    return true;
}

void Ledger::close()
{
    storage_ = {};
    width_ = 0;
    count_ = 0;
    phase_ = Phase::Closed;
}

bool inventory_residual(const double *before, const double *after,
                        const double *accepted, double *residual, size_t count)
{
    if(count && (!before || !after || !accepted || !residual)) {return false;}
    for(size_t i = 0; i < count; ++i) {
        if(!fits_double(static_cast<long double>(after[i]) - before[i] - accepted[i])) {return false;}
    }
    for(size_t i = 0; i < count; ++i) {
        residual[i] = static_cast<double>(static_cast<long double>(after[i]) - before[i] - accepted[i]);
    }
    return true;
}

bool energy_closure(const Channel *channels, const double *residual, size_t count, double &energy)
{
    if(!valid_channels(channels, count) || !residual) {return false;}
    long double sum = 0.0L;
    for(size_t i = 0; i < count; ++i) {
        sum += static_cast<long double>(residual[i]) * channels[i].energy_weight;
    }
    if(!fits_double(sum)) {return false;}
    energy = static_cast<double>(sum);
    return true;
}

PreflightResult preflight_topology(const TopologyCandidate &candidate, TopologyPhase current_phase,
                                   ReadOwnerFn read_owner, FindFenceFn find_fence,
                                   CheckDestinationFn check_destination, void *context)
{
    if(!read_owner || !find_fence || !check_destination || !candidate.opening_rows ||
       !valid_lineage(candidate.change, candidate.before, candidate.before_count,
                      candidate.after, candidate.after_count, candidate.retagged_progenitor)) {
        return {PreflightDecision::Invalid, 0u};
    }

    uint32_t regions = 0u;
    if(!collect_fences(candidate.before, candidate.before_count, find_fence, context, regions) ||
       !collect_fences(candidate.after, candidate.after_count, find_fence, context, regions)) {
        return {PreflightDecision::Invalid, 0u};
    }
    if(regions) {return {PreflightDecision::Interrupt, regions};}

    if(!same_phase(candidate.phase, current_phase)) {return {PreflightDecision::Retry, 0u};}
    const PreflightDecision owners = check_live_owners(candidate.before, candidate.opening_rows,
                                                        candidate.before_count, read_owner, context);
    if(owners != PreflightDecision::Ready) {return {owners, 0u};}
    for(size_t ordinal = 0; ordinal < candidate.after_count; ++ordinal) {
        if(!check_destination(candidate, ordinal, context)) {return {PreflightDecision::Retry, 0u};}
    }
    return {PreflightDecision::Ready, 0u};
}

PreflightResult preflight_existing_owners(TopologyPhase plan_phase, TopologyPhase current_phase,
                                          const MlParticleKey *keys, const OpeningRow *opening_rows,
                                          size_t count, ReadOwnerFn read_owner,
                                          FindFenceFn find_fence, void *context)
{
    if(count && (!keys || !opening_rows || !read_owner || !find_fence)) {
        return {PreflightDecision::Invalid, 0u};
    }
    if(!same_phase(plan_phase, current_phase)) {return {PreflightDecision::Retry, 0u};}
    const PreflightDecision owners = check_live_owners(keys, opening_rows, count, read_owner, context);
    if(owners != PreflightDecision::Ready) {return {owners, 0u};}
    uint32_t regions = 0u;
    if(!collect_fences(keys, count, find_fence, context, regions)) {
        return {PreflightDecision::Invalid, 0u};
    }
    return {regions ? PreflightDecision::Interrupt : PreflightDecision::Ready, regions};
}

bool within_interface_step_ratio(double first, double second)
{
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == sizeof(uint64_t));
    constexpr uint64_t hidden_bit = uint64_t{1} << 52;
    constexpr uint64_t infinity = uint64_t{0x7ff} << 52;
    uint64_t a = 0, b = 0;
    std::memcpy(&a, &first, sizeof(a));
    std::memcpy(&b, &second, sizeof(b));

    if(a == 0 || b == 0 || a >= infinity || b >= infinity) {return false;}
    const uint64_t smaller = std::min(a, b), larger = std::max(a, b);
    const uint64_t lo_exp = smaller >> 52, hi_exp = larger >> 52;
    const uint64_t lo_scale = std::max(lo_exp, uint64_t{1});
    const uint64_t hi_scale = std::max(hi_exp, uint64_t{1});
    const uint64_t shift = hi_scale - lo_scale;
    if(shift > 2) {return false;}
    const uint64_t lo_mantissa = (smaller & (hidden_bit - 1)) | (lo_exp ? hidden_bit : 0);
    const uint64_t hi_mantissa = (larger & (hidden_bit - 1)) | (hi_exp ? hidden_bit : 0);
    return (hi_mantissa << shift) <= (lo_mantissa << 2);
}

namespace {
bool owner_contribution_less(const OwnerReceipt &a, const OwnerReceipt &b)
{
    const auto x = a.producer.token, y = b.producer.token;
    if(x.incarnation != y.incarnation) {return x.incarnation < y.incarnation;}
    if(x.issuer != y.issuer) {return x.issuer < y.issuer;}
    if(x.serial != y.serial) {return x.serial < y.serial;}
    if(a.invocation != b.invocation) {return a.invocation < b.invocation;}
    if(a.contribution != b.contribution) {return a.contribution < b.contribution;}
    if(a.native_phase != b.native_phase) {return a.native_phase < b.native_phase;}
    return a.mechanism < b.mechanism;
}

}

OwnerStatus OwnerLedger::check_authority(bool payload) const
{
    ml_state::DeviceNativeView live{};
    NativeExchangeView exchange_view{};
    if(!host_source_.read || !host_source_.read(host_source_.context, live, exchange_view) ||
       live.control != authority_.local.control || exchange_view.control != authority_.exchange.control) {
        return OwnerStatus::AuthorityChanged;
    }
    // Control before all payload access, INCLUDING empty transactions. This
    // HOST path uses legacy Table Binding; direct native rows need a host adapter.
    if(!ml_state::device_native_current(authority_.local) ||
       !ml_state::same_native_identity_source(live.expected.identity_source, authority_.local.expected.identity_source) ||
       authority_.local.expected.identity_source.kind != ml_state::NativeIdentityKind::Hash ||
       !authority_.binding ||
       authority_.binding->stamp() != authority_.binding_stamp || !authority_.binding->valid()) {
        return OwnerStatus::AuthorityChanged;
    }
    const auto &n = authority_.local.expected;
    if(!authority_.binding->matches_storage(n.particles, n.particle_stride, n.num_owned,
                                           n.cells, n.cell_stride, n.cell_slots) ||
       !native_exchange_current(authority_.exchange)) {return OwnerStatus::AuthorityChanged;}
    const auto &exchange = authority_.exchange.expected;
    OwnerStatus malformed = (exchange.topology != window_.topology || exchange.schema != window_.schema)
        ? OwnerStatus::Invalid : OwnerStatus::Ready;
    if(payload && malformed != OwnerStatus::Ready) {
        const auto claims = check_authority(false);
        return claims == OwnerStatus::AuthorityChanged ? claims : malformed;
    }
    for(size_t segment = 0; segment < authority_.exchange.segment_count; ++segment) {
        const auto source = authority_.exchange.segments[segment];
        if(payload) {
            const auto segment_status = validate_owner_segment(authority_.local, source, window_);
            if(segment_status != OwnerStatus::Ready) {
                if(segment_status == OwnerStatus::AuthorityChanged) {return segment_status;}
                // One failure-only pass, never a successful-path extra scan.
                // The false path accumulates malformed receipts and cannot
                // recurse, so later safely reachable claims still dominate.
                const auto claims = check_authority(false);
                return claims == OwnerStatus::AuthorityChanged ? claims : segment_status;
            }
        }
        const auto &s = source.expected;
        for(size_t r = 0; r < s.count.records; ++r) {
            if(!payload) {
                const auto claims = validate_owner_claims(authority_.local, source, r);
                if(claims == OwnerStatus::AuthorityChanged) {return claims;}
                if(claims != OwnerStatus::Ready) {malformed = claims;}
            }
            const auto &entry = s.records[r];
            auto bound = [&](const OwnerEndpoint &owner) {
                if(!owner.local) {return true;} // accepted native transport, not local ghost authority
                return owner.binding_member < authority_.binding->count() &&
                    authority_.binding->row(owner.binding_member) == owner.row &&
                    authority_.binding->token(owner.binding_member) == owner.token;
            };
            if(owner_endpoint_wellformed(entry.producer) && !bound(entry.producer)) {return OwnerStatus::AuthorityChanged;}
            if(entry.affected_begin > s.count.affected || entry.affected_count > s.count.affected-entry.affected_begin ||
               (entry.affected_count && !s.affected)) {malformed = OwnerStatus::Invalid; continue;}
            for(size_t i = 0; i < entry.affected_count; ++i) {
                const auto &owner = s.affected[entry.affected_begin + i];
                if(owner_endpoint_wellformed(owner) && !bound(owner)) {return OwnerStatus::AuthorityChanged;}
            }
        }
    }
    return malformed;
}

OwnerStatus OwnerLedger::begin(Window window, HostOwnerAuthority host, OwnerLedgerStorage storage)
{
    if(phase_ != Phase::Closed) {return OwnerStatus::Busy;}
    if(window.region < 0 || !window.schema || window.transaction <= window_.transaction ||
       !(window.ticks.opening() < window.ticks.closing()) ||
       (window_.region >= 0 && window.region != window_.region) ||
       storage.capacity > size_t(-1) / sizeof(OwnerReceiptIndex) || (storage.capacity && !storage.order)) {
        return OwnerStatus::Invalid;
    }
    // Preserve transaction high-water only after a valid authenticated begin.
    OwnerAuthority authority{};
    if(!host.read || !host.read(host.context, authority.local, authority.exchange)) {return OwnerStatus::AuthorityChanged;}
    authority.binding = host.binding; authority.binding_stamp = host.binding_stamp;
    const Window previous = window_;
    host_source_ = host;
    window_ = window; authority_ = authority; storage_ = storage; count_ = 0;
    const auto auth = check_authority(true);
    if(auth != OwnerStatus::Ready) {window_ = previous; authority_ = {}; storage_ = {}; return auth;}
    for(size_t segment = 0; segment < authority_.exchange.segment_count; ++segment) {
        const size_t records = authority_.exchange.segments[segment].expected.count.records;
        if(records > storage_.capacity - count_) {
            window_ = previous; authority_ = {}; storage_ = {}; count_ = 0;
            return OwnerStatus::NeedsPreparation;
        }
        for(size_t ordinal = 0; ordinal < records; ++ordinal) {storage_.order[count_++] = {segment, ordinal};}
    }
    phase_ = Phase::Open;
    return OwnerStatus::Ready;
}

OwnerStatus OwnerLedger::prepare(Validate validate, void *context)
{
    if(phase_ != Phase::Open) {return OwnerStatus::Invalid;}
    const auto auth = check_authority(true);
    if(auth != OwnerStatus::Ready) {phase_ = Phase::Failed; return auth;}
    if(count_ && !validate) {phase_ = Phase::Failed; return OwnerStatus::Invalid;}
    phase_ = Phase::Preparing;
    auto source = [&](OwnerReceiptIndex i) -> const NativeReceiptControl & {
        return authority_.exchange.segments[i.segment].expected;
    };
    if(count_) {
        std::sort(storage_.order, storage_.order + count_, [&](OwnerReceiptIndex a, OwnerReceiptIndex b) {
            const auto &x = source(a).records[a.ordinal], &y = source(b).records[b.ordinal];
            if(owner_contribution_less(x, y)) {return true;}
            if(owner_contribution_less(y, x)) {return false;}
            return a.segment != b.segment ? a.segment < b.segment : a.ordinal < b.ordinal;
        });
    }
    size_t unique = 0;
    for(size_t i = 0; i < count_; ++i) {
        const auto index = storage_.order[i];
        const auto &s = source(index);
        const auto &entry = s.records[index.ordinal];
        if(unique) {
            const auto previous = storage_.order[unique - 1];
            const auto &p = source(previous);
            const auto &prior = p.records[previous.ordinal];
            if(!owner_contribution_less(entry, prior) && !owner_contribution_less(prior, entry)) {
                if(!owner_receipt_equal(entry, s, prior, p)) {
                    const auto current = check_authority(false);
                    phase_ = Phase::Failed;
                    return current == OwnerStatus::Ready ? OwnerStatus::ConflictingReceipt : current;
                }
                continue;
            }
        }
        storage_.order[unique++] = index;
    }
    count_ = unique;
    for(size_t i = 0; i < count_; ++i) {
        const auto index = storage_.order[i];
        const auto &s = source(index);
        if(!validate(s.records[index.ordinal], s, context)) {
            const auto current = check_authority(false);
            phase_ = Phase::Failed;
            return current == OwnerStatus::Ready ? OwnerStatus::PhysicsRejected : current;
        }
    }
    const auto after = check_authority(true);
    phase_ = after == OwnerStatus::Ready ? Phase::Prepared : Phase::Failed;
    return after;
}

OwnerStatus OwnerLedger::validate_authority() const
{
    if(phase_ != Phase::Prepared) {return OwnerStatus::Invalid;}
    return check_authority(true);
}
size_t OwnerLedger::prepared_count() const
{ return phase_ == Phase::Prepared || phase_ == Phase::Publishing ? count_ : 0; }
const OwnerReceipt *OwnerLedger::prepared_entry(size_t ordinal, const NativeReceiptControl *&source) const
{
    source = nullptr;
    // Prepared scope remains phase-pinned across iteration; explicit full
    // validate_authority() precedes the native vote/landing, not every row.
    if(ordinal >= prepared_count()) {return nullptr;}
    const auto index = storage_.order[ordinal];
    source = &authority_.exchange.segments[index.segment].expected;
    return source->records + index.ordinal;
}
OwnerStatus OwnerLedger::commit(bool existing_global_decision, Publish publish, void *context)
{
    if(phase_ != Phase::Prepared || !existing_global_decision || (count_ && !publish)) {return OwnerStatus::Invalid;}
    if(check_authority(true) != OwnerStatus::Ready) {phase_ = Phase::Failed; return OwnerStatus::IntegrityFault;}
    phase_ = Phase::Publishing;
    if(publish) {publish(*this, context);}
    phase_ = Phase::Closed; authority_ = {}; storage_ = {}; count_ = 0;
    return OwnerStatus::Ready;
}
OwnerStatus OwnerLedger::release()
{
    if(phase_ == Phase::Preparing || phase_ == Phase::Publishing) {return OwnerStatus::Busy;}
    phase_ = Phase::Closed; authority_ = {}; storage_ = {}; count_ = 0;
    return OwnerStatus::Ready;
}

OwnerStatus prepare_owner_ledger_device(ml_state::DeviceExecutionRef execution, Window window,
    ml_state::DeviceNativeView local, NativeExchangeView exchange, size_t records,
    OwnerDeviceStorage storage, uint64_t generation)
{
    using Exec = Kokkos::DefaultExecutionSpace;
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<size_t>>;
    if(!execution.instance || execution.type != &ml_state::device_execution_type<Exec> || !generation ||
       window.region < 0 || !window.transaction || !window.schema ||
       !(window.ticks.opening() < window.ticks.closing())) {return OwnerStatus::Invalid;}
    if(!storage.status || records > storage.record_capacity || records > size_t(-1)/2 ||
       (records && (!storage.order || !storage.unique)) || !storage.hash) {return OwnerStatus::NeedsPreparation;}
    size_t active_hash = 2;
    while(active_hash < 2 * records) {
        if(active_hash > size_t(-1)/2) {return OwnerStatus::NeedsPreparation;}
        active_hash *= 2;
    }
    if(active_hash > storage.hash_capacity || records > size_t(-1)/sizeof(OwnerReceiptIndex) ||
       active_hash > size_t(-1)/sizeof(size_t)) {return OwnerStatus::NeedsPreparation;}
    const auto &exec = *static_cast<const Exec *>(execution.instance);
    auto *status = storage.status;
    // Independent native controls and canonical directory BEFORE any payload.
    Kokkos::parallel_for("ml_boundary_control", Policy(exec, 0, 1), KOKKOS_LAMBDA(size_t) {
        status->generation = generation; status->records = records; status->unique_records = 0;
        status->complete = 0; status->fault = 0;
        if(!ml_state::device_native_current(local) || !native_exchange_control_current(exchange)) {
            status->fault = uint32_t(OwnerStatus::AuthorityChanged);
        } else if(exchange.expected.total_records != records || exchange.expected.topology != window.topology ||
                  exchange.expected.schema != window.schema) {status->fault = uint32_t(OwnerStatus::Incomplete);}
    });
    Kokkos::parallel_for("ml_boundary_hash_clear", Policy(exec, 0, active_hash), KOKKOS_LAMBDA(size_t i) {
        storage.hash[i] = 0;
    });
    Kokkos::parallel_for("ml_boundary_unique_clear", Policy(exec, 0, records), KOKKOS_LAMBDA(size_t i) {
        storage.unique[i] = 0;
    });
    // Segment metadata only: never serialize its complete receipt payload on
    // one GPU thread. Each record validates its own prefix and payload below.
    Kokkos::parallel_for("ml_boundary_segment_validate", Policy(exec, 0, exchange.segment_count), KOKKOS_LAMBDA(size_t i) {
        if(Kokkos::atomic_fetch_add(&status->fault, uint32_t(0))) {return;}
        if(!native_exchange_segment_current(exchange, i)) {
            Kokkos::atomic_compare_exchange(&status->fault, uint32_t(0), uint32_t(OwnerStatus::AuthorityChanged)); return;
        }
        const auto &s = exchange.segments[i].expected;
        const bool bad = !owner_segment_tail(s);
        if(bad) {Kokkos::atomic_compare_exchange(&status->fault, uint32_t(0), uint32_t(OwnerStatus::Incomplete));}
    });
    Kokkos::parallel_for("ml_boundary_record_index", Policy(exec, 0, records), KOKKOS_LAMBDA(size_t i) {
        // A prior payload fault must not hide another record's stale owner.
        // Reauthenticate directory storage before even reading its offsets.
        if(!ml_state::device_native_current(local) || !native_exchange_control_current(exchange)) {
            Kokkos::atomic_exchange(&status->fault, uint32_t(OwnerStatus::AuthorityChanged)); return;
        }
        size_t lo = 0, hi = exchange.segment_count;
        while(lo < hi) {
            const size_t mid = lo + (hi-lo)/2;
            if(exchange.segments[mid].expected.record_offset <= i) {lo = mid+1;} else {hi = mid;}
        }
        if(!lo) {Kokkos::atomic_compare_exchange(&status->fault, uint32_t(0), uint32_t(OwnerStatus::Incomplete)); return;}
        const size_t segment = lo-1;
        if(!native_exchange_segment_current(exchange, segment)) {
            Kokkos::atomic_exchange(&status->fault, uint32_t(OwnerStatus::AuthorityChanged)); return;
        }
        const auto &s = exchange.segments[segment].expected;
        const size_t ordinal = i-s.record_offset;
        if(ordinal >= s.count.records) {
            Kokkos::atomic_compare_exchange(&status->fault, uint32_t(0), uint32_t(OwnerStatus::Incomplete)); return;
        }
        const auto result = Kokkos::atomic_fetch_add(&status->fault, uint32_t(0))
            ? validate_owner_claims(local, exchange.segments[segment], ordinal)
            : validate_owner_receipt(local, exchange.segments[segment], ordinal, window);
        if(result != OwnerStatus::Ready) {
            if(result == OwnerStatus::AuthorityChanged) {Kokkos::atomic_exchange(&status->fault, uint32_t(result));}
            else {Kokkos::atomic_compare_exchange(&status->fault, uint32_t(0), uint32_t(result));}
            return;
        }
        if(Kokkos::atomic_fetch_add(&status->fault, uint32_t(0))) {return;}
        if(!owner_record_prefix(s, ordinal)) {Kokkos::atomic_compare_exchange(&status->fault, uint32_t(0), uint32_t(OwnerStatus::Incomplete)); return;}
        storage.order[i] = {segment, ordinal};
    });
    using TeamPolicy = Kokkos::TeamPolicy<Exec>;
    // Only the backend's league index is int; receipt/directory capacity is
    // size_t. Chunk that primitive rather than imposing a configuration cap.
    const size_t league_limit = size_t(std::numeric_limits<int>::max());
    for(size_t first = 0; first < exchange.segment_count;) {
        const size_t chunk = std::min(exchange.segment_count-first, league_limit);
        Kokkos::parallel_for("ml_boundary_argument_spans", TeamPolicy(exec, int(chunk), Kokkos::AUTO),
        KOKKOS_LAMBDA(const TeamPolicy::member_type &team) {
            if(Kokkos::atomic_fetch_add(&status->fault, uint32_t(0))) {return;}
            const auto &s = exchange.segments[first+size_t(team.league_rank())].expected;
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, s.count.clocks), [&](const size_t i) {
                const bool bad = !owner_clock_prefix(s, i);
                if(bad) {Kokkos::atomic_compare_exchange(&status->fault, uint32_t(0), uint32_t(OwnerStatus::Incomplete));}
            });
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, s.count.measures), [&](const size_t i) {
                const bool bad = !owner_argument_prefix(s, i);
                if(bad) {Kokkos::atomic_compare_exchange(&status->fault, uint32_t(0), uint32_t(OwnerStatus::Incomplete));}
            });
        });
        first += chunk;
    }
    Kokkos::parallel_for("ml_boundary_receipt_deduplicate", Policy(exec, 0, records), KOKKOS_LAMBDA(size_t i) {
        if(Kokkos::atomic_fetch_add(&status->fault, uint32_t(0))) {return;}
        const auto index = storage.order[i];
        const auto &s = exchange.segments[index.segment].expected;
        const auto &r = s.records[index.ordinal];
        size_t slot = owner_receipt_hash(r) & (active_hash-1);
        for(size_t visited = 0; visited < active_hash; ++visited) {
            const size_t prior = Kokkos::atomic_compare_exchange(storage.hash+slot, size_t(0), i+1);
            if(!prior) {return;}
            const auto previous = storage.order[prior-1];
            const auto &p = exchange.segments[previous.segment].expected;
            const auto &q = p.records[previous.ordinal];
            if(owner_contribution_equal(r, q)) {
                if(!owner_receipt_equal(r, s, q, p)) {
                    Kokkos::atomic_compare_exchange(&status->fault, uint32_t(0), uint32_t(OwnerStatus::ConflictingReceipt));
                }
                // Deterministic representative: earliest canonical native
                // segment/ordinal, independent of GPU thread arrival order.
                Kokkos::atomic_min(storage.hash+slot, i+1);
                return;
            }
            slot = (slot+1) & (active_hash-1);
        }
        Kokkos::atomic_compare_exchange(&status->fault, uint32_t(0), uint32_t(OwnerStatus::IntegrityFault));
    });
    Kokkos::parallel_for("ml_boundary_unique_mark", Policy(exec, 0, records), KOKKOS_LAMBDA(size_t i) {
        if(Kokkos::atomic_fetch_add(&status->fault, uint32_t(0))) {return;}
        const auto index = storage.order[i];
        const auto &r = exchange.segments[index.segment].expected.records[index.ordinal];
        size_t slot = owner_receipt_hash(r) & (active_hash-1);
        for(size_t visited = 0; visited < active_hash; ++visited) {
            const size_t prior = storage.hash[slot];
            if(!prior) {break;}
            const auto previous = storage.order[prior-1];
            const auto &q = exchange.segments[previous.segment].expected.records[previous.ordinal];
            if(owner_contribution_equal(r, q)) {
                if(prior == i+1) {storage.unique[i] = 1; Kokkos::atomic_increment(&status->unique_records);}
                return;
            }
            slot = (slot+1) & (active_hash-1);
        }
        Kokkos::atomic_compare_exchange(&status->fault, uint32_t(0), uint32_t(OwnerStatus::IntegrityFault));
    });
    Kokkos::parallel_for("ml_boundary_segment_recheck", Policy(exec, 0, exchange.segment_count), KOKKOS_LAMBDA(size_t i) {
        if(!native_exchange_segment_current(exchange, i)) {
            Kokkos::atomic_exchange(&status->fault, uint32_t(OwnerStatus::AuthorityChanged));
        }
    });
    Kokkos::parallel_for("ml_boundary_seal_validation", Policy(exec, 0, 1), KOKKOS_LAMBDA(size_t) {
        if(!ml_state::device_native_current(local) || !native_exchange_control_current(exchange)) {
            Kokkos::atomic_exchange(&status->fault, uint32_t(OwnerStatus::AuthorityChanged));
        }
        status->complete = 1;
    });
    return OwnerStatus::Pending;
}

namespace {
using OwnerExec = Kokkos::DefaultExecutionSpace;
using OwnerMemory = OwnerExec::memory_space;
template<class T> using OwnerBuffer = Kokkos::View<T *, OwnerMemory>;
#if defined(KOKKOS_ENABLE_CUDA)
using OwnerPinnedMemory = Kokkos::CudaHostPinnedSpace;
#elif defined(KOKKOS_ENABLE_HIP)
using OwnerPinnedMemory = Kokkos::HIPHostPinnedSpace;
#else
using OwnerPinnedMemory = Kokkos::HostSpace;
#endif
// Compare authenticated HOST metadata only. Never dereference a DEVICE control
// from the host, including when checking whether a source publication changed.
bool same_owner_publication(ml_state::DeviceNativeView a, ml_state::DeviceNativeView b)
{
    const auto &x = a.expected, &y = b.expected;
    return a.control == b.control && x.particles == y.particles && x.cells == y.cells &&
        x.particle_stride == y.particle_stride && x.cell_stride == y.cell_stride &&
        x.num_owned == y.num_owned && x.cell_slots == y.cell_slots && x.marker_base == y.marker_base &&
        x.marker_stride == y.marker_stride && x.owner_slots == y.owner_slots && x.owner_capacity == y.owner_capacity &&
        x.layout_epoch == y.layout_epoch && x.phase == y.phase && x.placement_epoch == y.placement_epoch &&
        x.owner_epoch == y.owner_epoch && x.layout_fingerprint == y.layout_fingerprint && x.schema == y.schema &&
        x.source_identity == y.source_identity && x.flags == y.flags &&
        x.particle_allocation == y.particle_allocation && x.cell_allocation == y.cell_allocation &&
        ml_state::same_native_identity_source(x.identity_source, y.identity_source) &&
        ml_state::same_row_binding(x.row_binding, y.row_binding);
}
bool same_exchange_publication(NativeExchangeView a, NativeExchangeView b)
{
    const auto &x = a.expected, &y = b.expected;
    return a.control == b.control && a.segments == b.segments && a.segment_count == b.segment_count &&
        x.scope == y.scope && x.exchange == y.exchange && x.topology == y.topology && x.phase == y.phase &&
        x.schema == y.schema && x.publication == y.publication && x.peers == y.peers && x.callbacks == y.callbacks &&
        x.expected_counts == y.expected_counts && x.expected_source_ranks == y.expected_source_ranks &&
        x.segments == y.segments && x.segment_count == y.segment_count && x.total_records == y.total_records &&
        x.complete == y.complete;
}
struct OwnerWorkspaceImpl {
    OwnerExec exec;
    DeviceOwnerSource source{};
    ml_state::DeviceNativeView native{};
    NativeExchangeView exchange{};
    uint64_t source_identity = 0;
    size_t capacity = 0, hash_capacity = 0, pins = 0;
    bool inflight = false, ready = false, poisoned = false, event_created = false, abandoned = false;
    OwnerDeviceStatus last{};
    OwnerBuffer<OwnerReceiptIndex> order;
    OwnerBuffer<size_t> hash;
    OwnerBuffer<unsigned char> unique;
    Kokkos::View<OwnerDeviceStatus, OwnerMemory> status;
    Kokkos::View<OwnerDeviceStatus, OwnerPinnedMemory> host_status;
    GizmoGpuEvent completion;
    explicit OwnerWorkspaceImpl(const OwnerExec &execution) : exec(execution) {}
    ~OwnerWorkspaceImpl() {if(event_created) {completion.destroy();}}
    OwnerDeviceStorage storage() const
    {return {order.data(), hash.data(), unique.data(), status.data(), capacity, hash_capacity};}
    bool read(ml_state::DeviceNativeView &n, NativeExchangeView &e) const
    {
        return source.read && source.read(source.context, n, e) && n.control && e.control &&
            n.expected.source_identity && n.expected.source_identity == source_identity &&
            (n.expected.flags & (ml_state::device_native_ready | ml_state::device_native_readable)) ==
                (ml_state::device_native_ready | ml_state::device_native_readable);
    }
    bool current() const
    {
        ml_state::DeviceNativeView n{}; NativeExchangeView e{};
        return read(n, e) && same_owner_publication(n, native) && same_exchange_publication(e, exchange);
    }
    OwnerStatus fail(OwnerStatus reason, uint64_t generation)
    {
        ready = false; last = {}; last.generation = generation;
        last.fault = uint32_t(reason); last.complete = 1;
        return reason;
    }
};
}

OwnerDeviceWorkspace::~OwnerDeviceWorkspace()
{
    // Ordinary destruction while a caller still owns a reader is API misuse.
    // A genuine failed GPU queue is different: deliberately quarantine its
    // retained execution/event/buffers rather than free possibly live storage.
    if(release() == OwnerStatus::Busy) {std::terminate();}
}
OwnerStatus OwnerDeviceWorkspace::reserve(ml_state::DeviceExecutionRef reference, DeviceOwnerSource source, size_t capacity)
{
    if(!reference.instance || reference.type != &ml_state::device_execution_type<OwnerExec> || !source.read) {
        return OwnerStatus::Invalid;
    }
    auto *previous = static_cast<OwnerWorkspaceImpl *>(impl_);
    if(previous && previous->poisoned) {return OwnerStatus::IntegrityFault;}
    if(previous && (previous->inflight || previous->pins)) {return OwnerStatus::Busy;}
    if(capacity > size_t(-1)/2 || capacity > size_t(-1)/sizeof(OwnerReceiptIndex)) {return OwnerStatus::NeedsPreparation;}
    size_t hash_capacity = 2;
    while(hash_capacity < 2 * capacity) {
        if(hash_capacity > size_t(-1)/2) {return OwnerStatus::NeedsPreparation;}
        hash_capacity *= 2;
    }
    if(hash_capacity > size_t(-1)/sizeof(size_t)) {return OwnerStatus::NeedsPreparation;}
    OwnerWorkspaceImpl *next = nullptr;
    try {
        next = new OwnerWorkspaceImpl(*static_cast<const OwnerExec *>(reference.instance));
        next->source = source; next->capacity = capacity; next->hash_capacity = hash_capacity;
        ml_state::DeviceNativeView native{}; NativeExchangeView exchange{};
        if(!source.read(source.context, native, exchange) || !native.control || !exchange.control ||
           !native.expected.source_identity) {delete next; return OwnerStatus::AuthorityChanged;}
        next->source_identity = native.expected.source_identity;
        if(!next->read(native, exchange)) {delete next; return OwnerStatus::AuthorityChanged;}
        // Explicit reservation is the only allocation path. These views need
        // no initial values: every active element is written by prepare.
        next->order = OwnerBuffer<OwnerReceiptIndex>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_boundary_order"), capacity);
        next->hash = OwnerBuffer<size_t>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_boundary_hash"), hash_capacity);
        next->unique = OwnerBuffer<unsigned char>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_boundary_unique"), capacity);
        next->status = decltype(next->status)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_boundary_status"));
        next->host_status = decltype(next->host_status)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "ml_boundary_host_status"));
        if(next->completion.create()) {delete next; return OwnerStatus::IntegrityFault;}
        next->event_created = true;
        next->fail(OwnerStatus::Invalid, generation_);
    } catch(...) {delete next; return OwnerStatus::NeedsPreparation;}
    // Warm the exact dispatch (including its TeamPolicy/TeamThreadRange
    // primitive) on this retained execution instance during explicit reserve.
    // The detached exchange has no control/payload: every reader returns at
    // its authority guard. One team still exercises backend team scratch setup.
    // This startup/idle reservation fence never occurs in prepare/poll.
    try {
        NativeExchangeView detached{}; detached.segment_count = 1;
        const Window warm_window{0, 1, 1, 1, {0, 1}};
        const auto warm = prepare_owner_ledger_device(next->exec, warm_window, {}, detached,
            0, next->storage(), 1);
        if(warm != OwnerStatus::Pending) {
            delete next; return warm;
        }
        next->exec.fence("ml_boundary_reserve_warm");
    } catch(...) {
        // Startup submission may also fail after queueing work; preserve all
        // resources exactly as for a failed foreground completion event.
        next->poisoned = true; next->inflight = true;
        next->fail(OwnerStatus::IntegrityFault, generation_);
        delete previous; impl_ = next; return OwnerStatus::IntegrityFault;
    }
    delete previous; impl_ = next;
    return OwnerStatus::Ready;
}
OwnerStatus OwnerDeviceWorkspace::prepare(Window window, size_t records)
{
    auto *workspace = static_cast<OwnerWorkspaceImpl *>(impl_);
    if(!workspace) {return OwnerStatus::NeedsPreparation;}
    if(workspace->poisoned) {return OwnerStatus::IntegrityFault;}
    if(workspace->inflight || workspace->pins) {return OwnerStatus::Busy;}
    if(generation_ == UINT64_MAX) {return workspace->fail(OwnerStatus::IntegrityFault, generation_);}
    ++generation_;
    workspace->abandoned = false;
    workspace->fail(OwnerStatus::Invalid, generation_); // failed attempts invalidate any earlier image
    ml_state::DeviceNativeView native{}; NativeExchangeView exchange{};
    if(!workspace->read(native, exchange)) {return workspace->fail(OwnerStatus::AuthorityChanged, generation_);}
    workspace->native = native; workspace->exchange = exchange;
    try {
        const auto result = prepare_owner_ledger_device(workspace->exec, window, native, exchange,
            records, workspace->storage(), generation_);
        if(result != OwnerStatus::Pending) {return workspace->fail(result, generation_);}
        workspace->inflight = true;
        Kokkos::deep_copy(workspace->exec, workspace->host_status, workspace->status);
        if(workspace->completion.record(workspace->exec)) {
            workspace->poisoned = true; return workspace->fail(OwnerStatus::IntegrityFault, generation_);
        }
    } catch(...) {
        // A queue exception may follow partially submitted work. Its storage
        // cannot be reclaimed or reused without trustworthy completion.
        workspace->inflight = true; workspace->poisoned = true;
        return workspace->fail(OwnerStatus::IntegrityFault, generation_);
    }
    return OwnerStatus::Pending;
}
OwnerStatus OwnerDeviceWorkspace::poll(OwnerDeviceStatus &status)
{
    status = {};
    auto *workspace = static_cast<OwnerWorkspaceImpl *>(impl_);
    if(!workspace) {return OwnerStatus::NeedsPreparation;}
    if(workspace->poisoned) {status = workspace->last; return OwnerStatus::IntegrityFault;}
    if(workspace->inflight) {
        const auto result = workspace->completion.query();
        if(result == GIZMO_GPU_EVENT_NOT_READY) {return OwnerStatus::Pending;}
        if(result != GIZMO_GPU_EVENT_COMPLETE) {
            workspace->poisoned = true; workspace->fail(OwnerStatus::IntegrityFault, generation_);
            status = workspace->last; return OwnerStatus::IntegrityFault;
        }
        workspace->inflight = false;
        workspace->last = workspace->host_status();
        if(!workspace->last.complete || workspace->last.generation != generation_) {
            workspace->fail(OwnerStatus::IntegrityFault, generation_);
        } else if(!workspace->current()) {workspace->fail(OwnerStatus::AuthorityChanged, generation_);}
        workspace->ready = !workspace->abandoned && workspace->last.complete && !workspace->last.fault;
    } else if(workspace->ready && !workspace->current()) {workspace->fail(OwnerStatus::AuthorityChanged, generation_);}
    status = workspace->last;
    return status.fault ? OwnerStatus(status.fault) : (workspace->ready ? OwnerStatus::Ready : OwnerStatus::Invalid);
}
OwnerStatus OwnerDeviceWorkspace::retain(uint64_t generation)
{
    auto *workspace = static_cast<OwnerWorkspaceImpl *>(impl_);
    if(!workspace) {return OwnerStatus::NeedsPreparation;}
    if(workspace->poisoned) {return OwnerStatus::IntegrityFault;}
    if(workspace->inflight) {return OwnerStatus::Busy;}
    if(!workspace->ready || generation != generation_ || generation != workspace->last.generation) {return OwnerStatus::Invalid;}
    if(!workspace->current()) {return workspace->fail(OwnerStatus::AuthorityChanged, generation_);}
    if(workspace->pins == size_t(-1)) {return OwnerStatus::Busy;}
    ++workspace->pins; return OwnerStatus::Ready;
}
OwnerStatus OwnerDeviceWorkspace::release_pin(const GizmoGpuEvent &completed)
{
    auto *workspace = static_cast<OwnerWorkspaceImpl *>(impl_);
    if(!workspace || !workspace->pins) {return OwnerStatus::Invalid;}
    if(workspace->poisoned) {return OwnerStatus::IntegrityFault;}
    const auto result = completed.query();
    if(result == GIZMO_GPU_EVENT_NOT_READY) {return OwnerStatus::Pending;}
    if(result != GIZMO_GPU_EVENT_COMPLETE) {
        // This is a caller-owned reader event, not evidence that the owned
        // workspace queue failed. Keep the pin until a valid recorded event.
        return OwnerStatus::Invalid;
    }
    --workspace->pins; return OwnerStatus::Ready;
}
OwnerDeviceStorage OwnerDeviceWorkspace::image(uint64_t generation) const
{
    const auto *workspace = static_cast<const OwnerWorkspaceImpl *>(impl_);
    if(!workspace || workspace->poisoned || workspace->inflight || !workspace->ready || !workspace->pins ||
       generation != generation_ || generation != workspace->last.generation || !workspace->current()) {return {};}
    return workspace->storage();
}
OwnerStatus OwnerDeviceWorkspace::cancel()
{
    auto *workspace = static_cast<OwnerWorkspaceImpl *>(impl_);
    if(!workspace) {return OwnerStatus::Ready;}
    if(workspace->poisoned) {return OwnerStatus::IntegrityFault;}
    workspace->abandoned = true; workspace->ready = false;
    if(workspace->inflight) {return OwnerStatus::Pending;}
    return workspace->pins ? OwnerStatus::Busy : OwnerStatus::Ready;
}
OwnerStatus OwnerDeviceWorkspace::shutdown_drain()
{
    auto *workspace = static_cast<OwnerWorkspaceImpl *>(impl_);
    if(!workspace) {return OwnerStatus::Ready;}
    if(workspace->poisoned) {return OwnerStatus::IntegrityFault;}
    if(workspace->pins) {return OwnerStatus::Busy;}
    if(!Kokkos::is_initialized() || Kokkos::is_finalized()) {return OwnerStatus::Invalid;}
    (void)cancel();
    OwnerStatus observed = OwnerStatus::Invalid;
    if(workspace->inflight) {
        // The only recurring API allowed to wait: caller has explicitly ended
        // foreground activity but still owns native source/phase leases.
        try {
            if(workspace->completion.synchronize()) {
                workspace->poisoned = true;
                return workspace->fail(OwnerStatus::IntegrityFault, generation_);
            }
        } catch(...) {
            workspace->poisoned = true;
            return workspace->fail(OwnerStatus::IntegrityFault, generation_);
        }
        OwnerDeviceStatus status{};
        observed = poll(status);
        if(observed == OwnerStatus::Pending) {
            workspace->poisoned = true;
            return workspace->fail(OwnerStatus::IntegrityFault, generation_);
        }
    } else if(workspace->last.fault) {observed = OwnerStatus(workspace->last.fault);}
    // A bad status/generation after a proven successful completion is an
    // integrity fault, but no queue is still using these buffers. Release
    // those quiescent resources and preserve the diagnostic status. Only
    // genuine queue/event failures set poisoned and quarantine allocations.
    if(workspace->poisoned) {return OwnerStatus::IntegrityFault;}
    const bool discarded_success = observed == OwnerStatus::Invalid && !workspace->last.fault;
    const auto freed = release();
    if(freed != OwnerStatus::Ready) {return freed;}
    // Cancellation's expected discarded-image Invalid is not a shutdown
    // failure; actual authority/payload faults remain observable to the caller.
    return discarded_success ? OwnerStatus::Ready : observed;
}
OwnerStatus OwnerDeviceWorkspace::release()
{
    auto *workspace = static_cast<OwnerWorkspaceImpl *>(impl_);
    if(!workspace) {return OwnerStatus::Ready;}
    if(workspace->poisoned) {return OwnerStatus::IntegrityFault;}
    if(Kokkos::is_finalized()) {
        // No View destruction/cudaFree after backend teardown. This is caller
        // lifetime misuse, not learned OOD or a recoverable device resource miss.
        gizmo_fatal_hard_exit_reviewed(90009007,
            "REVIEWED_HARD_MID_PROTOCOL: boundary workspace must release before Kokkos::finalize; no GPU storage freed",
            __FILE__, __LINE__, __func__);
    }
    if(workspace->inflight || workspace->pins) {return OwnerStatus::Busy;}
    delete workspace; impl_ = nullptr; return OwnerStatus::Ready;
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool self_test_all(MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int ok = 1;

    /* 1. Point-in-time Kind::Face, retry coalescing, conflicting retry veto, and c/c_reduced energy closure. */
    Channel ch[4] = {
        {1ULL, 0.0}, /* Mass */
        {2ULL, 0.0}, /* Species Z mass */
        {3ULL, 1.0}, /* Gas energy */
        {4ULL, 8.0}  /* Radiation energy with c / c_reduced = 8 */
    };
    Window win{0, 1ULL, 1ULL, 0xABCDULL, {10ULL, 20ULL}};
    Entry recs[8]{};
    double vals[32]{};
    size_t ord[8]{};
    Storage st{recs, 8, vals, 32, ord, 8};

    Ledger led;
    if(!led.begin(win, ch, 4, st)) {ok = 0;}
    Entry e_pt{};
    e_pt.id = {{100ULL, 0ULL, 0ULL}, 1ULL};
    e_pt.ticks = {12ULL, 12ULL}; /* point-in-time applied kick/deposit */
    e_pt.kind = Kind::Face;
    e_pt.local = Locality::Both;
    e_pt.interior = {10ULL, 0ULL, 0ULL};
    e_pt.exterior = {20ULL, 0ULL, 0ULL};
    const double v1[4] = {0.5, 0.0625, 4.0, -0.5};
    if(!led.append(win, e_pt, v1, 4)) {ok = 0;}
    /* Idempotent duplicate retry must coalesce cleanly. */
    if(!led.append(win, e_pt, v1, 4)) {ok = 0;}

    auto val_ok = [](const Entry &, const double *, size_t, void *) noexcept -> bool {return true;};
    double sum_int[4] = {0, 0, 0, 0};
    auto pub_fn = [](const Ledger &l, void *ctx) noexcept {
        double *acc = static_cast<double *>(ctx);
        for(size_t i = 0; i < l.prepared_count(); ++i) {
            const double *vp = nullptr;
            const Entry *ep = l.prepared_entry(i, vp);
            if(ep && vp && owns_endpoint(*ep, Side::Interior)) {
                for(int c = 0; c < 4; ++c) {acc[c] += signed_delta(*ep, Side::Interior, vp[c]);}
            }
        }
    };
    if(!led.prepare(win, val_ok, nullptr) || led.prepared_count() != 1u ||
       !led.commit(win, pub_fn, sum_int)) {ok = 0;}
    double energy_res = 1.0;
    if(!energy_closure(ch, sum_int, 4, energy_res) || std::fabs(energy_res) > 1.0e-14) {ok = 0;}

    /* Independent endpoint payments must not be reflected or coalesced. */
    {
        Ledger directed;
        const Window phased{0, 1ULL, 1ULL, 0xABCDULL, {12ULL, 12ULL, 0, 3}};
        Entry interior = e_pt;
        interior.kind = Kind::DirectedFace;
        interior.local = Locality::Interior;
        interior.id.producer = interior.interior;
        interior.ticks = {12ULL, 12ULL, 1, 1};
        Entry exterior = interior;
        exterior.local = Locality::Exterior;
        exterior.id.producer = exterior.exterior;
        exterior.ticks = {12ULL, 12ULL, 2, 2};
        Entry reflected = interior;
        reflected.local = Locality::Exterior;
        Entry both = exterior;
        both.local = Locality::Both;
        const double paid_inside[4] = {2., 0., 0., 0.};
        const double directed_outside[4] = {7., 0., 0., 0.};
        for(const Entry *invalid : {&reflected, &both}) {
            Ledger rejected;
            if(!rejected.begin(phased, ch, 4, st) ||
               rejected.append(phased, *invalid, paid_inside, 4) ||
               rejected.prepare(phased, val_ok, nullptr) || !rejected.rollback(phased)) {ok = 0;}
        }
        if(!directed.begin(phased, ch, 4, st) || !directed.append(phased, interior, paid_inside, 4) ||
           !directed.append(phased, exterior, directed_outside, 4) ||
           !directed.append(phased, exterior, directed_outside, 4) ||
           !directed.prepare(phased, val_ok, nullptr) || directed.prepared_count() != 2) {ok = 0;}
        double closing_inside = 0., closing_outside = 0., after_inside = 0., after_outside = 0.;
        for(size_t i = 0; i < directed.prepared_count(); ++i) {
            const double *amount = nullptr;
            const Entry *entry = directed.prepared_entry(i, amount);
            if(!entry || !amount || !counts_for_audit(*entry)) {ok = 0; continue;}
            const double inside = signed_delta(*entry, Side::Interior, amount[0]);
            const double outside = signed_delta(*entry, Side::Exterior, amount[0]);
            if(classify_prefix(entry->ticks, Instant{12ULL, 2}) == Prefix::Included) {
                closing_inside += inside;
                closing_outside += outside;
            }
            after_inside += inside;
            after_outside += outside;
        }
        if(closing_inside != 2. || closing_outside != 0. || after_inside != 2. || after_outside != -7. ||
           !directed.rollback(phased)) {ok = 0;}
    }

    /* 1b. Non-monotonic txn rejection, txn==0 rejection, capacity overflow -> Failed -> rollback. */
    {
        Ledger led_zero;
        Window win_z = win; win_z.transaction = 0ULL;
        if(led_zero.begin(win_z, ch, 4, st)) {ok = 0;}
        /* Same txn==1 on already-used `led` MUST fail; txn==2 MUST succeed. */
        if(led.begin(win, ch, 4, st)) {ok = 0;}
        Window win2 = win; win2.transaction = 2ULL;
        Storage st_small{recs, 1, vals, 4, ord, 1};
        if(!led.begin(win2, ch, 4, st_small)) {ok = 0;}
        if(!led.append(win2, e_pt, v1, 4)) {ok = 0;}
        /* Second append overflows capacity -> enters Failed; prepare fails; rollback resets cleanly. */
        Entry e_pt2 = e_pt; e_pt2.id.sequence = 2ULL;
        if(led.append(win2, e_pt2, v1, 4)) {ok = 0;}
        if(led.prepare(win2, val_ok, nullptr)) {ok = 0;}
        if(!led.rollback(win2)) {ok = 0;}
        /* Fresh txn==3 succeeds after rollback. */
        Window win3 = win; win3.transaction = 3ULL;
        if(!led.begin(win3, ch, 4, st) || !led.rollback(win3)) {ok = 0;}
    }

    /* 2. Prefix classification for point events & intervals. */
    if(classify_prefix({12ULL, 12ULL}, 12ULL) != Prefix::Excluded ||
       classify_prefix({12ULL, 12ULL}, 13ULL) != Prefix::Included ||
       classify_prefix({10ULL, 14ULL}, 12ULL) != Prefix::Recompute ||
       classify_prefix({12ULL, 12ULL, 1, 1}, Instant{12ULL, 1}) != Prefix::Excluded ||
       classify_prefix({12ULL, 12ULL, 1, 1}, Instant{12ULL, 2}) != Prefix::Included ||
       classify_prefix({12ULL, 12ULL, 1, 3}, Instant{12ULL, 2}) != Prefix::Recompute ||
       classify_prefix({12ULL, 12ULL, 3, 1}, Instant{12ULL, 4}) != Prefix::Recompute) {ok = 0;}

    /* 2b. Same-tick windows, the exclusive closing boundary, and stale phase metadata. */
    {
        Ledger phased;
        Window phase_win{0, 1ULL, 1ULL, 0xABCDULL, {12ULL, 12ULL, 0, 3}};
        Window empty = phase_win;
        empty.ticks.end_phase = empty.ticks.begin_phase;
        if(phased.begin(empty, ch, 4, st) || !phased.begin(phase_win, ch, 4, st)) {ok = 0;}
        Entry point = e_pt;
        point.ticks.begin_phase = point.ticks.end_phase = phase_win.ticks.end_phase;
        if(phased.append(phase_win, point, v1, 4) || !phased.rollback(phase_win)) {ok = 0;}

        ++phase_win.transaction;
        if(!phased.begin(phase_win, ch, 4, st)) {ok = 0;}
        Entry interval = e_pt;
        interval.ticks.end_phase = 1;
        if(!phased.append(phase_win, interval, v1, 4)) {ok = 0;}
        interval.ticks.end_phase = 2;
        if(!phased.append(phase_win, interval, v1, 4) || phased.prepare(phase_win, val_ok, nullptr) ||
           !phased.rollback(phase_win)) {ok = 0;}
    }

    /* 3. Fail-closed 64-key lineage cap (never truncate). */
    std::vector<MlParticleKey> too_many(ML_BOUNDARY_MAX_LINEAGE_KEYS + 1);
    for(size_t i = 0; i < too_many.size(); ++i) {too_many[i] = {1000ULL + i, 0ULL, 0ULL};}
    MlParticleKey parent_k{1ULL, 0ULL, 0ULL};
    if(valid_lineage(Topology::Split, &parent_k, 1, too_many.data(), too_many.size())) {ok = 0;}

    /* 4. Exact IEEE-754 interface step-ratio check (including 1-ULP boundary and subnormals). */
    const double d_one = 1.0;
    const double d_four = 4.0;
    const double d_over = std::nextafter(d_four, 5.0);
    const double sub_lo = std::numeric_limits<double>::denorm_min();
    const double sub_ok = sub_lo * 4.0;
    const double sub_hi = sub_lo * 5.0;
    if(!within_interface_step_ratio(d_one, d_four) ||
       within_interface_step_ratio(d_one, d_over) ||
       !within_interface_step_ratio(sub_lo, sub_ok) ||
       within_interface_step_ratio(sub_lo, sub_hi) ||
       within_interface_step_ratio(0.0, 1.0) ||
       within_interface_step_ratio(-1.0, 1.0)) {ok = 0;}

    /* 5. Consolidated topology preflight (Ready, Interrupt on fenced key, Retry on stale phase). */
    MlParticleKey bef[1] = {{50ULL, 0ULL, 0ULL}};
    MlParticleKey aft[2] = {{50ULL, 0ULL, 1ULL}, {50ULL, 1ULL, 1ULL}};
    OpeningRow orow[1] = {{3, 0}};
    TopologyCandidate cand{Topology::Split, {7ULL, 1ULL}, bef, orow, 1, aft, 2, nullptr};
    auto rd_fn = [](int row, LiveOwner &o, void *) noexcept -> bool {
        if(row != 3) {return false;}
        o = {{50ULL, 0ULL, 0ULL}, 0, true};
        return true;
    };
    auto f_miss = [](const MlParticleKey &, void *) noexcept -> int {return -1;};
    auto f_hit  = [](const MlParticleKey &k, void *) noexcept -> int {return (k.id == 50ULL && k.id_gen == 0ULL) ? 2 : -1;};
    auto dst_ok = [](const TopologyCandidate &, size_t, void *) noexcept -> bool {return true;};
    const PreflightResult r_ok  = preflight_topology(cand, {7ULL, 1ULL}, rd_fn, f_miss, dst_ok, nullptr);
    const PreflightResult r_int = preflight_topology(cand, {7ULL, 1ULL}, rd_fn, f_hit,  dst_ok, nullptr);
    const PreflightResult r_ret = preflight_topology(cand, {8ULL, 1ULL}, rd_fn, f_miss, dst_ok, nullptr);
    if(r_ok.decision != PreflightDecision::Ready ||
       r_int.decision != PreflightDecision::Interrupt || r_int.fenced_regions != (1u << 2) ||
       r_ret.decision != PreflightDecision::Retry) {ok = 0;}

    /* 6. Existing owners, including stale phases on an empty rank. */
    const TopologyPhase current{7ULL, 1ULL};
    const TopologyPhase stale{8ULL, 1ULL};
    const OpeningRow invalid_row{-1, 0};
    const auto matches = [](PreflightResult result, PreflightDecision decision, uint32_t mask = 0u) {
        return result.decision == decision && result.fenced_regions == mask;
    };
    const auto ready = preflight_existing_owners(current, current, bef, orow, 1, rd_fn, f_miss, nullptr);
    const auto hit = preflight_existing_owners(current, current, bef, orow, 1, rd_fn, f_hit, nullptr);
    const auto expired = preflight_existing_owners(stale, current, bef, orow, 1, rd_fn, f_hit, nullptr);
    const auto rekeyed = preflight_existing_owners(current, current, aft, orow, 1, rd_fn, f_miss, nullptr);
    const auto invalid = preflight_existing_owners(current, current, bef, &invalid_row, 1, rd_fn, f_miss, nullptr);
    const auto empty = preflight_existing_owners(current, current, nullptr, nullptr, 0, nullptr, nullptr, nullptr);
    const auto stale_empty = preflight_existing_owners(stale, current, nullptr, nullptr, 0, nullptr, nullptr, nullptr);
    if(!matches(ready, PreflightDecision::Ready) ||
       !matches(hit, PreflightDecision::Interrupt, 1u << 2) ||
       !matches(expired, PreflightDecision::Retry) ||
       !matches(rekeyed, PreflightDecision::Retry) ||
       !matches(invalid, PreflightDecision::Invalid) ||
       !matches(empty, PreflightDecision::Ready) ||
       !matches(stale_empty, PreflightDecision::Retry)) {ok = 0;}

    int all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if(rank == 0) {
        std::printf("ML_BOUNDARY_LEDGER_UNIT ok=%d\n", all_ok);
        std::fflush(stdout);
    }
    return all_ok == 1;
}
#endif /* ML_ENGINE_ENABLE_SELF_TESTS */

} // namespace ml_boundary

#endif /* ML_NEURAL_POTENTIAL */
