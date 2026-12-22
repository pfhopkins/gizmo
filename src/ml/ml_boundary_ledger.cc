#include "ml_boundary_ledger.h"

#ifdef ML_NEURAL_POTENTIAL

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace ml_boundary {
namespace {

bool same_interval(Interval a, Interval b)
{
    return a.begin == b.begin && a.end == b.end;
}

bool same_window(Window a, Window b)
{
    return a.region == b.region && a.transaction == b.transaction &&
           a.topology == b.topology && a.schema == b.schema && same_interval(a.ticks, b.ticks);
}

auto identity(const Contribution &id)
{
    return std::tie(id.producer.id, id.producer.id_child, id.producer.id_gen, id.sequence);
}

bool same_payload(const Entry &a, const Entry &b)
{
    return same_interval(a.ticks, b.ticks) && a.kind == b.kind && a.local == b.local &&
           a.mechanism == b.mechanism && a.interior == b.interior && a.exterior == b.exterior;
}

bool valid_locality(Kind kind, Locality local)
{
    switch(kind) {
    case Kind::InteriorSource: return local == Locality::Interior;
    case Kind::ExteriorSource: return local == Locality::Exterior;
    case Kind::Face:
    case Kind::Membership:
        return local == Locality::Interior || local == Locality::Exterior || local == Locality::Both;
    }
    return false;
}

bool valid_entry(const Window &window, const Entry &entry)
{
    if(entry.ticks.begin < window.ticks.begin || entry.ticks.begin >= window.ticks.end ||
       entry.ticks.end > window.ticks.end || entry.ticks.begin > entry.ticks.end ||
       !valid_locality(entry.kind, entry.local)) {
        return false;
    }
    const bool point = entry.ticks.begin == entry.ticks.end;
    switch(entry.kind) {
    case Kind::Face:
        return !point && entry.interior != entry.exterior;
    case Kind::InteriorSource:
    case Kind::ExteriorSource:
        return entry.mechanism != 0;
    case Kind::Membership:
        return point;
    }
    return false;
}

bool valid_channels(const Channel *channels, size_t width)
{
    if(!channels || width == 0) {return false;}
    for(size_t i = 0; i < width; ++i) {
        if(channels[i].id == 0 || !std::isfinite(channels[i].energy_weight) ||
           channels[i].energy_weight < 0) {return false;}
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

Prefix classify_prefix(Interval ticks, Tick end)
{
    if(ticks.begin > ticks.end) {return Prefix::Recompute;}
    if(ticks.begin >= end) {return Prefix::Excluded;}
    return ticks.end <= end ? Prefix::Included : Prefix::Recompute;
}

bool valid_lineage(Topology change, const MlParticleKey *before, size_t before_count,
                   const MlParticleKey *after, size_t after_count,
                   const MlParticleKey *retagged_progenitor)
{
    if(!before || !after || (retagged_progenitor != nullptr) != (change == Topology::RetaggedMerge)) {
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
               retagged_progenitor->id != after[0].id && retagged_progenitor->id_child == after[0].id_child &&
               retagged_progenitor->id_gen == after[0].id_gen;
    }
    case Topology::SideCrossing:
        return before_count == 1 && after_count == 1 && before[0] == after[0];
    }
    return false;
}

bool counts_for_audit(const Entry &entry)
{
    return owns_endpoint(entry, entry.kind == Kind::ExteriorSource ? Side::Exterior : Side::Interior);
}

bool owns_endpoint(const Entry &entry, Side side)
{
    if(!valid_locality(entry.kind, entry.local)) {return false;}
    switch(side) {
    case Side::Interior: return entry.local == Locality::Interior || entry.local == Locality::Both;
    case Side::Exterior: return entry.local == Locality::Exterior || entry.local == Locality::Both;
    }
    return false;
}

double signed_delta(const Entry &entry, Side side, double value)
{
    if(entry.kind == Kind::InteriorSource) {return side == Side::Interior ? value : 0;}
    if(entry.kind == Kind::ExteriorSource) {return side == Side::Exterior ? value : 0;}
    return side == Side::Interior ? value : -value;
}

bool Ledger::begin(Window window, const Channel *channels, size_t width, Storage storage)
{
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    if(phase_ != Phase::Closed || window.region < 0 || window.schema == 0 ||
       window.ticks.begin >= window.ticks.end || window.transaction <= window_.transaction ||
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
    for(size_t i = 0; i < width_; ++i) {destination[i] = values[i] == 0 ? 0 : values[i];}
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
        return identity(records[a].id) < identity(records[b].id);
    });

    size_t unique = 0;
    for(size_t i = 0; i < count_; ++i) {
        const size_t slot = order[i];
        const size_t previous = unique ? order[unique - 1] : slot;
        const Entry &entry = records[slot];
        if(unique && identity(entry.id) == identity(records[previous].id)) {
            const auto *current_values = values + slot * width_;
            if(!same_payload(entry, records[previous]) ||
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
    return phase_ == Phase::Prepared || phase_ == Phase::Publishing ? count_ : 0;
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
    long double sum = 0;
    for(size_t i = 0; i < count; ++i) {
        sum += static_cast<long double>(residual[i]) * channels[i].energy_weight;
    }
    if(!fits_double(sum)) {return false;}
    energy = static_cast<double>(sum);
    return true;
}

} // namespace ml_boundary

#endif
