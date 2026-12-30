#include "ml_owner_identity.h"
#ifdef ML_NEURAL_POTENTIAL
#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>

namespace ml_owner {
std::size_t handle_bucket_count(std::size_t capacity) noexcept
{
    const auto limit = std::numeric_limits<std::size_t>::max();
    if(capacity > limit / 2) { return 0; }
    std::size_t buckets = 2;
    while(buckets < capacity * 2) {
        if(buckets > limit / 2) { return 0; }
        buckets *= 2;
    }
    return buckets;
}
namespace {
constexpr std::size_t absent = std::numeric_limits<std::size_t>::max();
constexpr std::uint64_t last = std::numeric_limits<std::uint64_t>::max();
std::uint64_t hash(Token t)
{ return handle_hash(t.incarnation) ^ handle_hash(t.issuer + 1) ^ handle_hash(t.serial + 2); }
bool real(Token t) { return t.incarnation != 0 && t.serial != 0; }
std::size_t index_size(std::size_t count)
{
    if(count > absent / 4) { return 0; }
    std::size_t n = 4;
    while(n < count * 4) {
        if(n > absent / 2) { return 0; }
        n *= 2;
    }
    return n;
}
std::size_t add_index(std::vector<std::size_t> &index, std::uint64_t key, std::size_t entry)
{
    std::size_t slot = key & (index.size() - 1);
    while(index[slot] != absent) { slot = (slot + 1) & (index.size() - 1); }
    index[slot] = entry;
    return slot;
}
bool add_bytes(std::size_t count, std::size_t width, std::size_t &bytes) noexcept
{
    const auto limit = std::numeric_limits<std::size_t>::max();
    if(count > (limit - bytes) / width) { return false; }
    bytes += count * width;
    return true;
}
struct ByteRange { std::uintptr_t begin = 0, end = 0; };
template<class T> bool byte_range(const T *pointer, std::size_t count, ByteRange &range) noexcept
{
    range = {};
    if(!count) { return true; }
    const auto base = reinterpret_cast<std::uintptr_t>(pointer);
    const auto limit = std::numeric_limits<std::uintptr_t>::max();
    if(!pointer || base % alignof(T) || count > limit / sizeof(T)) { return false; }
    const auto bytes = count * sizeof(T);
    if(base > limit - bytes) { return false; }
    range = {base, base + bytes};
    return true;
}
bool overlaps(ByteRange a, ByteRange b) noexcept
{ return a.begin < b.end && b.begin < a.end; }
bool snapshot(NativeView view, NativeSnapshot &out)
{
    if(!view.snapshot || view.expected.layout == 0 ||
       !view.snapshot(view.context, view.expected, out) || !(out.epoch == view.expected)) { return false; }
    if(out.owned_rows == 0) { return true; }
    if(!out.marker_base || out.marker_stride < sizeof(Handle)) { return false; }
    const auto max = std::numeric_limits<std::uintptr_t>::max();
    const auto base = reinterpret_cast<std::uintptr_t>(out.marker_base);
    return base <= max - sizeof(Handle) &&
           out.owned_rows - 1 <= (max - base - sizeof(Handle)) / out.marker_stride;
}
bool marker(const NativeSnapshot &view, std::size_t row, Handle &out)
{
    if(row >= view.owned_rows) { return false; }
    // NativeSnapshot validation precedes both arithmetic and this possibly strided read.
    std::memcpy(&out, view.marker_base + row * view.marker_stride, sizeof(out));
    return out != 0;
}
} // namespace

Status check_affected_rows(const AffectedRows &rows, const AffectedRowScratch &scratch) noexcept
{
    if(rows.removal_count > rows.before) { return Status::Invalid; }
    const auto survivors = rows.before - rows.removal_count;
    if(rows.introduction_count > absent - survivors ||
       survivors + rows.introduction_count != rows.after) { return Status::Invalid; }
    if(!rows.removal_count && !rows.move_count && !rows.introduction_count) { return Status::Ready; }

    const auto slots = std::max(rows.before, rows.after);
    if(scratch.slots < slots) { return Status::Resource; }
    ByteRange inputs[5]{}, marks{};
    if(!byte_range(rows.removed, rows.removal_count, inputs[0]) ||
       !byte_range(rows.moved, rows.move_count, inputs[1]) ||
       !byte_range(rows.introduced, rows.introduction_count, inputs[2]) ||
       !byte_range(&rows, std::size_t{1}, inputs[3]) ||
       !byte_range(&scratch, std::size_t{1}, inputs[4]) ||
       !byte_range(scratch.marks, slots, marks)) { return Status::Invalid; }
    for(const auto &input : inputs) {
        if(overlaps(marks, input)) { return Status::Invalid; }
    }
    // Validate every endpoint before indexing or changing scratch.
    for(std::size_t i = 0; i < rows.removal_count; ++i) {
        if(rows.removed[i] >= rows.before) { return Status::Invalid; }
    }
    for(std::size_t i = 0; i < rows.move_count; ++i) {
        if(rows.moved[i].source >= rows.before || rows.moved[i].destination >= rows.after) {
            return Status::Invalid;
        }
    }
    for(std::size_t i = 0; i < rows.introduction_count; ++i) {
        if(rows.introduced[i] >= rows.after) { return Status::Invalid; }
    }
    // Clear the full named union BEFORE marking: aliases must not erase marks.
    for(std::size_t i = 0; i < rows.removal_count; ++i) { scratch.marks[rows.removed[i]] = 0; }
    for(std::size_t i = 0; i < rows.move_count; ++i) {
        scratch.marks[rows.moved[i].source] = 0;
        scratch.marks[rows.moved[i].destination] = 0;
    }
    for(std::size_t i = 0; i < rows.introduction_count; ++i) { scratch.marks[rows.introduced[i]] = 0; }

    constexpr unsigned char removed = 1, source = 2, destination = 4;
    std::size_t removed_tail = 0, source_tail = 0;
    for(std::size_t i = 0; i < rows.removal_count; ++i) {
        const auto row = rows.removed[i];
        if(scratch.marks[row] & removed) { return Status::Invalid; }
        scratch.marks[row] |= removed;
        if(row >= rows.after) { ++removed_tail; }
    }
    for(std::size_t i = 0; i < rows.move_count; ++i) {
        const auto row = rows.moved[i].source;
        if(scratch.marks[row] & (removed | source)) { return Status::Invalid; }
        scratch.marks[row] |= source;
        if(row >= rows.after) { ++source_tail; }
    }
    for(std::size_t i = 0; i < rows.move_count; ++i) {
        const auto row = rows.moved[i].destination;
        auto &mark = scratch.marks[row];
        if((mark & destination) || (row < rows.before && !(mark & (removed | source)))) {
            return Status::Invalid;
        }
        mark |= destination;
    }
    for(std::size_t i = 0; i < rows.introduction_count; ++i) {
        const auto row = rows.introduced[i];
        auto &mark = scratch.marks[row];
        if((mark & destination) || (row < rows.before && !(mark & (removed | source)))) {
            return Status::Invalid;
        }
        mark |= destination;
    }
    if(rows.after < rows.before) {
        const auto tail = rows.before - rows.after;
        if(removed_tail > tail || source_tail != tail - removed_tail) { return Status::Invalid; }
    }
    return Status::Ready;
}

Status Table::initialize(Scope scope)
{
    if(initialized_ || scope.incarnation == 0) { return Status::Invalid; }
    scope_ = scope;
    handle_watermark_ = scope.handle_watermark;
    initialized_ = true;
    return Status::Ready;
}

bool Table::reservation_bytes(std::size_t capacity, std::size_t &bytes) noexcept
{
    bytes = 0;
    const auto handles = handle_bucket_count(capacity), tokens = index_size(capacity);
    std::size_t total = 0;
    if(!handles || !tokens || !add_bytes(capacity, sizeof(Entry) + sizeof(std::size_t), total) ||
       !add_bytes(handles, 2 * sizeof(std::size_t) + sizeof(std::uint8_t), total) ||
       !add_bytes(tokens, sizeof(std::size_t), total)) { return false; }
    bytes = total;
    return true;
}

bool Table::allocated_bytes(std::size_t &bytes) const noexcept
{
    bytes = 0;
    std::size_t total = 0;
    if(!add_bytes(entries_.capacity(), sizeof(Entry), total) ||
       !add_bytes(handles_.capacity(), sizeof(std::size_t), total) ||
       !add_bytes(tokens_.capacity(), sizeof(std::size_t), total) ||
       !add_bytes(free_.capacity(), sizeof(std::size_t), total) ||
       !add_bytes(dirty_buckets_.capacity(), sizeof(std::size_t), total) ||
       !add_bytes(dirty_flags_.capacity(), sizeof(std::uint8_t), total)) { return false; }
    bytes = total;
    return true;
}

bool Table::reservation_peak_bytes(std::size_t capacity, std::size_t &requested,
                                   std::size_t &peak) const noexcept
{
    requested = peak = 0;
    std::size_t old = 0, next = 0;
    if(!allocated_bytes(old)) { return false; }
    if(capacity <= entries_.size() && !handles_.empty()) { peak = old; return true; }
    if(!reservation_bytes(capacity, next) || next > absent - old) { return false; }
    requested = next; peak = old + next;
    return true;
}

Status Table::projection_preflight() const noexcept
{
    if(!initialized_) { return Status::Invalid; }
    if(projection_revision_ == last) { return Status::Exhausted; }
    if(!projection_layout_ || handles_.empty() || dirty_buckets_.size() != handles_.size() ||
       dirty_flags_.size() != handles_.size() || dirty_count_ > handles_.size()) { return Status::Resource; }
    return Status::Ready;
}

void Table::mark_projection(std::size_t bucket) noexcept
{
    if(bucket >= dirty_flags_.size()) { std::terminate(); }
    if(dirty_flags_[bucket]) { return; }
    if(dirty_count_ >= dirty_buckets_.size()) { std::terminate(); }
    dirty_buckets_[dirty_count_++] = bucket;
    dirty_flags_[bucket] = 1;
}

bool Table::projection_at(std::size_t bucket, ProjectionEntry &out) const noexcept
{
    if(bucket >= handles_.size()) { return false; }
    ProjectionEntry entry{};
    const auto i = handles_[bucket];
    if(i != absent) {
        if(i >= entries_.size()) { return false; }
        const auto &owner = entries_[i];
        if(!owner.live || !owner.handle || !real(owner.record.token) || !owner.version) { return false; }
        entry = {owner.handle, owner.record.token, owner.version};
    }
    out = entry;
    return true;
}

Status Table::freeze_projection(ProjectionPatch *patch, std::size_t capacity,
                                 ProjectionReceipt &receipt) noexcept
{
    if(!initialized_ || !projection_layout_ || !projection_revision_) { return Status::Invalid; }
    if(dirty_buckets_.size() != handles_.size() || dirty_flags_.size() != handles_.size() ||
       dirty_count_ > handles_.size()) { return Status::Invalid; }
    const auto count = projection_full_ ? handles_.size() : dirty_count_;
    if(capacity < count) { return Status::Resource; }
    if(static_cast<std::size_t>(static_cast<std::uint64_t>(count)) != count ||
       static_cast<std::size_t>(static_cast<std::uint64_t>(handles_.size())) != handles_.size()) {
        return Status::Resource;
    }
    ByteRange ranges[9];
    if(!byte_range(patch, count, ranges[0]) || !byte_range(&receipt, std::size_t{1}, ranges[1]) ||
       !byte_range(this, std::size_t{1}, ranges[2]) ||
       !byte_range(entries_.data(), entries_.capacity(), ranges[3]) ||
       !byte_range(handles_.data(), handles_.capacity(), ranges[4]) ||
       !byte_range(tokens_.data(), tokens_.capacity(), ranges[5]) ||
       !byte_range(free_.data(), free_.capacity(), ranges[6]) ||
       !byte_range(dirty_buckets_.data(), dirty_buckets_.capacity(), ranges[7]) ||
       !byte_range(dirty_flags_.data(), dirty_flags_.capacity(), ranges[8])) { return Status::Invalid; }
    for(std::size_t i = 0; i < 9; ++i) {
        for(std::size_t j = 0; j < i; ++j) {
            if(overlaps(ranges[i], ranges[j])) { return Status::Invalid; }
        }
    }
    // Validate every used final payload before changing caller output or debt.
    for(std::size_t i = 0; i < dirty_count_; ++i) {
        if(dirty_buckets_[i] >= handles_.size() || dirty_flags_[dirty_buckets_[i]] != 1) {
            return Status::Invalid;
        }
    }
    for(std::size_t i = 0; i < count; ++i) {
        const auto bucket = projection_full_ ? i : dirty_buckets_[i];
        ProjectionEntry entry{};
        if(bucket >= handles_.size() || (!projection_full_ && dirty_flags_[bucket] != 1) ||
           !projection_at(bucket, entry)) { return Status::Invalid; }
    }
    const ProjectionReceipt next{projection_layout_, projection_full_ ? 0 : frozen_revision_,
        projection_revision_, static_cast<std::uint64_t>(count), projection_full_};
    for(std::size_t i = 0; i < count; ++i) {
        const auto bucket = projection_full_ ? i : dirty_buckets_[i];
        ProjectionEntry entry{};
        if(!projection_at(bucket, entry)) { std::terminate(); }
        patch[i] = {static_cast<std::uint64_t>(bucket), entry};
    }
    for(std::size_t i = 0; i < dirty_count_; ++i) { dirty_flags_[dirty_buckets_[i]] = 0; }
    dirty_count_ = 0; frozen_revision_ = projection_revision_; projection_full_ = false;
    receipt = next;
    return Status::Ready;
}

bool Table::semantic_scratch_size(std::size_t removals, std::size_t imports,
    std::size_t updates, std::size_t &ordinal_slots,
    std::size_t &ordinal_bytes) noexcept
{
    ordinal_slots = ordinal_bytes = 0;
    if(removals > absent - updates) { return false; }
    const auto count = std::max(removals + updates, imports);
    if(!count) { return true; }
    const auto buckets = index_size(count);
    if(!buckets || buckets > absent / sizeof(std::size_t)) { return false; }
    ordinal_slots = buckets;
    ordinal_bytes = buckets * sizeof(std::size_t);
    return true;
}

bool Table::transfer_scratch_size(std::size_t exports, std::size_t imports,
    std::size_t &ordinal_slots, std::size_t &result_slots,
    std::size_t &ordinal_bytes, std::size_t &result_bytes) noexcept
{
    result_slots = result_bytes = 0;
    return semantic_scratch_size(exports, imports, 0, ordinal_slots, ordinal_bytes);
}

namespace {
void semantic_result(TransferImportResult &out, Handle handle, const Record &,
                     std::uint64_t version) noexcept
{ out = {handle, version}; }
void semantic_result(SemanticResult &out, Handle handle, const Record &record,
                     std::uint64_t version) noexcept
{ out = {handle, record, version}; }
} // namespace

template<class Result> Status Table::apply_semantic_core(
    const TransferExport *removals, std::size_t removal_count,
    const Record *imports, std::size_t import_count,
    const SemanticBirth *births, std::size_t birth_count,
    const SemanticUpdate *updates, std::size_t update_count,
    Result *outputs, std::size_t output_slots, SemanticScratch scratch) noexcept
{
    if(!initialized_) { return Status::Invalid; }
    if(!removal_count && !import_count && !birth_count && !update_count) { return Status::Ready; }
    if(import_count > absent - birth_count) { return Status::Resource; }
    const auto added = import_count + birth_count;
    if(added > absent - update_count || removal_count > absent - update_count) {
        return Status::Resource;
    }
    const auto result_count = added + update_count;
    const auto claim_count = removal_count + update_count;
    std::size_t buckets, ordinal_bytes;
    if(!semantic_scratch_size(removal_count, import_count, update_count,
                              buckets, ordinal_bytes)) { return Status::Resource; }
    if(output_slots < result_count || scratch.ordinal_slots < buckets) { return Status::Resource; }

    // Validate all used spans before any dereference or scratch write. Legacy
    // transfer result-scratch fields are unused and never reinterpreted.
    ByteRange ranges[13];
    if(!byte_range(removals, removal_count, ranges[0]) ||
       !byte_range(imports, import_count, ranges[1]) ||
       !byte_range(births, birth_count, ranges[2]) ||
       !byte_range(updates, update_count, ranges[3]) ||
       !byte_range(outputs, result_count, ranges[4]) ||
       !byte_range(scratch.ordinals, buckets, ranges[5]) ||
       !byte_range(this, std::size_t{1}, ranges[6]) ||
       !byte_range(entries_.data(), entries_.capacity(), ranges[7]) ||
       !byte_range(handles_.data(), handles_.capacity(), ranges[8]) ||
       !byte_range(tokens_.data(), tokens_.capacity(), ranges[9]) ||
       !byte_range(free_.data(), free_.capacity(), ranges[10]) ||
       !byte_range(dirty_buckets_.data(), dirty_buckets_.capacity(), ranges[11]) ||
       !byte_range(dirty_flags_.data(), dirty_flags_.capacity(), ranges[12])) { return Status::Invalid; }
    for(std::size_t i = 0; i < 13; ++i) {
        for(std::size_t j = 0; j < i; ++j) {
            if(overlaps(ranges[i], ranges[j])) { return Status::Invalid; }
        }
    }
    if(removal_count > size_) { return Status::Missing; }
    if(removal_count > absent - free_count_ || added > free_count_ + removal_count ||
       added > absent - (size_ - removal_count) ||
       size_ - removal_count + added > entries_.size()) { return Status::Resource; }

    const auto claim_at = [&](std::size_t j) -> const TransferExport & {
        return j < removal_count ? removals[j] : updates[j - removal_count].owner;
    };
    std::size_t changed = 0;
    if(buckets) { std::fill_n(scratch.ordinals, buckets, absent); }
    for(std::size_t j = 0; j < claim_count; ++j) {
        const auto &claim = claim_at(j);
        const auto i = find_handle(claim.handle);
        if(i == absent) { return Status::Missing; }
        const auto &entry = entries_[i];
        if(entry.record.token != claim.record.token || entry.record.ancestry != claim.record.ancestry ||
           entry.version != claim.version) { return Status::Stale; }
        auto slot = handle_hash(claim.handle) & (buckets - 1);
        std::size_t probes = 0;
        for(; probes < buckets; ++probes, slot = (slot + 1) & (buckets - 1)) {
            const auto prior = scratch.ordinals[slot];
            if(prior == absent) { scratch.ordinals[slot] = j; break; }
            if(claim_at(prior).handle == claim.handle) { return Status::Duplicate; }
        }
        if(probes == buckets) { return Status::Resource; }
        if(j >= removal_count && claim.record.ancestry != updates[j - removal_count].ancestry) { ++changed; }
    }
    if(buckets) { std::fill_n(scratch.ordinals, buckets, absent); }
    auto serial_floor = scope_.serial_watermark;
    for(std::size_t j = 0; j < import_count; ++j) {
        const auto token = imports[j].token;
        if(!real(token)) { return Status::Invalid; }
        // Even an owner removed in this batch may not be imported again.
        if(find_token(token) != absent) { return Status::Duplicate; }
        auto slot = hash(token) & (buckets - 1);
        std::size_t probes = 0;
        for(; probes < buckets; ++probes, slot = (slot + 1) & (buckets - 1)) {
            const auto prior = scratch.ordinals[slot];
            if(prior == absent) { scratch.ordinals[slot] = j; break; }
            if(imports[prior].token == token) { return Status::Duplicate; }
        }
        if(probes == buckets) { return Status::Resource; }
        if(token.incarnation == scope_.incarnation && token.issuer == scope_.issuer) {
            serial_floor = std::max(serial_floor, token.serial);
        }
    }
    // Every live same-scope token is <= the durable serial watermark. Taking
    // the maximum over ALL matching imports before births preserves uniqueness.
    if(birth_count > last - serial_floor || added > last - handle_watermark_ ||
       added > last - version_watermark_ || changed > last - version_watermark_ - added) {
        return Status::Exhausted;
    }
    const bool mutates = removal_count || added || changed;
    if(mutates) {
        const auto projection = projection_preflight();
        if(projection != Status::Ready) { return projection; }
    }

    // No ordinary failure remains under exclusive native serialization. Use
    // SSOT private mutations, emit typed results directly, then one revision.
    for(std::size_t j = 0; j < removal_count; ++j) {
        std::size_t bucket = absent;
        const auto i = find_handle(removals[j].handle, &bucket);
        if(i == absent) { std::terminate(); }
        erase_owner(i, bucket);
    }
    for(std::size_t j = 0; j < added; ++j) {
        const Record record = j < import_count ? imports[j]
            : Record{{scope_.incarnation, scope_.issuer, serial_floor + (j - import_count) + 1},
                     births[j - import_count].ancestry};
        Handle handle = 0;
        if(insert(record, handle) != Status::Ready) { std::terminate(); }
        const auto i = find_handle(handle);
        if(i == absent) { std::terminate(); }
        semantic_result(outputs[j], handle, entries_[i].record, entries_[i].version);
    }
    for(std::size_t j = 0; j < update_count; ++j) {
        std::size_t bucket = absent;
        const auto i = find_handle(updates[j].owner.handle, &bucket);
        if(i == absent) { std::terminate(); }
        auto &entry = entries_[i];
        if(updates[j].owner.record.ancestry != updates[j].ancestry) {
            entry.record.ancestry = updates[j].ancestry;
            entry.version = ++version_watermark_;
            mark_projection(bucket);
        }
        semantic_result(outputs[added + j], entry.handle, entry.record, entry.version);
    }
    if(mutates) { ++projection_revision_; }
    return Status::Ready;
}

Status Table::apply_native_transfer(const TransferExport *exports, std::size_t export_count,
    const Record *imports, std::size_t import_count,
    TransferImportResult *outputs, std::size_t output_slots, TransferScratch scratch) noexcept
{
    return apply_semantic_core(exports, export_count, imports, import_count,
        nullptr, 0, nullptr, 0, outputs, output_slots, {scratch.ordinals, scratch.ordinal_slots});
}

Status Table::apply_native_semantics(const TransferExport *removals, std::size_t removal_count,
    const Record *imports, std::size_t import_count,
    const SemanticBirth *births, std::size_t birth_count,
    const SemanticUpdate *updates, std::size_t update_count,
    SemanticResult *outputs, std::size_t output_slots, SemanticScratch scratch) noexcept
{
    return apply_semantic_core(removals, removal_count, imports, import_count,
        births, birth_count, updates, update_count, outputs, output_slots, scratch);
}

Status Table::reserve(std::size_t capacity)
{
    if(capacity <= entries_.size() && !handles_.empty()) { return Status::Ready; }
    const auto handle_buckets = handle_bucket_count(capacity), token_buckets = index_size(capacity);
    std::size_t bytes = 0;
    if(!handle_buckets || !token_buckets || !reservation_bytes(capacity, bytes)) { return Status::Resource; }
    if(projection_layout_ == last || projection_revision_ == last) { return Status::Exhausted; }
    try {
        std::vector<Entry> entries(capacity);
        std::copy(entries_.begin(), entries_.end(), entries.begin());
        std::vector<std::size_t> handles(handle_buckets, absent), tokens(token_buckets, absent), free(capacity);
        std::vector<std::size_t> dirty_buckets(handle_buckets);
        std::vector<std::uint8_t> dirty_flags(handle_buckets, 0);
        std::size_t free_count = 0;
        for(std::size_t i = 0; i < capacity; ++i) {
            if(entries[i].live) {
                add_index(handles, handle_hash(entries[i].handle), i);
                add_index(tokens, hash(entries[i].record.token), i);
            } else { free[free_count++] = i; }
        }
        entries_.swap(entries); handles_.swap(handles); tokens_.swap(tokens); free_.swap(free);
        dirty_buckets_.swap(dirty_buckets); dirty_flags_.swap(dirty_flags);
        free_count_ = free_count;
        dirty_count_ = 0; frozen_revision_ = 0; projection_full_ = true;
        ++projection_layout_; ++projection_revision_;
    } catch(const std::bad_alloc &) { return Status::Resource; }
      catch(const std::length_error &) { return Status::Resource; }
    return Status::Ready;
}

std::size_t Table::find_handle(Handle handle, std::size_t *bucket) const
{
    if(bucket) { *bucket = absent; }
    if(handle == 0 || handles_.empty()) { return absent; }
    std::size_t slot = handle_hash(handle) & (handles_.size() - 1);
    for(std::size_t probes = 0; probes < handles_.size(); ++probes) {
        const auto i = handles_[slot];
        if(i == absent) { return absent; }
        if(i < entries_.size() && entries_[i].live && entries_[i].handle == handle) {
            if(bucket) { *bucket = slot; }
            return i;
        }
        slot = (slot + 1) & (handles_.size() - 1);
    }
    return absent;
}
std::size_t Table::find_token(Token token) const
{
    if(!real(token) || tokens_.empty()) { return absent; }
    std::size_t slot = hash(token) & (tokens_.size() - 1);
    for(std::size_t probes = 0; probes < tokens_.size(); ++probes) {
        const auto i = tokens_[slot];
        if(i == absent) { return absent; }
        if(i < entries_.size() && entries_[i].live && entries_[i].record.token == token) { return i; }
        slot = (slot + 1) & (tokens_.size() - 1);
    }
    return absent;
}

Status Table::insert(Record record, Handle &handle)
{
    handle = 0;
    if(!initialized_ || !real(record.token)) { return Status::Invalid; }
    if(find_token(record.token) != absent) { return Status::Duplicate; }
    if(free_count_ == 0) { return Status::Resource; }
    if(handle_watermark_ == last || version_watermark_ == last) { return Status::Exhausted; }
    const auto projection = projection_preflight();
    if(projection != Status::Ready) { return projection; }
    const auto i = free_[--free_count_];
    entries_[i] = {++handle_watermark_, record, ++version_watermark_, true};
    mark_projection(add_index(handles_, handle_hash(entries_[i].handle), i));
    add_index(tokens_, hash(record.token), i);
    ++size_;
    handle = entries_[i].handle;
    scope_.handle_watermark = handle_watermark_;
    if(record.token.incarnation == scope_.incarnation && record.token.issuer == scope_.issuer) {
        scope_.serial_watermark = std::max(scope_.serial_watermark, record.token.serial);
    }
    return Status::Ready;
}

Status Table::mint(Ancestry ancestry, Handle &handle, Record &record)
{
    handle = 0; record = {};
    if(!initialized_) { return Status::Invalid; }
    if(scope_.serial_watermark == last) { return Status::Exhausted; }
    Record next{{scope_.incarnation, scope_.issuer, scope_.serial_watermark + 1}, ancestry};
    const auto status = insert(next, handle);
    if(status == Status::Ready) { ++projection_revision_; record = next; }
    return status;
}
Status Table::import_owner(Record record, Handle &handle)
{
    const auto status = insert(record, handle);
    if(status == Status::Ready) { ++projection_revision_; }
    return status;
}
bool Table::lookup(Handle handle, Record &record) const
{
    record = {};
    const auto i = find_handle(handle);
    if(i == absent) { return false; }
    record = entries_[i].record;
    return true;
}
bool Table::lookup(Handle handle, Record &record, std::uint64_t &version) const
{
    record = {};
    version = 0;
    const auto i = find_handle(handle);
    if(i == absent) { return false; }
    record = entries_[i].record;
    version = entries_[i].version;
    return true;
}
Status Table::export_owner(Handle handle, Record &record) const
{
    return lookup(handle, record) ? Status::Ready : Status::Missing;
}
Status Table::retire(Handle handle)
{
    std::size_t bucket = absent;
    const auto i = find_handle(handle, &bucket);
    if(i == absent) { return Status::Missing; }
    const auto projection = projection_preflight();
    if(projection != Status::Ready) { return projection; }
    erase_owner(i, bucket);
    ++projection_revision_;
    return Status::Ready;
}
void Table::erase_owner(std::size_t i, std::size_t handle_bucket) noexcept
{
    auto erase = [this, i, handle_bucket](std::vector<std::size_t> &index, bool by_token) {
        const auto mask = index.size() - 1;
        auto key_of = [this, by_token](std::size_t entry) {
            return by_token ? hash(entries_[entry].record.token) : handle_hash(entries_[entry].handle);
        };
        std::size_t hole = by_token ? key_of(i) & mask : handle_bucket;
        while(index[hole] != i) { hole = (hole + 1) & mask; }
        // Back-shift the probe cluster; long-running retire/import churn does not
        // accumulate tombstones or turn empty lookups into whole-table scans.
        for(std::size_t scan = (hole + 1) & mask; index[scan] != absent; scan = (scan + 1) & mask) {
            const auto home = key_of(index[scan]) & mask;
            if(((scan - home) & mask) >= ((scan - hole) & mask)) {
                index[hole] = index[scan];
                if(!by_token) { mark_projection(hole); }
                hole = scan;
            }
        }
        index[hole] = absent;
        if(!by_token) { mark_projection(hole); }
    };
    erase(handles_, false); erase(tokens_, true);
    entries_[i].live = false;
    free_[free_count_++] = i;
    --size_;
}
Status Table::set_ancestry(Handle handle, Ancestry ancestry)
{
    std::size_t bucket = absent;
    const auto i = find_handle(handle, &bucket);
    if(i == absent) { return Status::Missing; }
    if(entries_[i].record.ancestry == ancestry) { return Status::Ready; }
    if(version_watermark_ == last) { return Status::Exhausted; }
    const auto projection = projection_preflight();
    if(projection != Status::Ready) { return projection; }
    entries_[i].record.ancestry = ancestry;
    entries_[i].version = ++version_watermark_;
    mark_projection(bucket);
    ++projection_revision_;
    return Status::Ready;
}

void Binding::reset()
{
    prepared_ = false; count_ = 0; table_ = nullptr; view_ = {}; prepared_native_ = {};
    if(stamp_ == last) { exhausted_ = true; } else { ++stamp_; }
}
Status Binding::reserve(std::size_t count)
{
    reset();
    if(exhausted_) { return Status::Exhausted; }
    if(count <= members_.size()) { return Status::Ready; }
    const auto buckets = index_size(count);
    if(!buckets) { return Status::Resource; }
    try {
        std::vector<Member> members(count);
        std::vector<Seen> rows(buckets), tokens(buckets);
        members_.swap(members); seen_rows_.swap(rows); seen_tokens_.swap(tokens);
    } catch(const std::bad_alloc &) { return Status::Resource; }
      catch(const std::length_error &) { return Status::Resource; }
    return Status::Ready;
}
Status Binding::prepare(const Table &table, NativeView view, const std::size_t *rows, std::size_t count)
{
    reset();
    if(exhausted_) { return Status::Exhausted; }
    if(!table.initialized_ || (count && !rows)) { return Status::Invalid; }
    if(count > members_.size()) { return Status::Resource; }
    NativeSnapshot native;
    if(!snapshot(view, native)) { return Status::Stale; }
    for(std::size_t i = 0; i < count; ++i) {
        Handle handle = 0;
        if(!marker(native, rows[i], handle)) { return Status::Missing; }
        const auto entry = table.find_handle(handle);
        if(entry == absent) { return Status::Missing; }
        const auto &owner = table.entries_[entry];
        members_[i] = {rows[i], handle, owner.record.token, owner.version};
        const auto mask = seen_rows_.size() - 1;
        auto slot = handle_hash(rows[i]) & mask;
        while(seen_rows_[slot].stamp == stamp_) {
            if(members_[seen_rows_[slot].member].row == rows[i]) { return Status::Duplicate; }
            slot = (slot + 1) & mask;
        }
        seen_rows_[slot] = {stamp_, i};
        slot = hash(owner.record.token) & mask;
        while(seen_tokens_[slot].stamp == stamp_) {
            if(members_[seen_tokens_[slot].member].token == owner.record.token) { return Status::Duplicate; }
            slot = (slot + 1) & mask;
        }
        seen_tokens_[slot] = {stamp_, i};
    }
    table_ = &table; view_ = view; prepared_native_ = native; count_ = count;
    prepared_ = true;
    return Status::Ready;
}
bool Binding::validate(NativeSnapshot &native) const
{
    if(!prepared_ || exhausted_ || !table_) { return false; }
    if(!snapshot(view_, native)) { return false; }
    if(native.marker_base != prepared_native_.marker_base ||
       native.marker_stride != prepared_native_.marker_stride ||
       native.particle_base != prepared_native_.particle_base ||
       native.particle_stride != prepared_native_.particle_stride ||
       native.cell_base != prepared_native_.cell_base ||
       native.cell_stride != prepared_native_.cell_stride) { return false; }
    for(std::size_t i = 0; i < count_; ++i) {
        const auto &member = members_[i];
        Handle handle = 0;
        if(!marker(native, member.row, handle) || handle != member.handle) { return false; }
        const auto entry = table_->find_handle(handle);
        if(entry == absent || table_->entries_[entry].version != member.version ||
           table_->entries_[entry].record.token != member.token) { return false; }
    }
    return true;
}
bool Binding::valid() const
{
    NativeSnapshot native;
    return validate(native);
}
bool Binding::valid_for_cell_slots(std::size_t minimum) const
{
    NativeSnapshot native;
    return validate(native) && native.cell_slots >= minimum;
}
bool Binding::matches_storage(const void *particle_base, std::size_t particle_stride,
                              std::size_t owned_rows, const void *cell_base,
                              std::size_t cell_stride, std::size_t cell_slots) const
{
    NativeSnapshot native;
    if(!validate(native)) { return false; }
    if((owned_rows && (!particle_base || !particle_stride)) ||
       (cell_slots && (!cell_base || !cell_stride))) { return false; }
    return particle_base == prepared_native_.particle_base &&
           particle_stride == prepared_native_.particle_stride &&
           owned_rows == native.owned_rows &&
           cell_base == prepared_native_.cell_base &&
           cell_stride == prepared_native_.cell_stride &&
           cell_slots == native.cell_slots;
}
std::size_t Binding::row(std::size_t i) const { return i < count_ ? members_[i].row : absent; }
Token Binding::token(std::size_t i) const { return i < count_ ? members_[i].token : Token{}; }
Status Binding::apply(ApplyFn apply, void *context) const
{
    if(!apply) { return Status::Invalid; }
    if(!valid()) { return Status::Stale; }
    for(std::size_t i = 0; i < count_; ++i) { apply(members_[i].row, i, context); }
    return Status::Ready;
}
} // namespace ml_owner
#endif
