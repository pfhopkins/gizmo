#include "ml_owner_identity.h"
#ifdef ML_NEURAL_POTENTIAL
#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>

namespace ml_owner {
namespace {
constexpr std::size_t absent = std::numeric_limits<std::size_t>::max();
constexpr std::uint64_t last = std::numeric_limits<std::uint64_t>::max();
std::uint64_t hash(std::uint64_t x)
{
    x ^= x >> 30; x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27; x *= UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}
std::uint64_t hash(Token t) { return hash(t.incarnation) ^ hash(t.issuer + 1) ^ hash(t.serial + 2); }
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
void add_index(std::vector<std::size_t> &index, std::uint64_t key, std::size_t entry)
{
    std::size_t slot = key & (index.size() - 1);
    while(index[slot] != absent) { slot = (slot + 1) & (index.size() - 1); }
    index[slot] = entry;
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
    if(!capacity) {return true;}
    const std::size_t buckets = index_size(capacity);
    const auto limit = std::numeric_limits<std::size_t>::max();
    constexpr std::size_t row_bytes = sizeof(Entry) + sizeof(std::size_t);
    constexpr std::size_t bucket_bytes = 2 * sizeof(std::size_t);
    if(!buckets || capacity > limit / row_bytes || buckets > limit / bucket_bytes) {return false;}
    const std::size_t rows = capacity * row_bytes, indices = buckets * bucket_bytes;
    if(indices > limit - rows) {return false;}
    bytes = rows + indices;
    return true;
}

bool Table::transfer_scratch_size(std::size_t exports, std::size_t imports,
    std::size_t &ordinal_slots, std::size_t &result_slots,
    std::size_t &ordinal_bytes, std::size_t &result_bytes) noexcept
{
    ordinal_slots = result_slots = ordinal_bytes = result_bytes = 0;
    const auto count = std::max(exports, imports);
    if(!count) { return true; }
    const auto buckets = index_size(count);
    const auto limit = std::numeric_limits<std::size_t>::max();
    if(!buckets || buckets > limit / sizeof(std::size_t) ||
       imports > limit / sizeof(TransferImportResult)) { return false; }
    ordinal_slots = buckets;
    result_slots = imports;
    ordinal_bytes = buckets * sizeof(std::size_t);
    result_bytes = imports * sizeof(TransferImportResult);
    return true;
}

Status Table::apply_native_transfer(const TransferExport *exports, std::size_t export_count,
    const Record *imports, std::size_t import_count,
    TransferImportResult *outputs, std::size_t output_slots, TransferScratch scratch) noexcept
{
    if(!initialized_) { return Status::Invalid; }
    if(!export_count && !import_count) { return Status::Ready; }
    std::size_t buckets, results, ordinal_bytes, result_bytes;
    if(!transfer_scratch_size(export_count, import_count, buckets, results,
                              ordinal_bytes, result_bytes)) { return Status::Resource; }
    if(output_slots < import_count || scratch.ordinal_slots < buckets ||
       scratch.result_slots < results) { return Status::Resource; }

    // Validate even offset aliases before the first scratch write. Include vector
    // slack: no caller buffer may borrow any allocation owned by this Table.
    ByteRange ranges[10];
    if(!byte_range(exports, export_count, ranges[0]) ||
       !byte_range(imports, import_count, ranges[1]) ||
       !byte_range(outputs, import_count, ranges[2]) ||
       !byte_range(scratch.ordinals, buckets, ranges[3]) ||
       !byte_range(scratch.results, results, ranges[4]) ||
       !byte_range(this, std::size_t{1}, ranges[5]) ||
       !byte_range(entries_.data(), entries_.capacity(), ranges[6]) ||
       !byte_range(handles_.data(), handles_.capacity(), ranges[7]) ||
       !byte_range(tokens_.data(), tokens_.capacity(), ranges[8]) ||
       !byte_range(free_.data(), free_.capacity(), ranges[9])) { return Status::Invalid; }
    for(std::size_t i = 0; i < 10; ++i) {
        for(std::size_t j = 0; j < i; ++j) {
            if(overlaps(ranges[i], ranges[j])) { return Status::Invalid; }
        }
    }
    if(export_count > size_) { return Status::Missing; }
    if(export_count > absent - free_count_ || import_count > free_count_ + export_count) {
        return Status::Resource;
    }
    if(import_count > last || import_count > last - handle_watermark_ ||
       import_count > last - version_watermark_) { return Status::Exhausted; }

    std::fill_n(scratch.ordinals, buckets, absent);
    for(std::size_t j = 0; j < export_count; ++j) {
        const auto &claim = exports[j];
        const auto i = find_handle(claim.handle);
        if(i == absent) { return Status::Missing; }
        const auto &entry = entries_[i];
        if(entry.record.token != claim.record.token || entry.record.ancestry != claim.record.ancestry ||
           entry.version != claim.version) { return Status::Stale; }
        auto slot = hash(claim.handle) & (buckets - 1);
        std::size_t probes = 0;
        for(; probes < buckets; ++probes, slot = (slot + 1) & (buckets - 1)) {
            const auto prior = scratch.ordinals[slot];
            if(prior == absent) { scratch.ordinals[slot] = j; break; }
            if(exports[prior].handle == claim.handle) { return Status::Duplicate; }
        }
        if(probes == buckets) { return Status::Resource; }
    }
    std::fill_n(scratch.ordinals, buckets, absent);
    for(std::size_t j = 0; j < import_count; ++j) {
        const auto token = imports[j].token;
        if(!real(token)) { return Status::Invalid; }
        // A current local owner cannot be reimported, even when exported here.
        if(find_token(token) != absent) { return Status::Duplicate; }
        auto slot = hash(token) & (buckets - 1);
        std::size_t probes = 0;
        for(; probes < buckets; ++probes, slot = (slot + 1) & (buckets - 1)) {
            const auto prior = scratch.ordinals[slot];
            if(prior == absent) { scratch.ordinals[slot] = j; break; }
            if(imports[prior].token == token) { return Status::Duplicate; }
        }
        if(probes == buckets) { return Status::Resource; }
    }

    // No ordinary failure remains under exclusive native serialization. Reuse the
    // SSOT erase/insert operations; an invariant violation must not return a prefix.
    for(std::size_t j = 0; j < export_count; ++j) {
        if(retire(exports[j].handle) != Status::Ready) { std::terminate(); }
    }
    for(std::size_t j = 0; j < import_count; ++j) {
        Handle handle = 0;
        if(insert(imports[j], handle) != Status::Ready) { std::terminate(); }
        const auto i = find_handle(handle);
        if(i == absent) { std::terminate(); }
        scratch.results[j] = {handle, entries_[i].version};
    }
    for(std::size_t j = 0; j < import_count; ++j) { outputs[j] = scratch.results[j]; }
    return Status::Ready;
}

Status Table::reserve(std::size_t capacity)
{
    if(capacity <= entries_.size()) { return Status::Ready; }
    const std::size_t buckets = index_size(capacity);
    if(!buckets) { return Status::Resource; }
    try {
        std::vector<Entry> entries(capacity);
        std::copy(entries_.begin(), entries_.end(), entries.begin());
        std::vector<std::size_t> handles(buckets, absent), tokens(buckets, absent), free(capacity);
        std::size_t free_count = 0;
        for(std::size_t i = 0; i < capacity; ++i) {
            if(entries[i].live) {
                add_index(handles, hash(entries[i].handle), i);
                add_index(tokens, hash(entries[i].record.token), i);
            } else { free[free_count++] = i; }
        }
        entries_.swap(entries); handles_.swap(handles); tokens_.swap(tokens); free_.swap(free);
        free_count_ = free_count;
    } catch(const std::bad_alloc &) { return Status::Resource; }
      catch(const std::length_error &) { return Status::Resource; }
    return Status::Ready;
}

std::size_t Table::find_handle(Handle handle) const
{
    if(handle == 0 || handles_.empty()) { return absent; }
    std::size_t slot = hash(handle) & (handles_.size() - 1);
    for(std::size_t probes = 0; probes < handles_.size(); ++probes) {
        const auto i = handles_[slot];
        if(i == absent) { return absent; }
        if(i < entries_.size() && entries_[i].live && entries_[i].handle == handle) { return i; }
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
    const auto i = free_[--free_count_];
    entries_[i] = {++handle_watermark_, record, ++version_watermark_, true};
    add_index(handles_, hash(entries_[i].handle), i);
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
    if(status == Status::Ready) { record = next; }
    return status;
}
Status Table::import_owner(Record record, Handle &handle) { return insert(record, handle); }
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
    const auto i = find_handle(handle);
    if(i == absent) { return Status::Missing; }
    auto erase = [this, i](std::vector<std::size_t> &index, bool by_token) {
        const auto mask = index.size() - 1;
        auto key_of = [this, by_token](std::size_t entry) {
            return by_token ? hash(entries_[entry].record.token) : hash(entries_[entry].handle);
        };
        std::size_t hole = key_of(i) & mask;
        while(index[hole] != i) { hole = (hole + 1) & mask; }
        // Back-shift the probe cluster; long-running retire/import churn does not
        // accumulate tombstones or turn empty lookups into whole-table scans.
        for(std::size_t scan = (hole + 1) & mask; index[scan] != absent; scan = (scan + 1) & mask) {
            const auto home = key_of(index[scan]) & mask;
            if(((scan - home) & mask) >= ((scan - hole) & mask)) {
                index[hole] = index[scan];
                hole = scan;
            }
        }
        index[hole] = absent;
    };
    erase(handles_, false); erase(tokens_, true);
    entries_[i].live = false;
    free_[free_count_++] = i;
    --size_;
    return Status::Ready;
}
Status Table::set_ancestry(Handle handle, Ancestry ancestry)
{
    const auto i = find_handle(handle);
    if(i == absent) { return Status::Missing; }
    if(entries_[i].record.ancestry == ancestry) { return Status::Ready; }
    if(version_watermark_ == last) { return Status::Exhausted; }
    entries_[i].record.ancestry = ancestry;
    entries_[i].version = ++version_watermark_;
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
        auto slot = hash(rows[i]) & mask;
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
