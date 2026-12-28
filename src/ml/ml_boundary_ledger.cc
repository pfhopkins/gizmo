#include "ml_boundary_ledger.h"

#ifdef ML_NEURAL_POTENTIAL

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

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
