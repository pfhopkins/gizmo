#ifndef GIZMO_ML_ENGINE_FREEZE_H
#define GIZMO_ML_ENGINE_FREEZE_H

#include "ml_engine_schema.h"
#include <limits>
#include "ml_state_registry.h" // Kokkos-free execution identity only

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GIZMO_ML_FREEZE_INLINE __host__ __device__ inline
#elif defined(KOKKOS_INLINE_FUNCTION)
#define GIZMO_ML_FREEZE_INLINE KOKKOS_INLINE_FUNCTION
#else
#define GIZMO_ML_FREEZE_INLINE inline
#endif

// Detached observations only. Engine 1 owns allocation, execution/event leases,
// idle admission and all stage transitions. These records are not native write
// authority and cannot establish source ownership from pointer accessibility.
namespace ml_freeze {
using ml_schema::Count;
using ml_schema::Span;
using ml_schema::Slice;
using ml_schema::Memory;
using ml_schema::Status;
using ml_schema::math::Tile;
using ml_schema::math::SortCursor;

struct GroupIdentity {Count producer=0, incarnation=0, issuer=0, root=0;};
struct ObservationIdentity {Count producer=0, occurrence_high=0, occurrence_low=0;};
struct Priority {Count primary=0, secondary=0;};
struct SelectionKey {Priority priority{}; ObservationIdentity observation{};};
enum class PartitionMode : std::uint32_t { LineageHash=0, TemporalBlock=1 };
struct FrozenRule {
    Count schema=0, units=0, context=0, group_namespace=0;
    Count operator_salt=0, priority_salt=0, version=0;
    Count rule_generation=0, sampling_epoch=0, catalog_generation=0;
    double holdout_fraction=0;
    PartitionMode partition_mode=PartitionMode::LineageHash;
    Count split_tick=0, gap_steps=4;
};
using Faults=std::uint32_t;
enum Fault : Faults {
    BadRule=1, BadSpan=2, StaleSource=4, ConflictingObservation=8,
    NonFinite=16, BadCatalog=32, ArithmeticOverflow=64, BadTile=128,
    Unprepared=256, Incomplete=512
};
// Faults belong to this exact attempt/source generation. They never disable an
// operator; fresh authenticated generations can start fresh attempts. Abandon
// preserves committed payload/model and retains leases until actual completion.
struct AttemptIdentity {
    Count logical_operator=0, shape_epoch=0, request=0, attempt=0;
    Count resource_generation=0, buffer_generation=0, source_generation=0;
    Count sampling_epoch=0, rule_generation=0, catalog_generation=0;
};
enum class EpochReason : std::uint32_t {
    Initial, GenuineOOD, SchemaChange, GroupAuthorityChange,
    TopologyAuthorityChange, RestartWithoutReservoir, HoldoutModeChange
};
struct EpochTransition {
    Count previous=0, next=0;
    EpochReason reason=EpochReason::Initial;
    // Existing Engine 1/2 decides genuine semantic dependency transitions,
    // never an ordinary domain/Peano/cache numbering change. New epochs discard old
    // reservoir candidates and reset cutoff. Epoch counters never reseed the
    // group hash; HoldoutModeChange is an explicit caller-owned cold transition.
};

GIZMO_ML_FREEZE_INLINE bool equal(GroupIdentity a,GroupIdentity b)
{return a.producer==b.producer && a.incarnation==b.incarnation && a.issuer==b.issuer && a.root==b.root;}
GIZMO_ML_FREEZE_INLINE bool equal(ObservationIdentity a,ObservationIdentity b)
{return a.producer==b.producer && a.occurrence_high==b.occurrence_high && a.occurrence_low==b.occurrence_low;}
GIZMO_ML_FREEZE_INLINE bool less(GroupIdentity a,GroupIdentity b)
{
    if(a.producer!=b.producer) {return a.producer<b.producer;}
    if(a.incarnation!=b.incarnation) {return a.incarnation<b.incarnation;}
    if(a.issuer!=b.issuer) {return a.issuer<b.issuer;}
    return a.root<b.root;
}
GIZMO_ML_FREEZE_INLINE bool less(ObservationIdentity a,ObservationIdentity b)
{
    if(a.producer!=b.producer) {return a.producer<b.producer;}
    if(a.occurrence_high!=b.occurrence_high) {return a.occurrence_high<b.occurrence_high;}
    return a.occurrence_low<b.occurrence_low;
}
GIZMO_ML_FREEZE_INLINE bool less(Priority a,Priority b)
{return a.primary!=b.primary ? a.primary<b.primary : a.secondary<b.secondary;}
GIZMO_ML_FREEZE_INLINE bool equal(Priority a,Priority b)
{return a.primary==b.primary && a.secondary==b.secondary;}
GIZMO_ML_FREEZE_INLINE bool less(SelectionKey a,SelectionKey b)
{return equal(a.priority,b.priority) ? less(a.observation,b.observation) : less(a.priority,b.priority);}
GIZMO_ML_FREEZE_INLINE Count value_bits(const double *value)
{
    Count result=0;
    const auto *bytes=reinterpret_cast<const unsigned char *>(value);
    for(unsigned i=0;i<8;++i) {result|=Count(bytes[i])<<(8*i);}
    return result;
}
GIZMO_ML_FREEZE_INLINE bool valid(FrozenRule r)
{
    const bool lineage=r.partition_mode==PartitionMode::LineageHash;
    const bool mode=(r.version==1 && lineage) ||
        (r.version==2 && (lineage || r.partition_mode==PartitionMode::TemporalBlock));
    return r.schema && r.units && r.context && r.group_namespace && mode &&
        r.rule_generation && r.sampling_epoch && r.catalog_generation &&
        (value_bits(&r.holdout_fraction)&UINT64_C(0x7ff0000000000000))!=UINT64_C(0x7ff0000000000000) &&
        r.holdout_fraction>=0 && r.holdout_fraction<=1;
}
// Partition policy excludes the monotone temporal cursor. Epoch, priority,
// catalog and publication counters never reseed group membership. Compare full
// fields, not hashes; TemporalBlock row classification separately uses split_tick.
GIZMO_ML_FREEZE_INLINE bool same_partition_rule(FrozenRule a,FrozenRule b)
{
    return a.schema==b.schema && a.units==b.units && a.context==b.context &&
        a.group_namespace==b.group_namespace && a.operator_salt==b.operator_salt &&
        a.version==b.version && value_bits(&a.holdout_fraction)==value_bits(&b.holdout_fraction) &&
        a.partition_mode==b.partition_mode && a.gap_steps==b.gap_steps;
}
GIZMO_ML_FREEZE_INLINE bool same_sampling_rule(FrozenRule a,FrozenRule b)
{
    return same_partition_rule(a,b) && a.priority_salt==b.priority_salt &&
        a.sampling_epoch==b.sampling_epoch && a.catalog_generation==b.catalog_generation;
}
GIZMO_ML_FREEZE_INLINE bool same_rule_publication(FrozenRule a,FrozenRule b)
{return same_sampling_rule(a,b) && a.rule_generation==b.rule_generation && a.split_tick==b.split_tick;}
GIZMO_ML_FREEZE_INLINE bool equal(FrozenRule a,FrozenRule b)
{return same_rule_publication(a,b);}
// Continuation of one semantic/sampling epoch, not permission to discard/reset
// one. Each held pool still authenticates its OWN exact rule publication.
GIZMO_ML_FREEZE_INLINE bool valid_successor(FrozenRule previous,FrozenRule next)
{
    return valid(previous) && valid(next) && same_sampling_rule(previous,next) &&
        (next.partition_mode!=PartitionMode::TemporalBlock || next.split_tick>=previous.split_tick);
}
GIZMO_ML_FREEZE_INLINE Count hash_word(Count h,Count value)
{for(unsigned b=0;b<8;++b) {h=(h^((value>>(8*b))&255))*UINT64_C(1099511628211);} return h;}
GIZMO_ML_FREEZE_INLINE Count mix(Count value)
{
    value^=value>>30; value*=UINT64_C(0xbf58476d1ce4e5b9);
    value^=value>>27; value*=UINT64_C(0x94d049bb133111eb); return value^(value>>31);
}
GIZMO_ML_FREEZE_INLINE Count rule_seed(Count domain,FrozenRule r,Count salt)
{
    Count h=hash_word(UINT64_C(14695981039346656037),domain);
    h=hash_word(h,r.schema); h=hash_word(h,r.units); h=hash_word(h,r.context);
    return hash_word(hash_word(h,r.version),salt);
}
// Producer and FREEZE use these SAME primitives. The producer mints stable
// occurrences; a scientific label, physical owner token or current row is not
// an observation identity. Correlated histories need a real portable group.
GIZMO_ML_FREEZE_INLINE Faults partition_group(FrozenRule r,GroupIdentity group,bool &holdout)
{
    // A group alone has no interval: TemporalBlock callers use classify_row.
    if(!valid(r) || r.partition_mode!=PartitionMode::LineageHash) {return BadRule;}
    Count h=hash_word(rule_seed(UINT64_C(0x47524f55505f5631),r,r.operator_salt),r.group_namespace);
    h=hash_word(h,group.producer); h=hash_word(h,group.incarnation);
    h=hash_word(h,group.issuer); h=hash_word(h,group.root);
    holdout=double(mix(h)>>11)*(1.0/9007199254740992.0)<r.holdout_fraction;
    return 0;
}
GIZMO_ML_FREEZE_INLINE Faults observation_priority(FrozenRule r,ObservationIdentity observation,Priority &out)
{
    if(!valid(r)) {return BadRule;}
    Count h=rule_seed(UINT64_C(0x5052494f52495459),r,r.priority_salt);
    h=hash_word(h,observation.producer); h=hash_word(h,observation.occurrence_high);
    h=hash_word(h,observation.occurrence_low);
    out={mix(h),mix(hash_word(h,UINT64_C(0x5345434f4e444152)))}; return 0;
}
enum class CutoffMode : std::uint32_t { AdmitAll, AtMost, AdmitNone };
struct Cutoff {SelectionKey maximum{}; CutoffMode mode=CutoffMode::AdmitAll;};
GIZMO_ML_FREEZE_INLINE bool valid(Cutoff cutoff)
{return cutoff.mode==CutoffMode::AdmitAll || cutoff.mode==CutoffMode::AtMost || cutoff.mode==CutoffMode::AdmitNone;}
GIZMO_ML_FREEZE_INLINE bool admits(Cutoff cutoff,SelectionKey key)
{
    // Equality admits repeated delivery of the boundary occurrence. Only the
    // full priority+identity total order can exclude a strictly worse key.
    return cutoff.mode==CutoffMode::AdmitAll ||
        (cutoff.mode==CutoffMode::AtMost && !less(cutoff.maximum,key));
}
GIZMO_ML_FREEZE_INLINE Cutoff least_restrictive(Cutoff a,Cutoff b)
{
    if(!valid(a) || !valid(b)) {return {};}
    if(a.mode==CutoffMode::AdmitAll || b.mode==CutoffMode::AdmitAll) {return {};}
    if(a.mode==CutoffMode::AdmitNone) {return b;}
    if(b.mode==CutoffMode::AdmitNone) {return a;}
    return less(a.maximum,b.maximum) ? b : a;
}
struct CutoffPublication {FrozenRule rule{}; Count cutoff_generation=0; Cutoff cutoff{};};
GIZMO_ML_FREEZE_INLINE bool valid_cutoff(CutoffPublication cutoff,FrozenRule current)
{
    return valid(current) && valid(cutoff.rule) && cutoff.cutoff_generation &&
        same_rule_publication(cutoff.rule,current) &&
        valid(cutoff.cutoff);
}
GIZMO_ML_FREEZE_INLINE bool producer_admits(CutoffPublication cutoff,FrozenRule current,SelectionKey key)
{return !valid_cutoff(cutoff,current) || admits(cutoff.cutoff,key);}
GIZMO_ML_FREEZE_INLINE bool no_more_restrictive(Cutoff candidate,Cutoff current)
{
    if(!valid(candidate) || !valid(current)) {return false;}
    if(candidate.mode==CutoffMode::AdmitAll || current.mode==CutoffMode::AdmitNone) {return true;}
    if(candidate.mode==CutoffMode::AdmitNone || current.mode==CutoffMode::AdmitAll) {return false;}
    return !less(candidate.maximum,current.maximum);
}

enum RowFlag : std::uint32_t { NewOffer=1, Eligible=2, Holdout=4 };
struct RowMeta {
    ObservationIdentity observation{};
    GroupIdentity group{};
    Priority priority{};
    // pool/row are ephemeral ingestion addresses, never persisted authority.
    // Each source rule_generation authenticates against THAT pool's rule.
    Count route=0, pool=0, row=0, rule_generation=0;
    std::uint32_t flags=0;
    Count ti_begin=0, dti=0;
    double weight=1.0;
};
GIZMO_ML_FREEZE_INLINE SelectionKey selection_key(const RowMeta &row)
{return {row.priority,row.observation};}
// Shared producer/FREEZE classification. Errors preserve both outputs. The
// producer's scientific eligibility is never inferred from an admissible time.
GIZMO_ML_FREEZE_INLINE Faults classify_row(FrozenRule rule,const RowMeta &row,bool &eligible,bool &holdout)
{
    if(!valid(rule)) {return BadRule;}
    // Test IEEE sign/nonzero/finite bits without an FP comparison: positive
    // subnormals remain valid even when the caller's arithmetic flushes them.
    const Count weight=value_bits(&row.weight);
    if((weight&UINT64_C(0x8000000000000000)) || !(weight&UINT64_C(0x7fffffffffffffff)) ||
       (weight&UINT64_C(0x7ff0000000000000))==UINT64_C(0x7ff0000000000000)) {return NonFinite;}
    bool next_eligible=(row.flags&Eligible)!=0,next_holdout=false;
    if(rule.partition_mode==PartitionMode::LineageHash) {
        const auto faults=partition_group(rule,row.group,next_holdout);
        if(faults) {return faults;}
    } else {
        bool train=false;
        // Both classes require an actually representable completed interval.
        // Overflow/zero duration and gap rows are ordinary ineligible rows.
        if(row.dti && row.ti_begin<=UINT64_MAX-row.dti) {
            train=row.ti_begin+row.dti<=rule.split_tick;
            if(!train && rule.gap_steps<=(UINT64_MAX-rule.split_tick)/row.dti) {
                next_holdout=row.ti_begin>=rule.split_tick+rule.gap_steps*row.dti;
            }
        }
        next_eligible=next_eligible && (train || next_holdout);
    }
    eligible=next_eligible; holdout=next_holdout; return 0;
}
// Metadata conflict is independent of payload comparison and must be checked
// in GLOBAL identity order before any stratum-primary selection order.
GIZMO_ML_FREEZE_INLINE bool same_observation_metadata(const RowMeta &a,const RowMeta &b)
{
    // Applied cutoff generations authenticate each source independently; they
    // are receipt provenance, not immutable scientific observation content.
    // Times are explicit content; weight is sampling provenance of the chosen
    // replay representative and deliberately does not create a conflict.
    return equal(a.observation,b.observation) && equal(a.group,b.group) && a.route==b.route &&
        ((a.flags^b.flags)&(Eligible|Holdout))==0 && a.ti_begin==b.ti_begin && a.dti==b.dti;
}
enum class Order : std::uint32_t { Observation, Selection, Group };
struct RowIndexLess {
    const RowMeta *rows=nullptr;
    Order order=Order::Observation;
    GIZMO_ML_FREEZE_INLINE bool operator()(Count a,Count b) const
    {
        const auto &x=rows[a],&y=rows[b];
        if(order==Order::Observation) {
            if(!equal(x.observation,y.observation)) {return less(x.observation,y.observation);}
            // NEW delivery blocks stay contiguous even with arbitrary shards,
            // so their unique representative is not lost behind an OLD copy.
            // Delivery provenance never enters the selection priority.
            return (x.flags&NewOffer) && !(y.flags&NewOffer);
        }
        if(order==Order::Group) {
            if(!equal(x.group,y.group)) {return less(x.group,y.group);}
            const bool xh=(x.flags&Holdout)!=0,yh=(y.flags&Holdout)!=0;
            if(xh!=yh) {return xh<yh;}
            if(x.route!=y.route) {return x.route<y.route;}
            return less(selection_key(x),selection_key(y));
        }
        if(x.route!=y.route) {return x.route<y.route;}
        const bool xh=(x.flags&Holdout)!=0,yh=(y.flags&Holdout)!=0;
        if(xh!=yh) {return xh<yh;}
        return less(selection_key(x),selection_key(y));
    }
};
GIZMO_ML_FREEZE_INLINE ml_schema::math::StatisticsFaults merge_indices_tile(
    const Count *source,Count *destination,Count count,Count width,Tile tile,RowIndexLess less_rows)
{return ml_schema::math::merge_rank_tile(source,destination,count,width,tile,less_rows);}
struct PayloadComparison {Count compared=0; bool equal=true; Faults faults=0;};
GIZMO_ML_FREEZE_INLINE PayloadComparison compare_payload_tile(const double *a,const double *b,Count columns,Tile tile)
{
    if(!ml_schema::math::valid_tile(tile,columns) || (tile.begin!=tile.end && (!a || !b))) {return {0,false,BadTile};}
    bool same=true;
    for(Count c=tile.begin;c<tile.end;++c) {same=bool(same & (value_bits(a+c)==value_bits(b+c)));}
    return {tile.end-tile.begin,same,0};
}

struct CatalogEntry {
    Count identity_begin=0, identity_words=0, train_quota=0, holdout_quota=0;
    Cutoff train_cutoff{}, holdout_cutoff{};
};
// raw/invalid/eligible count deliveries, including replays. observations/groups
// count exact unique eligible identities within the explicitly reported scope.
struct CountSummary {Count raw=0, invalid=0, eligible=0, observations=0, groups=0;};
enum class CountScope : std::uint32_t { RankLocal };
struct ReductionState {CountSummary offered{}, selection_union{}, retained{}; Faults faults=0;};
struct HashState {Count hash=0, next_column=0; Faults faults=0;};
struct PoolControl {
    const double *values=nullptr;
    const RowMeta *metadata=nullptr;
    Count rows=0, row_stride=0, columns=0, value_elements=0, metadata_count=0;
    Count source_identity=0, resource_generation=0, buffer_generation=0, source_generation=0;
    Count schema=0, units=0, context=0, topology_epoch=0; // own historical stamp, not request's latest topology
    FrozenRule rule{}; // full source rule, including its own publication generation
    std::uint32_t flags=0;
};
struct PoolDescriptor {
    const PoolControl *control=nullptr; // independent backend-readable producer control
    PoolControl expected{};
    Count destination_begin=0; // canonical contiguous UNION row interval
};
// Metadata describing detached resources is not a lifetime lease. Engine 1
// retains actual immutable source and output owners/events through completion.
enum class Phase : std::uint32_t { Empty, Identity, Compare, Selection, Group, Gather, Finished };
enum class Primitive : std::uint32_t {
    ClearRows, CheckPools, InitCatalog, CatalogWords, CatalogPrefix, CheckCatalog,
    ClearCounts, Ingest, Finite, SortObservation, Deduplicate, Compare,
    SortSelection, UniquePrefix, Select, SelectedPrefix, Destinations,
    SortGroup, ActivePrefix, CountGroups, CountRows, Gather, SealPools, Seal, Finished
};
struct Cursor {
    AttemptIdentity identity{};
    Phase phase=Phase::Empty;
    Count row_begin=0, row_end=0, column_begin=0, column_end=0, reduction_tile=0;
    SortCursor sort{};
    Primitive next=Primitive::ClearRows;
    Count next_row=0, next_column=0, tile_end=0, width=0, scope=0;
    Count command=0;
    bool prefix_first=true, accepted=false, cancelled=false;
};
struct Control {
    AttemptIdentity identity{}; FrozenRule rule{}; Count rows=0; std::uint32_t flags=0;
    void *arena=nullptr; Count arena_bytes=0, execution_instance=0, topology_epoch=0;
    const PoolDescriptor *pools=nullptr; Count pool_count=0;
    const CatalogEntry *catalog=nullptr; const Count *catalog_words=nullptr;
    Count strata=0, catalog_word_count=0, columns=0;
    double *successor_values=nullptr; RowMeta *successor_metadata=nullptr;
    Count successor_capacity=0, successor_elements=0;
};
struct Completion {
    AttemptIdentity identity{}; Faults faults=0; std::uint32_t complete=0;
    CountScope scope=CountScope::RankLocal;
    Count selected=0, train=0, holdout=0;
    bool cancelled=false;
    bool sealed=false; // dataset adoption requires sealed+complete, no faults/cancel
};
struct AuxSpec {
    Count candidates=0, retained=0, stride=0, strata=0, pools=0, reductions=0, catalog_words=0;
    bool device_backend=false, chained_hash=false;
};
struct AuxLayout {
    AuxSpec spec{};
    Count rows=0, summary_entries=0, backend_bytes=0, required_alignment=1;
    Slice<RowMeta> candidates{}, retained[2]{}; // candidates spans N=NEW capacity+retained capacity
    Slice<Count> indices[2]{}, flags[4]{}, ranks[3]{};
    Slice<ReductionState> reductions{};
    Slice<PoolDescriptor> pools{};
    Slice<CatalogEntry> catalog{};
    Slice<Count> catalog_words{};
    Slice<CountSummary> summaries[3]{}; // new offers, selection union, retained
    Slice<HashState> hashes{};
    Slice<Cursor> cursor{};
    Slice<Control> control{};
    Slice<Completion> completion{};
    Memory memory{};
    // Numeric retained A/B payloads are external model-slot views: each retained*stride
    // doubles, charged once there. Producer pool/pending payloads and independent
    // controls remain external leased allocations, charged by their owners.
};
// Host preparation only. Exact requested bytes, excluding allocator overhead.
// No device/native pointee is read; failure preserves destination.
Status build_aux_layout(const AuxSpec &,AuxLayout &);
// Prepared HOST catalog metadata only: bounds/quota accounting, not proof of
// directory uniqueness, producer authority, execution readiness or a lease.
Status validate_catalog_extents(Span<const CatalogEntry>,Count identity_words,Count retained_capacity,Count &quota_sum);

// Prepared backend addresses only; bind_aux does checked host address arithmetic
// without touching pointees. All pointers/controls are pinned by Engine1's
// existing resource leases. The independent authority lives outside this arena.
struct Workspace {
    AuxLayout layout{}; void *arena=nullptr;
    Span<RowMeta> rows{}, retained[2]{};
    Span<Count> indices[2]{}, flags[4]{}, ranks[3]{};
    Span<PoolDescriptor> pools{};
    Span<CatalogEntry> catalog{}; Span<Count> catalog_words{};
    Span<CountSummary> summaries[3]{};
    Cursor *cursor=nullptr; Control *control=nullptr; Completion *completion=nullptr;
};
Status bind_aux(const AuxLayout &,void *arena,Count bytes,Workspace &);
struct Submission {
    Workspace workspace{};
    const Control *authority=nullptr; // independent current Engine1 publication
    Control expected{};
};
struct Pass {
    Primitive primitive=Primitive::ClearRows;
    Tile rows{}, columns{};
    Count width=0; // sort merge width; prefix 0 initializes, then 1,2,4,...
    Count scope=0; // ActivePrefix/CountGroups: NEW=0, UNION=1, RETAINED=2
};
constexpr std::uint32_t pool_ready=1, pool_new=2, attempt_ready=1;

// Scalar planning metadata, never source/device execution authority. Actual
// rows/pools can be smaller than their prepared capacities; catalog and column
// counts must match the existing prepared Control/layout contract.
struct CursorParams {
    Count rows=0, columns=0, pools=0, strata=0, catalog_words=0, summary_entries=0;
};
GIZMO_ML_FREEZE_INLINE CursorParams cursor_params(const Control &control,const AuxLayout &layout) noexcept
{return {control.rows,control.columns,control.pool_count,control.strata,control.catalog_word_count,layout.summary_entries};}

namespace cursor_detail {
GIZMO_ML_FREEZE_INLINE bool rectangular(Primitive p) noexcept
{return p==Primitive::Finite || p==Primitive::Compare || p==Primitive::Gather;}
GIZMO_ML_FREEZE_INLINE bool sorting(Primitive p) noexcept
{return p==Primitive::SortObservation || p==Primitive::SortSelection || p==Primitive::SortGroup;}
GIZMO_ML_FREEZE_INLINE bool prefix(Primitive p) noexcept
{return p==Primitive::UniquePrefix || p==Primitive::SelectedPrefix || p==Primitive::ActivePrefix;}
// Field copies only: no second transition table and no authority/diagnostic
// overwrite. In particular, cancellation and a newer identity are not copied.
GIZMO_ML_FREEZE_INLINE void copy_progress(Cursor &to,const Cursor &from) noexcept
{
    to.next=from.next; to.next_row=from.next_row; to.next_column=from.next_column;
    to.tile_end=from.tile_end; to.sort=from.sort; to.width=from.width;
    to.scope=from.scope; to.prefix_first=from.prefix_first;
}
}

GIZMO_ML_FREEZE_INLINE Count pass_extent(const CursorParams &p,Primitive primitive) noexcept
{
    if(primitive==Primitive::CheckPools || primitive==Primitive::SealPools) {return p.pools;}
    if(primitive==Primitive::InitCatalog || primitive==Primitive::CatalogPrefix || primitive==Primitive::CheckCatalog) {return p.strata;}
    if(primitive==Primitive::CatalogWords) {return p.catalog_words;}
    if(primitive==Primitive::ClearCounts) {return p.summary_entries;}
    if(primitive==Primitive::Seal) {return 1;}
    if(primitive==Primitive::Finished) {return 0;} // not submit-able; rejected before dispatch
    return p.rows;
}

// Same structural admission before payload work and before planner progress.
// This reads scalar metadata only and never grants source/device authority.
GIZMO_ML_FREEZE_INLINE Faults admit_pass(const CursorParams &p,const Cursor &cursor,Pass pass) noexcept
{
    if(p.strata>(UINT64_MAX-2)/2) {return ArithmeticOverflow;}
    if(p.summary_entries!=2*p.strata+2) {return BadSpan;}
    if(static_cast<std::uint32_t>(pass.primitive)>static_cast<std::uint32_t>(Primitive::Seal)) {return BadTile|Incomplete;}
    const Count extent=pass_extent(p,pass.primitive);
    if(cursor.next!=pass.primitive || pass.rows.begin!=cursor.next_row ||
       pass.rows.end<pass.rows.begin || pass.rows.end>extent ||
       (pass.rows.begin==pass.rows.end && extent) ||
       ((pass.primitive==Primitive::ActivePrefix || pass.primitive==Primitive::CountGroups) &&
        (pass.scope!=cursor.scope || cursor.scope>2))) {return BadTile|Incomplete;}
    if(cursor_detail::rectangular(pass.primitive)) {
        if(pass.columns.begin!=cursor.next_column || pass.columns.end<pass.columns.begin ||
           pass.columns.end>p.columns || (pass.columns.begin==pass.columns.end && p.columns) ||
           (cursor.next_column && cursor.tile_end!=pass.rows.end)) {return BadTile|Incomplete;}
        const Count rows=pass.rows.end-pass.rows.begin,columns=pass.columns.end-pass.columns.begin;
        if(columns && rows>UINT64_MAX/columns) {return ArithmeticOverflow;}
    } else if(pass.columns.begin || pass.columns.end) {return BadTile;}
    if(cursor_detail::sorting(pass.primitive) &&
       (pass.width!=cursor.sort.width || cursor.sort.count!=p.rows || cursor.sort.next!=cursor.next_row)) {return BadTile|Incomplete;}
    if(cursor_detail::prefix(pass.primitive) || pass.primitive==Primitive::CatalogPrefix) {
        const Count n=pass.primitive==Primitive::CatalogPrefix ? p.strata : p.rows;
        if(pass.width!=cursor.width || (pass.primitive==Primitive::CatalogPrefix && !pass.width) ||
           (pass.width && n>1 && pass.width>=n) ||
           (cursor_detail::prefix(pass.primitive) && n<=1 && pass.width)) {return BadTile|Incomplete;}
    }
    return 0;
}

// ONE deterministic transition for host planning and device completion. Zero
// means structural progress only, never permission to seal/adopt a dataset.
// On failure the supplied Cursor is unchanged. No pointee reads or launches.
GIZMO_ML_FREEZE_INLINE Faults advance_pass_cursor(const CursorParams &p,Cursor &cursor,Pass pass) noexcept
{
    const Faults faults=admit_pass(p,cursor,pass);
    if(faults) {return faults;}
    const Count extent=pass_extent(p,pass.primitive);
    Cursor next=cursor;
    if(cursor_detail::rectangular(pass.primitive)) {
        if(!next.next_column) {next.tile_end=pass.rows.end;}
        next.next_column=pass.columns.end;
        if(next.next_column<p.columns) {cursor_detail::copy_progress(cursor,next); return 0;}
        next.next_column=0; next.tile_end=0;
    }
    next.next_row=pass.rows.end;
    if(cursor_detail::sorting(pass.primitive)) {
        if(p.rows>1) {
            if(ml_schema::math::advance_sort(next.sort,pass.rows)) {return BadTile;}
            next.next_row=next.sort.next;
            if(!next.sort.finished) {cursor_detail::copy_progress(cursor,next); return 0;}
        } else if(next.next_row<p.rows) {cursor_detail::copy_progress(cursor,next); return 0;}
        next.next_row=0;
        next.next=pass.primitive==Primitive::SortObservation ? Primitive::Deduplicate :
            pass.primitive==Primitive::SortSelection ? Primitive::UniquePrefix : Primitive::ActivePrefix;
        next.width=0; next.prefix_first=true; next.scope=0;
        cursor_detail::copy_progress(cursor,next); return 0;
    }
    if(next.next_row<extent) {cursor_detail::copy_progress(cursor,next); return 0;}
    next.next_row=0;
    if(pass.primitive==Primitive::CatalogPrefix || cursor_detail::prefix(pass.primitive)) {
        const Count n=pass.primitive==Primitive::CatalogPrefix ? p.strata : p.rows;
        if(!pass.width) {
            next.prefix_first=true;
            if(n>1) {next.width=1; cursor_detail::copy_progress(cursor,next); return 0;}
        } else {
            next.prefix_first=!next.prefix_first;
            if(n>1 && pass.width<n-pass.width) {
                next.width=pass.width+pass.width; cursor_detail::copy_progress(cursor,next); return 0;
            }
        }
        next.width=0;
        next.next=pass.primitive==Primitive::CatalogPrefix ? Primitive::CheckCatalog :
            pass.primitive==Primitive::UniquePrefix ? Primitive::Select :
            pass.primitive==Primitive::SelectedPrefix ? Primitive::Destinations : Primitive::CountGroups;
        cursor_detail::copy_progress(cursor,next); return 0;
    }
    switch(pass.primitive) {
    case Primitive::ClearRows: next.next=Primitive::CheckPools; break;
    case Primitive::CheckPools: next.next=Primitive::InitCatalog; break;
    case Primitive::InitCatalog: next.next=Primitive::CatalogWords; break;
    case Primitive::CatalogWords: next.next=Primitive::CatalogPrefix; next.width=1; next.prefix_first=true; break;
    case Primitive::CheckCatalog: next.next=Primitive::ClearCounts; break;
    case Primitive::ClearCounts: next.next=Primitive::Ingest; break;
    case Primitive::Ingest: next.next=Primitive::Finite; break;
    case Primitive::Finite: next.next=Primitive::SortObservation; next.sort=ml_schema::math::begin_sort(p.rows); break;
    case Primitive::Deduplicate: next.next=Primitive::Compare; break;
    case Primitive::Compare: next.next=Primitive::SortSelection; next.sort=ml_schema::math::begin_sort(p.rows); break;
    case Primitive::Select: next.next=Primitive::SelectedPrefix; next.width=0; next.prefix_first=true; break;
    case Primitive::Destinations: next.next=Primitive::SortGroup; next.sort=ml_schema::math::begin_sort(p.rows); break;
    case Primitive::CountGroups:
        if(next.scope<2) {++next.scope; next.next=Primitive::ActivePrefix; next.width=0; next.prefix_first=true;}
        else {next.next=Primitive::CountRows;}
        break;
    case Primitive::CountRows: next.next=Primitive::Gather; break;
    case Primitive::Gather: next.next=Primitive::SealPools; break;
    case Primitive::SealPools: next.next=Primitive::Seal; break;
    case Primitive::Seal: next.next=Primitive::Finished; break;
    default: return BadTile|Incomplete;
    }
    cursor_detail::copy_progress(cursor,next); return 0;
}
#ifdef ML_NEURAL_POTENTIAL
// EXCLUSIVE startup/idle resource preparation only: no live users of this arena.
// Initializes ONLY cursor/control/completion on the supplied execution instance.
// Caller observes its existing preparation event before another stream uses it.
// Zero watermark is allowed only for the first-ever resource of this logical
// slot. Engine1 persists its attempt highwater across growth/release/recreation.
Status prepare_workspace(ml_state::DeviceExecutionRef,const Workspace &,Count durable_attempt_watermark);
template<class Exec> Status prepare_workspace(const Exec &exec,const Workspace &w,Count watermark)
{return prepare_workspace(ml_state::device_execution_ref(exec),w,watermark);}
// These enqueue only the caller-issued primitive. No allocations/events/fences,
// progress loop, stage dispatcher or host source/payload reads. Engine1 alone
// chooses tiles and observes its existing event before consuming Completion.
// Attempt numbers strictly increase on reuse of the SAME initialized arena.
// prepare_workspace establishes cursor/control/completion before first use.
// Late older commands
// cannot overwrite a newer attempt's status. Source generations/topology are
// authenticated per held pool, not equated to the aggregate request stamps.
// All source/output/authority owners and immutable input directories stay pinned.
// Finish preparing the pool/catalog/word directories before begin on the
// actual execution ordering. Never republish a held control in place while
// these kernels read it; use the caller's ordered immutable generations.
// Adoption requires sealed && complete && !cancelled && faults==0 and exact ID.
// After the caller's completion event, an identity mismatch means this stale
// submission was rejected; it is not a reason to wait for a new receipt.
Status begin(ml_state::DeviceExecutionRef,const Submission &);
Status enqueue(ml_state::DeviceExecutionRef,const Submission &,Pass);
Status cancel(ml_state::DeviceExecutionRef,const Submission &);
template<class Exec> Status begin(const Exec &exec,const Submission &s)
{return begin(ml_state::device_execution_ref(exec),s);}
template<class Exec> Status enqueue(const Exec &exec,const Submission &s,Pass p)
{return enqueue(ml_state::device_execution_ref(exec),s,p);}
template<class Exec> Status cancel(const Exec &exec,const Submission &s)
{return cancel(ml_state::device_execution_ref(exec),s);}
#endif

static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559,"payload comparison requires binary64");
} // namespace ml_freeze
#undef GIZMO_ML_FREEZE_INLINE
#endif
