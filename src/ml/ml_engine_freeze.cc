#include "ml_state_registry.h"
#ifdef ML_NEURAL_POTENTIAL
#include <Kokkos_Core.hpp>
#endif
#include "ml_engine_freeze.h"
#include <algorithm>
#include <limits>
#include <type_traits>
#include <utility>

namespace ml_freeze {
namespace {
bool add(Count a,Count b,Count &out)
{if(b>UINT64_MAX-a) {return false;} out=a+b; return true;}
bool multiply(Count a,Count b,Count &out)
{if(b && a>UINT64_MAX/b) {return false;} out=a*b; return true;}
struct Arena {Count bytes=0, alignment=1; bool valid=true;};
template<class T> Slice<T> take(Arena &arena,Count count)
{
    if(!count || !arena.valid) {return {};}
    arena.alignment=std::max(arena.alignment,Count(alignof(T)));
    const Count padding=(alignof(T)-arena.bytes%alignof(T))%alignof(T);
    Count bytes=0,offset=0,end=0;
    if(!add(arena.bytes,padding,offset) || !multiply(count,sizeof(T),bytes) || !add(offset,bytes,end)) {arena.valid=false; return {};}
    arena.bytes=end; return {offset,count};
}
template<class T> bool bind_slice(Slice<T> given,Slice<T> expected,std::uintptr_t address,Span<T> &out)
{
    if(given.byte_offset!=expected.byte_offset || given.count!=expected.count) {return false;}
    out={expected.count ? reinterpret_cast<T *>(address+expected.byte_offset) : nullptr,expected.count}; return true;
}
}
Status build_aux_layout(const AuxSpec &spec,AuxLayout &out)
{
    Count rows=0,bytes=0,entries=0;
    if(!add(spec.candidates,spec.retained,rows)) {return Status::Overflow;}
    if(rows && (!spec.stride || !spec.strata || !spec.pools)) {return Status::Invalid;}
    if(!multiply(spec.retained,spec.stride,bytes) || !multiply(bytes,sizeof(double),bytes) ||
       !multiply(spec.candidates,spec.stride,bytes) || !multiply(bytes,sizeof(double),bytes) ||
       !multiply(2,spec.strata,entries) || !add(entries,2,entries)) {return Status::Overflow;}
    AuxLayout next; next.spec=spec; next.rows=rows; next.summary_entries=entries;
    Arena arena;
    next.candidates=take<RowMeta>(arena,rows);
    for(auto &slice:next.retained) {slice=take<RowMeta>(arena,spec.retained);}
    for(auto &slice:next.indices) {slice=take<Count>(arena,rows);}
    for(auto &slice:next.flags) {slice=take<Count>(arena,rows);}
    for(auto &slice:next.ranks) {slice=take<Count>(arena,rows);}
    next.reductions=take<ReductionState>(arena,spec.reductions);
    next.pools=take<PoolDescriptor>(arena,spec.pools);
    next.catalog=take<CatalogEntry>(arena,spec.strata);
    next.catalog_words=take<Count>(arena,spec.catalog_words);
    for(auto &slice:next.summaries) {slice=take<CountSummary>(arena,entries);}
    if(spec.chained_hash) {next.hashes=take<HashState>(arena,rows);}
    next.cursor=take<Cursor>(arena,1); next.control=take<Control>(arena,1);
    next.completion=take<Completion>(arena,1);
    if(!arena.valid || arena.bytes>std::numeric_limits<std::size_t>::max()) {return Status::Overflow;}
    next.backend_bytes=arena.bytes; next.required_alignment=arena.alignment;
    if(spec.device_backend) {next.memory.device=arena.bytes;} else {next.memory.cpu=arena.bytes;}
    // One persistent submission contains the workspace/layout and expected
    // authority. Source owners and external A/B payloads are charged elsewhere.
    next.memory.host=sizeof(Submission); out=next; return Status::Ready;
}
Status validate_catalog_extents(Span<const CatalogEntry> catalog,Count identity_words,Count retained_capacity,Count &out)
{
    if(catalog.count && !catalog.data) {return Status::Invalid;}
    Count bytes=0;
    if(!multiply(catalog.count,sizeof(CatalogEntry),bytes) || bytes>std::numeric_limits<std::size_t>::max() ||
       bytes>UINTPTR_MAX-reinterpret_cast<std::uintptr_t>(catalog.data)) {return Status::Overflow;}
    Count quotas=0;
    for(Count i=0;i<catalog.count;++i) {
        const auto &entry=catalog.data[i];
        if(!entry.identity_words || entry.identity_begin>identity_words || entry.identity_words>identity_words-entry.identity_begin) {return Status::Invalid;}
        Count row=0;
        if(!add(entry.train_quota,entry.holdout_quota,row) || !add(quotas,row,quotas)) {return Status::Overflow;}
    }
    if(quotas>retained_capacity) {return Status::Invalid;}
    out=quotas; return Status::Ready;
}
Status bind_aux(const AuxLayout &layout,void *base,Count bytes,Workspace &out)
{
    AuxLayout canonical; const auto status=build_aux_layout(layout.spec,canonical);
    if(status!=Status::Ready) {return status;}
    if(!base || bytes<canonical.backend_bytes || layout.backend_bytes!=canonical.backend_bytes ||
       layout.rows!=canonical.rows || layout.summary_entries!=canonical.summary_entries ||
       layout.required_alignment!=canonical.required_alignment) {return Status::Invalid;}
    const auto address=reinterpret_cast<std::uintptr_t>(base);
    if(address%canonical.required_alignment || canonical.backend_bytes>UINTPTR_MAX-address) {return Status::Invalid;}
    Workspace next; next.layout=canonical; next.arena=base;
    if(!bind_slice(layout.candidates,canonical.candidates,address,next.rows) ||
       !bind_slice(layout.pools,canonical.pools,address,next.pools) ||
       !bind_slice(layout.catalog,canonical.catalog,address,next.catalog) ||
       !bind_slice(layout.catalog_words,canonical.catalog_words,address,next.catalog_words)) {return Status::Invalid;}
    for(unsigned i=0;i<2;++i) {
        if(!bind_slice(layout.retained[i],canonical.retained[i],address,next.retained[i]) ||
           !bind_slice(layout.indices[i],canonical.indices[i],address,next.indices[i])) {return Status::Invalid;}
    }
    for(unsigned i=0;i<4;++i) {if(!bind_slice(layout.flags[i],canonical.flags[i],address,next.flags[i])) {return Status::Invalid;}}
    for(unsigned i=0;i<3;++i) {
        if(!bind_slice(layout.ranks[i],canonical.ranks[i],address,next.ranks[i]) ||
           !bind_slice(layout.summaries[i],canonical.summaries[i],address,next.summaries[i])) {return Status::Invalid;}
    }
    if(layout.cursor.byte_offset!=canonical.cursor.byte_offset || layout.cursor.count!=1 ||
       layout.control.byte_offset!=canonical.control.byte_offset || layout.control.count!=1 ||
       layout.completion.byte_offset!=canonical.completion.byte_offset || layout.completion.count!=1 ||
       layout.reductions.byte_offset!=canonical.reductions.byte_offset || layout.reductions.count!=canonical.reductions.count ||
       layout.hashes.byte_offset!=canonical.hashes.byte_offset || layout.hashes.count!=canonical.hashes.count) {return Status::Invalid;}
    next.cursor=reinterpret_cast<Cursor *>(address+canonical.cursor.byte_offset);
    next.control=reinterpret_cast<Control *>(address+canonical.control.byte_offset);
    next.completion=reinterpret_cast<Completion *>(address+canonical.completion.byte_offset);
    out=next; return Status::Ready;
}
} // namespace ml_freeze

#ifdef ML_NEURAL_POTENTIAL
namespace ml_freeze {
namespace {
using Exec=Kokkos::DefaultExecutionSpace;
using Range=Kokkos::RangePolicy<Exec,Kokkos::IndexType<Count>>;
// The caller already bounds every work tile. Explicit unit scheduling grain
// avoids RangePolicy's automatic concurrency query, which constructs a fresh
// OpenMP execution object (and allocates) for every launch on this backend.
auto tile_range(const Exec &exec,Count first,Count last)
{
    // Large CUDA functors otherwise use Kokkos's shared constant-memory
    // buffer, whose reuse waits on the previous kernel from the host.
    return Kokkos::Experimental::require(Range(exec,first,last,Kokkos::ChunkSize(1)),
        Kokkos::Experimental::WorkItemProperty::HintLightWeight);
}
static_assert(std::is_trivially_copyable<Submission>::value,"FREEZE submission must remain a passive GPU descriptor");
KOKKOS_INLINE_FUNCTION bool same(AttemptIdentity a,AttemptIdentity b)
{
    return a.logical_operator==b.logical_operator && a.shape_epoch==b.shape_epoch &&
        a.request==b.request && a.attempt==b.attempt && a.resource_generation==b.resource_generation &&
        a.buffer_generation==b.buffer_generation && a.source_generation==b.source_generation &&
        a.sampling_epoch==b.sampling_epoch && a.rule_generation==b.rule_generation && a.catalog_generation==b.catalog_generation;
}
KOKKOS_INLINE_FUNCTION bool same(Control a,Control b)
{
    return same(a.identity,b.identity) && same_rule_publication(a.rule,b.rule) &&
        a.rows==b.rows && a.flags==b.flags && a.arena==b.arena && a.arena_bytes==b.arena_bytes &&
        a.execution_instance==b.execution_instance && a.topology_epoch==b.topology_epoch &&
        a.pools==b.pools && a.pool_count==b.pool_count && a.catalog==b.catalog && a.catalog_words==b.catalog_words &&
        a.strata==b.strata && a.catalog_word_count==b.catalog_word_count && a.columns==b.columns &&
        a.successor_values==b.successor_values && a.successor_metadata==b.successor_metadata &&
        a.successor_capacity==b.successor_capacity && a.successor_elements==b.successor_elements;
}
KOKKOS_INLINE_FUNCTION bool same(PoolControl a,PoolControl b)
{
    return a.values==b.values && a.metadata==b.metadata && a.rows==b.rows && a.row_stride==b.row_stride &&
        a.columns==b.columns && a.value_elements==b.value_elements && a.metadata_count==b.metadata_count &&
        a.source_identity==b.source_identity && a.resource_generation==b.resource_generation &&
        a.buffer_generation==b.buffer_generation && a.source_generation==b.source_generation &&
        a.schema==b.schema && a.units==b.units && a.context==b.context && a.topology_epoch==b.topology_epoch &&
        same_rule_publication(a.rule,b.rule) && a.flags==b.flags;
}
KOKKOS_INLINE_FUNCTION bool address_ok(const void *p,Count n,Count size)
{
    if(!n) {return true;}
    const auto base=reinterpret_cast<std::uintptr_t>(p);
    return p && size && n<=UINTPTR_MAX/size && n*size<=UINTPTR_MAX-base;
}
KOKKOS_INLINE_FUNCTION bool disjoint(const void *a,Count n,const void *b,Count m)
{
    if(!n || !m) {return true;}
    if(!address_ok(a,n,1) || !address_ok(b,m,1)) {return false;}
    const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
    return x+n<=y || y+m<=x;
}
KOKKOS_INLINE_FUNCTION bool own(const Submission &s)
{return same(s.workspace.cursor->identity,s.expected.identity) && same(*s.workspace.control,s.expected);}
KOKKOS_INLINE_FUNCTION void fail(const Submission &s,Faults faults)
{
    if(own(s)) {
        Kokkos::atomic_fetch_or(&s.workspace.completion->faults,faults);
        Kokkos::atomic_exchange(&s.workspace.completion->complete,std::uint32_t(0));
    }
}
KOKKOS_INLINE_FUNCTION bool current(const Submission &s)
{
    if(!own(s) || s.workspace.cursor->cancelled || Kokkos::atomic_load(&s.workspace.completion->faults)) {return false;}
    if(!same(*s.authority,s.expected) || !(s.authority->flags&attempt_ready)) {fail(s,StaleSource); return false;}
    return true;
}
KOKKOS_INLINE_FUNCTION bool pool_current(const Submission &s,Count pool)
{
    if(pool>=s.expected.pool_count) {fail(s,BadSpan); return false;}
    const auto &p=s.workspace.pools.data[pool];
    if(!address_ok(p.control,1,sizeof(PoolControl)) || reinterpret_cast<std::uintptr_t>(p.control)%alignof(PoolControl) ||
       !same(*p.control,p.expected) || !(p.expected.flags&pool_ready)) {fail(s,StaleSource); return false;}
    return true;
}
KOKKOS_INLINE_FUNCTION Count pool_for(const Submission &s,Count row)
{
    Count lo=0,hi=s.expected.pool_count;
    while(lo<hi) {const Count middle=lo+(hi-lo)/2; if(s.workspace.pools.data[middle].destination_begin<=row) {lo=middle+1;} else {hi=middle;}}
    return lo ? lo-1 : s.expected.pool_count;
}
KOKKOS_INLINE_FUNCTION const double *payload(const Submission &s,Count original)
{
    if(original>=s.expected.rows) {fail(s,BadSpan); return nullptr;}
    const auto &row=s.workspace.rows.data[original];
    if(!pool_current(s,row.pool)) {return nullptr;}
    const auto &p=s.workspace.pools.data[row.pool].expected;
    if(row.row>=p.rows) {fail(s,BadSpan); return nullptr;}
    return p.values+row.row*p.row_stride;
}
KOKKOS_INLINE_FUNCTION Count *index_source(const Submission &s)
{return s.workspace.indices[s.workspace.cursor->sort.first_buffer ? 0 : 1].data;}
KOKKOS_INLINE_FUNCTION Count *prefix_source(const Submission &s)
{return s.workspace.ranks[s.workspace.cursor->prefix_first ? 0 : 1].data;}
KOKKOS_INLINE_FUNCTION Count active(const Submission &s,Count original,Count scope)
{
    if(original>=s.expected.rows) {fail(s,BadSpan); return 0;}
    return scope==0 ? s.workspace.flags[1].data[original] : scope==1 ?
        s.workspace.flags[0].data[original] : Count(s.workspace.flags[2].data[original]!=0);
}
struct SafeLess {
    Submission submission; Order order;
    KOKKOS_INLINE_FUNCTION bool operator()(Count a,Count b) const
    {
        if(a>=submission.expected.rows || b>=submission.expected.rows) {fail(submission,BadSpan); return a<b;}
        return RowIndexLess{submission.workspace.rows.data,order}(a,b);
    }
};
KOKKOS_INLINE_FUNCTION Count route_begin(const Submission &s,Count route,bool hold)
{
    const auto *indices=index_source(s); Count lo=0,hi=s.expected.rows;
    while(lo<hi) {
        const Count middle=lo+(hi-lo)/2,original=indices[middle];
        if(original>=s.expected.rows) {fail(s,BadSpan); return 0;}
        const auto &r=s.workspace.rows.data[original]; const bool rh=(r.flags&Holdout)!=0;
        if(r.route<route || (r.route==route && rh<hold)) {lo=middle+1;} else {hi=middle;}
    }
    return lo;
}
KOKKOS_INLINE_FUNCTION Count group_begin(const Submission &s,GroupIdentity group,bool hold,Count route,bool with_route)
{
    const auto *indices=index_source(s); Count lo=0,hi=s.expected.rows;
    while(lo<hi) {
        const Count middle=lo+(hi-lo)/2,original=indices[middle];
        if(original>=s.expected.rows) {fail(s,BadSpan); return 0;}
        const auto &r=s.workspace.rows.data[original];
        const bool same_group=equal(r.group,group),rh=(r.flags&Holdout)!=0;
        if(less(r.group,group) || (same_group && (rh<hold ||
           (rh==hold && with_route && r.route<route)))) {lo=middle+1;} else {hi=middle;}
    }
    return lo;
}
KOKKOS_INLINE_FUNCTION void add_summary(CountSummary &summary,bool eligible,bool unique)
{
    Kokkos::atomic_increment(&summary.raw);
    Kokkos::atomic_increment(eligible ? &summary.eligible : &summary.invalid);
    if(unique) {Kokkos::atomic_increment(&summary.observations);}
}
const Exec *execution(ml_state::DeviceExecutionRef reference)
{
    return reference.instance && reference.type==&ml_state::device_execution_type<Exec> ?
        static_cast<const Exec *>(reference.instance) : nullptr;
}
KOKKOS_INLINE_FUNCTION bool rectangular(Primitive p)
{return cursor_detail::rectangular(p);}
KOKKOS_INLINE_FUNCTION bool sorting(Primitive p)
{return cursor_detail::sorting(p);}
KOKKOS_INLINE_FUNCTION bool prefix(Primitive p)
{return cursor_detail::prefix(p);}
KOKKOS_INLINE_FUNCTION Count extent(const Submission &s,Primitive p)
{return pass_extent(cursor_params(s.expected,s.workspace.layout),p);}
KOKKOS_INLINE_FUNCTION void enter(const Submission &s,Pass pass)
{
    if(!current(s)) {return;}
    auto &c=*s.workspace.cursor;
    if(c.accepted) {fail(s,BadTile|Incomplete); c.accepted=false; return;}
    const auto faults=admit_pass(cursor_params(s.expected,s.workspace.layout),c,pass);
    if(faults) {fail(s,faults); return;}
    if(c.command==UINT64_MAX) {fail(s,ArithmeticOverflow); return;}
    c.row_begin=pass.rows.begin; c.row_end=pass.rows.end;
    c.column_begin=pass.columns.begin; c.column_end=pass.columns.end; c.reduction_tile=pass.scope;
    if(pass.primitive==Primitive::Compare) {c.phase=Phase::Compare;}
    else if(pass.primitive>=Primitive::SortSelection && pass.primitive<=Primitive::Destinations) {c.phase=Phase::Selection;}
    else if(pass.primitive>=Primitive::SortGroup && pass.primitive<=Primitive::CountRows) {c.phase=Phase::Group;}
    else if(pass.primitive>=Primitive::Gather) {c.phase=Phase::Gather;}
    else {c.phase=Phase::Identity;}
    ++c.command; c.accepted=true;
}
KOKKOS_INLINE_FUNCTION void check_pool(const Submission &s,Count i)
{
    if(!pool_current(s,i)) {return;}
    const auto &d=s.workspace.pools.data[i]; const auto p=d.expected; const auto &e=s.expected;
    if((p.flags&~(pool_ready|pool_new)) || !p.source_identity || !p.resource_generation || !p.buffer_generation || !p.source_generation ||
       !valid_successor(p.rule,e.rule) || p.schema!=e.rule.schema || p.units!=e.rule.units ||
       p.context!=e.rule.context || p.columns!=e.columns ||
       p.row_stride<p.columns || p.rows>p.metadata_count || !address_ok(p.metadata,p.metadata_count,sizeof(RowMeta)) ||
       (p.metadata_count && reinterpret_cast<std::uintptr_t>(p.metadata)%alignof(RowMeta)) ||
       (p.value_elements && reinterpret_cast<std::uintptr_t>(p.values)%alignof(double)) ||
       !address_ok(p.values,p.value_elements,sizeof(double)) || d.destination_begin>e.rows || p.rows>e.rows-d.destination_begin) {fail(s,BadSpan|BadRule); return;}
    if(p.rows && ((p.rows-1)>UINT64_MAX/p.row_stride || p.columns>UINT64_MAX-(p.rows-1)*p.row_stride ||
       (p.rows-1)*p.row_stride+p.columns>p.value_elements)) {fail(s,BadSpan); return;}
    if((!i && d.destination_begin) || (i && (s.workspace.pools.data[i-1].destination_begin>e.rows ||
       s.workspace.pools.data[i-1].expected.rows>e.rows-s.workspace.pools.data[i-1].destination_begin ||
       d.destination_begin!=s.workspace.pools.data[i-1].destination_begin+s.workspace.pools.data[i-1].expected.rows)) ||
       (i+1==e.pool_count && d.destination_begin+p.rows!=e.rows)) {fail(s,BadSpan); return;}
    const Count values=p.value_elements*sizeof(double),metadata=p.metadata_count*sizeof(RowMeta),output=e.successor_elements*sizeof(double);
    const bool retained_metadata=!(p.flags&pool_new) &&
        ((p.metadata==s.workspace.retained[0].data && p.metadata!=e.successor_metadata) ||
         (p.metadata==s.workspace.retained[1].data && p.metadata!=e.successor_metadata)) && p.metadata_count<=e.successor_capacity;
    if(!disjoint(p.values,values,e.arena,e.arena_bytes) || !disjoint(p.values,values,e.successor_values,output) ||
       (!retained_metadata && !disjoint(p.metadata,metadata,e.arena,e.arena_bytes)) ||
       !disjoint(p.metadata,metadata,e.successor_values,output) ||
       !disjoint(d.control,sizeof(PoolControl),e.arena,e.arena_bytes) || !disjoint(d.control,sizeof(PoolControl),e.successor_values,output)) {fail(s,BadSpan); return;}
    Kokkos::atomic_add((p.flags&pool_new) ? &s.workspace.completion->holdout : &s.workspace.completion->train,p.rows);
}
KOKKOS_INLINE_FUNCTION void row_work(const Submission &s,Pass pass,Count i)
{
    if(!current(s) || !s.workspace.cursor->accepted) {return;}
    const auto &w=s.workspace; const auto &e=s.expected;
    if(pass.primitive==Primitive::ClearRows) {
        w.indices[0].data[i]=i; w.indices[1].data[i]=i;
        for(unsigned j=0;j<4;++j) {w.flags[j].data[i]=0;}
        for(unsigned j=0;j<3;++j) {w.ranks[j].data[i]=0;}
    } else if(pass.primitive==Primitive::CheckPools) {check_pool(s,i);
    } else if(pass.primitive==Primitive::SealPools) {pool_current(s,i);
    } else if(pass.primitive==Primitive::InitCatalog) {
        const auto entry=w.catalog.data[i]; const Count words=e.catalog_word_count;
        if(!entry.identity_words || entry.identity_begin>words || entry.identity_words>words-entry.identity_begin ||
           entry.train_quota>e.successor_capacity || entry.holdout_quota>e.successor_capacity-entry.train_quota ||
           !valid(entry.train_cutoff) || !valid(entry.holdout_cutoff) ||
           (!i && entry.identity_begin) || (i && (w.catalog.data[i-1].identity_begin>words ||
           w.catalog.data[i-1].identity_words>words-w.catalog.data[i-1].identity_begin ||
           entry.identity_begin!=w.catalog.data[i-1].identity_begin+w.catalog.data[i-1].identity_words)) ||
           (i+1==e.strata && entry.identity_begin+entry.identity_words!=words)) {fail(s,BadCatalog); return;}
        w.summaries[0].data[2*i].raw=entry.train_quota+entry.holdout_quota;
        w.summaries[1].data[2*i].raw=0; w.summaries[2].data[2*i].groups=UINT64_MAX;
    } else if(pass.primitive==Primitive::CatalogWords) {
        Count lo=0,hi=e.strata;
        while(lo<hi) {const Count mid=lo+(hi-lo)/2; if(w.catalog.data[mid].identity_begin<=i) {lo=mid+1;} else {hi=mid;}}
        if(!lo) {fail(s,BadCatalog); return;} const Count route=lo-1; if(!route) {return;}
        const auto a=w.catalog.data[route],b=w.catalog.data[route-1]; const Count offset=i-a.identity_begin;
        if(offset<b.identity_words && w.catalog_words.data[i]!=w.catalog_words.data[b.identity_begin+offset]) {
            Kokkos::atomic_min(&w.summaries[2].data[2*route].groups,offset);
        }
    } else if(pass.primitive==Primitive::CatalogPrefix) {
        const unsigned first=w.cursor->prefix_first ? 0 : 1; const Count a=w.summaries[first].data[2*i].raw;
        const Count b=i>=pass.width ? w.summaries[first].data[2*(i-pass.width)].raw : 0;
        if(b>UINT64_MAX-a) {fail(s,ArithmeticOverflow); return;}
        w.summaries[1-first].data[2*i].raw=a+b;
    } else if(pass.primitive==Primitive::CheckCatalog) {
        if(i) {
            const auto a=w.catalog.data[i-1],b=w.catalog.data[i]; const Count difference=w.summaries[2].data[2*i].groups;
            if(difference==UINT64_MAX ? a.identity_words>=b.identity_words :
               w.catalog_words.data[a.identity_begin+difference]>=w.catalog_words.data[b.identity_begin+difference]) {fail(s,BadCatalog);}
        }
    } else if(pass.primitive==Primitive::ClearCounts) {
        for(unsigned scope=0;scope<3;++scope) {w.summaries[scope].data[i]={};}
    } else if(pass.primitive==Primitive::Ingest) {
        const Count pool=pool_for(s,i); if(!pool_current(s,pool)) {return;}
        const auto &descriptor=w.pools.data[pool]; const auto p=descriptor.expected;
        const Count row=i-descriptor.destination_begin;
        if(row>=p.rows) {fail(s,BadSpan); return;}
        auto meta=p.metadata[row];
        if(meta.route>=e.strata || meta.rule_generation!=p.rule.rule_generation) {fail(s,BadCatalog|BadRule); return;}
        bool eligible=false,hold=false; Priority priority{};
        const auto faults=classify_row(e.rule,meta,eligible,hold)|observation_priority(e.rule,meta.observation,priority);
        if(faults) {fail(s,faults); return;}
        meta.pool=pool; meta.row=row; meta.priority=priority;
        meta.flags=(eligible ? Eligible : 0)|((p.flags&pool_new) ? NewOffer : 0)|(hold ? Holdout : 0);
        w.rows.data[i]=meta;
    } else if(sorting(pass.primitive)) {
        if(e.rows<=1) {return;}
        const Order order=pass.primitive==Primitive::SortObservation ? Order::Observation :
            pass.primitive==Primitive::SortSelection ? Order::Selection : Order::Group;
        const unsigned source=w.cursor->sort.first_buffer ? 0 : 1;
        const auto fault=ml_schema::math::merge_rank_tile(w.indices[source].data,w.indices[1-source].data,e.rows,pass.width,{i,i+1},SafeLess{s,order});
        if(fault) {fail(s,BadTile);}
    } else if(pass.primitive==Primitive::Deduplicate) {
        const auto *indices=index_source(s); const Count original=indices[i];
        if(original>=e.rows || (i && indices[i-1]>=e.rows)) {fail(s,BadSpan); return;}
        const auto row=w.rows.data[original]; const bool repeated=i && equal(row.observation,w.rows.data[indices[i-1]].observation);
        if(repeated && !same_observation_metadata(row,w.rows.data[indices[i-1]])) {fail(s,ConflictingObservation); return;}
        w.flags[0].data[original]=Count(!repeated && (row.flags&Eligible));
        w.flags[1].data[original]=Count(!repeated && (row.flags&Eligible) && (row.flags&NewOffer));
    } else if(prefix(pass.primitive)) {
        const Count original=index_source(s)[i]; if(original>=e.rows) {fail(s,BadSpan); return;}
        if(!pass.width) {
            w.ranks[0].data[i]=pass.primitive==Primitive::UniquePrefix ? w.flags[0].data[original] :
                pass.primitive==Primitive::SelectedPrefix ? w.flags[2].data[original] : active(s,original,pass.scope);
        } else {
            const unsigned source=w.cursor->prefix_first ? 0 : 1; const Count a=w.ranks[source].data[i],b=i>=pass.width ? w.ranks[source].data[i-pass.width] : 0;
            if(b>UINT64_MAX-a) {fail(s,ArithmeticOverflow); return;}
            w.ranks[1-source].data[i]=a+b;
        }
    } else if(pass.primitive==Primitive::Select) {
        const Count original=index_source(s)[i]; if(original>=e.rows) {fail(s,BadSpan); return;}
        const auto row=w.rows.data[original]; if(row.route>=e.strata) {fail(s,BadCatalog); return;}
        const bool hold=(row.flags&Holdout)!=0;
        const Count begin=route_begin(s,row.route,hold),before=begin ? prefix_source(s)[begin-1] : 0;
        const Count rank=prefix_source(s)[i]-before; const auto quota=w.catalog.data[row.route];
        w.flags[2].data[original]=w.flags[0].data[original] && rank && rank<=(hold ? quota.holdout_quota : quota.train_quota);
    } else if(pass.primitive==Primitive::Destinations) {
        const Count original=index_source(s)[i]; if(original>=e.rows) {fail(s,BadSpan); return;}
        if(w.flags[2].data[original]) {
            const Count destination=prefix_source(s)[i];
            if(!destination || destination>e.successor_capacity) {fail(s,Unprepared); return;}
            w.flags[2].data[original]=destination; // 1-based destination, stable through group sort
        }
    } else if(pass.primitive==Primitive::CountGroups) {
        const Count original=index_source(s)[i]; if(original>=e.rows) {fail(s,BadSpan); return;}
        if(!active(s,original,pass.scope)) {return;}
        const auto row=w.rows.data[original]; if(row.route>=e.strata) {fail(s,BadCatalog); return;}
        const Count split=(row.flags&Holdout) ? 1 : 0;
        const Count group=group_begin(s,row.group,split!=0,0,false),route=group_begin(s,row.group,split!=0,row.route,true);
        const Count *counts=prefix_source(s); const Count before_group=group ? counts[group-1] : 0,before_route=route ? counts[route-1] : 0;
        if(counts[i]-before_group==1) {Kokkos::atomic_increment(&w.summaries[pass.scope].data[2*e.strata+split].groups);}
        if(counts[i]-before_route==1) {Kokkos::atomic_increment(&w.summaries[pass.scope].data[2*row.route+split].groups);}
    } else if(pass.primitive==Primitive::CountRows) {
        const auto row=w.rows.data[i]; if(row.route>=e.strata) {fail(s,BadCatalog); return;}
        const Count split=(row.flags&Holdout) ? 1 : 0;
        const bool eligible=(row.flags&Eligible)!=0;
        for(unsigned scope=0;scope<3;++scope) {
            if((scope==0 && !(row.flags&NewOffer)) || (scope==2 && !w.flags[2].data[i])) {continue;}
            const bool unique=scope==0 ? w.flags[1].data[i]!=0 : scope==1 ? w.flags[0].data[i]!=0 : true;
            add_summary(w.summaries[scope].data[2*row.route+split],eligible,unique);
            add_summary(w.summaries[scope].data[2*e.strata+split],eligible,unique);
        }
    }
}
KOKKOS_INLINE_FUNCTION void column_work(const Submission &s,Pass pass,Count flat)
{
    if(!current(s) || !s.workspace.cursor->accepted) {return;}
    const Count width=pass.columns.end-pass.columns.begin;
    const Count row=pass.rows.begin+flat/width,column=pass.columns.begin+flat%width;
    const auto &w=s.workspace; const auto &e=s.expected;
    if(pass.primitive==Primitive::Finite) {
        // Producer-ineligible observations cannot enter the training set.
        // Preserve their bits for replay/conflict checks and invalid counts,
        // but do not let unused numeric sentinels poison eligible samples.
        if(!(w.rows.data[row].flags&Eligible)) {return;}
        const double *values=payload(s,row); if(!values) {return;}
        if((value_bits(values+column)&UINT64_C(0x7ff0000000000000))==UINT64_C(0x7ff0000000000000)) {fail(s,NonFinite);}
    } else if(pass.primitive==Primitive::Compare) {
        if(!row) {return;}
        const auto *indices=index_source(s); const Count a=indices[row],b=indices[row-1];
        if(a>=e.rows || b>=e.rows) {fail(s,BadSpan); return;}
        if(!equal(w.rows.data[a].observation,w.rows.data[b].observation)) {return;}
        const double *x=payload(s,a),*y=payload(s,b); if(!x || !y) {return;}
        if(value_bits(x+column)!=value_bits(y+column)) {fail(s,ConflictingObservation);}
    } else if(pass.primitive==Primitive::Gather) {
        const Count encoded=w.flags[2].data[row]; if(!encoded) {return;}
        if(encoded>e.successor_capacity) {fail(s,BadSpan); return;}
        const double *values=payload(s,row); if(!values) {return;}
        const Count destination=encoded-1;
        e.successor_values[destination*e.columns+column]=values[column];
        if(!column) {
            auto meta=w.rows.data[row]; meta.flags&=Eligible|Holdout;
            meta.pool=0; meta.row=0; meta.rule_generation=e.rule.rule_generation;
            e.successor_metadata[destination]=meta;
        }
    }
}
// Passive receipt accounting only: this function never enqueues another stage.
// A missing/reordered tile cannot manufacture the receipt for a later stage.
KOKKOS_INLINE_FUNCTION void finish_pass(const Submission &s,Pass pass)
{
    if(!current(s) || !s.workspace.cursor->accepted) {return;}
    auto &c=*s.workspace.cursor; const auto &e=s.expected;
    c.accepted=false;
    Cursor next=c;
    const auto faults=advance_pass_cursor(cursor_params(e,s.workspace.layout),next,pass);
    if(faults) {fail(s,faults); return;}
    const bool boundary=pass.rows.end==extent(s,pass.primitive) &&
        (!rectangular(pass.primitive) || pass.columns.end==e.columns);
    if(boundary) {
        // Data-dependent checks/publication stay on the actual execution side.
        // Failed same-attempt diagnostic progress is not an adoption receipt.
        switch(pass.primitive) {
        case Primitive::CheckPools:
            if(s.workspace.completion->train>s.workspace.layout.spec.retained ||
               s.workspace.completion->holdout>s.workspace.layout.spec.candidates ||
               (!e.pool_count && e.rows)) {fail(s,BadSpan); return;}
            break;
        case Primitive::CheckCatalog:
            if((e.strata && s.workspace.summaries[next.prefix_first ? 0 : 1].data[2*(e.strata-1)].raw>e.successor_capacity) ||
               (!e.strata && e.catalog_word_count)) {fail(s,BadCatalog); return;}
            break;
        case Primitive::ClearCounts:
            s.workspace.completion->train=0; s.workspace.completion->holdout=0; break;
        case Primitive::SelectedPrefix:
            if(next.next==Primitive::Destinations) {
                s.workspace.completion->selected=e.rows ? s.workspace.ranks[next.prefix_first ? 0 : 1].data[e.rows-1] : 0;
                if(s.workspace.completion->selected>e.successor_capacity) {fail(s,Unprepared); return;}
            }
            break;
        case Primitive::CountRows:
            s.workspace.completion->train=s.workspace.summaries[2].data[2*e.strata].observations;
            s.workspace.completion->holdout=s.workspace.summaries[2].data[2*e.strata+1].observations;
            if(s.workspace.completion->train>s.workspace.completion->selected ||
               s.workspace.completion->holdout!=s.workspace.completion->selected-s.workspace.completion->train) {fail(s,Incomplete); return;}
            break;
        default: break;
        }
    }
    cursor_detail::copy_progress(c,next);
    if(boundary && pass.primitive==Primitive::Seal) {
        c.phase=Phase::Finished;
        s.workspace.completion->sealed=true; s.workspace.completion->complete=1;
    }
}

template<class T> bool same_span(Span<T> a,Span<T> b)
{return a.data==b.data && a.count==b.count;}
bool prepared(const Submission &s,const Exec &exec)
{
    const auto &w=s.workspace; const auto &e=s.expected;
    Workspace checked;
    if(bind_aux(w.layout,w.arena,w.layout.backend_bytes,checked)!=Status::Ready ||
       e.arena!=w.arena || e.arena_bytes!=w.layout.backend_bytes || e.execution_instance!=exec.impl_instance_id() ||
       !same_span(w.rows,checked.rows) || w.cursor!=checked.cursor || w.control!=checked.control || w.completion!=checked.completion ||
       !same_span(w.pools,checked.pools) || !same_span(w.catalog,checked.catalog) || !same_span(w.catalog_words,checked.catalog_words)) {return false;}
    for(unsigned i=0;i<2;++i) {if(!same_span(w.indices[i],checked.indices[i]) || !same_span(w.retained[i],checked.retained[i])) {return false;}}
    for(unsigned i=0;i<4;++i) {if(!same_span(w.flags[i],checked.flags[i])) {return false;}}
    for(unsigned i=0;i<3;++i) {if(!same_span(w.ranks[i],checked.ranks[i]) || !same_span(w.summaries[i],checked.summaries[i])) {return false;}}
    if(!valid(e.rule) || !(e.flags&attempt_ready) || !e.identity.attempt || !e.identity.resource_generation ||
       !e.identity.buffer_generation || !e.identity.source_generation ||
       e.identity.rule_generation!=e.rule.rule_generation || e.identity.sampling_epoch!=e.rule.sampling_epoch ||
       e.identity.catalog_generation!=e.rule.catalog_generation || e.rows>w.rows.count || (e.rows && !e.columns) ||
       e.columns!=w.layout.spec.stride || e.pool_count>w.pools.count || e.pools!=w.pools.data ||
       e.strata!=w.catalog.count || e.catalog!=w.catalog.data || e.catalog_words!=w.catalog_words.data ||
       e.catalog_word_count!=w.catalog_words.count || e.successor_capacity!=w.layout.spec.retained ||
       (e.successor_metadata!=w.retained[0].data && e.successor_metadata!=w.retained[1].data) ||
       (e.columns && e.successor_capacity>UINT64_MAX/e.columns) ||
       e.successor_elements<e.successor_capacity*e.columns || !address_ok(e.successor_values,e.successor_elements,sizeof(double)) ||
       (e.successor_elements && reinterpret_cast<std::uintptr_t>(e.successor_values)%alignof(double)) ||
       !address_ok(s.authority,1,sizeof(Control)) || reinterpret_cast<std::uintptr_t>(s.authority)%alignof(Control)) {return false;}
    const Count output=e.successor_elements*sizeof(double);
    if(!disjoint(e.successor_values,output,e.arena,e.arena_bytes) || !disjoint(s.authority,sizeof(Control),e.arena,e.arena_bytes) ||
       !disjoint(s.authority,sizeof(Control),e.successor_values,output)) {return false;}
    const bool device=!std::is_same<typename Exec::memory_space,Kokkos::HostSpace>::value;
    return device==w.layout.spec.device_backend;
}
// Named POD functors avoid NVCC's allocating host wrapper for extended
// lambdas that capture the complete submission. Kernel bodies stay identical.
struct PrepareTask {
    Cursor *cursor; Control *control; Completion *completion; Count watermark;
    KOKKOS_INLINE_FUNCTION void operator()(Count) const {
        *cursor={}; cursor->identity.attempt=watermark;
        *control={}; *completion={};
    }
};
enum class TaskKind {Begin,Enter,Rows,Columns,Finish,Cancel};
template<TaskKind Kind> struct Task {
    Submission s; Pass pass{};
    KOKKOS_INLINE_FUNCTION void operator()(Count i) const {
      if constexpr(Kind==TaskKind::Begin) {
        // Authenticate before resetting private state: a late begin from an
        // older resource/attempt must not overwrite a newer user's receipt.
        if(!same(*s.authority,s.expected) || !(s.authority->flags&attempt_ready)) {
            if(own(s)) {fail(s,StaleSource);}
            return;
        }
        auto &cursor=*s.workspace.cursor;
        if(s.expected.identity.attempt<=cursor.identity.attempt) {
            // A late command from an abandoned older attempt must not write
            // the private completion belonging to a newer arena user.
            if(same(cursor.identity,s.expected.identity)) {fail(s,StaleSource);}
            return;
        }
        *s.workspace.control=s.expected; cursor={}; cursor.identity=s.expected.identity;
        *s.workspace.completion={}; s.workspace.completion->identity=s.expected.identity;
        if(!same(*s.authority,s.expected) || !(s.authority->flags&attempt_ready)) {fail(s,StaleSource);}
      } else if constexpr(Kind==TaskKind::Enter) {enter(s,pass);
      } else if constexpr(Kind==TaskKind::Rows) {row_work(s,pass,i);
      } else if constexpr(Kind==TaskKind::Columns) {column_work(s,pass,i);
      } else if constexpr(Kind==TaskKind::Finish) {finish_pass(s,pass);
      } else if constexpr(Kind==TaskKind::Cancel) {
        if(!own(s)) {return;}
        s.workspace.cursor->cancelled=true; s.workspace.cursor->accepted=false;
        s.workspace.completion->cancelled=true; s.workspace.completion->sealed=false;
        s.workspace.completion->complete=1; // terminal cancellation, never a sealed dataset
      }
    }
};
static_assert(std::is_trivially_copyable<Task<TaskKind::Rows>>::value,"FREEZE work must remain passive POD");
#if defined(GIZMO_ML_STANDALONE_TEST) && defined(KOKKOS_ENABLE_CUDA)
// Unit compile gate against the actual installed CUDA driver/policy size:
// even a future oversized descriptor must not silently select shared staging.
using TestPolicy=decltype(tile_range(std::declval<const Exec &>(),Count{},Count{}));
template<class F> using TestDriver=Kokkos::Impl::ParallelFor<F,TestPolicy,Exec>;
template<class F> constexpr bool argument_launch=
    Kokkos::Impl::DeduceCudaLaunchMechanism<TestDriver<F>>::launch_mechanism==Kokkos::Impl::CudaLaunchMechanism::LocalMemory;
static_assert(argument_launch<PrepareTask> && argument_launch<Task<TaskKind::Begin>> &&
    argument_launch<Task<TaskKind::Enter>> && argument_launch<Task<TaskKind::Rows>> &&
    argument_launch<Task<TaskKind::Columns>> && argument_launch<Task<TaskKind::Finish>> &&
    argument_launch<Task<TaskKind::Cancel>>,"FREEZE requires asynchronous kernel-argument transport");
#endif
} // namespace

Status prepare_workspace(ml_state::DeviceExecutionRef reference,const Workspace &workspace,Count watermark)
{
    const auto *exec=execution(reference);
    Workspace checked;
    const bool device=!std::is_same<typename Exec::memory_space,Kokkos::HostSpace>::value;
    if(!exec || bind_aux(workspace.layout,workspace.arena,workspace.layout.backend_bytes,checked)!=Status::Ready ||
       workspace.cursor!=checked.cursor || workspace.control!=checked.control || workspace.completion!=checked.completion ||
       workspace.layout.spec.device_backend!=device) {return Status::Invalid;}
    Kokkos::parallel_for("mlfr_prep",tile_range(*exec,0,1),PrepareTask{workspace.cursor,workspace.control,workspace.completion,watermark});
    return Status::Ready;
}

Status begin(ml_state::DeviceExecutionRef reference,const Submission &submission)
{
    const auto *exec=execution(reference);
    if(!exec || !prepared(submission,*exec)) {return Status::Invalid;}
    Kokkos::parallel_for("mlfr_begin",tile_range(*exec,0,1),Task<TaskKind::Begin>{submission,{}});
    return Status::Ready;
}
Status enqueue(ml_state::DeviceExecutionRef reference,const Submission &submission,Pass pass)
{
    const auto *exec=execution(reference);
    if(!exec || !prepared(submission,*exec) || pass.primitive==Primitive::Finished) {return Status::Invalid;}
    const Count n=extent(submission,pass.primitive);
    if(pass.rows.begin>pass.rows.end || pass.rows.end>n || pass.columns.begin>pass.columns.end ||
       pass.columns.end>submission.expected.columns) {return Status::Invalid;}
    const Count rows=pass.rows.end-pass.rows.begin,columns=pass.columns.end-pass.columns.begin;
    if(rectangular(pass.primitive) && columns && rows>UINT64_MAX/columns) {return Status::Overflow;}
    Kokkos::parallel_for("mlfr_check",tile_range(*exec,0,1),Task<TaskKind::Enter>{submission,pass});
    if(rectangular(pass.primitive)) {
        Kokkos::parallel_for("mlfr_cols",tile_range(*exec,0,rows*columns),Task<TaskKind::Columns>{submission,pass});
    } else {
        Kokkos::parallel_for("mlfr_rows",tile_range(*exec,pass.rows.begin,pass.rows.end),Task<TaskKind::Rows>{submission,pass});
    }
    Kokkos::parallel_for("mlfr_done",tile_range(*exec,0,1),Task<TaskKind::Finish>{submission,pass});
    return Status::Ready;
}
Status cancel(ml_state::DeviceExecutionRef reference,const Submission &submission)
{
    const auto *exec=execution(reference);
    if(!exec || !prepared(submission,*exec)) {return Status::Invalid;}
    Kokkos::parallel_for("mlfr_cancel",tile_range(*exec,0,1),Task<TaskKind::Cancel>{submission,{}});
    return Status::Ready;
}
} // namespace
#endif
