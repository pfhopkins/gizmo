#include "ml_engine_schema.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ml_schema {
namespace {
constexpr Count basis = UINT64_C(14695981039346656037), prime = UINT64_C(1099511628211);
void require(bool condition, Status error = Status::Invalid) {if(!condition) {throw error;}}
Count add(Count a, Count b) {require(b <= UINT64_MAX-a, Status::Overflow); return a+b;}
Count multiply(Count a, Count b) {require(!b || a <= UINT64_MAX/b, Status::Overflow); return a*b;}
Count triangular(Count n)
{const Count next=add(n,1); return n%2 ? multiply(n,next/2) : multiply(n/2,next);}
std::size_t host_size(Count n) {require(n <= std::numeric_limits<std::size_t>::max(), Status::Overflow); return std::size_t(n);}
Count bytes_hash(const void *data, Count bytes, Count hash = basis)
{
    const auto *p = static_cast<const unsigned char *>(data);
    for(Count i=0; i<bytes; ++i) {hash=(hash^p[i])*prime;}
    return hash;
}
struct Writer {
    std::vector<unsigned char> bytes;
    Count hash = basis;
    bool retain = true;
    explicit Writer(bool store = true) : retain(store) {}
    void byte(unsigned char v) {hash=(hash^v)*prime; if(retain) {bytes.push_back(v);}}
    void u32(std::uint32_t v) {for(unsigned i=0;i<4;++i) {byte(static_cast<unsigned char>(v>>(8*i)));}}
    void u64(Count v) {for(unsigned i=0;i<8;++i) {byte(static_cast<unsigned char>(v>>(8*i)));}}
    void real(double v) {Count bits; std::memcpy(&bits,&v,8); u64(bits);}
    void text(const std::string &v) {u64(v.size()); for(unsigned char c:v) {byte(c);}}
    void reals(const std::vector<double> &v) {u64(v.size()); for(double x:v) {real(x);}}
    void raw(const void *data,Count count)
    {
        require(!count || data); host_size(count);
        const auto *p=static_cast<const unsigned char *>(data);
        for(Count i=0;i<count;++i) {byte(p[i]);}
    }
    template<class T> void literal(const T &value) {raw(&value,sizeof(T));}
};
void append_checksum(Writer &w) {const Count checksum=w.hash; w.u64(checksum);}
struct Reader {
    const unsigned char *data;
    Count size, at = 0;
    explicit Reader(Span<const unsigned char> s) : data(s.data), size(s.count)
    {require(!size || data,Status::Corrupt); host_size(size);}
    void available(Count n) const {require(n<=size-at,Status::Corrupt);}
    unsigned char byte() {available(1); return data[at++];}
    std::uint32_t u32() {std::uint32_t v=0; for(unsigned i=0;i<4;++i) {v|=std::uint32_t(byte())<<(8*i);} return v;}
    Count u64() {Count v=0; for(unsigned i=0;i<8;++i) {v|=Count(byte())<<(8*i);} return v;}
    double real() {const Count bits=u64(); double v; std::memcpy(&v,&bits,8); return v;}
    template<class T> T literal() {available(sizeof(T)); T v; std::memcpy(&v,data+at,sizeof(T)); at+=sizeof(T); return v;}
    std::string text() {const Count n=u64(); available(n); std::string s(reinterpret_cast<const char *>(data+at),host_size(n)); at+=n; return s;}
    std::vector<double> reals()
    {
        const Count n=u64(); require(n<=(size-at)/8,Status::Corrupt);
        std::vector<double> v(host_size(n)); for(double &x:v) {x=real();} return v;
    }
    std::vector<double> raw_reals(Count n)
    {
        require(n<=(size-at)/8,Status::Corrupt);
        std::vector<double> v(host_size(n)); for(double &x:v) {x=real();} return v;
    }
};
Reader checked_file(Span<const unsigned char> input)
{
    Reader full(input); require(full.size>=8,Status::Corrupt);
    Reader trailer({full.data+full.size-8,8});
    require(trailer.u64()==bytes_hash(full.data,full.size-8),Status::Corrupt);
    return Reader({full.data,full.size-8});
}
void put_spec(Writer &w, const ShapeSpec &s)
{
    for(Count x:{s.input,s.output,s.value_targets,s.gradient_targets,s.tensor_dimension,s.extra_auxiliary,
                 s.schema,s.units,s.context,s.derivative_inputs}) {w.u64(x);}
    w.u32(std::uint32_t(s.head)); w.u32(s.derivative_order);
}
void put_layer(Writer &w, const LayerSpec &s)
{
    w.u32(std::uint32_t(s.kind)); w.u32(std::uint32_t(s.activation));
    w.u64(s.input); w.u64(s.output); w.u64(s.frequencies);
}
ShapeSpec get_spec(Reader &r)
{
    ShapeSpec s;
    s.input=r.u64(); s.output=r.u64(); s.value_targets=r.u64(); s.gradient_targets=r.u64();
    s.tensor_dimension=r.u64(); s.extra_auxiliary=r.u64(); s.schema=r.u64(); s.units=r.u64(); s.context=r.u64();
    s.derivative_inputs=r.u64();
    s.head=Head(r.u32()); s.derivative_order=r.u32(); return s;
}
LayerSpec get_layer(Reader &r)
{
    LayerSpec s; s.kind=LayerKind(r.u32()); s.activation=Activation(r.u32());
    s.input=r.u64(); s.output=r.u64(); s.frequencies=r.u64(); return s;
}
bool finite(const std::vector<double> &v)
{return std::all_of(v.begin(),v.end(),[](double x){return std::isfinite(x);});}
void validate_model(const Model &m, bool canonical)
{
    const auto s=m.shape.view();
    require(!m.name.empty() && m.name.find('\0')==std::string::npos && s.hash);
    require(!canonical || m.identity.hash_version==3,Status::Incompatible);
    require(m.metadata.lower.size()==s.spec.input && m.metadata.upper.size()==s.spec.input &&
        m.auxiliary.size()==s.auxiliary && m.parameters.size()==s.parameters);
    require(m.moment1.size()==m.moment2.size() && (m.moment1.empty() || m.moment1.size()==s.parameters));
    require(m.moment1.empty() || m.adam_step);
    require(finite(m.metadata.frame) && finite(m.metadata.lower) && finite(m.metadata.upper) &&
        finite(m.auxiliary) && finite(m.parameters) && finite(m.moment1) && finite(m.moment2) &&
        std::isfinite(m.metadata.ood_max_norm));
    for(std::size_t i=0;i<m.metadata.lower.size();++i) {require(m.metadata.lower[i]<=m.metadata.upper[i]);}
}
// One numeric field order for checkpoint transport and inference identity.
// Optimizer/request state is transported, but is not inference content.
void put_content(Writer &w,const Model &m,bool checkpoint)
{
    const auto s=m.shape.view();
    w.u32(3); w.text(m.name); w.u64(m.identity.slot); put_spec(w,s.spec);
    w.u64(s.layers.count); for(Count i=0;i<s.layers.count;++i) {put_layer(w,s.layers.data[i].spec);}
    if(checkpoint) {w.u64(m.last_request); w.u64(m.adam_step);}
    Count tick; std::memcpy(&tick,&m.metadata.tick,8); w.u64(tick);
    w.u64(m.metadata.topology); w.real(m.metadata.ood_max_norm);
    w.reals(m.metadata.frame); w.reals(m.metadata.lower); w.reals(m.metadata.upper);
    w.reals(m.auxiliary); w.reals(m.parameters);
    if(checkpoint) {w.reals(m.moment1); w.reals(m.moment2);}
}
struct ArenaCursor {Count bytes=0, alignment=1;};
template<class T> Slice<T> take(ArenaCursor &cursor,Count n)
{
    if(!n) {return {};}
    cursor.alignment=std::max(cursor.alignment,Count(alignof(T)));
    const Count padding=(alignof(T)-cursor.bytes%alignof(T))%alignof(T);
    cursor.bytes=add(cursor.bytes,padding); const Slice<T> s{cursor.bytes,n};
    cursor.bytes=add(cursor.bytes,multiply(n,sizeof(T))); return s;
}
void take_model(ArenaCursor &cursor,ShapeView s,Count frame,ModelSlices &m)
{
    m.parameters=take<double>(cursor,s.parameters); m.moment1=take<double>(cursor,s.parameters);
    m.moment2=take<double>(cursor,s.parameters); m.auxiliary=take<double>(cursor,s.auxiliary);
    m.lower=take<double>(cursor,s.spec.input); m.upper=take<double>(cursor,s.spec.input);
    m.frame=take<double>(cursor,frame); m.header=take<ModelHeader>(cursor,1);
}
}

ShapeView Shape::view() const {auto v=summary_; v.layers={layers_.data(),layers_.size()}; return v;}
Status build_shape(const ShapeSpec &spec,Span<const LayerSpec> layers,Shape &out)
{
    try {
        require(spec.input && spec.output && spec.schema && spec.units && spec.context && layers.count && layers.data);
        require(spec.derivative_order<=2 && std::uint32_t(spec.head)<=2);
        require(spec.derivative_inputs<=spec.input);
        if(!spec.derivative_order) {require(!spec.derivative_inputs && !spec.gradient_targets);}
        else {require(spec.derivative_inputs);}
        require(spec.gradient_targets<=multiply(spec.output,spec.derivative_inputs));
        host_size(layers.count); multiply(layers.count,sizeof(Layer));
        Shape next; next.layers_.reserve(host_size(layers.count)); auto &v=next.summary_; v.spec=spec;
        v.max_width=spec.input; v.tape_elements=spec.input;
        Count current=spec.input;
        Writer hash(false); put_spec(hash,spec); hash.u64(layers.count);
        for(Count i=0;i<layers.count;++i) {
            const auto &s=layers.data[i]; require(s.input==current && s.output && std::uint32_t(s.kind)<=6 && std::uint32_t(s.activation)<=3);
            Layer l; l.spec=s;
            if(s.kind==LayerKind::Dense || s.kind==LayerKind::Residual) {
                require(!s.frequencies && (s.kind!=LayerKind::Residual || s.input==s.output));
                l.parameter_offset=v.parameters; l.parameters=multiply(s.output,add(s.input,1));
                v.parameters=add(v.parameters,l.parameters);
            } else if(s.kind==LayerKind::Affine) {
                require(!s.frequencies && s.input==s.output && s.activation==Activation::Linear);
                l.aux_offset=v.auxiliary; l.auxiliary=multiply(2,s.input); v.auxiliary=add(v.auxiliary,l.auxiliary);
            } else if(s.kind==LayerKind::AsinhRadial) {
                require(i==0 && !s.frequencies && s.input==3 && s.output==4 && s.activation==Activation::Linear);
            } else if(s.kind==LayerKind::MultiAsinhRadial) {
                require(i==0 && s.input==3 && s.frequencies>=1 && s.frequencies<=16 &&
                        s.output==multiply(4,s.frequencies) && s.activation==Activation::Linear);
                l.aux_offset=v.auxiliary; l.auxiliary=multiply(4,s.frequencies); v.auxiliary=add(v.auxiliary,l.auxiliary);
            } else {
                /* Fourier or FourierDamped */
                require(s.frequencies && s.activation==Activation::Linear);
                require(s.output==multiply(s.input,add(1,multiply(2,s.frequencies))));
            }
            current=s.output; v.max_width=std::max(v.max_width,current); v.tape_elements=add(v.tape_elements,current);
            next.layers_.push_back(l); put_layer(hash,s);
        }
        require(current==spec.output);
        // A potential is scalar; its conditioning columns need not be three
        // spatial coordinates. Only the frozen legacy adapter has that rule.
        if(spec.head==Head::Potential) {require(spec.output==1);}
        else if(spec.head==Head::SymmetricTensor) {
            require(spec.tensor_dimension && spec.output==triangular(spec.tensor_dimension));
        } else {require(!spec.tensor_dimension);}
        v.auxiliary=add(v.auxiliary,spec.extra_auxiliary);
        v.sample_stride=add(add(spec.input,spec.value_targets),add(spec.gradient_targets,1));
        v.derivative_channels=1;
        if(spec.derivative_order) {v.derivative_channels=add(v.derivative_channels,spec.derivative_inputs);}
        if(spec.derivative_order==2) {v.derivative_channels=add(v.derivative_channels,triangular(spec.derivative_inputs));}
        v.training_derivative_channels=spec.gradient_targets ? add(1,spec.derivative_inputs) : 1;
        v.tape_elements=multiply(v.tape_elements,v.training_derivative_channels);
        v.inference_tape_elements=multiply(2,multiply(v.max_width,v.derivative_channels));
        v.hash=hash.hash ? hash.hash : 1;
        out=std::move(next); return Status::Ready;
    } catch(Status e) {return e;} catch(const std::bad_alloc &) {return Status::NeedsPreparation;}
      catch(const std::length_error &) {return Status::Overflow;}
}
Status build_layout(ShapeView s,const ResourceSpec &r,Layout &out)
{
    try {
        require(s.hash && s.layers.data && s.layers.count && r.slots);
        // Only host-validated Shape views are accepted; no device pointee is read.
        std::vector<LayerSpec> specifications; specifications.reserve(host_size(s.layers.count));
        for(Count i=0;i<s.layers.count;++i) {specifications.push_back(s.layers.data[i].spec);}
        Shape verified; const auto valid=build_shape(s.spec,{specifications.data(),specifications.size()},verified);
        if(valid!=Status::Ready) {return valid;}
        const auto a=verified.view();
        require(a.hash==s.hash && a.parameters==s.parameters && a.auxiliary==s.auxiliary &&
            a.max_width==s.max_width && a.sample_stride==s.sample_stride && a.tape_elements==s.tape_elements &&
            a.derivative_channels==s.derivative_channels &&
            a.training_derivative_channels==s.training_derivative_channels &&
            a.inference_tape_elements==s.inference_tape_elements);
        for(Count i=0;i<s.layers.count;++i) {
            const auto &expected=a.layers.data[i], &supplied=s.layers.data[i];
            require(expected.parameter_offset==supplied.parameter_offset && expected.parameters==supplied.parameters &&
                expected.aux_offset==supplied.aux_offset && expected.auxiliary==supplied.auxiliary);
        }
        Layout next; next.shape_hash=s.hash; next.spec=r; ArenaCursor cursor;
        next.layers=take<Layer>(cursor,s.layers.count);
        next.task_records=take<Continuation>(cursor,multiply(r.slots,4)); // existing four DAG stages
        next.slot_status=take<Identity>(cursor,r.slots);
        next.slots.resize(host_size(r.slots));
        const Count rows=add(r.train_rows,r.holdout_rows);
        for(auto &slot:next.slots) {
            take_model(cursor,s,r.frame_values,slot.work);
            for(auto &m:slot.published) {take_model(cursor,s,r.frame_values,m);}
            for(auto &m:slot.private_models) {take_model(cursor,s,r.frame_values,m);}
            slot.partial_gradient=take<double>(cursor,s.parameters);
            slot.lane_gradients=take<double>(cursor,multiply(r.gradient_lanes,s.parameters));
            slot.train_tape=take<double>(cursor,multiply(r.training_lanes,s.tape_elements));
            slot.preactivation=take<double>(cursor,multiply(r.training_lanes,s.tape_elements));
            slot.adjoint=take<double>(cursor,multiply(r.training_lanes,multiply(2,multiply(s.max_width,s.training_derivative_channels))));
            slot.inference_tape=take<double>(cursor,multiply(r.inference_lanes,s.inference_tape_elements));
            for(unsigned b=0;b<2;++b) {
                slot.samples[b]=take<double>(cursor,multiply(rows,s.sample_stride));
                slot.group_keys[b]=take<Count>(cursor,rows); slot.permutations[b]=take<Count>(cursor,rows);
            }
            slot.errors=take<double>(cursor,r.holdout_rows); slot.sort_scratch=take<double>(cursor,r.holdout_rows);
            slot.outputs=take<double>(cursor,add(
                multiply(r.training_lanes,multiply(s.spec.output,s.training_derivative_channels)),
                multiply(r.inference_lanes,multiply(s.spec.output,s.derivative_channels))));
            slot.request_auxiliary=take<double>(cursor,s.auxiliary);
            slot.request_lower=take<double>(cursor,s.spec.input); slot.request_upper=take<double>(cursor,s.spec.input);
            slot.request_frame=take<double>(cursor,r.frame_values); slot.request_header=take<ModelHeader>(cursor,1);
            slot.continuation=take<Continuation>(cursor,1);
            slot.normalization=take<math::Moments>(cursor,multiply(add(r.training_lanes,1),s.sample_stride));
            slot.gradient_norm=take<math::SquaredNorm>(cursor,add(r.gradient_lanes,1));
            slot.validation=take<math::ErrorValidation>(cursor,add(r.training_lanes,1));
            slot.validation_sort=take<math::SortCursor>(cursor,1);
            slot.validation_statistics=take<math::ValidationStatistics>(cursor,1);
        }
        host_size(cursor.bytes); next.backend_bytes=cursor.bytes; next.required_alignment=cursor.alignment;
        if(r.device_backend) {next.memory.device=cursor.bytes;} else {next.memory.cpu=cursor.bytes;}
        next.memory.pinned=r.pinned_wire_bytes;
        next.memory.host=add(sizeof(Layout),multiply(r.slots,sizeof(SlotLayout)));
        out=std::move(next); return Status::Ready;
    } catch(Status e) {return e;} catch(const std::bad_alloc &) {return Status::NeedsPreparation;}
      catch(const std::length_error &) {return Status::Overflow;}
}
Status growth_budget(Memory old,Memory next,Budget &out)
{
    try {Budget b{old,next,{add(old.device,next.device),add(old.cpu,next.cpu),add(old.pinned,next.pinned),add(old.host,next.host)}};
        out=b; return Status::Ready;} catch(Status e) {return e;}
}
Status content_hash(const Model &m,Count &out)
{
    try {validate_model(m,true); Writer w(false); put_content(w,m,false); out=w.hash; return Status::Ready;}
    catch(Status e) {return e;}
}
namespace {
void write_canonical_record(Writer &record,const Model &m)
{
    Count hash=0; const auto status=content_hash(m,hash); if(status!=Status::Ready) {throw status;}
    require(m.identity.content_hash==hash);
    record.u64(m.identity.operator_id); record.u64(m.identity.logical_shape_epoch);
    record.u64(m.identity.model_generation); record.u64(hash); put_content(record,m,true);
}
Model read_canonical_record(Reader &record)
{
    Model m; m.identity.operator_id=record.u64(); m.identity.logical_shape_epoch=record.u64();
    m.identity.model_generation=record.u64(); m.identity.content_hash=record.u64();
    require(record.u32()==3,Status::Incompatible); m.name=record.text(); m.identity.slot=record.u64();
    const auto spec=get_spec(record); const Count layers=record.u64();
    require(layers<=(record.size-record.at)/32,Status::Corrupt);
    std::vector<LayerSpec> ls; ls.reserve(host_size(layers));
    for(Count l=0;l<layers;++l) {ls.push_back(get_layer(record));}
    const auto shape_status=build_shape(spec,{ls.data(),ls.size()},m.shape);
    if(shape_status!=Status::Ready) {throw shape_status;}
    m.last_request=record.u64(); m.adam_step=record.u64(); const Count tick=record.u64();
    std::memcpy(&m.metadata.tick,&tick,8);
    m.metadata.topology=record.u64(); m.metadata.ood_max_norm=record.real();
    m.metadata.frame=record.reals(); m.metadata.lower=record.reals(); m.metadata.upper=record.reals();
    m.auxiliary=record.reals(); m.parameters=record.reals(); m.moment1=record.reals(); m.moment2=record.reals();
    Count hash=0; const auto status=content_hash(m,hash); if(status!=Status::Ready) {throw status;}
    require(hash==m.identity.content_hash,Status::Corrupt); return m;
}
std::string_view record_name(const RecordEnvelope &e)
{return e.format==RecordFormat::Canonical ? std::string_view(e.canonical.name) : std::string_view(e.preserved.record.name);}
Count record_slot(const RecordEnvelope &e)
{return e.format==RecordFormat::Canonical ? e.canonical.identity.slot : Count(e.preserved.record.slot);}
bool same_record_key(const RecordEnvelope &a,const RecordEnvelope &b)
{return record_slot(a)==record_slot(b) && record_name(a)==record_name(b);}
}
Status encode_v3(Span<const Model> models,std::vector<unsigned char> &out)
{
    try {
        require(!models.count || models.data); host_size(models.count);
        std::vector<RecordEnvelope> envelopes; envelopes.reserve(host_size(models.count));
        for(Count i=0;i<models.count;++i) {
            RecordEnvelope e; e.canonical=models.data[i]; envelopes.push_back(std::move(e));
        }
        return encode_v3(Span<const RecordEnvelope>{envelopes.data(),envelopes.size()},out);
    } catch(Status e) {return e;} catch(const std::bad_alloc &) {return Status::NeedsPreparation;}
      catch(const std::length_error &) {return Status::Overflow;}
}
Status decode_v3(Span<const unsigned char> input,std::vector<Model> &out)
{
    try {
        std::vector<RecordEnvelope> envelopes; const auto status=decode_v3(input,envelopes);
        if(status!=Status::Ready) {return status;}
        for(const auto &e:envelopes) {if(e.format!=RecordFormat::Canonical) {return Status::Incompatible;}}
        std::vector<Model> models; models.reserve(envelopes.size());
        for(auto &e:envelopes) {models.push_back(std::move(e.canonical));}
        out=std::move(models); return Status::Ready;
    } catch(const std::bad_alloc &) {return Status::NeedsPreparation;}
      catch(const std::length_error &) {return Status::Overflow;}
}

static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559,"wire requires binary64");
static_assert(sizeof(legacy::Layer)==32 && sizeof(legacy::Arch)==292 && sizeof(legacy::Meta)==736 &&
              sizeof(legacy::Record)==72 && sizeof(legacy::Header)==16,"literal legacy LP64 ABI");
static_assert(offsetof(legacy::Arch,layer)==36 && offsetof(legacy::Meta,lower)==176 &&
              offsetof(legacy::Meta,upper)==432 && offsetof(legacy::Meta,valid)==728 &&
              offsetof(legacy::Record,generation)==48,"legacy offsets must not track live engine changes");
namespace {
bool legacy_platform()
{const std::uint16_t one=1; return *reinterpret_cast<const unsigned char *>(&one)==1;}
void validate_legacy_arch(const legacy::Arch &a)
{
    require(a.layers>=1 && a.layers<=8 && a.input>=1 && a.input<=32 && a.output>=1 && a.output<=32 &&
        a.value_targets>=0 && a.value_targets<=32 && a.gradient_targets>=0 && a.gradient_targets<=32,Status::Corrupt);
    Count p=0,aux=0; std::int32_t current=a.input,width=a.input;
    for(std::int32_t i=0;i<a.layers;++i) {
        const auto &l=a.layer[i]; require(l.input==current && l.output>=1 && l.output<=64,Status::Corrupt);
        if(l.kind==0 || l.kind==1) {
            require(l.activation>=0 && l.activation<=3 && (l.kind!=1 || l.input==l.output),Status::Corrupt);
            const Count count=multiply(Count(l.output),Count(l.input)+1);
            require(l.parameter_offset==p && l.parameters==count && !l.aux_offset && !l.auxiliary,Status::Corrupt); p=add(p,count);
        } else if(l.kind==2) {
            require(!i && l.auxiliary>=1 && l.auxiliary<=8 && l.output==l.input*(1+2*int(l.auxiliary)) &&
                !l.parameter_offset && !l.parameters && !l.aux_offset,Status::Corrupt);
        } else if(l.kind==3) {
            require(l.input==l.output && !l.parameter_offset && !l.parameters && l.aux_offset==aux &&
                l.auxiliary==2*Count(l.input),Status::Corrupt); aux=add(aux,l.auxiliary);
        } else {throw Status::Corrupt;}
        current=l.output; width=std::max(width,current);
    }
    // Historical GML2 v1/v2 export admission, not a canonical operator limit.
    require(current==a.output && width==a.max_width && p==a.parameters && p<=4096 &&
        a.auxiliary>=aux && a.auxiliary<=128,Status::Corrupt);
    require((a.head==0) || (a.head==1 && a.input==3 && a.output==1) ||
        (a.head==2 && (a.output==3 || a.output==6)),Status::Corrupt);
}
void validate_legacy(const legacy::Model &m)
{
    require(legacy_platform(),Status::Incompatible); validate_legacy_arch(m.arch);
    require((m.wire_version==1 || m.wire_version==2) && m.record.name[0] &&
        std::memchr(m.record.name,0,32) && m.record.slot>=0 && m.record.has_optimizer<=1 &&
        m.auxiliary.size()==m.arch.auxiliary && m.parameters.size()==m.arch.parameters &&
        m.moment1.size()==m.moment2.size(),Status::Corrupt);
    require(m.record.has_optimizer ? m.moment1.size()==m.record.optimizer_parameters : m.moment1.empty(),Status::Corrupt);
    require(m.record.optimizer_parameters<=m.arch.parameters &&
        (m.wire_version==1 || !m.record.has_optimizer || m.adam_step),Status::Corrupt);
    require(finite(m.parameters) && finite(m.auxiliary) && finite(m.moment1) && finite(m.moment2),Status::Corrupt);
    // Only active OOD columns are scientific input. Unused tail bytes are
    // nevertheless retained and hashed verbatim by the historical definition.
    for(int i=0;i<m.arch.input;++i) {
        require(std::isfinite(m.meta.lower[i]) && std::isfinite(m.meta.upper[i]) && m.meta.lower[i]<=m.meta.upper[i],Status::Corrupt);
    }
    for(int i=0;i<3;++i) {
        require(std::isfinite(m.meta.center[i]) && std::isfinite(m.meta.velocity[i]) &&
            std::isfinite(m.meta.acceleration[i]) && std::isfinite(m.meta.omega[i]),Status::Corrupt);
        for(int j=0;j<3;++j) {require(std::isfinite(m.meta.coordinate[i][j]),Status::Corrupt);}
    }
    require(std::isfinite(m.meta.scale) && std::isfinite(m.meta.ood_max_norm),Status::Corrupt);
}
legacy::Model read_legacy_record(Reader &r,std::uint32_t version)
{
    require(legacy_platform(),Status::Incompatible);
    require(version==1 || version==2,Status::Corrupt);
    legacy::Model m; m.wire_version=version; m.record=r.literal<legacy::Record>();
    m.arch=r.literal<legacy::Arch>(); m.meta=r.literal<legacy::Meta>(); validate_legacy_arch(m.arch);
    if(version==2) {m.adam_step=r.u32();}
    m.auxiliary=r.raw_reals(m.arch.auxiliary); m.parameters=r.raw_reals(m.arch.parameters);
    if(m.record.has_optimizer) {
        m.moment1=r.raw_reals(m.record.optimizer_parameters); m.moment2=r.raw_reals(m.record.optimizer_parameters);
    }
    Count hash=0; const auto status=legacy::content_hash(m,hash); if(status!=Status::Ready) {throw status;}
    require(hash==m.record.content_hash,Status::Corrupt); return m;
}
void write_legacy_record(Writer &w,const legacy::Model &m,std::uint32_t version)
{
    require(m.wire_version==version && (version==1 || version==2));
    Count hash=0; const auto status=legacy::content_hash(m,hash); if(status!=Status::Ready) {throw status;}
    require(hash==m.record.content_hash,Status::Corrupt);
    // Frozen LP64 wire, including the name and unused numeric OOD tails. The
    // legacy-platform check above prevents interpreting native-endian literals
    // as a portable canonical payload. Old content identity is never replaced.
    w.literal(m.record); w.literal(m.arch); w.literal(m.meta);
    if(version==2) {w.u32(m.adam_step);}
    for(double v:m.auxiliary) {w.real(v);}
    for(double v:m.parameters) {w.real(v);}
    if(m.record.has_optimizer) {
        for(double v:m.moment1) {w.real(v);}
        for(double v:m.moment2) {w.real(v);}
    }
}
}
Status legacy::content_hash(const legacy::Model &m,Count &out)
{
    try {
        validate_legacy(m); Count h=basis; char name[32]{};
        for(unsigned i=0;i<31 && m.record.name[i];++i) {name[i]=m.record.name[i];}
        h=bytes_hash(name,32,h); h=bytes_hash(&m.record.slot,4,h);
        const auto &a=m.arch;
        for(const auto *p:{&a.layers,&a.input,&a.output,&a.value_targets,&a.gradient_targets,&a.head}) {h=bytes_hash(p,4,h);}
        h=bytes_hash(&a.parameters,4,h); h=bytes_hash(&a.auxiliary,4,h); h=bytes_hash(&a.max_width,4,h);
        for(int i=0;i<a.layers;++i) {
            const auto &l=a.layer[i];
            for(const auto *p:{&l.kind,&l.input,&l.output,&l.activation}) {h=bytes_hash(p,4,h);}
            for(const auto *p:{&l.parameter_offset,&l.parameters,&l.aux_offset,&l.auxiliary}) {h=bytes_hash(p,4,h);}
        }
        const auto &v=m.meta;
        h=bytes_hash(v.center,sizeof(v.center),h); h=bytes_hash(v.velocity,sizeof(v.velocity),h);
        h=bytes_hash(v.acceleration,sizeof(v.acceleration),h); h=bytes_hash(v.omega,sizeof(v.omega),h);
        h=bytes_hash(v.coordinate,sizeof(v.coordinate),h); h=bytes_hash(&v.scale,8,h);
        h=bytes_hash(v.lower,sizeof(v.lower),h); h=bytes_hash(v.upper,sizeof(v.upper),h);
        h=bytes_hash(&v.ood_max_norm,8,h); h=bytes_hash(&v.tick,8,h); h=bytes_hash(&v.topology,8,h);
        h=bytes_hash(m.auxiliary.data(),multiply(m.auxiliary.size(),8),h);
        h=bytes_hash(m.parameters.data(),multiply(m.parameters.size(),8),h);
        const std::uint32_t no_optimizer=0; h=bytes_hash(&no_optimizer,4,h);
        out=h; return Status::Ready;
    } catch(Status e) {return e;}
}
Status legacy::decode(Span<const unsigned char> input,std::vector<legacy::Model> &out)
{
    try {
        require(legacy_platform(),Status::Incompatible); Reader r=checked_file(input);
        const auto header=r.literal<legacy::Header>();
        require(!std::memcmp(header.magic,"GML2",4) && (header.version==1 || header.version==2),Status::Corrupt);
        constexpr Count minimum=sizeof(legacy::Record)+sizeof(legacy::Arch)+sizeof(legacy::Meta);
        require(header.records<=(r.size-r.at)/minimum,Status::Corrupt);
        std::vector<legacy::Model> models; models.reserve(header.records);
        for(std::uint32_t i=0;i<header.records;++i) {
            auto m=read_legacy_record(r,header.version);
            for(const auto &p:models) {require(p.record.slot!=m.record.slot || std::strcmp(p.record.name,m.record.name),Status::Corrupt);}
            models.push_back(std::move(m));
        }
        require(r.at==r.size,Status::Corrupt);
        out=std::move(models); return Status::Ready;
    } catch(Status e) {return e;} catch(const std::bad_alloc &) {return Status::NeedsPreparation;}
      catch(const std::length_error &) {return Status::Overflow;}
}
Status encode_v3(Span<const RecordEnvelope> models,std::vector<unsigned char> &out)
{
    try {
        require(!models.count || models.data); host_size(models.count);
        Writer w; for(unsigned char c:{'G','M','L','2'}) {w.byte(c);} w.u32(3); w.u64(models.count);
        for(Count i=0;i<models.count;++i) {
            const auto &e=models.data[i]; Writer record; record.u32(std::uint32_t(e.format));
            if(e.format==RecordFormat::Canonical) {write_canonical_record(record,e.canonical);}
            else if(e.format==RecordFormat::LegacyV1 || e.format==RecordFormat::LegacyV2) {
                write_legacy_record(record,e.preserved,std::uint32_t(e.format));
            } else {throw Status::Invalid;}
            for(Count j=0;j<i;++j) {require(!same_record_key(e,models.data[j]),Status::Corrupt);}
            w.u64(record.bytes.size()); w.raw(record.bytes.data(),record.bytes.size());
        }
        append_checksum(w); out=std::move(w.bytes); return Status::Ready;
    } catch(Status e) {return e;} catch(const std::bad_alloc &) {return Status::NeedsPreparation;}
      catch(const std::length_error &) {return Status::Overflow;}
}
Status decode_v3(Span<const unsigned char> input,std::vector<RecordEnvelope> &out)
{
    try {
        // Verify the complete checksum BEFORE any record/vector allocation.
        Reader r=checked_file(input);
        require(r.byte()=='G' && r.byte()=='M' && r.byte()=='L' && r.byte()=='2',Status::Corrupt);
        require(r.u32()==3,Status::Incompatible); const Count n=r.u64();
        // Minimum mandatory canonical fields: four identity words, content
        // version/name length/slot, shape spec, one layer, five metadata words,
        // seven vector lengths. Legacy literals are larger. This is a format
        // lower bound, never a model/slot ceiling or arbitrary safety cap.
        constexpr Count canonical_minimum=4*8+4+8+8+(10*8+2*4)+8+32+5*8+7*8;
        constexpr Count legacy_minimum=sizeof(legacy::Record)+sizeof(legacy::Arch)+sizeof(legacy::Meta);
        constexpr Count minimum=8+4+(canonical_minimum<legacy_minimum ? canonical_minimum : legacy_minimum);
        require(n<=(r.size-r.at)/minimum,Status::Corrupt);
        std::vector<RecordEnvelope> models; models.reserve(host_size(n));
        for(Count i=0;i<n;++i) {
            const Count bytes=r.u64(); r.available(bytes); Reader record({r.data+r.at,bytes}); r.at+=bytes;
            RecordEnvelope e; e.format=RecordFormat(record.u32());
            if(e.format==RecordFormat::Canonical) {e.canonical=read_canonical_record(record);}
            else if(e.format==RecordFormat::LegacyV1 || e.format==RecordFormat::LegacyV2) {
                e.preserved=read_legacy_record(record,std::uint32_t(e.format));
            } else {throw Status::Corrupt;}
            require(record.at==record.size,Status::Corrupt);
            for(const auto &previous:models) {require(!same_record_key(previous,e),Status::Corrupt);}
            models.push_back(std::move(e));
        }
        require(r.at==r.size,Status::Corrupt); out=std::move(models); return Status::Ready;
    } catch(Status e) {return e;} catch(const std::bad_alloc &) {return Status::NeedsPreparation;}
      catch(const std::length_error &) {return Status::Overflow;}
}
Status translate_legacy(const legacy::Model &old,Count schema,Count units,Count context,Model &out)
{
    try {
        Count hash=0; const auto status=legacy::content_hash(old,hash); if(status!=Status::Ready) {return status;}
        require(hash==old.record.content_hash,Status::Corrupt);
        ShapeSpec s; s.input=old.arch.input; s.output=old.arch.output;
        s.value_targets=old.arch.value_targets; s.gradient_targets=old.arch.gradient_targets; s.head=Head(old.arch.head);
        s.schema=schema; s.units=units; s.context=context;
        if(s.head==Head::SymmetricTensor) {s.tensor_dimension=s.output==3 ? 2 : 3;}
        if(s.head==Head::Potential) {s.derivative_order=2;}
        else if(s.gradient_targets) {s.derivative_order=1;}
        s.derivative_inputs=s.derivative_order ? s.input : 0;
        Count used=0; std::vector<LayerSpec> layers;
        for(int i=0;i<old.arch.layers;++i) {
            const auto &l=old.arch.layer[i]; LayerSpec spec;
            spec.kind=LayerKind(l.kind); spec.input=l.input; spec.output=l.output;
            spec.activation=(l.kind==0 || l.kind==1) ? Activation(l.activation) : Activation::Linear;
            if(l.kind==2) {spec.frequencies=l.auxiliary;}
            if(l.kind==3) {used=add(used,l.auxiliary);}
            layers.push_back(spec);
        }
        s.extra_auxiliary=old.arch.auxiliary-used; Model m;
        const auto shape_status=build_shape(s,{layers.data(),layers.size()},m.shape); if(shape_status!=Status::Ready) {return shape_status;}
        m.name=old.record.name; m.identity.slot=Count(old.record.slot); m.identity.model_generation=old.record.generation;
        m.identity.content_hash=hash; m.identity.hash_version=old.wire_version; m.last_request=old.record.request;
        m.metadata.tick=old.meta.tick; m.metadata.topology=old.meta.topology; m.metadata.ood_max_norm=old.meta.ood_max_norm;
        for(const double *values:{old.meta.center,old.meta.velocity,old.meta.acceleration,old.meta.omega}) {
            m.metadata.frame.insert(m.metadata.frame.end(),values,values+3);
        }
        for(const auto &row:old.meta.coordinate) {for(double v:row) {m.metadata.frame.push_back(v);}}
        m.metadata.frame.push_back(old.meta.scale);
        m.metadata.lower.assign(old.meta.lower,old.meta.lower+old.arch.input);
        m.metadata.upper.assign(old.meta.upper,old.meta.upper+old.arch.input);
        m.auxiliary=old.auxiliary; m.parameters=old.parameters;
        // v1 did not persist Adam t: reset moments and t together, not weights.
        if(old.wire_version==2 && old.record.has_optimizer) {
            require(old.moment1.size()==old.arch.parameters,Status::Incompatible);
            m.moment1=old.moment1; m.moment2=old.moment2; m.adam_step=old.adam_step;
        }
        validate_model(m,false); out=std::move(m); return Status::Ready;
    } catch(Status e) {return e;} catch(const std::bad_alloc &) {return Status::NeedsPreparation;}
      catch(const std::length_error &) {return Status::Overflow;}
}
}
