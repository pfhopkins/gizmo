#ifndef GIZMO_ML_ENGINE_SCHEMA_H
#define GIZMO_ML_ENGINE_SCHEMA_H

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <climits>
#include <cstring>
#include <string>
#include <vector>

// Preparation/serialization is host-only; math primitives below are portable
// inline functions. Views contain addresses for the selected
// backend; copying a host view does not upload its pointees. The existing Engine
// 1 owns allocation, events, lifetime pins, idle admission and every DAG stage.
namespace ml_schema {
using Count = std::uint64_t;
template<class T> struct Span { T *data = nullptr; Count count = 0; };
enum class Status { Ready, Invalid, Overflow, NeedsPreparation, Corrupt, Incompatible };
enum class LayerKind : std::uint32_t { Dense, Residual, Fourier, Affine, AsinhRadial, FourierDamped, MultiAsinhRadial };
enum class Activation : std::uint32_t { Linear, Tanh, Silu, GeluTanh };
enum class Head : std::uint32_t { Vector, Potential, SymmetricTensor };
struct LayerSpec {
    LayerKind kind = LayerKind::Dense;
    Activation activation = Activation::Linear;
    Count input = 0, output = 0, frequencies = 0;
};
struct Layer {
    LayerSpec spec{};
    Count parameter_offset = 0, parameters = 0, aux_offset = 0, auxiliary = 0;
};
struct ShapeSpec {
    Count input = 0, output = 0, value_targets = 0, gradient_targets = 0;
    Count tensor_dimension = 0, extra_auxiliary = 0;
    Head head = Head::Vector;
    std::uint32_t derivative_order = 0;
    Count schema = 0, units = 0, context = 0;
    // Number of seeded input directions, independent of conditioning columns.
    // The caller must bind the actual seed/column map AND direction order into
    // context; these directions are never assumed to be the leading columns.
    Count derivative_inputs = 0;
};
struct ShapeView {
    ShapeSpec spec{};
    Span<const Layer> layers{};
    Count parameters = 0, auxiliary = 0, max_width = 0;
    Count sample_stride = 0;
    // Full-layer training tape; training carries first derivatives only when
    // gradient targets exist. Inference uses two alternating layer buffers.
    Count tape_elements = 0, derivative_channels = 0, hash = 0;
    Count training_derivative_channels = 0, inference_tape_elements = 0;
};
class Shape {
public:
    ShapeView view() const;
private:
    ShapeView summary_{};
    std::vector<Layer> layers_;
    friend Status build_shape(const ShapeSpec &, Span<const LayerSpec>, Shape &);
};
// Startup/idle only; failure preserves the destination. No legacy capacity gate.
Status build_shape(const ShapeSpec &, Span<const LayerSpec>, Shape &);

struct Identity {
    Count operator_id = 0, slot = 0, logical_shape_epoch = 0;
    Count resource_generation = 0, buffer_generation = 0, model_generation = 0;
    Count content_hash = 0;
    std::uint32_t hash_version = 3;
};
struct ModelHeader {
    Identity identity{};
    std::int64_t tick = 0;
    Count topology = 0, adam_step = 0;
    double ood_max_norm = 0;
};
struct MetadataView {
    const ModelHeader *header = nullptr;
    Span<const double> frame{}, lower{}, upper{};
};
struct ModelView {
    ShapeView shape{};
    MetadataView metadata{};
    Span<const double> auxiliary{}, parameters{}, moment1{}, moment2{};
};
struct RequestView {
    Identity identity{};
    Count request = 0, frozen_generation = 0;
    MetadataView metadata{};
    Span<const double> auxiliary{};
};
// Passive cursors only; Engine 1 owns transition legality, fairness and Adam
// commit. Partial tiles must never advance optimizer_step independently.
struct Continuation {
    Identity identity{};
    Count request = 0, frozen_generation = 0, optimizer_step = 0;
    Count sample_begin = 0, sample_end = 0, row = 0, layer = 0;
    Count input_tile = 0, output_tile = 0, parameter_tile = 0, reduction_tile = 0;
    Count validation_pass = 0;
};
template<class T> struct Slice { Count byte_offset = 0, count = 0; };
namespace math {
struct Moments;
struct SquaredNorm;
struct ErrorValidation;
struct SortCursor;
struct ValidationStatistics;
}
struct ModelSlices {
    Slice<double> parameters{}, moment1{}, moment2{}, auxiliary{}, lower{}, upper{};
    Slice<double> frame{};
    Slice<ModelHeader> header{};
};
struct SlotLayout {
    ModelSlices work{}, published[3]{}, private_models[2]{};
    Slice<double> partial_gradient{}, train_tape{}, preactivation{}, adjoint{}, inference_tape{}, lane_gradients{};
    Slice<double> samples[2]{}, errors{}, sort_scratch{}, outputs{};
    Slice<Count> group_keys[2]{}, permutations[2]{};
    Slice<double> request_auxiliary{}, request_lower{}, request_upper{};
    Slice<double> request_frame{};
    Slice<ModelHeader> request_header{};
    Slice<Continuation> continuation{};
    // One partial per admitted training/reduction lane plus a final state.
    // These are prepared scratch; Engine 1 owns reduction order and cursors.
    Slice<math::Moments> normalization{};
    Slice<math::SquaredNorm> gradient_norm{};
    Slice<math::ErrorValidation> validation{};
    Slice<math::SortCursor> validation_sort{};
    Slice<math::ValidationStatistics> validation_statistics{};
};
struct ResourceSpec {
    Count slots = 0, train_rows = 0, holdout_rows = 0;
    Count training_lanes = 0, inference_lanes = 0, gradient_lanes = 0;
    Count pinned_wire_bytes = 0;
    bool device_backend = true;
    Count frame_values = 0;
};
struct Memory {
    Count device = 0, cpu = 0, pinned = 0, host = 0;
};
// Requested arena payload and logical host descriptors, excluding allocator
// overhead and independently owned Shape/Model/decoder temporary vectors.
// Peak budget includes every still-leased old backing supplied by the caller;
// native nontrimming headroom admission is Engine 1's preparation obligation.
struct Budget { Memory current{}, successor{}, peak{}; };
struct Layout {
    Count shape_hash = 0, backend_bytes = 0;
    Count required_alignment = 1; // exact maximum alignment of nonempty slices
    ResourceSpec spec{};
    std::vector<SlotLayout> slots;
    Slice<Layer> layers{};
    Slice<Continuation> task_records{};
    Slice<Identity> slot_status{};
    Memory memory{};
};
Status build_layout(ShapeView, const ResourceSpec &, Layout &);
Status growth_budget(Memory current, Memory successor, Budget &);

// Literal legacy ABI, independent of current engine constants. These records
// describe the historical LP64 little-endian IEEE binary64 wire ONLY.
namespace legacy {
struct Layer {
    std::int32_t kind, input, output, activation;
    std::uint32_t parameter_offset, parameters, aux_offset, auxiliary;
};
struct Arch {
    std::int32_t layers, input, output, value_targets, gradient_targets, head, max_width;
    std::uint32_t parameters, auxiliary;
    Layer layer[8];
};
struct Meta {
    double center[3], velocity[3], acceleration[3], omega[3], coordinate[3][3], scale;
    double lower[32], upper[32], ood_max_norm;
    std::int64_t tick;
    Count generation, content_hash, topology;
    std::int32_t valid;
};
struct Record {
    char name[32];
    std::int32_t slot, owner_rank;
    std::uint32_t has_optimizer, optimizer_parameters;
    Count generation, request, content_hash;
};
struct Header { char magic[4]; std::uint32_t version, records, reserved; };
struct Model {
    Record record{}; Arch arch{}; Meta meta{};
    std::uint32_t wire_version = 0, adam_step = 0;
    std::vector<double> auxiliary, parameters, moment1, moment2;
};
// Historical model content hash excludes Adam moments, matching restart load.
Status content_hash(const Model &, Count &);
Status decode(Span<const unsigned char>, std::vector<Model> &);
}
struct Metadata {
    std::int64_t tick = 0;
    Count topology = 0;
    double ood_max_norm = 0;
    std::vector<double> frame, lower, upper;
};
struct Model {
    std::string name;
    Shape shape;
    Identity identity{};
    Count last_request = 0, adam_step = 0;
    Metadata metadata{};
    std::vector<double> auxiliary, parameters, moment1, moment2;
};
enum class RecordFormat : std::uint32_t { LegacyV1 = 1, LegacyV2 = 2, Canonical = 3 };
// Host checkpoint envelope only. A legacy record has no native schema identity;
// retaining it here does not activate it or assign the current simulation's
// schema. The existing operator resolver may retain optional records dormant.
// Only the member selected by format is encoded or interpreted.
struct RecordEnvelope {
    RecordFormat format = RecordFormat::Canonical;
    Model canonical{};
    legacy::Model preserved{};
};
// v3 uses explicit little-endian numeric fields, actual lengths, and a whole
// file checksum. Canonical records contain no pointers, C++ metadata images or
// fixed OOD tails; preserved legacy records retain their historical layout.
// Canonical records require hash-version3. Tagged legacy payloads retain their
// frozen literal ABI and historical content hash until explicit republication.
// These codecs allocate only in explicit host restart/preparation context;
// they are not allocation-free GPU publication/dispatch/poll operations.
// Canonical content identity covers inference shape, metadata, weights and
// auxiliary values. Optimizer moments, Adam step and last_request are excluded;
// checkpoint transport retains all of them under its whole-file checksum.
Status content_hash(const Model &, Count &);
Status encode_v3(Span<const Model>, std::vector<unsigned char> &);
Status decode_v3(Span<const unsigned char>, std::vector<Model> &);
Status encode_v3(Span<const RecordEnvelope>, std::vector<unsigned char> &);
Status decode_v3(Span<const unsigned char>, std::vector<RecordEnvelope> &);
// The canonical-only decoder returns Incompatible for a mixed file, preserving
// its destination rather than silently dropping any legacy/dormant record.
// Returns canonical shape plus active metadata without assigning a fabricated
// schema/units/context. Callers must supply independently established identities.
// Legacy model/hash remains separately retained; this is not a new publication.
// Translation deliberately resets partial v1 optimizer moments and t together;
// native restart rejects partial optimizer records even for v1. Weights remain
// unchanged, and the preserved legacy record is never rewritten by translation.
Status translate_legacy(const legacy::Model &, Count schema, Count units, Count context, Model &);

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GIZMO_ML_SCHEMA_INLINE __host__ __device__ inline
#elif defined(KOKKOS_INLINE_FUNCTION)
#define GIZMO_ML_SCHEMA_INLINE KOKKOS_INLINE_FUNCTION
#else
#define GIZMO_ML_SCHEMA_INLINE inline
#endif
namespace math {
// Every loop covers only its explicit tile. The caller validates ranges,
// pointer placement/extent, arithmetic and nonfinite results before launch;
// retains exact resource/model/request generations; and schedules bounded
// pieces through Engine 1. Output references are private accumulators, not
// atomic shared reductions. Distinct tiles require explicit completion order.
struct Tile { Count begin = 0, end = 0; };
struct Derivatives { double value = 0, first = 0, second = 0; };
GIZMO_ML_SCHEMA_INLINE bool valid_tile(Tile t, Count extent)
{return t.begin<=t.end && t.end<=extent;}

// Activation value and first and second derivatives.
GIZMO_ML_SCHEMA_INLINE Derivatives activation_d012(Activation kind, double z)
{
    Derivatives a;
    if(kind==Activation::Tanh) {
        const double t=::tanh(z);
        const double s=1.0-t*t;
        a.value=t; a.first=s; a.second=-2.0*t*s;
    } else if(kind==Activation::Silu) {
        double sig,om;
        if(z>=0.0) {
            const double ez=::exp(-z);
            sig=1.0/(1.0+ez); om=ez*sig;
        } else {
            const double ez=::exp(z);
            sig=ez/(1.0+ez); om=1.0/(1.0+ez);
        }
        a.value=z*sig;
        a.first=sig*(1.0+z*om);
        a.second=sig*om*(2.0+z*(1.0-2.0*sig));
    } else if(kind==Activation::GeluTanh) {
        if(z>20.0) {a.value=z; a.first=1.0; a.second=0.0;}
        else if(z< -20.0) {a.value=0.0; a.first=0.0; a.second=0.0;}
        else {
            constexpr double c_sqrt2pi=0.79788456080286535588;
            constexpr double k_gelu=0.044715;
            const double z2=z*z;
            const double u=c_sqrt2pi*(z+k_gelu*z2*z);
            const double up=c_sqrt2pi*(1.0+3.0*k_gelu*z2);
            const double upp=6.0*c_sqrt2pi*k_gelu*z;
            const double t=::tanh(u);
            const double s=1.0-t*t;
            const double tp=s*up;
            const double tpp=s*(upp-2.0*t*up*up);
            a.value=0.5*z*(1.0+t);
            a.first=0.5*(1.0+t)+0.5*z*tp;
            a.second=tp+0.5*z*tpp;
        }
    } else {a.value=z; a.first=1.0; a.second=0.0;}
    return a;
}

// Bias initializes z exactly once before input tiles. Directional z starts at
// zero. Strides are in double elements, including for transposed reverse use.
GIZMO_ML_SCHEMA_INLINE void dot_partial(const double *a, Count a_stride,
    const double *b, Count b_stride, Tile tile, double &sum)
{for(Count i=tile.begin;i<tile.end;++i) {sum+=a[i*a_stride]*b[i*b_stride];}}
GIZMO_ML_SCHEMA_INLINE void dense_forward_partial(const double *weights,
    const double *input, Tile input_tile, double &z)
{dot_partial(weights,1,input,1,input_tile,z);}
GIZMO_ML_SCHEMA_INLINE void dense_direction_partial(const double *weights,
    const double *input_derivatives, Count channel_stride, Count channel,
    Tile input_tile, double &dz)
{dot_partial(weights,1,input_derivatives+channel,channel_stride,input_tile,dz);}
GIZMO_ML_SCHEMA_INLINE double dense_finalize(Derivatives activation)
{return activation.value;}
GIZMO_ML_SCHEMA_INLINE double dense_finalize(Derivatives activation, double residual_input)
{return residual_input+activation.value;}
GIZMO_ML_SCHEMA_INLINE double direction_first(Derivatives a, double dz)
{return a.first*dz;}
GIZMO_ML_SCHEMA_INLINE double direction_first(Derivatives a, double dz, double residual_dx)
{return a.first*dz+residual_dx;}
// Forward Hessian inference for arbitrary coordinate pairs, with no fixed 3D
// tape. d2z is the dense dot over the corresponding second input channel.
GIZMO_ML_SCHEMA_INLINE double direction_second(Derivatives a, double dz_r, double dz_s,
    double d2z)
{return a.second*dz_r*dz_s+a.first*d2z;}
GIZMO_ML_SCHEMA_INLINE double direction_second(Derivatives a, double dz_r, double dz_s,
    double d2z, double residual_d2x)
{return a.second*dz_r*dz_s+a.first*d2z+residual_d2x;}

// Reverse-over-forward for value AND first-input-derivative targets:
// bar_z = bar_y*f' + sum_r bar_dy[r]*f''*dz[r]. Initialize once, then
// consume all admitted derivative tiles BEFORE weight/input adjoint work.
GIZMO_ML_SCHEMA_INLINE double reverse_activation_begin(Derivatives a, double bar_y)
{return bar_y*a.first;}
GIZMO_ML_SCHEMA_INLINE void reverse_activation_partial(Derivatives a,
    const double *bar_dy, const double *dz, Tile derivatives, double &bar_z)
{
    for(Count r=derivatives.begin;r<derivatives.end;++r) {bar_z+=bar_dy[r]*a.second*dz[r];}
}
GIZMO_ML_SCHEMA_INLINE double reverse_direction(Derivatives a, double bar_dy)
{return bar_dy*a.first;}
// grad W = bar_z*x + sum_r bar_dz[r]*dx[r]; grad bias = bar_z.
GIZMO_ML_SCHEMA_INLINE double reverse_weight_begin(double bar_z, double input)
{return bar_z*input;}
GIZMO_ML_SCHEMA_INLINE void reverse_weight_partial(const double *bar_dz,
    const double *input_derivatives, Tile derivatives, double &gradient)
{dot_partial(bar_dz,1,input_derivatives,1,derivatives,gradient);}
GIZMO_ML_SCHEMA_INLINE void reverse_input_partial(const double *weights,
    Count weight_row_stride, Count input_column, const double *bar_z,
    Tile outputs, double &bar_input)
{dot_partial(weights+input_column,weight_row_stride,bar_z,1,outputs,bar_input);}
GIZMO_ML_SCHEMA_INLINE void reverse_direction_input_partial(const double *weights,
    Count weight_row_stride, Count input_column, const double *bar_dz,
    Count channel_stride, Count channel, Tile outputs, double &bar_input_derivative)
{dot_partial(weights+input_column,weight_row_stride,bar_dz+channel,channel_stride,outputs,bar_input_derivative);}
// Residual y=x+f(z) additionally routes each original bar_y and bar_dy
// directly to its matching input, ONCE rather than once per output/input tile.
GIZMO_ML_SCHEMA_INLINE void residual_reverse(double output_adjoint, double &input_adjoint)
{input_adjoint+=output_adjoint;}

// Affine/Fourier features are fixed auxiliary transforms, not trainable
// parameters. Their first/second forward channels and reverse adjoints use the
// SAME unary chain/reverse primitives above. Fourier's identity features use
// {input,1,0}; no frequency-count ceiling or signed integer shift is used.
GIZMO_ML_SCHEMA_INLINE Derivatives affine_d012(double x, double mean, double inverse_scale)
{return {(x-mean)*inverse_scale,inverse_scale,0.0};}
GIZMO_ML_SCHEMA_INLINE Derivatives fourier_d012(double x, Count frequency, bool cosine)
{
    constexpr double pi=3.14159265358979323846;
    // Beyond binary64's representable exponent the result is nonfinite, to be
    // reported by the existing numerical validity stage, not a schema refusal.
    const double omega=frequency>Count(INT_MAX) ? HUGE_VAL : ::ldexp(pi,int(frequency));
    const double arg=omega*x;
    const double s=::sin(arg),c=::cos(arg);
    return cosine ? Derivatives{c,-omega*s,-omega*omega*c} : Derivatives{s,omega*c,-omega*omega*s};
}
GIZMO_ML_SCHEMA_INLINE Derivatives fourier_damped_d012(double x, Count frequency, bool cosine)
{
    constexpr double half_pi=1.57079632679489661923;
    // 1/omega-damped low-base harmonic features (0.5*pi * 2^f): O(1) first derivative
    // across all octaves prevents high-frequency gradient explosion in Head::Potential.
    const double omega=frequency>Count(INT_MAX) ? HUGE_VAL : ::ldexp(half_pi,int(frequency));
    const double inv_w=(omega>0.0 && omega<HUGE_VAL) ? (1.0/omega) : 0.0;
    const double arg=omega*x;
    const double s=::sin(arg),c=::cos(arg);
    return cosine ? Derivatives{c*inv_w,-s,-omega*c} : Derivatives{s*inv_w,c,-omega*s};
}
struct FourierFeature { Count input = 0, frequency = 0; bool identity = false, cosine = false; };
GIZMO_ML_SCHEMA_INLINE FourierFeature fourier_feature(Count output, Count input_count)
{
    if(output<input_count) {return {output,0,true,false};}
    const Count index=output-input_count;
    return {(index%(2*input_count))/2,index/(2*input_count),false,bool(index%2)};
}
// C-infinity isotropic multi-scale radial-log coordinate embedding (3 -> 4):
//   q[0..2] = (asinh(u)/u) * x[0..2],  q[3] = 0.5 * log(1 + u^2),  u = |x|.
// Exact curl-free chain rule J[o][j] = dq[o]/dx[j] is nonsingular at u == 0.
GIZMO_ML_SCHEMA_INLINE void asinh_radial_3to4(const double x[3], double q[4], double J[4][3])
{
    const double u2 = x[0]*x[0] + x[1]*x[1] + x[2]*x[2];
    double f = 1.0, g = -(1.0 / 3.0);
    if(u2 < 1.0e-8) {
        f = 1.0 - u2 * (1.0 / 6.0) + u2 * u2 * (3.0 / 40.0);
        g = -(1.0 / 3.0) + u2 * (3.0 / 10.0) - u2 * u2 * (15.0 / 56.0);
    } else {
        const double u = ::sqrt(u2);
        f = ::asinh(u) / u;
        g = (1.0 / ::sqrt(1.0 + u2) - f) / u2;
    }
    const double inv1pu2 = 1.0 / (1.0 + u2);
    q[0] = f * x[0];
    q[1] = f * x[1];
    q[2] = f * x[2];
    q[3] = 0.5 * ::log1p(u2);
    for(int k = 0; k < 3; ++k) {
        for(int j = 0; j < 3; ++j) {
            J[k][j] = ((k == j) ? f : 0.0) + g * x[k] * x[j];
        }
        J[3][k] = x[k] * inv1pu2;
    }
}
// C-infinity shifted & locally scaled radial-log embedding (3 -> 4 per anchor):
//   u = inv_s * (x - c),  q = asinh_radial_3to4(u),  dq/dx = inv_s * dq/du.
GIZMO_ML_SCHEMA_INLINE void asinh_radial_shifted_3to4(
    const double x[3], const double c[3], double inv_s, double q[4], double J[4][3])
{
    const double u[3] = {(x[0] - c[0]) * inv_s, (x[1] - c[1]) * inv_s, (x[2] - c[2]) * inv_s};
    asinh_radial_3to4(u, q, J);
    for(int o = 0; o < 4; ++o) {
        for(int j = 0; j < 3; ++j) {J[o][j] *= inv_s;}
    }
}
GIZMO_ML_SCHEMA_INLINE void unary_direction_tile(Derivatives a, const double *input_derivatives,
    double *output_derivatives, Tile derivatives)
{
    for(Count r=derivatives.begin;r<derivatives.end;++r) {output_derivatives[r]=direction_first(a,input_derivatives[r]);}
}
GIZMO_ML_SCHEMA_INLINE void unary_second_tile(Derivatives a, const double *dz_r,
    const double *dz_s, const double *d2z, double *output, Tile pairs)
{
    for(Count r=pairs.begin;r<pairs.end;++r) {output[r]=direction_second(a,dz_r[r],dz_s[r],d2z[r]);}
}
GIZMO_ML_SCHEMA_INLINE void affine_forward_tile(const double *input, const double *mean,
    const double *inverse_scale, double *output, Tile features)
{
    for(Count i=features.begin;i<features.end;++i) {output[i]=affine_d012(input[i],mean[i],inverse_scale[i]).value;}
}
GIZMO_ML_SCHEMA_INLINE void fourier_forward_tile(const double *input, Count input_count,
    double *output, Tile features)
{
    for(Count o=features.begin;o<features.end;++o) {
        const auto f=fourier_feature(o,input_count);
        output[o]=f.identity ? input[f.input] : fourier_d012(input[f.input],f.frequency,f.cosine).value;
    }
}

struct LossDerivative { double loss = 0, derivative = 0; };
// denominator is 1 for absolute loss, or the caller's explicitly computed
// relative normalization. Row/component weighting is applied by the caller.
GIZMO_ML_SCHEMA_INLINE LossDerivative huber(double prediction, double target,
    double delta, double denominator)
{
    const double residual=(prediction-target)/denominator;
    const double magnitude=::fabs(residual);
    if(magnitude<=delta) {return {0.5*residual*residual,residual/denominator};}
    return {delta*(magnitude-0.5*delta),(residual<0.0 ? -delta : delta)/denominator};
}
struct NormLoss { double loss = 0, gradient_factor = 0; };
// Vector Huber retains the legacy norm-of-vector semantics. Norm reduction is
// a separately bounded caller task; this function never substitutes component
// Huber for that reduction. factor multiplies each normalized residual.
GIZMO_ML_SCHEMA_INLINE NormLoss huber_norm(double norm, double delta)
{
    const double factor=(norm>delta && norm>1.0e-30) ? delta/norm : 1.0;
    const double loss=norm<=delta ? 0.5*norm*norm : delta*(norm-0.5*delta);
    return {loss,factor};
}

enum class Optimizer : std::uint32_t { Adam, Momentum, Rmsprop };
struct OptimizerStep {
    double learning_rate = 0, weight_decay = 0, gradient_scale = 1;
    double bias1 = 1, bias2 = 1; // 1-beta^t, computed once at the optimizer boundary
};
// One already reduced parameter. gradient_scale includes the caller's sample
// normalization and GLOBAL clipping factor; no hidden per-component clamp or
// team/parameter reduction. Decoupled decay and moments match generic Engine1.
// Call only after all partial gradients finish; advance Adam t once per full
// optimizer step, never once per tile. Legacy clipping adapters stay explicit.
GIZMO_ML_SCHEMA_INLINE void optimizer_step(Optimizer kind, const OptimizerStep &step,
    double gradient, double &weight, double &moment1, double &moment2)
{
    const double g=gradient*step.gradient_scale;
    const double lr=step.learning_rate,wd=step.weight_decay;
    if(kind==Optimizer::Rmsprop) {
        const double v=0.99*moment2+0.01*g*g;
        moment2=v;
        weight=weight*(1.0-lr*wd)-lr*g/(::sqrt(v)+1.0e-8);
    } else if(kind==Optimizer::Momentum) {
        const double m=0.9*moment1+g;
        moment1=m;
        weight=weight*(1.0-lr*wd)-lr*m;
    } else {
        const double m=0.9*moment1+0.1*g;
        const double v=0.999*moment2+0.001*g*g;
        moment1=m; moment2=v;
        const double m_hat=m/step.bias1,v_hat=v/step.bias2;
        weight=weight*(1.0-lr*wd)-lr*m_hat/(::sqrt(v_hat)+1.0e-8);
    }
}
using StatisticsFaults = std::uint32_t;
enum StatisticsFault : StatisticsFaults {
    StatsBadTile=1, StatsNonFinite=2, StatsNegativeError=4,
    StatsOverflow=8, StatsArithmetic=16, StatsIncomplete=32
};
// All states are caller-owned, generation-pinned PODs. Tiles use validated
// prepared extents and private accumulators; concurrent callers combine states
// in separately admitted reductions. These helpers never launch or allocate.
GIZMO_ML_SCHEMA_INLINE bool finite_double(double x)
{
    static_assert(sizeof(double)==sizeof(uint64_t),"ml_schema::math::finite_double requires 64-bit IEEE-754 double");
    uint64_t bits=0;
    std::memcpy(&bits,&x,sizeof(bits));
    return (bits & 0x7ff0000000000000ULL)!=0x7ff0000000000000ULL;
}
struct Moments {
    Count count=0;
    double mean=0, m2=0, minimum=HUGE_VAL, maximum=-HUGE_VAL;
    StatisticsFaults faults=0;
};
GIZMO_ML_SCHEMA_INLINE void moments_push(Moments &s,double x)
{
    if(!finite_double(x)) {s.faults|=StatsNonFinite; return;}
    if(s.count==UINT64_MAX) {s.faults|=StatsOverflow; return;}
    if(!s.count) {s.mean=x; s.m2=0; s.minimum=x; s.maximum=x; s.count=1; return;}
    const Count n=s.count+1;
    const double delta=x-s.mean;
    const double mean=s.mean+delta/double(n);
    s.m2+=delta*(x-mean); s.mean=mean; s.count=n;
    if(x<s.minimum) {s.minimum=x;} if(x>s.maximum) {s.maximum=x;}
    if(!finite_double(s.mean) || !finite_double(s.m2) || s.m2<0) {s.faults|=StatsArithmetic;}
}
GIZMO_ML_SCHEMA_INLINE StatisticsFaults moments_tile(const double *records,Count stride,
    Count column,Count rows,Tile tile,Moments &state)
{
    if(!valid_tile(tile,rows) || !stride || column>=stride || (tile.begin!=tile.end && !records)) {
        state.faults|=StatsBadTile; return state.faults;
    }
    for(Count row=tile.begin;row<tile.end;++row) {moments_push(state,records[row*stride+column]);}
    return state.faults;
}
GIZMO_ML_SCHEMA_INLINE Moments moments_merge(Moments a,Moments b)
{
    const auto faults=a.faults|b.faults;
    if(!a.count) {b.faults=faults; return b;}
    if(!b.count) {a.faults=faults; return a;}
    if(b.count>UINT64_MAX-a.count) {a.faults=faults|StatsOverflow; return a;}
    const Count n=a.count+b.count;
    const double delta=b.mean-a.mean;
    const double fraction=double(b.count)/double(n);
    a.mean+=delta*fraction;
    a.m2+=b.m2+delta*delta*(double(a.count)*fraction);
    a.count=n; a.faults=faults;
    if(b.minimum<a.minimum) {a.minimum=b.minimum;} if(b.maximum>a.maximum) {a.maximum=b.maximum;}
    if(!finite_double(a.mean) || !finite_double(a.m2) || a.m2<0) {a.faults|=StatsArithmetic;}
    return a;
}
struct Normalization {
    Count count=0;
    double mean=0, variance=0, deviation=0, minimum=0, maximum=0;
};
// Population versus sample variance is explicit. A constant column reports
// deviation=0; no units-dependent epsilon or inverse-scale policy is invented.
GIZMO_ML_SCHEMA_INLINE StatisticsFaults normalization_summary(Moments s,bool sample_variance,Normalization &out)
{
    if(s.faults) {return s.faults;}
    if(s.count<Count(sample_variance ? 2 : 1)) {return StatsIncomplete;}
    if(!finite_double(s.mean) || !finite_double(s.m2) || !finite_double(s.minimum) ||
       !finite_double(s.maximum) || s.minimum>s.maximum || s.m2<0) {return StatsArithmetic;}
    const double variance=s.m2/double(s.count-Count(sample_variance));
    const double deviation=::sqrt(variance);
    if(!finite_double(variance) || !finite_double(deviation) || variance<0) {return StatsArithmetic;}
    out={s.count,s.mean,variance,deviation,s.minimum,s.maximum}; return 0;
}
GIZMO_ML_SCHEMA_INLINE StatisticsFaults normalization_apply_tile(const double *records,
    Count stride,Count column,Count rows,double mean,double inverse_scale,double *output,Tile tile)
{
    if(!valid_tile(tile,rows) || !stride || column>=stride || (tile.begin!=tile.end && (!records || !output))) {return StatsBadTile;}
    if(!finite_double(mean) || !finite_double(inverse_scale)) {return StatsNonFinite;}
    StatisticsFaults faults=0;
    for(Count row=tile.begin;row<tile.end;++row) {
        const double value=affine_d012(records[row*stride+column],mean,inverse_scale).value;
        if(!finite_double(value)) {faults|=StatsNonFinite; output[row]=0;}
        else {output[row]=value;}
    }
    return faults;
}

// Scaled sum of squares avoids squaring a large finite gradient directly.
// The existing Engine 1 supplies norm/clip completion and optimizer boundaries.
struct SquaredNorm { Count count=0; double scale=0, squares=1; StatisticsFaults faults=0; };
GIZMO_ML_SCHEMA_INLINE void squared_norm_push(SquaredNorm &s,double x)
{
    if(!finite_double(x)) {s.faults|=StatsNonFinite; return;}
    if(s.count==UINT64_MAX) {s.faults|=StatsOverflow; return;}
    ++s.count;
    const double magnitude=::fabs(x);
    if(!magnitude) {return;}
    if(s.scale<magnitude) {
        const double ratio=s.scale/magnitude;
        s.squares=1+s.squares*ratio*ratio; s.scale=magnitude;
    } else {const double ratio=magnitude/s.scale; s.squares+=ratio*ratio;}
    if(!finite_double(s.squares)) {s.faults|=StatsArithmetic;}
}
GIZMO_ML_SCHEMA_INLINE StatisticsFaults squared_norm_tile(const double *values,Count count,Tile tile,SquaredNorm &state)
{
    if(!valid_tile(tile,count) || (tile.begin!=tile.end && !values)) {
        state.faults|=StatsBadTile; return state.faults;
    }
    for(Count i=tile.begin;i<tile.end;++i) {squared_norm_push(state,values[i]);}
    return state.faults;
}
GIZMO_ML_SCHEMA_INLINE SquaredNorm squared_norm_merge(SquaredNorm a,SquaredNorm b)
{
    if(b.count>UINT64_MAX-a.count) {a.faults|=b.faults|StatsOverflow; return a;}
    a.count+=b.count; a.faults|=b.faults;
    if(!b.scale) {return a;}
    if(!a.scale) {a.scale=b.scale; a.squares=b.squares; return a;}
    if(a.scale<b.scale) {
        const double ratio=a.scale/b.scale;
        a.squares=b.squares+a.squares*ratio*ratio; a.scale=b.scale;
    } else {const double ratio=b.scale/a.scale; a.squares+=b.squares*ratio*ratio;}
    if(!finite_double(a.squares)) {a.faults|=StatsArithmetic;}
    return a;
}
GIZMO_ML_SCHEMA_INLINE StatisticsFaults global_clip_factor(SquaredNorm s,double limit,double &out)
{
    if(s.faults) {return s.faults;}
    if(!s.count) {return StatsIncomplete;}
    if(!finite_double(s.scale) || !finite_double(s.squares) || s.scale<0 || s.squares<1) {return StatsArithmetic;}
    if(!finite_double(limit) || limit<0) {return StatsNonFinite;}
    // limit=0 means an explicitly disabled clip, not a hardwired threshold.
    double factor=1;
    if(limit>0 && s.scale>0) {
        const double candidate=(limit/s.scale)/::sqrt(s.squares);
        if(candidate<1) {factor=candidate;}
    }
    out=factor; return 0;
}

struct ErrorValidation { Count count=0; StatisticsFaults faults=0; };
GIZMO_ML_SCHEMA_INLINE ErrorValidation error_copy_tile(const double *source,double *scratch,Count count,Tile tile)
{
    if(!valid_tile(tile,count) || (tile.begin!=tile.end && (!source || !scratch))) {return {0,StatsBadTile};}
    StatisticsFaults faults=0;
    for(Count i=tile.begin;i<tile.end;++i) {
        const double error=source[i];
        if(!finite_double(error)) {faults|=StatsNonFinite; scratch[i]=0;}
        else if(error<0) {faults|=StatsNegativeError; scratch[i]=0;}
        else {scratch[i]=error;}
    }
    // Sanitization keeps comparisons/rank destinations well-defined even in a
    // discarded image; the accumulated fault MUST still prevent acceptance.
    return {tile.end-tile.begin,faults};
}
GIZMO_ML_SCHEMA_INLINE ErrorValidation validation_merge(ErrorValidation a,ErrorValidation b)
{
    if(b.count>UINT64_MAX-a.count) {return {a.count,a.faults|b.faults|StatsOverflow};}
    return {a.count+b.count,a.faults|b.faults};
}
template<class T,class Less>
GIZMO_ML_SCHEMA_INLINE Count merge_bound(const T *source,Count begin,Count end,T value,bool upper,Less less)
{
    // Binary rank requires at most the integer index bit width, independent of
    // run length. No lane serially scans a whole sorted run.
    for(unsigned bit=0;bit<8*sizeof(Count) && begin<end;++bit) {
        const Count middle=begin+(end-begin)/2;
        const bool advance=upper ? !less(value,source[middle]) : less(source[middle],value);
        if(advance) {begin=middle+1;} else {end=middle;}
    }
    return begin;
}
// source/destination are distinct nonoverlapping prepared buffers. The entire
// source prefix was validated/sanitized and its width-sized runs are sorted.
// Stable ties: left elements use lower_bound(right), right use upper_bound(left),
// yielding unique destinations even for identical values. Scratch writes only.
template<class T,class Less>
GIZMO_ML_SCHEMA_INLINE StatisticsFaults merge_rank_tile(const T *source,T *destination,
    Count count,Count width,Tile indices,Less less)
{
    if(!valid_tile(indices,count) || !width || width>=count ||
       (indices.begin!=indices.end && (!source || !destination || source==destination))) {return StatsBadTile;}
    for(Count i=indices.begin;i<indices.end;++i) {
        const Count run=i/width;
        const Count base=(run-run%2)*width;
        const Count left=count-base<width ? count-base : width;
        const Count middle=base+left;
        const Count right=count-middle<width ? count-middle : width;
        const Count end=middle+right;
        const bool first=i<middle;
        const Count rank=first ? merge_bound(source,middle,end,source[i],false,less)-middle :
                                 merge_bound(source,base,middle,source[i],true,less)-base;
        const Count index=base+(first ? i-base : i-middle)+rank;
        destination[index]=source[i];
    }
    return 0;
}
struct DoubleLess {
    GIZMO_ML_SCHEMA_INLINE bool operator()(double a,double b) const {return a<b;}
};
GIZMO_ML_SCHEMA_INLINE Count merge_bound(const double *source,Count begin,Count end,double value,bool upper)
{return merge_bound(source,begin,end,value,upper,DoubleLess{});}
GIZMO_ML_SCHEMA_INLINE StatisticsFaults merge_rank_tile(const double *source,double *destination,
    Count count,Count width,Tile indices)
{return merge_rank_tile(source,destination,count,width,indices,DoubleLess{});}
struct SortCursor { Count count=0, width=1, next=0; bool first_buffer=true, finished=false; };
GIZMO_ML_SCHEMA_INLINE SortCursor begin_sort(Count count)
{return {count,1,0,true,count<=1};}
// Passive progress only. The caller advances AFTER the admitted tile's actual
// completion; changing width/buffer requires every tile in the pass to finish.
GIZMO_ML_SCHEMA_INLINE StatisticsFaults advance_sort(SortCursor &cursor,Tile completed)
{
    if(cursor.finished || completed.begin!=cursor.next || completed.end<=completed.begin ||
       !valid_tile(completed,cursor.count) || !cursor.width || cursor.width>=cursor.count) {return StatsBadTile;}
    cursor.next=completed.end;
    if(cursor.next==cursor.count) {
        cursor.first_buffer=!cursor.first_buffer; cursor.next=0;
        if(cursor.width>=cursor.count-cursor.width) {cursor.finished=true;}
        else {cursor.width+=cursor.width;}
    }
    return 0;
}
GIZMO_ML_SCHEMA_INLINE Count legacy_p95_index(Count count)
{
    if(!count) {return 0;}
    // Historical engine rule: min(n-1,max(0,int(ceil(0.95*double(n)))-1)).
    // Keep its binary64 multiplication/ceil, with checked-width indexing.
    const double rank=::ceil(0.95*double(count));
    Count one_based=Count(rank);
    if(one_based>count) {one_based=count;}
    return one_based ? one_based-1 : 0;
}
struct ValidationStatistics { Count count=0; double median=0, p95=0, maximum=0; };
GIZMO_ML_SCHEMA_INLINE const double *validation_sorted_buffer(const double *first,const double *second,
    SortCursor cursor)
{return cursor.first_buffer ? first : second;}
// sorted must be the buffer selected by validation_sorted_buffer after all
// admitted sort tiles complete and advance_sort has published the final cursor.
GIZMO_ML_SCHEMA_INLINE StatisticsFaults validation_summary(const double *sorted,SortCursor cursor,
    ErrorValidation validation,ValidationStatistics &out)
{
    if(validation.faults) {return validation.faults;}
    if(!cursor.finished || cursor.next || !cursor.count || validation.count!=cursor.count || !sorted) {return StatsIncomplete;}
    const Count n=cursor.count;
    const double median=n%2 ? sorted[n/2] : 0.5*(sorted[n/2-1]+sorted[n/2]);
    const double p95=sorted[legacy_p95_index(n)],maximum=sorted[n-1];
    if(!finite_double(median) || !finite_double(p95) || !finite_double(maximum)) {return StatsArithmetic;}
    out={n,median,p95,maximum}; return 0;
}

// Hessian inference is supplied above. Reverse training against Hessian
// targets (which needs third activation derivatives) is not implemented here.
}
#undef GIZMO_ML_SCHEMA_INLINE
}
#endif
